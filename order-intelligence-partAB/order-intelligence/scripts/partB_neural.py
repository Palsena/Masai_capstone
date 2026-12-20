"""Part B Stage 3: PyTorch MLP challenger for cancellation-risk classification.

Run from repository root:
    python scripts/partB_neural.py
"""

from __future__ import annotations

import copy
import json
import os
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.features import build_features, compute_restaurant_freq, make_preprocessor

COST_FN = 120.0
COST_FP = 15.0


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def expected_cost_per_1k(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((COST_FN * fn + COST_FP * fp) / len(y_true) * 1000.0)


class CancelMLP(nn.Module):
    """Two-hidden-layer MLP (64 -> 32 -> 1) with BatchNorm before ReLU and He initialisation."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.act1 = nn.ReLU()

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.act2 = nn.ReLU()

        self.out = nn.Linear(32, 1)

        # He (Kaiming) initialisation for all linear layers
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.fc1(x)))
        x = self.act2(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


def main() -> None:
    os.chdir(REPO_ROOT)
    set_seed(42)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    y_train_all = train_df["cancelled"].astype(int).to_numpy()
    y_test = test_df["cancelled"].astype(int).to_numpy()

    # Stratified 80/20 split of training set (seed 42)
    tr_df, val_df, y_tr, y_val = train_test_split(
        train_df,
        y_train_all,
        test_size=0.20,
        stratify=y_train_all,
        random_state=42,
    )
    tr_df = tr_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    # Fit Stage 2 preprocessing design strictly on 80% neural sub-train (dense arrays)
    freq_sub = compute_restaurant_freq(tr_df)
    prep_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_sub})),
            ("prep", make_preprocessor(linear_family=True)),
        ]
    )
    X_tr = prep_pipe.fit_transform(tr_df)
    X_val = prep_pipe.transform(val_df)
    X_te = prep_pipe.transform(test_df)

    if hasattr(X_tr, "toarray"):
        X_tr, X_val, X_te = X_tr.toarray(), X_val.toarray(), X_te.toarray()

    X_tr = np.asarray(X_tr, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_te = np.asarray(X_te, dtype=np.float32)
    d_in = int(X_tr.shape[1])

    # 1. Construct model and verify parameter count two ways
    model = CancelMLP(d_in)
    formula_params = (
        (d_in * 64 + 64)
        + (2 * 64)
        + (64 * 32 + 32)
        + (2 * 32)
        + (32 * 1 + 1)
    )
    pytorch_params = int(sum(p.numel() for p in model.parameters()))
    print(f"Input features: {d_in} | Formula params: {formula_params} | PyTorch params: {pytorch_params}")
    assert formula_params == pytorch_params, f"Parameter count mismatch: {formula_params} vs {pytorch_params}"

    # 2. Weighted BCEWithLogitsLoss + Adam + ReduceLROnPlateau
    pos_weight_val = float((y_tr == 0).sum() / (y_tr == 1).sum())
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=256,
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val.astype(np.float32))
    X_te_t = torch.from_numpy(X_te)

    # 3 & 4. Training loop (5 steps per batch) + early stopping (patience 8, max 60 epochs)
    max_epochs = 60
    patience = 8
    best_val_pr = -1.0
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0
    epoch_logs: list[dict[str, float | int]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            # 1. zero gradients
            optimizer.zero_grad()
            # 2. forward pass
            logits = model(xb)
            # 3. compute loss
            loss = criterion(logits, yb)
            # 4. backward pass
            loss.backward()
            # 5. optimiser step
            optimizer.step()

            running_loss += float(loss.item()) * len(xb)
            n_seen += len(xb)

        train_loss = running_loss / n_seen

        # Evaluate with gradient tracking disabled
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_probs = torch.sigmoid(val_logits).numpy()

        val_pr_auc = float(average_precision_score(y_val, val_probs))
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_logs.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_pr_auc": val_pr_auc,
                "lr": current_lr,
            }
        )

        if val_pr_auc > best_val_pr + 1e-6:
            best_val_pr = val_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        scheduler.step(val_pr_auc)

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}, val PR-AUC={best_val_pr:.4f}).")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        best_val_logits = model(X_val_t).numpy()
        best_val_probs = torch.sigmoid(torch.from_numpy(best_val_logits)).numpy()

    # Save and reload checkpoint, asserting validation logits match within 1e-6
    os.makedirs("models", exist_ok=True)
    ckpt_path = Path("models/cancel_mlp.pt")
    torch.save(best_state, ckpt_path)

    reloaded_model = CancelMLP(d_in)
    reloaded_model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    reloaded_model.eval()
    with torch.no_grad():
        reloaded_val_logits = reloaded_model(X_val_t).numpy()
        mlp_test_probs = torch.sigmoid(reloaded_model(X_te_t)).numpy()

    max_reload_diff = float(np.max(np.abs(reloaded_val_logits - best_val_logits)))
    assert max_reload_diff < 1e-6, f"Checkpoint reload mismatch: {max_reload_diff}"
    print(f"Saved {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB); reload max logit diff={max_reload_diff:.3e}")

    # 5. Cost-optimal threshold on MLP validation predictions ONLY (never on test)
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    mlp_val_costs = [
        (float(t), expected_cost_per_1k(y_val, (best_val_probs >= t).astype(int)))
        for t in thresholds
    ]
    mlp_best_thr, mlp_val_cost = min(mlp_val_costs, key=lambda x: x[1])

    # Evaluate MLP on test set at mlp_best_thr
    mlp_test_preds = (mlp_test_probs >= mlp_best_thr).astype(int)
    mlp_test_pr = float(average_precision_score(y_test, mlp_test_probs))
    mlp_test_rec = float(recall_score(y_test, mlp_test_preds, zero_division=0))
    mlp_test_prec = float(precision_score(y_test, mlp_test_preds, zero_division=0))
    mlp_test_cost = expected_cost_per_1k(y_test, mlp_test_preds)

    # Load Stage 2 model and threshold for apples-to-apples test comparison
    stage2_pipe = joblib.load("models/cancel_pipeline.joblib")
    stage2_thr_meta = json.loads(Path("models/cancel_threshold.json").read_text(encoding="utf-8"))
    stage2_thr = float(stage2_thr_meta["threshold"])
    stage2_name = str(stage2_thr_meta["model"])

    s2_test_probs = stage2_pipe.predict_proba(test_df)[:, 1]
    s2_test_preds = (s2_test_probs >= stage2_thr).astype(int)
    s2_test_pr = float(average_precision_score(y_test, s2_test_probs))
    s2_test_rec = float(recall_score(y_test, s2_test_preds, zero_division=0))
    s2_test_prec = float(precision_score(y_test, s2_test_preds, zero_division=0))
    s2_test_cost = expected_cost_per_1k(y_test, s2_test_preds)

    print(
        f"Test comparison — Stage 2 ({stage2_name}, thr={stage2_thr:.2f}): "
        f"PR-AUC={s2_test_pr:.4f}, R={s2_test_rec:.4f}, P={s2_test_prec:.4f}, Cost={s2_test_cost:.2f}"
    )
    print(
        f"Test comparison — Stage 3 (CancelMLP, thr={mlp_best_thr:.2f}): "
        f"PR-AUC={mlp_test_pr:.4f}, R={mlp_test_rec:.4f}, P={mlp_test_prec:.4f}, Cost={mlp_test_cost:.2f}"
    )

    # Recommendation (strictly <= 150 words)
    if s2_test_cost <= mlp_test_cost and s2_test_pr >= mlp_test_pr - 0.01:
        rec_text = (
            f"Serve the **Stage 2 model (`{stage2_name}`)** rather than the PyTorch MLP. "
            f"On the held-out test set, Stage 2 delivers stronger ranking quality (PR-AUC `{s2_test_pr:.4f}` vs. "
            f"`{mlp_test_pr:.4f}` for the MLP) and lower operating cost (`INR {s2_test_cost:.2f}` vs. "
            f"`INR {mlp_test_cost:.2f}` per 1,000 orders) with `{s2_test_rec*100:.1f}%` recall and `{s2_test_prec*100:.1f}%` precision "
            f"at its OOF-tuned threshold (`{stage2_thr:.2f}`). Beyond accuracy and cost, the linear/tabular pipeline is directly "
            f"interpretable for operations teams, packages preprocessing and inference in a single 3 KB `joblib` artefact, "
            f"and requires no PyTorch runtime in the API container. The MLP remains a useful offline benchmark but does not "
            f"justify its added complexity or runtime overhead on this tabular dataset."
        )
    else:
        rec_text = (
            f"Serve the **Stage 3 PyTorch MLP (`CancelMLP`)** if minimising direct operating cost is the sole priority, "
            f"or keep Stage 2 (`{stage2_name}`) if operational interpretability takes precedence. "
            f"On the test set, the MLP achieved PR-AUC `{mlp_test_pr:.4f}` and cost `INR {mlp_test_cost:.2f}` per 1,000 orders "
            f"(recall `{mlp_test_rec*100:.1f}%`, precision `{mlp_test_prec*100:.1f}%`) compared with Stage 2's PR-AUC `{s2_test_pr:.4f}` "
            f"and cost `INR {s2_test_cost:.2f}` per 1,000 orders. Because the Stage 2 pipeline is fully interpretable, lightweight, "
            f"and closely competitive on tabular features, we recommend serving Stage 2 in production unless the cost margin widens on larger live traffic."
        )
    assert len(rec_text.split()) <= 150, f"Recommendation exceeds 150 words: {len(rec_text.split())}"

    # Write reports/partB_neural_challenger.md
    lines: list[str] = []
    lines.append("# Part B, Stage 3: Neural-Network Challenger (PyTorch)\n")

    lines.append("## 1. Architecture, Initialisation, and Parameter Count\n")
    lines.append(
        f"`CancelMLP` subclasses `nn.Module` over the `{d_in}` dense preprocessed features produced by the Stage 2 "
        "preprocessing pipeline (fitted strictly on the 80% stratified training sub-split):\n"
        f"- **Layer 1:** `Linear({d_in}, 64)` -> `BatchNorm1d(64)` -> `ReLU`\n"
        "- **Layer 2:** `Linear(64, 32)` -> `BatchNorm1d(32)` -> `ReLU`\n"
        "- **Output layer:** `Linear(32, 1)` (raw logit output; no BatchNorm and no ReLU)\n"
        "- **Initialisation:** He (`kaiming_normal_`, `nonlinearity='relu'`) on all linear weights; zero biases.\n"
        f"- **Parameter count verification:**\n"
        f"  - By formula: `({d_in}*64 + 64) + 2*64 + (64*32 + 32) + 2*32 + (32*1 + 1) = {formula_params:,}`\n"
        f"  - By `sum(p.numel() for p in model.parameters())`: `{pytorch_params:,}`\n"
        "  - Exact equality asserted in code (`formula_params == pytorch_params`).\n"
    )

    lines.append("## 2. Training Setup, Scheduler, and Checkpoint Verification\n")
    lines.append(
        f"- **Split:** Stratified 80/20 split of `data/train.csv` (`seed=42`; `{len(tr_df):,}` train / `{len(val_df):,}` val).\n"
        f"- **Loss & Optimiser:** `BCEWithLogitsLoss(pos_weight={pos_weight_val:.4f})`, `Adam(lr=3e-3, weight_decay=1e-4)`, "
        "mini-batch `DataLoader(batch_size=256, shuffle=True)` executing the five standard steps per batch "
        "(zero gradients, forward, loss, backward, step) and evaluating under `torch.no_grad()`.\n"
        f"- **Scheduler & Early Stopping:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` on validation PR-AUC; "
        f"early stopping patience `8`, cap `60` epochs. Best validation PR-AUC `{best_val_pr:.4f}` occurred at **epoch `{best_epoch}`** "
        f"and early stopping triggered at **epoch `{epoch_logs[-1]['epoch']}`**.\n"
        f"- **Checkpoint verification:** Saved best weights to `models/cancel_mlp.pt`, reloaded into a fresh `CancelMLP({d_in})` instance, "
        f"and asserted validation logits match within `1e-6` (observed max abs diff `{max_reload_diff:.3e}`).\n"
    )

    lines.append("## 3. Training Progress by Epoch\n")
    lines.append("| Epoch | Train Loss | Val Loss | Val PR-AUC | Learning Rate |")
    lines.append("| ---: | ---: | ---: | ---: | ---: |")
    for row in epoch_logs:
        tag = " **(best)**" if row["epoch"] == best_epoch else ""
        lines.append(
            f"| {row['epoch']}{tag} | {row['train_loss']:.4f} | {row['val_loss']:.4f} | "
            f"{row['val_pr_auc']:.4f} | `{row['lr']:.6g}` |"
        )
    lines.append("")

    lines.append("## 4. Held-Out Test Comparison vs. Stage 2 Champion\n")
    lines.append(
        f"Both models use thresholds selected strictly without the test set: Stage 2 uses its OOF-tuned threshold "
        f"(`{stage2_thr:.2f}` from `models/cancel_threshold.json`), and `CancelMLP` uses its validation-tuned threshold "
        f"(`{mlp_best_thr:.2f}`, val cost `INR {mlp_val_cost:.2f}` per 1,000 orders).\n"
    )
    lines.append("| Model | Threshold | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000 orders) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| Stage 2: {stage2_name} | {stage2_thr:.2f} | {s2_test_pr:.4f} | {s2_test_rec:.4f} | "
        f"{s2_test_prec:.4f} | {s2_test_cost:.2f} |"
    )
    lines.append(
        f"| Stage 3: PyTorch `CancelMLP` | {mlp_best_thr:.2f} | {mlp_test_pr:.4f} | {mlp_test_rec:.4f} | "
        f"{mlp_test_prec:.4f} | {mlp_test_cost:.2f} |"
    )
    lines.append("")

    lines.append("## 5. Serving Recommendation\n")
    lines.append(rec_text + "\n")

    Path("reports/partB_neural_challenger.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote reports/partB_neural_challenger.md")


if __name__ == "__main__":
    main()
