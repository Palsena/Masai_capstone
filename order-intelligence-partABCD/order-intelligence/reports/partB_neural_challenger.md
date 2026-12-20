# Part B, Stage 3: Neural-Network Challenger (PyTorch)

## 1. Architecture, Initialisation, and Parameter Count

`CancelMLP` subclasses `nn.Module` over the `31` dense preprocessed features produced by the Stage 2 preprocessing pipeline (fitted strictly on the 80% stratified training sub-split):

* **Layer 1:** `Linear(31, 64)` -> `BatchNorm1d(64)` -> `ReLU`

* **Layer 2:** `Linear(64, 32)` -> `BatchNorm1d(32)` -> `ReLU`

* **Output layer:** `Linear(32, 1)` (raw logit output; no BatchNorm and no ReLU)

* **Initialisation:** He (`kaiming_normal_`, `nonlinearity='relu'`) on all linear weights; zero biases.

* **Parameter count verification:**

  * By formula: `(31*64 + 64) + 2*64 + (64*32 + 32) + 2*32 + (32*1 + 1) = 4,353`

  * By `sum(p.numel() for p in model.parameters())`: `4,353`

  * Exact equality asserted in code (`formula_params == pytorch_params`).

## 2. Training Setup, Scheduler, and Checkpoint Verification

* **Split:** Stratified 80/20 split of `data/train.csv` (`seed=42`; `7,654` train / `1,914` val).

* **Loss & Optimiser:** `BCEWithLogitsLoss(pos_weight=14.2774)`, `Adam(lr=3e-3, weight_decay=1e-4)`, mini-batch `DataLoader(batch_size=256, shuffle=True)` executing the five standard steps per batch (zero gradients, forward, loss, backward, step) and evaluating under `torch.no_grad()`.

* **Scheduler & Early Stopping:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` on validation PR-AUC; early stopping patience `8`, cap `60` epochs. Best validation PR-AUC `0.2604` occurred at **epoch `8`** and early stopping triggered at **epoch `16`**.

* **Checkpoint verification:** Saved best weights to `models/cancel_mlp.pt`, reloaded into a fresh `CancelMLP(31)` instance, and asserted validation logits match within `1e-6` (observed max abs diff `0.000e+00`).

## 3. Training Progress by Epoch

| Epoch | Train Loss | Val Loss | Val PR-AUC | Learning Rate | 
| ----- | ----- | ----- | ----- | ----- | 
| 1 | 1.2427 | 1.1344 | 0.1751 | `0.003` | 
| 2 | 1.0796 | 1.0960 | 0.2341 | `0.003` | 
| 3 | 1.0201 | 1.0883 | 0.2455 | `0.003` | 
| 4 | 0.9821 | 1.0820 | 0.2591 | `0.003` | 
| 5 | 0.9544 | 1.1115 | 0.2520 | `0.003` | 
| 6 | 0.9174 | 1.0983 | 0.2583 | `0.003` | 
| 7 | 0.8873 | 1.1315 | 0.2503 | `0.003` | 
| 8 **(best)** | 0.8598 | 1.1395 | 0.2604 | `0.003` | 
| 9 | 0.8326 | 1.1402 | 0.2578 | `0.003` | 
| 10 | 0.8028 | 1.2166 | 0.2446 | `0.003` | 
| 11 | 0.7774 | 1.2413 | 0.2418 | `0.003` | 
| 12 | 0.7483 | 1.3131 | 0.2391 | `0.003` | 
| 13 | 0.6944 | 1.3343 | 0.2342 | `0.0015` | 
| 14 | 0.6657 | 1.3441 | 0.2291 | `0.0015` | 
| 15 | 0.6494 | 1.3739 | 0.2288 | `0.0015` | 
| 16 | 0.6224 | 1.4194 | 0.2225 | `0.0015` | 

## 4. Held-Out Test Comparison vs. Stage 2 Champion

Both models use thresholds selected strictly without the test set: Stage 2 uses its OOF-tuned threshold (`0.11` from `models/cancel_threshold.json`), and `CancelMLP` uses its validation-tuned threshold (`0.67`, val cost `INR 5721.00` per 1,000 orders).

| Model | Threshold | Test PR-AUC | Test Recall | Test Precision | Test Cost (INR / 1,000 orders) | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| Stage 2: (a) Logistic Regression (default) | 0.11 | 0.2812 | 0.5159 | 0.2189 | 5625.00 | 
| Stage 3: PyTorch `CancelMLP` | 0.67 | 0.2708 | 0.5223 | 0.2092 | 5706.52 | 

## 5. Serving Recommendation

Serve the **Stage 2 model (`(a) Logistic Regression (default)`)** rather than the PyTorch MLP. On the held-out test set, Stage 2 delivers stronger ranking quality (PR-AUC `0.2812` vs. `0.2708` for the MLP) and lower operating cost (`INR 5625.00` vs. `INR 5706.52` per 1,000 orders) with `51.6%` recall and `21.9%` precision at its OOF-tuned threshold (`0.11`). Beyond accuracy and cost, the linear/tabular pipeline is directly interpretable for operations teams, packages preprocessing and inference in a single 3 KB `joblib` artefact, and requires no PyTorch runtime in the API container. The MLP remains a useful offline benchmark but does not justify its added complexity or runtime overhead on this tabular dataset.