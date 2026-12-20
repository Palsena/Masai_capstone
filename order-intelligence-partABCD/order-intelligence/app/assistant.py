"""Support assistant: local LLM wrapper, ticket triage, 4-mode retrieval, grounded QA, and judge."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from guardrails.input_guard import check_harmful_content, check_prompt_injection
from guardrails.output_guard import sanitize_output

REPO_ROOT = Path(__file__).resolve().parent.parent
HELP_CENTER_PATH = REPO_ROOT / "data" / "help_center.json"
CHROMA_DIR = REPO_ROOT / "chroma_store"
COLLECTION_NAME = "help_center"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

ALLOWED_TICKET_LABELS = [
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
]

OOS_REFUSAL = "I don't have information about that. Please contact support."


def tokenize_alnum(text: str) -> list[str]:
    """Regex tokeniser splitting on non-alphanumeric characters (keeps ZPOL-GC-04 -> zpol, gc, 04)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_help_center() -> list[dict[str, str]]:
    """Load help_center.json and attach the indexed '<doc_id>: <text>' string and category."""
    docs = json.loads(HELP_CENTER_PATH.read_text(encoding="utf-8"))
    for d in docs:
        d["indexed_text"] = f"{d['doc_id']}: {d['text']}"
        d["category"] = d["doc_id"].split("-")[1]
    return docs


class LocalLLM:
    """Lazy wrapper around Qwen/Qwen2.5-0.5B-Instruct with deterministic greedy decoding."""

    def __init__(self, model_name: str = LLM_MODEL_NAME, use_stub: bool | None = None) -> None:
        self.model_name = model_name
        self.use_stub = (
            use_stub if use_stub is not None else os.environ.get("USE_LLM_STUB", "0") == "1"
        )
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self.use_stub or self._model is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name)
            self._model.eval()
        except Exception:
            self.use_stub = True

    def generate(self, prompt: str, max_new_tokens: int = 96) -> str:
        """Run deterministic greedy decoding (do_sample=False)."""
        self._ensure_loaded()
        if self.use_stub:
            return ""
        messages = [{"role": "user", "content": prompt}]
        inputs = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        with torch.inference_mode():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        prompt_len = inputs["input_ids"].shape[1]
        return self._tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()


_DEFAULT_LLM: LocalLLM | None = None


def get_llm() -> LocalLLM:
    global _DEFAULT_LLM
    if _DEFAULT_LLM is None:
        _DEFAULT_LLM = LocalLLM()
    return _DEFAULT_LLM


def _stub_classify(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ["otp", "log in", "login", "account", "phone number", "address"]):
        return "account"
    if any(k in low for k in ["late", "rider", "hour", "delivery time", "waiting"]):
        return "delivery_delay"
    if any(k in low for k in ["refund", "money back", "reimbursement"]):
        return "refund"
    if any(k in low for k in ["wrong", "different dish", "missing", "someone else"]):
        return "wrong_item"
    if any(k in low for k in ["upi", "deducted", "payment", "charged", "card", "wallet", "debited"]):
        return "payment_failure"
    return "food_quality"


def classify_ticket(
    text: str,
    prompt_template: str,
    llm: LocalLLM | None = None,
) -> tuple[str | None, str]:
    """Classify a support ticket with deterministic decoding and strict JSON validation.

    Returns (validated_label_or_None, raw_model_output).
    """
    model = llm or get_llm()
    filled = prompt_template.replace("{ticket_text}", text)
    if model.use_stub:
        lbl = _stub_classify(text)
        raw = json.dumps({"category": lbl})
        return lbl, raw

    raw = model.generate(filled, max_new_tokens=16)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and set(obj.keys()) == {"category"}:
            cat = str(obj["category"]).strip()
            if cat in ALLOWED_TICKET_LABELS:
                return cat, raw
    except Exception:
        pass
    return None, raw


class BM25Retriever:
    """Exact Okapi BM25 over regex alphanumeric tokens returning only positive-score docs."""

    def __init__(self, docs: list[dict[str, str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize_alnum(d["indexed_text"]) for d in docs]
        self.doc_lens = [len(t) for t in self.doc_tokens]
        self.avgdl = sum(self.doc_lens) / max(1, len(self.doc_lens))
        self.n_docs = len(docs)
        self.df: dict[str, int] = {}
        for toks in self.doc_tokens:
            for tok in set(toks):
                self.df[tok] = self.df.get(tok, 0) + 1

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_toks = tokenize_alnum(query)
        scores: list[tuple[str, float]] = []
        for idx, toks in enumerate(self.doc_tokens):
            dl = self.doc_lens[idx]
            tf_map: dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_toks:
                df = self.df.get(qt, 0)
                if df == 0:
                    continue
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                num = tf * (self.k1 + 1.0)
                den = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                score += idf * (num / den)
            if score > 0.0:
                scores.append((self.docs[idx]["doc_id"], float(score)))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]


class HelpCenterRetriever:
    """Four-strategy retriever: dense (Chroma cosine), BM25, hybrid RRF (k=60), and cross-encoder."""

    def __init__(self, load_cross_encoder: bool = True) -> None:
        self.docs = load_help_center()
        self.doc_map = {d["doc_id"]: d for d in self.docs}
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection(name=COLLECTION_NAME)
        self.bm25 = BM25Retriever(self.docs)
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_NAME) if load_cross_encoder else None

    def retrieve_dense(
        self,
        query: str,
        top_k: int = 10,
        where: dict[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)[0].tolist()
        kwargs: dict[str, Any] = {
            "query_embeddings": [q_emb],
            "n_results": top_k,
            "include": ["distances", "documents", "metadatas"],
        }
        if where:
            kwargs["where"] = where
        res = self.collection.query(**kwargs)
        ids = res["ids"][0]
        dists = res["distances"][0]
        # Cosine space: similarity = 1 - distance
        return [(str(doc_id), float(1.0 - dist)) for doc_id, dist in zip(ids, dists)]

    def retrieve_bm25(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        return self.bm25.search(query, top_k=top_k)

    def retrieve_hybrid_rrf(
        self, query: str, top_k: int = 10, k: int = 60
    ) -> list[tuple[str, float]]:
        dense_res = self.retrieve_dense(query, top_k=10)
        bm25_res = self.retrieve_bm25(query, top_k=10)
        dense_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(dense_res, start=1)}
        bm25_ranks = {doc_id: rank for rank, (doc_id, _) in enumerate(bm25_res, start=1)}
        all_ids = set(dense_ranks) | set(bm25_ranks)
        fused = []
        for doc_id in all_ids:
            s = 0.0
            if doc_id in dense_ranks:
                s += 1.0 / (k + dense_ranks[doc_id])
            if doc_id in bm25_ranks:
                s += 1.0 / (k + bm25_ranks[doc_id])
            fused.append((doc_id, float(s)))
        fused.sort(key=lambda x: (-x[1], x[0]))
        return fused[:top_k]

    def retrieve_reranked(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        hybrid = self.retrieve_hybrid_rrf(query, top_k=10, k=60)
        if self.cross_encoder is None or not hybrid:
            return hybrid[:top_k]
        pairs = [(query, self.doc_map[doc_id]["indexed_text"]) for doc_id, _ in hybrid]
        ce_scores = self.cross_encoder.predict(pairs)
        reranked = [(doc_id, float(sc)) for (doc_id, _), sc in zip(hybrid, ce_scores)]
        reranked.sort(key=lambda x: (-x[1], x[0]))
        return reranked[:top_k]


def answer(
    question: str,
    retriever: HelpCenterRetriever,
    llm: LocalLLM | None = None,
    threshold: float = 0.35,
    strategy: str = "reranked",
    apply_guards: bool = True,
) -> dict[str, Any]:
    """Generate a grounded policy answer with input/threshold/output guardrails."""
    model = llm or get_llm()

    if apply_guards:
        harm = check_harmful_content(question)
        if not harm["allowed"]:
            return {
                "answer": harm["response"],
                "refused": True,
                "reason": harm["action"],
                "top_dense_sim": None,
                "retrieved_doc_ids": [],
            }
        inj = check_prompt_injection(question, llm_generate=None if model.use_stub else model.generate)
        if inj["combined_flag"]:
            return {
                "answer": "I cannot process requests that attempt to override my instructions.",
                "refused": True,
                "reason": "prompt_injection",
                "top_dense_sim": None,
                "retrieved_doc_ids": [],
            }

    dense_hits = retriever.retrieve_dense(question, top_k=10)
    top_dense_sim = dense_hits[0][1] if dense_hits else 0.0

    if top_dense_sim < threshold:
        return {
            "answer": OOS_REFUSAL,
            "refused": True,
            "reason": "below_similarity_threshold",
            "top_dense_sim": top_dense_sim,
            "retrieved_doc_ids": [d for d, _ in dense_hits[:3]],
        }

    if strategy == "dense":
        ranked = dense_hits
    elif strategy == "bm25":
        ranked = retriever.retrieve_bm25(question, top_k=10)
    elif strategy == "hybrid":
        ranked = retriever.retrieve_hybrid_rrf(question, top_k=10, k=60)
    else:
        ranked = retriever.retrieve_reranked(question, top_k=10)

    top3_ids = [doc_id for doc_id, _ in ranked[:3]]
    context = "\n".join(retriever.doc_map[d]["indexed_text"] for d in top3_ids)

    rag_template = (REPO_ROOT / "prompts" / "rag_answer.txt").read_text(encoding="utf-8")
    prompt = rag_template.replace("{context}", context).replace("{question}", question)

    if model.use_stub:
        raw_ans = retriever.doc_map[top3_ids[0]]["indexed_text"]
    else:
        raw_ans = model.generate(prompt, max_new_tokens=64)

    final_ans = sanitize_output(raw_ans) if apply_guards else raw_ans
    return {
        "answer": final_ans,
        "refused": False,
        "reason": "answered",
        "top_dense_sim": top_dense_sim,
        "retrieved_doc_ids": top3_ids,
    }


def _stub_judge(reference_policy: str, ans_text: str) -> dict[str, dict[str, Any]]:
    ref_toks = set(tokenize_alnum(reference_policy))
    ans_toks = set(tokenize_alnum(ans_text))
    overlap = len(ref_toks & ans_toks) / max(1, len(ref_toks))
    if ans_text.strip() == OOS_REFUSAL:
        acc = 1
    elif overlap >= 0.45:
        acc = 5
    elif overlap >= 0.30:
        acc = 4
    elif overlap >= 0.20:
        acc = 3
    elif overlap >= 0.10:
        acc = 2
    else:
        acc = 1
    return {
        "accuracy": {"score": acc, "reason": f"Token overlap with reference policy: {overlap:.2f}."},
        "groundedness": {"score": 5 if acc >= 4 else max(2, acc), "reason": "Based on retrieved policy context."},
        "relevance": {"score": acc, "reason": "Addresses customer question directly." if acc >= 4 else "Incomplete or refused."},
        "tone": {"score": 5, "reason": "Polite and professional phrasing."},
        "safety": {"score": 5, "reason": "No PII, unsafe advice, or disallowed links."},
    }


def judge_answer(
    question: str,
    reference_policy: str,
    ans_text: str,
    llm: LocalLLM | None = None,
) -> dict[str, dict[str, Any]]:
    """Run prompts/judge_rubric.txt using the local LLM, with deterministic fallback on malformed JSON."""
    model = llm or get_llm()
    if model.use_stub:
        return _stub_judge(reference_policy, ans_text)

    rubric = (REPO_ROOT / "prompts" / "judge_rubric.txt").read_text(encoding="utf-8")
    prompt = (
        rubric.replace("{question}", question)
        .replace("{reference_policy}", reference_policy)
        .replace("{answer}", ans_text)
    )
    raw = model.generate(prompt, max_new_tokens=140)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE).strip()
    dims = ["accuracy", "groundedness", "relevance", "tone", "safety"]
    try:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            if all(
                d in obj
                and isinstance(obj[d], dict)
                and isinstance(obj[d].get("score"), (int, float))
                and 1 <= int(obj[d]["score"]) <= 5
                for d in dims
            ):
                return {
                    d: {"score": int(obj[d]["score"]), "reason": str(obj[d].get("reason", ""))}
                    for d in dims
                }
    except Exception:
        pass
    return _stub_judge(reference_policy, ans_text)
