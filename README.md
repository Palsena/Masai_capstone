Order Intelligence Platform
Project Overview
Zomato2 is an AI-powered food delivery analytics and demonstration platform developed as a machine learning capstone project.

It combines data analysis, predictive modelling, customer intelligence, anomaly detection, restaurant recommendations, AI customer support and model deployment.

Project status: Parts A–E

This is a local capstone demonstration using project datasets and trained models. Predictions are estimates, not live Zomato operational data.

Main Features
ETA prediction using machine learning.
Order cancellation risk prediction.
Customer segmentation.
Anomaly detection.
Restaurant recommendations.
AI customer support using Groq and ChromaDB.
FastAPI prediction and support endpoints.
Streamlit intelligence dashboard.
Docker-based API deployment.
Model monitoring and drift detection.
Fairness, privacy and human oversight documentation.
Technology Stack
Area	Technology
Language	Python
Data analysis	Pandas, NumPy
Machine learning	Scikit-learn
Deep learning	PyTorch
Dashboard	Streamlit
API	FastAPI
API server	Uvicorn
AI support	Groq
Retrieval	ChromaDB
Testing	Pytest, FastAPI TestClient
Deployment	Docker
Version control	Git and GitHub

Quick Start: Setup & Running the API
Run these commands from the repository root:
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# 2. Install pinned dependencies (CPU-only PyTorch)
pip install -r requirements.txt

# 3. Rebuild the local ChromaDB vector index (required for /support/ask)
PYTHONPATH=. python scripts/partD_build_index.py

# 4. Start the FastAPI server
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000

├── README.md
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── app/
│   ├── assistant.py         # Local LLM wrapper, triage, 4-mode retrieval, grounded QA & judge
│   └── main.py              # FastAPI application (6 endpoints + Pydantic validation)
├── src/
│   ├── cleaning.py          # Part A cleaning pipeline, assertions, split, outliers & imputation
│   └── features.py          # Shared build_features(), preprocessing & canonical ETA val split
├── guardrails/
│   ├── input_guard.py       # 2-level prompt-injection guard & harmful-content policy
│   └── output_guard.py      # PII masking & allow-listed domain link filter
├── mlops/
│   ├── pipeline_gates.py    # Data, model, and output release gates (non-zero exit on fail)
│   ├── monitoring.py        # Counters, rolling cancel-flag gauge, latency & JSONL logger
│   └── drift.py             # KS test & PSI drift detection (numeric + categorical weather)
├── scripts/
│   ├── partA_clean_and_audit.py
│   ├── partB_eta.py
│   ├── partB_cancel.py
│   ├── partB_neural.py
│   ├── partC_customer_intelligence.py
│   ├── partD_build_index.py
│   ├── partD_support_assistant.py
│   └── partE_serving_and_responsible_ai.py
├── tests/
│   └── api_checks.py        # Plain-assert API parity, 422, and injection refusal suite
├── prompts/                 # triage_zero_shot, triage_few_shot, rag_answer, judge_rubric
├── models/                  # eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt
├── experiments/
│   └── experiment_log.csv   # 16 tracked Part B Stage 1 runs with SHA-256 data_version
├── reports/                 # partA–partE Markdown reports (text & tables only)
├── docs/                    # verification_log.md, model cards, decisions.md
├── data/                    # generate_data.py, 8 raw outputs, train/test CSVs, oos_questions.json
├── logs/                    # Gitignored runtime JSONL prediction logs
└── chroma_store/            # Gitignored persisted ChromaDB cosine index

Other Data Files

data/generate_data.py: Deterministic synthetic data generator (seed 2026) creating all 8 raw files.

data/restaurants.csv: 240 restaurants (restaurant_id, cuisine, rating, avg_prep_min, price_tier).

data/customers.csv: 1,800 customers across 3 latent segments (customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share).

data/anomaly_truth.csv: Ground-truth order_id list of the 120 injected extreme-basket anomalies.

data/interactions.csv: 19,694 user-restaurant ratings (user_id, restaurant_id, rating) over 3,000 panel users (distinct from customers.csv) and 80 restaurants (~91.79% sparse).

data/tickets.csv: 600 support tickets (ticket_id, text, category) across 6 balanced categories.

data/help_center.json: 18 synthetic platform policy documents (doc_id, text).

data/golden_set.json: 16 policy evaluation questions paired with expected_doc_id.

data/oos_questions.json: 8 out-of-scope questions (4 near-domain, 4 far-domain) for threshold calibration.

data/train.csv / data/test.csv: Stratified 80/20 split (seed=42) with is_value_outlier added from train-only IQR fences; missing values preserved for cross-validation pipelines.

data/train_imputed.csv / data/test_imputed.csv: Imputed copies using train-only medians and weather mode (0 missing values).

Security & Reproducibility Notes

Never load untrusted .joblib / pickle files: joblib uses Python pickle, which can execute arbitrary code during deserialisation. Verify model hashes against the reports before deployment.

No secrets committed: No API keys, tokens, or credentials are required or stored anywhere in this repository.

Strict text-only deliverables: All code is plain .py modules, and all reports and verification evidence are Markdown tables and prose with no notebooks or images.
