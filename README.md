<div align="center">

# 🚀 CI/CD Failure Prediction Platform

### AI-Powered Pipeline Failure Detection & Automated Remediation

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-ff4b4b?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-ff6600?style=flat-square)](https://xgboost.readthedocs.io)
[![Groq](https://img.shields.io/badge/Groq-Llama%203.3-f55036?style=flat-square)](https://groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

An intelligent, enterprise-grade Streamlit web application that predicts CI/CD pipeline failures using **XGBoost ML** and generates actionable fix suggestions using **Groq Llama 3.3**. Fully explainable AI with SHAP-driven feature importances, severity scoring, risk assessment, deployment gates, and a real-time analytics dashboard.

</div>

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **ML Failure Prediction** | XGBoost classifier — predicts `PASS` / `FAIL` with confidence % |
| 🔍 **Explainable AI (XAI)** | SHAP-based feature importance — no black-box decisions |
| 🦙 **LLM Fix Engine** | Groq API (Llama 3.3-70b) — 3–5 numbered, actionable remediation steps |
| 📊 **Confidence & Risk Gauges** | Plotly gauge charts for confidence and deployment risk scores |
| 🚦 **Deployment Gate** | Automatic block/allow decision based on composite risk threshold |
| 🧠 **Root Cause Analysis** | Structured root cause detection per failure category |
| ⚠️ **Severity Scoring** | Multi-dimensional severity assessment (0–100 scale) |
| 📁 **History Tracking** | All predictions saved to `data/history.csv` |
| 🔄 **Live Retraining** | One-click retrain with accumulated history data |
| 📈 **Analytics Dashboard** | Pie chart + trend line from prediction history |
| ✅ **Input Validation** | Rejects non-CI/CD inputs before prediction |

---

## 🏗️ Architecture

```
Raw Log Input
     │
     ▼
┌─────────────┐    invalid    ┌─────────────────────────┐
│  Validator  │──────────────▶│  Error Message to User  │
└─────────────┘               └─────────────────────────┘
     │ valid
     ▼
┌──────────────────┐
│ Feature Extractor│  →  7 numerical features from log text
└──────────────────┘
     │
     ▼
┌──────────────────┐
│  XGBoost Model   │  →  PASS / FAIL + class probabilities
└──────────────────┘
     │
     ├─── PASS ──────────────────────────────────────────────────▶ Pass Card
     │
     └─── FAIL ─────┬──────────────────────────────────────────▶ Fail Card
                    │
                    ├── Severity Analyzer  →  Severity Score + Level
                    │
                    ├── Risk Scorer        →  Risk Score + Deployment Gate
                    │
                    ├── Root Cause Analyzer→  Root cause + Affected Components
                    │
                    ├── SHAP Explainer     →  Feature importance chart
                    │
                    └── Groq LLM Engine   →  3-5 Actionable Fix Steps
                                                        │
                                                        ▼
                                              History CSV → Dashboard
```

---

## 🧠 ML Features Extracted from Logs

| Feature | Extraction Method |
|---|---|
| `error_count` | Count of "error" / "ERROR" keyword occurrences |
| `dependency_error` | 1 if module-not-found / ImportError pattern detected |
| `test_failed` | 1 if test + fail / assertion error pattern found |
| `timeout` | 1 if timeout / timed out keyword detected |
| `build_failed` | 1 if build / compilation failure pattern found |
| `commit_size` | Extracted integer from log, default 200 |
| `build_time` | Extracted integer (minutes) from log, default 7 |

---

## 📁 Project Structure

```
cicd-failure-predictor/
├── 📂 data/
│   ├── dataset.csv              # 200+ synthetic training samples
│   └── history.csv              # Auto-created on first prediction
│
├── 📂 models/
│   ├── model.pkl                # Trained XGBoost model (auto-generated)
│   └── .gitkeep                 # Preserves folder in version control
│
├── 📂 src/
│   ├── __init__.py
│   ├── feature_extractor.py     # Log text → 7 numeric features
│   ├── validator.py             # Input validation (rejects non-CI/CD logs)
│   ├── predictor.py             # Load model, predict, class probabilities
│   ├── llm_engine.py            # Groq API integration (Llama 3.3-70b)
│   ├── pipeline.py              # Orchestrates the full analysis pipeline
│   ├── risk_scorer.py           # Risk score + deployment gate logic
│   ├── severity_analyzer.py     # Severity level + score computation
│   ├── root_cause_analyzer.py   # Root cause detection per failure type
│   ├── shap_explainer.py        # SHAP feature importance computation
│   └── training_logs.py         # Canonical log templates for demo
│
├── 📂 scripts/
│   ├── train_model.py           # Dataset generation + XGBoost training
│   ├── e2e_test.py              # End-to-end smoke test
│   ├── validate_app_integration.py  # Integration validation
│   └── validate_predictions.py  # Prediction output validation
│
├── 📂 tests/
│   ├── __init__.py
│   ├── test_feature_extractor.py
│   ├── test_pipeline.py
│   ├── test_predictor.py
│   └── test_validator.py
│
├── app.py                       # Streamlit main application (Enterprise Dashboard)
├── train_model.py               # Quick-start training entry point
├── requirements.txt             # Python package dependencies
├── setup_env.ps1                # PowerShell setup automation script
├── .env.example                 # Environment variables template
└── .gitignore
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| **UI Framework** | [Streamlit](https://streamlit.io) ≥ 1.32 |
| **ML Model** | [XGBoost](https://xgboost.readthedocs.io) ≥ 2.0 (binary + multiclass classification) |
| **Explainability** | [SHAP](https://shap.readthedocs.io) ≥ 0.43 |
| **LLM Inference** | [Groq API](https://console.groq.com) — Llama 3.3-70b-versatile (free tier) |
| **Data Processing** | [Pandas](https://pandas.pydata.org) ≥ 2.0, [NumPy](https://numpy.org) ≥ 1.26 |
| **Visualization** | [Plotly](https://plotly.com) ≥ 5.18 |
| **Model Persistence** | [joblib](https://joblib.readthedocs.io) ≥ 1.3 |
| **Secrets Management** | [python-dotenv](https://pypi.org/project/python-dotenv/) ≥ 1.0 |
| **ML Utilities** | [scikit-learn](https://scikit-learn.org) ≥ 1.4 |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- A free [Groq API key](https://console.groq.com) (for LLM fix suggestions)

---

### 1. Clone the Repository

```bash
git clone https://github.com/shubhamgauswami/cicd-failure-predictor.git
cd cicd-failure-predictor
```

### 2. Create & Activate a Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Your API Key

```bash
# Copy the template
cp .env.example .env          # macOS/Linux
copy .env.example .env        # Windows

# Edit .env and add your Groq API key:
# GROQ_API_KEY=gsk_your_real_key_here
```

Get a **free** Groq API key at: [https://console.groq.com](https://console.groq.com)

### 5. Train the Model

```bash
python scripts/train_model.py
# or
python train_model.py
```

This generates `models/model.pkl` from the synthetic dataset in `data/dataset.csv`.

### 6. Launch the Application

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

---

## 🖥️ Usage

1. **Load a sample log** — use the sidebar buttons (Healthy, Dependency, Build, Test, Timeout, Config) to load pre-built canonical log templates.
2. **Paste your own log** — drop any raw CI/CD build/test/deploy log into the text area.
3. **Click "Analyze Pipeline"** — the system runs:
   - Feature extraction
   - XGBoost prediction with confidence %
   - Severity + risk scoring
   - Deployment gate decision
   - Root cause analysis
   - SHAP feature importance
   - Groq LLM fix suggestions (requires API key)
4. **Review the dashboard** — KPI metrics, prediction card, gauges, analysis panels, remediation steps, and best practices.
5. **Retrain** — after accumulating predictions in history, click "Retrain Model" in the Analytics section.

---

## 🔒 Security

- **`.env` is excluded from version control** via `.gitignore`.
- API keys are **never** hardcoded in source files.
- Use `.env.example` as a template — never commit real keys.
- For production deployments, use a secrets manager (e.g., AWS Secrets Manager, HashiCorp Vault, Streamlit Cloud Secrets).

---

## 🧪 Running Tests

```bash
# Run all unit tests
pytest tests/ -v

# Run a specific test file
pytest tests/test_feature_extractor.py -v

# Run end-to-end smoke test
python scripts/e2e_test.py
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Commit your changes: `git commit -m "feat: add your feature"`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">

Built with ❤️ using Python, XGBoost, and Groq Llama 3.3

</div>
