# 🚀 AI Career Intelligence & Placement Coach
### VS Code · Python 3.12 · Gradio · Groq · LangGraph · FAISS

---

## 📁 Project Structure

```
ai_career_coach/
├── app.py                  ← 🚀 MAIN ENTRY POINT (run this)
├── config.py               ← All settings loaded from .env
├── requirements.txt        ← All dependencies
├── .env                    ← Your API keys (copy from .env.example)
├── setup.py                ← Environment verification script
├── .gitignore
│
├── modules/
│   ├── __init__.py
│   ├── data_engine.py      ← Dataset generation + ML preprocessing
│   ├── career_tools.py     ← Resume parser, ATS engine, JD analyzer,
│   │                          skill gap, salary predictor, role predictor
│   └── ml_engine.py        ← ML tournament, RAG system, LangGraph agents,
│                              interview/roadmap/cover letter/LinkedIn generators
│
├── utils/
│   ├── __init__.py
│   └── helpers.py          ← GroqLLM wrapper, ConversationManager, Timer, utilities
│
├── data/                   ← Auto-created on first run
│   ├── raw/                ← jobs_salary.csv, resumes_ats.csv, skills_demand.csv
│   └── processed/
│
├── models_store/           ← Auto-created on first run
│   ├── ml/                 ← salary_model.pkl, role_model.pkl, ats_model.pkl
│   └── preprocessor.pkl
│
├── faiss_index/            ← Auto-created on first run
│   ├── index.faiss
│   └── chunks.pkl
│
├── reports/                ← Generated reports (PDF, HTML, MD)
├── uploads/                ← User-uploaded resume files
└── cache/                  ← Session cache
```

---

## ⚡ Quick Start

### 1. Clone / Download the project
```bash
git clone <repo-url>
cd ai_career_coach
```

### 2. Create a virtual environment (Python 3.12)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3.12 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download spaCy model
```bash
python -m spacy download en_core_web_sm
```

### 5. Install Tesseract OCR *(optional — for image-based resume parsing)*
| OS | Command |
|----|---------|
| **Windows** | Download installer from [UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) |
| **macOS** | `brew install tesseract` |
| **Ubuntu/Debian** | `sudo apt-get install tesseract-ocr` |

### 6. Configure your API key
```bash
# Copy the example env file
cp .env .env.backup   # keep a backup

# Edit .env and set your Groq key:
GROQ_API_KEY=gsk_your_actual_key_here
```
Get a **free** Groq key at [https://console.groq.com](https://console.groq.com)
*(Free tier: 30 requests/min, no credit card required)*

### 7. Verify setup
```bash
python setup.py
```

### 8. Launch the app
```bash
python app.py
```

Open **http://127.0.0.1:7860** in your browser.

---

## 🎨 App Features (8 Tabs)

| Tab | What It Does |
|-----|-------------|
| 📄 **Resume Analyzer** | Upload PDF/DOCX/TXT → Full analysis → ATS score, skill gap, salary, roles |
| 🤖 **AI Chatbot** | Multi-agent RAG Q&A (Groq + LangGraph + FAISS) |
| 💰 **Salary Predictor** | Form → ML prediction with 90% confidence interval |
| 🎤 **Interview Prep** | Generate personalized HR/Technical/Coding/System Design questions |
| 🗺️ **Career Roadmap** | LLM-generated 12-month action plan |
| ✉️ **Cover Letter** | Tailored letter in Professional/Startup/Creative style |
| 🔗 **LinkedIn** | AI-optimized headline, about, skills, keywords |
| 🌐 **Market Research** | DuckDuckGo search + LLM synthesis |

---

## ⚙️ Configuration (.env Reference)

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required)* | Your Groq API key |
| `PRIMARY_LLM_MODEL` | `llama3-70b-8192` | Main LLM (high quality) |
| `FAST_LLM_MODEL` | `llama3-8b-8192` | Fast LLM (agents use this) |
| `GRADIO_SHARE` | `False` | `True` = generate public URL |
| `GRADIO_PORT` | `7860` | Local port |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | `0.0.0.0` to expose on network |
| `DEBUG_MODE` | `False` | Show detailed errors in UI |
| `TESSERACT_PATH` | *(auto-detect)* | Path to Tesseract executable |

---

## 🚀 What Happens on First Run

The app auto-initialises everything:

1. **Data generation** (~10 seconds)
   - 5,000 realistic job/salary records
   - 2,000 resume quality records
   - Skills demand database

2. **ML model training** (~2–5 minutes, CPU)
   - 10–13 models per task (salary regression, role classification, ATS regression)
   - AutoML selects best model per task
   - Models saved to `models_store/ml/`

3. **RAG knowledge base** (~30 seconds)
   - 8 career knowledge documents embedded
   - FAISS index saved to `faiss_index/`

**Subsequent runs are instant** — everything is cached to disk.

---

## 🏗️ Architecture

```
User Browser
    ↓
Gradio UI (app.py)
    ↓
Handler Functions
    ├── Resume Parser (PyMuPDF / pdfplumber / Tesseract)
    ├── ATS Engine (6-dimension scoring)
    ├── JD Analyzer (TF-IDF + skill matching)
    ├── Skill Gap Analyzer (radar chart, priority matrix)
    ├── Salary Predictor (best ML model + CI)
    ├── Role Predictor (top-5 with probabilities)
    ├── RAG System (FAISS + SentenceTransformers + Groq)
    ├── Multi-Agent Graph (LangGraph: supervisor → 6 agents → reviewer)
    ├── Content Generators (interview, roadmap, cover letter, LinkedIn)
    └── Search Tool (DuckDuckGo + LLM synthesis)
```

---

## 🤖 Multi-Agent System (LangGraph)

The chatbot routes each query through a supervisor to the right specialist:

```
User Query
    ↓
Supervisor Agent (classifies intent)
    ↓
┌────────────────────────────────────────┐
│  resume_agent    → Resume critique     │
│  ats_agent       → ATS optimisation   │
│  interview_agent → Interview prep     │
│  learning_agent  → Skill roadmap      │
│  planner_agent   → Action plans       │
│  career_agent    → General advice     │  ← default
└────────────────────────────────────────┘
    ↓
Reviewer Agent (quality check + enhance)
    ↓
Final Answer
```

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| `GROQ_API_KEY` error | Set key in `.env`; get free key at console.groq.com |
| spaCy model missing | `python -m spacy download en_core_web_sm` |
| Tesseract not found | Install Tesseract and set `TESSERACT_PATH` in `.env` |
| Port 7860 in use | Change `GRADIO_PORT=7861` in `.env` |
| Slow first run | Normal — ML models are training (2–5 min). Cached after. |
| `langgraph` import error | `pip install langgraph==0.1.17` |
| TensorFlow warning | Safe to ignore — set `TF_CPP_MIN_LOG_LEVEL=3` in `.env` |
| FAISS error on Windows | `pip install faiss-cpu` (not `faiss-gpu`) |
| `catboost` install slow | Normal — takes 1–2 minutes to compile |

---

## 📊 ML Models Used

| Task | Models | Best Picker |
|------|--------|-------------|
| **Salary Regression** | Ridge, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost, KNN | Highest R² |
| **Job Role Classification** | Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost, SVM, KNN, Naive Bayes, Voting Ensemble | Highest F1 |
| **ATS Score Regression** | Same as salary | Highest R² |

---

## 🧠 Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | Groq API (LLaMA3-70B / LLaMA3-8B / Mixtral) |
| Agents | LangGraph StateGraph |
| RAG | FAISS + SentenceTransformers (`all-MiniLM-L6-v2`) |
| ML | XGBoost, LightGBM, CatBoost, Random Forest, Scikit-Learn |
| NLP | spaCy NER, NLTK, TF-IDF |
| Documents | PyMuPDF, pdfplumber, python-docx, Tesseract OCR |
| Explainability | SHAP, LIME |
| Search | DuckDuckGo Search API |
| UI | Gradio 4.x |
| Config | python-dotenv |
| Retry | tenacity |

---

## 📝 Notes for Python 3.12

- TensorFlow 2.16.1 is the minimum version supporting Python 3.12
- `tensorflow.keras` is now a separate package — already pinned in `requirements.txt`
- `catboost` may take longer to install on Python 3.12 due to compilation
- If `faiss-cpu` fails: `pip install faiss-cpu --no-cache-dir`
- For Apple Silicon (M1/M2): replace `faiss-cpu` with `faiss-cpu==1.7.4` if needed

---

*AI Career Intelligence Coach v1.0.0 | Python 3.12 | VS Code*
