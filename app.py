from __future__ import annotations

# Windows DLL loading workaround: import torch before other C-extensions (like xgboost, lightgbm, catboost, faiss)
try:
    import torch
except ImportError:
    pass

import os
import sys
import warnings
import logging
import traceback
import datetime
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import streamlit as st

# ── Suppress noisy logs before anything else ─────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"]    = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"]   = "0"
os.environ["TOKENIZERS_PARALLELISM"]  = "false"
warnings.filterwarnings("ignore")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("langchain").setLevel(logging.ERROR)

# ── Project imports ───────────────────────────────────────────
from config import CONFIG
from utils  import fix_seeds, get_llm, ConversationManager, logger

from modules.data_engine  import (
    generate_job_salary_dataset, generate_resume_dataset,
    generate_skills_dataset, DataPreprocessor, TECH_SKILLS, ALL_SKILLS,
)
from modules.career_tools import (
    ResumeParser, ResumeData, ATSEngine, JDAnalyzer,
    SkillGapAnalyzer, SalaryPredictor, RolePredictor,
)
from modules.ml_engine import (
    MLTournament, RAGSystem, CAREER_KNOWLEDGE,
    build_agent_graph, AgentState, SearchTool,
    InterviewGenerator, RoadmapGenerator,
    CoverLetterGenerator, LinkedInOptimizer,
)

# ── Validate configuration ────────────────────────────────────
warns = CONFIG.validate()

# ── Create directories ────────────────────────────────────────
CONFIG.create_dirs()

# ── Fix seeds ─────────────────────────────────────────────────
fix_seeds(CONFIG.random_seed)


# ══════════════════════════════════════════════════════════════
# STEP 1: BUILD / LOAD DATASETS
# ══════════════════════════════════════════════════════════════
def _load_or_generate_data():
    raw_jobs    = os.path.join(CONFIG.data_dir, "raw", "jobs_salary.csv")
    raw_resumes = os.path.join(CONFIG.data_dir, "raw", "resumes_ats.csv")
    raw_skills  = os.path.join(CONFIG.data_dir, "raw", "skills_demand.csv")

    if os.path.exists(raw_jobs):
        df_jobs    = pd.read_csv(raw_jobs)
        df_resumes = pd.read_csv(raw_resumes)
        df_skills  = pd.read_csv(raw_skills)
    else:
        df_jobs    = generate_job_salary_dataset(5000, CONFIG.random_seed)
        df_resumes = generate_resume_dataset(2000, CONFIG.random_seed)
        df_skills  = generate_skills_dataset(CONFIG.random_seed)
        df_jobs.to_csv(raw_jobs,    index=False)
        df_resumes.to_csv(raw_resumes, index=False)
        df_skills.to_csv(raw_skills,  index=False)

    return df_jobs, df_resumes, df_skills


DF_JOBS, DF_RESUMES, DF_SKILLS = _load_or_generate_data()


# ══════════════════════════════════════════════════════════════
# STEP 2: BUILD / LOAD PREPROCESSOR & ML MODELS
# ══════════════════════════════════════════════════════════════
PREP_PATH   = os.path.join(CONFIG.models_dir, "preprocessor.pkl")
SAL_PATH    = os.path.join(CONFIG.models_dir, "ml", "salary_model.pkl")
ROLE_PATH   = os.path.join(CONFIG.models_dir, "ml", "role_model.pkl")
ATS_ML_PATH = os.path.join(CONFIG.models_dir, "ml", "ats_model.pkl")


def _train_models(df_jobs, df_resumes):
    """Full training pipeline — runs only once then caches to disk."""
    prep = DataPreprocessor(CONFIG.random_seed)
    df_j = prep.clean(df_jobs)
    df_r = prep.clean(df_resumes)
    df_j = prep.engineer_features(df_j)
    df_r = prep.engineer_features(df_r)

    # Salary
    X_tr_s, X_te_s, y_tr_s, y_te_s, sal_feats = prep.prepare_salary(df_j.copy())
    sal_t = MLTournament("regression", "Salary", CONFIG.random_seed)
    sal_t.run(X_tr_s, X_te_s, y_tr_s, y_te_s, skip_slow=True)
    sal_t.save_best(SAL_PATH)

    # Role
    X_tr_r, X_te_r, y_tr_r, y_te_r, role_feats, le_role = prep.prepare_role(df_j.copy())
    role_t = MLTournament("classification", "Role", CONFIG.random_seed)
    role_t.run(X_tr_r, X_te_r, y_tr_r, y_te_r, skip_slow=True)
    role_t.save_best(ROLE_PATH)

    # ATS
    X_tr_a, X_te_a, y_tr_a, y_te_a, ats_feats = prep.prepare_ats(df_r.copy())
    ats_t = MLTournament("regression", "ATS", CONFIG.random_seed)
    ats_t.run(X_tr_a, X_te_a, y_tr_a, y_te_a, skip_slow=True)
    ats_t.save_best(ATS_ML_PATH)

    prep.save(PREP_PATH)
    return prep, le_role


if os.path.exists(PREP_PATH) and os.path.exists(SAL_PATH):
    PREP    = DataPreprocessor.load(PREP_PATH)
    LE_ROLE = PREP.label_encoders.get("job_role")
else:
    PREP, LE_ROLE = _train_models(DF_JOBS, DF_RESUMES)

SAL_MODEL  = joblib.load(SAL_PATH)
ROLE_MODEL = joblib.load(ROLE_PATH)
ATS_MODEL  = joblib.load(ATS_ML_PATH)


# ══════════════════════════════════════════════════════════════
# STEP 3: INSTANTIATE ALL COMPONENTS
# ══════════════════════════════════════════════════════════════
# Core tools
RESUME_PARSER    = ResumeParser()
ATS_ENGINE       = ATSEngine()
JD_ANALYZER      = JDAnalyzer()
SKILL_GAP        = SkillGapAnalyzer()
SALARY_PREDICTOR = SalaryPredictor(SAL_MODEL, PREP, DF_JOBS)
ROLE_PREDICTOR   = RolePredictor(ROLE_MODEL, PREP, LE_ROLE) if LE_ROLE else None

# Generators
INTERVIEW_GEN    = InterviewGenerator()
ROADMAP_GEN      = RoadmapGenerator()
COVER_LETTER_GEN = CoverLetterGenerator()
LINKEDIN_OPT     = LinkedInOptimizer()
SEARCH_TOOL      = SearchTool(max_results=5)

# RAG System
RAG = RAGSystem()
if not RAG.load(CONFIG.faiss_dir):
    RAG.add_documents(CAREER_KNOWLEDGE, [f"career_kb_{i}" for i in range(len(CAREER_KNOWLEDGE))])
    RAG.save(CONFIG.faiss_dir)

# Multi-agent graph
AGENT_GRAPH = build_agent_graph(RAG)

# Global session state (one session per server process)
SESSION = ConversationManager()


# ══════════════════════════════════════════════════════════════
# STEP 4: SAMPLE RESUME & JD (for demo / fallback)
# ══════════════════════════════════════════════════════════════
SAMPLE_RESUME = """
Priya Sharma
priya.sharma@email.com | +1 (415) 555-0123
linkedin.com/in/priyasharma | github.com/priyasharma | San Francisco, CA

SUMMARY
Senior Data Scientist with 6+ years building ML pipelines and deploying deep learning models at scale.

SKILLS
Python, TensorFlow, PyTorch, Scikit-Learn, SQL, AWS, Docker, Kubernetes, Spark, Kafka, Airflow,
React, PostgreSQL, Git, LangChain, Machine Learning, Deep Learning, NLP, Computer Vision,
XGBoost, LightGBM, Pandas, NumPy, Statistics

EXPERIENCE
Senior Data Scientist — Google, 2021–Present
• Led team of 5 to build real-time recommendation engine serving 50M users
• Reduced model inference latency by 40% using TensorRT optimization
• Developed NLP pipeline processing 2M documents/day using BERT fine-tuning
• Increased CTR by 18% via A/B tested feature engineering improvements

Data Scientist — Uber, 2019–2021
• Built surge pricing ML models using XGBoost and feature store
• Deployed models on AWS SageMaker with 99.9% uptime
• Trained computer vision model for driver selfie verification (95% accuracy)

EDUCATION
M.S. Computer Science — Stanford University, 2019
B.Tech Information Technology — IIT Bombay, 2017

PROJECTS
• LLM-powered Career Coach: RAG chatbot using LangChain + FAISS
• Real-time Object Detection: YOLOv8 model deployed on edge device
• Sentiment Analysis API: BERT fine-tuned on 100K product reviews

CERTIFICATIONS
AWS Certified Machine Learning Specialty (2023)
TensorFlow Developer Certificate (2022)
Google Cloud Professional Data Engineer (2021)

ACHIEVEMENTS
• Best Paper Award — NeurIPS Workshop on Efficient ML, 2023
• Patent: US20230012345 — Adaptive ML Pipeline Optimization
• Kaggle Competitions Master (Top 1% ranking)
"""

SAMPLE_JD = """
Senior Machine Learning Engineer

We are looking for a Senior ML Engineer to join our AI team.

Required:
- 5+ years Machine Learning and Deep Learning experience
- Proficiency in Python, TensorFlow, PyTorch
- Experience with NLP, transformers, large language models
- MLOps, Docker, Kubernetes
- AWS or GCP cloud experience
- SQL and data pipeline experience
- Bachelor's or Master's degree in CS

Preferred:
- LangChain, LlamaIndex, RAG experience
- Spark and distributed computing
- Publications or open source contributions
"""


# ══════════════════════════════════════════════════════════════
# STEP 5: PIPELINE & UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════

def handle_resume_upload(resume_file_path: str | None, jd_text: str):
    """Full resume analysis pipeline."""
    try:
        # Parse resume
        if resume_file_path is not None:
            parsed = RESUME_PARSER.parse(resume_file_path)
        else:
            parsed = RESUME_PARSER.parse_text(SAMPLE_RESUME)

        # Store in session
        SESSION.resume_text = parsed.raw_text
        SESSION.resume_data = parsed.to_dict()
        RAG.add_documents([parsed.raw_text], ["user_resume"], show_progress=False)

        # JD
        jd  = jd_text.strip() if jd_text and jd_text.strip() else SAMPLE_JD
        SESSION.jd_text = jd
        jd_feats = JD_ANALYZER.extract_features(jd)

        # ATS
        ats_result = ATS_ENGINE.score(parsed, jd_feats.get("required_skills",[]))
        SESSION.ats_score = ats_result["total_score"]

        # Match
        match_result = JD_ANALYZER.compute_match(parsed, jd_feats)

        # Skill gap
        gap_result = SKILL_GAP.analyze(parsed, jd_feats, DF_SKILLS)
        SESSION.skill_gaps = gap_result

        # Salary prediction
        sal_inputs = {
            "job_role":  jd_feats.get("role_title","Data Scientist"),
            "exp_level": "Senior" if len(parsed.experience) >= 3 else "Mid",
            "years_exp": 5, "education": "Master",
            "city": "New York", "company": "MidSize Corp", "industry": "Tech",
            "num_skills": len(parsed.skills), "github_repos": 10,
            "has_python": "Python" in parsed.skills,
            "has_sql":    "SQL" in parsed.skills,
            "has_cloud":  any(c in parsed.skills for c in ["AWS","GCP","Azure"]),
            "has_ml":     any(m in parsed.skills for m in ["Machine Learning","Deep Learning"]),
            "has_docker": "Docker" in parsed.skills,
        }
        sal_result = SALARY_PREDICTOR.predict(sal_inputs)

        # Role predictions
        role_preds = ROLE_PREDICTOR.predict_top_n(sal_inputs, n=5) if ROLE_PREDICTOR else []

        # Build charts
        fig_ats   = ATS_ENGINE.plot_breakdown(ats_result)
        fig_radar = SKILL_GAP.plot_radar(gap_result, parsed.name or "Candidate")
        fig_sal   = _plot_salary_gauge(sal_result, sal_inputs["job_role"])
        fig_roles = _plot_roles(role_preds)
        fig_dash  = _build_dashboard(parsed, ats_result, gap_result, sal_result, match_result, role_preds)

        # Summary markdown
        summary = f"""## 👤 {parsed.name or 'Candidate'}
📧 {parsed.email} | 📞 {parsed.phone}

---

### 📊 Analysis Results

| Metric | Value |
|--------|-------|
| **ATS Score** | {ats_result['total_score']:.1f}/100 {ats_result['tier']} |
| **JD Match** | {match_result['match_percentage']:.1f}% |
| **Predicted Salary** | ${sal_result['predicted_salary']:,.0f} |
| **Salary Range (90% CI)** | ${sal_result['lower_bound']:,.0f} – ${sal_result['upper_bound']:,.0f} |
| **Market Percentile** | P{sal_result['percentile_rank']:.0f} |
| **Top Predicted Role** | {role_preds[0]['role'] if role_preds else 'N/A'} |
| **Skills Detected** | {len(parsed.skills)} |
| **Skill Gaps** | {gap_result['total_gaps']} missing required skills |

### 💡 Top ATS Improvements
"""
        for i, s in enumerate(ats_result["suggestions"][:5], 1):
            summary += f"\n{i}. {s}"

        summary += f"""

### 🎓 Skills Found
`{' · '.join(parsed.skills[:20])}`

### ⚡ Quick Win Skills to Add
`{' · '.join(g['skill'] for g in gap_result.get('quick_wins',[]))}`
"""
        return {
            "summary": summary,
            "fig_ats": fig_ats,
            "fig_radar": fig_radar,
            "fig_sal": fig_sal,
            "fig_roles": fig_roles,
            "fig_dash": fig_dash,
            "parsed": parsed,
            "ats_result": ats_result,
            "match_result": match_result,
            "gap_result": gap_result,
            "salary_result": sal_result,
            "role_preds": role_preds,
            "status": f"✅ Analysis complete for {parsed.name or 'Candidate'}"
        }
    except Exception as e:
        err = f"❌ Error: {str(e)}\n\n```\n{traceback.format_exc()}\n```"
        return {"error": err, "status": f"❌ {str(e)}"}


def handle_salary_predict(role, exp_level, years_exp, education, city,
                           company, industry, num_skills, github_repos,
                           has_python, has_sql, has_cloud, has_ml, has_docker):
    """Salary prediction from form inputs."""
    try:
        inp = {
            "job_role":role, "exp_level":exp_level, "years_exp":int(years_exp),
            "education":education, "city":city, "company":company, "industry":industry,
            "num_skills":int(num_skills), "github_repos":int(github_repos),
            "has_python":has_python, "has_sql":has_sql, "has_cloud":has_cloud,
            "has_ml":has_ml, "has_docker":has_docker,
        }
        result = SALARY_PREDICTOR.predict(inp)
        fig    = _plot_salary_gauge(result, role)
        md = f"""## 💰 Salary Prediction Results

| | |
|---|---|
| **Predicted Salary** | **${result['predicted_salary']:,.0f}** |
| 90% CI Range | ${result['lower_bound']:,.0f} – ${result['upper_bound']:,.0f} |
| Market Median | ${result['market_median']:,.0f} |
| Role Median | ${result['role_median']:,.0f} |
| vs Market | {result['vs_market']} |
| Market Percentile | **P{result['percentile_rank']:.0f}** |

> 💡 **Negotiation tip:** Open with the upper CI (${result['upper_bound']:,.0f}) as your first ask.
"""
        return md, fig
    except Exception as e:
        return f"❌ Error: {e}", None


def handle_interview_gen(target_role, company, interview_types):
    """Generate interview questions."""
    try:
        resume_data = SESSION.resume_data or RESUME_PARSER.parse_text(SAMPLE_RESUME).to_dict()
        type_map = {
            "HR & Culture":"hr", "Behavioral (STAR)":"behavioral",
            "Technical":"technical", "Coding":"coding", "System Design":"system",
        }
        selected = [type_map[t] for t in interview_types if t in type_map] or ["technical","behavioral"]
        qs = INTERVIEW_GEN.generate(resume_data, target_role, company, selected, n=5)
        out = f"## 🎤 Interview Prep: {target_role} @ {company}\n\n"
        for qt, questions in qs.items():
            out += f"### 📌 {qt.replace('_',' ').title()}\n"
            for i, q in enumerate(questions, 1):
                out += f"{i}. {q}\n\n"
        return out
    except Exception as e:
        return f"❌ Error: {e}"


def handle_roadmap(target_role, current_role):
    """Generate career roadmap."""
    try:
        resume_data = SESSION.resume_data or RESUME_PARSER.parse_text(SAMPLE_RESUME).to_dict()
        gap = SESSION.skill_gaps or {}
        if not gap:
            parsed  = RESUME_PARSER.parse_text(SAMPLE_RESUME)
            jd_f    = JD_ANALYZER.extract_features(SAMPLE_JD)
            gap     = SKILL_GAP.analyze(parsed, jd_f, DF_SKILLS)
        return ROADMAP_GEN.generate(resume_data, gap, target_role, current_role)
    except Exception as e:
        return f"❌ Error: {e}"


def handle_cover_letter(company, role, style, jd_text):
    """Generate cover letter."""
    try:
        resume_data = SESSION.resume_data or RESUME_PARSER.parse_text(SAMPLE_RESUME).to_dict()
        jd = (jd_text.strip() if jd_text and jd_text.strip()
              else SESSION.jd_text or SAMPLE_JD)
        return COVER_LETTER_GEN.generate(resume_data, jd, company, role, style.lower())
    except Exception as e:
        return f"❌ Error: {e}"


def handle_linkedin(target_role, company_type):
    """LinkedIn profile optimization."""
    try:
        resume_data = SESSION.resume_data or RESUME_PARSER.parse_text(SAMPLE_RESUME).to_dict()
        result = LINKEDIN_OPT.optimize(resume_data, target_role, company_type)
        out = "## 🔗 LinkedIn Profile Optimization\n\n"
        for section, content in result.items():
            out += f"### 📌 {section.title()}\n\n{content}\n\n---\n\n"
        return out
    except Exception as e:
        return f"❌ Error: {e}"


def handle_search(query):
    """Internet search with LLM synthesis."""
    try:
        result = SEARCH_TOOL.search_with_llm(query)
        out = f"## 🔍 Results: '{query}'\n\n{result['answer']}"
        if result.get("sources"):
            out += "\n\n**Sources:**\n" + "\n".join(f"- {s}" for s in result["sources"][:3])
        return out
    except Exception as e:
        return f"❌ Search error: {e}"


# ══════════════════════════════════════════════════════════════
# STEP 6: CHART HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════

def _plot_salary_gauge(result: dict, role: str = "") -> go.Figure:
    pred  = result["predicted_salary"]
    lower = result["lower_bound"]
    upper = result["upper_bound"]
    mkt   = result["market_median"]

    fig = make_subplots(rows=1, cols=2,
        specs=[[{"type":"indicator"},{"type":"bar"}]],
        subplot_titles=("Predicted Salary","Market Comparison"))
    fig.add_trace(go.Indicator(
        mode="gauge+number", value=pred,
        title={"text": f"{role} | P{result['percentile_rank']:.0f}"},
        number={"prefix":"$","valueformat":",.0f","font":{"size":26}},
        gauge={"axis":{"range":[0,400_000]},"bar":{"color":"#AB47BC"},
               "steps":[{"range":[lower,upper],"color":"rgba(171,71,188,0.2)"}],
               "threshold":{"line":{"color":"#FFD700","width":3},"value":mkt}},
    ), row=1, col=1)
    labels = ["Prediction","Role Median","Market Median","CI Lower","CI Upper"]
    values = [pred, result["role_median"], mkt, lower, upper]
    fig.add_trace(go.Bar(
        x=labels, y=values,
        marker_color=["#AB47BC","#4FC3F7","#FFD700","#EF5350","#4CAF50"],
        text=[f"${v:,.0f}" for v in values], textposition="outside",
    ), row=1, col=2)
    fig.update_layout(title=f"💰 {result['vs_market']}", template="plotly_dark",
                      height=420, showlegend=False)
    fig.update_yaxes(range=[0, upper*1.15], row=1, col=2)
    return fig


def _plot_roles(role_preds: list) -> go.Figure:
    if not role_preds:
        return go.Figure()
    roles = [p["role"] for p in role_preds]
    probs = [p["probability"] for p in role_preds]
    colors= ["#FFD700","#C0C0C0","#CD7F32","#4FC3F7","#AB47BC"]
    fig = go.Figure(go.Bar(
        x=probs[::-1], y=roles[::-1], orientation="h",
        marker_color=colors[::-1],
        text=[f"{p:.1f}%" for p in probs[::-1]], textposition="outside",
    ))
    fig.update_layout(title="🔭 Best-Fit Job Roles", template="plotly_dark",
                      height=350, xaxis=dict(range=[0,110]))
    return fig


def _build_dashboard(resume, ats, gap, salary, match, role_preds) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=3,
        specs=[
            [{"type":"indicator"},{"type":"indicator"},{"type":"indicator"}],
            [{"type":"bar"},{"type":"scatterpolar"},{"type":"bar"}],
        ],
        subplot_titles=("ATS Score","JD Match %","Salary Percentile",
                        "ATS Breakdown","Skill Coverage","Priority Gaps"),
        vertical_spacing=0.14, horizontal_spacing=0.08,
    )
    # Row 1: KPI gauges
    for col, (val, title, color) in enumerate([
        (ats["total_score"],           "ATS Score",         "#AB47BC"),
        (match["match_percentage"],    "JD Match %",        "#4FC3F7"),
        (salary["percentile_rank"],    "Salary Percentile", "#FFD700"),
    ], 1):
        fig.add_trace(go.Indicator(
            mode="gauge+number", value=val, title={"text":title},
            number={"suffix":"%","font":{"size":22}},
            gauge={"axis":{"range":[0,100]},"bar":{"color":color}},
        ), row=1, col=col)

    # Row 2 left: ATS breakdown
    bd = ats["breakdown"]
    fig.add_trace(go.Bar(
        x=[k.replace("_"," ").title() for k in bd],
        y=list(bd.values()),
        marker_color=["#4CAF50" if v>=70 else "#FFC107" if v>=45 else "#EF5350" for v in bd.values()],
        text=[f"{v:.0f}" for v in bd.values()], textposition="outside",
        showlegend=False,
    ), row=2, col=1)

    # Row 2 middle: Radar
    cats = list(gap["category_scores"].keys())
    sc   = list(gap["category_scores"].values())
    cats_p = cats + [cats[0]]; sc_p = sc + [sc[0]]
    fig.add_trace(go.Scatterpolar(r=[100]*len(cats_p), theta=cats_p,
        fill="toself", fillcolor="rgba(255,255,255,0.03)",
        line=dict(color="rgba(255,255,255,0.15)"), showlegend=False), row=2, col=2)
    fig.add_trace(go.Scatterpolar(r=sc_p, theta=cats_p, fill="toself",
        fillcolor="rgba(79,195,247,0.2)", line=dict(color="#4FC3F7",width=2),
        showlegend=False), row=2, col=2)

    # Row 2 right: Priority gaps
    pg = gap.get("priority_gaps",[])[:6]
    if pg:
        fig.add_trace(go.Bar(
            x=[g["demand_score"] for g in pg[::-1]],
            y=[g["skill"] for g in pg[::-1]],
            orientation="h",
            marker_color=["#EF5350" if g["demand_score"]>=80 else "#FFA726" for g in pg[::-1]],
            showlegend=False,
        ), row=2, col=3)

    fig.update_layout(
        title=f"<b>🚀 Career Analytics Dashboard</b> — {resume.name or 'Candidate'}",
        template="plotly_dark", height=800, paper_bgcolor="#0d1117",
        title_font_size=18, margin=dict(t=100,b=30,l=30,r=30),
    )
    fig.update_polars(radialaxis=dict(visible=True, range=[0,100],
                                      gridcolor="rgba(255,255,255,0.1)"))
    return fig


# ══════════════════════════════════════════════════════════════
# STEP 7: STREAMLIT UI
# ══════════════════════════════════════════════════════════════

# Set Streamlit Page Config
st.set_page_config(
    page_title="AI Career Intelligence & Placement Coach",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium dark-themed styling
st.markdown("""
<style>
    /* Premium dark mode styling */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #AB47BC, #4FC3F7, #FFD700);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-top: 0.5rem;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #8b949e;
        font-size: 1.05rem;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .badge-container {
        display: flex;
        justify-content: center;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 2rem;
    }
    .badge-item {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.82em;
        font-weight: 600;
    }
    /* Streamlit Sidebar style overrides */
    section[data-testid="stSidebar"] {
        background-color: #161b22 !important;
        border-right: 1px solid #30363d !important;
    }
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] label {
        color: #e6edf3 !important;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown('<h1 class="main-header">🚀 AI Career Intelligence & Placement Coach</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Resume Analysis · ATS Scoring · Salary Prediction · Interview Prep · RAG Q&A · Multi-Agent AI</p>', unsafe_allow_html=True)

# Tech Badges
st.markdown("""
<div class="badge-container">
    <span class="badge-item" style="border-color:#AB47BC;color:#AB47BC">🤖 Groq LLaMA3</span>
    <span class="badge-item" style="border-color:#4FC3F7;color:#4FC3F7">🔍 FAISS RAG</span>
    <span class="badge-item" style="border-color:#FFD700;color:#FFD700">🕸️ LangGraph</span>
    <span class="badge-item" style="border-color:#4CAF50;color:#4CAF50">📊 XGBoost/LightGBM</span>
    <span class="badge-item" style="border-color:#EF5350;color:#EF5350">🧠 TensorFlow DNN</span>
</div>
""", unsafe_allow_html=True)

# Initialize Session State
if "resume_analyzed" not in st.session_state:
    st.session_state.resume_analyzed = False
if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "salary_pred_md" not in st.session_state:
    st.session_state.salary_pred_md = None
if "salary_pred_fig" not in st.session_state:
    st.session_state.salary_pred_fig = None
if "salary_role_fig" not in st.session_state:
    st.session_state.salary_role_fig = None
if "interview_prep_out" not in st.session_state:
    st.session_state.interview_prep_out = None
if "roadmap_out" not in st.session_state:
    st.session_state.roadmap_out = None
if "cover_letter_out" not in st.session_state:
    st.session_state.cover_letter_out = None
if "linkedin_out" not in st.session_state:
    st.session_state.linkedin_out = None
if "market_search_out" not in st.session_state:
    st.session_state.market_search_out = None

# Sidebar Controls
st.sidebar.header("📁 Upload Center")
uploaded_file = st.sidebar.file_uploader(
    "📎 Upload Resume",
    type=["pdf", "docx", "txt", "png", "jpg", "jpeg"],
    help="Support PDF, DOCX, TXT, or Image files"
)
jd_input = st.sidebar.text_area(
    "📋 Job Description (optional)",
    placeholder="Paste JD here...",
    height=200
)

# Sidebar Action buttons
col_run, col_reset = st.sidebar.columns(2)
run_btn = col_run.button("🔍 Analyze", use_container_width=True)
reset_btn = col_reset.button("🗑️ Reset", use_container_width=True)

if reset_btn:
    st.session_state.resume_analyzed = False
    st.session_state.analysis_results = None
    st.session_state.chat_history = []
    st.session_state.salary_pred_md = None
    st.session_state.salary_pred_fig = None
    st.session_state.salary_role_fig = None
    st.session_state.interview_prep_out = None
    st.session_state.roadmap_out = None
    st.session_state.cover_letter_out = None
    st.session_state.linkedin_out = None
    st.session_state.market_search_out = None
    st.rerun()

if run_btn:
    with st.sidebar.status("Processing resume...", expanded=True) as status_box:
        file_path = None
        if uploaded_file is not None:
            file_path = os.path.join(CONFIG.uploads_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            status_box.update(label="File saved. Parsing content...", state="running")
        else:
            status_box.update(label="No file uploaded. Parsing sample resume...", state="running")
        
        results = handle_resume_upload(file_path, jd_input)
        if "error" in results:
            status_box.update(label="Error occurred!", state="error")
            st.sidebar.error(results["error"])
        else:
            st.session_state.resume_analyzed = True
            st.session_state.analysis_results = results
            status_box.update(label="Analysis complete!", state="complete")
            st.rerun()

# Tabs Layout
tab_dashboard, tab_chatbot, tab_predictors, tab_roadmap, tab_interview, tab_placement, tab_market = st.tabs([
    "📊 Dashboard & ATS",
    "🤖 AI Career Chatbot",
    "💰 Interactive Predictors",
    "🎓 Skill Gap & Roadmap",
    "🎤 Interview Prep",
    "✉️ Placement Materials",
    "🌐 Market Research"
])

# ── TAB 1: DASHBOARD & ATS ─────────────────────────
with tab_dashboard:
    if not st.session_state.resume_analyzed:
        st.info("💡 Please upload your resume in the sidebar and click **Analyze** to see your ATS report, market benchmarking, and dashboard.")
        st.markdown("### Sample Resume & Job Description Preview:")
        col_res, col_jd = st.columns(2)
        with col_res:
            st.text_area("Sample Resume", SAMPLE_RESUME, height=350, disabled=True)
        with col_jd:
            st.text_area("Sample Job Description", SAMPLE_JD, height=350, disabled=True)
    else:
        results = st.session_state.analysis_results
        
        # Grid of metrics
        col_ats, col_match, col_sal = st.columns(3)
        ats_score = results["ats_result"]["total_score"]
        match_score = results["match_result"]["match_percentage"]
        pred_salary = results["salary_result"]["predicted_salary"]
        
        col_ats.metric("🎯 ATS Score", f"{ats_score:.1f}/100", f"{results['ats_result']['tier']}")
        col_match.metric("🤝 JD Match Percentage", f"{match_score:.1f}%")
        col_sal.metric("💵 Predicted Salary", f"${pred_salary:,.0f}", f"P{results['salary_result']['percentile_rank']:.0f} Market Percentile")
        
        # Details & Plots layout
        col_left, col_right = st.columns([1, 2])
        with col_left:
            st.markdown(results["summary"])
        with col_right:
            st.plotly_chart(results["fig_dash"], use_container_width=True)
            
            # Additional detail plots
            col_chart1, col_chart2 = st.columns(2)
            with col_chart1:
                st.plotly_chart(results["fig_sal"], use_container_width=True)
            with col_chart2:
                st.plotly_chart(results["fig_roles"], use_container_width=True)

# ── TAB 2: AI CAREER CHATBOT ─────────────────────────
with tab_chatbot:
    st.markdown("### 🤖 Multi-Agent Career Coach")
    st.markdown("Powered by **Groq LLaMA3 + RAG + LangGraph**. Asks clarifying questions or answers query on interviews, skill gaps, or salary.")
    
    # Display messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Input
    if chat_prompt := st.chat_input("Ask about your career, skills, or target roles..."):
        # Show user message
        st.session_state.chat_history.append({"role": "user", "content": chat_prompt})
        with st.chat_message("user"):
            st.markdown(chat_prompt)
            
        # Get response
        with st.spinner("AI Coach is thinking..."):
            try:
                # Load context if resume was parsed
                resume_text = SESSION.resume_text
                resume_data = SESSION.resume_data
                
                if AGENT_GRAPH:
                    state = AgentState(
                        query=chat_prompt,
                        messages=[{"role": "user", "content": chat_prompt}],
                        resume_data=resume_data,
                        ats_result={"total_score": SESSION.ats_score} if SESSION.ats_score else None,
                        gap_analysis=SESSION.skill_gaps,
                        agent_outputs=[], routing_decision="", final_answer="", context="",
                    )
                    res = AGENT_GRAPH.invoke(state)
                    ai_response = res.get("final_answer", "I apologize, but I couldn't formulate a response. Please try again.")
                else:
                    res = RAG.answer(chat_prompt, resume_context=resume_text or "")
                    ai_response = res["answer"]
                    
                SESSION.add_message("user", chat_prompt)
                SESSION.add_message("assistant", ai_response)
            except Exception as e:
                ai_response = f"❌ Agent error: {e}"
                
        # Show assistant message
        st.session_state.chat_history.append({"role": "assistant", "content": ai_response})
        with st.chat_message("assistant"):
            st.markdown(ai_response)
            
        st.rerun()

# ── TAB 3: INTERACTIVE PREDICTORS ────────────────────
with tab_predictors:
    st.markdown("### 💰 Salary & Role Fit Simulator")
    st.markdown("Simulate salary outcome and job role fit based on individual features.")
    
    col_input1, col_input2, col_input3 = st.columns(3)
    
    with col_input1:
        sim_role = st.selectbox("Simulate Job Role", CONFIG.job_roles, index=0)
        sim_exp = st.selectbox("Simulate Experience Level", CONFIG.experience_levels, index=1)
        sim_years = st.slider("Simulate Years of Experience", 0, 25, value=4, step=1)
        sim_edu = st.selectbox("Simulate Education", CONFIG.education_levels, index=2)
        sim_city = st.selectbox("Simulate City", CONFIG.us_cities, index=1)
        
    with col_input2:
        sim_co = st.selectbox("Simulate Company Type", CONFIG.companies, index=13)
        sim_ind = st.selectbox("Simulate Industry", CONFIG.industries, index=0)
        sim_skills = st.slider("Simulate Number of Skills", 2, 30, value=12, step=1)
        sim_github = st.slider("Simulate GitHub Repositories", 0, 100, value=10, step=1)
        
    with col_input3:
        st.markdown("**Core Tech Competencies:**")
        sim_py = st.checkbox("Has Python", value=True)
        sim_sql = st.checkbox("Has SQL", value=True)
        sim_cloud = st.checkbox("Has Cloud (AWS/GCP/Azure)", value=False)
        sim_ml = st.checkbox("Has ML/Deep Learning", value=False)
        sim_docker = st.checkbox("Has Docker/Kubernetes", value=False)
        
    if st.button("💰 Simulate Outcomes", type="primary", use_container_width=True):
        with st.spinner("Simulating..."):
            md_out, fig_gauge = handle_salary_predict(
                sim_role, sim_exp, sim_years, sim_edu, sim_city,
                sim_co, sim_ind, sim_skills, sim_github,
                sim_py, sim_sql, sim_cloud, sim_ml, sim_docker
            )
            
            # Predict roles
            if ROLE_PREDICTOR:
                inp_role = {
                    "job_role": sim_role, "exp_level": sim_exp, "years_exp": int(sim_years),
                    "education": sim_edu, "city": sim_city, "company": sim_co, "industry": sim_ind,
                    "num_skills": int(sim_skills), "github_repos": int(sim_github),
                    "has_python": sim_py, "has_sql": sim_sql, "has_cloud": sim_cloud,
                    "has_ml": sim_ml, "has_docker": sim_docker,
                }
                role_preds = ROLE_PREDICTOR.predict_top_n(inp_role, n=5)
                fig_roles = _plot_roles(role_preds)
            else:
                fig_roles = None
                
            st.session_state.salary_pred_md = md_out
            st.session_state.salary_pred_fig = fig_gauge
            st.session_state.salary_role_fig = fig_roles
            
    if st.session_state.salary_pred_md:
        col_res_md, col_res_gauge = st.columns([1, 2])
        with col_res_md:
            st.markdown(st.session_state.salary_pred_md)
        with col_res_gauge:
            st.plotly_chart(st.session_state.salary_pred_fig, use_container_width=True)
            if st.session_state.salary_role_fig:
                st.plotly_chart(st.session_state.salary_role_fig, use_container_width=True)

# ── TAB 4: SKILL GAP & ROADMAP ─────────────────────────
with tab_roadmap:
    st.markdown("### 🎓 Skill Gap Analyzer & Roadmap Generator")
    st.markdown("Enter your target job role to identify your skill deficiencies and generate a 12-month career development plan.")
    
    col_r1, col_r2 = st.columns(2)
    current_role_in = col_r1.text_input("Current Job Role", value="Data Scientist")
    target_role_in = col_r2.text_input("Target Job Role", value="Senior ML Engineer")
    
    if st.button("🗺️ Analyze Gaps & Generate Roadmap", type="primary", use_container_width=True):
        with st.spinner("Analyzing gaps and building roadmap (this may take up to a minute)..."):
            roadmap_res = handle_roadmap(target_role_in, current_role_in)
            st.session_state.roadmap_out = roadmap_res
            
    if st.session_state.roadmap_out:
        st.markdown(st.session_state.roadmap_out)

# ── TAB 5: INTERVIEW PREP ──────────────────────────
with tab_interview:
    st.markdown("### 🎤 AI Mock Interview Questions Generator")
    st.markdown("Tailor interview questions based on your parsed resume and a target company/role.")
    
    col_i1, col_i2 = st.columns(2)
    i_role_in = col_i1.text_input("Target Role Name", value="Senior ML Engineer")
    i_co_in = col_i2.text_input("Target Company Name", value="Google")
    i_types_in = st.multiselect(
        "Question Categories",
        options=["HR & Culture", "Behavioral (STAR)", "Technical", "Coding", "System Design"],
        default=["Technical", "Behavioral (STAR)"]
    )
    
    if st.button("🎤 Generate Interview Questions", type="primary", use_container_width=True):
        if not i_types_in:
            st.warning("⚠️ Please select at least one question category.")
        else:
            with st.spinner("Generating mock questions..."):
                questions_res = handle_interview_gen(i_role_in, i_co_in, i_types_in)
                st.session_state.interview_prep_out = questions_res
                
    if st.session_state.interview_prep_out:
        st.markdown(st.session_state.interview_prep_out)

# ── TAB 6: PLACEMENT MATERIALS ──────────────────────
with tab_placement:
    st.markdown("### ✉️ Placement Materials Optimizer")
    st.markdown("Generate tailored cover letters and optimize your LinkedIn profile presence.")
    
    col_p_left, col_p_right = st.columns(2)
    
    with col_p_left:
        st.subheader("✉️ Custom Cover Letter")
        cl_co_in = st.text_input("Target Company", value="Google")
        cl_role_in = st.text_input("Target Job Title", value="Senior ML Engineer")
        cl_style_in = st.selectbox("Letter Tone Style", ["Professional", "Startup", "Creative"], index=0)
        cl_jd_in = st.text_area("Custom Job Description for Cover Letter (optional)", placeholder="Paste specific job requirements here...", height=150)
        
        if st.button("✉️ Generate Cover Letter", type="primary"):
            with st.spinner("Writing cover letter..."):
                st.session_state.cover_letter_out = handle_cover_letter(cl_co_in, cl_role_in, cl_style_in, cl_jd_in)
                
        if st.session_state.cover_letter_out:
            st.markdown("---")
            st.markdown(st.session_state.cover_letter_out)
            
    with col_p_right:
        st.subheader("🔗 LinkedIn profile optimization")
        li_role_in = st.text_input("LinkedIn Target Role Title", value="Senior ML Engineer")
        li_type_in = st.selectbox("Target Company Class", ["FAANG", "Startup", "Enterprise", "Consulting"], index=0)
        
        if st.button("🔗 Optimize Profile Headline & Sections", type="primary"):
            with st.spinner("Optimizing LinkedIn profile..."):
                st.session_state.linkedin_out = handle_linkedin(li_role_in, li_type_in)
                
        if st.session_state.linkedin_out:
            st.markdown("---")
            st.markdown(st.session_state.linkedin_out)

# ── TAB 7: MARKET RESEARCH ──────────────────────────
with tab_market:
    st.markdown("### 🌐 Live Market Research Tool")
    st.markdown("Perform live web search requests to query current salary ranges, job market demands, and technology trends.")
    
    col_s1, col_s2 = st.columns([4, 1])
    srch_q_in = col_s1.text_input("Search Query", value="ML Engineer average salary USA 2024", label_visibility="collapsed")
    srch_btn_in = col_s2.button("🔍 Search", type="primary", use_container_width=True)
    
    st.markdown("**Suggestions:**")
    col_s_s1, col_s_s2, col_s_s3, col_s_s4 = st.columns(4)
    if col_s_s1.button("ML Engineer average salary USA 2024", use_container_width=True):
        srch_q_in = "ML Engineer average salary USA 2024"
        srch_btn_in = True
    if col_s_s2.button("Top AI startups hiring 2024", use_container_width=True):
        srch_q_in = "Top AI startups hiring 2024"
        srch_btn_in = True
    if col_s_s3.button("Best Python courses for ML", use_container_width=True):
        srch_q_in = "Best Python courses for ML"
        srch_btn_in = True
    if col_s_s4.button("FAANG interview process", use_container_width=True):
        srch_q_in = "FAANG interview process"
        srch_btn_in = True
        
    if srch_btn_in:
        with st.spinner(f"Searching internet for '{srch_q_in}'..."):
            search_res = handle_search(srch_q_in)
            st.session_state.market_search_out = search_res
            
    if st.session_state.market_search_out:
        st.markdown(st.session_state.market_search_out)

# Footer
st.markdown("---")
st.markdown(
    '<div style="text-align:center;padding:10px;color:#8b949e;font-size:0.9em">'
    '🚀 <strong>AI Career Intelligence Coach</strong> v1.0.0 | '
    'Groq · LangGraph · FAISS · XGBoost · LightGBM · Streamlit'
    '</div>',
    unsafe_allow_html=True
)
