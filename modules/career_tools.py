"""
modules/career_tools.py
Resume Parser, ATS Engine, JD Analyzer, Skill Gap Analyzer,
Salary Predictor, Role Predictor, Content Generators.
"""

from __future__ import annotations
import os
import re
import io
import json
import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Literal

import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import CONFIG
from utils import clean_text, truncate_text, get_llm, logger
from modules.data_engine import TECH_SKILLS, ALL_SKILLS

try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set()

try:
    import spacy
    NLP_MODEL  = spacy.load("en_core_web_sm")
    SPACY_OK   = True
except Exception:
    NLP_MODEL = None
    SPACY_OK  = False

try:
    import pytesseract
    import cv2
    from PIL import Image
    if CONFIG.tesseract_path:
        pytesseract.pytesseract.tesseract_cmd = CONFIG.tesseract_path
    OCR_OK = True
except Exception:
    OCR_OK = False

try:
    import fitz  # PyMuPDF
    PYMUPDF_OK = True
except Exception:
    PYMUPDF_OK = False

try:
    import pdfplumber
    PDFPLUMBER_OK = True
except Exception:
    PDFPLUMBER_OK = False

try:
    from docx import Document as DocxDocument
    DOCX_OK = True
except Exception:
    DOCX_OK = False


# ══════════════════════════════════════════════════════════════
# RESUME DATA CONTAINER
# ══════════════════════════════════════════════════════════════
@dataclass
class ResumeData:
    raw_text:       str        = ""
    name:           str        = ""
    email:          str        = ""
    phone:          str        = ""
    linkedin:       str        = ""
    github:         str        = ""
    skills:         List[str]  = field(default_factory=list)
    education:      List[Dict] = field(default_factory=list)
    experience:     List[Dict] = field(default_factory=list)
    projects:       List[str]  = field(default_factory=list)
    certifications: List[str]  = field(default_factory=list)
    achievements:   List[str]  = field(default_factory=list)
    summary:        str        = ""
    word_count:     int        = 0
    page_count:     int        = 0
    file_name:      str        = ""
    parse_errors:   List[str]  = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items() if k != "parse_errors"}


# ══════════════════════════════════════════════════════════════
# RESUME PARSER
# ══════════════════════════════════════════════════════════════
class ResumeParser:
    EMAIL_RE    = re.compile(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}')
    PHONE_RE    = re.compile(r'(?:\+\d{1,3}[\s\-]?)?(?:\(?\d{3}\)?[\s\-]?){1,2}\d{4}')
    LINKEDIN_RE = re.compile(r'linkedin\.com/in/[\w\-]+')
    GITHUB_RE   = re.compile(r'github\.com/[\w\-]+')

    SECTION_KW = {
        "experience":     ["experience","work history","employment","professional experience"],
        "education":      ["education","academic","qualification","degree","university"],
        "skills":         ["skills","technical skills","technologies","tools","competencies"],
        "projects":       ["projects","personal projects","portfolio","open source"],
        "certifications": ["certifications","certificates","courses","credentials"],
        "achievements":   ["achievements","awards","honors","accomplishments"],
        "summary":        ["summary","profile","objective","about","overview"],
    }

    def __init__(self):
        self._skill_set = set(s.lower() for s in ALL_SKILLS)
        self._skill_set.update([
            "html","css","jquery","php","ruby","linux","git","github","gitlab","jira",
            "figma","tableau","power bi","elasticsearch","hive","neo4j","cassandra",
        ])

    def parse(self, file_path: str) -> ResumeData:
        data = ResumeData(file_name=os.path.basename(file_path))
        if not os.path.exists(file_path):
            data.parse_errors.append(f"File not found: {file_path}")
            return data
        ext = Path(file_path).suffix.lower()
        try:
            if ext == ".pdf":
                raw, pages = self._read_pdf(file_path)
                data.page_count = pages
            elif ext == ".docx":
                raw = self._read_docx(file_path)
                data.page_count = 1
            elif ext == ".txt":
                raw = Path(file_path).read_text(encoding="utf-8", errors="ignore")
                data.page_count = 1
            elif ext in {".png",".jpg",".jpeg"}:
                raw = self._read_image(file_path)
                data.page_count = 1
            else:
                data.parse_errors.append(f"Unsupported format: {ext}")
                return data
            self._populate(data, raw)
        except Exception as e:
            data.parse_errors.append(str(e))
        return data

    def parse_text(self, text: str) -> ResumeData:
        data = ResumeData(file_name="text_input")
        self._populate(data, text)
        return data

    def _populate(self, data: ResumeData, raw: str) -> None:
        data.raw_text   = clean_text(raw)
        data.word_count = len(data.raw_text.split())
        self._extract_contact(data)
        self._extract_skills(data)
        self._extract_sections(data)
        if SPACY_OK and NLP_MODEL:
            self._name_spacy(data)
        else:
            self._name_heuristic(data)

    def _read_pdf(self, path: str) -> Tuple[str, int]:
        if PYMUPDF_OK:
            doc   = fitz.open(path)
            pages = len(doc)
            text  = "\n".join(p.get_text("text") for p in doc)
            doc.close()
            if text.strip():
                return text, pages
        if PDFPLUMBER_OK:
            with pdfplumber.open(path) as pdf:
                return "\n".join(p.extract_text() or "" for p in pdf.pages), len(pdf.pages)
        return "", 0

    def _read_docx(self, path: str) -> str:
        if not DOCX_OK:
            return ""
        doc   = DocxDocument(path)
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)

    def _read_image(self, path: str) -> str:
        if not OCR_OK:
            return "[OCR unavailable]"
        img    = Image.open(path).convert("RGB")
        img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
        img_cv = cv2.threshold(img_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        return pytesseract.image_to_string(Image.fromarray(img_cv), config="--psm 6 --oem 3")

    def _extract_contact(self, data: ResumeData) -> None:
        t = data.raw_text
        emails   = self.EMAIL_RE.findall(t)
        phones   = self.PHONE_RE.findall(t)
        linkedin = self.LINKEDIN_RE.findall(t)
        github   = self.GITHUB_RE.findall(t)
        data.email    = emails[0]   if emails   else ""
        data.phone    = phones[0].strip() if phones else ""
        data.linkedin = "https://" + linkedin[0] if linkedin else ""
        data.github   = "https://" + github[0]   if github   else ""

    def _extract_skills(self, data: ResumeData) -> None:
        t = data.raw_text.lower()
        found = set()
        for skill in self._skill_set:
            if re.search(r'\b' + re.escape(skill) + r'\b', t):
                for s in ALL_SKILLS:
                    if s.lower() == skill:
                        found.add(s)
                        break
        data.skills = sorted(found)

    def _extract_sections(self, data: ResumeData) -> None:
        from collections import defaultdict
        lines   = data.raw_text.split("\n")
        cur_sec = "other"
        secs: Dict[str, List[str]] = defaultdict(list)
        for line in lines:
            ls = line.strip()
            if not ls:
                continue
            detected = None
            for sec, kws in self.SECTION_KW.items():
                if any(k in ls.lower() for k in kws) and len(ls) < 60:
                    detected = sec
                    break
            if detected:
                cur_sec = detected
            else:
                secs[cur_sec].append(ls)
        if secs["summary"]:
            data.summary = " ".join(secs["summary"][:5])
        data.projects       = [l for l in secs["projects"] if len(l) > 20][:10]
        data.certifications = [l for l in secs["certifications"] if len(l) > 5][:10]
        data.achievements   = [l for l in secs["achievements"] if len(l) > 10][:10]
        edu_text = " ".join(secs["education"])
        degrees  = re.findall(r'(B\.?S\.?|M\.?S\.?|B\.?Tech|M\.?Tech|MBA|Ph\.?D|Bachelor|Master|Associate|Diploma)', edu_text, re.I)
        years    = re.findall(r'\b(19|20)\d{2}\b', edu_text)
        if degrees or years:
            data.education = [{"degree": degrees[0] if degrees else "N/A",
                                "year": years[-1] if years else "N/A", "raw": edu_text[:300]}]
        data.experience = [{"bullet": l} for l in secs["experience"]
                           if (l.startswith(("•","-","*")) or re.match(r'^[A-Z][a-z]+ed|^Led|^Built', l))
                           and len(l) > 20][:15]

    def _name_spacy(self, data: ResumeData) -> None:
        doc     = NLP_MODEL(data.raw_text[:1000])
        persons = [e.text for e in doc.ents if e.label_ == "PERSON"]
        data.name = persons[0] if persons else self._name_heuristic_str(data)

    def _name_heuristic(self, data: ResumeData) -> None:
        data.name = self._name_heuristic_str(data)

    def _name_heuristic_str(self, data: ResumeData) -> str:
        for line in [l.strip() for l in data.raw_text.split("\n") if l.strip()][:5]:
            if (len(line.split()) in (2,3,4) and "@" not in line
                    and not any(c.isdigit() for c in line) and line[0].isupper()
                    and not any(k in line.lower() for k in ["resume","curriculum","cv"])):
                return line
        return ""


# ══════════════════════════════════════════════════════════════
# ATS ENGINE
# ══════════════════════════════════════════════════════════════
class ATSEngine:
    ACTION_VERBS = [
        "achieved","built","created","delivered","designed","developed","drove",
        "engineered","established","executed","generated","implemented","improved",
        "increased","launched","led","managed","optimized","reduced","scaled",
        "shipped","solved","spearheaded","streamlined","transformed","automated",
        "architected","deployed","mentored","collaborated","accelerated",
    ]
    NEGATIVES = [
        "responsible for","worked on","helped with","assisted in","participated in",
    ]

    def score(self, resume: ResumeData, job_keywords: List[str] = None) -> Dict:
        text = resume.raw_text.lower()
        breakdown: Dict[str, float] = {}
        suggestions: List[str] = []

        # Keywords
        kw_score = 0.0
        matched  = []
        if job_keywords:
            matched  = [k for k in job_keywords if k.lower() in text]
            kw_score = min(100, len(matched) / max(len(job_keywords), 1) * 100)
            if kw_score < 50:
                missing = [k for k in job_keywords if k not in matched][:5]
                suggestions.append(f"Add missing keywords: {', '.join(missing)}")
        else:
            kw_score = min(100, len(resume.skills) * 4.5)
            if len(resume.skills) < 8:
                suggestions.append("Add more technical skills (aim for 12+)")
        breakdown["keywords"] = round(kw_score, 1)

        # Formatting
        fmt = 100.0
        if resume.page_count > 2:
            fmt -= 10; suggestions.append("Keep resume to 1–2 pages")
        if resume.word_count < 250:
            fmt -= 20; suggestions.append("Resume too brief — add more detail")
        if resume.word_count > 800:
            fmt -= 10; suggestions.append("Resume may be too long")
        if not resume.email:
            fmt -= 15; suggestions.append("No email found — add to header")
        if not resume.phone:
            fmt -= 10; suggestions.append("No phone number found")
        breakdown["formatting"] = max(0, round(fmt, 1))

        # Experience
        exp = 0.0
        exp += min(50, len(resume.experience) * 8)
        n_quant = len(re.findall(r'\d+[%xX]?|\$\d+|increased|decreased|reduced|improved|by\s+\d+', text))
        exp += min(30, n_quant * 3)
        for neg in self.NEGATIVES:
            if neg in text:
                exp -= 5; suggestions.append(f"Replace '{neg}' with action verbs")
        if len(resume.experience) < 5:
            suggestions.append("Add more experience bullets (aim for 5–10 per role)")
        if n_quant < 3:
            suggestions.append("Quantify more achievements (numbers, %, $, scale)")
        breakdown["experience"] = max(0, min(100, round(exp, 1)))

        # Skills
        n_sk = len(resume.skills)
        breakdown["skills"] = round(min(100, n_sk * 5.5), 1)
        if n_sk < 5:
            suggestions.append("Skills section too thin — list all relevant technologies")

        # Education
        edu_txt = " ".join([e.get("raw","") for e in resume.education]).lower()
        edu_sc  = 40.0
        if "master" in edu_txt or "m.s" in edu_txt:  edu_sc = 90
        elif "bachelor" in edu_txt or "b.s" in edu_txt: edu_sc = 75
        elif "phd" in edu_txt:                          edu_sc = 95
        if not resume.education:
            edu_sc = 20; suggestions.append("Education section not detected")
        breakdown["education"] = round(edu_sc, 1)

        # Action verbs
        found_verbs = [v for v in self.ACTION_VERBS if v in text]
        breakdown["action_verbs"] = round(min(100, len(found_verbs) * 10), 1)
        if len(found_verbs) < 5:
            suggestions.append(f"Use more action verbs: {', '.join(self.ACTION_VERBS[:3])}")

        # Bonus
        bonus = (3 if resume.linkedin else 0) + (4 if resume.github else 0)
        bonus += min(5, len(resume.projects)) + min(5, len(resume.certifications) * 2)

        weights = CONFIG.ats_weights
        total = sum(breakdown[k] * weights.get(k, 0) for k in breakdown) + bonus
        total = round(min(100, max(0, total)), 1)
        tier  = ("🌟 Excellent" if total >= 80 else "✅ Good" if total >= 65
                 else "⚠️ Average" if total >= 45 else "❌ Poor")

        return {
            "total_score": total, "tier": tier,
            "breakdown": breakdown,
            "suggestions": list(dict.fromkeys(suggestions))[:8],
            "matched_keywords": matched, "skills_found": resume.skills,
            "action_verbs_used": found_verbs, "quantified_count": n_quant,
        }

    def plot_breakdown(self, result: Dict) -> go.Figure:
        bd = result["breakdown"]
        total = result["total_score"]
        fig   = make_subplots(
            rows=1, cols=2,
            specs=[[{"type":"indicator"},{"type":"bar"}]],
            subplot_titles=("ATS Score","Breakdown"),
        )
        fig.add_trace(go.Indicator(
            mode="gauge+number+delta", value=total,
            title={"text": result["tier"]},
            delta={"reference":65},
            gauge={
                "axis":{"range":[0,100]}, "bar":{"color":"#AB47BC"},
                "steps":[{"range":[0,45],"color":"#B71C1C"},{"range":[45,65],"color":"#F57F17"},
                         {"range":[65,80],"color":"#558B2F"},{"range":[80,100],"color":"#1B5E20"}],
                "threshold":{"line":{"color":"white","width":3},"value":65},
            },
            number={"suffix":"/100"},
        ), row=1, col=1)
        cats   = list(bd.keys())
        scores = list(bd.values())
        fig.add_trace(go.Bar(
            x=[c.replace("_"," ").title() for c in cats], y=scores,
            marker_color=["#4CAF50" if s>=80 else "#FFC107" if s>=45 else "#EF5350" for s in scores],
            text=[f"{s:.0f}%" for s in scores], textposition="outside",
        ), row=1, col=2)
        fig.update_layout(title="🎯 ATS Score Analysis", template="plotly_dark",
                          height=420, showlegend=False)
        return fig


# ══════════════════════════════════════════════════════════════
# JD ANALYZER
# ══════════════════════════════════════════════════════════════
class JDAnalyzer:
    def extract_features(self, jd_text: str) -> Dict:
        t = jd_text.lower()
        req_sec  = self._section(jd_text, ["required","must have","qualifications"])
        pref_sec = self._section(jd_text, ["preferred","nice to have","bonus"])
        req, pref = [], []
        for skill in ALL_SKILLS:
            pat = r'\b' + re.escape(skill.lower()) + r'\b'
            if req_sec and re.search(pat, req_sec.lower()):
                req.append(skill)
            elif pref_sec and re.search(pat, pref_sec.lower()):
                pref.append(skill)
            elif re.search(pat, t):
                req.append(skill)
        req  = list(dict.fromkeys(req))
        pref = [s for s in dict.fromkeys(pref) if s not in req]
        exp_match = re.findall(r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)', jd_text, re.I)
        edu_req = ("PhD" if re.search(r'phd|doctorate', t) else
                   "Master's" if re.search(r"master'?s?|m\.s\.", t) else
                   "Bachelor's" if re.search(r"bachelor'?s?|b\.s\.|undergraduate", t) else "Not specified")
        lines = [l.strip() for l in jd_text.split("\n") if l.strip()]
        return {
            "role_title": lines[0] if lines else "Unknown",
            "required_skills": req, "preferred_skills": pref,
            "years_required": int(exp_match[0]) if exp_match else 0,
            "education_req": edu_req, "all_keywords": list(set(req + pref)),
        }

    def compute_match(self, resume: ResumeData, jd: Dict) -> Dict:
        req      = set(s.lower() for s in jd["required_skills"])
        pref     = set(s.lower() for s in jd["preferred_skills"])
        rs       = set(s.lower() for s in resume.skills)
        match_r  = req & rs; miss_r = req - rs
        match_p  = pref & rs; miss_p = pref - rs
        req_sc   = (len(match_r) / max(len(req),1)) * 70
        pref_sc  = (len(match_p) / max(len(pref),1)) * 30
        return {
            "match_percentage":  round(min(100, req_sc + pref_sc), 1),
            "matched_required":  list(match_r), "missing_required": list(miss_r),
            "matched_preferred": list(match_p), "missing_preferred": list(miss_p),
        }

    def _section(self, text: str, triggers: List[str], max_c: int = 600) -> str:
        for t in triggers:
            idx = text.lower().find(t)
            if idx != -1:
                return text[idx:idx+max_c]
        return ""


# ══════════════════════════════════════════════════════════════
# SKILL GAP ANALYZER
# ══════════════════════════════════════════════════════════════
class SkillGapAnalyzer:
    CATEGORIES = {
        "ML/AI":        ["Machine Learning","Deep Learning","TensorFlow","PyTorch","NLP","Computer Vision","LangChain"],
        "Cloud/DevOps": ["AWS","GCP","Azure","Docker","Kubernetes","Terraform","CI/CD"],
        "Programming":  ["Python","Java","JavaScript","TypeScript","Go","Rust","Scala"],
        "Data":         ["SQL","Spark","Kafka","Airflow","Pandas","NumPy","Statistics"],
        "Web":          ["React","Node.js","Django","FastAPI","GraphQL","REST API"],
        "Soft Skills":  ["Leadership","Communication","Agile","Problem Solving","Teamwork"],
    }

    def analyze(self, resume: ResumeData, jd: Dict, df_skills: pd.DataFrame) -> Dict:
        rs_lower = set(s.lower() for s in resume.skills)
        req_miss = [s for s in jd["required_skills"] if s.lower() not in rs_lower]
        pref_miss= [s for s in jd["preferred_skills"] if s.lower() not in rs_lower]

        cat_scores = {
            cat: round(sum(1 for s in skills if s.lower() in rs_lower) / len(skills) * 100, 1)
            for cat, skills in self.CATEGORIES.items()
        }

        demand_map    = dict(zip(df_skills["skill"].str.lower(), df_skills["demand_score"]))
        lift_map      = dict(zip(df_skills["skill"].str.lower(), df_skills["avg_salary_lift"]))
        learn_map     = dict(zip(df_skills["skill"].str.lower(), df_skills["learning_hours"]))

        def enrich(skills):
            return sorted([{
                "skill": s,
                "demand_score": demand_map.get(s.lower(), 50),
                "salary_lift":  lift_map.get(s.lower(), 5000),
                "learning_hrs": learn_map.get(s.lower(), 80),
                "priority": round(demand_map.get(s.lower(),50)*0.6 + lift_map.get(s.lower(),5000)/1000*0.4, 1),
            } for s in skills], key=lambda x: x["priority"], reverse=True)

        priority = enrich(req_miss)
        strategic= enrich(pref_miss)
        quick    = sorted([g for g in priority if g["learning_hrs"] <= 80],
                          key=lambda x: x["demand_score"], reverse=True)[:5]
        trending = df_skills[df_skills["is_trending"]==1]["skill"].tolist()
        trending_miss = [s for s in trending if s.lower() not in rs_lower][:8]

        return {
            "category_scores": cat_scores,
            "priority_gaps":   priority[:10], "strategic_skills": strategic[:8],
            "quick_wins":      quick, "trending_missing": trending_miss,
            "total_gaps":      len(req_miss),
            "category_avg":    round(sum(cat_scores.values()) / max(len(cat_scores),1), 1),
        }

    def plot_radar(self, analysis: Dict, name: str = "Candidate") -> go.Figure:
        cats   = list(analysis["category_scores"].keys())
        scores = list(analysis["category_scores"].values())
        cats_p = cats + [cats[0]]; sc_p = scores + [scores[0]]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[100]*len(cats_p), theta=cats_p,
            fill="toself", fillcolor="rgba(255,255,255,0.03)",
            line=dict(color="rgba(255,255,255,0.2)"), name="Target", showlegend=False))
        fig.add_trace(go.Scatterpolar(r=sc_p, theta=cats_p,
            fill="toself", fillcolor="rgba(79,195,247,0.25)",
            line=dict(color="#4FC3F7", width=2), name=name))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0,100])),
            title=f"🕸️ Skill Coverage — {name}", template="plotly_dark", height=450,
        )
        return fig


# ══════════════════════════════════════════════════════════════
# SALARY PREDICTOR
# ══════════════════════════════════════════════════════════════
class SalaryPredictor:
    def __init__(self, model, preprocessor, df_ref: pd.DataFrame):
        self.model = model
        self.prep  = preprocessor
        self.pcts  = np.percentile(df_ref["salary_usd"], [10,25,50,75,90])
        self.df_ref= df_ref

    def _vectorize(self, inp: Dict) -> np.ndarray:
        from scipy import stats as sp_stats
        row = {
            "job_role": inp.get("job_role","Data Scientist"),
            "experience_level": inp.get("exp_level","Mid"),
            "years_experience": int(inp.get("years_exp",3)),
            "education": inp.get("education","Bachelor"),
            "city": inp.get("city","New York"),
            "company": inp.get("company","MidSize Corp"),
            "industry": inp.get("industry","Tech"),
            "certification": inp.get("certification","None"),
            "num_skills": int(inp.get("num_skills",10)),
            "github_repos": int(inp.get("github_repos",5)),
            "publications": int(inp.get("publications",0)),
            "open_source_contribs": int(inp.get("open_source",0)),
            "remote_preference": inp.get("remote","Hybrid"),
            "has_python": int(inp.get("has_python",True)),
            "has_sql": int(inp.get("has_sql",True)),
            "has_cloud": int(inp.get("has_cloud",False)),
            "has_ml": int(inp.get("has_ml",False)),
            "has_docker": int(inp.get("has_docker",False)),
        }
        df_row = pd.DataFrame([row])
        df_row = self.prep.engineer_features(df_row)
        for col in ["job_role","experience_level","education","city","company",
                    "industry","certification","remote_preference"]:
            if col in self.prep.label_encoders:
                le  = self.prep.label_encoders[col]
                val = str(df_row[col].iloc[0])
                df_row[col+"_enc"] = int(le.transform([val])[0]) if val in le.classes_ else 0
        feats = self.prep.feature_names.get("salary", [])
        for f in feats:
            if f not in df_row.columns:
                df_row[f] = 0
        X = df_row[feats].values
        if "salary" in self.prep.scalers:
            X = self.prep.scalers["salary"].transform(X)
        return X

    def predict(self, inp: Dict) -> Dict:
        from scipy import stats as sp_stats
        X        = self._vectorize(inp)
        log_pred = float(self.model.predict(X)[0])
        pred     = float(np.clip(np.expm1(log_pred), 30_000, 600_000))
        lower    = float(np.clip(np.expm1(log_pred - 1.645 * 0.12), 25_000, pred))
        upper    = float(np.clip(np.expm1(log_pred + 1.645 * 0.12), pred, 700_000))
        pct_rank = float(sp_stats.percentileofscore(self.df_ref["salary_usd"], pred))
        mkt_med  = float(self.pcts[2])
        diff     = round((pred - mkt_med) / mkt_med * 100, 1)
        role_med = float(self.df_ref[self.df_ref["job_role"]==inp.get("job_role","")]["salary_usd"].median()) if inp.get("job_role") else mkt_med
        if np.isnan(role_med):
            role_med = mkt_med
        return {
            "predicted_salary": round(pred), "lower_bound": round(lower),
            "upper_bound": round(upper), "percentile_rank": round(pct_rank,1),
            "market_median": round(mkt_med), "role_median": round(role_med),
            "vs_market": (f"+{diff}% above market median" if diff>0 else f"{diff}% below market median"),
        }


# ══════════════════════════════════════════════════════════════
# ROLE PREDICTOR
# ══════════════════════════════════════════════════════════════
class RolePredictor:
    DESCRIPTIONS = {
        "Data Scientist": "Build ML models, run experiments, derive insights",
        "Machine Learning Engineer": "Productionize ML, build training pipelines",
        "AI Engineer": "Build AI products using LLMs and foundation models",
        "Backend Developer": "Design APIs, databases, and server-side systems",
        "Frontend Developer": "Build responsive UIs (React, Vue, Angular)",
        "Full Stack Developer": "End-to-end web development",
        "Data Analyst": "Query data, build dashboards, support decisions",
        "DevOps Engineer": "CI/CD, infrastructure, cloud automation",
        "Cloud Architect": "Design scalable cloud infrastructure",
        "NLP Engineer": "Build text systems, chatbots, LLM pipelines",
        "Computer Vision Engineer": "Image/video analysis, object detection",
        "Data Engineer": "Build ETL pipelines, data lakes, warehouses",
    }

    def __init__(self, model, preprocessor, label_encoder):
        self.model = model
        self.prep  = preprocessor
        self.le    = label_encoder

    def predict_top_n(self, inp: Dict, n: int = 5) -> List[Dict]:
        df_row = pd.DataFrame([{
            "experience_level": inp.get("exp_level","Mid"),
            "years_experience": int(inp.get("years_exp",3)),
            "education": inp.get("education","Bachelor"),
            "city": inp.get("city","New York"),
            "company": inp.get("company","MidSize Corp"),
            "industry": inp.get("industry","Tech"),
            "certification": inp.get("certification","None"),
            "num_skills": int(inp.get("num_skills",10)),
            "github_repos": int(inp.get("github_repos",5)),
            "publications": int(inp.get("publications",0)),
            "open_source_contribs": int(inp.get("open_source",0)),
            "remote_preference": inp.get("remote","Hybrid"),
            "has_python": int(inp.get("has_python",True)),
            "has_sql": int(inp.get("has_sql",True)),
            "has_cloud": int(inp.get("has_cloud",False)),
            "has_ml": int(inp.get("has_ml",False)),
            "has_docker": int(inp.get("has_docker",False)),
        }])
        df_row = self.prep.engineer_features(df_row)
        for col in ["experience_level","education","city","company","industry","certification","remote_preference"]:
            if col in self.prep.label_encoders:
                le  = self.prep.label_encoders[col]
                val = str(df_row[col].iloc[0])
                df_row[col+"_enc"] = int(le.transform([val])[0]) if val in le.classes_ else 0
        feats = self.prep.feature_names.get("role", [])
        for f in feats:
            if f not in df_row.columns:
                df_row[f] = 0
        X = df_row[feats].values
        if "role" in self.prep.scalers:
            X = self.prep.scalers["role"].transform(X)
        probs   = self.model.predict_proba(X)[0] if hasattr(self.model,"predict_proba") else np.eye(len(self.le.classes_))[int(self.model.predict(X)[0])]
        top_idx = np.argsort(probs)[::-1][:n]
        return [{
            "rank": i+1,
            "role": self.le.classes_[idx],
            "probability": round(float(probs[idx])*100, 1),
            "description": self.DESCRIPTIONS.get(self.le.classes_[idx], "Tech professional"),
        } for i, idx in enumerate(top_idx)]
