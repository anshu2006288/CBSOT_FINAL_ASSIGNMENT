"""
modules/data_engine.py
Synthetic dataset generation + ML preprocessing pipeline.
"""

from __future__ import annotations
import os
import joblib
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler

from config import CONFIG
from utils import logger

# ── Domain Knowledge ──────────────────────────────────────────
TECH_SKILLS: Dict[str, List[str]] = {
    "programming": ["Python","JavaScript","TypeScript","Java","C++","C#","Go","Rust","Kotlin","Swift","R","Scala","SQL","Bash","MATLAB"],
    "ml_ai":       ["Machine Learning","Deep Learning","TensorFlow","PyTorch","Keras","Scikit-Learn","XGBoost","LightGBM","NLP","Computer Vision","Transformers","BERT","GPT","LangChain","LlamaIndex","Reinforcement Learning","MLOps","Feature Engineering"],
    "data":        ["Pandas","NumPy","Spark","Hadoop","Kafka","Airflow","dbt","Data Warehousing","ETL","Power BI","Tableau","Looker","Matplotlib","Plotly","Statistics"],
    "cloud":       ["AWS","GCP","Azure","Docker","Kubernetes","Terraform","CI/CD","Jenkins","GitHub Actions","Serverless","Lambda","EC2","S3","BigQuery"],
    "web":         ["React","Node.js","Django","FastAPI","Flask","Vue.js","Angular","REST API","GraphQL","HTML","CSS","Next.js","PostgreSQL","MongoDB","Redis","MySQL"],
    "soft":        ["Communication","Leadership","Teamwork","Problem Solving","Critical Thinking","Agile","Scrum","Project Management","Time Management","Presentation"],
}

ALL_SKILLS: List[str] = [s for cat in TECH_SKILLS.values() for s in cat]


def generate_job_salary_dataset(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic IT jobs & salary dataset."""
    rng = np.random.default_rng(seed)

    exp_salary_base = {
        "Entry": (55_000, 85_000), "Mid": (85_000, 130_000),
        "Senior": (130_000, 200_000), "Lead": (180_000, 250_000),
        "Principal": (220_000, 320_000), "Director": (280_000, 450_000),
    }
    city_mult = {
        "San Francisco":1.35,"New York":1.30,"Seattle":1.20,"Boston":1.15,
        "Los Angeles":1.10,"Chicago":1.00,"Austin":0.95,"Denver":0.95,
        "Atlanta":0.90,"Remote":1.05,
    }
    company_mult = {
        "Google":1.4,"Amazon":1.3,"Microsoft":1.3,"Meta":1.4,"Apple":1.35,
        "Netflix":1.45,"Uber":1.2,"Airbnb":1.2,"Stripe":1.25,"Databricks":1.25,
        "Snowflake":1.2,"OpenAI":1.5,"Startup":0.85,"MidSize Corp":0.90,
        "Enterprise Inc":0.95,
    }
    edu_bonus = {"High School":0,"Associate":5000,"Bachelor":10_000,"Master":20_000,"PhD":35_000}
    exp_yrs_map = {
        "Entry":(0,2),"Mid":(2,6),"Senior":(5,12),
        "Lead":(8,16),"Principal":(12,22),"Director":(15,30),
    }

    records = []
    for _ in range(n):
        role     = rng.choice(CONFIG.job_roles)
        exp_lvl  = rng.choice(CONFIG.experience_levels, p=[0.25,0.30,0.25,0.10,0.06,0.04])
        city     = rng.choice(CONFIG.us_cities)
        company  = rng.choice(CONFIG.companies)
        industry = rng.choice(CONFIG.industries)
        edu      = rng.choice(CONFIG.education_levels, p=[0.05,0.08,0.45,0.32,0.10])
        cert     = rng.choice(["AWS Certified","Google Cloud Professional","Azure Fundamentals","PMP","TensorFlow Developer","Databricks Associate","Kubernetes CKA","Scrum Master","CISSP","None"])
        yoe_min, yoe_max = exp_yrs_map[exp_lvl]
        years_exp = int(rng.uniform(yoe_min, yoe_max))
        n_skills  = int(np.clip(rng.normal(8 + years_exp * 0.5, 3), 2, len(ALL_SKILLS)))
        skills    = list(rng.choice(ALL_SKILLS, size=n_skills, replace=False))
        github_repos = int(rng.exponential(15))
        publications = int(rng.poisson(0.5 if edu in ["Master","PhD"] else 0.1))
        oss_contribs = int(rng.exponential(5))
        remote_pref  = rng.choice(["Remote","Hybrid","Onsite"], p=[0.45,0.35,0.20])

        base_lo, base_hi = exp_salary_base[exp_lvl]
        salary = (
            rng.uniform(base_lo, base_hi)
            * city_mult[city]
            * company_mult[company]
            + edu_bonus[edu]
            + n_skills * 800
            + years_exp * 2000
            + github_repos * 150
            + publications * 3000
            + rng.normal(0, 8000)
        )
        salary = float(np.clip(salary, 30_000, 500_000))

        records.append({
            "job_role": role, "experience_level": exp_lvl,
            "years_experience": years_exp, "education": edu,
            "city": city, "company": company, "industry": industry,
            "certification": cert, "num_skills": n_skills,
            "skills": ", ".join(skills), "github_repos": github_repos,
            "publications": publications, "open_source_contribs": oss_contribs,
            "remote_preference": remote_pref,
            "has_python": int("Python" in skills),
            "has_sql":    int("SQL" in skills),
            "has_cloud":  int(any(c in skills for c in ["AWS","GCP","Azure"])),
            "has_ml":     int(any(m in skills for m in ["Machine Learning","Deep Learning"])),
            "has_docker": int("Docker" in skills),
            "salary_usd": round(salary, 2),
        })
    return pd.DataFrame(records)


def generate_resume_dataset(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic resume quality / ATS dataset."""
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(n):
        has_summary    = rng.choice([0,1], p=[0.35,0.65])
        has_skills_sec = rng.choice([0,1], p=[0.15,0.85])
        has_projects   = rng.choice([0,1], p=[0.30,0.70])
        has_certif     = rng.choice([0,1], p=[0.55,0.45])
        has_linkedin   = rng.choice([0,1], p=[0.40,0.60])
        has_github     = rng.choice([0,1], p=[0.50,0.50])
        n_pages        = rng.choice([1,2,3], p=[0.50,0.40,0.10])
        n_jobs         = int(rng.uniform(0,8))
        n_skills       = int(rng.uniform(3,25))
        n_verbs        = int(rng.uniform(0,20))
        n_quant        = int(rng.uniform(0,10))
        word_count     = int(rng.uniform(200,900))
        spelling_errs  = int(rng.exponential(1.5))
        edu_level      = rng.choice(CONFIG.education_levels, p=[0.05,0.08,0.45,0.32,0.10])
        years_exp      = int(rng.uniform(0,20))

        score = (
            has_skills_sec * 15 + has_summary * 10 + has_projects * 10 +
            has_certif * 8 + has_linkedin * 5 + has_github * 7 +
            min(n_skills,20) * 1.5 + min(n_verbs,15) * 1.2 +
            min(n_quant,8) * 2.0 +
            (5 if edu_level in ["Master","PhD"] else 0) +
            min(years_exp,10) * 0.8 +
            max(0, 5 - spelling_errs) * 1.5 +
            rng.normal(0, 5)
        )
        score = float(np.clip(score, 10, 100))
        records.append({
            "has_summary": has_summary, "has_skills_sec": has_skills_sec,
            "has_projects": has_projects, "has_certif": has_certif,
            "has_linkedin": has_linkedin, "has_github": has_github,
            "n_pages": n_pages, "n_jobs": n_jobs, "n_skills_listed": n_skills,
            "n_action_verbs": n_verbs, "n_quantified": n_quant,
            "word_count": word_count, "spelling_errors": spelling_errs,
            "edu_level": edu_level, "years_exp": years_exp,
            "ats_score": round(score,1),
            "ats_tier": ("Excellent" if score>=80 else "Good" if score>=65
                         else "Average" if score>=45 else "Poor"),
        })
    return pd.DataFrame(records)


def generate_skills_dataset(seed: int = 42) -> pd.DataFrame:
    """Generate skills demand dataset."""
    rng = np.random.default_rng(seed)
    HIGH_DEMAND = {
        "Python","Machine Learning","AWS","Docker","SQL","TensorFlow","PyTorch",
        "Kubernetes","React","TypeScript","LangChain","Transformers","Spark","dbt","Terraform",
    }
    records = []
    for skill in ALL_SKILLS:
        is_high = skill in HIGH_DEMAND
        records.append({
            "skill":           skill,
            "category":        next((c for c,ss in TECH_SKILLS.items() if skill in ss), "other"),
            "demand_score":    round(rng.uniform(70,99) if is_high else rng.uniform(30,75), 1),
            "growth_rate_pct": round(rng.uniform(15,40) if is_high else rng.uniform(-5,20), 1),
            "avg_salary_lift": round(rng.uniform(15000,45000) if is_high else rng.uniform(2000,20000), 0),
            "learning_hours":  rng.choice([20,40,80,120,200,300,500]),
            "difficulty":      rng.choice(["Beginner","Intermediate","Advanced"], p=[0.3,0.45,0.25]),
            "is_trending":     int(is_high),
            "job_count":       int(rng.uniform(500,50000) if is_high else rng.uniform(100,10000)),
        })
    return pd.DataFrame(records).sort_values("demand_score", ascending=False).reset_index(drop=True)


class DataPreprocessor:
    """Full preprocessing pipeline: clean → engineer → encode → scale → split."""

    def __init__(self, seed: int = CONFIG.random_seed):
        self.seed = seed
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scalers:        Dict[str, RobustScaler]  = {}
        self.feature_names:  Dict[str, List[str]]     = {}

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().drop_duplicates()
        for c in df.select_dtypes(include="object"):
            df[c] = df[c].str.strip().fillna(df[c].mode().iloc[0] if not df[c].mode().empty else "Unknown")
        for c in df.select_dtypes(include=np.number):
            df[c] = df[c].fillna(df[c].median())
        if "salary_usd" in df:
            q1, q99 = df["salary_usd"].quantile([0.01,0.99])
            df["salary_usd"] = df["salary_usd"].clip(q1, q99)
        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        edu_map = {"High School":0,"Associate":1,"Bachelor":2,"Master":3,"PhD":4}
        exp_map = {"Entry":0,"Mid":1,"Senior":2,"Lead":3,"Principal":4,"Director":5}
        if "education" in df:
            df["edu_numeric"] = df["education"].map(edu_map).fillna(2)
        if "years_experience" in df and "edu_numeric" in df:
            df["exp_x_edu"] = df["years_experience"] * df["edu_numeric"]
        if "experience_level" in df:
            df["seniority_score"] = df["experience_level"].map(exp_map).fillna(1)
        premium = ["Machine Learning","Deep Learning","PyTorch","TensorFlow","AWS","Kubernetes","Spark","Scala","LangChain"]
        if "skills" in df:
            df["premium_skill_count"] = df["skills"].apply(
                lambda s: sum(1 for sk in premium if isinstance(s,str) and sk.lower() in s.lower())
            )
        if "salary_usd" in df:
            df["log_salary"] = np.log1p(df["salary_usd"])
        big_tech = {"Google","Amazon","Microsoft","Meta","Apple","Netflix","OpenAI"}
        if "company" in df:
            df["is_big_tech"] = df["company"].isin(big_tech).astype(int)
        high_col = {"San Francisco","New York","Seattle","Boston"}
        if "city" in df:
            df["is_high_col"] = df["city"].isin(high_col).astype(int)
        if "num_skills" in df and "years_experience" in df:
            df["skills_per_year"] = df["num_skills"] / (df["years_experience"] + 1)
        if "open_source_contribs" in df:
            df["is_open_source"] = (df["open_source_contribs"] > 0).astype(int)
        return df

    def _encode(self, df: pd.DataFrame, cols: List[str], fit: bool = True) -> pd.DataFrame:
        df = df.copy()
        for col in cols:
            if col not in df.columns:
                continue
            if fit or col not in self.label_encoders:
                le = LabelEncoder()
                df[col + "_enc"] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                df[col + "_enc"] = df[col].astype(str).apply(
                    lambda x: int(le.transform([x])[0]) if x in le.classes_ else -1
                )
        return df

    def _split(self, X, y, stratify=None):
        if stratify is not None:
            try:
                unique_classes, counts = np.unique(stratify, return_counts=True)
                if np.min(counts) < 2:
                    stratify = None
            except Exception:
                stratify = None
        return train_test_split(X, y, test_size=CONFIG.test_size,
                                random_state=self.seed, stratify=stratify)

    def prepare_salary(self, df: pd.DataFrame):
        cat_cols = ["job_role","experience_level","education","city","company","industry","certification","remote_preference"]
        df = self._encode(df, cat_cols)
        feats = [c for c in [
            "job_role_enc","experience_level_enc","years_experience","education_enc",
            "city_enc","company_enc","industry_enc","certification_enc","num_skills",
            "github_repos","publications","open_source_contribs","remote_preference_enc",
            "has_python","has_sql","has_cloud","has_ml","has_docker",
            "edu_numeric","exp_x_edu","seniority_score","premium_skill_count",
            "is_big_tech","is_high_col","skills_per_year","is_open_source",
        ] if c in df.columns]
        X = df[feats].values
        y = df["log_salary"].values
        sc = RobustScaler()
        X  = sc.fit_transform(X)
        self.scalers["salary"]      = sc
        self.feature_names["salary"] = feats
        X_tr, X_te, y_tr, y_te = self._split(X, y)
        return X_tr, X_te, y_tr, y_te, feats

    def prepare_role(self, df: pd.DataFrame):
        cat_cols = ["experience_level","education","city","company","industry","certification","remote_preference"]
        df = self._encode(df, cat_cols)
        feats = [c for c in [
            "experience_level_enc","years_experience","education_enc","city_enc",
            "company_enc","industry_enc","certification_enc","num_skills","github_repos",
            "publications","open_source_contribs","remote_preference_enc",
            "has_python","has_sql","has_cloud","has_ml","has_docker",
            "seniority_score","premium_skill_count","edu_numeric","is_big_tech","skills_per_year",
        ] if c in df.columns]
        le = LabelEncoder()
        y  = le.fit_transform(df["job_role"])
        self.label_encoders["job_role"] = le
        X  = df[feats].values
        sc = RobustScaler()
        X  = sc.fit_transform(X)
        self.scalers["role"]      = sc
        self.feature_names["role"] = feats
        X_tr, X_te, y_tr, y_te = self._split(X, y, stratify=y)
        return X_tr, X_te, y_tr, y_te, feats, le

    def prepare_ats(self, df: pd.DataFrame):
        df = self._encode(df, ["edu_level"])
        feats = [c for c in [
            "has_summary","has_skills_sec","has_projects","has_certif","has_linkedin",
            "has_github","n_pages","n_jobs","n_skills_listed","n_action_verbs",
            "n_quantified","word_count","spelling_errors","edu_level_enc","years_exp",
        ] if c in df.columns]
        X  = df[feats].values
        y  = df["ats_score"].values
        sc = RobustScaler()
        X  = sc.fit_transform(X)
        self.scalers["ats"]      = sc
        self.feature_names["ats"] = feats
        X_tr, X_te, y_tr, y_te = self._split(X, y)
        return X_tr, X_te, y_tr, y_te, feats

    def save(self, path: str) -> None:
        joblib.dump(self, path)
        logger.info(f"Preprocessor saved → {path}")

    @classmethod
    def load(cls, path: str) -> "DataPreprocessor":
        return joblib.load(path)
