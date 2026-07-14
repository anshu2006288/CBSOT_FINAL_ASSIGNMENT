"""
config.py — Centralized configuration for AI Career Coach
Loads all settings from .env via python-dotenv
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List
from dotenv import load_dotenv

# Load .env at import time
load_dotenv()


@dataclass
class AppConfig:
    """
    Single source of truth for all application configuration.
    Values are read from environment variables with sensible defaults.
    """

    # ── API ───────────────────────────────────────────────
    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "")
    )

    # ── LLM ───────────────────────────────────────────────
    primary_llm_model:   str = field(default_factory=lambda: os.getenv("PRIMARY_LLM_MODEL",  "llama3-70b-8192"))
    fast_llm_model:      str = field(default_factory=lambda: os.getenv("FAST_LLM_MODEL",     "llama3-8b-8192"))
    long_context_model:  str = field(default_factory=lambda: os.getenv("LONG_CONTEXT_MODEL", "mixtral-8x7b-32768"))
    llm_temperature:   float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.7")))
    llm_max_tokens:      int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS",   "4096")))

    # ── Embeddings ────────────────────────────────────────
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    embedding_dim:   int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "384")))

    # ── RAG ───────────────────────────────────────────────
    chunk_size:    int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE",    "512")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "64")))
    retrieval_k:   int = field(default_factory=lambda: int(os.getenv("RETRIEVAL_K",   "5")))

    # ── ML ────────────────────────────────────────────────
    random_seed: int   = field(default_factory=lambda: int(os.getenv("RANDOM_SEED", "42")))
    test_size:   float = field(default_factory=lambda: float(os.getenv("TEST_SIZE",  "0.2")))
    cv_folds:    int   = field(default_factory=lambda: int(os.getenv("CV_FOLDS",    "5")))
    n_jobs:      int   = -1

    # ── Deep Learning ─────────────────────────────────────
    dl_epochs:        int   = field(default_factory=lambda: int(os.getenv("DL_EPOCHS",       "50")))
    dl_batch_size:    int   = field(default_factory=lambda: int(os.getenv("DL_BATCH_SIZE",   "32")))
    dl_learning_rate: float = field(default_factory=lambda: float(os.getenv("DL_LEARNING_RATE", "0.001")))
    dl_dropout_rate:  float = field(default_factory=lambda: float(os.getenv("DL_DROPOUT_RATE",  "0.3")))
    dl_patience:      int   = field(default_factory=lambda: int(os.getenv("DL_PATIENCE",       "10")))

    # ── Paths ─────────────────────────────────────────────
    data_dir:    str = field(default_factory=lambda: os.getenv("DATA_DIR",    "./data"))
    models_dir:  str = field(default_factory=lambda: os.getenv("MODELS_DIR",  "./models_store"))
    reports_dir: str = field(default_factory=lambda: os.getenv("REPORTS_DIR", "./reports"))
    uploads_dir: str = field(default_factory=lambda: os.getenv("UPLOADS_DIR", "./uploads"))
    cache_dir:   str = field(default_factory=lambda: os.getenv("CACHE_DIR",   "./cache"))
    faiss_dir:   str = field(default_factory=lambda: os.getenv("FAISS_DIR",   "./faiss_index"))

    # ── Gradio ────────────────────────────────────────────
    gradio_share:       bool = field(default_factory=lambda: os.getenv("GRADIO_SHARE", "False").lower() == "true")
    gradio_port:        int  = field(default_factory=lambda: int(os.getenv("GRADIO_PORT", "7860")))
    gradio_server_name: str  = field(default_factory=lambda: os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"))
    debug_mode:         bool = field(default_factory=lambda: os.getenv("DEBUG_MODE", "False").lower() == "true")

    # ── OCR ───────────────────────────────────────────────
    tesseract_path: str = field(default_factory=lambda: os.getenv("TESSERACT_PATH", ""))

    # ── App Metadata ──────────────────────────────────────
    app_name:    str = "AI Career Intelligence & Placement Coach"
    app_version: str = "1.0.0"

    # ── Domain Knowledge ──────────────────────────────────
    job_roles: List[str] = field(default_factory=lambda: [
        "Data Scientist", "Machine Learning Engineer", "AI Engineer",
        "Backend Developer", "Frontend Developer", "Full Stack Developer",
        "Data Analyst", "DevOps Engineer", "Cloud Architect",
        "NLP Engineer", "Computer Vision Engineer", "Data Engineer",
    ])
    experience_levels: List[str] = field(default_factory=lambda: [
        "Entry", "Mid", "Senior", "Lead", "Principal", "Director",
    ])
    education_levels: List[str] = field(default_factory=lambda: [
        "High School", "Associate", "Bachelor", "Master", "PhD",
    ])
    us_cities: List[str] = field(default_factory=lambda: [
        "San Francisco", "New York", "Seattle", "Austin", "Boston",
        "Chicago", "Los Angeles", "Denver", "Remote", "Atlanta",
    ])
    companies: List[str] = field(default_factory=lambda: [
        "Google", "Amazon", "Microsoft", "Meta", "Apple", "Netflix",
        "Uber", "Airbnb", "Stripe", "Databricks", "Snowflake", "OpenAI",
        "Startup", "MidSize Corp", "Enterprise Inc",
    ])
    industries: List[str] = field(default_factory=lambda: [
        "Tech", "Finance", "Healthcare", "E-Commerce", "SaaS",
        "Consulting", "Gaming", "Automotive", "Education", "Telecom",
    ])
    ats_weights: Dict[str, float] = field(default_factory=lambda: {
        "keywords": 0.30, "formatting": 0.20, "experience": 0.20,
        "skills": 0.15, "education": 0.10, "action_verbs": 0.05,
    })
    supported_formats: List[str] = field(default_factory=lambda: [
        ".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"
    ])

    def create_dirs(self) -> None:
        """Create all required directories if they don't exist."""
        dirs = [
            self.data_dir, self.models_dir, self.reports_dir,
            self.uploads_dir, self.cache_dir, self.faiss_dir,
            os.path.join(self.data_dir, "raw"),
            os.path.join(self.data_dir, "processed"),
            os.path.join(self.models_dir, "ml"),
            os.path.join(self.models_dir, "dl"),
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)

    def validate(self) -> list[str]:
        """Return list of validation warnings."""
        warnings = []
        if not self.groq_api_key or self.groq_api_key == "gsk_your_key_here":
            warnings.append("GROQ_API_KEY not set — LLM features will be disabled")
        if self.tesseract_path and not os.path.exists(self.tesseract_path):
            warnings.append(f"TESSERACT_PATH not found: {self.tesseract_path} — OCR disabled")
        return warnings


# Singleton instance
CONFIG = AppConfig()
