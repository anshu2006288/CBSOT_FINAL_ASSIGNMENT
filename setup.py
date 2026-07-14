"""
setup.py — Quick environment verification for AI Career Coach
Run: python setup.py
"""

import sys
import subprocess
import os

MIN_PYTHON = (3, 12)

def check_python():
    v = sys.version_info
    if v < MIN_PYTHON:
        print(f"❌ Python {v.major}.{v.minor} detected. Need Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+")
        sys.exit(1)
    print(f"✅ Python {v.major}.{v.minor}.{v.micro}")


def check_packages():
    """Verify all critical packages are installed."""
    checks = [
        ("sentence-transformers","sentence_transformers"),
        ("numpy",              "numpy"),
        ("pandas",             "pandas"),
        ("scikit-learn",       "sklearn"),
        ("xgboost",            "xgboost"),
        ("lightgbm",           "lightgbm"),
        ("catboost",           "catboost"),
        ("tensorflow",         "tensorflow"),
        ("groq",               "groq"),
        ("langchain",          "langchain"),
        ("langchain_groq",     "langchain_groq"),
        ("langgraph",          "langgraph"),
        ("faiss-cpu",          "faiss"),
        ("gradio",             "gradio"),
        ("PyMuPDF",            "fitz"),
        ("pdfplumber",         "pdfplumber"),
        ("python-docx",        "docx"),
        ("reportlab",          "reportlab"),
        ("plotly",             "plotly"),
        ("duckduckgo-search",  "duckduckgo_search"),
        ("shap",               "shap"),
        ("nltk",               "nltk"),
        ("spacy",              "spacy"),
        ("python-dotenv",      "dotenv"),
        ("tenacity",           "tenacity"),
    ]
    missing = []
    for pkg_name, import_name in checks:
        try:
            __import__(import_name)
            print(f"  ✅ {pkg_name}")
        except ImportError:
            print(f"  ❌ {pkg_name}  ← MISSING")
            missing.append(pkg_name)
    return missing


def check_env():
    """Check .env configuration."""
    from dotenv import load_dotenv
    load_dotenv()
    key = os.getenv("GROQ_API_KEY","")
    if key and key != "gsk_your_key_here" and key.startswith("gsk_"):
        print(f"  ✅ GROQ_API_KEY configured ({key[:8]}...)")
    else:
        print("  ⚠️  GROQ_API_KEY not set or invalid")
        print("      → Get a free key at https://console.groq.com")
        print("      → Set it in .env: GROQ_API_KEY=gsk_your_key_here")


def check_spacy():
    """Check spaCy model."""
    try:
        import spacy
        spacy.load("en_core_web_sm")
        print("  ✅ spaCy en_core_web_sm model")
    except OSError:
        print("  ⚠️  spaCy model missing → run: python -m spacy download en_core_web_sm")
    except ImportError:
        print("  ❌ spaCy not installed")


def check_tesseract():
    """Check Tesseract OCR."""
    from dotenv import load_dotenv
    load_dotenv()
    path = os.getenv("TESSERACT_PATH","")
    try:
        import pytesseract
        if path:
            pytesseract.pytesseract.tesseract_cmd = path
        pytesseract.get_tesseract_version()
        print("  ✅ Tesseract OCR")
    except Exception:
        print("  ⚠️  Tesseract OCR not found (PDF-to-image OCR disabled)")
        print("      → Windows: https://github.com/UB-Mannheim/tesseract/wiki")
        print("      → Mac:     brew install tesseract")
        print("      → Linux:   sudo apt-get install tesseract-ocr")


def check_nltk():
    """Download required NLTK data."""
    import nltk
    required = ["punkt","stopwords","wordnet","averaged_perceptron_tagger",
                "maxent_ne_chunker","words","punkt_tab"]
    for pkg in required:
        try:
            nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else pkg)
            print(f"  ✅ NLTK {pkg}")
        except LookupError:
            print(f"  📥 Downloading NLTK {pkg}...")
            nltk.download(pkg, quiet=True)


def main():
    print("\n" + "="*60)
    print("🔍 AI Career Coach — Environment Setup Checker")
    print("="*60)

    print("\n🐍 Python Version:")
    check_python()

    print("\n📦 Package Installation:")
    missing = check_packages()

    print("\n🔑 API Keys (.env):")
    try:
        check_env()
    except Exception as e:
        print(f"  ❌ .env error: {e}")

    print("\n🔤 spaCy Model:")
    try:
        check_spacy()
    except Exception as e:
        print(f"  ⚠️  {e}")

    print("\n📝 Tesseract OCR:")
    try:
        check_tesseract()
    except Exception as e:
        print(f"  ⚠️  {e}")

    print("\n📚 NLTK Data:")
    try:
        check_nltk()
    except Exception as e:
        print(f"  ⚠️  {e}")

    print("\n" + "="*60)
    if missing:
        print(f"⚠️  {len(missing)} package(s) missing. Run:")
        print(f"   pip install -r requirements.txt")
    else:
        print("✅ All packages installed!")
        print("\n🚀 Ready to launch:")
        print("   python app.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
