"""
modules/ml_engine.py
ML Tournament, DNN, RAG System, Multi-Agent (LangGraph),
Interview/Coding/Cover Letter/LinkedIn/Roadmap generators.
"""

from __future__ import annotations

# Windows DLL loading workaround: import torch before other C-extensions (like xgboost, lightgbm, catboost, faiss)
try:
    import torch
except ImportError:
    pass
import os
import re
import json
import time
import pickle
import random
import datetime
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, TypedDict, Annotated
import operator

import numpy as np
import pandas as pd
import joblib
import faiss
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    mean_squared_error, mean_absolute_error, r2_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    VotingClassifier, StackingClassifier,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sentence_transformers import SentenceTransformer
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_OK = True
except Exception:
    LANGGRAPH_OK = False

from config import CONFIG
from utils import get_llm, truncate_text, logger


# ══════════════════════════════════════════════════════════════
# ML TOURNAMENT
# ══════════════════════════════════════════════════════════════
class MLTournament:
    """
    AutoML tournament: trains 13+ models, selects the best.
    Supports classification and regression tasks.
    """

    def __init__(self, task: Literal["classification","regression"],
                 name: str = "ML Task", seed: int = CONFIG.random_seed):
        self.task   = task
        self.name   = name
        self.seed   = seed
        self.results: List[Dict] = []
        self.best_model  = None
        self.best_score  = -np.inf
        self.best_name   = ""
        self.trained:    Dict[str, Any] = {}

    def _models(self) -> Dict[str, Any]:
        s = self.seed
        if self.task == "classification":
            base = {
                "Logistic Regression":  LogisticRegression(max_iter=500, C=1.0, random_state=s, n_jobs=-1),
                "Decision Tree":        DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=s),
                "Random Forest":        RandomForestClassifier(n_estimators=150, max_depth=12, random_state=s, n_jobs=-1),
                "Extra Trees":          ExtraTreesClassifier(n_estimators=150, max_depth=12, random_state=s, n_jobs=-1),
                "Gradient Boosting":    GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=5, random_state=s),
                "AdaBoost":             AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=s),
                "XGBoost":              XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6, subsample=0.8,
                                            colsample_bytree=0.8, eval_metric="mlogloss", random_state=s, n_jobs=-1, verbosity=0),
                "LightGBM":             LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=63,
                                            subsample=0.8, colsample_bytree=0.8, random_state=s, n_jobs=-1, verbose=-1),
                "CatBoost":             CatBoostClassifier(iterations=200, learning_rate=0.05, depth=6, random_seed=s, verbose=0),
                "SVM":                  SVC(kernel="rbf", C=1.0, probability=True, random_state=s),
                "KNN":                  KNeighborsClassifier(n_neighbors=9, weights="distance", n_jobs=-1),
                "Naive Bayes":          GaussianNB(),
                "Voting Ensemble":      VotingClassifier(estimators=[
                    ("rf",  RandomForestClassifier(n_estimators=100, random_state=s, n_jobs=-1)),
                    ("xgb", XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=s, verbosity=0, n_jobs=-1, eval_metric="mlogloss")),
                    ("lgb", LGBMClassifier(n_estimators=100, random_state=s, verbose=-1, n_jobs=-1)),
                ], voting="soft", n_jobs=-1),
            }
            return base
        else:
            return {
                "Ridge Regression":   Ridge(alpha=1.0),
                "Decision Tree":      DecisionTreeRegressor(max_depth=10, min_samples_leaf=5, random_state=s),
                "Random Forest":      RandomForestRegressor(n_estimators=150, max_depth=12, random_state=s, n_jobs=-1),
                "Extra Trees":        ExtraTreesRegressor(n_estimators=150, max_depth=12, random_state=s, n_jobs=-1),
                "Gradient Boosting":  GradientBoostingRegressor(n_estimators=120, learning_rate=0.08, max_depth=5, random_state=s),
                "AdaBoost":           AdaBoostRegressor(n_estimators=100, learning_rate=0.5, random_state=s),
                "XGBoost":            XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, subsample=0.8,
                                          colsample_bytree=0.8, random_state=s, n_jobs=-1, verbosity=0),
                "LightGBM":           LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=63,
                                          subsample=0.8, colsample_bytree=0.8, random_state=s, n_jobs=-1, verbose=-1),
                "CatBoost":           CatBoostRegressor(iterations=200, learning_rate=0.05, depth=6, random_seed=s, verbose=0),
                "KNN":                KNeighborsRegressor(n_neighbors=9, weights="distance", n_jobs=-1),
            }

    def _evaluate(self, model, name, X_tr, X_te, y_tr, y_te) -> Dict:
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        train_t = time.perf_counter() - t0
        t1 = time.perf_counter()
        y_pred = model.predict(X_te)
        infer_t = time.perf_counter() - t1
        if self.task == "classification":
            acc  = accuracy_score(y_te, y_pred)
            f1   = f1_score(y_te, y_pred, average="weighted", zero_division=0)
            cv   = cross_val_score(model, X_tr, y_tr, cv=3, scoring="accuracy", n_jobs=-1)
            return {"model":name,"accuracy":acc,"f1":f1,
                    "precision":precision_score(y_te,y_pred,average="weighted",zero_division=0),
                    "recall":recall_score(y_te,y_pred,average="weighted",zero_division=0),
                    "cv_mean":cv.mean(),"cv_std":cv.std(),
                    "train_time_s":train_t,"infer_time_ms":infer_t*1000,"primary_score":f1}
        else:
            rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
            r2   = r2_score(y_te, y_pred)
            cv   = cross_val_score(model, X_tr, y_tr, cv=3, scoring="r2", n_jobs=-1)
            return {"model":name,"rmse":rmse,"mae":mean_absolute_error(y_te,y_pred),
                    "r2":r2,"cv_r2_mean":cv.mean(),"cv_r2_std":cv.std(),
                    "train_time_s":train_t,"infer_time_ms":infer_t*1000,"primary_score":r2}

    def run(self, X_tr, X_te, y_tr, y_te, skip_slow: bool = True) -> pd.DataFrame:
        slow = {"SVM","SVR","Stacking Ensemble"}
        print(f"\n{'='*55}\n🏆 Tournament: {self.name} ({self.task})\n{'='*55}")
        for name, model in self._models().items():
            if skip_slow and name in slow:
                print(f"  ⏭  Skipping {name}")
                continue
            try:
                print(f"  🔄 {name:<28}", end="", flush=True)
                m = self._evaluate(model, name, X_tr, X_te, y_tr, y_te)
                self.results.append(m)
                self.trained[name] = model
                if m["primary_score"] > self.best_score:
                    self.best_score = m["primary_score"]
                    self.best_model = model
                    self.best_name  = name
                if self.task == "classification":
                    print(f" ✅ Acc={m['accuracy']:.4f} F1={m['f1']:.4f} [{m['train_time_s']:.1f}s]")
                else:
                    print(f" ✅ R²={m['r2']:.4f} RMSE={m['rmse']:.4f} [{m['train_time_s']:.1f}s]")
            except Exception as e:
                print(f" ❌ {e}")
        lb = pd.DataFrame(self.results).sort_values("primary_score", ascending=False).reset_index(drop=True)
        lb.insert(0, "rank", range(1, len(lb)+1))
        return lb

    def save_best(self, path: str) -> None:
        joblib.dump(self.best_model, path)
        print(f"  💾 Saved '{self.best_name}' → {path}")


# ══════════════════════════════════════════════════════════════
# RAG SYSTEM
# ══════════════════════════════════════════════════════════════
CAREER_KNOWLEDGE = [
    """Resume Writing Best Practices: Use strong action verbs (led, built, reduced).
    Quantify every achievement (increased revenue 30%, reduced latency 40ms).
    Keep to 1-2 pages. ATS-friendly: no tables/headers/images. Include GitHub and LinkedIn URLs.
    Tailor resume to every job description. Use standard sections: Summary, Skills, Experience, Education.""",

    """Salary Negotiation: Never give the first number. Research via Glassdoor, Levels.fyi, LinkedIn Salary.
    FAANG total comp = base + RSUs (2-4x base) + bonus + signing. Always negotiate — 84% of employers expect it.
    Counter with target + 15-20%. Use competing offers as leverage. Negotiate remote work, PTO, and dev budget.""",

    """ML Interview Prep: Master bias-variance tradeoff, overfitting, regularization (L1/L2/Dropout).
    Know gradient descent (SGD, Adam, RMSProp). Ensemble methods: bagging (RF) vs boosting (XGBoost/LightGBM).
    Explain transformer architecture, attention mechanism, BERT/GPT. Practice system design:
    recommendation engine, fraud detection, search ranking. Know precision/recall/F1, RMSE/MAE/R2.""",

    """Job Search Strategy: Apply to 10-15 positions/week. Use the 70% rule. Target in tiers:
    Tier 1 (FAANG), Tier 2 (strong companies), Tier 3 (fallbacks).
    Networking = 70-80% of placements. Reach out to 5 LinkedIn contacts per week.
    Ask for informational interviews. Track all applications. Follow up after 1 week.""",

    """LLM Engineering Skills 2024: Prompt engineering (chain-of-thought, few-shot, RAG).
    LangChain, LlamaIndex for orchestration. Vector databases: FAISS, Pinecone, Weaviate, Chroma.
    Fine-tuning: LoRA, QLoRA, PEFT. Evaluation: BLEU, ROUGE, BERTScore.
    Deployment: vLLM, TensorRT-LLM. Know Groq, Together AI, Replicate APIs.""",

    """Data Science Career Progression: Analyst → Junior DS → Senior DS → Lead/Principal → Director/VP.
    FAANG levels L3-L7. Salary: Entry $100-140K → Senior $160-220K → Principal $250-400K+.
    Key skills per level: Entry (SQL, Python, stats) → Mid (ML, A/B testing) → Senior (system design, mentoring).""",

    """System Design for ML Engineers: Load balancers, CDNs, Redis caching, Kafka queues, feature stores (Feast/Tecton),
    model serving (TorchServe/Triton), monitoring (MLflow/W&B/Evidently).
    Common problems: recommendation engine, fraud detection, search ranking, ad click prediction.
    Discuss: data collection, feature engineering, training, online serving, A/B testing, monitoring, feedback loops.""",

    """Certifications 2024: Cloud: AWS ML Specialty, GCP Professional ML Engineer, Azure AI Engineer.
    ML: TensorFlow Developer Certificate, Databricks Certified ML Professional.
    Data: dbt Analytics Engineer, Snowflake. DevOps: Kubernetes CKA/CKAD, Terraform Associate.
    Each certification adds $10K-40K salary premium on average.""",
]


class RAGSystem:
    """FAISS-based RAG with SentenceTransformers embeddings and Groq generation."""

    def __init__(self):
        self._embedder: Optional[SentenceTransformer] = None
        self._index:    Optional[faiss.Index]          = None
        self._chunks:   List[str]  = []
        self._sources:  List[str]  = []
        self._dim:      int        = CONFIG.embedding_dim
        self.built:     bool       = False
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CONFIG.chunk_size,
            chunk_overlap=CONFIG.chunk_overlap,
            separators=["\n\n","\n",". "," ",""],
        )

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            print("  📥 Loading embedding model...")
            self._embedder = SentenceTransformer(CONFIG.embedding_model)
            self._dim = self._embedder.encode(["test"]).shape[1]
            print(f"  ✅ Embedder ready (dim={self._dim})")
        return self._embedder

    def add_documents(self, docs: List[str], sources: List[str] = None,
                      show_progress: bool = True) -> int:
        sources = sources or [f"doc_{i}" for i in range(len(docs))]
        all_chunks, all_sources = [], []
        for doc, src in zip(docs, sources):
            chunks = self.splitter.split_text(doc)
            all_chunks.extend(chunks)
            all_sources.extend([src]*len(chunks))
        if show_progress:
            print(f"  📄 {len(docs)} docs → {len(all_chunks)} chunks")
        embs = self.embedder.encode(all_chunks, batch_size=64,
                                    show_progress_bar=show_progress,
                                    normalize_embeddings=True)
        if self._index is None:
            self._index = faiss.IndexFlatIP(self._dim)
        self._index.add(embs.astype(np.float32))
        self._chunks.extend(all_chunks)
        self._sources.extend(all_sources)
        self.built = True
        print(f"  ✅ FAISS: {self._index.ntotal} vectors")
        return len(all_chunks)

    def retrieve(self, query: str, k: int = CONFIG.retrieval_k,
                 threshold: float = 0.25) -> List[Dict]:
        if not self.built:
            return []
        k = min(k, len(self._chunks))
        q_emb = self.embedder.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self._index.search(q_emb, k)
        return [{"chunk": self._chunks[i], "source": self._sources[i], "score": float(s)}
                for s, i in zip(scores[0], indices[0])
                if i != -1 and float(s) >= threshold]

    def answer(self, query: str, resume_context: str = "",
               history: List[Dict] = None) -> Dict:
        retrieved = self.retrieve(query)
        ctx = "\n\n".join(
            f"[{r['source']} | score={r['score']:.3f}]\n{r['chunk']}"
            for r in retrieved
        ) if retrieved else "No specific context found."
        res_sec = f"\n\nCandidate Resume:\n{truncate_text(resume_context, 1500)}" if resume_context else ""
        system  = f"""You are an expert AI Career Coach.

Retrieved Knowledge Base Context:
{ctx}{res_sec}

Answer using the context above. Be specific and actionable. Cite [source] when relevant."""
        llm = get_llm()
        if not llm.is_available():
            return {"answer": f"[No API key] Context found:\n{ctx[:400]}",
                    "sources": [r["source"] for r in retrieved], "retrieved": retrieved}
        try:
            msgs = [{"role":"system","content":system}]
            if history:
                msgs.extend(history[-6:])
            msgs.append({"role":"user","content":query})
            answer = llm.generate(prompt=query, messages=msgs, max_tokens=1200,
                                   temperature=0.5, model=CONFIG.fast_llm_model)
        except Exception as e:
            answer = f"[LLM error: {e}]\n\nContext:\n{ctx[:400]}"
        return {"answer": answer, "sources": [r["source"] for r in retrieved], "retrieved": retrieved}

    def save(self, path: str = CONFIG.faiss_dir) -> None:
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self._index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump({"chunks": self._chunks, "sources": self._sources}, f)

    def load(self, path: str = CONFIG.faiss_dir) -> bool:
        idx_path = os.path.join(path, "index.faiss")
        if not os.path.exists(idx_path):
            return False
        self._index = faiss.read_index(idx_path)
        with open(os.path.join(path, "chunks.pkl"), "rb") as f:
            d = pickle.load(f)
            self._chunks  = d["chunks"]
            self._sources = d["sources"]
        self.built = True
        print(f"  ✅ FAISS loaded: {self._index.ntotal} vectors")
        return True


# ══════════════════════════════════════════════════════════════
# MULTI-AGENT SYSTEM (LangGraph)
# ══════════════════════════════════════════════════════════════
class AgentState(TypedDict):
    query:            str
    messages:         Annotated[List[Dict], operator.add]
    resume_data:      Optional[Dict]
    ats_result:       Optional[Dict]
    gap_analysis:     Optional[Dict]
    agent_outputs:    Annotated[List[Dict], operator.add]
    routing_decision: str
    final_answer:     str
    context:          str


class AgentLibrary:
    """Specialist agent functions for the LangGraph pipeline."""

    ROUTING_RULES = {
        "resume_agent":    ["resume","cv","bullet","work history","format","rewrite"],
        "ats_agent":       ["ats","applicant tracking","ats score","keyword"],
        "interview_agent": ["interview","question","prepare","mock","behavioral","technical question"],
        "learning_agent":  ["learn","course","roadmap","resource","study","skill","certification","how to"],
        "planner_agent":   ["plan","schedule","timeline","action item","next step"],
        "career_agent":    ["career","transition","salary","negotiate","promotion","role"],
    }

    def __init__(self, rag: RAGSystem):
        self.rag = rag
        self.llm = get_llm()

    def _call(self, system: str, user: str, max_tokens: int = 900) -> str:
        if not self.llm.is_available():
            return f"[LLM unavailable] Query: {user[:200]}"
        try:
            return self.llm.generate(prompt=user, system_prompt=system,
                                      max_tokens=max_tokens, model=CONFIG.fast_llm_model)
        except Exception as e:
            return f"[Agent error: {e}]"

    def supervisor_node(self, state: AgentState) -> Dict:
        q = state["query"].lower()
        decision = "career_agent"
        for agent, kws in self.ROUTING_RULES.items():
            if any(k in q for k in kws):
                decision = agent
                break
        return {"routing_decision": decision,
                "agent_outputs": [{"supervisor": f"→ {decision}"}]}

    def resume_agent(self, state: AgentState) -> Dict:
        ctx = ""
        if state.get("resume_data"):
            rd = state["resume_data"]
            ctx = f"Skills: {', '.join(rd.get('skills',[])[:10])}\nExp bullets: {len(rd.get('experience',[]))}"
        ans = self._call("You are an expert resume coach. Give specific rewrites.",
                          f"Resume:\n{ctx}\n\nQuestion: {state['query']}")
        return {"agent_outputs": [{"resume_agent": ans}], "final_answer": ans}

    def ats_agent(self, state: AgentState) -> Dict:
        ctx = ""
        if state.get("ats_result"):
            ar = state["ats_result"]
            ctx = f"ATS: {ar.get('total_score','?')}/100 {ar.get('tier','')}\n" + \
                  "; ".join(ar.get("suggestions",[])[:3])
        ans = self._call("You are an ATS expert. Give actionable advice.",
                          f"ATS context:\n{ctx}\n\nQuestion: {state['query']}")
        return {"agent_outputs": [{"ats_agent": ans}], "final_answer": ans}

    def interview_agent(self, state: AgentState) -> Dict:
        ctx = " ".join(r["chunk"][:300] for r in self.rag.retrieve(state["query"], k=2))
        ans = self._call("You are a FAANG interviewer. Give realistic interview prep.",
                          f"Context: {ctx}\n\nQuestion: {state['query']}")
        return {"agent_outputs": [{"interview_agent": ans}], "final_answer": ans}

    def learning_agent(self, state: AgentState) -> Dict:
        gaps = ""
        if state.get("gap_analysis"):
            gaps = "Gaps: " + ", ".join(g.get("skill","") for g in state["gap_analysis"].get("priority_gaps",[])[:5])
        ctx = " ".join(r["chunk"][:200] for r in self.rag.retrieve(state["query"], k=3))
        ans = self._call("You are a learning advisor. Recommend specific courses and projects.",
                          f"{gaps}\nKB: {ctx}\n\nQuestion: {state['query']}")
        return {"agent_outputs": [{"learning_agent": ans}], "final_answer": ans}

    def planner_agent(self, state: AgentState) -> Dict:
        ans = self._call("You are a strategic career planner. Create time-bound action plans.",
                          f"Create a structured action plan for: {state['query']}")
        return {"agent_outputs": [{"planner_agent": ans}], "final_answer": ans}

    def career_agent(self, state: AgentState) -> Dict:
        res = self.rag.answer(query=state["query"],
                               resume_context=state.get("resume_data",{}).get("summary","") if state.get("resume_data") else "",
                               history=state.get("messages",[])[-4:])
        return {"agent_outputs": [{"career_agent": res["answer"]}],
                "context": " ".join(r["chunk"] for r in res["retrieved"]),
                "final_answer": res["answer"]}

    def reviewer_node(self, state: AgentState) -> Dict:
        ans = state.get("final_answer","")
        if len(ans) >= 200:
            return {"agent_outputs": [{"reviewer": "✓ Quality check passed"}]}
        enriched = self._call("Improve this career advice with specific examples and action items.",
                               f"Original:\n{ans}\n\nEnrich with specific advice.", max_tokens=600)
        return {"agent_outputs": [{"reviewer": "Enhanced"}], "final_answer": enriched}


def build_agent_graph(rag: RAGSystem):
    """Build and compile the LangGraph multi-agent pipeline."""
    if not LANGGRAPH_OK:
        return None
    agents = AgentLibrary(rag=rag)
    valid  = {"resume_agent","ats_agent","interview_agent","learning_agent","planner_agent","career_agent"}

    def route(state: AgentState) -> str:
        d = state.get("routing_decision","career_agent")
        return d if d in valid else "career_agent"

    wf = StateGraph(AgentState)
    wf.add_node("supervisor",      agents.supervisor_node)
    wf.add_node("resume_agent",    agents.resume_agent)
    wf.add_node("ats_agent",       agents.ats_agent)
    wf.add_node("interview_agent", agents.interview_agent)
    wf.add_node("learning_agent",  agents.learning_agent)
    wf.add_node("planner_agent",   agents.planner_agent)
    wf.add_node("career_agent",    agents.career_agent)
    wf.add_node("reviewer",        agents.reviewer_node)
    wf.set_entry_point("supervisor")
    wf.add_conditional_edges("supervisor", route,
        {a: a for a in valid})
    for a in valid:
        wf.add_edge(a, "reviewer")
    wf.add_edge("reviewer", END)
    return wf.compile()


# ══════════════════════════════════════════════════════════════
# INTERNET SEARCH
# ══════════════════════════════════════════════════════════════
class SearchTool:
    def __init__(self, max_results: int = 5):
        self.max_results = max_results

    def search(self, query: str) -> List[Dict]:
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                return list(ddgs.text(query, timelimit="m", max_results=self.max_results))
        except Exception as e:
            return [{"title":"Search unavailable","body":str(e),"href":""}]

    def search_with_llm(self, query: str, question: str = None) -> Dict:
        results = self.search(query)
        ctx = "\n\n".join(
            f"[Result {i}: {r.get('title','')}]\n{r.get('body','')[:300]}"
            for i, r in enumerate(results[:5], 1)
        )
        llm = get_llm()
        if not llm.is_available():
            return {"answer": ctx[:600], "sources": [r.get("href","") for r in results]}
        try:
            ans = llm.generate(
                prompt=f"Search results:\n{ctx}\n\nAnswer: {question or query}",
                system_prompt="Summarize web search results accurately. Include specific data and dates.",
                max_tokens=600, model=CONFIG.fast_llm_model,
            )
        except Exception as e:
            ans = ctx[:500] + f"\n[LLM error: {e}]"
        return {"answer": ans, "sources": [r.get("href","") for r in results if r.get("href")]}


# ══════════════════════════════════════════════════════════════
# CONTENT GENERATORS
# ══════════════════════════════════════════════════════════════
class InterviewGenerator:
    FALLBACK: Dict[str, List[str]] = {
        "hr": [
            "Tell me about yourself and why you're interested in this role.",
            "Where do you see yourself in 5 years?",
            "What are your greatest strengths and weaknesses?",
            "Why are you leaving your current position?",
            "What motivates you in your work?",
        ],
        "behavioral": [
            "Tell me about a time you led a project under tight deadlines.",
            "Describe a situation where you resolved a conflict with a teammate.",
            "Give an example of a data-driven decision that had measurable impact.",
            "Tell me about a time you failed and what you learned.",
            "Describe your most complex technical project and your contribution.",
        ],
        "technical": [
            "Explain the bias-variance tradeoff and how you balance it.",
            "How would you handle class imbalance in a classification problem?",
            "Explain the difference between L1 and L2 regularization.",
            "Walk me through how gradient boosting works step by step.",
            "What is data leakage and how do you prevent it?",
            "Explain attention mechanisms in transformers.",
        ],
        "coding": [
            "Implement a function to find the k-th largest element in an array.",
            "Write code to detect a cycle in a linked list.",
            "Implement binary search and analyze its time complexity.",
            "Write a function that groups anagrams from a list of strings.",
            "Implement a LRU cache with O(1) get and put.",
        ],
        "system": [
            "Design a real-time ML feature store for a recommendation system.",
            "How would you architect a fraud detection system for 1M transactions/day?",
            "Design an A/B testing platform for 100+ concurrent experiments.",
            "How would you build a scalable document processing pipeline for 10M PDFs?",
        ],
    }

    def generate(self, resume_data: Dict, target_role: str,
                 company: str = "a top tech company",
                 types: List[str] = None, n: int = 5) -> Dict[str, List[str]]:
        types = types or ["hr","behavioral","technical","coding","system"]
        llm   = get_llm()
        if not llm.is_available():
            return {t: self.FALLBACK.get(t,[])[:n] for t in types}
        skills = ", ".join(resume_data.get("skills",[])[:12])
        prompt = f"""Generate {n} interview questions per category for {target_role} at {company}.
Candidate skills: {skills}

## HR & Culture ({n} questions)
## Behavioral — STAR Method ({n} questions)
## Technical & Conceptual ({n} questions)
## Coding Challenges ({n} questions)
## System Design ({n} questions)

Number each question. Include follow-up probes."""
        try:
            raw = llm.generate(prompt=prompt,
                               system_prompt="You are a senior FAANG interviewer. Give realistic questions.",
                               temperature=0.7, max_tokens=3000)
            return self._parse(raw, types) or {t: self.FALLBACK.get(t,[])[:n] for t in types}
        except Exception:
            return {t: self.FALLBACK.get(t,[])[:n] for t in types}

    def _parse(self, text: str, types: List[str]) -> Dict[str, List[str]]:
        section_map = {
            "hr":["HR","Culture Fit"], "behavioral":["Behavioral","STAR"],
            "technical":["Technical","Conceptual"], "coding":["Coding","Code","Challenge"],
            "system":["System Design","System"],
        }
        result: Dict[str,List[str]] = {t:[] for t in types}
        cur = None
        for line in text.split("\n"):
            ls = line.strip()
            if not ls: continue
            for qt, markers in section_map.items():
                if any(m.lower() in ls.lower() for m in markers) and ls.startswith("#"):
                    cur = qt; break
            if cur and re.match(r"^\d+\.", ls):
                q = re.sub(r"^\d+\.\s*","",ls)
                if len(q) > 15 and cur in result:
                    result[cur].append(q)
        return result


class RoadmapGenerator:
    SYSTEM = """You are an expert career coach at a top-tier tech company with 15+ years experience.
Build precise, actionable 12-month career roadmaps. Use clear phases, weekly goals, and specific resources.
Respond in clean markdown with proper headers."""

    def generate(self, resume_data: Dict, gap_analysis: Dict,
                 target_role: str, current_role: str = "Current role") -> str:
        llm = get_llm()
        if not llm.is_available():
            return self._fallback(target_role, gap_analysis)
        skills  = ", ".join(resume_data.get("skills",[])[:12])
        gaps    = ", ".join(g["skill"] for g in gap_analysis.get("priority_gaps",[])[:6])
        quick   = ", ".join(g["skill"] for g in gap_analysis.get("quick_wins",[])[:4])
        trending= ", ".join(gap_analysis.get("trending_missing",[])[:5])
        prompt  = f"""Generate a DETAILED 12-month career roadmap:

**Candidate:** Current role: {current_role} → Target: {target_role}
**Skills:** {skills}
**Priority gaps:** {gaps}
**Quick wins (< 80h):** {quick}
**Trending to add:** {trending}

## 🎯 Career Goal Summary
## 📅 Phase 1: Foundation (Months 1–3)
## 📅 Phase 2: Building (Months 4–6)
## 📅 Phase 3: Mastery & Job Search (Months 7–12)
## 📆 Sample Weekly Schedule
## 📚 Top Resources (be specific with URLs)
## ✅ 30-Day Action Plan"""
        try:
            return llm.generate(prompt=prompt, system_prompt=self.SYSTEM,
                                 temperature=0.6, max_tokens=4096)
        except Exception as e:
            return self._fallback(target_role, gap_analysis) + f"\n\n_[LLM error: {e}]_"

    def _fallback(self, role: str, gap: Dict) -> str:
        gaps = [g["skill"] for g in gap.get("priority_gaps",[])[:6]]
        return f"""# 🗺️ Career Roadmap: {role}

## Phase 1 (Months 1–3): Foundation
- Learn: {', '.join(gaps[:3])}
- Complete 2 online courses for target role
- Build one portfolio project

## Phase 2 (Months 4–6): Building
- Learn: {', '.join(gaps[3:])}
- Contribute to 1-2 open source projects
- Network with 5+ professionals in target role

## Phase 3 (Months 7–12): Job Search
- Complete interview prep (LeetCode, system design)
- Apply to 10-15 positions/week
- Negotiate offers using salary benchmarks

> Add GROQ_API_KEY to .env for AI-personalized roadmaps."""


class CoverLetterGenerator:
    SYSTEM = """You are an expert career coach and professional writer.
Write cover letters that are genuine, specific (not generic), quantify achievements,
show real enthusiasm, and are 3-4 paragraphs (250-400 words)."""

    def generate(self, resume_data: Dict, jd_text: str,
                 company: str, role: str,
                 style: Literal["professional","startup","creative"] = "professional") -> str:
        llm = get_llm()
        if not llm.is_available():
            return self._fallback(resume_data, company, role)
        skills  = ", ".join(resume_data.get("skills",[])[:10])
        achievements = " | ".join(resume_data.get("achievements",[])[:3])
        style_note = {
            "professional": "Formal, polished, executive tone.",
            "startup":      "Energetic, direct, shows passion and bias for action.",
            "creative":     "Unique opening hook, storytelling, shows personality.",
        }.get(style,"Professional")
        prompt = f"""Write a {style} cover letter for {resume_data.get('name','Candidate')} applying to:
**Role:** {role} at {company}

**Skills:** {skills}
**Achievements:** {achievements[:400]}
**JD excerpt:** {truncate_text(jd_text, 600)}
**Style:** {style_note}

Structure: date block → hook paragraph → proof paragraph → fit paragraph → CTA.
NO generic phrases like 'I am writing to express my interest'."""
        try:
            return llm.generate(prompt=prompt, system_prompt=self.SYSTEM,
                                 temperature=0.7, max_tokens=1500)
        except Exception as e:
            return self._fallback(resume_data, company, role) + f"\n\n[Error: {e}]"

    def _fallback(self, rd: Dict, company: str, role: str) -> str:
        today  = datetime.datetime.now().strftime("%B %d, %Y")
        skills = ", ".join(rd.get("skills",[])[:6])
        return f"""Dear Hiring Manager,

Date: {today}

I am excited to apply for the {role} position at {company}. With expertise in {skills}, I bring hands-on experience delivering measurable impact.

{rd.get('summary','My background aligns directly with your requirements.')}

I would welcome the opportunity to discuss how I can contribute to {company}'s mission.

Sincerely,
{rd.get('name','Candidate')}
{rd.get('email','')} | {rd.get('phone','')}

> Add GROQ_API_KEY to .env for AI-personalized cover letters."""


class LinkedInOptimizer:
    SYSTEM = """You are a LinkedIn profile expert who has helped 1000+ tech professionals land FAANG jobs.
Write compelling, keyword-optimized LinkedIn content that passes LinkedIn's search algorithm."""

    def optimize(self, resume_data: Dict, target_role: str,
                 company_type: str = "FAANG") -> Dict[str, str]:
        llm = get_llm()
        if not llm.is_available():
            return self._fallback(resume_data, target_role)
        skills = ", ".join(resume_data.get("skills",[])[:15])
        prompt = f"""Optimize LinkedIn profile for {resume_data.get('name','Professional')}:
**Target:** {target_role} at {company_type}
**Skills:** {skills}

Generate:
## LinkedIn Headline (120 chars max)
## About Section (2600 chars max, 3 paragraphs)
## Top 20 Skills to List
## Featured Keywords (15 for LinkedIn search)
## 5 Profile Optimization Tips"""
        try:
            raw = llm.generate(prompt=prompt, system_prompt=self.SYSTEM,
                                temperature=0.65, max_tokens=2500)
            return self._parse(raw)
        except Exception:
            return self._fallback(resume_data, target_role)

    def _parse(self, text: str) -> Dict[str,str]:
        keys = {"headline":["Headline"],"about":["About"],"skills":["Skills"],
                "keywords":["Keywords","Featured"],"tips":["Tips","Optimization"]}
        result, cur, buf = {}, None, []
        for line in text.split("\n"):
            ls = line.strip()
            detected = None
            for k, markers in keys.items():
                if any(m.lower() in ls.lower() for m in markers) and ls.startswith("#"):
                    detected = k; break
            if detected:
                if cur: result[cur] = "\n".join(buf).strip()
                cur = detected; buf = []
            elif cur:
                buf.append(ls)
        if cur: result[cur] = "\n".join(buf).strip()
        return result if result else {"content": text}

    def _fallback(self, rd: Dict, role: str) -> Dict[str,str]:
        skills = " | ".join(rd.get("skills",[])[:5])
        return {
            "headline": f"{role} | {skills} | Open to Opportunities",
            "about":    f"{rd.get('name','Professional')} — Results-driven tech professional in {skills}.",
            "skills":   ", ".join(rd.get("skills",[])[:20]),
            "keywords": ", ".join(rd.get("skills",[])[:15]),
            "tips":     "Add GROQ_API_KEY to .env for AI-personalized LinkedIn optimization.",
        }
