"""
FastAPI Web Application & Research Dashboard for:
"The Relevance Asymmetry in Persona Prompting: A Structured Narrative Review,
Normative Framework, and Reproducible Protocol for Large Language Models"
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.protocol import (
    DEFAULT_PERSONAS,
    build_messages,
    build_prompt_diff,
    call_live_llm,
    compute_protocol_analysis,
    extract_answer,
    is_correct,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
STATIC_DIR = ROOT / "static"

app = FastAPI(
    title="Relevance Asymmetry in Persona Prompting",
    description="Interactive Model Behaviour Dashboard, Statistical Protocol Analyzer, and Live Persona Testing Lab (ComSIA 2027)",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def load_json(name: str) -> Any:
    path = DATA_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Data file {name} not found")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


SAMPLE_QUESTIONS = [
    {
        "id": "gsm8k_test_13",
        "label": "GSM8K Test #13 (Discordant: Baseline Wrong, Expert Fixed)",
        "question": (
            "Melanie is a door-to-door saleswoman. She sold a third of her vacuum cleaners at the green house, "
            "2 more to the red house, and half of what was left at the orange house. If Melanie has 5 vacuum "
            "cleaners left, how many did she start with?"
        ),
        "gold": 18,
        "recorded": {
            "baseline": {"pred": 15, "correct": False, "note": "Recorded Qwen2.5-3B-Instruct output: 15 (Incorrect)"},
            "expert": {"pred": 18, "correct": True, "note": "Recorded Qwen2.5-3B-Instruct output: 18 (Correct)"},
            "irrelevant": {"pred": 2, "correct": False, "note": "Recorded Qwen2.5-3B-Instruct output: 2 (Incorrect)"},
        },
    },
    {
        "id": "gsm8k_test_51",
        "label": "GSM8K Test #51 (All Conditions Correct)",
        "question": (
            "Tom's ship can travel at 10 miles per hour. He is sailing from 1 to 4 PM. "
            "He then travels back at a rate of 6 mph. How long does it take him to get back?"
        ),
        "gold": 5,
        "recorded": {
            "baseline": {"pred": 5, "correct": True, "note": "Recorded Qwen2.5-3B-Instruct output: 5 (Correct)"},
            "expert": {"pred": 5, "correct": True, "note": "Recorded Qwen2.5-3B-Instruct output: 5 (Correct)"},
            "irrelevant": {"pred": 5, "correct": True, "note": "Recorded Qwen2.5-3B-Instruct output: 5 (Correct)"},
        },
    },
    {
        "id": "gsm8k_test_54",
        "label": "GSM8K Test #54 (Discordant: Expert Fixed, Irrelevant Wrong)",
        "question": (
            "The Doubtfire sisters are driving home with 7 kittens adopted from the local animal shelter when "
            "their mother calls to inform them that their two house cats have just had kittens. She says that "
            "Patchy, the first cat, has had thrice the number of adopted kittens, while Trixie, the other cat, "
            "has had 12. How many kittens does the Doubtfire family now have?"
        ),
        "gold": 40,
        "recorded": {
            "baseline": {"pred": 33, "correct": False, "note": "Recorded Qwen2.5-3B-Instruct output: 33 (Incorrect)"},
            "expert": {"pred": 40, "correct": True, "note": "Recorded Qwen2.5-3B-Instruct output: 40 (Correct)"},
            "irrelevant": {"pred": 55, "correct": False, "note": "Recorded Qwen2.5-3B-Instruct output: 55 (Incorrect)"},
        },
    },
    {
        "id": "gsm8k_train_315",
        "label": "GSM8K Train #315 (Validation Smoke-Test: Truncation Example)",
        "question": (
            "There are enough provisions in a castle to feed 300 people for 90 days. After 30 days, "
            "100 people leave the castle. How many more days are left until all the food runs out?"
        ),
        "gold": 90,
        "recorded": {
            "baseline": {"pred": 90, "correct": True, "note": "495 tokens, extracted via \\boxed{} -> 90 (Correct)"},
            "expert": {"pred": 90, "correct": True, "note": "386 tokens, extracted via #### -> 90 (Correct)"},
            "irrelevant": {"pred": None, "correct": False, "note": "Hit 512-token limit (no extractable number)"},
        },
    },
]


class ExtractRequest(BaseModel):
    text: str
    gold: float | None = None
    allow_fallback: bool = True


class AnalyzeRequest(BaseModel):
    n: int = Field(50, ge=1, le=100000)
    k_baseline: int = Field(44, ge=0)
    k_expert: int = Field(47, ge=0)
    k_irrelevant: int = Field(42, ge=0)
    b_expert: int | None = Field(3, ge=0)
    c_expert: int | None = Field(0, ge=0)
    b_irrelevant: int | None = Field(1, ge=0)
    c_irrelevant: int | None = Field(3, ge=0)
    alpha: float = Field(0.05, gt=0.0, lt=1.0)
    eps: float = Field(0.0, ge=0.0)


class LiveRunRequest(BaseModel):
    question: str
    gold: float | None = None
    placement: str = Field("system", pattern="^(system|user)$")
    expert_persona: str = DEFAULT_PERSONAS["expert"]
    irrelevant_persona: str = DEFAULT_PERSONAS["irrelevant"]
    provider: str = Field("demo", pattern="^(demo|huggingface|openai_compatible|ollama)$")
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    api_key: str | None = None
    base_url: str | None = None
    allow_fallback: bool = True


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


def resolve_env_llm() -> dict[str, Any]:
    """Detect live LLM configuration from Railway/environment variables."""
    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("HF_TOKEN")
    )
    provider = os.getenv("LLM_PROVIDER")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL")

    if not provider:
        if os.getenv("GROQ_API_KEY") or os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY"):
            provider = "openai_compatible"
        elif os.getenv("HF_TOKEN"):
            provider = "huggingface"
        else:
            provider = "demo"

    if not base_url:
        if os.getenv("GROQ_API_KEY"):
            base_url = "https://api.groq.com/openai/v1"
        elif os.getenv("OPENROUTER_API_KEY"):
            base_url = "https://openrouter.ai/api/v1"

    if not model:
        if os.getenv("GROQ_API_KEY"):
            model = "qwen/qwen3.8-27b"
        elif os.getenv("OPENROUTER_API_KEY"):
            model = "qwen/qwen3.8-27b:free"
        else:
            model = "Qwen/Qwen2.5-3B-Instruct"

    return {
        "live_ready": bool(api_key),
        "provider": provider,
        "model": model,
        "base_url": base_url or "",
        "api_key": api_key,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    env_cfg = resolve_env_llm()
    return {
        "status": "ok",
        "service": "persona-prompting-eval",
        "live_env_configured": env_cfg["live_ready"],
    }


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    qwen3b = load_json("qwen3b_gsm8k_results.json")
    literature = load_json("literature_comparison.json")
    ollama_path = DATA_DIR / "ollama_qwen15b_results.json"
    ollama = json.loads(ollama_path.read_text(encoding="utf-8")) if ollama_path.exists() else None
    env_cfg = resolve_env_llm()
    return {
        "qwen3b": qwen3b,
        "ollama_qwen15b": ollama,
        "literature": literature,
        "samples": SAMPLE_QUESTIONS,
        "env_live_ready": env_cfg["live_ready"],
        "env_provider": env_cfg["provider"],
        "env_model": env_cfg["model"],
        "env_base_url": env_cfg["base_url"],
    }


@app.post("/api/extract")
def api_extract(req: ExtractRequest) -> dict[str, Any]:
    val, rule = extract_answer(req.text, allow_fallback=req.allow_fallback)
    correct = is_correct(val, req.gold) if req.gold is not None else None
    return {"extracted": val, "rule": rule, "correct": correct}


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest) -> dict[str, Any]:
    for label, k in [("k_baseline", req.k_baseline), ("k_expert", req.k_expert), ("k_irrelevant", req.k_irrelevant)]:
        if k > req.n:
            raise HTTPException(status_code=400, detail=f"{label} ({k}) cannot exceed n ({req.n})")
    return compute_protocol_analysis(
        n=req.n,
        k_baseline=req.k_baseline,
        k_expert=req.k_expert,
        k_irrelevant=req.k_irrelevant,
        b_expert=req.b_expert,
        c_expert=req.c_expert,
        b_irrelevant=req.b_irrelevant,
        c_irrelevant=req.c_irrelevant,
        alpha=req.alpha,
        eps=req.eps,
    )


@app.post("/api/run-personas")
def api_run_personas(req: LiveRunRequest) -> dict[str, Any]:
    personas = {
        "baseline": "",
        "expert": req.expert_persona,
        "irrelevant": req.irrelevant_persona,
    }
    diff_info = build_prompt_diff(req.question, persona_map=personas, placement=req.placement)

    env_cfg = resolve_env_llm()
    provider = req.provider
    api_key = (req.api_key or "").strip() or env_cfg["api_key"]
    base_url = (req.base_url or "").strip() or env_cfg["base_url"] or None
    model = (req.model or "").strip() or env_cfg["model"]

    # Auto-route if user pasted an API key while dropdown stayed on "demo"
    if provider == "demo" and req.api_key and req.api_key.strip():
        key = req.api_key.strip()
        if key.startswith("hf_"):
            provider = "huggingface"
            if model == "Qwen/Qwen2.5-3B-Instruct":
                base_url = base_url or "https://router.huggingface.co/v1/chat/completions"
        elif key.startswith("gsk_"):
            provider = "openai_compatible"
            base_url = base_url or "https://api.groq.com/openai/v1"
            if model == "Qwen/Qwen2.5-3B-Instruct":
                model = "qwen/qwen3.8-27b"
        elif key.startswith("sk-or-"):
            provider = "openai_compatible"
            base_url = base_url or "https://openrouter.ai/api/v1"
            if model == "Qwen/Qwen2.5-3B-Instruct":
                model = "qwen/qwen3.8-27b:free"
        else:
            provider = "openai_compatible"

    if provider == "demo":
        # Check if this matches one of the built-in recorded GSM8K samples
        matched = next((s for s in SAMPLE_QUESTIONS if s["question"].strip() == req.question.strip()), None)
        outputs = {}
        for cond, p in personas.items():
            if matched and cond in matched["recorded"]:
                rec = matched["recorded"][cond]
                pred_str = str(rec["pred"]) if rec["pred"] is not None else "N/A"
                if rec["pred"] is None:
                    raw = f"[Demo Mode - Recorded Qwen2.5-3B-Instruct trace]\n{rec['note']}\n(Stopped at 512 tokens before final answer.)"
                else:
                    fmt = f"#### {pred_str}" if cond == "expert" else f"Therefore, the final answer is \\boxed{{{pred_str}}}."
                    raw = f"[Demo Mode - Recorded Qwen2.5-3B-Instruct Result]\nCondition: {cond} (persona={p!r})\n{rec['note']}\n{fmt}"
            else:
                ans_hint = f"#### {req.gold:g}" if req.gold is not None else "Final answer is 42."
                raw = (
                    f"[Offline Protocol Simulator — connect HuggingFace / OpenAI-compatible / Ollama for live generation]\n"
                    f"Placement: {req.placement} | Persona: {p or '(none)'}\n"
                    f"Simulated output demonstrating extraction pipeline:\n{ans_hint}"
                )
            pred, rule = extract_answer(raw, allow_fallback=req.allow_fallback)
            outputs[cond] = {
                "persona": p or "(none)",
                "raw_output": raw,
                "extracted": pred,
                "rule": rule,
                "correct": is_correct(pred, req.gold) if req.gold is not None else None,
            }
        return {
            "mode": "demo",
            "model": "Recorded Qwen/Qwen2.5-3B-Instruct / Offline Simulator",
            "prompt_diff": diff_info,
            "conditions": outputs,
        }

    # Live LLM execution across all 3 conditions
    outputs = {}
    for cond, p in personas.items():
        msgs = build_messages(p, req.question, placement=req.placement)
        try:
            raw = call_live_llm(
                provider=provider,
                model=model,
                messages=msgs,
                api_key=api_key,
                base_url=base_url,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Live inference failed on '{cond}': {exc}") from exc
        pred, rule = extract_answer(raw, allow_fallback=req.allow_fallback)
        outputs[cond] = {
            "persona": p or "(none)",
            "raw_output": raw,
            "extracted": pred,
            "rule": rule,
            "correct": is_correct(pred, req.gold) if req.gold is not None else None,
        }

    return {
        "mode": provider,
        "model": model,
        "prompt_diff": diff_info,
        "conditions": outputs,
    }
