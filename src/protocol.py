"""
Core Persona Prompting Evaluation Protocol, Answer Extraction Engine,
and Statistical Framework (Algorithm 1 & Eqs. 1-6).

Matches the exact specifications in:
- `nlp_researchprojectresult (2) (1) (1).ipynb`
- `gsm8k_persona_reproduction.py`
- ComSIA 2027 Paper: "The Relevance Asymmetry in Persona Prompting"
"""

from __future__ import annotations

import difflib
import math
import re
from typing import Any

import requests
from scipy import stats

TASK_TEMPLATE = (
    "Solve the following math problem. Reason step by step, then write your final "
    "numerical answer on the last line in exactly this format:\n"
    "#### <number>\n\n"
    "Problem: {question}"
)

DEFAULT_PERSONAS: dict[str, str] = {
    "baseline": "",
    "expert": "You are an expert mathematics tutor. Think step by step.",
    "irrelevant": "Your name is Alex and your favorite color is blue.",
    "expert_no_cot": "You are an expert mathematics tutor.",
}

NUM_RE = r"-?\s*\$?\s*-?\d[\d,]*(?:\.\d+)?"

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hash", re.compile(rf"####\s*({NUM_RE})")),
    ("boxed", re.compile(rf"\\boxed\{{\s*({NUM_RE})\s*(?:\\?%)?\s*\}}")),
    ("final_answer", re.compile(rf"final answer(?:\s+is)?\s*[:=]?\s*\**\s*({NUM_RE})", re.I)),
    ("answer_is", re.compile(rf"answer\s+is\s*[:=]?\s*\**\s*({NUM_RE})", re.I)),
]


def parse_number(s: str) -> float | None:
    """Parse formatted numeric strings like '$1,250.00' or '-7' into float."""
    s = s.replace("\u2212", "-")
    s = re.sub(r"[\s,$]", "", s).rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_answer(text: str, allow_fallback: bool = True) -> tuple[float | None, str]:
    """Apply the fixed 5-priority answer extraction rules."""
    for name, pat in PATTERNS:
        matches = pat.findall(text)
        if matches:
            val = parse_number(matches[-1])
            if val is not None:
                return val, name
    if allow_fallback:
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        if lines:
            nums = re.findall(NUM_RE, lines[-1])
            if nums:
                val = parse_number(nums[-1])
                if val is not None:
                    return val, "lastline_fallback"
    return None, "none"


def is_correct(pred: float | None, gold: float | None) -> bool:
    """Exact numeric match with float formatting tolerance."""
    return pred is not None and gold is not None and abs(pred - gold) < 1e-6


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score confidence interval (returned as proportions in [0, 1])."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    d = 1.0 + (z ** 2) / n
    centre = (p + (z ** 2) / (2.0 * n)) / d
    half = z * math.sqrt(p * (1.0 - p) / n + (z ** 2) / (4.0 * n ** 2)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def paper_test(k_c: int, k_b: int, n: int) -> dict[str, Any]:
    """Algorithm 1 significance test: Fisher's exact (<5 cell) or two-proportion z-test (Eq. 6)."""
    if n <= 0:
        raise ValueError("n must be positive")
    min_cell = min(k_c, n - k_c, k_b, n - k_b)
    if min_cell < 5:
        odds, p = stats.fisher_exact([[k_c, n - k_c], [k_b, n - k_b]], alternative="two-sided")
        odds_val = None if math.isinf(odds) or math.isnan(odds) else float(odds)
        return {
            "test": "Fisher's exact test",
            "stat_name": "odds ratio",
            "stat": odds_val,
            "p": float(p),
            "min_cell": int(min_cell),
            "reason": f"smallest 2x2 cell = {min_cell} < 5, so Algorithm 1 selects Fisher's exact test",
        }
    pbar = (k_c + k_b) / (2.0 * n)
    denom = math.sqrt(pbar * (1.0 - pbar) * (2.0 / n)) if 0.0 < pbar < 1.0 else 0.0
    z = ((k_c / n) - (k_b / n)) / denom if denom > 0 else 0.0
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "test": "Two-proportion z-test (Eq. 6)",
        "stat_name": "z",
        "stat": float(z),
        "p": p,
        "min_cell": int(min_cell),
        "reason": f"smallest 2x2 cell = {min_cell} >= 5, so Algorithm 1 selects two-proportion z-test",
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Exact paired McNemar binomial test on discordant pairs (b, c)."""
    if b + c == 0:
        return 1.0
    return float(min(1.0, stats.binomtest(min(b, c), b + c, 0.5).pvalue))


def min_detectable_drop(p0: float, n: int, alpha: float = 0.05, power: float = 0.80) -> float | None:
    """Smallest accuracy drop detectable with ~80% power (two-proportion normal approx.)."""
    if n <= 0 or p0 <= 0:
        return None
    need = float(stats.norm.isf(alpha / 2.0) + stats.norm.ppf(power))
    step = 0.005
    d = step
    while d < p0:
        p1 = p0 - d
        se = math.sqrt(p0 * (1.0 - p0) / n + p1 * (1.0 - p1) / n)
        if se > 0 and (d / se) >= need:
            return round(d, 4)
        d += step
    return None


def compute_protocol_analysis(
    n: int,
    k_baseline: int,
    k_expert: int,
    k_irrelevant: int,
    b_expert: int | None = None,
    c_expert: int | None = None,
    b_irrelevant: int | None = None,
    c_irrelevant: int | None = None,
    alpha: float = 0.05,
    eps: float = 0.0,
) -> dict[str, Any]:
    """Run full Algorithm 1 + Eqs. 1-6 analysis for any condition counts."""
    a_b = k_baseline / n
    a_e = k_expert / n
    a_r = k_irrelevant / n
    delta_e = a_e - a_b
    delta_r = a_r - a_b
    delta_gamma = 1.0 / n
    gamma = abs(delta_r) / max(abs(delta_e), delta_gamma)

    test_e = paper_test(k_expert, k_baseline, n)
    test_r = paper_test(k_irrelevant, k_baseline, n)

    mcn_e = mcnemar_exact(b_expert, c_expert) if (b_expert is not None and c_expert is not None) else None
    mcn_r = mcnemar_exact(b_irrelevant, c_irrelevant) if (b_irrelevant is not None and c_irrelevant is not None) else None

    eq2 = (delta_e >= -eps) or (test_e["p"] >= alpha)
    eq3 = test_r["p"] >= alpha
    mdd = min_detectable_drop(a_b, n, alpha=alpha, power=0.80)

    return {
        "n": n,
        "alpha": alpha,
        "eps": eps,
        "delta_gamma": round(delta_gamma, 4),
        "accuracies": {
            "baseline": {"correct": k_baseline, "acc": round(a_b, 4), "wilson_ci_95": [round(x * 100, 1) for x in wilson_ci(k_baseline, n)]},
            "expert": {"correct": k_expert, "acc": round(a_e, 4), "delta_pp": round(delta_e * 100, 2), "wilson_ci_95": [round(x * 100, 1) for x in wilson_ci(k_expert, n)]},
            "irrelevant": {"correct": k_irrelevant, "acc": round(a_r, 4), "delta_pp": round(delta_r * 100, 2), "wilson_ci_95": [round(x * 100, 1) for x in wilson_ci(k_irrelevant, n)]},
        },
        "tests": {
            "expert_vs_baseline": {**test_e, "mcnemar_p": mcn_e, "significant": test_e["p"] < alpha},
            "irrelevant_vs_baseline": {**test_r, "mcnemar_p": mcn_r, "significant": test_r["p"] < alpha},
        },
        "verdicts": {
            "expertise_advantage_eq2": "SATISFIED" if eq2 else "VIOLATED",
            "robustness_eq3": "SATISFIED" if eq3 else "VIOLATED",
            "gamma": round(gamma, 3),
            "gamma_gt_1": gamma > 1.0,
            "min_detectable_drop_pp": round(mdd * 100, 1) if mdd is not None else None,
        },
    }


def build_messages(persona: str, question: str, placement: str = "system") -> list[dict[str, str]]:
    user_content = TASK_TEMPLATE.format(question=question)
    if placement == "system":
        return [
            {"role": "system", "content": persona},
            {"role": "user", "content": user_content},
        ]
    prefix = f"{persona}\n\n" if persona else ""
    return [{"role": "user", "content": prefix + user_content}]


def build_prompt_diff(question: str, persona_map: dict[str, str] | None = None, placement: str = "system") -> dict[str, Any]:
    personas = persona_map or {k: DEFAULT_PERSONAS[k] for k in ("baseline", "expert", "irrelevant")}
    rendered: dict[str, str] = {}
    for cond, p in personas.items():
        msgs = build_messages(p, question, placement=placement)
        rendered[cond] = "\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in msgs)

    diffs: dict[str, list[str]] = {}
    base_lines = rendered["baseline"].splitlines()
    for cond, text in rendered.items():
        if cond == "baseline":
            continue
        diff_lines = [
            ln
            for ln in difflib.unified_diff(base_lines, text.splitlines(), lineterm="", n=0)
            if not ln.startswith(("---", "+++", "@@"))
        ]
        diffs[cond] = diff_lines

    return {"rendered": rendered, "diffs_vs_baseline": diffs}


def call_live_llm(
    provider: str,
    model: str,
    messages: list[dict[str, str]],
    api_key: str | None = None,
    base_url: str | None = None,
    max_tokens: int = 512,
) -> str:
    """Query an OpenAI-compatible, HuggingFace Router, or Ollama chat endpoint."""
    if provider == "ollama":
        host = (base_url or "http://localhost:11434").rstrip("/")
        clean_msgs = [m for m in messages if not (m["role"] == "system" and m["content"] == "")]
        resp = requests.post(
            f"{host}/api/chat",
            json={"model": model, "messages": clean_msgs, "stream": False, "options": {"temperature": 0}},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    if provider == "huggingface":
        url = (base_url or "https://router.huggingface.co/v1/chat/completions").rstrip("/")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        resp = requests.post(
            url,
            headers=headers,
            json={"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    if provider == "openai_compatible":
        url = (base_url or "https://api.openai.com/v1/chat/completions").rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        resp = requests.post(
            url,
            headers=headers,
            json={"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    raise ValueError(f"Unsupported provider: {provider}")
