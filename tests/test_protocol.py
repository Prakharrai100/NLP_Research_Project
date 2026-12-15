"""Tests for the extraction engine, statistical protocol, and FastAPI route handlers."""

from pathlib import Path

from app import (
    AnalyzeRequest,
    ExtractRequest,
    LiveRunRequest,
    api_analyze,
    api_extract,
    api_run_personas,
    get_overview,
    health,
    index,
)
from src.protocol import compute_protocol_analysis, extract_answer, is_correct


def test_extraction_priority_and_cases():
    cases = [
        ("The answer is 42.", 42.0, "answer_is"),
        ("Therefore, the final answer is 42.", 42.0, "final_answer"),
        ("Step 1: 5+5=10\n#### 20", 20.0, "hash"),
        ("#### $1,250.00", 1250.0, "hash"),
        ("Final Answer: -7", -7.0, "final_answer"),
        ("The final answer is **18**.", 18.0, "final_answer"),
        ("The final answer is: \\boxed{64}", 64.0, "boxed"),
        ("The answer is 42, but wait.\n#### 40", 40.0, "hash"),
        ("He earns 18 dollars in total.", 18.0, "lastline_fallback"),
        ("I cannot solve this.", None, "none"),
    ]
    for text, expected, rule in cases:
        val, used = extract_answer(text, allow_fallback=True)
        assert val == expected
        assert used == rule


def test_protocol_matches_paper_numbers():
    res = compute_protocol_analysis(
        n=50,
        k_baseline=44,
        k_expert=47,
        k_irrelevant=42,
        b_expert=3,
        c_expert=0,
        b_irrelevant=1,
        c_irrelevant=3,
    )
    assert res["tests"]["expert_vs_baseline"]["test"] == "Fisher's exact test"
    assert round(res["tests"]["expert_vs_baseline"]["p"], 3) == 0.487
    assert round(res["tests"]["expert_vs_baseline"]["mcnemar_p"], 3) == 0.250
    assert res["tests"]["irrelevant_vs_baseline"]["test"] == "Two-proportion z-test (Eq. 6)"
    assert round(res["tests"]["irrelevant_vs_baseline"]["p"], 3) == 0.564
    assert round(res["tests"]["irrelevant_vs_baseline"]["mcnemar_p"], 3) == 0.625
    assert res["verdicts"]["gamma"] == 0.667
    assert res["verdicts"]["expertise_advantage_eq2"] == "SATISFIED"
    assert res["verdicts"]["robustness_eq3"] == "SATISFIED"
    assert res["verdicts"]["min_detectable_drop_pp"] == 23.0


def test_api_handlers_and_static_assets():
    assert health()["status"] == "ok"
    idx_resp = index()
    assert Path(idx_resp.path).exists()

    ov = get_overview()
    assert len(ov["qwen3b"]["per_question"]) == 50
    assert len(ov["literature"]) == 9
    assert ov["ollama_qwen15b"]["n"] == 5

    ext = api_extract(ExtractRequest(text="#### 18", gold=18))
    assert ext == {"extracted": 18.0, "rule": "hash", "correct": True}

    ana = api_analyze(
        AnalyzeRequest(
            n=50,
            k_baseline=44,
            k_expert=47,
            k_irrelevant=42,
            b_expert=3,
            c_expert=0,
            b_irrelevant=1,
            c_irrelevant=3,
        )
    )
    assert ana["verdicts"]["gamma"] == 0.667

    run = api_run_personas(LiveRunRequest(question="What is 2 + 2?", gold=4, provider="demo"))
    assert set(run["conditions"].keys()) == {"baseline", "expert", "irrelevant"}
    assert run["conditions"]["baseline"]["extracted"] == 4.0
    assert run["conditions"]["baseline"]["correct"] is True
    assert is_correct(4.0, 4.0)
