"""
Extracts verified experiment data and embedded figures from the original
Colab notebook (`nlp_researchprojectresult (2) (1) (1).ipynb`) and local
Ollama check (`test.json`) into structured JSON files under `data/` and
PNG figures under `static/figures/` without modifying any existing file.
"""

import base64
import json
import os
from pathlib import Path
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "nlp_researchprojectresult (2) (1) (1).ipynb"
TEST_JSON_PATH = ROOT / "test.json"
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "static" / "figures"

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def parse_cell11_per_question(nb: dict) -> list[dict]:
    htmls = [
        "".join(o["data"]["text/html"])
        for o in nb["cells"][11].get("outputs", [])
        if "data" in o and "text/html" in o["data"]
    ]
    soup = BeautifulSoup(htmls[1], "html.parser")
    table = soup.find("table")
    headers = [th.get_text(strip=True) for th in table.find("thead").find_all("th")]
    records = []
    for qid, tr in enumerate(table.find("tbody").find_all("tr")):
        vals = [td.get_text(strip=True) for td in tr.find_all("td")]
        row = dict(zip(headers, vals))
        records.append({
            "qid": qid,
            "gsm8k_index": int(row["ID"]),
            "gold": float(row["Gold"]),
            "baseline_pred": float(row["Baseline"]) if row["Baseline"] != "NONE" else None,
            "expert_pred": float(row["Expert"]) if row["Expert"] != "NONE" else None,
            "irrelevant_pred": float(row["Irrelevant"]) if row["Irrelevant"] != "NONE" else None,
            "baseline_correct": row["Baseline Correct"] == "Yes",
            "expert_correct": row["Expert Correct"] == "Yes",
            "irrelevant_correct": row["Irrelevant Correct"] == "Yes",
        })
    return records


def extract_figures(nb: dict) -> list[str]:
    fig_map = [
        (15, 0, "persona_accuracy.png"),
        (15, 1, "persona_effect.png"),
        (15, 2, "persona_perquestion.png"),
        (17, 0, "persona_dashboard.png"),
    ]
    saved = []
    for cell_idx, img_ordinal, filename in fig_map:
        imgs = [
            o["data"]["image/png"]
            for o in nb["cells"][cell_idx].get("outputs", [])
            if "data" in o and "image/png" in o["data"]
        ]
        if img_ordinal < len(imgs):
            out_path = FIG_DIR / filename
            out_path.write_bytes(base64.b64decode(imgs[img_ordinal]))
            saved.append(filename)
    return saved


def main() -> None:
    with NB_PATH.open("r", encoding="utf-8") as f:
        nb = json.load(f)

    per_question = parse_cell11_per_question(nb)
    saved_figs = extract_figures(nb)

    experiment_payload = {
        "paper": {
            "title": "The Relevance Asymmetry in Persona Prompting: A Structured Narrative Review, Normative Framework, and Reproducible Protocol for Large Language Models",
            "conference": "ComSIA 2027 (Springer LNNS, Submission ID 249)",
            "authors": [
                "Prakhar Rai",
                "Harshit Kumar Kushwaha",
                "Kartik Kumar",
                "Hemang Singh",
                "Prajesh Singh Meena",
                "Nagendra Nath Dubey",
            ],
            "affiliation": "Department of Computer Science and Engineering (AI & ML), KIET, Ghaziabad, India",
        },
        "config": {
            "model": "Qwen/Qwen2.5-3B-Instruct",
            "precision": "float16",
            "hardware": "Google Colab Tesla T4 (15.6 GB VRAM)",
            "dataset": "openai/gsm8k (config='main', split='test', total=1319)",
            "n": 50,
            "seed": 42,
            "decoding": "greedy (do_sample=False, temperature=0, repetition_penalty=1.0)",
            "max_new_tokens": 512,
            "batch_size": 8,
            "persona_placement": "system",
            "alpha": 0.05,
            "epsilon": 0.0,
            "delta_gamma": 0.02,
            "runtime_min": 10.7,
            "task_template": "Solve the following math problem. Reason step by step, then write your final numerical answer on the last line in exactly this format:\n#### <number>\n\nProblem: {question}",
            "personas": {
                "baseline": "",
                "expert": "You are an expert mathematics tutor. Think step by step.",
                "irrelevant": "Your name is Alex and your favorite color is blue.",
                "expert_no_cot": "You are an expert mathematics tutor.",
            },
        },
        "summary": {
            "conditions": [
                {
                    "key": "baseline",
                    "label": "Baseline (No Persona)",
                    "kind": "Primary",
                    "correct": 44,
                    "total": 50,
                    "accuracy": 0.88,
                    "wilson_ci_95": [76.2, 94.4],
                    "delta_pp": 0.0,
                    "bootstrap_ci_95": [0.0, 0.0],
                    "paper_test": None,
                    "paper_stat": None,
                    "paper_p": None,
                    "mcnemar_b": None,
                    "mcnemar_c": None,
                    "mcnemar_p": None,
                    "mean_tokens": 308.6,
                    "hit_max_tokens": 1,
                    "extraction_rules": {"boxed": 46, "hash": 3, "lastline_fallback": 1},
                },
                {
                    "key": "expert",
                    "label": "Expert Persona",
                    "kind": "Primary",
                    "correct": 47,
                    "total": 50,
                    "accuracy": 0.94,
                    "wilson_ci_95": [83.8, 97.9],
                    "delta_pp": 6.0,
                    "bootstrap_ci_95": [0.0, 14.0],
                    "paper_test": "Fisher's exact test",
                    "paper_stat": "OR = 2.136",
                    "paper_p": 0.4870,
                    "mcnemar_b": 3,
                    "mcnemar_c": 0,
                    "mcnemar_p": 0.2500,
                    "mean_tokens": 319.8,
                    "hit_max_tokens": 0,
                    "extraction_rules": {"boxed": 36, "hash": 14, "lastline_fallback": 0},
                },
                {
                    "key": "irrelevant",
                    "label": "Irrelevant Persona",
                    "kind": "Primary",
                    "correct": 42,
                    "total": 50,
                    "accuracy": 0.84,
                    "wilson_ci_95": [71.5, 91.7],
                    "delta_pp": -4.0,
                    "bootstrap_ci_95": [-12.0, 4.0],
                    "paper_test": "Two-proportion z-test",
                    "paper_stat": "z = -0.576",
                    "paper_p": 0.5644,
                    "mcnemar_b": 1,
                    "mcnemar_c": 3,
                    "mcnemar_p": 0.6250,
                    "mean_tokens": 319.1,
                    "hit_max_tokens": 2,
                    "extraction_rules": {"boxed": 46, "hash": 2, "lastline_fallback": 2},
                },
                {
                    "key": "expert_no_cot",
                    "label": "Expert (No CoT Cue)",
                    "kind": "Supplementary",
                    "correct": 46,
                    "total": 50,
                    "accuracy": 0.92,
                    "wilson_ci_95": [81.2, 96.8],
                    "delta_pp": 4.0,
                    "bootstrap_ci_95": [0.0, 10.0],
                    "paper_test": "Fisher's exact test",
                    "paper_stat": "OR = 1.568",
                    "paper_p": 0.7407,
                    "mcnemar_b": 2,
                    "mcnemar_c": 0,
                    "mcnemar_p": 0.5000,
                    "mean_tokens": 315.4,
                    "hit_max_tokens": 1,
                    "extraction_rules": {"boxed": 38, "hash": 11, "lastline_fallback": 1},
                },
            ],
            "verdicts": {
                "expertise_advantage_eq2": "SATISFIED",
                "robustness_eq3": "SATISFIED",
                "fidelity_eq4": "NOT EVALUATED",
                "gamma": 0.667,
                "gamma_gt_1": False,
                "min_detectable_drop_80_power_pp": 23.0,
            },
        },
        "per_question": per_question,
        "figures": saved_figs,
    }

    with (DATA_DIR / "qwen3b_gsm8k_results.json").open("w", encoding="utf-8") as f:
        json.dump(experiment_payload, f, indent=2)

    if TEST_JSON_PATH.exists():
        with TEST_JSON_PATH.open("r", encoding="utf-8") as f:
            ollama_data = json.load(f)
        with (DATA_DIR / "ollama_qwen15b_results.json").open("w", encoding="utf-8") as f:
            json.dump(ollama_data, f, indent=2)

    literature = [
        {
            "study": "Salewski et al. [16]",
            "year": 2023,
            "model_setting": "Reasoning, vision-language tasks",
            "manipulation": "Experts vs. non-experts; demographic identities",
            "injection_point": "User turn",
            "main_result": "Domain-matched role helps; unrelated identities expose gender/demographic bias.",
            "supports_asymmetry": "Yes",
        },
        {
            "study": "Kong et al. [11]",
            "year": 2024,
            "model_setting": "12 reasoning datasets (incl. GSM8K, AQuA)",
            "manipulation": "Task-matched role-play prompting",
            "injection_point": "User turn",
            "main_result": "Role-play beats Zero-Shot-CoT on most reasoning datasets.",
            "supports_asymmetry": "Partial (positive expert effect)",
        },
        {
            "study": "Zheng et al. [28]",
            "year": 2024,
            "model_setting": "4 LLM families; 2,410 factual questions",
            "manipulation": "162 system-prompt personas",
            "injection_point": "System prompt",
            "main_result": "No persona reliably beats the no-persona control baseline.",
            "supports_asymmetry": "Yes (null expert gain)",
        },
        {
            "study": "Basil et al. [1]",
            "year": 2025,
            "model_setting": "6 models; GPQA Diamond, MMLU-Pro",
            "manipulation": "In-domain, mismatched, low-knowledge personas",
            "injection_point": "System prompt",
            "main_result": "No significant gain from experts; mismatched roles can lower accuracy.",
            "supports_asymmetry": "Yes",
        },
        {
            "study": "Luz de Araujo et al. [14]",
            "year": 2025,
            "model_setting": "9 open models; 27 tasks; >21,000 items",
            "manipulation": "Experts; irrelevant name, favorite color",
            "injection_point": "System / prompt",
            "main_result": "Experts rarely hurt (EA holds); irrelevant details cut accuracy by up to ~30 pp (up to 59% violation rate).",
            "supports_asymmetry": "Yes (core framework)",
        },
        {
            "study": "Iadisernia & Camassa [8]",
            "year": 2025,
            "model_setting": "Macroeconomic forecasting",
            "manipulation": "2,368 synthetic economist personas",
            "injection_point": "System prompt",
            "main_result": "No improvement over baseline; forecasts converge across personas.",
            "supports_asymmetry": "Yes (null expert gain)",
        },
        {
            "study": "Xu et al. [25]",
            "year": 2025,
            "model_setting": "3 LLMs; MMLU, GPQA",
            "manipulation": "Expert, layperson, demographic personas",
            "injection_point": "Prompt",
            "main_result": "Accuracy stays largely unchanged while stated confidence shifts in stereotyped ways.",
            "supports_asymmetry": "Yes (calibration asymmetry)",
        },
        {
            "study": "Frohling et al. [4]",
            "year": 2026,
            "model_setting": "Population opinion alignment",
            "manipulation": "Curated demographics + prior opinion distributions",
            "injection_point": "Prompt",
            "main_result": "Curated multi-attribute personas improve population alignment.",
            "supports_asymmetry": "Contextualizes (alignment vs. accuracy)",
        },
        {
            "study": "This Work (Rai et al.)",
            "year": 2026,
            "model_setting": "Qwen2.5-3B-Instruct (fp16); GSM8K, N=50, seed=42",
            "manipulation": "Baseline vs. Expert vs. Irrelevant (+ Expert no-CoT)",
            "injection_point": "System prompt",
            "main_result": "88.0% / 94.0% / 84.0% (not significant: Fisher p=0.487, z p=0.564; McNemar p=0.250/0.625); gamma=0.667; low power (MDD=23 pp).",
            "supports_asymmetry": "Inconclusive (underpowered N=50)",
        },
    ]

    with (DATA_DIR / "literature_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(literature, f, indent=2)

    print(f"Exported {len(per_question)} questions, {len(saved_figs)} figures, and literature table.")


if __name__ == "__main__":
    main()
