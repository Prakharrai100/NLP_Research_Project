"""
GSM8K persona-effect reproducibility script (patched).
Runs three conditions (baseline / expert / irrelevant persona) on the same
fixed GSM8K questions using a local Ollama model, and reports:
  - accuracy per condition
  - McNemar's exact test (paired, same questions) vs baseline
  - two-proportion z-test / Fisher exact (kept for comparison with the paper)

USAGE (PowerShell / cmd, from the folder containing this file):
  python gsm8k_persona_reproduction.py --n 5 --out test.json
  python gsm8k_persona_reproduction.py --n 200 --out results.json
"""

import argparse
import json
import re
import sys
import time

import requests
from scipy import stats

SYSTEM_PROMPTS = {
    "baseline": None,
    "expert": "You are an expert mathematics tutor. Think step by step.",
    "irrelevant": "Your name is Alex and your favorite color is blue.",
}

GSM8K_GOLD_RE = re.compile(r"####\s*(-?\d[\d,]*\.?\d*)")


def load_gsm8k(n, seed=42):
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    ds = ds.shuffle(seed=seed).select(range(n))
    items = []
    for row in ds:
        m = GSM8K_GOLD_RE.search(row["answer"])
        gold = m.group(1).replace(",", "") if m else None
        items.append({"question": row["question"], "gold": gold})
    return items


def ask_ollama(model, system_prompt, question, host="http://localhost:11434"):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": question + "\n\nEnd your response with the final numeric answer alone on the last line.",
    })
    for attempt in range(3):
        try:
            resp = requests.post(
                f"{host}/api/chat",
                json={"model": model, "messages": messages, "stream": False,
                      "options": {"temperature": 0}},
                timeout=300,
            )
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except requests.RequestException as e:
            print(f"  request failed ({e}), retry {attempt + 1}/3", file=sys.stderr)
            time.sleep(3)
    raise RuntimeError("Ollama not reachable. Is the Ollama app running?")


def extract_answer(text):
    """Last number anywhere in the text (handles '**18**', '$18', '18 dollars')."""
    text = text.replace(",", "").replace("$", "")
    nums = re.findall(r"-?\d+\.?\d*", text)
    return nums[-1].rstrip(".") if nums else None


def run_condition(model, condition, items):
    flags = []
    for i, item in enumerate(items):
        raw = ask_ollama(model, SYSTEM_PROMPTS[condition], item["question"])
        pred = extract_answer(raw)
        try:
            ok = pred is not None and item["gold"] is not None and float(pred) == float(item["gold"])
        except ValueError:
            ok = False
        flags.append(bool(ok))
        print(f"[{condition}] {i+1}/{len(items)} pred={pred} gold={item['gold']} correct={ok}",
              file=sys.stderr)
    return sum(flags), len(items), flags


def two_proportion_test(c1, n1, c2, n2):
    if min(c1, n1 - c1, c2, n2 - c2) < 5:
        _, p = stats.fisher_exact([[c1, n1 - c1], [c2, n2 - c2]])
        return "fisher_exact", p
    p1, p2 = c1 / n1, c2 / n2
    pool = (c1 + c2) / (n1 + n2)
    se = (pool * (1 - pool) * (1 / n1 + 1 / n2)) ** 0.5
    z = (p1 - p2) / se if se > 0 else 0.0
    return "z_test", 2 * (1 - stats.norm.cdf(abs(z)))


def mcnemar_exact(flags_a, flags_b):
    """Exact McNemar test on discordant pairs. Returns (b, c, p)."""
    b = sum(1 for x, y in zip(flags_a, flags_b) if x and not y)  # A right, B wrong
    c = sum(1 for x, y in zip(flags_a, flags_b) if (not x) and y)  # A wrong, B right
    if b + c == 0:
        return b, c, 1.0
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue
    return b, c, min(1.0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--model", type=str, default="qwen2.5:1.5b-instruct")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="results.json")
    args = ap.parse_args()

    items = load_gsm8k(args.n, seed=args.seed)

    results = {"model": args.model, "n": args.n, "seed": args.seed}
    for condition in ["baseline", "expert", "irrelevant"]:
        t0 = time.time()
        correct, n, flags = run_condition(args.model, condition, items)
        results[condition] = {"correct": correct, "n": n, "accuracy": correct / n,
                              "seconds": time.time() - t0, "flags": flags}
        print(f"== {condition}: {correct}/{n} = {correct/n:.1%} ==")

    base = results["baseline"]
    for condition in ["expert", "irrelevant"]:
        r = results[condition]
        name, p = two_proportion_test(r["correct"], r["n"], base["correct"], base["n"])
        r["unpaired_test"], r["unpaired_p"] = name, p
        b, c, pm = mcnemar_exact(r["flags"], base["flags"])
        r["mcnemar_only_condition_correct"] = b
        r["mcnemar_only_baseline_correct"] = c
        r["mcnemar_p"] = pm
        sig = "significant (p<0.05)" if pm < 0.05 else "not significant"
        print(f"{condition} vs baseline: McNemar p={pm:.4f} (b={b}, c={c}) -> {sig}; "
              f"{name} p={p:.4f}")

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved raw results to {args.out}")


if __name__ == "__main__":
    main()
