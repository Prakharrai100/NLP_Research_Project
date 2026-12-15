# Model Analysis, Research Paper Audit, and ESE Readiness Guide

This document analyzes your existing model (`nlp_researchprojectresult (2) (1) (1).ipynb`, `gsm8k_persona_reproduction.py`), paper (`ComSIA249_Final_Clean_similarity.pdf`), and acceptance/reviewer letter (`Gmail - ComSIA 2027_ Paper Notification 249.pdf`) directly against the **ESE NLP & LLM (75 Marks)** rubric.

---

## 1. Model Behaviour & Performance Analysis

### 1.1 Experimental Setup
- **Primary Model:** `Qwen/Qwen2.5-3B-Instruct` (`float16`, greedy decoding $T=0$, repetition penalty `1.0`, `max_new_tokens=512`, `batch_size=8`) on a Google Colab Tesla T4 GPU (`10.7 min` runtime).
- **Benchmark & Sampling:** `openai/gsm8k` (`main`, `test` split, 1,319 questions), fixed subset $N = 50$ sampled via `random.Random(42).sample` (all 50 row indices preserved in `data/qwen3b_gsm8k_results.json`).
- **Secondary Local Model (`gsm8k_persona_reproduction.py` + `test.json`):** `qwen2.5:1.5b-instruct` via Ollama on $N = 5$ questions (`seed=42`), achieving Baseline `2/5 (40%)`, Expert `3/5 (60%)`, Irrelevant `2/5 (40%)` (McNemar $p=1.0$).

### 1.2 Quantitative Results (`Qwen2.5-3B-Instruct`, $N=50$)
- **Baseline (empty system prompt):** `44/50 = 88.0%`, 95% Wilson CI `[76.2%, 94.4%]`, mean `308.6` tokens, `1` token-limit truncation.
- **Expert (`You are an expert mathematics tutor. Think step by step.`):** `47/50 = 94.0%` ($\Delta_e = +6.0\text{ pp}$), 95% Wilson CI `[83.8%, 97.9%]`, paired bootstrap 95% CI `[0.0, +14.0]` pp, Fisher's exact `p = 0.4870` (`OR = 2.136`), Exact McNemar `p = 0.2500` (`b=3, c=0`). `0` truncations.
- **Irrelevant (`Your name is Alex and your favorite color is blue.`):** `42/50 = 84.0%` ($\Delta_{\text{irr}} = -4.0\text{ pp}$), 95% Wilson CI `[71.5%, 91.7%]`, paired bootstrap 95% CI `[-12.0, +4.0]` pp, two-proportion z-test `p = 0.5644` (`z = -0.576`), Exact McNemar `p = 0.6250` (`b=1, c=3`). `2` truncations.
- **Supplementary Expert without CoT cue (`You are an expert mathematics tutor.`):** `46/50 = 92.0%` ($\Delta = +4.0\text{ pp}$), Fisher's exact `p = 0.7407` (`OR = 1.568`), Exact McNemar `p = 0.5000` (`b=2, c=0`).

### 1.3 Deep Behavioural Insights (Crucial for Viva Voce)
1. **Why Empty System Prompt Matters:** In Qwen's chat template, omitting the system role causes the tokenizer to inject Qwen's default system identity in the baseline only. Passing `{"role": "system", "content": ""}` guarantees the user turn is byte-identical across conditions (`CHECK PASSED` in Cell 6).
2. **Discordant Question Mechanics (Only 6/50 questions changed across primary conditions):**
   - **Expert fixed baseline errors (`b=3, c=0`):** GSM8K IDs `13` (`15 -> 18`), `54` (`33 -> 40`), `563` (`3 -> 12`).
   - **Irrelevant broke baseline-correct questions (`c=3`):** IDs `198` (`320 -> 280`), `541` (`50 -> 5`), `864` (`80 -> 120`), while fixing only `1` (`563`: `3 -> 12`, `b=1`).
   - **Shared ceiling errors (all wrong):** IDs `255` (gold `192`: base `96`, exp/irr `176`), `689` (gold `7`: all `14.4`), `1309` (gold `2280`: all `2180`).
3. **Format-Adherence Side Effect:** Even though accuracy differences were non-significant, the expert persona strongly improved **instruction following**: the model used the requested `#### <number>` format `14/50` times under Expert and `11/50` times under Expert (no CoT), compared to only `3/50` (Baseline) and `2/50` (Irrelevant), where it defaulted to `\boxed{}` `46/50` times.
4. **CoT Confound:** Removing *"Think step by step."* dropped accuracy from `47/50` to `46/50`, showing `2` of the `+3` gains came from the persona framing rather than the repeated CoT phrase alone, though $N=50$ cannot separate them statistically.
5. **Statistical Power Honesty:** With $N=50$ and baseline `0.88`, an unpaired test only achieves 80% power for drops of **23.0 pp or larger** (`min_detectable_drop`). Thus $\gamma = 0.667$ (point estimate reverse of $\gamma > 1$) is **inconclusive**, not evidence against relevance asymmetry.

---

## 2. Critical ESE Compliance Gaps Found in Your Current Files

> **IMPORTANT ACTION ITEMS FOR YOU BEFORE ESE SUBMISSION:**

| ESE Requirement | Current Status in Your Files | Action Required |
|---|---|---|
| **Similarity Index < 10%** | `ComSIA249_Final_Clean_similarity.pdf` (Turnitin, Nov 10 2026) shows **17% Overall Similarity** (and ComSIA conference itself requires $\le 15\%$). Much of the 17% comes from the References list (`arxiv.org`, ACL/EMNLP citations) plus a few highlighted phrases in Abstract/Intro/Methodology/Conclusion. | Re-run Turnitin with **Exclude Bibliography** enabled (if allowed by mentor/conference) AND paraphrase the remaining highlighted prose blocks on pages 7, 8, 9, 12, 14, 16 so the report is **< 10%** for ESE and **$\le 15\%$** for ComSIA CRC. |
| **AI Plagiarism Report = 0%** | **Missing** from the folder (only similarity report is present). | Generate the Turnitin/iThenticate **AI Writing Detection Report** showing **0%** AI-generated content and carry both PDFs. |
| **IEEE Format** | `ComSIA249_Final_Clean_similarity.pdf` is in **Springer LNNS** single-column format (required by ComSIA 2027). | Confirm with your primary mentor whether the accepted Springer LNNS CRC satisfies the format rubric or if you must also submit an IEEE two-column version for internal college records. |
| **Conference Submission / Acceptance Proof** | **Present:** `Gmail - ComSIA 2027_ Paper Notification 249.pdf` (accepted Top 20%, ComSIA 2027). | Also keep your **Microsoft CMT submission screenshot** and **registration fee e-receipt** (requested in the ComSIA email) ready to show during evaluation. |
| **Reviewer-1 & Reviewer-2 Fixes** | `ComSIA249_Final_Clean` already fixed several Reviewer-1 items (renamed "Systematic Review" -> "Structured Narrative Review", fixed Eq. 5, fixed doubled heading, added Table 2). **Still check:** Reviewer-2 specifies **max 12 pages** (your Turnitin PDF has **13 pages** of paper content on PDF pages 7–19), and Reviewer-1 noted the 50-question subset was not deposited in a repo. | Trim ~1 page (e.g., compact references/tables spacing) to fit **$\le 12$ pages** for ComSIA CRC. The dataset deposit critique is now **resolved** by `data/qwen3b_gsm8k_results.json` in this GitHub repo! |

---

## 3. Viva Voce Preparation (25 Marks) — Likely Examiner Questions & Crisp Answers

1. **Q: What is the core research contribution of your paper?**  
   **A:** We synthesize 18 studies (2023–2026) into the **Relevance Asymmetry** hypothesis—task-irrelevant attributes (names, favorite colors, demographics) often cause larger drops and calibration skews than task-relevant expert personas help—extend the Luz de Araujo et al. (2025) EA/Robustness/Fidelity framework with calibration evidence and a quantitative asymmetry statistic $\gamma$ (Eq. 5), and provide a zero-cost, reproducible evaluation protocol (Algorithm 1) tested on `Qwen2.5-3B-Instruct`.

2. **Q: Why did you report a null result ($\gamma = 0.667$, $p > 0.05$) instead of claiming personas work?**  
   **A:** Because scientific reproducibility requires reporting honest null findings and power limits. At $N=50$ and 88% baseline accuracy, our experiment only had 80% power to detect drops $\ge 23.0$ pp. Both Fisher/z-test ($p=0.487, 0.564$) and paired McNemar ($p=0.250, 0.625$) show the differences (+6 pp / -4 pp) are within sampling noise.

3. **Q: Why does Algorithm 1 use Fisher/z-test, and why did you add McNemar?**  
   **A:** Prior persona benchmarks often apply unpaired two-proportion z-tests (or Fisher's exact when a $2\times 2$ cell $<5$). However, because all conditions evaluate the **same 50 questions**, observations are paired. Exact McNemar's test uses only the discordant pairs (`b=3, c=0` and `b=1, c=3`) and is statistically appropriate for paired binary outcomes.

4. **Q: How did you avoid bias in prompt formatting and answer extraction?**  
   **A:** We passed an explicit empty system prompt `""` for the baseline so Qwen's chat template wouldn't inject a default system identity in one condition alone, verified byte-identical user prompts via `difflib`, used greedy decoding ($T=0$, repetition penalty `1.0`), and applied a fixed 5-priority regex extractor (`####` $\to$ `\boxed{}` $\to$ `final answer is` $\to$ `answer is` $\to$ `lastline_fallback`) unit-tested on 12 cases before touching test data.

5. **Q: Why is the deployed Railway app lightweight instead of loading the 3B model into Railway RAM?**  
   **A:** `Qwen2.5-3B-Instruct` requires ~6 GB VRAM in fp16 and a GPU (Tesla T4) for practical inference. The Railway app serves the complete deposited 50-question benchmark dataset, interactive visualizations, statistical protocol simulator (Algorithm 1 & Eqs. 1–6), deterministic answer extractor, and an optional live inference bridge (Hugging Face Router / OpenAI-compatible / Ollama) so the deployed UI stays fast, reliable, and always responsive during evaluation.
