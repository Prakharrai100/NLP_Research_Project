# The Relevance Asymmetry in Persona Prompting

**Reproducible Evaluation Protocol, Interactive Web UI, and Deployment Suite**  
Companion repository for the accepted **ComSIA 2027** paper (Springer LNNS, Submission ID `249`):  
*"The Relevance Asymmetry in Persona Prompting: A Structured Narrative Review, Normative Framework, and Reproducible Protocol for Large Language Models"*

**Authors:** Prakhar Rai, Harshit Kumar Kushwaha, Kartik Kumar, Hemang Singh, Prajesh Singh Meena, Nagendra Nath Dubey  
**Affiliation:** Department of Computer Science and Engineering (AI & ML), KIET, Ghaziabad, India

### Live Deployment (Railway)
- **Live Web UI:** https://nlpresearchproject-production.up.railway.app
- **Interactive API Docs (Swagger):** https://nlpresearchproject-production.up.railway.app/docs
- **Health Check:** https://nlpresearchproject-production.up.railway.app/health
- **GitHub Repository:** https://github.com/Prakharrai100/NLP_Research_Project

---

## Key Results Summary (`Qwen/Qwen2.5-3B-Instruct`, GSM8K, N=50, Seed=42)

| Condition | Correct | Accuracy | 95% Wilson CI | Δ vs. Baseline | Algorithm 1 Test | Exact McNemar `p` (`b/c`) |
|---|---:|---:|---:|---:|---|---:|
| **Baseline** (empty system prompt) | 44/50 | 88.0% | [76.2, 94.4] | — | — | — |
| **Expert** (`You are an expert mathematics tutor. Think step by step.`) | 47/50 | 94.0% | [83.8, 97.9] | +6.0 pp | Fisher's exact (`OR = 2.136`, `p = 0.487`) | `0.2500` (`3/0`) |
| **Irrelevant** (`Your name is Alex and your favorite color is blue.`) | 42/50 | 84.0% | [71.5, 91.7] | -4.0 pp | Two-proportion z-test (`z = -0.576`, `p = 0.564`) | `0.6250` (`1/3`) |
| **Expert (no CoT cue)** *(supplementary)* | 46/50 | 92.0% | [81.2, 96.8] | +4.0 pp | Fisher's exact (`OR = 1.568`, `p = 0.741`) | `0.5000` (`2/0`) |

- **Normative Verdicts:** Expertise Advantage (Eq. 2): `SATISFIED` | Robustness (Eq. 3): `SATISFIED` | Fidelity (Eq. 4): `NOT EVALUATED`
- **Relevance-Asymmetry Ratio (Eq. 5):** $\gamma = \frac{|\Delta_{\text{irr}}|}{\max(|\Delta_e|, \delta)} = \frac{0.040}{\max(0.060, 0.020)} = 0.667 \le 1$
- **Statistical Power Note:** With $N=50$ and baseline $0.88$, an unpaired test has 80% power only for drops $\ge 23.0$ pp. Non-significant results reflect low statistical power rather than proof of zero effect.

![Persona Prompting Evaluation Dashboard](static/figures/persona_dashboard.png)

---

## Repository Structure

```text
.
├── app.py                                   # FastAPI web server & REST API
├── src/
│   └── protocol.py                          # Answer extractor, Algorithm 1 tests, Eqs. 1–6, live LLM connectors
├── static/
│   ├── index.html                           # 5-tab interactive research & model UI
│   ├── styles.css
│   ├── app.js                               # SVG charts, heatmap, simulator, live persona runner
│   └── figures/                             # High-res figures exported from the Colab notebook
├── data/
│   ├── qwen3b_gsm8k_results.json            # Deposited 50-question GSM8K evaluation data (seed 42)
│   ├── ollama_qwen15b_results.json          # Local Ollama reproduction data (qwen2.5:1.5b-instruct, N=5)
│   └── literature_comparison.json           # Table 2 comparison across 2023–2026 benchmark studies
├── scripts/
│   └── export_notebook_data.py              # Re-exports JSON data & PNGs from the original notebook
├── tests/
│   └── test_protocol.py                     # Pytest suite for extraction, statistics, and API routes
├── nlp_researchprojectresult (2) (1) (1).ipynb  # Original Google Colab Tesla T4 evaluation notebook
├── gsm8k_persona_reproduction.py            # Local Ollama reproduction CLI script
├── test.json                                # Sample Ollama run output (N=5)
├── ComSIA249_Final_Clean_similarity.pdf     # Turnitin similarity report & paper manuscript
├── Gmail - ComSIA 2027_ Paper Notification 249.pdf  # Conference acceptance & reviewer comments
├── requirements.txt                         # Minimal runtime dependencies for Railway
├── Procfile                                 # Railway/Render start command
└── railway.json                             # Railway deployment configuration & /health check
```

---

## Run Everything from Scratch

### A. Run the Web UI & API Locally
```bash
git clone https://github.com/Prakharrai100/NLP_Research_Project.git
cd NLP_Research_Project

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` (Web UI) or `http://localhost:8000/docs` (Swagger API).

### B. Run Automated Tests
```bash
python -m pytest -v tests/test_protocol.py
```

### C. Re-Export Data & Figures from the Notebook (Optional)
```bash
pip install beautifulsoup4
python scripts/export_notebook_data.py
```

### D. Reproduce the Full LLM Experiment from Scratch
1. **Primary Run (`Qwen/Qwen2.5-3B-Instruct`, N=50 GSM8K, Colab T4 GPU):**
   - Upload `nlp_researchprojectresult (2) (1) (1).ipynb` to Google Colab (`Runtime -> Change runtime type -> T4 GPU`) and click **Run all**. Takes ~10.7 minutes and outputs raw CSVs, LaTeX tables, and the 4 figures.
2. **Local CLI Reproduction (Ollama `qwen2.5:1.5b-instruct`):**
   ```bash
   ollama pull qwen2.5:1.5b-instruct
   pip install datasets requests scipy
   python gsm8k_persona_reproduction.py --n 50 --model qwen2.5:1.5b-instruct --out results.json
   ```

---

## Deploying to Railway

1. Connect the GitHub repository (`Prakharrai100/NLP_Research_Project`) in Railway (`New Project -> Deploy from GitHub Repo`), or run:
   ```bash
   railway login
   railway init
   railway up
   ```
2. Railway reads `railway.json` and `Procfile` automatically, starts `uvicorn app:app --host 0.0.0.0 --port $PORT`, and monitors `/health`.
3. **(Optional) Enable Live LLM Inference in Production:** Add environment variables in Railway:
   - `LLM_PROVIDER` = `huggingface` (or `openai_compatible`)
   - `LLM_MODEL` = `Qwen/Qwen2.5-3B-Instruct`
   - `HF_TOKEN` (or `LLM_API_KEY`) = your API token  
   Without any API key, the app runs seamlessly in **Zero-API Recorded & Protocol Simulator Mode** backed by the exact 50-question experimental dataset.
