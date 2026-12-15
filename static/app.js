let DATA = null;

function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      buttons.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

function renderKpis(q3b) {
  const v = q3b.summary.verdicts;
  const conds = q3b.summary.conditions;
  const base = conds[0];
  const exp = conds[1];
  const irr = conds[2];

  const cards = [
    {
      label: "Baseline Accuracy",
      val: `${(base.accuracy * 100).toFixed(1)}%`,
      sub: `${base.correct}/${base.total} | 95% Wilson [${base.wilson_ci_95.join(", ")}]`,
      pill: `<span class="pill pill-blue">No Persona</span>`,
    },
    {
      label: "Expert Persona",
      val: `${(exp.accuracy * 100).toFixed(1)}%`,
      sub: `${exp.correct}/${exp.total} (+6.0 pp) | Fisher p=${exp.paper_p.toFixed(3)}`,
      pill: `<span class="pill pill-green">Eq. 2: ${v.expertise_advantage_eq2}</span>`,
    },
    {
      label: "Irrelevant Persona",
      val: `${(irr.accuracy * 100).toFixed(1)}%`,
      sub: `${irr.correct}/${irr.total} (-4.0 pp) | z-test p=${irr.paper_p.toFixed(3)}`,
      pill: `<span class="pill pill-green">Eq. 3: ${v.robustness_eq3}</span>`,
    },
    {
      label: "Asymmetry Ratio (γ)",
      val: `${v.gamma.toFixed(3)}`,
      sub: `|Δ_irr|/max(|Δ_e|, 0.02) | Reverse of γ > 1`,
      pill: `<span class="pill pill-amber">Inconclusive (N=50)</span>`,
    },
  ];

  document.getElementById("kpi-grid").innerHTML = cards
    .map(
      (c) => `
      <div class="card">
        <div class="kpi-label">${esc(c.label)}</div>
        <div class="kpi-val">${esc(c.val)}</div>
        <div class="kpi-sub mb-12">${esc(c.sub)}</div>
        ${c.pill}
      </div>`
    )
    .join("");

  document.getElementById("power-banner").innerHTML =
    `<strong>Statistical Power Caveat:</strong> With <code>N=${q3b.config.n}</code> and baseline accuracy ` +
    `<code>${(base.accuracy * 100).toFixed(1)}%</code>, an unpaired test reaches 80% power only for accuracy drops of ` +
    `<strong>&ge; ${v.min_detectable_drop_pp.toFixed(1)} pp</strong>. Non-significant p-values (<code>0.487</code>, ` +
    `<code>0.564</code>; McNemar <code>0.250</code>, <code>0.625</code>) reflect low power rather than proof of zero persona effect.`;
}

function renderAccuracySvg(conds) {
  const W = 520, H = 260, padL = 46, padR = 20, padT = 20, padB = 46;
  const chartW = W - padL - padR;
  const chartH = H - padT - padB;
  const colors = { baseline: "#64748b", expert: "#1f5fd6", irrelevant: "#c93333", expert_no_cot: "#60a5fa" };
  const barW = 64;
  const step = chartW / conds.length;

  const y = (pct) => padT + chartH * (1 - pct / 100);
  let grid = "";
  [0, 20, 40, 60, 80, 100].forEach((t) => {
    const yy = y(t);
    grid += `<line x1="${padL}" y1="${yy}" x2="${W - padR}" y2="${yy}" stroke="#e5e7eb" stroke-width="1"/>`;
    grid += `<text x="${padL - 8}" y="${yy + 4}" font-size="11" text-anchor="end" fill="#64748b">${t}%</text>`;
  });

  let bars = "";
  conds.forEach((c, i) => {
    const cx = padL + step * i + step / 2;
    const accPct = c.accuracy * 100;
    const topY = y(accPct);
    const baseY = y(0);
    const [ciLo, ciHi] = c.wilson_ci_95;
    const yLo = y(ciLo), yHi = y(ciHi);
    const short = c.key === "expert_no_cot" ? "Expert (no CoT)*" : c.key.charAt(0).toUpperCase() + c.key.slice(1);

    bars += `<rect x="${cx - barW / 2}" y="${topY}" width="${barW}" height="${baseY - topY}" rx="4" fill="${colors[c.key]}"/>`;
    bars += `<line x1="${cx}" y1="${yHi}" x2="${cx}" y2="${yLo}" stroke="#0f172a" stroke-width="2"/>`;
    bars += `<line x1="${cx - 7}" y1="${yHi}" x2="${cx + 7}" y2="${yHi}" stroke="#0f172a" stroke-width="2"/>`;
    bars += `<line x1="${cx - 7}" y1="${yLo}" x2="${cx + 7}" y2="${yLo}" stroke="#0f172a" stroke-width="2"/>`;
    bars += `<text x="${cx}" y="${baseY - 10}" font-size="11" font-weight="700" text-anchor="middle" fill="#fff">${c.correct}/${c.total} (${accPct.toFixed(0)}%)</text>`;
    bars += `<text x="${cx}" y="${H - 18}" font-size="11.5" font-weight="600" text-anchor="middle" fill="#172033">${esc(short)}</text>`;
  });

  document.getElementById("chart-accuracy").innerHTML =
    `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;">${grid}${bars}</svg>`;
}

function renderEffectSvg(conds) {
  const cmp = conds.filter((c) => c.key !== "baseline");
  const W = 520, H = 260, padL = 52, padR = 20, padT = 20, padB = 46;
  const chartW = W - padL - padR;
  const chartH = H - padT - padB;
  const minY = -20, maxY = 20;
  const y = (val) => padT + chartH * (1 - (val - minY) / (maxY - minY));
  const colors = { expert: "#1f5fd6", irrelevant: "#c93333", expert_no_cot: "#60a5fa" };
  const barW = 72;
  const step = chartW / cmp.length;

  let grid = "";
  [-20, -10, 0, 10, 20].forEach((t) => {
    const yy = y(t);
    const isZero = t === 0;
    grid += `<line x1="${padL}" y1="${yy}" x2="${W - padR}" y2="${yy}" stroke="${isZero ? "#0f172a" : "#e5e7eb"}" stroke-width="${isZero ? 1.5 : 1}"/>`;
    grid += `<text x="${padL - 8}" y="${yy + 4}" font-size="11" text-anchor="end" fill="#64748b">${t > 0 ? "+" : ""}${t} pp</text>`;
  });

  let bars = "";
  cmp.forEach((c, i) => {
    const cx = padL + step * i + step / 2;
    const d = c.delta_pp;
    const y0 = y(0), yd = y(d);
    const rectY = Math.min(y0, yd);
    const rectH = Math.abs(yd - y0);
    const [bLo, bHi] = c.bootstrap_ci_95;
    const yLo = y(bLo), yHi = y(bHi);
    const short = c.key === "expert_no_cot" ? "Expert (no CoT)*" : c.key.charAt(0).toUpperCase() + c.key.slice(1);

    bars += `<rect x="${cx - barW / 2}" y="${rectY}" width="${barW}" height="${rectH}" rx="4" fill="${colors[c.key]}"/>`;
    bars += `<line x1="${cx}" y1="${yHi}" x2="${cx}" y2="${yLo}" stroke="#0f172a" stroke-width="2"/>`;
    bars += `<line x1="${cx - 7}" y1="${yHi}" x2="${cx + 7}" y2="${yHi}" stroke="#0f172a" stroke-width="2"/>`;
    bars += `<line x1="${cx - 7}" y1="${yLo}" x2="${cx + 7}" y2="${yLo}" stroke="#0f172a" stroke-width="2"/>`;
    const lblY = d >= 0 ? yHi - 7 : yLo + 14;
    bars += `<text x="${cx}" y="${lblY}" font-size="11" font-weight="700" text-anchor="middle" fill="#172033">${d > 0 ? "+" : ""}${d.toFixed(1)} pp (p=${c.paper_p.toFixed(3)})</text>`;
    bars += `<text x="${cx}" y="${H - 18}" font-size="11.5" font-weight="600" text-anchor="middle" fill="#172033">${esc(short)}</text>`;
  });

  document.getElementById("chart-effect").innerHTML =
    `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px;">${grid}${bars}</svg>`;
}

function renderVerdictsAndDiagnostics(q3b, ollama) {
  const conds = q3b.summary.conditions;
  const cmp = conds.filter((c) => c.key !== "baseline");

  document.getElementById("verdicts-table").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Condition</th>
          <th>Δ vs. Base</th>
          <th>Algorithm 1 Test</th>
          <th>p (Alg. 1)</th>
          <th>McNemar p (b/c)</th>
        </tr>
      </thead>
      <tbody>
        ${cmp
          .map(
            (c) => `
          <tr>
            <td><strong>${esc(c.label)}</strong></td>
            <td>${c.delta_pp > 0 ? "+" : ""}${c.delta_pp.toFixed(1)} pp</td>
            <td>${esc(c.paper_test)} (${esc(c.paper_stat)})</td>
            <td>${c.paper_p.toFixed(4)}</td>
            <td>${c.mcnemar_p.toFixed(4)} (${c.mcnemar_b}/${c.mcnemar_c})</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
    <p class="kpi-sub mt-16">
      <strong>Verdicts:</strong> Expertise Advantage (Eq. 2) = <span class="pill pill-green">SATISFIED</span> &bull;
      Robustness (Eq. 3) = <span class="pill pill-green">SATISFIED</span> &bull;
      Fidelity (Eq. 4) = <span class="pill pill-amber">NOT EVALUATED</span> (single expert strength level).
    </p>`;

  document.getElementById("diagnostics-panel").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Condition</th>
          <th>#### Format</th>
          <th>\\boxed{}</th>
          <th>Last-Line Fallback</th>
          <th>Mean Tokens</th>
          <th>Hit 512 Limit</th>
        </tr>
      </thead>
      <tbody>
        ${conds
          .map(
            (c) => `
          <tr>
            <td><strong>${esc(c.label)}</strong></td>
            <td>${c.extraction_rules.hash}</td>
            <td>${c.extraction_rules.boxed}</td>
            <td>${c.extraction_rules.lastline_fallback}</td>
            <td>${c.mean_tokens.toFixed(1)}</td>
            <td>${c.hit_max_tokens}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    </table>
    <p class="kpi-sub mt-16">
      <strong>Behavioural Insight:</strong> Expert persona increased strict adherence to the requested
      <code>#### &lt;number&gt;</code> output format from <code>3/50</code> (Baseline) and <code>2/50</code> (Irrelevant)
      to <code>14/50</code> (Expert) and <code>11/50</code> (Expert no CoT), with <code>0</code> token-limit truncations under Expert.
    </p>`;

  if (ollama) {
    const ob = ollama.baseline, oe = ollama.expert, oi = ollama.irrelevant;
    document.getElementById("cross-model-panel").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Run</th>
            <th>Model &amp; Runtime</th>
            <th>N</th>
            <th>Baseline</th>
            <th>Expert</th>
            <th>Irrelevant</th>
            <th>McNemar p (Exp / Irr)</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Primary Paper Run</strong></td>
            <td><code>Qwen/Qwen2.5-3B-Instruct</code> (fp16, Colab T4)</td>
            <td>50</td>
            <td>44/50 (88.0%)</td>
            <td>47/50 (94.0%, +6.0 pp)</td>
            <td>42/50 (84.0%, -4.0 pp)</td>
            <td>0.2500 / 0.6250</td>
          </tr>
          <tr>
            <td><strong>Local Ollama Check</strong></td>
            <td><code>${esc(ollama.model)}</code> (Ollama, <code>test.json</code>)</td>
            <td>${ollama.n}</td>
            <td>${ob.correct}/${ob.n} (${(ob.accuracy * 100).toFixed(1)}%)</td>
            <td>${oe.correct}/${oe.n} (${(oe.accuracy * 100).toFixed(1)}%)</td>
            <td>${oi.correct}/${oi.n} (${(oi.accuracy * 100).toFixed(1)}%)</td>
            <td>${oe.mcnemar_p.toFixed(4)} / ${oi.mcnemar_p.toFixed(4)}</td>
          </tr>
        </tbody>
      </table>`;
  }
}

function renderQuestions(perQuestion, filter = "all") {
  const hmHtml = ["baseline", "expert", "irrelevant"]
    .map((cond) => {
      const cells = perQuestion
        .map((q) => {
          const ok = q[`${cond}_correct`];
          const label = `Q#${q.qid + 1} (GSM8K ID ${q.gsm8k_index}): Gold=${q.gold}, ${cond}=${q[`${cond}_pred`]}`;
          return `<div class="hm-cell ${ok ? "hm-ok" : "hm-bad"}" title="${esc(label)}"></div>`;
        })
        .join("");
      return `
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
          <div style="width:90px;font-size:12px;font-weight:700;">${cond.toUpperCase()}</div>
          <div class="heatmap-strip" style="flex:1;">${cells}</div>
        </div>`;
    })
    .join("");
  document.getElementById("heatmap-container").innerHTML = hmHtml;

  const filtered = perQuestion.filter((q) => {
    const b = q.baseline_correct, e = q.expert_correct, r = q.irrelevant_correct;
    if (filter === "discordant") return !(b === e && e === r);
    if (filter === "base_wrong") return !b;
    if (filter === "irr_hurt") return b && !r;
    if (filter === "all_wrong") return !b && !e && !r;
    return true;
  });

  const tbody = document.querySelector("#questions-table tbody");
  tbody.innerHTML = filtered
    .map((q) => {
      const b = q.baseline_correct, e = q.expert_correct, r = q.irrelevant_correct;
      let pat = "All Agree";
      if (!b && !e && !r) pat = "All Wrong (Hard Problem)";
      else if (!b && e && !r) pat = "Expert Fixed Only (b_exp)";
      else if (!b && e && r) pat = "Both Personas Fixed";
      else if (b && e && !r) pat = "Irrelevant Hurt (c_irr)";

      const fmtCell = (pred, ok) =>
        `<span class="pill ${ok ? "pill-green" : "pill-red"}">${pred ?? "NONE"} (${ok ? "Yes" : "No"})</span>`;

      return `
        <tr>
          <td>${q.qid + 1}</td>
          <td><code>${q.gsm8k_index}</code></td>
          <td><strong>${q.gold}</strong></td>
          <td>${fmtCell(q.baseline_pred, b)}</td>
          <td>${fmtCell(q.expert_pred, e)}</td>
          <td>${fmtCell(q.irrelevant_pred, r)}</td>
          <td>${esc(pat)}</td>
        </tr>`;
    })
    .join("");
}

function initLabControls() {
  const select = document.getElementById("sample-select");
  const provSelect = document.getElementById("lab-provider");

  select.addEventListener("change", () => {
    if (!DATA || !DATA.samples) return;
    const s = DATA.samples[Number(select.value)];
    if (s) {
      document.getElementById("lab-question").value = s.question;
      document.getElementById("lab-gold").value = s.gold;
    }
  });

  document.getElementById("preset-groq").addEventListener("click", () => {
    provSelect.value = "openai_compatible";
    document.getElementById("lab-base-url").value = "https://api.groq.com/openai/v1";
    document.getElementById("lab-model").value = "qwen/qwen3.8-27b";
  });
  document.getElementById("preset-openrouter").addEventListener("click", () => {
    provSelect.value = "openai_compatible";
    document.getElementById("lab-base-url").value = "https://openrouter.ai/api/v1";
    document.getElementById("lab-model").value = "qwen/qwen3.8-27b:free";
  });
  document.getElementById("preset-hf").addEventListener("click", () => {
    provSelect.value = "huggingface";
    document.getElementById("lab-base-url").value = "https://router.huggingface.co/v1/chat/completions";
    document.getElementById("lab-model").value = "Qwen/Qwen2.5-3B-Instruct";
  });
  document.getElementById("preset-ollama-live").addEventListener("click", () => {
    provSelect.value = "ollama";
    document.getElementById("lab-base-url").value = "http://localhost:11434";
    document.getElementById("lab-model").value = "qwen2.5:1.5b-instruct";
  });

  document.getElementById("run-lab-btn").addEventListener("click", async () => {
    const btn = document.getElementById("run-lab-btn");
    const outDiv = document.getElementById("lab-results");
    btn.disabled = true;
    btn.textContent = "Running 3 conditions...";
    outDiv.innerHTML = `<div class="card">Running evaluation across Baseline, Expert, and Irrelevant conditions...</div>`;

    const goldVal = document.getElementById("lab-gold").value;
    const payload = {
      question: document.getElementById("lab-question").value,
      gold: goldVal === "" ? null : Number(goldVal),
      placement: document.getElementById("lab-placement").value,
      expert_persona: document.getElementById("lab-expert").value,
      irrelevant_persona: document.getElementById("lab-irrelevant").value,
      provider: provSelect.value,
      model: document.getElementById("lab-model").value,
      base_url: document.getElementById("lab-base-url").value || null,
      api_key: document.getElementById("lab-api-key").value || null,
    };

    try {
      const res = await fetch("/api/run-personas", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Request failed");

      const condCards = ["baseline", "expert", "irrelevant"]
        .map((c) => {
          const item = data.conditions[c];
          const verdict =
            item.correct === null
              ? `<span class="pill pill-blue">Extracted: ${esc(item.extracted ?? "NONE")}</span>`
              : item.correct
              ? `<span class="pill pill-green">CORRECT (${esc(item.extracted)})</span>`
              : `<span class="pill pill-red">INCORRECT (${esc(item.extracted ?? "NONE")})</span>`;
          return `
            <div class="card">
              <h3>${c.toUpperCase()} ${verdict}</h3>
              <p class="kpi-sub"><strong>Persona:</strong> <code>${esc(item.persona)}</code></p>
              <p class="kpi-sub"><strong>Extraction Rule:</strong> <code>${esc(item.rule)}</code></p>
              <pre class="code-box">${esc(item.raw_output)}</pre>
            </div>`;
        })
        .join("");

      const diffsHtml = Object.entries(data.prompt_diff.diffs_vs_baseline)
        .map(([c, lines]) => `<div><strong>baseline &rarr; ${esc(c)}:</strong> <code>${esc(lines.join(" | "))}</code></div>`)
        .join("");

      outDiv.innerHTML = `
        <div class="alert alert-blue">
          <strong>Backend:</strong> <code>${esc(data.model)}</code> (${esc(data.mode)})<br/>
          <strong>Fairness Prompt Diff (Task Turn Byte-Identical):</strong>${diffsHtml}
        </div>
        <div class="grid grid-3">${condCards}</div>`;
    } catch (err) {
      outDiv.innerHTML = `<div class="alert alert-amber"><strong>Error:</strong> ${esc(err.message)}</div>`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Run 3-Condition Evaluation";
    }
  });

  document.getElementById("run-ext-btn").addEventListener("click", async () => {
    const goldVal = document.getElementById("ext-gold").value;
    const res = await fetch("/api/extract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: document.getElementById("ext-text").value,
        gold: goldVal === "" ? null : Number(goldVal),
        allow_fallback: document.getElementById("ext-fallback").value === "true",
      }),
    });
    const d = await res.json();
    const okHtml =
      d.correct === null
        ? ""
        : d.correct
        ? `<span class="pill pill-green">Matches Gold</span>`
        : `<span class="pill pill-red">Does Not Match Gold</span>`;
    document.getElementById("ext-result").innerHTML = `
      <div class="alert alert-blue">
        <strong>Extracted Value:</strong> <code>${esc(d.extracted ?? "None")}</code> &bull;
        <strong>Rule Triggered:</strong> <code>${esc(d.rule)}</code> ${okHtml}
      </div>`;
  });
}

function initSimulator() {
  const runSim = async () => {
    const payload = {
      n: Number(document.getElementById("sim-n").value),
      k_baseline: Number(document.getElementById("sim-kb").value),
      k_expert: Number(document.getElementById("sim-ke").value),
      k_irrelevant: Number(document.getElementById("sim-kr").value),
      b_expert: Number(document.getElementById("sim-be").value),
      c_expert: Number(document.getElementById("sim-ce").value),
      b_irrelevant: Number(document.getElementById("sim-br").value),
      c_irrelevant: Number(document.getElementById("sim-cr").value),
    };
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = await res.json();
    if (!res.ok) {
      document.getElementById("sim-output").innerHTML = `<div class="alert alert-amber">${esc(d.detail)}</div>`;
      return;
    }
    const te = d.tests.expert_vs_baseline;
    const tr = d.tests.irrelevant_vs_baseline;
    const v = d.verdicts;
    document.getElementById("sim-output").innerHTML = `
      <table>
        <thead><tr><th>Metric / Verdict</th><th>Value</th><th>Interpretation</th></tr></thead>
        <tbody>
          <tr><td>Baseline / Expert / Irrelevant</td><td><code>${(d.accuracies.baseline.acc * 100).toFixed(1)}%</code> / <code>${(d.accuracies.expert.acc * 100).toFixed(1)}%</code> / <code>${(d.accuracies.irrelevant.acc * 100).toFixed(1)}%</code></td><td>&Delta;_e = ${d.accuracies.expert.delta_pp} pp, &Delta;_irr = ${d.accuracies.irrelevant.delta_pp} pp</td></tr>
          <tr><td>Expert vs. Baseline</td><td><code>${esc(te.test)}</code>: p = <code>${te.p.toFixed(4)}</code> (McNemar p = <code>${te.mcnemar_p.toFixed(4)}</code>)</td><td>${te.significant ? "Statistically significant" : "Not significant"} (${esc(te.reason)})</td></tr>
          <tr><td>Irrelevant vs. Baseline</td><td><code>${esc(tr.test)}</code>: p = <code>${tr.p.toFixed(4)}</code> (McNemar p = <code>${tr.mcnemar_p.toFixed(4)}</code>)</td><td>${tr.significant ? "Statistically significant" : "Not significant"} (${esc(tr.reason)})</td></tr>
          <tr><td>Expertise Advantage (Eq. 2)</td><td><span class="pill ${v.expertise_advantage_eq2 === "SATISFIED" ? "pill-green" : "pill-red"}">${v.expertise_advantage_eq2}</span></td><td>Robustness (Eq. 3): <span class="pill ${v.robustness_eq3 === "SATISFIED" ? "pill-green" : "pill-red"}">${v.robustness_eq3}</span></td></tr>
          <tr><td>Relevance Asymmetry (&gamma;, Eq. 5)</td><td><strong>${v.gamma.toFixed(3)}</strong> (&delta; = ${d.delta_gamma})</td><td>${v.gamma_gt_1 ? "&gamma; &gt; 1 (irrelevant moved accuracy more than expert)" : "&gamma; &le; 1 (no asymmetry in point estimates)"}</td></tr>
          <tr><td>80% Power Minimum Detectable Drop</td><td><strong>${v.min_detectable_drop_pp ?? "N/A"} pp</strong></td><td>Smallest drop detectable with 80% power at N=${d.n}</td></tr>
        </tbody>
      </table>`;
  };

  document.getElementById("run-sim-btn").addEventListener("click", runSim);
  const setVals = (n, kb, ke, kr, be, ce, br, cr) => {
    document.getElementById("sim-n").value = n;
    document.getElementById("sim-kb").value = kb;
    document.getElementById("sim-ke").value = ke;
    document.getElementById("sim-kr").value = kr;
    document.getElementById("sim-be").value = be;
    document.getElementById("sim-ce").value = ce;
    document.getElementById("sim-br").value = br;
    document.getElementById("sim-cr").value = cr;
    runSim();
  };
  document.getElementById("preset-paper").addEventListener("click", () => setVals(50, 44, 47, 42, 3, 0, 1, 3));
  document.getElementById("preset-ollama").addEventListener("click", () => setVals(5, 2, 3, 2, 1, 0, 1, 1));
  document.getElementById("preset-asymmetry").addEventListener("click", () => setVals(500, 440, 448, 360, 14, 6, 5, 85));
  runSim();
}

function renderLiterature(lit) {
  document.querySelector("#literature-table tbody").innerHTML = lit
    .map(
      (r) => `
      <tr>
        <td><strong>${esc(r.study)}</strong></td>
        <td>${esc(r.year)}</td>
        <td>${esc(r.model_setting)}</td>
        <td>${esc(r.manipulation)}</td>
        <td>${esc(r.injection_point)}</td>
        <td>${esc(r.main_result)}</td>
        <td><span class="pill pill-blue">${esc(r.supports_asymmetry)}</span></td>
      </tr>`
    )
    .join("");
}

function populateLabFromOverview(samples, overview) {
  const select = document.getElementById("sample-select");
  select.innerHTML = samples.map((s, idx) => `<option value="${idx}">${esc(s.label)}</option>`).join("");
  if (samples.length > 0) {
    document.getElementById("lab-question").value = samples[0].question;
    document.getElementById("lab-gold").value = samples[0].gold;
  }
  const provSelect = document.getElementById("lab-provider");
  const banner = document.getElementById("lab-env-banner");
  if (overview.env_live_ready && overview.env_provider !== "demo") {
    provSelect.value = overview.env_provider;
    document.getElementById("lab-model").value = overview.env_model || "Qwen/Qwen2.5-3B-Instruct";
    document.getElementById("lab-base-url").value = overview.env_base_url || "";
    banner.innerHTML = `<strong>Live Qwen Backend Active:</strong> Server configured with <code>${esc(overview.env_model)}</code> (${esc(overview.env_provider)}). Leave API Key blank to use the server token.`;
  } else {
    banner.innerHTML = `<strong>Demo Mode Active:</strong> Use built-in GSM8K samples for recorded <code>Qwen2.5-3B-Instruct</code> answers, OR click <strong>Groq Free Qwen3.8-27B</strong> / <strong>OpenRouter Free Qwen</strong> and paste a free API key below for live Qwen answers.`;
  }
}

async function boot() {
  initTabs();
  initLabControls();
  initSimulator();

  document.querySelectorAll("[data-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-filter]").forEach((b) => b.classList.add("btn-secondary"));
      btn.classList.remove("btn-secondary");
      if (DATA && DATA.qwen3b) {
        renderQuestions(DATA.qwen3b.per_question, btn.dataset.filter);
      }
    });
  });

  try {
    const res = await fetch("/api/overview");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    DATA = await res.json();

    try { renderKpis(DATA.qwen3b); } catch (e) { console.error(e); }
    try { renderAccuracySvg(DATA.qwen3b.summary.conditions); } catch (e) { console.error(e); }
    try { renderEffectSvg(DATA.qwen3b.summary.conditions); } catch (e) { console.error(e); }
    try { renderVerdictsAndDiagnostics(DATA.qwen3b, DATA.ollama_qwen15b); } catch (e) { console.error(e); }
    try { renderQuestions(DATA.qwen3b.per_question, "all"); } catch (e) { console.error(e); }
    try { populateLabFromOverview(DATA.samples, DATA); } catch (e) { console.error(e); }
    try { renderLiterature(DATA.literature); } catch (e) { console.error(e); }
  } catch (err) {
    console.error("Overview load failed:", err);
    const banner = document.getElementById("lab-env-banner");
    if (banner) {
      banner.innerHTML = `<strong>Notice:</strong> Could not load overview data (${esc(err.message)}). Live buttons still work—refresh the page if Railway just restarted.`;
    }
  }
}

boot();
