"use strict";

const $ = (sel) => document.querySelector(sel);
const STAGES = ["baseline", "propose", "verify", "benchmark", "report"];
const state = { catalog: [], pollTimer: null, jobId: null, title: "My program" };

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function mode() {
  return document.querySelector('input[name="mode"]:checked').value;
}

function setMode(value) {
  document.querySelector(`input[name="mode"][value="${value}"]`).checked = true;
  updateModeUi();
}

function updateModeUi() {
  const check = mode() === "check";
  $("#run").textContent = check ? "Check my code" : "Make it parallel";
  $("#proposer-choice").hidden = check;
  $("#pipeline li[data-stage='propose']").dataset.state = check ? "skipped" : "";
}

// ------------------------------------------------------------- samples

async function loadCatalog() {
  try {
    const res = await fetch("/catalog.json");
    state.catalog = await res.json();
  } catch {
    state.catalog = [];
  }
  const list = $("#sample-list");
  list.innerHTML = "";
  for (const s of state.catalog) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "sample";
    b.textContent = s.title;
    b.title = s.blurb;
    b.setAttribute("aria-pressed", "false");
    b.addEventListener("click", () => loadSample(s, b));
    list.appendChild(b);
  }
}

async function loadSample(sample, button) {
  const res = await fetch(`/samples/${sample.file}`);
  if (!res.ok) {
    showFormError("That sample could not be loaded. Try another one.");
    return;
  }
  $("#source").value = await res.text();
  $("#args").value = sample.args;
  $("#check-args").value = sample.check_args || "";
  state.title = sample.title;
  setMode(sample.mode || "parallelize");
  document.querySelectorAll(".sample").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
  showFormError("");
}

// ------------------------------------------------------------- running

function showFormError(text) {
  $("#form-error").textContent = text;
}

async function startJob() {
  const source = $("#source").value;
  if (!source.trim()) {
    showFormError("Paste a C program or pick a sample first.");
    return;
  }
  if (mode() === "check" && !source.includes("#pragma omp")) {
    showFormError("Check mode needs code that already has #pragma omp lines. To add them, choose Make it parallel.");
    return;
  }
  showFormError("");
  const body = {
    mode: mode(),
    source,
    args: $("#args").value.trim(),
    check_args: $("#check-args").value.trim(),
    lab_cores: Number($("#lab-cores").value) || 32,
    title: state.title,
    proposer: $("#proposer").value,
  };
  $("#run").disabled = true;
  try {
    const res = await fetch("/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `request failed (${res.status})`);
    history.replaceState(null, "", `#job=${data.jobId}`);
    follow(data.jobId);
  } catch (err) {
    showFormError(err.message);
    $("#run").disabled = false;
  }
}

function resetPipeline(jobMode) {
  for (const li of document.querySelectorAll("#pipeline li")) {
    li.dataset.state = li.dataset.stage === "propose" && jobMode === "check" ? "skipped" : "";
    li.querySelector(".step-live")?.remove();
  }
}

function follow(jobId) {
  clearTimeout(state.pollTimer);
  state.jobId = jobId;
  $("#report").hidden = true;
  $("#run").disabled = true;
  $("#run-status").textContent = "Starting…";
  poll(jobId, 0);
}

async function poll(jobId, failures) {
  if (jobId !== state.jobId) return;
  try {
    const res = await fetch(`/jobs/${jobId}`);
    if (res.status === 404) {
      $("#run-status").textContent = "This result has expired or the link is wrong.";
      $("#run").disabled = false;
      return;
    }
    const job = await res.json();
    renderTimeline(job);
    if (job.status === "DONE") {
      $("#run").disabled = false;
      $("#run-status").textContent = "";
      renderReport(job.report);
      return;
    }
    if (job.status === "FAILED") {
      $("#run").disabled = false;
      const last = job.events?.[job.events.length - 1];
      $("#run-status").textContent = last ? last.message : "The run stopped.";
      return;
    }
    state.pollTimer = setTimeout(() => poll(jobId, 0), 2000);
  } catch {
    const wait = Math.min(15000, 2000 * 2 ** failures);
    $("#run-status").textContent = "Lost contact with the server. Retrying…";
    state.pollTimer = setTimeout(() => poll(jobId, failures + 1), wait);
  }
}

function renderTimeline(job) {
  resetPipeline(job.mode);
  const latest = {};
  for (const e of job.events || []) latest[e.stage] = e;
  for (const stage of STAGES) {
    const e = latest[stage];
    if (!e) continue;
    const li = document.querySelector(`#pipeline li[data-stage="${stage}"]`);
    li.dataset.state = e.status;
    const live = document.createElement("span");
    live.className = "step-live";
    live.textContent = e.message;
    li.appendChild(live);
  }
  const running = (job.events || []).filter((e) => e.status === "running").pop();
  if (job.status === "RUNNING") {
    $("#run-status").textContent = running ? `${running.message}…` : "Queued…";
  }
}

// -------------------------------------------------------------- report

const fmtS = (s) => (s >= 10 ? s.toFixed(1) : s.toFixed(2)) + " s";
const fmtX = (x) => x.toFixed(1) + "×";

function lanesChart(bench) {
  const rows = [{ label: "Serial original", threads: 1, time: bench.serial_s, serial: true },
    ...bench.scaling.map((s) => ({ label: `${s.threads} thread${s.threads > 1 ? "s" : ""}`, threads: s.threads,
      time: s.median_s, speedup: s.speedup }))];
  const maxT = Math.max(...rows.map((r) => r.time));
  const left = 128, barW = 470, right = 170, gap = 5;
  let y = 12;
  const parts = [];
  for (const r of rows) {
    const h = Math.max(26, r.threads * gap + 16);
    const len = Math.max(4, (r.time / maxT) * barW);
    const top = y + (h - (r.threads - 1) * gap) / 2;
    parts.push(`<text x="0" y="${y + h / 2 + 4}">${esc(r.label)}</text>`);
    for (let i = 0; i < r.threads; i++) {
      parts.push(`<line class="lane${r.serial ? " serial" : ""}" x1="${left}" x2="${left + len}" y1="${top + i * gap}" y2="${top + i * gap}" stroke-width="3"/>`);
    }
    const note = r.serial ? fmtS(r.time) : `${fmtS(r.time)}, ${fmtX(r.speedup)}`;
    parts.push(`<text class="${r.serial ? "" : "dim"}" x="${left + len + 10}" y="${y + h / 2 + 4}">${note}</text>`);
    y += h;
  }
  const width = left + barW + right;
  return `<svg class="lanes" viewBox="0 0 ${width} ${y + 8}" role="img"
    aria-label="Run time for the serial original and for 1 to ${bench.cpu_count} threads. Each line is one thread.">
    ${parts.join("")}</svg>`;
}

function checkItems(checks) {
  return checks.map((c) => {
    let cls = c.passed ? "pass" : "fail";
    let title = "", detail = "";
    if (c.name === "compile") {
      title = c.passed ? "Compiles" : "Does not compile";
      detail = c.passed ? "gcc -O2 -fopenmp" : c.detail;
    } else if (c.name === "race") {
      if (c.status === "passed") {
        title = "No data races found";
        detail = `ThreadSanitizer with ${c.archer_active ? "Archer" : "OpenMP"} support, ${c.threads} threads.`;
      } else if (c.status === "failed") {
        title = "Data race found";
        detail = (c.locations || []).map((l) => `line ${l.line} (${l.function})`).join(", ");
      } else {
        cls = "warn";
        title = "Race check could not run";
        detail = c.reason || "";
      }
    } else if (c.name === "outputs") {
      title = c.passed ? "Same answers at every thread count" : "Answers changed";
      detail = (c.per_thread || []).map((p) => {
        const t = `${p.threads} thread${p.threads > 1 ? "s" : ""}`;
        if (p.error) return `${t}: ${p.error}`;
        if (p.matches) return `${t}: match` + (p.max_rel_diff ? ` (largest difference ${p.max_rel_diff.toExponential(1)})` : "");
        const m = (p.mismatches || [])[0];
        return `${t}: expected ${m?.expected}, got ${m?.actual}`;
      }).join("; ");
    } else if (c.name === "repeat") {
      title = c.passed ? "Same answer when run again" : "Different answer when run again";
      detail = c.detail || "";
    }
    return `<li class="${cls}">${esc(title)}<span class="detail">${esc(detail)}</span></li>`;
  }).join("");
}

function diffView(diff) {
  const lines = diff.split("\n").filter((l) => !l.startsWith("---") && !l.startsWith("+++"));
  return `<pre class="diff">${lines.map((l) => {
    const cls = l.startsWith("+") ? "add" : l.startsWith("-") ? "del" : l.startsWith("@@") ? "hunk" : "";
    return `<span class="${cls}">${esc(l) || " "}</span>`;
  }).join("")}</pre>`;
}

function raceSource(source, checks) {
  const race = checks.find((c) => c.name === "race" && c.status === "failed");
  if (!race) return "";
  const hot = new Set(race.locations.map((l) => l.line));
  const lines = source.split("\n");
  const first = Math.max(1, Math.min(...hot) - 4), last = Math.min(lines.length, Math.max(...hot) + 3);
  let out = "";
  for (let n = first; n <= last; n++) {
    out += `<span class="${hot.has(n) ? "hot" : ""}">${String(n).padStart(4)}  ${esc(lines[n - 1])}</span>`;
  }
  return `<h3>Where the race is</h3><pre class="source-lines">${out}</pre>`;
}

function verdict(r) {
  const b = r.benchmark;
  if (r.status === "verified" || r.status === "check_passed") {
    const head = b ? `Verified: ${fmtX(b.best.speedup)} faster on ${b.best.threads} cores` : "Verified";
    const text = r.mode === "check"
      ? "Your OpenMP code passed every check."
      : "Every change passed the race check and gave the same answers as your serial program.";
    return { cls: "good", head, text };
  }
  if (r.status === "check_failed") {
    return { cls: "bad", head: "Not safe: this parallel code changes the answer",
      text: "Your OpenMP version does not behave like the serial program. Details are below." };
  }
  return { cls: "bad", head: "Kept serial: no version passed every check",
    text: "Samantar tried three times and the verifier rejected each attempt, so it did not hand you unsafe code." };
}

function renderReport(r) {
  const v = verdict(r);
  const b = r.benchmark, a = r.amdahl;
  const final = r.attempts[r.attempts.length - 1] || { checks: [] };
  let figures = "";
  if (b) {
    figures = `<div class="figures">
      <div class="figure"><span class="value">${fmtS(b.serial_s)} → ${fmtS(b.best.median_s)}</span><span class="label">serial original to ${b.best.threads} threads</span></div>
      ${a ? `<div class="figure"><span class="value">up to ${fmtX(a.lab_speedup)}</span><span class="label">estimate for your ${a.lab_cores}-core machine</span></div>` : ""}
      <div class="figure"><span class="value">$${b.per_run_usd.toFixed(5)}</span><span class="label">AWS cost of one parallel run here</span></div>
    </div>`;
  }

  const blocks = [];
  if (b) {
    blocks.push(`<div class="block wide"><h3>Run time, one line per thread</h3>${lanesChart(b)}
      <p class="muted">Median of ${b.repeats} runs on AWS Lambda with ${b.cpu_count} vCPUs.</p></div>`);
  }
  blocks.push(`<div class="block"><h3>Safety checks</h3><ul class="checks">${checkItems(final.checks)}</ul>
    ${r.attempts.length > 1 ? `<p class="muted">${r.attempts.map((x) => `Attempt ${x.attempt}: ${x.passed ? "passed" : "rejected"}`).join(". ")}.</p>` : ""}
    </div>`);
  if (a) {
    blocks.push(`<div class="block"><h3>On a bigger machine</h3>
      <p>About ${Math.round(a.parallel_fraction * 100)}% of the run time is parallel (Amdahl's law fitted to the timings${a.r2 != null ? `, R² ${a.r2}` : ""}).
      These are upper bounds: memory bandwidth usually limits speed-up before the core count does.
      ${(a.thread_counts || []).length === 2 ? "This sandbox has 2 cores, so the fit rests on two timings: treat it as a rough estimate." : ""}</p>
      <table class="plain"><thead><tr><th>Cores</th><th class="num">Estimated speed-up</th></tr></thead>
      <tbody>${a.predictions.map((p) => `<tr><td>${p.cores}</td><td class="num">${fmtX(p.speedup)}</td></tr>`).join("")}</tbody></table></div>`);
  } else if (r.status === "check_failed") {
    blocks.push(`<div class="block">${raceSource(r.original_source, final.checks) || "<h3>What changed</h3><p>The answers differ from the serial run. See the safety checks.</p>"}</div>`);
  }
  if (r.changes && r.changes.length) {
    const byRules = r.proposer === "rules";
    blocks.push(`<div class="block wide"><h3>${byRules ? "What the fixed rules changed (no AI), and why" : "What the AI agent changed, and why"}</h3>
      ${byRules && r.fallback_reason ? `<p class="muted proposer-note">Written by Samantar's fixed rules, not by AI. ${esc(r.fallback_reason)}</p>` : ""}
      ${r.summary ? `<p>${esc(r.summary)}</p>` : ""}
      <ul class="changes">${r.changes.map((c) => `<li><span class="line-ref">Line ${c.line}</span> <code>${esc(c.code)}</code><br>${esc(c.why)}</li>`).join("")}</ul>
      ${r.left_serial?.length ? `<p class="muted">Left serial: ${r.left_serial.map(esc).join("; ")}</p>` : ""}
      ${r.logic_changes?.length > 6 ? `<p class="muted">Note: ${byRules ? "the rules" : "the agent"} edited ${r.logic_changes.length} non-OpenMP lines. Review the diff.</p>` : ""}
    </div>`);
  }
  if (r.diff) blocks.push(`<div class="block wide"><h3>The diff</h3>${diffView(r.diff)}</div>`);
  const c = r.cost;
  blocks.push(`<div class="block wide"><h3>What this check cost</h3>
    <p>${c.sandbox_seconds} s of sandbox time${c.tokens_in ? ` and ${(c.tokens_in + c.tokens_out).toLocaleString()} model tokens` : ""}: about $${c.total_usd.toFixed(3)} in total.</p></div>`);

  const canDownload = r.status === "verified" || r.status === "check_passed";
  $("#report").innerHTML = `
    <div class="verdict ${v.cls}"><h2>${esc(v.head)}</h2><p>${esc(v.text)}</p>${figures}</div>
    <div class="report-body">${blocks.join("")}</div>
    <div class="report-actions">
      ${canDownload && r.mode === "parallelize" ? '<button class="primary" type="button" id="download">Download parallel.c</button>' : ""}
      <button class="secondary" type="button" id="copy-link">Copy link to this result</button>
    </div>`;
  $("#report").hidden = false;
  $("#download")?.addEventListener("click", () => {
    const blob = new Blob([r.final_source], { type: "text/x-c" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "parallel.c";
    link.click();
    URL.revokeObjectURL(link.href);
  });
  $("#copy-link").addEventListener("click", async (e) => {
    await navigator.clipboard.writeText(location.href);
    e.target.textContent = "Link copied";
  });
  if (!$("#source").value) {
    $("#source").value = r.original_source;
    $("#args").value = (r.args || []).join(" ");
  }
  $("#report").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
}

// ---------------------------------------------------------------- start

document.querySelectorAll('input[name="mode"]').forEach((el) => el.addEventListener("change", updateModeUi));
$("#run").addEventListener("click", startJob);
loadCatalog();
updateModeUi();
const fromHash = location.hash.match(/job=([0-9a-f]{32})/);
if (fromHash) follow(fromHash[1]);
