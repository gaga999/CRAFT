// Data sources: poster/tables/overall_performance.tex (main, 2ddc8f1)
// Latent: docs/manipulation_analysis.md, seed 12345, except Puzzle 3×3 Play (84.8),
// which is from docs/puzzle_3x3_play_ablation.md, seed 4242. Action: seed 777.
// Chunk lengths: docs/action_chunk_length_ablation.md (main), averaged over eight tasks.
// H = 5 averages RESULTS over the same eight, as in poster/figures/chunk_length.tex.
const METHODS = [["CRL", "#c3cad4"], ["CRL+AC", "#8a94a3"], ["Action", "#d9702b"], ["Latent (ours)", "#2d5fb3"]];
// Each row: CRL, CRL+AC, Action, Latent; Play then Noisy for each method.
const RESULTS = {
  "Cube Single": [74, 86, 81, 74, 94, 90, 95.2, 99.2], "Cube Double": [29, 10, 25, 25, 52, 10, 61.2, 35.2],
  "Cube Triple": [12, 2, 5, 3, 14, 1.2, 27.2, 3.2], "Puzzle 3×3": [28, 35, 21, 56, 41.6, 92, 84.8, 100],
  "Puzzle 4×4": [58, 1, 62, 42, 80, 71.2, 76.8, 73.6], "Puzzle 4×5": [18, 4, 19, 16, 16.4, 17.6, 20, 20],
  "Puzzle 4×6": [16, 4, 15, 15, 26.4, 14.8, 29.6, 27.2], "Scene": [33, 17, 54, 30, 36.4, 20.8, 63.2, 47.2],
};
// Best of the seven methods in Table 1 of arXiv 2608.30640, per dataset: Play, then Noisy.
const PUBLISHED = {
  "Cube Single": [[81, "CRL+AC"], [99, "GCIQL"]], "Cube Double": [[40, "GCIQL"], [25, "CRL+AC"]],
  "Cube Triple": [[12, "CRL"], [9, "GCIVL"]], "Puzzle 3×3": [[95, "GCIQL"], [94, "GCIQL"]],
  "Puzzle 4×4": [[62, "CRL+AC"], [42, "CRL+AC"]], "Puzzle 4×5": [[19, "CRL+AC"], [19, "GCIQL, GCIVL"]],
  "Puzzle 4×6": [[16, "CRL"], [18, "GCIQL"]], "Scene": [[54, "CRL+AC"], [30, "CRL+AC"]],
};
const CHUNKS = { "Replan every 5 actions": [[54.6, 73.25], [61.05, 75.75], [48.4, 61.35]], "Execute the whole chunk": [[54.6, 73.25], [56.2, 69.5], [15.7, 31.4]] };
const f1 = v => (Math.round((v + 1e-9) * 10) / 10).toFixed(1);
const svg = (w, h, label, body) => `<svg viewBox="0 0 ${w} ${h}" role="group" aria-label="${label}">${body}</svg>`;
const mark = (tip, body) => `<g data-tip="${tip}" tabindex="0" role="img" aria-label="${tip}">${body}</g>`;

function dotPanel(title, offset, from) {
  const rows = Object.entries(RESULTS);
  const step = 432 / rows.length;
  const y = rate => 290 - rate * 2.5;
  let s = `<text class="t" x="42" y="15">${title}</text><text class="m" x="474" y="15" text-anchor="end">Success rate</text>`;
  for (const rate of [0, 25, 50, 75, 100]) {
    s += `<path d="M42 ${y(rate)}H474" stroke="#e4e9f0"/><text class="m" x="34" y="${y(rate) + 4}" text-anchor="end">${rate}%</text>`;
  }
  rows.forEach(([name, row], i) => {
    const x = 42 + (i + 0.5) * step;
    const [family, task] = name.split(" ");
    s += `<text x="${x}" y="316" text-anchor="middle">${family}${task ? `<tspan x="${x}" dy="15">${task}</tspan>` : ""}</text>`;
    const values = METHODS.slice(from).map((_, k) => row[2 * (from + k) + offset]);
    s += `<path d="M${x} ${y(Math.min(...values))}V${y(Math.max(...values))}" stroke="#dbe2ec" stroke-width="2"/>`;
    // Draw larger circles first so equal scores appear as concentric markers.
    values.forEach((rate, k) => {
      const [method, color] = METHODS[from + k];
      const tiesAbove = values.slice(k + 1).filter(other => other === rate).length;
      const radius = 5 + 3 * tiesAbove;
      s += mark(`${name} ${title}, ${method}: ${f1(rate)}%`, `<circle cx="${x}" cy="${y(rate)}" r="${radius}" fill="${color}" stroke="#fff" stroke-width="1.25"/>`);
    });
  });
  return svg(480, 340, `Success rate by task, ${title}`, s);
}

function barPanel(title, groups) {
  const y = v => 196 - v * 1.6;
  let s = `<text class="t" x="36" y="14">${title}</text>`;
  for (const v of [0, 25, 50, 75, 100]) s += `<path d="M36 ${y(v)}H470" stroke="#e4e9f0"/><text class="m" x="28" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
  groups.forEach((pair, g) => {
    pair.forEach((v, k) => {
      const x = 50 + g * 145 + k * 60, h = 196 - y(v), c = METHODS[k + 2];
      s += mark(`${title}, H = ${[5, 10, 25][g]}, ${c[0]}: ${f1(v)}%`, `<path d="M${x} 196v${4 - h}q0 -4 4 -4h48q4 0 4 4v${h - 4}z" fill="${c[1]}"/>`) + `<text x="${x + 28}" y="${y(v) - 7}" text-anchor="middle">${f1(v)}</text>`;
    });
    s += `<text class="m" x="${108 + g * 145}" y="216" text-anchor="middle">H = ${[5, 10, 25][g]}</text>`;
  });
  return svg(480, 222, title, s);
}

const baselines = document.querySelector("#baselines");
const drawDots = () => {
  const from = baselines.checked ? 0 : 2;
  document.querySelector("#dots").innerHTML = dotPanel("Play", 0, from) + dotPanel("Noisy", 1, from);
  document.querySelectorAll(".legend .base").forEach(el => { el.hidden = !baselines.checked; });
};
drawDots();
document.querySelector("#bars").innerHTML = Object.entries(CHUNKS).map(([t, g]) => barPanel(t, g)).join("");

// The full table adds the best published score, with its method, after CRL+AC.
const COLUMNS = ["CRL", "CRL+AC", "Best published", "Action", "Latent (ours)"];
const rows = Object.entries(RESULTS).map(([n, r]) => [n, [...r.slice(0, 4), ...PUBLISHED[n].map(p => p[0]), ...r.slice(4)], PUBLISHED[n].map(p => p[1])]);
const mean = i => rows.reduce((a, [, r]) => a + r[i], 0) / rows.length;
const cells = (r, names) => r.map((v, i) => {
  const rank = [...new Set(r.filter((_, j) => j % 2 === i % 2))].sort((a, b) => b - a).indexOf(v);
  const score = rank === 0 ? `<strong>${f1(v)}</strong>` : rank === 1 ? `<u>${f1(v)}</u>` : f1(v);
  return `<td>${score}${names && (i === 4 || i === 5) ? `<small class="method">${names[i - 4]}</small>` : ""}</td>`;
}).join("");
document.querySelector("#full").innerHTML = `<thead><tr><th></th>${COLUMNS.map(c => `<th colspan="2">${c}</th>`).join("")}</tr><tr><th>Success (%) ↑</th>${"<th>Play</th><th>Noisy</th>".repeat(COLUMNS.length)}</tr></thead><tbody>${rows.map(([n, r, names]) => `<tr><td>${n}</td>${cells(r, names)}</tr>`).join("")}<tr class="sum"><td>Mean</td>${cells([...Array(10).keys()].map(mean))}</tr></tbody>`;

const tip = document.querySelector("#tip");
const show = (el, x, y) => { tip.textContent = el.dataset.tip; tip.style.display = "block"; tip.style.left = Math.max(8, Math.min(x + 12, innerWidth - tip.offsetWidth - 8)) + "px"; tip.style.top = Math.max(8, y - tip.offsetHeight - 10) + "px"; };
const hide = () => { tip.style.display = "none"; };
const bindTips = () => document.querySelectorAll("[data-tip]").forEach(el => {
  el.addEventListener("pointermove", e => show(el, e.clientX, e.clientY));
  el.addEventListener("pointerleave", hide);
  el.addEventListener("focus", () => { const b = el.getBoundingClientRect(); show(el, b.right, b.top); });
  el.addEventListener("blur", hide);
});
bindTips();
baselines.addEventListener("change", () => { hide(); drawDots(); bindTips(); });

// Load a whole clip before playing it, so that seeking works on any server.
async function loadClip(video, url) {
  video.dataset.want = url;
  let source = url;
  try {
    const response = await fetch(url);
    if (response.ok) source = URL.createObjectURL(await response.blob());
  } catch { /* Opened from disk: play the file directly. */ }
  if (video.dataset.want !== url) { if (source !== url) URL.revokeObjectURL(source); return; }
  if (video.src.startsWith("blob:")) URL.revokeObjectURL(video.src);
  video.src = source;
}

const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
document.querySelectorAll(".shot").forEach(shot => {
  const video = shot.querySelector("video"), button = shot.querySelector(".toggle");
  const bar = document.createElement("input");
  Object.assign(bar, { type: "range", className: "seek", min: 0, max: 1000, step: 1, value: 0 });
  shot.append(bar);
  let dragging = false, resume = false;
  const sync = () => {
    button.textContent = video.paused ? "▶" : "❚❚";
    button.setAttribute("aria-label", `${video.paused ? "Play" : "Pause"} video: ${video.getAttribute("aria-label")}`);
    bar.setAttribute("aria-label", `Position in video: ${video.getAttribute("aria-label")}`);
  };
  const follow = () => {
    if (!dragging && video.duration) bar.value = 1000 * video.currentTime / video.duration;
    if (!video.paused) requestAnimationFrame(follow);
  };
  video.addEventListener("play", () => { if (!dragging) sync(); follow(); });
  video.addEventListener("pause", () => { if (!dragging) sync(); });
  video.addEventListener("seeked", follow);
  video.addEventListener("emptied", () => { bar.value = 0; });
  button.addEventListener("click", () => (video.paused ? video.play() : video.pause()));
  bar.addEventListener("pointerdown", () => { dragging = true; resume = !video.paused; video.pause(); });
  bar.addEventListener("input", () => { if (video.duration) video.currentTime = bar.value / 1000 * video.duration; });
  const release = () => { if (!dragging) return; dragging = false; if (resume) video.play(); sync(); };
  bar.addEventListener("pointerup", release);
  bar.addEventListener("pointercancel", release);
  if (still) { video.autoplay = false; video.pause(); }
  if (video.getAttribute("src")) loadClip(video, video.getAttribute("src"));
  sync();
});

// Video explorer. PAIRS comes from static/pairs.js; lists are [Action, Latent].
const TASKS = {
  cube_single: ["Horizontal", "Vertical 1", "Vertical 2", "Diagonal 1", "Diagonal 2"],
  cube_double: ["Move one cube", "Move two, layout 1", "Move two, layout 2", "Swap cubes", "Stack cubes"],
  cube_triple: ["Move one cube", "Move three", "Unstack", "Cycle cubes", "Stack cubes"],
  scene: ["Open drawer and window", "Unlock and lock", "Rearrange, medium", "Put cube in drawer", "Rearrange, hard"],
};
const LEVELS = {
  "Environment": { cube_single: "Cube Single", cube_double: "Cube Double", scene: "Scene", puzzle_3x3: "Puzzle 3×3", puzzle_4x4: "Puzzle 4×4" },
  "Harder": { cube_triple: "Cube Triple", puzzle_4x6: "Puzzle 4×6" },
};
const NAMES = Object.assign({}, ...Object.values(LEVELS));
const picked = { env: "puzzle_3x3", data: "play", task: 5 };
const $ = id => document.getElementById(id);
const label = (env, t) => (TASKS[env] || [])[t - 1] || `Task ${t}`;

function group(name, key, options) {
  return `<div role="group" aria-label="${name}"><b>${name}</b>${options.map(([value, text]) =>
    `<button type="button" data-key="${key}" data-value="${value}" aria-pressed="${String(picked[key]) === String(value)}">${text}</button>`).join("")}</div>`;
}

function drawPair() {
  // The harder environments have Play clips only.
  if (!PAIRS[`${picked.env}_${picked.data}`]) picked.data = "play";
  const id = `${picked.env}_${picked.data}`, pair = PAIRS[id], task = pair.tasks[picked.task - 1];
  const file = `static/videos/pairs/${id}_${picked.task}`, title = label(picked.env, picked.task);
  const unit = picked.env.startsWith("cube") ? "cubes in place" : picked.env === "scene" ? "goals met" : "buttons correct";
  $("picker").innerHTML = Object.entries(LEVELS).map(([name, envs]) => group(name, "env", Object.entries(envs))).join("")
    + group("Data", "data", [["play", "Play"], ["noisy", "Noisy"]].filter(([data]) => PAIRS[`${picked.env}_${data}`]))
    + group("Task", "task", pair.tasks.map((t, i) => [i + 1, label(picked.env, i + 1)]));
  ["direct", "latent"].forEach((who, k) => {
    const [start, end] = task.parts[k];
    $(`${who}-rate`).textContent = `${Math.round(100 * task.rate[k])}% on this task`;
    $(`${who}-result`).textContent = task.success[k] ? `✓ Solved in ${task.steps[k]} steps`
      : `✗ ${end} of ${task.total} ${unit} after ${task.steps[k]} steps (${start} at start)`;
    $(`${who}-result`).className = task.success[k] ? "ok" : "bad";
  });
  const video = $("duel");
  video.setAttribute("aria-label", `${NAMES[picked.env]}, ${title}, Action and Latent side by side`);
  video.poster = `${file}.jpg`;
  video.removeAttribute("src");
  video.load();
  loadClip(video, `${file}.mp4`);
  $("duel-goal").src = `${file}_goal.jpg`;
  $("duel-title").textContent = `${NAMES[picked.env]} ${picked.data === "play" ? "Play" : "Noisy"}: ${title}`;
  const main = RESULTS[NAMES[picked.env]], column = picked.data === "play" ? 0 : 1;
  $("duel-rate").textContent = `Goal shown left. Mean over all five tasks: Action ${f1(main[4 + column])}%, Latent ${f1(main[6 + column])}%.`;
}
$("picker").addEventListener("click", e => {
  const button = e.target.closest("button");
  if (!button) return;
  const { key, value } = button.dataset;
  picked[key] = key === "task" ? +value : value;
  if (key === "env") picked.task = 1;
  drawPair();
  document.querySelector(`#picker [data-key="${key}"][data-value="${value}"]`).focus();
});
drawPair();
