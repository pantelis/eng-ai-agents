{
const $ = id => document.getElementById(id);
const LAST_STEP = 60, STEP_MS = 100, HOLD_MS = 1600;
const NAMES = {"grpo-g4": "PicoVLA-D after GRPO", "bc": "PicoVLA-D, cloned", "expert": "Scripted expert"};
const STARTS = {"reference": "Above the chute", "random": "Random start"};
const SQUARES = [["#d55e00", "#a84a00"], ["#009e73", "#007a59"], ["#0072b2", "#00588a"]];
const SIDE = 0.08, CHUTE = 0.15, FLOOR = 0.02;

// ---- the machine, drawn from the state values that the simulator recorded ----

function between(a, b, f) {
  // claw and squares glide between two recorded steps; a delivered square (x = -1) does not
  return a.map((v, i) => i === 2 || i === 3 || v < 0 || b[i] < 0 ? v : v + (b[i] - v) * f);
}

function draw(canvas, state) {
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(devicePixelRatio || 1, 2);
  if (!w) return;
  if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr);
  if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr);
  const g = canvas.getContext("2d"), s = Math.min(w, h), left = (w - s) / 2;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.fillStyle = "#dbdbdb"; g.fillRect(0, 0, w, h);
  const box = (x, z, bw, bh, color) => { g.fillStyle = color; g.fillRect(left + x * s, h - (z + bh) * s, bw * s, bh * s); };
  const [cx, cz, closed, held] = state;
  g.fillStyle = "#8c8c8c"; g.fillRect(0, h - FLOOR * s, w, FLOOR * s);
  // like clawgrab.drawing: the cable is midway between the fingers, and a held square is drawn in the middle
  const reach = 4 / 64, bar = 1 / 64, spread = closed > .5 ? (held >= 0 ? SIDE / 2 + bar / 2 : bar) : reach;
  for (let k = 0; k < 3; k++) {
    let x = state[4 + 2 * k];
    const z = state[5 + 2 * k];
    if (x < 0) continue;
    if (k === held) x = cx;
    if (z < .5) box(x - SIDE / 2 + .008, FLOOR - .01, SIDE, .01, "#0000002e");
    box(x - SIDE / 2, Math.max(z, FLOOR), SIDE, SIDE, SQUARES[k][0]);
    box(x + SIDE / 2 - .016, Math.max(z, FLOOR), .016, SIDE, SQUARES[k][1]);
  }
  box(0, 0, CHUTE, .12, "#4d4d4d"); box(CHUTE - .012, 0, .012, .12, "#333"); box(0, .108, CHUTE, .012, "#6b6b6b");
  const low = Math.max(cz - reach, bar);
  box(cx - bar / 4, cz + bar, bar / 2, 1, "#1f1f1f");
  box(cx - bar * 1.5, cz + bar, bar * 3, bar * 1.6, "#3a3a3a");
  box(cx - spread - bar / 2, cz, 2 * spread + bar, bar, "#1f1f1f");
  box(cx - spread - bar / 2, low, bar, cz + bar - low, "#1f1f1f");
  box(cx + spread - bar / 2, low, bar, cz + bar - low, "#1f1f1f");
}

function ending(e) {
  if (e.end === "delivered") return "Delivered";
  if (e.end === "wrong_square") return "Wrong square";
  return "Out of time";
}

// ---- the replay at the top ----

const reel = EPISODES.filter(e => e.policy === "grpo-g4" && e.start === "reference");
const canvas = $("machine");
let turn = 1, clock = 0, last = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;

function show() {
  const e = reel[turn], steps = e.states.length - 1, at = Math.min(clock / STEP_MS, steps), i = Math.floor(at);
  draw(canvas, i < steps ? between(e.states[i], e.states[i + 1], at - i) : e.states[steps]);
  $("sentence").textContent = e.task;
  $("count").textContent = `Step ${i} of ${LAST_STEP}`;
  $("outcome").textContent = i < steps ? "" : ending(e);
}
function tick(now) {
  if (!playing) return;
  clock += Math.max(0, Math.min(now - last, 100)); // the first frame can carry a time before run()
  last = now;
  if (clock > (reel[turn].states.length - 1) * STEP_MS + HOLD_MS) { turn = (turn + 1) % reel.length; clock = 0; }
  show();
  requestAnimationFrame(tick);
}
function run(on) {
  playing = on;
  $("play").textContent = on ? "Pause" : "Play";
  if (on) { last = performance.now(); requestAnimationFrame(tick); }
}
$("play").addEventListener("click", () => run(!playing));
if (!playing) clock = 3000;
const resized = new ResizeObserver(() => { show(); if (!opened) draw($("poster"), poster()); });

// ---- the episodes in Rerun ----

const VIEWER = "https://app.rerun.io/version/0.41.0/index.html?hide_welcome_screen&url=";
// app.rerun.io fetches the recording itself, so it needs an address on the Hub, or this server in a local preview
const FILES = /^(localhost|127\.0\.0\.1)$/.test(location.hostname)
  ? new URL("episodes/", location.href).href
  : "https://huggingface.co/spaces/aegean-ai/clawgrab-env/resolve/main/episodes/";
const choice = {policy: "grpo-g4", start: "reference", layout: "1"};
let opened = false;

const chosen = () => EPISODES.find(e => e.policy === choice.policy && e.start === choice.start && e.layout === +choice.layout);
const poster = () => chosen().states[Math.floor(chosen().states.length / 2)];

function options(id, entries) {
  for (const [value, text] of entries) {
    const label = document.createElement("label"), input = document.createElement("input"), span = document.createElement("span");
    Object.assign(input, {type: "radio", name: id, value, checked: choice[id] === value});
    input.addEventListener("change", () => { choice[id] = value; pick(); });
    span.textContent = text;
    label.append(input, span);
    $(id).append(label);
  }
}
function pick() {
  const e = chosen(), url = VIEWER + encodeURIComponent(`${FILES}${e.policy}-${e.start}-${e.layout}.rrd`);
  const steps = e.states.length - 1, trouble = [];
  for (const [n, one, many] of [[e.misses, "missed catch", "missed catches"], [e.slips, "slip", "slips"], [e.drops, "drop outside the chute", "drops outside the chute"]])
    if (n) trouble.push(`${n} ${n > 1 ? many : one}`);
  $("summary").textContent = `"${e.task}": ${ending(e).toLowerCase()} after ${steps} steps${trouble.length ? ", with " + trouble.join(" and ") : ""}.`;
  $("full").href = url;
  if (opened) $("viewer").firstElementChild.src = url; else draw($("poster"), poster());
}
$("open").addEventListener("click", () => {
  const frame = document.createElement("iframe");
  frame.title = "Rerun viewer for the selected episode";
  frame.allow = "fullscreen";
  opened = true;
  $("viewer").replaceChildren(frame);
  pick();
});
options("policy", Object.entries(NAMES));
options("start", Object.entries(STARTS));
options("layout", [0, 1, 2, 3, 4, 5].map(i => [String(i), String(i + 1)]));

// ---- the scores ----

const pct = v => v.toFixed(1) + "%";
const grid = [0, 25, 50, 75, 100].map(v => `<b style="left:${v}%"></b>`).join("") +
  `<b class="expert ref" style="left:${EXPERT.reference}%"></b><b class="expert ran" style="left:${EXPERT.random}%"></b>`;
const marks = (d, c) => `<u class="${c}" style="left:${d.low}%;width:${d.high - d.low}%"></u>` +
  d.seeds.map(v => `<s class="${c}" style="left:${v}%"></s>`).join("");
$("chart").innerHTML = `<div class="row axis"><div></div><div class="plot">
  <span class="top" style="left:${(EXPERT.reference + EXPERT.random) / 2}%">Scripted expert</span>
  ${[0, 25, 50].map(v => `<span style="left:${v}%">${v}%</span>`).join("")}
  <span style="left:${EXPERT.reference}%">${Math.round(EXPERT.reference)}</span><span style="left:${EXPERT.random}%">${Math.round(EXPERT.random)}</span><span style="left:100%">100</span>
  </div><div class="values"><span><i class="ref"></i>Mean</span><span><i class="ran"></i>Mean</span></div></div>` +
  SCORES.map((p, i) => `<div class="row"><div class="name"><a href="https://huggingface.co/aegean-ai/${p.model}">${p.name}</a><small>${p.how}</small></div>
  <div class="plot" data-i="${i}">${grid}${marks(p.reference, "ref")}${marks(p.random, "ran")}</div>
  <div class="values"><span>${pct(p.reference.mean)}</span><span>${pct(p.random.mean)}</span></div></div>`).join("");
const cells = d => `<td>${pct(d.mean)}</td><td>${d.low} to ${d.high}</td><td>${d.seeds.map(v => v.toFixed(1)).join(", ")}</td>`;
$("table").innerHTML = `<thead><tr><th>Policy</th>${["Above the chute", "Random start"].map(s => `<th>${s}</th><th>95% interval</th><th>Seeds 0 to 4</th>`).join("")}</tr></thead><tbody>` +
  SCORES.map(p => `<tr><td>${p.name}</td>${cells(p.reference)}${cells(p.random)}</tr>`).join("") +
  `<tr><td>Scripted expert</td><td>${pct(EXPERT.reference)}</td><td>66.4 to 74.2</td><td></td><td>${pct(EXPERT.random)}</td><td>77.4 to 84.2</td><td></td></tr></tbody>`;

const tip = document.createElement("div");
tip.id = "tip"; tip.hidden = true;
document.body.append(tip);
$("chart").addEventListener("pointermove", ev => {
  const plot = ev.target.closest("[data-i]");
  tip.hidden = !plot;
  if (!plot) return;
  const p = SCORES[plot.dataset.i];
  tip.innerHTML = [["Above the chute", p.reference], ["Random start", p.random]].map(([n, d]) =>
    `<p>${n}: <b>${pct(d.mean)}</b>, interval ${d.low} to ${d.high}</p>`).join("");
  tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.max(8, ev.clientY - tip.offsetHeight - 14) + "px";
});
$("chart").addEventListener("pointerleave", () => { tip.hidden = true; });

// ---- copy buttons ----

for (const button of document.querySelectorAll(".code button")) button.addEventListener("click", async () => {
  const code = button.nextElementSibling;
  try { await navigator.clipboard.writeText(code.textContent); button.textContent = "Copied"; }
  catch { getSelection().selectAllChildren(code); button.textContent = "Selected"; }
  setTimeout(() => { button.textContent = "Copy"; }, 1500);
});

resized.observe(canvas);
resized.observe($("viewer"));
pick();
run(playing);
}
