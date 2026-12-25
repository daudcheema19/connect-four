"use strict";
/* Page logic. The agent itself lives in worker.js. */
const $ = s => document.querySelector(s);
const board = $("#board"), statusEl = $("#status");
const cols = [], cells = [];
let models = [], moves = [], youFirst = true, job = 0, busy = false, broken = false, estimates = [];

// ---- rules, small version for drawing (c4.js has the one the agent uses)
function layout() {
  const h = Array(7).fill(0), g = Array(42).fill(0);
  let last = -1;
  moves.forEach((c, i) => { last = h[c]++ * 7 + c; g[last] = i % 2 + 1; });
  return { h, g, last };
}
function winLine({ g, last }) {
  if (last < 0) return [];
  const r0 = last / 7 | 0, c0 = last % 7;
  for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
    const line = [last];
    for (const s of [1, -1])
      for (let r = r0 + s * dr, c = c0 + s * dc; r >= 0 && r < 6 && c >= 0 && c < 7 && g[r * 7 + c] === g[last];
           r += s * dr, c += s * dc) line.push(r * 7 + c);
    if (line.length >= 4) return line;
  }
  return [];
}
const yourTurn = () => (moves.length % 2 === 0) === youFirst;
const chosen = name => document.querySelector(`input[name=${name}]:checked`).value;
const pct = x => (x > 0 && x < .01 ? "<1" : x < 1 && x > .99 ? ">99" : Math.round(100 * x)) + "%";

// ---- drawing
for (let c = 0; c < 7; c++) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "col";
  b.addEventListener("click", () => human(c));
  for (let r = 0; r < 6; r++) {
    const s = document.createElement("span");
    s.className = "cell";
    b.append(s);
    cells[r * 7 + c] = s;
  }
  board.append(b);
  cols.push(b);
}
board.addEventListener("keydown", e => {
  const i = cols.indexOf(document.activeElement);
  const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
  if (d && i >= 0) { cols[(i + d + 7) % 7].focus(); e.preventDefault(); }
});

function draw(animate) {
  const pos = layout(), line = winLine(pos), over = line.length > 0 || moves.length === 42;
  const names = ["empty", "you", "agent"];
  pos.g.forEach((p, i) => {
    const who = p === 0 ? 0 : (p === 1) === youFirst ? 1 : 2;
    const drop = animate && i === pos.last;
    cells[i].className = "cell" + (who ? " " + names[who] : "") + (i === pos.last ? " last" : "") +
      (line.includes(i) ? " win" : "") + (drop ? " drop" : "");
    if (drop) cells[i].style.setProperty("--fall", 6 - (i / 7 | 0));
  });
  cols.forEach((b, c) => {
    // aria-disabled, not disabled, while the agent thinks: disabling would drop keyboard focus
    b.disabled = over || pos.h[c] === 6;
    b.setAttribute("aria-disabled", String(b.disabled || busy || !yourTurn()));
    const stack = [];
    for (let r = 0; r < pos.h[c]; r++) stack.push((pos.g[r * 7 + c] === 1) === youFirst ? "you" : "agent");
    b.setAttribute("aria-label", `Column ${c + 1}, ` + (stack.length ? "from the bottom: " + stack.join(", ") : "empty"));
  });
  $("#undo").disabled = broken || !moves.some((_, i) => (i % 2 === 0) === youFirst);
  if (broken) return over;
  if (line.length) say(yourTurn() ? "The agent wins." : "You win.");
  else if (over) say("Draw.");
  else say(yourTurn() ? "Your turn." : "The agent is thinking…");
  return over;
}
function say(t) { if (statusEl.textContent !== t) statusEl.textContent = t; }

const bars = [];
for (let c = 0; c < 7; c++) {
  const d = document.createElement("div");
  d.className = "bar";
  d.innerHTML = `<b>–</b><div class="track"><i style="height:0"></i></div><em>${c + 1}</em>`;
  $("#bars").append(d);
  bars.push(d);
}
function clearMind() {
  bars.forEach(d => { d.className = "bar"; d.firstChild.textContent = "–"; d.querySelector("i").style.height = 0; });
  $("#mind-title").textContent = "What it is thinking";
  $("#detail").textContent = "Its numbers appear once it has moved.";
  $("#win").textContent = "–";
  $("#bars").setAttribute("aria-label", "No search yet");
}
/** r is from the view of the player to move at ply `ply`. */
function showMind(r, ply, forAgent) {
  const top = r.best;
  bars.forEach((d, c) => {
    d.className = "bar" + (c === top ? " best" : "");
    d.firstChild.textContent = pct(r.share[c]);
    d.querySelector("i").style.height = 100 * r.share[c] + "%";
  });
  $("#bars").setAttribute("aria-label", r.share.map((s, c) => `column ${c + 1} ${pct(s)}`).join(", "));
  $("#mind-title").textContent = forAgent ? `Move ${ply + 1}: what it is thinking` : `Move ${ply + 1}: what it would do in your place`;
  const looked = r.sims ? `${r.sims} positions searched` : "No search, only the network's first instinct";
  $("#detail").textContent = `Favours column ${top + 1}. ${looked}` + (r.done ? `, ${r.ms < 1000 ? Math.round(r.ms) + " ms" : (r.ms / 1000).toFixed(1) + " s"}.` : "…");
  const v = (forAgent ? r.value : -r.value) / 2 + .5;
  $("#win").textContent = pct(Math.min(1, Math.max(0, v)));
  if (r.done) { estimates[ply] = v; drawHistory(); }
}
function drawHistory() {
  const X = p => 42 + 268 * p / 41, Y = v => 8 + 78 * (1 - Math.min(1, Math.max(0, v)));
  const pts = [];
  estimates.forEach((v, p) => pts.push([X(p), Y(v), p, v]));
  $("#history").innerHTML =
    [0, .5, 1].map(v => `<line class="grid" x1="42" x2="310" y1="${Y(v)}" y2="${Y(v)}"/><text x="36" y="${Y(v) + 4}" text-anchor="end">${100 * v}%</text>`).join("") +
    `<text x="42" y="104">move 1</text><text x="310" y="104" text-anchor="end">42</text>` +
    `<path d="${pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join("")}"/>` +
    pts.map(p => `<circle cx="${p[0]}" cy="${p[1]}" r="4"/>`).join("") +
    pts.map(p => `<circle class="hit" cx="${p[0]}" cy="${p[1]}" r="11"><title>Move ${p[2] + 1}: ${pct(p[3])}</title></circle>`).join("");
  $("#history").setAttribute("aria-label", pts.length ? "Agent's win estimate: " + pts.map(p => `move ${p[2] + 1} ${pct(p[3])}`).join(", ") : "Win estimate over the game");
}

// ---- the agent
const worker = new Worker("worker.js");
worker.onerror = () => fail("The agent failed to start in this browser.");
function fail(t) { broken = true; busy = false; draw(); say(t); }
let started = 0, asked = null;
function ask(forAgent) {
  asked = { forAgent, ply: moves.length };
  busy = forAgent;
  started = performance.now();
  worker.postMessage({ id: ++job, model: models[+chosen("model")], moves, sims: +chosen("sims") });
}
function cancel() { busy = false; worker.postMessage({ id: ++job }); }
worker.onmessage = ({ data: r }) => {
  if (r.id !== job) return;
  if (r.error) return fail("Could not run the agent: " + r.error);
  showMind(r, asked.ply, asked.forAgent);
  if (!r.done || !asked.forAgent) return;
  const id = job;
  setTimeout(() => {                  // a short beat, so an instant reply is still readable
    if (id !== job) return;
    busy = false;
    moves.push(r.best);
    next();
  }, Math.max(0, 450 - (performance.now() - started)));
};
function next() {
  const over = draw(true);
  if (over || broken) return;
  if (!yourTurn()) ask(true);
  else if ($("#hints").checked) ask(false);
}
function human(c) {
  if (busy || broken || !models.length || !yourTurn() || layout().h[c] === 6 || winLine(layout()).length) return;
  cancel();                           // stop any analysis of this turn
  moves.push(c);
  next();
}
function newGame() {
  cancel();
  moves = []; estimates = [];
  youFirst = chosen("first") === "you";
  clearMind(); drawHistory();
  next();
}
$("#new").addEventListener("click", newGame);
$("#starts").addEventListener("change", newGame);
$("#models").addEventListener("change", newGame);
$("#sims").addEventListener("change", () => { if (busy || $("#hints").checked) { cancel(); next(); } });
$("#hints").addEventListener("change", () => { if (yourTurn() && models.length) { cancel(); next(); } });
$("#undo").addEventListener("click", () => {
  cancel();
  do moves.pop(); while (!yourTurn());
  estimates.length = Math.min(estimates.length, moves.length);
  clearMind(); drawHistory();
  next();
});

drawHistory();
draw();
say("Loading the agent…");
fetch("models/models.json").then(r => r.json()).then(list => {
  models = list;
  $("#models .chips").innerHTML = list.map((m, i) =>
    `<label><input type="radio" name="model" value="${i}"${i === list.length - 1 ? " checked" : ""}><span>${m.label}<small>${m.games ? m.games.toLocaleString("en") + " games" : "no games"}</small></span></label>`).join("");
  newGame();
}).catch(() => fail("Could not load the agent. This page must be served over http, not opened as a file."));
