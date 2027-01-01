// The page: keeps the state and connects the controls with the view, the charts and the server.
import * as api from "./api.js";
import { curveData, jointChart, learningCurve } from "./charts.js";
import { Editor } from "./editor.js";
import { View } from "./view.js";

const $ = id => document.getElementById(id);
const COLORS = ["--series-1", "--series-2", "--series-3"].map(n => getComputedStyle(document.documentElement).getPropertyValue(n).trim());

const state = { robot: null, sceneSeed: 0, taskSeed: 0, start: [], goal: [], plans: [], time: 0, playing: false, charts: [] };
const view = new View($("view"), goal => { state.goal = goal; clearPlans(); });

// Name, unit, factor and digits of the numbers in the comparison.
const METRICS = [
  ["hand_distance", "hand path, m", 1, 2], ["joint_distance", "joint path, rad", 1, 1], ["acceleration_extrema", "acceleration extrema", 1, 0],
  ["rms_jerk", "RMS jerk, rad/s³", 1, 0], ["top_hand_speed", "top hand speed, m/s", 1, 2], ["speed_share", "top joint speed, % of limit", 100, 0],
  ["acceleration_share", "top acceleration, % of assumed limit", 100, 0], ["clearance", "clearance, mm", 1000, 0],
];

const editor = new Editor(view, {
  act, say, robot: () => state.robot,
  onSaved: async id => { await listScenes(); $("scene").value = `custom_${id}`; showSceneButtons(); },
  onDeleted: async () => { await listScenes(); showSceneButtons(); },
});

// Small helpers

function say(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}

/** Runs an action of a button: no double clicks, and errors are shown. */
async function act(button, action) {
  button.disabled = true;
  say("");
  try { await action(); } catch (error) { say(error.message, true); } finally { button.disabled = false; }
}

function options(select, items, label = x => x, value = x => x) {
  const before = select.value;
  select.replaceChildren(...items.map(item => new Option(label(item), value(item))));
  if (items.some(item => value(item) === before)) select.value = before;
}

function row(cells) {
  const tr = document.createElement("tr");
  for (const cell of cells) {
    const td = document.createElement("td");
    td.append(cell);
    tr.append(td);
  }
  return tr;
}

function button(text, action) {
  const b = document.createElement("button");
  b.textContent = text;
  b.onclick = () => act(b, action);
  return b;
}

// Robot, scene, task

let loading = 0;
async function chooseRobot() {
  const turn = ++loading, name = $("robot").value;
  say("Loading the robot…");
  const [about] = await Promise.all([api.robot(name), loadMethods(name)]);
  await view.load(name, about.reach);
  if (turn !== loading) return;            // another robot was chosen meanwhile
  state.robot = about;
  const note = state.robots.find(r => r.name === name).note;
  $("note").hidden = !note;
  $("note").textContent = note ?? "";
  $("joints").replaceChildren(...about.joints.map((joint, i) => {
    const label = document.createElement("label"), slider = document.createElement("input"), value = document.createElement("output");
    Object.assign(slider, { type: "range", min: about.lower[i], max: about.upper[i], step: 0.01, title: joint });
    slider.oninput = () => { state.start[i] = +slider.value; value.textContent = (+slider.value).toFixed(2); clearPlans(); };
    label.append(`J${i + 1}`, slider, value);
    return label;
  }));
  say("");
  await chooseScene();
}

async function loadMethods(name) {
  options($("method"), await api.methods(name), m => m.kind === "policy" ? `${m.name.toUpperCase()} (learned)` : m.name, m => m.name);
  $("go").disabled = !$("method").options.length;
}

const place = () => ({ robot: state.robot.name, scene: $("scene").value, scene_seed: state.sceneSeed });

const ownScene = () => state.own.find(s => `custom_${s.id}` === $("scene").value);

async function listScenes() {
  const [builtIn, own] = await Promise.all([api.scenes(), api.ownScenes()]);
  state.own = own;
  options($("scene"), [...builtIn.map(s => [s, s]), ...own.map(s => [`custom_${s.id}`, `★ ${s.name}`])], s => s[1], s => s[0]);
}

function showSceneButtons() {
  $("reroll").hidden = $("scene").value !== "random";
  $("edit").hidden = !ownScene();
}

async function chooseScene() {
  showSceneButtons();
  const { robot, scene, scene_seed } = place(), own = ownScene();
  if (own) await view.setItems(own.items, await editor.loadCatalogue());
  else view.setBoxes(await api.boxes(robot, scene, scene_seed));
  await newTask();
}

async function newTask() {
  const task = await api.randomTask({ ...place(), seed: state.taskSeed });
  Object.assign(state, task);
  view.setGoal(task.goal);
  [...$("joints").children].forEach((label, i) => {
    label.querySelector("input").value = task.start[i];
    label.querySelector("output").textContent = task.start[i].toFixed(2);
  });
  clearPlans();
}

// Plans and playback

function clearPlans() {
  state.plans = [];
  state.playing = false;
  showPlans();
}

function showPlans() {
  const plans = state.plans;
  view.show(plans.length ? plans.map(p => ({ color: p.color, handPath: p.hand_path })) : [{}]);
  $("empty").hidden = plans.length > 0;
  $("plans").tBodies[0].replaceChildren(...plans.map(plan => {
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = plan.color;
    const result = document.createElement("span"), bad = plan.outcome !== "reached" || plan.verdict !== "ok";
    result.textContent = plan.outcome !== "reached" ? plan.outcome : bad ? `refused, ${plan.verdict}` : "✓ reached";
    result.classList.toggle("bad", bad);
    return row([swatch, plan.method, result, plan.duration?.toFixed(2) ?? "–", plan.planning_seconds.toFixed(3),
      button("Hide", () => { state.plans = state.plans.filter(p => p !== plan); showPlans(); })]);
  }));
  const head = row(["", ...plans.map(p => p.method)]);
  $("metrics").replaceChildren(...plans.length ? [head, ...METRICS.map(([key, name, factor, digits]) =>
    row([name, ...plans.map(p => (factor * p.metrics[key]).toFixed(digits))]))] : []);
  state.end = Math.max(0, ...plans.map(p => p.duration));
  $("time").max = state.end || 1;
  drawCharts();
  setTime(0);
}

function drawCharts() {
  state.charts.forEach(chart => chart.destroy());
  state.charts = [];
  const key = $("quantity").value, plans = state.plans, { joints, lower, upper, max_speed, max_acceleration } = state.robot;
  $("legend").replaceChildren(...plans.map(plan => {
    const item = document.createElement("span"), swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = plan.color;
    item.append(swatch, ` ${plan.method}`);
    return item;
  }));
  $("joint-charts").replaceChildren();
  if (!plans.length || $("charts-plan").hidden) return;
  joints.forEach((joint, i) => {
    const parent = document.createElement("div");
    $("joint-charts").append(parent);
    const limits = { q: [lower[i], upper[i]], qd: [-max_speed[i], max_speed[i]], qdd: [-max_acceleration[i], max_acceleration[i]], jerk: [] }[key];
    const lines = plans.map(p => ({ label: p.method, color: p.color, t: p.trajectory.t, y: key === "jerk" ? jerk(p.trajectory, i) : p.trajectory[key].map(r => r[i]) }));
    state.charts.push(jointChart(parent, `J${i + 1}  ${joint}`, lines, limits, "joints"));
  });
}

/** Change of the acceleration of one joint. */
const jerk = ({ t, qdd }, i) => t.map((_, k) => k ? (qdd[k][i] - qdd[k - 1][i]) / (t[k] - t[k - 1]) : 0);

function anglesAt({ t, q }, time) {
  if (time >= t.at(-1)) return q.at(-1);
  const i = Math.max(0, t.findIndex(x => x > time) - 1), share = (time - t[i]) / (t[i + 1] - t[i]);
  return q[i].map((a, j) => a + share * (q[i + 1][j] - a));
}

function setTime(time) {
  state.time = time;
  $("time").value = time;
  $("clock").textContent = `${time.toFixed(2)} s`;
  $("play").textContent = state.playing ? "Pause" : "Play";
  if (!state.plans.length) view.pose(0, state.robot.joints, state.start);
  state.plans.forEach((plan, i) => view.pose(i, state.robot.joints, anglesAt(plan.trajectory, time)));
  state.charts.forEach(chart => { chart.playhead = time; chart.redraw(false); });
}

async function makePlan() {
  const plan = await api.plan({ ...place(), method: $("method").value, start: state.start, goal: state.goal });
  if (!plan.trajectory) return say(`${plan.method}: no path found in ${plan.planning_seconds.toFixed(1)} s`, true);
  const rest = state.plans.filter(p => p.method !== plan.method).slice(-2);
  plan.color = COLORS.find(c => !rest.some(p => p.color === c));   // a plan keeps its colour while it is shown
  state.plans = [...rest, plan];
  showPlans();
  state.playing = true;
}

// Learning

let stopWatching = () => {}, curve = null;

async function listRuns() {
  const runs = await api.runs();
  $("runs").tBodies[0].replaceChildren(...runs.map(run => {
    const actions = document.createElement("span");
    actions.append(button("Show", () => showRun(run)));
    if (["queued", "running"].includes(run.status)) actions.append(" ", button("Stop", async () => { await api.cancel(run.id); await listRuns(); }));
    const line = row([run.id, run.robot, run.algorithm, run.status, actions]);
    line.title = run.error ?? "";
    return line;
  }));
}

/** The robot of the page does one random task with the newest checkpoint. */
let trying = false;
async function tryCheckpoint(run) {
  if (trying || state.playing || !$("watch").checked || $("learn").hidden || run.robot !== state.robot.name) return;
  trying = true;
  try {
    const seed = Math.floor(Math.random() * 1e6);
    const shown = await api.preview(run.id, { scene: "random", scene_seed: seed, seed });
    if ($("learn").hidden) return;
    view.setBoxes(shown.boxes);
    view.setGoal(shown.goal);
    state.plans = [{ ...shown, method: run.algorithm, duration: shown.trajectory.t.at(-1), color: COLORS[0], preview: true }];
    view.show([{ color: COLORS[0], handPath: shown.hand_path }]);
    state.end = state.plans[0].duration;
    $("time").max = state.end;
    state.playing = true;
    setTime(0);
    $("level").dataset.try = `this try: ${shown.outcome}`;
  } catch (error) { if (!/no checkpoint/.test(error.message)) say(error.message, true); } finally { trying = false; }
}

function showRun(run) {
  stopWatching();
  curve?.destroy();
  curve = null;
  const rows = [];
  $("run-title").textContent = `Run ${run.id}: ${run.robot}, ${run.algorithm}`;
  $("level").textContent = "";
  stopWatching = api.watch(run.id, message => {
    if (message.run) {
      $("run-title").textContent = `Run ${run.id}: ${run.robot}, ${run.algorithm}, ${message.run.status}`;
      listRuns().catch(error => say(error.message, true));
      if (message.run.status === "done" && run.robot === state.robot.name) loadMethods(run.robot);
      if (message.run.error) say(message.run.error.split("\n").at(-1), true);
    }
    if (message.progress) {
      rows.push(...message.progress);
      tryCheckpoint(run);
      if (curve) curve.setData(curveData(rows)); else curve = learningCurve($("curve"), rows);
      $("level").textContent = `up to ${rows.at(-1).level} boxes, ${(rows.at(-1).steps / 1e6).toFixed(1)} million steps` + ($("level").dataset.try ? `, ${$("level").dataset.try}` : "");
    }
  });
}

function openTab(name, scene) {
  const before = document.querySelector("[role=tab][aria-selected=true]").dataset.tab;
  if (before === "build" && !editor.mayLeave()) return;
  for (const tab of document.querySelectorAll("[role=tab]")) tab.setAttribute("aria-selected", tab.dataset.tab === name);
  for (const part of ["plan", "learn", "build"]) $(part).hidden = $(`charts-${part}`).hidden = part !== name;
  document.querySelector("main").classList.toggle("building", name === "build");
  if (before === "build") editor.close();
  if (name === "build") {
    clearPlans();
    act($("fresh"), () => editor.open(scene));
  } else if (name === "plan") {
    if (before === "build" || state.plans.some(p => p.preview)) act($("task"), chooseScene); else { drawCharts(); setTime(state.time); }
  } else act($("train"), listRuns);
}

// Start

// Another robot or scene belongs to planning, so the editor is left first.
function choose(select, action) {
  if (!$("build").hidden) {
    if (!editor.mayLeave()) { select.value = select.dataset.last ?? select.value; return; }
    editor.changed = false;
    openTab("plan");
  }
  select.dataset.last = select.value;
  act(select, action);
}
$("robot").onchange = () => choose($("robot"), chooseRobot);
$("scene").onchange = () => choose($("scene"), chooseScene);
$("edit").onclick = () => openTab("build", ownScene());
$("reroll").onclick = () => act($("reroll"), () => { state.sceneSeed++; return chooseScene(); });
$("task").onclick = () => act($("task"), () => { state.taskSeed++; return newTask(); });
$("go").onclick = () => act($("go"), makePlan);
$("quantity").onchange = () => { drawCharts(); setTime(state.time); };
$("play").onclick = () => { state.playing = !state.playing && state.plans.length > 0; setTime(state.time >= state.end ? 0 : state.time); };
$("time").oninput = () => { state.playing = false; setTime(Math.min(+$("time").value, state.end)); };
$("train").onclick = () => act($("train"), async () => {
  const run = await api.train({ robot: $("robot").value, algorithm: $("algorithm").value, minutes: +$("minutes").value });
  await listRuns();
  showRun(run);
});
for (const tab of document.querySelectorAll("[role=tab]")) tab.onclick = () => openTab(tab.dataset.tab);

let before = performance.now();
function frame(now) {
  const passed = (now - before) / 1000;
  before = now;
  if (state.playing) {
    if (state.time + passed >= state.end) state.playing = false;
    setTime(Math.min(state.time + passed, state.end));
  }
  view.render();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

await act($("go"), async () => {
  const [robots] = await Promise.all([api.robots(), listScenes()]);
  state.robots = robots;
  options($("robot"), robots, r => r.model, r => r.name);
  options($("algorithm"), ["ppo", "sac", "td3", "tqc"], a => a.toUpperCase());
  await chooseRobot();
});
$("go").disabled = !$("method").options.length;
