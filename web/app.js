// The page: keeps the state and connects the controls with the view, the charts and the server.
import * as api from "./api.js";
import { curveData, jointChart, learningCurve } from "./charts.js";
import { View } from "./view.js";

const $ = id => document.getElementById(id);
const COLORS = ["--series-1", "--series-2", "--series-3"].map(n => getComputedStyle(document.documentElement).getPropertyValue(n).trim());

const state = { robot: null, sceneSeed: 0, taskSeed: 0, start: [], goal: [], plans: [], time: 0, playing: false, charts: [] };
const view = new View($("view"), goal => { state.goal = goal; clearPlans(); });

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

async function chooseScene() {
  $("reroll").hidden = $("scene").value !== "random";
  const { robot, scene, scene_seed } = place();
  view.setBoxes(await api.boxes(robot, scene, scene_seed));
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
    return row([swatch, plan.method, plan.outcome.replace("_", " "), plan.duration?.toFixed(2) ?? "–", plan.planning_seconds.toFixed(3),
      button("Hide", () => { state.plans = state.plans.filter(p => p !== plan); showPlans(); })]);
  }));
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
    const limits = { q: [lower[i], upper[i]], qd: [-max_speed[i], max_speed[i]], qdd: [-max_acceleration[i], max_acceleration[i]] }[key];
    const lines = plans.map(p => ({ label: p.method, color: p.color, t: p.trajectory.t, y: p.trajectory[key].map(r => r[i]) }));
    state.charts.push(jointChart(parent, `J${i + 1}  ${joint}`, lines, limits, "joints"));
  });
}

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
      if (curve) curve.setData(curveData(rows)); else curve = learningCurve($("curve"), rows);
      $("level").textContent = `up to ${rows.at(-1).level} boxes, ${(rows.at(-1).steps / 1e6).toFixed(1)} million steps`;
    }
  });
}

function openTab(name) {
  for (const tab of document.querySelectorAll("[role=tab]")) tab.setAttribute("aria-selected", tab.dataset.tab === name);
  for (const part of ["plan", "learn"]) $(part).hidden = $(`charts-${part}`).hidden = part !== name;
  if (name === "plan") { drawCharts(); setTime(state.time); } else act($("train"), listRuns);
}

// Start

$("robot").onchange = () => act($("robot"), chooseRobot);
$("scene").onchange = () => act($("scene"), chooseScene);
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
  const [robots, scenes] = await Promise.all([api.robots(), api.scenes()]);
  state.robots = robots;
  options($("robot"), robots, r => r.model, r => r.name);
  options($("scene"), scenes);
  options($("algorithm"), ["ppo", "sac", "td3", "tqc"], a => a.toUpperCase());
  await chooseRobot();
});
$("go").disabled = !$("method").options.length;
