"use strict";

const $ = (selector) => document.querySelector(selector);
const state = {
  me: null, status: null, people: [], versions: {}, shared: [], faces: [], facesAvailable: false,
  groups: null, created: [], groupsError: "", number: "", draft: null, editing: null, log: "activity", settings: null,
};

// Basics ----------------------------------------------------------------------------------------

// A request that hangs (the phone woke up, Tailscale reconnected) gives up instead of freezing the screen.
const GET_TIMEOUT_MS = 20000;
const CHANGE_TIMEOUT_MS = 45000;
const SLOW_TIMEOUT_MS = { "/api/restart": 180000, "/api/hats/link": 20000, "/api/hats/card": 20000, "/api/hats/clear": 20000 };

async function send(path, options, timeout) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    return await fetch(path, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

async function api(path, { method = "GET", body } = {}) {
  const options = { method, headers: {} };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const timeout = SLOW_TIMEOUT_MS[path] || (method === "GET" ? GET_TIMEOUT_MS : CHANGE_TIMEOUT_MS);
  let response;
  try {
    response = await send(path, options, timeout);
    // Tailscale can drop the login for a moment while it reconnects; a look is asked again once.
    if (response.status === 403 && method === "GET") {
      await new Promise((resolve) => setTimeout(resolve, 1500));
      response = await send(path, options, timeout);
    }
  } catch (error) {
    const timedOut = error.name === "AbortError";
    report(timedOut ? "timeout" : "offline", `${method} ${path.split("?")[0]}`);
    throw new Error(timedOut ? "Reachy didn't answer in time. Try again." : "Can't reach Reachy. Is Tailscale on?");
  }
  if (response.status === 403) throw new Error("Tailscale didn't say who you are. Try again in a moment.");
  if (response.status >= 500) report("failed", `${method} ${path.split("?")[0]} ${response.status}`);
  let payload = {};
  try {
    payload = await response.json();
  } catch (error) {
    payload = {};
  }
  if (!response.ok) throw new Error(payload.error || `Something went wrong (${response.status}).`);
  return payload;
}

// What goes wrong here is written to the admin log on the Mac mini, a few times per visit at most.
const reported = new Set();

function report(kind, message) {
  const key = `${kind} ${message}`;
  if (reported.has(key) || reported.size >= 15) return;
  reported.add(key);
  fetch("/api/client-log", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind, message: String(message).slice(0, 300), screen: location.hash.slice(1) || "home" }),
    keepalive: true,
  }).catch(() => {});
}

window.addEventListener("error", (event) => report("error", `${event.message} at ${(event.filename || "").split("/").pop()}:${event.lineno}`));
window.addEventListener("unhandledrejection", (event) => report("error", (event.reason && (event.reason.stack || event.reason.message)) || String(event.reason)));

function icon(name, className = "icon") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", className);
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("aria") || key.startsWith("data-") || key === "role") node.setAttribute(key.replace(/^aria([A-Z])/, (_, c) => `aria-${c.toLowerCase()}`), value);
    else node[key] = value;
  }
  for (const child of [].concat(children)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(child));
  }
  return node;
}

function toast(message, tone = "good") {
  const box = $("#toast");
  box.replaceChildren(icon(tone === "bad" ? "alert" : "check"), el("span", {}, message));
  box.dataset.tone = tone;
  clearTimeout(toast.timer);
  // A popover sits in the top layer, so the message shows above an open sheet too; reopening keeps it on top.
  if (box.showPopover) {
    if (box.matches(":popover-open")) box.hidePopover();
    box.showPopover();
    toast.timer = setTimeout(() => box.hidePopover(), tone === "bad" ? 5000 : 3000);
  } else {
    box.hidden = false;
    toast.timer = setTimeout(() => (box.hidden = true), tone === "bad" ? 5000 : 3000);
  }
}

async function run(button, action) {
  if (button) button.disabled = true;
  try {
    return await action();
  } catch (error) {
    toast(error.message, "bad");
    return undefined;
  } finally {
    if (button) button.disabled = false;
  }
}

function ask({ title, body = "", yes = "OK", danger = false }) {
  const dialog = $("#ask");
  $("#ask-title").textContent = title;
  $("#ask-body").textContent = body;
  $("#ask-body").hidden = !body;
  const button = $("#ask-yes");
  button.textContent = yes;
  button.className = danger ? "pill danger-fill" : "pill sun";
  dialog.returnValue = "";
  dialog.showModal();
  return new Promise((resolve) => dialog.addEventListener("close", () => resolve(dialog.returnValue === "yes"), { once: true }));
}

function firstName(text) {
  return String(text || "").trim().split(/\s+/)[0] || "";
}

function hue(text) {
  let total = 0;
  for (const char of String(text)) total = (total * 31 + char.codePointAt(0)) % 360;
  return total;
}

function when(value) {
  const then = typeof value === "number" ? value * 1000 : Date.parse(value);
  return Number.isFinite(then) ? new Date(then) : null;
}

function ago(value) {
  const then = when(value);
  if (!then) return "";
  const minutes = Math.round((Date.now() - then) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return then.toLocaleDateString(undefined, { day: "numeric", month: "short" });
}

function clock(value) {
  const then = when(value);
  return then ? then.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" }) : "";
}

function digits(text) {
  return String(text || "").replace(/\D/g, "");
}

function setFill(slider) {
  const fill = ((slider.value - slider.min) / (slider.max - slider.min)) * 100;
  slider.style.setProperty("--fill", `${fill}%`);
}

// Tabs ------------------------------------------------------------------------------------------

const views = { home: loadHome, games: loadGames, stories: loadGames, people: loadPeople, devices: openDevices, camera: openCamera, gallery: loadGallery, activity: loadActivity, settings: loadSettings };
const titles = { games: "Games", stories: "Stories", people: "People", devices: "Devices", camera: "Camera", gallery: "Gallery", activity: "Activity", settings: "Settings" };
let currentTab = "";

function showTab() {
  // The home-screen shortcut opens #missed and a wake-word notification opens #wake: each acts once, on Home.
  const asked = location.hash.slice(1);
  if (asked === "missed" || asked === "wake") history.replaceState(null, "", "#home");
  const tab = views[location.hash.slice(1)] ? location.hash.slice(1) : "home";
  currentTab = tab;
  for (const view of document.querySelectorAll(".view")) view.hidden = view.id !== `view-${tab}`;
  // The camera opens from Devices: that tab stays lit and a back arrow returns there.
  const lit = tab === "camera" ? "devices" : tab;
  for (const link of document.querySelectorAll(".tabs a")) {
    if (link.dataset.tab === lit) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  // People lives in Settings: the gear stays lit and a back arrow returns there.
  if (tab === "settings" || tab === "people") $(".gear").setAttribute("aria-current", "page");
  else $(".gear").removeAttribute("aria-current");
  const back = { people: ["#settings", "Back to Settings"], camera: ["#devices", "Back to Devices"] }[tab];
  $("#back").hidden = !back;
  if (back) {
    $("#back").setAttribute("href", back[0]);
    $("#back").setAttribute("aria-label", back[1]);
  }
  showTitle();
  if (tab !== "camera") {
    closeBeReachy();
    stopIntercom();
    closeCamera();
  }
  if ($("#person-sheet").open) $("#person-sheet").close();
  if ($("#viewer").open) $("#viewer").close();
  for (const sheet of document.querySelectorAll("#costs-sheet, #personality-sheet, #hats-sheet, #memory-sheet, #wake-sheet")) if (sheet.open) sheet.close();
  $("#save-bar").hidden = true;
  window.scrollTo(0, 0);
  views[tab]();
  if (asked === "missed") markMissed(null);
  if (asked === "wake") openWake();
}

function showTitle() {
  const name = state.me && firstName(state.me.name);
  $("#title").textContent = currentTab === "home" ? (name ? `Hi, ${name}` : "Reachy") : titles[currentTab];
}

// Privacy ---------------------------------------------------------------------------------------

function showPrivacy(on) {
  const button = $("#privacy");
  button.setAttribute("aria-pressed", String(on));
  button.querySelector("use").setAttribute("href", on ? "#i-eye-off" : "#i-eye");
  button.querySelector("span").textContent = on ? "Privacy on" : "Privacy";
}

async function setPrivacy(on, button) {
  const yes = await ask(on
    ? { title: "Turn privacy on?", body: "His mic and camera switch off and he goes to sleep. Only this app turns them back on.", yes: "Turn on" }
    : { title: "Turn privacy off?", body: "His mic and camera come back on.", yes: "Turn off" });
  if (!yes) return;
  await run(button, async () => {
    const status = await api("/api/privacy", { method: "POST", body: { on } });
    showPrivacy(status.privacy.on);
    toast(on ? "Privacy on. Mic and camera are off." : "Privacy off.");
    if (currentTab === "home") loadHome();
    if (currentTab === "camera") openCamera();
  });
}

$("#privacy").addEventListener("click", (event) =>
  setPrivacy($("#privacy").getAttribute("aria-pressed") !== "true", event.currentTarget)
);

// Home ------------------------------------------------------------------------------------------

function reachyState(status) {
  const app = status.app;
  if (!app.running) return app.restarting ? "restarting" : "off";
  if (status.privacy.on) return "private";
  if (app.sleeping) return app.quiet_hours ? "quiet" : "asleep";
  return "awake";
}

const MOODS = {
  awake: { title: "Awake", detail: () => "He's listening.", action: ["Put to sleep", "moon", () => control("/api/sleep")] },
  asleep: { title: "Napping", detail: () => "He wakes up when he hears his name.", action: ["Wake up", "sun", () => control("/api/wake")] },
  quiet: { title: "Quiet hours", detail: () => "He won't listen or take calls until quiet hours end." },
  private: {
    title: "Privacy on",
    detail: (s) => `His mic and camera have been off since ${clock(s.privacy.since) || "earlier"}.`,
    action: ["Turn privacy off", "eye", (button) => setPrivacy(false, button)],
  },
  off: {
    title: "Not running",
    detail: (s) => (s.can_restart ? "Restart him to bring him back." : "Start Reachy on the Mac mini."),
    action: ["Restart Reachy", "power", (button) => restart(button)],
  },
  restarting: { title: "Restarting", detail: () => "Back in about a minute." },
};

async function control(path) {
  await api(path, { method: "POST" });
  await loadHome();
}

function renderHome(status) {
  const mood = reachyState(status);
  const copy = MOODS[mood];
  $("#stage").dataset.state = mood;
  $("#mood").textContent = copy.title;
  $("#mood-detail").textContent = copy.detail(status);
  const button = $("#stage-action");
  const action = mood === "off" && !status.can_restart ? null : copy.action;
  button.hidden = !action;
  if (action) {
    button.replaceChildren(icon(action[1]), action[0]);
    button.onclick = () => run(button, () => action[2](button));
  }

  const volume = status.volume;
  $("#volume-row").hidden = typeof volume !== "number";
  const slider = $("#volume");
  if (typeof volume === "number" && document.activeElement !== slider) {
    slider.value = volume;
    $("#volume-value").textContent = volume;
    setFill(slider);
  }

  renderNowPlaying($("#now-playing"), status);
  $("#health").replaceChildren(...healthCells(status));
  $("#restart").hidden = !status.can_restart || mood === "off";
}

function healthCells(status) {
  const cell = (iconName, label, value, good) =>
    el("div", { className: `cell ${good === true ? "good" : good === false ? "bad" : ""}` }, [icon(iconName), el("b", {}, label), el("span", {}, value)]);
  const whatsapp = status.whatsapp;
  const calls = status.calls;
  const display = status.display;
  let screen = "Not seen yet";
  if (display.last_check_in) screen = display.recent ? "Checked in" : `Last seen ${ago(display.last_check_in)}`;
  const volts = display.battery_v;
  if (typeof volts === "number" && display.recent) {
    screen = volts >= 4.3 ? "Charging" : `Battery ${Math.max(0, Math.min(100, Math.round(((volts - 3.4) / 0.75) * 100)))}%`;
  }
  return [
    cell("chat", "WhatsApp", whatsapp.ok === null ? "Not set up" : whatsapp.ok ? "Linked" : "Not linked", whatsapp.ok),
    cell("phone", "Calls", calls.ok === null ? "Not set up" : calls.ok ? "Ready" : "Not connected", calls.ok),
    cell("screen", "E-ink screen", screen, display.last_check_in ? Boolean(display.recent) : null),
    cell("drive", "Storage", `${Math.round(status.disk_free_gb)} GB free`, status.disk_free_gb > 5),
  ];
}

let homeLoading = null;

async function loadHome() {
  // One look at a time: the 8-second refresh never stacks up behind a slow answer, and a change waits for it.
  if (homeLoading) return homeLoading.then(() => (homeLoading ? homeLoading : loadHome()));
  homeLoading = showHome().finally(() => { homeLoading = null; });
  return homeLoading;
}

async function showHome() {
  loadWake();
  const status = await run(null, () => api("/api/status"));
  if (!status) return;
  state.status = status;
  showPrivacy(status.privacy.on);
  if (currentTab === "home") renderHome(status);
  showPushState();
}

let volumeTimer = null;
$("#volume").addEventListener("input", (event) => {
  const slider = event.target;
  $("#volume-value").textContent = slider.value;
  setFill(slider);
  clearTimeout(volumeTimer);
  volumeTimer = setTimeout(() => run(null, () => api("/api/volume", { method: "POST", body: { level: Number(slider.value) } })), 250);
});

async function restart(button) {
  const yes = await ask({ title: "Restart Reachy?", body: "Whatever he's doing stops. He's back in about a minute.", yes: "Restart" });
  if (!yes) return;
  await run(button, async () => {
    await api("/api/restart", { method: "POST" });
    toast("Restarting Reachy.");
    setTimeout(loadHome, 1500);
  });
}

$("#restart").addEventListener("click", (event) => restart(event.currentTarget));

setInterval(() => {
  if (document.hidden) return;
  if (currentTab === "home") loadHome();
  if (isGamesTab()) loadGames();
  if (currentTab === "devices") loadDevices();
}, 8000);

// Devices ---------------------------------------------------------------------------------------
// The camera link, routines (run and edit), lights by group (a switch for the group, each light inside), the TV
// and Spotify. Every change goes through the tools Reachy uses by voice, so a game on holds lights and music here too.

const LIGHT_COLORS = [
  ["Red", "red", "#e5484d"], ["Orange", "orange", "#f76b15"], ["Yellow", "yellow", "#ffc53d"],
  ["Green", "green", "#30a46c"], ["Cyan", "cyan", "#05a2c2"], ["Blue", "blue", "#3e63dd"],
  ["Purple", "purple", "#8e4ec6"], ["Pink", "pink", "#d6409f"], ["White", "white", "#ffffff"],
];
const SETTLE_MS = 1500; // devices take a moment to report a change; the refresh waits this long after one

const home = { data: null, loading: null, quietUntil: 0, sheetLight: null, open: new Set() };

function loadDevices() {
  if (home.loading || performance.now() < home.quietUntil) return home.loading;
  home.loading = api("/api/home")
    .then(renderDevices)
    .catch((error) => showDevicesNote(error.message))
    .finally(() => (home.loading = null));
  return home.loading;
}

function openDevices() {
  home.quietUntil = 0;
  if (!home.data) showDevicesNote("Asking Reachy about the devices…");
  loadDevices();
}

function showDevicesNote(message) {
  const note = $("#devices-note");
  note.textContent = message;
  note.hidden = !message;
}

const titleCase = (text) => text.charAt(0).toUpperCase() + text.slice(1);

function renderDevices(data) {
  home.data = data;
  showDevicesNote(!data.lights && !data.tv && !data.music ? "No lights, TV or Spotify are set up on Reachy." : "");
  renderLights(data.lights);
  renderTv(data.tv);
  renderMusic(data.music);
}

function renderLights(lights) {
  $("#routines-block").hidden = !lights || Boolean(lights.error);
  $("#lights-block").hidden = !lights;
  if (!lights) return;
  if (lights.error) {
    $("#rooms").replaceChildren(el("p", { className: "devices-hint" }, lights.error));
    return;
  }
  $("#routines").replaceChildren(
    ...lights.routines.map((name) => {
      const button = el("button", { className: "pill soft", type: "button" }, titleCase(name));
      button.addEventListener("click", () => runRoutine(button, name));
      return button;
    }),
    allOffButton(),
  );
  $("#rooms").replaceChildren(...lightGroups(lights).map(groupCard));
}

function allOffButton() {
  const button = el("button", { className: "pill soft", type: "button" }, [icon("power"), "All off"]);
  button.addEventListener("click", () =>
    run(button, async () => {
      quiet();
      await api("/api/home/all-off", { method: "POST" });
      for (const device of home.data.lights.devices) device.on = false;
      renderLights(home.data.lights);
      settleThenRefresh();
    }),
  );
  return button;
}

// Areas first (in the layout's order), then the rest by room; a device shows once.
function lightGroups(lights) {
  const groups = [];
  const placed = new Set();
  for (const area of lights.areas) {
    const items = lights.devices.filter((device) => device.areas.includes(area) && !placed.has(device.name));
    items.forEach((device) => placed.add(device.name));
    if (items.length) groups.push({ name: area, target: area, items });
  }
  const rest = lights.devices.filter((device) => !placed.has(device.name));
  for (const room of [...new Set(rest.map((device) => device.room || "Other"))]) {
    groups.push({ name: room, target: room === "Other" ? null : room, items: rest.filter((device) => (device.room || "Other") === room) });
  }
  return groups;
}

function lightSwitch(on, label, disabled, onToggle) {
  const toggle = el("button", { className: "switch", type: "button", role: "switch", ariaChecked: String(on), ariaLabel: label });
  toggle.disabled = disabled;
  toggle.addEventListener("click", (event) => {
    event.stopPropagation();
    onToggle();
  });
  return toggle;
}

function groupCard(group) {
  const reachable = group.items.filter((device) => device.reachable);
  const lit = reachable.filter((device) => device.on).length;
  const open = home.open.has(group.name);
  const summary = !reachable.length ? "Not responding" : lit === 0 ? "All off" : lit === reachable.length ? "All on" : `${lit} of ${reachable.length} on`;
  const expand = el("button", { className: "group-open", type: "button", ariaExpanded: String(open) }, [
    el("span", { className: "group-name" }, group.name),
    el("span", { className: "group-sub" }, `${summary} · ${group.items.length} ${group.items.length === 1 ? "light" : "lights"}`),
  ]);
  expand.addEventListener("click", () => {
    if (home.open.has(group.name)) home.open.delete(group.name);
    else home.open.add(group.name);
    renderLights(home.data.lights);
  });
  const head = el("div", { className: "group-head" }, [icon(open ? "down" : "chevron"), expand]);
  if (group.target) {
    head.append(lightSwitch(lit > 0, `${group.name}: all lights`, !reachable.length, () => switchLights(group.target, group.items, lit === 0)));
  }
  const card = el("div", { className: lit ? "group lit" : "group" }, [head]);
  if (open) card.append(el("div", { className: "group-lights" }, group.items.map(lightRow)));
  return card;
}

function lightRow(device) {
  const sub = !device.reachable ? "Not responding" : !device.on ? "Off" : device.brightness ? `On · ${device.brightness}%` : "On";
  const adjustable = device.kind === "light" && device.reachable && (device.brightness !== null || device.warmth || device.colors);
  const label = el(adjustable ? "button" : "span", { className: "light-open" }, [
    el("span", { className: "row-label" }, device.name),
    el("span", { className: "row-sub" }, adjustable ? `${sub} · adjust` : sub),
  ]);
  if (adjustable) {
    label.type = "button";
    label.addEventListener("click", () => openLightSheet(device));
  }
  return el("div", { className: device.reachable ? "light-row" : "light-row away" }, [
    icon(device.kind === "plug" ? "plug" : "bulb"),
    label,
    lightSwitch(device.on && device.reachable, device.name, !device.reachable, () => switchLights(device.name, [device], !device.on)),
  ]);
}

function quiet(ms = 4000) {
  home.quietUntil = performance.now() + ms;
}

function settleThenRefresh() {
  quiet(SETTLE_MS);
  setTimeout(() => {
    home.quietUntil = 0;
    if (currentTab === "devices") loadDevices();
  }, SETTLE_MS);
}

async function setLight(target, change) {
  quiet();
  try {
    const answer = await api("/api/home/light", { method: "POST", body: { target, ...change } });
    const missing = [...(answer.failed || []), ...(answer.unreachable || [])];
    if (missing.length) toast(`${missing.join(", ")} didn't respond.`, "bad");
  } catch (error) {
    toast(error.message, "bad");
  } finally {
    settleThenRefresh();
  }
}

function switchLights(target, items, on) {
  // Shown at once; the next refresh corrects anything that did not change.
  for (const device of items) if (device.reachable) device.on = on;
  renderLights(home.data.lights);
  setLight(target, { on });
}

async function runRoutine(button, name) {
  await run(button, async () => {
    quiet();
    const answer = await api("/api/home/routine", { method: "POST", body: { name } });
    const missing = answer.failed || [];
    toast(missing.length ? `${missing.join(", ")} didn't respond.` : `${titleCase(name)}.`, missing.length ? "bad" : "good");
    settleThenRefresh();
  });
}

// Routine editor ----------------------------------------------------------------------------------
// The routines live in the home layout file on the Mac mini; a save replaces them all, unless someone changed
// them since this sheet opened. Reachy uses the new ones at once, by voice too.

const routines = { list: [], version: "", targets: null, scenes: [], editing: -1, draft: null };

async function openRoutines() {
  const answer = await run($("#routines-edit"), () => api("/api/home/routines"));
  if (!answer) return;
  Object.assign(routines, { list: answer.routines, version: answer.version, targets: answer.targets, scenes: answer.scenes });
  renderRoutineList();
  $("#routines-sheet").showModal();
}

function routineSummary(routine) {
  const parts = [];
  const turnsOn = (routine.on || []).length > 0;
  if (turnsOn) parts.push(`on: ${routine.on.map((target) => targetLabel(target, "on")).join(", ")}`);
  if ((routine.off || []).length) parts.push(`off: ${routine.off.map((target) => targetLabel(target, turnsOn ? "off" : "on")).join(", ")}`);
  if (routine.tv === "off") parts.push("TV off");
  if (routine.music === "pause") parts.push("music paused");
  if (routine.sleep) parts.push("Reachy sleeps");
  return parts.join(" · ");
}

function targetLabel(target, side) {
  if (target.toLowerCase() !== "all") return target;
  return side === "off" ? "Everything else" : "All lights";
}

function renderRoutineList() {
  $("#routine-list").replaceChildren(
    ...routines.list.map((routine, index) => {
      const row = el("button", { className: "row", type: "button" }, [
        el("span", { className: "row-text" }, [el("span", { className: "row-label" }, titleCase(routine.say[0])), el("span", { className: "row-sub" }, routineSummary(routine))]),
        icon("chevron"),
      ]);
      row.addEventListener("click", () => editRoutine(index));
      return row;
    }),
  );
  if (!routines.list.length) $("#routine-list").append(el("p", { className: "hint center" }, "No routines yet."));
  const note = $("#scene-note");
  note.hidden = !routines.scenes.length;
  note.textContent = routines.scenes.length ? `Also from the IKEA app (edit them there): ${routines.scenes.join(", ")}.` : "";
}

function editRoutine(index) {
  routines.editing = index;
  const source = index >= 0 ? routines.list[index] : { say: [], on: [], off: [] };
  routines.draft = { say: [...source.say], on: [...(source.on || [])], off: [...(source.off || [])], tv: source.tv === "off", music: source.music === "pause", sleep: Boolean(source.sleep) };
  $("#routine-title").textContent = index >= 0 ? titleCase(source.say[0]) : "New routine";
  $("#routine-delete").hidden = index < 0;
  renderRoutineDraft();
  $("#routine-sheet").showModal();
  if (index < 0) $("#phrase-input").focus();
}

function renderRoutineDraft() {
  const draft = routines.draft;
  $("#phrase-chips").replaceChildren(
    ...draft.say.map((phrase, index) => {
      const remove = el("button", { className: "remove", type: "button", ariaLabel: `Remove ${phrase}` }, icon("x"));
      remove.addEventListener("click", () => {
        draft.say.splice(index, 1);
        renderRoutineDraft();
      });
      return el("span", { className: index === 0 ? "chip on" : "chip" }, [phrase, remove]);
    }),
    $("#phrase-input"),
  );
  const targets = routines.targets || { areas: [], rooms: [], devices: [] };
  const choices = [...new Set([...targets.areas, ...targets.rooms, ...targets.devices, ...draft.on, ...draft.off].filter((name) => name.toLowerCase() !== "all"))];
  for (const side of ["on", "off"]) {
    const picked = draft[side];
    const chip = (name) => {
      const chosen = picked.some((each) => each.toLowerCase() === name.toLowerCase());
      const button = el("button", { className: chosen ? "chip on" : "chip", type: "button", ariaPressed: String(chosen) }, targetLabel(name, side));
      button.addEventListener("click", () => {
        draft[side] = chosen ? picked.filter((each) => each.toLowerCase() !== name.toLowerCase()) : [...picked, name];
        const other = side === "on" ? "off" : "on"; // a light turned on is not also turned off
        if (!chosen && name.toLowerCase() !== "all") draft[other] = draft[other].filter((each) => each.toLowerCase() !== name.toLowerCase());
        renderRoutineDraft();
      });
      return button;
    };
    $(`#routine-${side}`).replaceChildren(chip("all"), ...choices.map(chip));
  }
  for (const toggle of document.querySelectorAll("[data-routine-flag]")) toggle.setAttribute("aria-checked", String(draft[toggle.dataset.routineFlag]));
}

function addPhrase() {
  const input = $("#phrase-input");
  for (const part of input.value.split(",")) {
    const phrase = part.trim();
    if (phrase && !routines.draft.say.some((each) => each.toLowerCase() === phrase.toLowerCase())) routines.draft.say.push(phrase);
  }
  input.value = "";
  renderRoutineDraft();
  input.focus();
}

$("#phrase-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === ",") {
    event.preventDefault();
    addPhrase();
  } else if (event.key === "Backspace" && !event.target.value && routines.draft.say.length) {
    routines.draft.say.pop();
    renderRoutineDraft();
    $("#phrase-input").focus();
  }
});
$("#phrase-input").addEventListener("input", (event) => {
  if (event.target.value.includes(",")) addPhrase();
});
$("#phrase-input").addEventListener("blur", () => {
  if ($("#phrase-input").value.trim()) addPhrase();
});
for (const toggle of document.querySelectorAll("[data-routine-flag]")) {
  toggle.addEventListener("click", () => {
    const flag = toggle.dataset.routineFlag;
    routines.draft[flag] = !routines.draft[flag];
    toggle.setAttribute("aria-checked", String(routines.draft[flag]));
  });
}

function draftAsRoutine() {
  const draft = routines.draft;
  const routine = { say: draft.say };
  if (draft.on.length) routine.on = draft.on;
  if (draft.off.length) routine.off = draft.off;
  if (draft.tv) routine.tv = "off";
  if (draft.music) routine.music = "pause";
  if (draft.sleep) routine.sleep = true;
  return routine;
}

async function saveRoutines(list, button, done) {
  const answer = await run(button, () => api("/api/home/routines", { method: "PUT", body: { version: routines.version, routines: list } }));
  if (!answer) return false;
  routines.list = list;
  routines.version = answer.version;
  renderRoutineList();
  toast(done);
  home.quietUntil = 0;
  loadDevices();
  return true;
}

$("#routine-save").addEventListener("click", async (event) => {
  if ($("#phrase-input").value.trim()) addPhrase();
  const routine = draftAsRoutine();
  if (!routine.say.length) return toast("Give the routine a name: what someone says to start it.", "bad");
  const list = [...routines.list];
  if (routines.editing >= 0) list[routines.editing] = routine;
  else list.push(routine);
  if (await saveRoutines(list, event.currentTarget, `${titleCase(routine.say[0])} saved.`)) $("#routine-sheet").close();
});

$("#routine-delete").addEventListener("click", async (event) => {
  const name = titleCase(routines.list[routines.editing].say[0]);
  const yes = await ask({ title: `Delete ${name}?`, body: "Reachy stops answering its phrases.", yes: "Delete", danger: true });
  if (!yes) return;
  const list = routines.list.filter((_, index) => index !== routines.editing);
  if (await saveRoutines(list, event.currentTarget, `${name} deleted.`)) $("#routine-sheet").close();
});

$("#routines-edit").addEventListener("click", openRoutines);
$("#routine-new").addEventListener("click", () => editRoutine(-1));

function openLightSheet(device) {
  home.sheetLight = device;
  $("#light-title").textContent = device.name;
  for (const button of document.querySelectorAll("[data-light-on]")) {
    button.setAttribute("aria-selected", String(button.dataset.lightOn === String(device.on)));
  }
  const dims = device.brightness !== null;
  $("#light-brightness").hidden = !dims;
  if (dims) {
    const slider = $("#light-slider");
    slider.value = device.brightness || 100;
    $("#light-level").textContent = `${slider.value}%`;
    setFill(slider);
  }
  $("#light-warmth").hidden = !device.warmth;
  $("#light-colors").hidden = !device.colors;
  const sheet = $("#light-sheet");
  if (!sheet.open) sheet.showModal();
}

for (const button of document.querySelectorAll("[data-light-on]")) {
  button.addEventListener("click", () => {
    const device = home.sheetLight;
    const on = button.dataset.lightOn === "true";
    for (const other of document.querySelectorAll("[data-light-on]")) other.setAttribute("aria-selected", String(other === button));
    switchLights(device.name, [device], on);
  });
}

$("#light-slider").addEventListener("input", (event) => {
  $("#light-level").textContent = `${event.target.value}%`;
  setFill(event.target);
});
$("#light-slider").addEventListener("change", (event) => {
  const device = home.sheetLight;
  device.on = true;
  device.brightness = Number(event.target.value);
  renderLights(home.data.lights);
  setLight(device.name, { brightness: device.brightness });
});
for (const button of document.querySelectorAll("[data-warmth]")) {
  button.addEventListener("click", () => setLight(home.sheetLight.name, { warmth: button.dataset.warmth }));
}
$("#light-colors .swatches").replaceChildren(
  ...LIGHT_COLORS.map(([label, name, swatch]) => {
    const button = el("button", { type: "button", ariaLabel: label });
    button.style.background = swatch;
    button.addEventListener("click", () => setLight(home.sheetLight.name, { color: name }));
    return button;
  }),
);

// The TV ------------------------------------------------------------------------------------------

function renderTv(tv) {
  const card = $("#tv-card");
  $("#tv-block").hidden = !tv;
  if (!tv) return;
  const sub = tv.error || (tv.on ? ["On", tv.app, tv.volume !== null && tv.volume !== undefined ? `volume ${tv.volume}` : ""].filter(Boolean).join(" · ") : "Off");
  const open = el("button", { className: "open", type: "button" }, [el("span", {}, "TV"), el("span", {}, sub)]);
  open.addEventListener("click", openTvSheet);
  const power = el("button", { className: tv.on ? "round on" : "round", type: "button", ariaLabel: tv.on ? "Turn the TV off" : "Turn the TV on" }, icon("power"));
  power.disabled = Boolean(tv.error);
  power.addEventListener("click", () => tvPower(power));
  card.replaceChildren(icon("tv"), open, power);
  if ($("#tv-sheet").open) fillTvSheet(tv);
}

function fillTvSheet(tv) {
  const button = $("#tv-power");
  button.querySelector("span").textContent = tv.on ? "Turn off" : "Turn on";
  button.disabled = Boolean(tv.error);
  $("#tv-state").textContent = tv.error || (tv.on ? [tv.app, tv.muted ? "muted" : tv.volume !== null && tv.volume !== undefined ? `volume ${tv.volume}` : ""].filter(Boolean).join(" · ") : "Off");
  $("#tv-apps").replaceChildren(
    ...(tv.apps || []).map((app) => {
      const open = el("button", { className: "pill soft", type: "button" }, app);
      open.addEventListener("click", () => tvCommand(open, { action: "open", app }));
      return open;
    }),
  );
}

function openTvSheet() {
  fillTvSheet(home.data.tv);
  $("#tv-sheet").showModal();
}

async function tvCommand(button, body) {
  const answer = await run(button, () => api("/api/home/tv", { method: "POST", body }));
  if (answer) settleThenRefresh();
  return answer;
}

async function tvPower(button) {
  const tv = home.data.tv;
  const answer = await tvCommand(button, { action: "power", on: !tv.on });
  if (!answer) return;
  tv.on = !tv.on;
  renderTv(tv);
  if (answer.confirmed === false) toast(tv.on ? "The TV is turning on." : "The TV is turning off.");
  quiet(6000); // it can take seconds to report
}

$("#tv-power").addEventListener("click", (event) => tvPower(event.currentTarget));
for (const button of document.querySelectorAll("[data-tv-key]")) {
  button.addEventListener("click", () => tvCommand(null, { action: "navigate", key: button.dataset.tvKey }));
}
for (const button of document.querySelectorAll("[data-tv-media]")) {
  button.addEventListener("click", () => tvCommand(null, { action: "media", key: button.dataset.tvMedia }));
}
for (const button of document.querySelectorAll("[data-tv-volume]")) {
  button.addEventListener("click", () => tvCommand(null, { action: "volume", change: button.dataset.tvVolume, steps: 2 }));
}
$("[data-tv-mute]").addEventListener("click", (event) =>
  tvCommand(event.currentTarget, { action: "mute", muted: !(home.data.tv && home.data.tv.muted) }),
);
$("#tv-search").addEventListener("submit", async (event) => {
  event.preventDefault();
  const field = event.currentTarget.elements.query;
  const query = field.value.trim();
  if (!query) return;
  if (await tvCommand(event.submitter, { action: "youtube", query })) {
    field.value = "";
    toast(`Searching YouTube for "${query}".`);
  }
});

// Music -------------------------------------------------------------------------------------------

let musicVolumeTimer = 0;

function renderMusic(music) {
  const card = $("#music-card");
  $("#music-block").hidden = !music;
  if (!music) return;
  const art = music.art ? el("img", { src: music.art, alt: "" }) : icon("music");
  const title = music.error || music.title || "Nothing playing";
  const text = el("div", { className: "open" }, [el("span", {}, title), el("span", {}, music.error ? "" : music.artist || "Spotify")]);
  const play = el("button", { className: music.playing ? "round on" : "round", type: "button", ariaLabel: music.playing ? "Pause" : "Play" }, icon(music.playing ? "pause" : "play"));
  const next = el("button", { className: "round", type: "button", ariaLabel: "Next song" }, icon("next"));
  play.disabled = next.disabled = Boolean(music.error);
  play.addEventListener("click", async () => {
    const answer = await run(play, () => api("/api/home/music", { method: "POST", body: { action: music.playing ? "pause" : "resume" } }));
    if (!answer) return;
    music.playing = !music.playing;
    renderMusic(music);
    settleThenRefresh();
  });
  next.addEventListener("click", async () => {
    if (await run(next, () => api("/api/home/music", { method: "POST", body: { action: "next" } }))) settleThenRefresh();
  });
  const children = [art, text, play, next];
  if (typeof music.volume === "number") {
    const slider = el("input", { type: "range", min: 0, max: 100, step: 5, value: music.volume, ariaLabel: "Music volume" });
    setFill(slider);
    slider.addEventListener("input", () => {
      setFill(slider);
      quiet();
      clearTimeout(musicVolumeTimer);
      musicVolumeTimer = setTimeout(
        () => run(null, () => api("/api/home/music", { method: "POST", body: { action: "volume", volume: Number(slider.value) } })),
        300,
      );
    });
    children.push(el("div", { className: "music-volume" }, [icon("speaker"), slider]));
  }
  card.replaceChildren(...children);
}

// Games -----------------------------------------------------------------------------------------

// The cards: a name, a shelf and what each game needs. Their art is static/admin/games/<key>.webp, or <art>.webp
// when the key is too long for the Windows wheel path budget (tests/test_profile_paths.py).
const GAME_CARDS = {
  bigbrain: { name: "Big Brain", shelf: "party", facts: ["2–4 teams", "Phones"] },
  sheeple: { name: "Sheeple", shelf: "party", facts: ["2–4 teams", "Phones"] },
  ballpark: { name: "Ballpark", shelf: "party", facts: ["1–4 teams", "Phones"] },
  scribble: { name: "Scribble Rush", shelf: "party", facts: ["2–3 teams", "Phones", "Paper and pen"] },
  detectives: { name: "Detectives", shelf: "party", facts: ["Any number", "Phones"] },
  bigbrain_hp: { name: "Hogwarts", shelf: "editions", facts: ["Harry Potter films"] },
  bigbrain_lotr: { name: "Middle-earth", shelf: "editions", facts: ["The Lord of the Rings"] },
  bigbrain_sw: { name: "Galactic", shelf: "editions", facts: ["Star Wars I–VI"] },
  bigbrain_disney: { name: "Disney", shelf: "editions", facts: ["Disney films"] },
  colors: { name: "Color Hunt", shelf: "little", facts: ["Camera"] },
  treasure: { name: "Treasure Hunt", shelf: "little", facts: ["Camera"] },
  simon: { name: "Simon Says", shelf: "little", facts: ["Camera"] },
  freeze: { name: "Freeze Dance", shelf: "little", facts: ["Camera", "Music"] },
  tres_cerditos: { name: "Three Little Pigs", shelf: "stories", facts: ["About 6 minutes", "Kids knock, blow and pick"] },
  nabo_gigante: { name: "The Enormous Turnip", shelf: "stories", facts: ["About 5 minutes", "Kids pull, call and make animal noises"] },
  ricitos_de_oro: { name: "Goldilocks", shelf: "stories", facts: ["About 6 minutes", "Kids blow, snore and wake her up"] },
  musicos_de_bremen: { name: "The Town Musicians", shelf: "stories", facts: ["About 6 minutes", "Kids bray, bark, meow and crow"] },
  la_gran_carrera: { name: "The Big Race", shelf: "stories", facts: ["About 6 minutes", "Kids rev, honk, steer and cheer"] },
  donde_esta_bigotes: { name: "Where's Bigotes?", shelf: "stories", facts: ["About 7 minutes", "Kids call, meow, guess and count kittens"] },
  la_befana: { name: "La Befana", shelf: "stories", facts: ["About 7 minutes", "Kids sweep, fly the broom, sneeze and say her rhyme"] },
  cenicienta: { name: "Cinderella", shelf: "stories", facts: ["About 7 minutes", "Kids say the magic words, neigh, waltz and run at midnight"] },
  jack_frijoles: { name: "Jack and the Beanstalk", shelf: "stories", facts: ["About 7 minutes", "Kids grow the beanstalk, climb, boom like the giant and chop"] },
  la_pulga_y_el_piojo: { name: "The Flea and the Louse", shelf: "stories", art: "pulga", facts: ["About 6 minutes", "Kids guess who's coming, buzz, play the cuatro and dance"] },
  tres_chivitos: { name: "The Three Billy Goats", shelf: "stories", facts: ["About 6 minutes", "Kids trip-trap on the bridge, bleat and beat the troll"] },
  patito_feo: { name: "The Ugly Duckling", shelf: "stories", facts: ["About 7 minutes", "Kids hatch the eggs, quack, swim and fly"] },
  hombrecito_jengibre: { name: "The Gingerbread Man", shelf: "stories", art: "jengibre", facts: ["About 6 minutes", "Kids bake, chase and shout his rhyme"] },
  tio_tigre_tio_conejo: { name: "Uncle Tiger and Uncle Rabbit", shelf: "stories", art: "tio_tigre", facts: ["About 6 minutes", "Kids are in on the rabbit's trick and blow the big wind"] },
  gallinita_roja: { name: "The Little Red Hen", shelf: "stories", facts: ["About 5 minutes", "Kids shout every \"¡Yo no!\" and decide who gets the bread"] },
  gato_con_botas: { name: "Puss in Boots", shelf: "stories", facts: ["About 6 minutes", "Kids are the cat's secret helpers and dare the ogre"] },
  el_leon_y_el_raton: { name: "The Lion and the Mouse", shelf: "stories", art: "leon", facts: ["About 5 minutes", "Kids gnaw the net free with the tiny mouse"] },
  blancanieves: { name: "Snow White", shelf: "stories", facts: ["About 7 minutes", "Kids warn her at the door and wake her with a sneeze"] },
  el_cascanueces: { name: "The Nutcracker", shelf: "stories", facts: ["About 7 minutes", "Tchaikovsky's music; kids march, squeak and dance"] },
  la_monedita_de_plata: { name: "The Little Silver Coin", shelf: "stories", art: "monedita", facts: ["About 7 minutes", "Kids clink, caw, knead and say the magic word"] },
};
const SHELVES = [
  ["party", "Party games", "Everyone plays on their phone; the e-ink screen shows the QR code."],
  ["editions", "Big Brain editions", "The same show with a whole board about one world."],
  ["little", "For little ones", "No phones: kids play with Reachy out loud, and he watches or listens."],
  ["learning", "Learning games", "Short games built on early-learning research: numbers first, sounds and thinking next."],
];
const SAY = { es: (title) => `Juguemos ${title}`, en: (title) => `Let's play ${title}` };
// Stories are told in Spanish or Italian, picked on the Stories tab.
const SAY_STORY = { es: (title) => `Cuéntanos ${title}`, it: (title) => `Raccontaci ${title}` };
const STORY_LANGUAGES = [["es", "Español"], ["it", "Italiano"]];
const isStory = (key) => (GAME_CARDS[key] || {}).shelf === "stories";

function gamePrefs() {
  let prefs = {};
  try {
    prefs = JSON.parse(localStorage.getItem("reachy-games") || "{}");
  } catch (error) {
    // Private browsing or a bad value: the defaults below.
  }
  return {
    language: prefs.language === "en" ? "en" : "es",
    kids: prefs.kids === true,
    storyLanguage: prefs.storyLanguage === "it" ? "it" : "es",
  };
}

function saveGamePrefs(change) {
  try {
    localStorage.setItem("reachy-games", JSON.stringify({ ...gamePrefs(), ...change }));
  } catch (error) {
    // Not remembered on this phone; the choice still holds until the page reloads.
  }
}

function gameName(key, titles) {
  const card = GAME_CARDS[key];
  if (card) return card.shelf === "editions" ? `Big Brain: ${card.name}` : card.name;
  const title = (titles && titles.en) || key;
  return title.charAt(0).toUpperCase() + title.slice(1);
}

function gameArt(key, className = "game-art-img") {
  const image = el("img", { className, src: `/static/admin/games/${GAME_CARDS[key]?.art || key}.webp`, alt: "", loading: "lazy", decoding: "async" });
  image.onerror = () => image.remove();
  return image;
}

async function gameAction(action, key) {
  const { language, kids, storyLanguage } = gamePrefs();
  const spoken = isStory(key) ? storyLanguage : language;
  await api("/api/game", { method: "POST", body: action === "start" ? { action, game: key, language: spoken, kids } : { action } });
  await (isGamesTab() ? loadGames() : loadHome());
}

// Now playing: the game on, with pause or resume, end, and the join code for whoever arrives late.
let joinQr = { url: "", node: null };

function renderNowPlaying(slot, status) {
  const game = status.app.running ? status.app.game : null;
  const on = Boolean(game && (game.state === "playing" || game.state === "paused") && game.game);
  slot.hidden = !on;
  const drawn = on ? JSON.stringify([game.game, game.state, game.progress, game.kids, game.join_url]) : "";
  if (drawn === slot.dataset.drawn) return;
  slot.dataset.drawn = drawn;
  if (!on) return slot.replaceChildren();
  const paused = game.state === "paused";
  const titles = (game.games || []).find((each) => each.key === game.game);
  const pill = (label, iconName, className, action) => {
    const button = el("button", { className: `pill small ${className}`, type: "button" }, [icon(iconName), label]);
    button.onclick = () => run(button, action);
    return button;
  };
  const end = async () => {
    if (await ask({ title: `End ${gameName(game.game, titles && titles.title)}?`, body: "Scores are lost.", yes: "End game", danger: true })) {
      await gameAction("end");
    }
  };
  let join = null;
  if (game.join_url) {
    if (joinQr.url !== game.join_url) {
      joinQr = { url: game.join_url, node: el("img", { src: `/api/game/qr?u=${encodeURIComponent(game.join_url)}`, alt: "QR code to join the game" }) };
    }
    join = el("figure", { className: "now-join" }, [joinQr.node, el("figcaption", {}, "Scan to join")]);
  }
  slot.replaceChildren(
    el("article", { className: `now-card${paused ? " paused" : ""}` }, [
      gameArt(game.game, "now-art"),
      el("div", { className: "now-body" }, [
        el("span", { className: "now-eyebrow" }, [el("i", { className: "now-dot" }), paused ? "Paused" : "Now playing", game.kids ? " · Kids mode" : ""]),
        el("h3", {}, gameName(game.game, titles && titles.title)),
        el("p", {}, game.progress || (paused ? "Say “seguimos” or tap Resume." : "Say “pausa” to take a break.")),
        el("div", { className: "now-actions" }, [
          paused ? pill("Resume", "play", "sun", () => gameAction("resume")) : pill("Pause", "pause", "soft", () => gameAction("pause")),
          pill("End", "stop", "ghost", end),
        ]),
      ]),
      join,
    ])
  );
}

async function loadGames() {
  showGameOptions();
  const status = await run(null, () => api("/api/status"));
  if (!status) return;
  state.status = status;
  showPrivacy(status.privacy.on);
  if (isGamesTab()) renderGames(status);
}

// Games and Stories share one status and one renderer.
const isGamesTab = () => currentTab === "games" || currentTab === "stories";

function showGameOptions() {
  const { language, kids, storyLanguage } = gamePrefs();
  for (const button of document.querySelectorAll("#view-games [data-lang]")) {
    button.setAttribute("aria-selected", String(button.dataset.lang === language));
  }
  $("#kids-mode").setAttribute("aria-checked", String(kids));
  for (const button of document.querySelectorAll("[data-story-lang]")) {
    button.setAttribute("aria-selected", String(button.dataset.storyLang === storyLanguage));
  }
}

for (const button of document.querySelectorAll("[data-story-lang]")) {
  button.addEventListener("click", () => {
    saveGamePrefs({ storyLanguage: button.dataset.storyLang });
    showGameOptions();
    if (state.status) renderGames(state.status);
  });
}

for (const button of document.querySelectorAll("#view-games [data-lang]")) {
  button.addEventListener("click", () => {
    saveGamePrefs({ language: button.dataset.lang });
    showGameOptions();
    if (state.status) renderGames(state.status);
  });
}

$("#kids-mode").addEventListener("click", () => {
  saveGamePrefs({ kids: !gamePrefs().kids });
  showGameOptions();
});

function renderGames(status) {
  renderNowPlaying($("#games-now"), status);
  renderNowPlaying($("#stories-now"), status);
  const game = status.app.running ? status.app.game : null;
  const mood = reachyState(status);
  const blocked = mood === "private" ? "Privacy is on. Turn it off to play." : !status.app.running ? "Reachy isn't running." : !game ? "Games aren't set up on Reachy." : "";
  for (const note of [$("#games-note"), $("#stories-note")]) {
    note.textContent = note.id === "stories-note" && mood === "private" ? "Privacy is on. Stories can still play on your phone." : blocked;
    note.hidden = !note.textContent;
  }
  // The kids may start 3 stories before noon and 3 after; one started here is not counted.
  const told = game ? game.stories : null;
  const count = $("#stories-count");
  count.hidden = !told;
  if (told) {
    const half = told.morning ? "this morning" : "this afternoon";
    count.textContent = `Kids' stories ${half}: ${told.told} of ${told.max}. Stories you start here don't count.`;
  }
  const games = game ? game.games || [] : [];
  const playing = game && (game.state === "playing" || game.state === "paused") ? game.game : null;
  const { language, storyLanguage } = gamePrefs();
  // The 8-second refresh redraws only on a change, so the art does not flicker.
  const drawn = JSON.stringify([games.map((each) => each.key), playing, blocked, language, storyLanguage]);
  if (drawn === renderGames.drawn) return;
  renderGames.drawn = drawn;

  const play = (each) => {
    const name = gameName(each.key, each.title);
    const current = playing === each.key;
    const button = el("button", { className: "pill small sun", type: "button", disabled: Boolean(blocked) || current }, current ? "Playing" : [icon("play"), "Play"]);
    button.onclick = () =>
      run(button, async () => {
        if (playing && !(await ask({ title: `Start ${name}?`, body: `${gameName(playing)} ends.`, yes: "Start" }))) return;
        await gameAction("start", each.key);
        toast(`${name} is starting.`);
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
    return button;
  };
  // A story can also play on this phone (Reachy's speaker and mic not needed), even with privacy on at home.
  const onPhone = (each) => {
    const button = el("button", { className: "pill small soft", type: "button", disabled: !status.app.running || !game }, [icon("screen"), "On phone"]);
    button.onclick = () => openPhoneStory(each.key, gameName(each.key, each.title));
    return button;
  };
  const facts = (key) => el("ul", { className: "game-facts" }, ((GAME_CARDS[key] || {}).facts || []).map((fact) => el("li", {}, fact)));
  const say = (each) => {
    const spoken = isStory(each.key) ? storyLanguage : language;
    const words = (isStory(each.key) ? SAY_STORY : SAY)[spoken](each.title[spoken] || each.title.en);
    return el("span", { className: "game-say" }, [icon("mic"), `“${words}”`]);
  };
  const card = (each, shelf) => {
    const name = gameName(each.key, each.title);
    const shortName = GAME_CARDS[each.key] ? GAME_CARDS[each.key].name : name;
    const playingNow = playing === each.key;
    if (shelf === "editions") {
      return el("article", { className: `game-tile${playingNow ? " on" : ""}` }, [
        el("div", { className: "game-art" }, [gameArt(each.key), el("h4", {}, shortName)]),
        el("div", { className: "game-tile-foot" }, [facts(each.key), play(each)]),
      ]);
    }
    return el("article", { className: `game-card ${shelf}${playingNow ? " on" : ""}` }, [
      el("div", { className: "game-art" }, [gameArt(each.key), el("h4", {}, shortName)]),
      el("div", { className: "game-body" }, [
        el("p", { className: "game-pitch" }, (each.pitch && (each.pitch[isStory(each.key) ? storyLanguage : language] || each.pitch.en)) || ""),
        facts(each.key),
        el("div", { className: "game-foot" }, [say(each), shelf === "stories" ? el("div", { className: "game-buttons" }, [onPhone(each), play(each)]) : play(each)]),
      ]),
    ]);
  };

  const shelfOf = (each) => (GAME_CARDS[each.key] ? GAME_CARDS[each.key].shelf : "party");
  const shelves = SHELVES.map(([shelf, title, hint]) => {
    const members = games.filter((each) => shelfOf(each) === shelf);
    if (!members.length) return null;
    return el("section", { className: `game-shelf ${shelf}` }, [
      el("h3", { className: "section-title" }, title),
      el("p", { className: "hint shelf-hint" }, hint),
      el("div", { className: `game-${shelf === "editions" ? "tiles" : "cards"}` }, members.map((each) => card(each, shelf))),
    ]);
  });
  $("#game-list").replaceChildren(...shelves.filter(Boolean));
  // Stories have their own tab; its hint and language switch are in the page.
  $("#story-list").replaceChildren(...games.filter((each) => shelfOf(each) === "stories").map((each) => card(each, "stories")));
}

// Stories on the phone ---------------------------------------------------------------------------
// The story plays here instead of on Reachy (phone_story.py): the Mac mini streams its sound as MP3, played by a
// plain <audio> element through Media Source, so Android keeps it going with the screen locked, like music, with
// pause and stop on the lock screen. Each line comes with a mark (where it ends in the stream); once the player has
// passed it the phone says so, and after a question records the kids for the listening window, and only then.
// Pictures are optional: on, they fill the screen and keep it awake; off, it is sound only and the phone can lock.

const STORY_MIC_RATE = 24000;
const STORY_MIC_CHUNK_S = 0.1;
const STORY_KEEP_S = 30; // stream already played is dropped past this, so a long session stays small

function storyPictures() {
  try {
    return localStorage.getItem("reachy-story-pictures") !== "off";
  } catch (error) {
    return true;
  }
}

const story = {
  socket: null, context: null, source: null, buffer: null, chunks: [], marks: [], arts: [], skip: null, mic: null, listening: null,
  paused: false, title: "", art: "", pictures: storyPictures(), wakeLock: null, timer: 0,
};

function storyShown(stateText) {
  const listening = Boolean(story.listening);
  const label = stateText || (story.paused ? "Paused" : listening ? "Listening…" : "Playing");
  const chip = $("#phone-story-state");
  chip.textContent = label;
  chip.classList.toggle("listening", listening && !story.paused);
  $("#phone-story-title").textContent = story.title;
  $("#phone-story-picture").hidden = !story.pictures || !story.art;
  const pictures = $("#phone-story-pictures");
  pictures.setAttribute("aria-pressed", String(story.pictures));
  pictures.setAttribute("aria-label", story.pictures ? "Hide the pictures (sound only)" : "Show the pictures");
  const pause = $("#phone-story-pause");
  pause.replaceChildren(icon(story.paused ? "play" : "pause"));
  pause.setAttribute("aria-label", story.paused ? "Resume" : "Pause");
  if ("mediaSession" in navigator) navigator.mediaSession.playbackState = story.paused ? "paused" : "playing";
}

function storyMetadata() {
  if (!("mediaSession" in navigator) || typeof MediaMetadata === "undefined") return;
  const artwork = story.art
    ? [{ src: story.art, sizes: "1024x683", type: "image/jpeg" }]
    : [{ src: "/static/admin/icon-512.png", sizes: "512x512", type: "image/png" }];
  navigator.mediaSession.metadata = new MediaMetadata({ title: story.title, artist: "Richie", album: "Stories", artwork });
}

async function storyAwake() {
  // Pictures on: keep the screen on so they can be seen; off, let the phone lock (the story keeps playing).
  if (story.pictures && story.socket && !story.wakeLock && navigator.wakeLock) {
    try {
      story.wakeLock = await navigator.wakeLock.request("screen");
      story.wakeLock.addEventListener("release", () => (story.wakeLock = null));
    } catch (error) {
      story.wakeLock = null;
    }
  } else if (!story.pictures && story.wakeLock) {
    story.wakeLock.release().catch(() => {});
    story.wakeLock = null;
  }
}

// Open the phone's own mic without making the story a phone call. With echo cancellation, noise suppression or
// auto-gain on, Chrome puts Android in call mode; and by default it takes a Bluetooth car's mic, which only works as
// a call. "Speakerphone" is Chrome's name for the phone's own mic on Android. A roar must stand out of the car's hum
// as it is, and the story is silent while listening, so none of the three is needed.
async function storyMic() {
  const media = navigator.mediaDevices;
  const open = (extra) => media.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false, ...extra },
  });
  const own = async () => (await media.enumerateDevices())
    .find((each) => each.kind === "audioinput" && each.deviceId && /^speakerphone$/i.test(each.label));
  let device = await own();
  let stream = null;
  if (!device) {
    // Names are hidden until the mic is allowed; other devices have no "Speakerphone" and keep this one.
    stream = await open({});
    device = await own();
    if (!device) return stream;
    stream.getTracks().forEach((track) => track.stop());
  }
  try {
    return await open({ deviceId: { exact: device.deviceId } });
  } catch (error) {
    return open({});
  }
}

async function openPhoneStory(key, title) {
  if (story.socket || story.context) return; // already playing, or asking for the mic
  if (!window.MediaSource || !MediaSource.isTypeSupported("audio/mpeg")) {
    toast("This phone can't play stories here.", "bad");
    return;
  }
  const { storyLanguage } = gamePrefs();
  // Made on the tap, so the phone lets it play and asks for the mic now, not in the middle of the story.
  const player = $("#phone-story-audio");
  const source = new MediaSource();
  player.src = URL.createObjectURL(source);
  player.play().catch(() => {}); // it starts once the first sound arrives
  source.addEventListener("sourceopen", () => {
    URL.revokeObjectURL(player.src);
    story.buffer = source.addSourceBuffer("audio/mpeg");
    story.buffer.mode = "sequence";
    story.buffer.addEventListener("updateend", storyAppend);
    storyAppend();
  }, { once: true });
  const context = new AudioContext({ sampleRate: STORY_MIC_RATE });
  Object.assign(story, { context, source, buffer: null, chunks: [], marks: [], arts: [], skip: null, listening: null, paused: false, title, art: "" });
  let stream;
  try {
    stream = await storyMic();
  } catch (error) {
    closePhoneStory();
    toast("The phone's mic isn't allowed. Allow it for this site so Richie can hear the kids.", "bad");
    return;
  }
  const url = URL.createObjectURL(new Blob([MIC_WORKLET], { type: "text/javascript" }));
  try {
    await context.audioWorklet.addModule(url);
  } catch (error) {
    stream.getTracks().forEach((track) => track.stop());
    closePhoneStory();
    toast("This phone can't play stories here.", "bad");
    return;
  } finally {
    URL.revokeObjectURL(url);
  }
  const node = new AudioWorkletNode(context, "intercom-mic");
  const silent = context.createGain();
  silent.gain.value = 0;
  context.createMediaStreamSource(stream).connect(node);
  node.connect(silent).connect(context.destination); // kept in the graph so it runs
  node.port.onmessage = (event) => storyHeard(event.data);
  story.mic = { stream, node, pending: [] };

  const query = new URLSearchParams({ key, language: storyLanguage });
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/phone-story?${query}`);
  socket.binaryType = "arraybuffer";
  story.socket = socket;
  socket.onmessage = (event) => storyMessage(socket, event.data);
  socket.onclose = () => {
    if (story.socket !== socket) return;
    toast("The story stopped: the connection to Richie was lost.", "bad");
    closePhoneStory();
  };
  player.ontimeupdate = storyPlayed;
  story.timer = setInterval(storyPlayed, 200);
  storyActions({ play: () => storyPause(false), pause: () => storyPause(true), stop: closePhoneStory });
  storyMetadata();
  $("#phone-story").hidden = false;
  storyShown("Starting…");
  storyAwake();
}

function storyMessage(socket, data) {
  if (story.socket !== socket) return;
  if (typeof data !== "string") {
    story.chunks.push(data);
    return storyAppend();
  }
  let message = {};
  try {
    message = JSON.parse(data);
  } catch (error) {
    return;
  }
  if (message.error) {
    toast(message.error, "bad");
    closePhoneStory();
  } else if (message.story) {
    story.title = message.title || story.title;
    story.art = "";
    storyMetadata();
    storyShown();
  } else if (message.picture) {
    story.arts.push({ art: message.picture, at: message.at || 0 });
    storyPlayed();
  } else if (message.enough !== undefined) {
    // The kids have answered: stop listening now.
    if (story.listening && story.listening.mark === message.enough) {
      story.listening = null;
      story.mic.pending = [];
      socket.send(JSON.stringify({ heard: message.enough }));
      storyShown();
    }
  } else if (message.skip !== undefined) {
    story.skip = message.skip;
    storyPlayed();
  } else if (message.clip !== undefined) {
    story.marks.push({ mark: message.clip, at: message.at || 0, listen: message.listen || 0 });
    storyPlayed();
  } else if (message.end) {
    story.socket = null;
    socket.close();
    toast("The story is over.");
    closePhoneStory();
  }
}

// Hand the stream's pieces to the player, one append at a time, dropping what was played long ago.
function storyAppend() {
  const buffer = story.buffer;
  if (!buffer || buffer.updating) return;
  const played = $("#phone-story-audio").currentTime;
  if (buffer.buffered.length && played - buffer.buffered.start(0) > 2 * STORY_KEEP_S) {
    return buffer.remove(0, played - STORY_KEEP_S);
  }
  if (!story.chunks.length) return;
  const total = story.chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  const joined = new Uint8Array(total);
  let at = 0;
  for (const chunk of story.chunks) {
    joined.set(new Uint8Array(chunk), at);
    at += chunk.byteLength;
  }
  story.chunks = [];
  buffer.appendBuffer(joined);
}

// After a question, jump over the silence left before the next line, once enough of that line is here to play on.
function storySkip(player) {
  if (story.skip === null || story.listening || story.marks.some((each) => each.at <= story.skip)) return;
  const ranges = story.buffer ? story.buffer.buffered : null;
  const end = ranges && ranges.length ? ranges.end(ranges.length - 1) : 0;
  if (player.currentTime < story.skip) {
    if (end < story.skip + 0.5) return;
    player.currentTime = story.skip;
  }
  story.skip = null;
}

// The player has reached a picture: show it. It has passed a line's mark: say so, then listen if it was a question.
function storyPlayed() {
  const player = $("#phone-story-audio");
  storySkip(player);
  const now = player.currentTime;
  let art = "";
  while (story.arts.length && story.arts[0].at <= now) art = story.arts.shift().art;
  if (art) {
    story.art = art;
    $("#phone-story-picture").src = art;
    storyMetadata();
    storyShown();
  }
  while (story.marks.length && story.marks[0].at <= now) {
    const { mark, listen } = story.marks.shift();
    if (!story.socket || story.socket.readyState !== WebSocket.OPEN) return;
    story.socket.send(JSON.stringify({ played: mark }));
    if (listen > 0) {
      story.mic.pending = [];
      story.listening = { mark, left: Math.round(listen * STORY_MIC_RATE) };
      storyShown();
    }
  }
}

function storyHeard(floats) {
  const listening = story.listening;
  if (!listening || story.paused || !story.socket || story.socket.readyState !== WebSocket.OPEN) return;
  const take = floats.subarray(0, Math.min(floats.length, listening.left));
  listening.left -= take.length;
  story.mic.pending.push(take);
  const total = story.mic.pending.reduce((sum, part) => sum + part.length, 0);
  const done = listening.left <= 0;
  if (total >= STORY_MIC_RATE * STORY_MIC_CHUNK_S || done) {
    const pcm = new Int16Array(total);
    let at = 0;
    for (const part of story.mic.pending) {
      for (let i = 0; i < part.length; i++) pcm[at++] = Math.max(-32768, Math.min(32767, Math.round(part[i] * 32767)));
    }
    story.mic.pending = [];
    story.socket.send(pcm.buffer);
  }
  if (done) {
    story.socket.send(JSON.stringify({ heard: listening.mark }));
    story.listening = null;
    storyShown();
  }
}

function storyPause(paused) {
  if (!story.socket || story.paused === paused) return;
  story.paused = paused;
  const player = $("#phone-story-audio");
  if (paused) player.pause();
  else player.play().catch(() => {});
  if (story.socket.readyState === WebSocket.OPEN) story.socket.send(JSON.stringify({ pause: paused }));
  storyShown();
}

function closePhoneStory() {
  const socket = story.socket;
  story.socket = null;
  if (socket && socket.readyState <= WebSocket.OPEN) socket.close();
  if (story.mic) story.mic.stream.getTracks().forEach((track) => track.stop());
  if (story.context) story.context.close();
  if (story.wakeLock) story.wakeLock.release().catch(() => {});
  clearInterval(story.timer);
  Object.assign(story, { context: null, source: null, buffer: null, chunks: [], marks: [], arts: [], skip: null, mic: null, listening: null, wakeLock: null, art: "", timer: 0 });
  const player = $("#phone-story-audio");
  player.ontimeupdate = null;
  player.pause();
  player.removeAttribute("src");
  player.load();
  $("#phone-story-picture").removeAttribute("src");
  if ("mediaSession" in navigator) navigator.mediaSession.metadata = null;
  storyActions({ play: null, pause: null, stop: null });
  $("#phone-story").hidden = true;
}

// The lock screen's play, pause and stop; a browser without one of them throws for it.
function storyActions(handlers) {
  if (!("mediaSession" in navigator)) return;
  for (const [action, handler] of Object.entries(handlers)) {
    try {
      navigator.mediaSession.setActionHandler(action, handler);
    } catch (error) {
      // not offered on this phone
    }
  }
}

$("#phone-story-close").addEventListener("click", closePhoneStory);
$("#phone-story-pause").addEventListener("click", () => storyPause(!story.paused));
$("#phone-story-pictures").addEventListener("click", () => {
  story.pictures = !story.pictures;
  try {
    localStorage.setItem("reachy-story-pictures", story.pictures ? "on" : "off");
  } catch (error) {
    // private mode: it just isn't remembered
  }
  storyShown();
  storyAwake();
});
// The screen wake lock goes when the phone is put away; it comes back when the player is seen again.
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) storyAwake();
});

// Wake word -------------------------------------------------------------------------------------

const CONDITIONS = { tv: "TV on", music: "Music playing", quiet: "Quiet room", kitchen: "Kitchen" };
const PROMPTS = [
  ["sofa", "Stand by the sofa. Call him like you normally do."],
  ["kitchen", "Now from the kitchen."],
  ["loud", "Louder, from across the room."],
  ["quiet", "Quietly, from close by."],
  ["sentence", "In a sentence: “Richi, apaga la luz” or “Reachy, lights off”."],
  ["hallway", "From the hallway."],
  ["tv", "With the TV or music on."],
  ["again", "Again, as if he didn't hear you the first time."],
];
const TAKES = 20;
const WAVE_BARS = 44;
const wake = { data: null, mode: "main", items: [], index: 0, checked: 0, asking: false, saving: null, clips: new Map(), audio: null, teach: null };

function plural(count, one) {
  return `${count} ${count === 1 ? one : `${one}s`}`;
}

async function loadWake() {
  let data;
  try {
    data = await api("/api/wake");
  } catch (error) {
    return; // Home shows the card again with the next refresh
  }
  const changed = JSON.stringify(data) !== JSON.stringify(wake.data);
  wake.data = data;
  renderWakeCard();
  if (changed && wake.mode === "main" && $("#wake-sheet").open) renderWake();
}

function weekScore(board) {
  if (!board || !board.made) return ["Learning starts tonight", "Each night he learns from the day's calls."];
  const week = board.week || {};
  const targets = board.targets || { first_time: 0.95, false_wakes_per_day: 1 };
  const perDay = Number(week.false_wakes_per_day || 0).toFixed(1);
  const calls = week.calls ? `${week.first_time} of ${plural(week.calls, "call")} answered first time` : "No calls this week yet";
  return [
    `${calls} · ${perDay} false wake${perDay === "1.0" ? "" : "s"} a day`,
    `Goal: ${Math.round(targets.first_time * 100)}% first time, at most ${targets.false_wakes_per_day} false wake a day`,
  ];
}

function renderWakeCard() {
  const data = wake.data;
  const [score, goal] = weekScore(data.scoreboard);
  $("#wake-score").textContent = score;
  $("#wake-goal").textContent = goal;
  const waiting = [];
  if (data.to_check) waiting.push(plural(data.to_check, "clip"));
  if (data.proposal && !data.proposal.declined) waiting.push("new model");
  $("#wake-badge").textContent = waiting.join(" · ");
  $("#wake-badge").hidden = !waiting.length;
  $("#wake-card").hidden = false;
}

async function markMissed(button) {
  await run(button, async () => {
    await api("/api/wake/missed", { method: "POST" });
    toast("Got it, he'll learn from it tonight.");
  });
}

async function markFalseWake(button) {
  await run(button, async () => {
    await api("/api/wake/false", { method: "POST" });
    toast("Got it, that wake won't count as a call.");
  });
}

$("#missed").addEventListener("click", (event) => markMissed(event.currentTarget));
$("#false-wake").addEventListener("click", (event) => markFalseWake(event.currentTarget));
$("#wake-open").addEventListener("click", () => openWake());

async function openWake() {
  wake.mode = "main";
  if (!$("#wake-sheet").open) $("#wake-sheet").showModal();
  if (wake.data) renderWake();
  else $("#wake-body").replaceChildren(el("p", { className: "hint" }, "Loading…"));
  const [data] = await Promise.all([
    run(null, () => api("/api/wake")),
    state.people.length ? null : api("/api/people").then(takePeople).catch(() => {}),
  ]);
  if (!data) return;
  wake.data = data;
  renderWakeCard();
  if (wake.mode === "main") renderWake();
}

function renderWake() {
  $("#wake-back").textContent = wake.mode === "main" ? "Close" : "Done";
  if (wake.mode === "check") renderCheck();
  else if (wake.mode === "teach") renderTeach();
  else $("#wake-body").replaceChildren(...wakeMain(wake.data));
}

function leaveWakeMode() {
  stopClip();
  const teach = wake.mode === "teach" ? wake.teach : null;
  if (teach && teach.done) toast(`Thanks! ${plural(teach.done, "call")} recorded for ${teach.person}.`);
  wake.mode = "main";
  wake.clips.clear();
  renderWake();
  $("#wake-body").scrollTop = 0;
  loadWake();
}

$("#wake-back").addEventListener("click", () => (wake.mode === "main" ? $("#wake-sheet").close() : leaveWakeMode()));
$("#wake-sheet").addEventListener("cancel", (event) => {
  if (wake.mode === "main") return;
  event.preventDefault();
  leaveWakeMode();
});
$("#wake-sheet").addEventListener("close", () => {
  stopClip();
  wake.mode = "main";
  wake.clips.clear();
});

function todoCard(iconName, title, text, buttons, extra = null) {
  return el("section", { className: "todo" }, [
    el("div", { className: "todo-head" }, [icon(iconName), el("h4", {}, title)]),
    text ? el("p", {}, text) : null,
    extra,
    buttons.length ? el("div", { className: "buttons-row" }, buttons) : null,
  ]);
}

function wakeAction(button, path, done) {
  return run(button, async () => {
    const result = await api(path, { method: "POST" });
    toast(result.message || done);
    await loadWake();
  });
}

function wakeMain(data) {
  const parts = [];
  if (!data.to_check && !data.proposal) parts.push(el("p", { className: "hint lead" }, "Nothing to check today."));
  if (data.to_check) {
    const go = el("button", { className: "pill sun small", type: "button" }, "Check now");
    go.addEventListener("click", () => startCheck(go));
    // About 10 s a clip; they can be checked a few at a time through the day.
    const minutes = Math.max(1, Math.round((data.to_check * 10) / 60));
    const time = minutes === 1 ? "About a minute" : `About ${minutes} minutes, a few at a time is fine`;
    parts.push(todoCard("ear", `${plural(data.to_check, "clip")} to check`, `${time}: did someone say his name, and to him or about him?`, [go]));
  }
  if (data.proposal) {
    const s = data.proposal.summary || {};
    const row = (label, before, after) => el("li", {}, [el("span", { className: "label" }, label), el("span", { className: "before" }, before), icon("right"), el("b", {}, after)]);
    const compare = el("ul", { className: "compare" }, [
      row("Calls caught", `${s.live_caught} of ${s.calls}`, `${s.shadow_caught} of ${s.calls}`),
      row("False fires a day", Number(s.live_fires_per_day || 0).toFixed(1), Number(s.shadow_fires_per_day || 0).toFixed(1)),
    ]);
    const keep = el("button", { className: "pill ghost small", type: "button" }, "Keep current");
    keep.addEventListener("click", () => wakeAction(keep, "/api/wake/keep", "Kept the current model."));
    const go = el("button", { className: "pill sun small", type: "button" }, "Switch");
    go.addEventListener("click", () => wakeAction(go, "/api/wake/switch", "Switched."));
    const declined = Boolean(data.proposal.declined);
    parts.push(todoCard(
      "spark",
      declined ? "You kept the current model" : "A better wake model is ready",
      declined
        ? "The new one keeps listening quietly and asks again if it gets better."
        : `${s.days === 1 ? "Yesterday's" : `The last ${s.days} days'`} calls, with the current model and the new one:`,
      declined ? [go] : [keep, go],
      compare,
    ));
  }
  if (data.undo) {
    const undo = el("button", { className: "pill soft small", type: "button" }, "Undo");
    undo.addEventListener("click", () => wakeAction(undo, "/api/wake/undo", "Switched back."));
    parts.push(todoCard(
      "refresh",
      `${personFor(data.undo.who)} switched to a new model ${ago(data.undo.at)}`,
      `If he hears you worse, undo it until ${shortDate(data.undo.until)}.`,
      [undo],
    ));
  }

  const recorded = Object.entries(data.recordings || {});
  const teach = el("button", { className: "pill soft small", type: "button" }, [icon("mic"), "Start"]);
  teach.addEventListener("click", () => startTeach());
  parts.push(todoCard(
    "mic",
    "Teach Reachy your voice",
    recorded.length
      ? recorded.map(([name, made]) => `${name}: ${plural(made.count, "call")}, ${ago(made.last)}`).join(" · ")
      : "Each person calls him about 20 times around the room. Two minutes each.",
    [teach],
  ));

  parts.push(...wakeScore(data));
  parts.push(el("h3", { className: "section-title" }, "Reminder"), reminderSetting(data.reminder));
  return parts;
}

function rates(rows, target) {
  return el("ul", { className: "breakdown rates" }, rows.map((row) => {
    const meter = el("span", { className: "meter" }, [el("i"), el("b")]);
    meter.firstChild.style.width = `${row.calls ? (row.first / row.calls) * 100 : 0}%`;
    meter.lastChild.style.left = `${target * 100}%`;
    return el("li", {}, [
      el("span", { className: "what" }, [row.label, row.detail ? el("small", {}, row.detail) : null]),
      el("span", { className: "amount" }, [
        row.calls ? `${row.first} of ${row.calls}` : "No calls",
        row.calls ? el("small", {}, `${Math.round((row.first / row.calls) * 100)}% first time`) : null,
      ]),
      meter,
    ]);
  }));
}

function wakeScore(data) {
  const board = data.scoreboard || {};
  const parts = [el("h3", { className: "section-title" }, "This week")];
  const [score, goal] = weekScore(board);
  parts.push(el("div", { className: "wake-week" }, [el("b", {}, score), el("span", {}, board.made ? goal : "The first score comes in the morning.")]));
  const mentions = (board.week || {}).mentions;
  if (mentions) parts.push(el("p", { className: "hint" }, `You talked about him ${plural(mentions, "time")}; he spoke up on ${board.week.spoke_about || 0}.`));
  const target = (board.targets || {}).first_time || 0.95;
  const conditions = Object.entries(board.by_condition || {}).filter(([, counts]) => counts.calls);
  if (conditions.length) {
    parts.push(el("h3", { className: "section-title" }, "By what was going on"));
    parts.push(rates(conditions.map(([key, counts]) => ({ label: CONDITIONS[key] || key, first: counts.first_time, calls: counts.calls })), target));
  }
  const days = (board.days || []).slice(-7).reverse();
  if (days.length) {
    parts.push(el("h3", { className: "section-title" }, "By day"));
    parts.push(rates(days.map((day) => ({
      label: dayLabel(new Date(`${day.day}T12:00`)),
      detail: plural(day.false_wakes, "false wake"),
      first: day.first_time,
      calls: day.calls,
    })), target));
  }

  const model = (role, detail, numbers, record) => {
    const named = numbers || record;
    if (!named) return null;
    return el("li", {}, [
      el("span", { className: "what" }, [role, el("small", {}, `${named.name}. ${detail}`)]),
      el("span", { className: "amount" }, numbers && numbers.calls !== undefined
        ? [`Heard ${numbers.calls_caught} of ${numbers.calls}`, el("small", {}, `${Number(numbers.fires_per_day || 0).toFixed(1)} fires a day`)]
        : el("small", {}, "No numbers yet")),
    ]);
  };
  const models = [
    model("Live", "Wakes him.", board.live, data.live),
    model("Shadow", "Only listens, never wakes him.", board.shadow, data.shadow),
  ].filter(Boolean);
  if (models.length) parts.push(el("h3", { className: "section-title" }, "Models"), el("ul", { className: "breakdown" }, models));

  if ((data.history || []).length) {
    parts.push(el("h3", { className: "section-title" }, "Switches"));
    parts.push(el("ul", { className: "events" }, data.history.map((entry) => el("li", { className: "event" }, [
      el("span", { className: "badge" }, icon(entry.undo ? "refresh" : "spark")),
      el("span", { className: "event-text" }, [
        el("b", {}, entry.undo ? "Went back to the previous model" : "Switched to a new model"),
        el("span", {}, `${personFor(entry.who)}, ${(entry.to || {}).name || ""}`),
      ]),
      el("time", { dateTime: entry.at }, shortDate(entry.at)),
    ]))));
  }
  return parts;
}

function reminderSetting(value) {
  const on = value !== "off";
  const toggle = el("button", { className: "switch", type: "button", role: "switch", ariaLabel: "Daily reminder" });
  toggle.setAttribute("aria-checked", String(on));
  const time = el("input", { type: "time", value: on ? value : "19:30", required: true, ariaLabel: "Reminder time" });
  const save = (next) => run(toggle, async () => {
    await api("/api/settings", { method: "PUT", body: { changes: { WAKE_REMINDER_TIME: next } } });
    wake.data.reminder = next;
    renderWake();
    toast(next === "off" ? "No more wake word reminders." : `Reminder at ${next}, when something's waiting.`);
  });
  toggle.addEventListener("click", () => save(on ? "off" : time.value || "19:30"));
  time.addEventListener("change", () => time.value && save(time.value));
  return el("div", { className: "wake-reminder" }, settingRow({
    iconName: "bell", label: "Daily reminder", sub: "Only when something's waiting, never in quiet hours", control: toggle,
    body: on ? time : null,
  }));
}

// Checking clips: one card at a time, played as it comes in; swipe right for yes, left for no, down to skip.
// A yes to "did someone say his name?" then asks whether it was said to him or about him.
// Back takes the last answer back and shows that clip again, as far back as the clips answered from this list.

async function startCheck(button) {
  const payload = await run(button, () => api("/api/wake/queue"));
  if (!payload) return;
  const checked = payload.checked || [];
  Object.assign(wake, { mode: "check", items: [...checked, ...payload.items], index: checked.length, checked: 0 });
  renderWake();
}

function answerLabel(item) {
  return { call: item.follow_up ? "To him" : "Yes", mention: "About him", not_call: "No", unsure: "Not sure" }[item.answer];
}

async function goBack(button) {
  const previous = wake.items[wake.index - 1];
  if (!previous) return;
  const taken = await run(button, async () => {
    await wake.saving;
    return api("/api/wake/take-back", { method: "POST", body: { item: previous.id } });
  });
  if (!taken || wake.mode !== "check") return;
  if (previous.counted) wake.checked -= 1;
  previous.counted = false;
  wake.index -= 1;
  renderCheck();
}

function backButton() {
  const back = el("button", { className: "text-button", type: "button" }, [icon("left"), "Back"]);
  back.addEventListener("click", () => goBack(back));
  return back;
}

function clipBuffer(item) {
  if (!wake.clips.has(item.id)) {
    wake.clips.set(item.id, fetch(`/api/wake/clip?item=${encodeURIComponent(item.id)}`).then((response) => {
      if (!response.ok) throw new Error("That clip is gone.");
      return response.arrayBuffer();
    }));
  }
  return wake.clips.get(item.id);
}

// The loudest sample in each slice of a 16-bit WAV, scaled to the loudest slice: shows where in the clip the voice is.
function peaks(buffer, count) {
  const view = new DataView(buffer);
  let offset = 12;
  let channels = 1;
  while (offset + 8 <= view.byteLength) {
    const id = String.fromCharCode(...new Uint8Array(buffer, offset, 4));
    const size = view.getUint32(offset + 4, true);
    if (id === "fmt ") channels = view.getUint16(offset + 10, true) || 1;
    if (id === "data") {
      const samples = Math.floor(Math.min(size, view.byteLength - offset - 8) / 2);
      const slice = Math.max(1, Math.floor(samples / count));
      const levels = Array.from({ length: count }, (_, bar) => {
        let top = 0;
        for (let i = bar * slice; i < Math.min(samples, (bar + 1) * slice); i += channels) {
          top = Math.max(top, Math.abs(view.getInt16(offset + 8 + i * 2, true)));
        }
        return top;
      });
      const loudest = Math.max(...levels, 1);
      return levels.map((level) => Math.max(0.08, level / loudest));
    }
    offset += 8 + size + (size % 2);
  }
  return [];
}

function stopClip() {
  const playing = wake.audio;
  wake.audio = null;
  if (!playing) return;
  playing.element.pause();
  cancelAnimationFrame(playing.frame);
  URL.revokeObjectURL(playing.url);
}

async function playClip(item, bars) {
  stopClip();
  let buffer;
  try {
    buffer = await clipBuffer(item);
  } catch (error) {
    toast(error.message, "bad");
    return;
  }
  if (wake.mode !== "check" || wake.items[wake.index] !== item) return;
  const heights = peaks(buffer, bars.length);
  bars.forEach((bar, index) => bar.style.setProperty("--h", heights[index] ?? 0.08));
  // Played from memory and never saved: the clip leaves no copy on the phone.
  const url = URL.createObjectURL(new Blob([buffer], { type: "audio/wav" }));
  const element = new Audio(url);
  const playing = { element, url, frame: 0 };
  wake.audio = playing;
  const draw = () => {
    const played = element.duration ? element.currentTime / element.duration : 0;
    bars.forEach((bar, index) => bar.classList.toggle("on", (index + 0.5) / bars.length <= played));
    if (!element.paused && wake.audio === playing) playing.frame = requestAnimationFrame(draw);
  };
  element.addEventListener("play", () => (playing.frame = requestAnimationFrame(draw)));
  element.addEventListener("ended", () => bars.forEach((bar) => bar.classList.add("on")));
  element.play().catch(() => toast("Tap the play button to hear it.", "bad"));
}

function renderCheck() {
  stopClip();
  wake.asking = false;
  const body = $("#wake-body");
  const item = wake.items[wake.index];
  if (!item) {
    const close = el("button", { className: "pill sun", type: "button" }, "Close");
    close.addEventListener("click", () => leaveWakeMode());
    body.replaceChildren(el("div", { className: "clip-done" }, [
      el("span", { className: "done-tick" }, icon("check")),
      el("h2", {}, `Done: ${wake.checked} checked.`),
      el("p", {}, "Reachy learns from these tonight."),
      close,
      wake.items.length ? backButton() : null,
    ]));
    return;
  }
  const bars = Array.from({ length: WAVE_BARS }, () => el("i"));
  const replay = el("button", { className: "round soft", type: "button", ariaLabel: "Play again" }, icon("replay"));
  replay.addEventListener("click", () => playClip(item, bars));
  const card = el("div", { className: "clip-card" }, [
    el("span", { className: "swipe-tag yes" }, "Yes"),
    el("span", { className: "swipe-tag no" }, "No"),
    el("p", { className: "clip-count" }, `${wake.index + 1} of ${wake.items.length}`),
    el("h2", { className: "clip-question" }, item.question),
    el("div", { className: "wave", ariaHidden: "true" }, bars),
    el("div", { className: "clip-tools" }, [el("span", {}, `${item.seconds} s`), replay]),
  ]);
  swipeable(card);
  const yes = el("button", { className: "pill sun big", type: "button" }, "Yes");
  yes.addEventListener("click", () => sayYes());
  body.replaceChildren(el("div", { className: "clip-stage" }, [
    card,
    el("div", { className: "clip-answers" }, [answerButton("No", "pill soft big", "not_call"), yes]),
    el("div", { className: "clip-extra" }, [
      wake.index > 0 ? backButton() : el("span"),
      answerButton("Not sure", "text-button", "unsure"),
    ]),
    el("p", { className: "hint center clip-hint" },
      item.answer ? `You said: ${answerLabel(item)}. Answer again.` : "Swipe right for yes, left for no."),
  ]));
  playClip(item, bars);
  const next = wake.items[wake.index + 1];
  if (next) clipBuffer(next).catch(() => {});
}

function answerButton(label, className, value) {
  const button = el("button", { className, type: "button" }, label);
  button.addEventListener("click", () => answerClip(value));
  return button;
}

// Said to him or about him, his name either way: he should wake for both, and only answer the first.
function sayYes() {
  const item = wake.items[wake.index];
  if (!item || wake.asking) return;
  if (!item.follow_up) {
    answerClip("call");
    return;
  }
  wake.asking = true;
  $(".clip-question").textContent = "To him or about him?";
  $(".clip-answers").replaceChildren(answerButton("About him", "pill soft big", "mention"), answerButton("To him", "pill sun big", "call"));
  $(".clip-hint").textContent = "About him: you were talking about Reachy, not to him.";
}

function answerClip(answer) {
  const item = wake.items[wake.index];
  const card = $(".clip-card");
  if (!item || !card || card.classList.contains("gone")) return;
  stopClip();
  card.classList.add("gone", { call: "out-right", mention: "out-right", not_call: "out-left", unsure: "out-down" }[answer]);
  item.answer = answer;
  item.counted = answer !== "unsure";
  if (item.counted) wake.checked += 1;
  wake.clips.delete(item.id);
  wake.saving = api("/api/wake/answer", { method: "POST", body: { item: item.id, answer } }).catch((error) => toast(error.message, "bad"));
  setTimeout(() => {
    wake.index += 1;
    if (wake.mode === "check") renderCheck();
  }, 220);
}

function swipeable(card) {
  let start = null;
  const settle = () => {
    start = null;
    card.classList.remove("dragging");
    card.style.transform = "";
    card.style.setProperty("--yes", 0);
    card.style.setProperty("--no", 0);
  };
  card.addEventListener("pointerdown", (event) => {
    if (event.target.closest("button")) return;
    start = { x: event.clientX, y: event.clientY };
    card.classList.add("dragging");
    card.setPointerCapture(event.pointerId);
  });
  card.addEventListener("pointermove", (event) => {
    if (!start) return;
    const dx = event.clientX - start.x;
    const dy = Math.max(0, event.clientY - start.y);
    card.style.transform = `translate(${dx}px, ${dy * 0.5}px) rotate(${dx / 18}deg)`;
    card.style.setProperty("--yes", Math.min(1, Math.max(0, dx / 90)));
    card.style.setProperty("--no", Math.min(1, Math.max(0, -dx / 90)));
  });
  card.addEventListener("pointerup", (event) => {
    if (!start) return;
    const dx = event.clientX - start.x;
    const dy = event.clientY - start.y;
    settle();
    if (wake.asking) return;
    if (dx > 90) sayYes();
    else if (dx < -90) answerClip("not_call");
    else if (dy > 110 && Math.abs(dx) < 60) answerClip("unsure");
  });
  card.addEventListener("pointercancel", settle);
}

$("#wake-sheet").addEventListener("keydown", (event) => {
  const answer = { ArrowRight: "yes", ArrowLeft: "not_call", ArrowDown: "unsure" }[event.key];
  if (wake.mode !== "check" || wake.asking || !answer || event.target.closest("input")) return;
  event.preventDefault();
  if (answer === "yes") sayYes();
  else answerClip(answer);
});

// Teaching his name: Reachy records each call on his own microphones while the phone shows what to do.

function startTeach() {
  wake.mode = "teach";
  wake.teach = { person: "", other: false, started: false, done: 0, step: 0, note: "", tone: "", level: null, busy: false };
  renderWake();
}

function renderTeach() {
  const teach = wake.teach;
  const body = $("#wake-body");
  if (!teach.started) {
    const start = el("button", { className: "pill sun big wide", type: "button", disabled: !teach.person.trim() }, "Start");
    start.addEventListener("click", () => {
      teach.person = teach.person.trim();
      teach.started = true;
      renderTeach();
    });
    const chip = (label, picked, pick) => {
      const button = el("button", { className: `chip ${picked ? "on" : ""}`, type: "button" }, label);
      button.setAttribute("aria-pressed", String(picked));
      button.addEventListener("click", () => {
        pick();
        renderTeach();
        $("#teach-name")?.focus();
      });
      return button;
    };
    const names = [...new Set(state.people.map((person) => person.name))];
    const name = el("input", { id: "teach-name", className: "teach-name", maxLength: 60, placeholder: "Their name", autocomplete: "off", ariaLabel: "Their name", value: teach.other ? teach.person : "" });
    name.addEventListener("input", () => {
      teach.person = name.value;
      start.disabled = !teach.person.trim();
    });
    body.replaceChildren(
      el("h2", { className: "teach-title" }, "Who's calling him?"),
      el("div", { className: "chips" }, [
        ...names.map((each) => chip(each, !teach.other && teach.person === each, () => Object.assign(teach, { person: each, other: false }))),
        chip("Someone else", teach.other, () => Object.assign(teach, { person: "", other: true })),
      ]),
      teach.other ? name : null,
      el("p", { className: "hint" }, "Reachy records on his own microphones, not the phone's. Kids too: hold the phone for them."),
      start,
    );
    return;
  }
  const [key, prompt] = PROMPTS[teach.step % PROMPTS.length];
  const enough = teach.done >= TAKES;
  const ready = el("button", { className: "pill sun big wide", type: "button", disabled: teach.busy }, teach.busy ? "Listening…" : enough ? "One more" : "Ready");
  ready.addEventListener("click", () => takeOne(key));
  const level = el("div", { className: "level", role: "img", ariaLabel: "How loud he heard it" }, el("i"));
  level.firstChild.style.width = teach.level === null ? "0%" : `${Math.max(4, Math.min(100, ((teach.level + 60) / 60) * 100))}%`;
  const finished = el("button", { className: "pill ghost wide", type: "button" }, "Done");
  finished.addEventListener("click", () => leaveWakeMode());
  const note = teach.busy ? "Listening… call him now." : teach.note;
  body.replaceChildren(
    el("div", { className: `take ${teach.busy ? "listening" : ""}` }, [
      el("p", { className: "take-count" }, `${teach.person} · ${teach.done} of ${TAKES}`),
      el("h2", { className: "take-prompt" }, enough ? "That's 20. Thank you!" : prompt),
      level,
      el("p", { className: `take-note ${teach.busy ? "" : teach.tone}`, role: "status" }, [teach.tone === "good" && !teach.busy ? icon("check") : null, note]),
      ready,
    ]),
    el("p", { className: "hint center" }, "Tap Ready, then call him. He won't answer while he records."),
    finished,
  );
}

async function takeOne(key) {
  const teach = wake.teach;
  teach.busy = true;
  renderTeach();
  try {
    const result = await api("/api/wake/take", { method: "POST", body: { person: teach.person, prompt: key } });
    teach.level = typeof result.level_db === "number" ? result.level_db : null;
    if (result.ok) {
      teach.done += 1;
      teach.step += 1;
      Object.assign(teach, { note: `${teach.done} of ${TAKES}`, tone: "good" });
    } else {
      const note = result.reason === "too_long" ? "That ran long. Again, just the call?" : "Didn't catch that. Again, a bit louder?";
      Object.assign(teach, { note, tone: "bad" });
    }
  } catch (error) {
    Object.assign(teach, { note: error.message, tone: "bad" });
  } finally {
    teach.busy = false;
    if (wake.mode === "teach" && wake.teach === teach) renderTeach();
  }
}

// Notifications ---------------------------------------------------------------------------------

function pushSupported() {
  return "serviceWorker" in navigator && "PushManager" in window && "Notification" in window;
}

async function showPushState() {
  const toggle = $("#push-on");
  if (!pushSupported()) {
    toggle.disabled = true;
    $("#push-hint").textContent = "Install the app to get notifications.";
    return;
  }
  const registration = await navigator.serviceWorker.ready;
  const subscription = await registration.pushManager.getSubscription();
  // Reachy forgets a phone the push service said was expired; telling it again keeps the two in step.
  if (subscription && !showPushState.synced) {
    showPushState.synced = true;
    api("/api/push/subscribe", { method: "POST", body: subscription.toJSON() }).catch(() => {});
  }
  toggle.setAttribute("aria-checked", String(Boolean(subscription)));
  $("#push-test").hidden = !subscription;
  if (Notification.permission === "denied") $("#push-hint").textContent = "Blocked. Allow notifications for this app in Android settings.";
}

function keyBytes(base64url) {
  const padded = (base64url + "===".slice((base64url.length + 3) % 4)).replace(/-/g, "+").replace(/_/g, "/");
  return Uint8Array.from(atob(padded), (c) => c.charCodeAt(0));
}

$("#push-on").addEventListener("click", (event) =>
  run(event.currentTarget, async () => {
    const registration = await navigator.serviceWorker.ready;
    const current = await registration.pushManager.getSubscription();
    if (current) {
      await api("/api/push/unsubscribe", { method: "POST", body: { endpoint: current.endpoint } });
      await current.unsubscribe();
      toast("Notifications off.");
    } else {
      if ((await Notification.requestPermission()) !== "granted") throw new Error("Notifications are blocked for this app.");
      await subscribePush(registration);
      toast("Notifications on.");
    }
    await showPushState();
  })
);

async function subscribePush(registration) {
  const { key } = await api("/api/push/key");
  const subscription = await registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: keyBytes(key) });
  await api("/api/push/subscribe", { method: "POST", body: subscription.toJSON() });
  return subscription;
}

$("#push-test").addEventListener("click", (event) =>
  run(event.currentTarget, async () => {
    const registration = await navigator.serviceWorker.ready;
    let subscription = await registration.pushManager.getSubscription();
    if (!subscription) throw new Error("Turn notifications on first.");
    await api("/api/push/subscribe", { method: "POST", body: subscription.toJSON() });
    let result = await api("/api/push/test", { method: "POST", body: { endpoint: subscription.endpoint } });
    if (result.gone) {
      // The push service retired this phone's subscription; a fresh one replaces it.
      await subscription.unsubscribe();
      subscription = await subscribePush(registration);
      result = await api("/api/push/test", { method: "POST", body: { endpoint: subscription.endpoint } });
    }
    if (result.delivered) toast("Sent. It should arrive in a few seconds.");
    else toast("Google's push service didn't take it. Turn notifications off and on, then try again.", "bad");
  })
);

// People ----------------------------------------------------------------------------------------

function faceById(id) {
  return state.faces.find((face) => face.id === id);
}

function photoUrl(face, photo) {
  return `/api/faces/photo?person_id=${encodeURIComponent(face.id)}&photo=${encodeURIComponent(photo)}`;
}

function avatar(name, faceId, size = "") {
  const face = faceById(faceId);
  const box = el("div", { className: `avatar ${size}` });
  box.style.setProperty("--hue", hue(name || "?"));
  if (face && face.photos.length) box.append(el("img", { src: photoUrl(face, face.photos[face.photos.length - 1]), alt: "", loading: "lazy" }));
  else box.textContent = (name || "?").trim().slice(0, 1).toUpperCase() || "?";
  return box;
}

function takePeople(payload) {
  state.people = payload.people;
  state.versions = payload.versions;
  state.shared = payload.shared;
  state.faces = payload.faces || [];
  state.facesAvailable = payload.faces !== null;
}

async function loadPeople() {
  const payload = await run(null, () => api("/api/people"));
  if (!payload) return;
  takePeople(payload);
  renderPeople();
  loadGroups();
}

async function loadGroups() {
  try {
    const payload = await api("/api/groups");
    // WhatsApp can take a moment to list a group just created here.
    const created = state.created.filter((group) => !payload.groups.some((g) => g.id === group.id));
    state.groups = [...payload.groups, ...created];
    state.number = payload.number || "";
    state.groupsError = "";
  } catch (error) {
    state.groups = state.groups || [];
    state.groupsError = error.message;
  }
  if (state.draft) renderGroups();
}

function renderPeople() {
  const list = $("#people");
  const sorted = state.people.map((person, index) => ({ person, index }))
    .sort((a, b) => a.person.name.localeCompare(b.person.name, undefined, { sensitivity: "base" }));
  list.replaceChildren(...sorted.map(({ person, index }) => {
    const cap = (on, iconName, label) => el("span", { className: `cap ${on ? "on" : ""}`, title: label, ariaLabel: label, role: "img" }, icon(iconName));
    const tile = el("button", { className: "tile", type: "button" }, [
      avatar(person.name, person.face),
      el("span", { className: "name" }, person.name),
      el("span", { className: "caps" }, [
        cap(person.face, "face", person.face ? "Knows their face" : "Face not added"),
        cap(person.phone, "phone", person.phone ? "WhatsApp calls" : "No calls"),
        cap(person.chat, "chat", person.chat ? "Gets voice notes and photos" : "No voice notes"),
      ]),
    ]);
    tile.addEventListener("click", () => openPerson(index));
    return el("li", {}, tile);
  }));
  if (!state.people.length) {
    list.replaceChildren(el("li", { className: "empty" }, [icon("people"), el("p", {}, "Add the people Reachy should know.")]));
  }
  const notice = $("#shared-names");
  notice.hidden = !state.shared.length;
  notice.replaceChildren(icon("alert"), el("span", {}, state.shared.map((s) =>
    `“${s.said}” could mean ${s.people.join(" or ")}, so Reachy won't know who you mean.`).join(" ")));
}

function openPerson(index) {
  const person = index === null ? { name: "", say: [], chat: "", phone: "", face: "" } : state.people[index];
  state.editing = index;
  state.draft = { ...person, say: [...person.say] };
  state.creatingGroup = false;
  const form = $("#person-form");
  form.name.value = person.name;
  form.phone.value = person.phone;
  $("#person-title").textContent = index === null ? "New person" : "";
  $("#person-delete").hidden = index === null;
  $("#person-delete").querySelector("span").textContent = index === null ? "Remove" : `Remove ${person.name}`;
  $("#person-error").hidden = true;
  $("#face-note").hidden = true;
  renderDraft();
  showPersonMemories(person);
  $("#person-sheet").showModal();
  $(".sheet-body").scrollTop = 0;
  if (index === null) form.name.focus();
  loadGroups();
}

function renderDraft() {
  $("#person-avatar").replaceWith(Object.assign(avatar(state.draft.name, state.draft.face, "xl"), { id: "person-avatar" }));
  renderFace();
  renderGroups();
  renderSay();
}

function faceOnlyCards() {
  return state.people.filter((p, i) => i !== state.editing && p.face && !p.chat && !p.phone);
}

function renderFace() {
  const draft = state.draft;
  const strip = $("#face-strip");
  $("#face-off").hidden = state.facesAvailable;
  strip.hidden = !state.facesAvailable;
  const face = faceById(draft.face);
  const photos = face ? face.photos.map((photo) => {
    const remove = el("button", { type: "button", ariaLabel: "Delete this photo" }, icon("x"));
    remove.addEventListener("click", async () => {
      if (!(await ask({ title: "Delete this photo?", yes: "Delete", danger: true }))) return;
      run(remove, async () => {
        const result = await api("/api/faces/forget-photo", { method: "POST", body: { person_id: face.id, photo } });
        if (!result.person) draft.face = "";
        await refreshFaces();
      });
    });
    return el("div", { className: "face" }, [el("img", { src: photoUrl(face, photo), alt: "" }), remove]);
  }) : [];
  const upload = el("button", { className: "add-face", type: "button" }, [icon("image"), "Photos"]);
  upload.addEventListener("click", () => $("#face-upload").click());
  const camera = el("button", { className: "add-face", type: "button" }, [icon("camera"), "Reachy's camera"]);
  camera.addEventListener("click", () => enrollFromCamera(camera));
  strip.replaceChildren(...photos, upload, camera);

  const candidates = draft.face ? [] : faceOnlyCards();
  $("#face-link").hidden = !state.facesAvailable || !candidates.length;
  $("#face-link-chips").replaceChildren(...candidates.map((card) => {
    const chip = el("button", { className: "chip", type: "button" }, [avatar(card.name, card.face, "sm"), card.name]);
    chip.addEventListener("click", () => {
      draft.face = card.face;
      draft.linkedFrom = card.name;
      if (!draft.name.trim()) {
        draft.name = card.name;
        $("#person-form").name.value = card.name;
      }
      renderDraft();
    });
    return chip;
  }));
}

async function refreshFaces() {
  const payload = await api("/api/people");
  state.faces = payload.faces || [];
  state.facesAvailable = payload.faces !== null;
  state.versions = payload.versions;
  state.people = payload.people;
  if (state.editing !== null && state.people[state.editing] === undefined) state.editing = null;
  renderDraft();
}

function faceName() {
  const face = faceById(state.draft.face);
  const name = face ? face.name : state.draft.name.trim();
  if (!name) throw new Error("Type their name first.");
  return name;
}

// Cropping: the box is kept as fractions of the photo, so it maps straight onto the full-size image.
const crop = { box: null, resolve: null, drag: null, url: null, anyway: false };
const CROP_MIN = 0.08;

function placeCropBox() {
  const box = $("#crop-box");
  const { x, y, w, h } = crop.box;
  Object.assign(box.style, { left: `${x * 100}%`, top: `${y * 100}%`, width: `${w * 100}%`, height: `${h * 100}%` });
}

function loadCropImage(file) {
  return new Promise((resolve, reject) => {
    const image = $("#crop-image");
    if (crop.url) URL.revokeObjectURL(crop.url);
    crop.url = URL.createObjectURL(file);
    image.onload = () => {
      // A centred square a little over half the shorter side, as a starting point around one face.
      const side = 0.6 * Math.min(image.naturalWidth, image.naturalHeight);
      const w = side / image.naturalWidth;
      const h = side / image.naturalHeight;
      crop.box = { x: (1 - w) / 2, y: (1 - h) / 2, w, h };
      placeCropBox();
      resolve();
    };
    image.onerror = () => reject(new Error("That photo couldn't be read."));
    image.src = crop.url;
  });
}

function showCropProblem(text) {
  const problem = $("#crop-problem");
  problem.textContent = text || "";
  problem.hidden = !text;
  $("#crop-use").textContent = crop.anyway ? "Use anyway" : "Use this";
}

// Shows one photo to crop; resolves with its JPEG once Reachy says it would work, or with "skip" or "cancel".
function cropPhoto(file, index, total, name) {
  return new Promise((resolve, reject) => {
    crop.anyway = false;
    showCropProblem("");
    $("#crop-title").textContent = total > 1 ? `Photo ${index + 1} of ${total}` : "";
    loadCropImage(file).catch(() => showCropProblem("This photo couldn't be read. Pick another one."));
    crop.resolve = async (choice) => {
      if (choice === "skip" || choice === "cancel") {
        crop.resolve = null;
        resolve(choice);
        return;
      }
      if (!$("#crop-image").naturalWidth) return;
      const jpeg = cropToJpeg($("#crop-image"), choice === "whole" ? null : crop.box);
      const verdict = crop.anyway ? { ok: true } : await checkFacePhoto(name, jpeg);
      if (verdict.ok) {
        crop.resolve = null;
        resolve(jpeg);
        return;
      }
      crop.anyway = verdict.problem === "someone_else";
      showCropProblem(CROP_PROBLEMS[verdict.problem]?.(verdict.detail, name) || "Reachy can't use this one. Try another photo.");
    };
    if (!$("#crop-sheet").open) $("#crop-sheet").showModal();
  });
}

const CROP_PROBLEMS = {
  no_face: () => "Reachy can't see a whole face here. Make the box bigger, or pick another photo.",
  several_faces: () => "There's more than one face in the box. Make it smaller, around just them.",
  unreadable: () => "This photo couldn't be read. Pick another one.",
  someone_else: (other, name) => `This looks like ${other}, not ${name}. Move the box, or use it anyway.`,
};

async function checkFacePhoto(name, jpeg) {
  const button = $("#crop-use");
  const label = button.textContent;
  for (const each of document.querySelectorAll(".crop-actions button")) each.disabled = true;
  button.textContent = "Checking…";
  try {
    return await api("/api/faces/check", { method: "POST", body: { name, photo: jpeg } });
  } catch (error) {
    return { ok: true }; // can't check now: the upload checks again
  } finally {
    for (const each of document.querySelectorAll(".crop-actions button")) each.disabled = false;
    button.textContent = label;
  }
}

$("#crop-replace").addEventListener("change", (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  crop.anyway = false;
  showCropProblem("");
  loadCropImage(file).catch(() => showCropProblem("This photo couldn't be read. Pick another one."));
});
$("#crop-another").addEventListener("click", () => $("#crop-replace").click());

// Reachy refuses a face that touches the photo's edge, so a box drawn tight around a face gets some room added.
const CROP_ROOM = 0.15;

function cropToJpeg(image, box) {
  let area = { x: 0, y: 0, w: 1, h: 1 };
  if (box) {
    const x = Math.max(0, box.x - box.w * CROP_ROOM);
    const y = Math.max(0, box.y - box.h * CROP_ROOM);
    area = { x, y, w: Math.min(1, box.x + box.w * (1 + CROP_ROOM)) - x, h: Math.min(1, box.y + box.h * (1 + CROP_ROOM)) - y };
  }
  const sx = area.x * image.naturalWidth;
  const sy = area.y * image.naturalHeight;
  const sw = area.w * image.naturalWidth;
  const sh = area.h * image.naturalHeight;
  // Small crops are enlarged a little so the face finder has enough to work with.
  const scale = Math.min(1280 / Math.max(sw, sh), Math.max(1, 480 / Math.max(sw, sh)));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(sw * scale);
  canvas.height = Math.round(sh * scale);
  const context = canvas.getContext("2d");
  context.imageSmoothingQuality = "high";
  context.drawImage(image, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.9).split(",")[1];
}

$("#crop-use").addEventListener("click", () => crop.resolve?.("box"));
$("#crop-whole").addEventListener("click", () => crop.resolve?.("whole"));
$("#crop-skip").addEventListener("click", () => crop.resolve?.("skip"));
$("#crop-cancel").addEventListener("click", () => crop.resolve?.("cancel"));
$("#crop-sheet").addEventListener("cancel", (event) => {
  event.preventDefault();
  crop.resolve?.("cancel");
});

$("#crop-frame").addEventListener("pointerdown", (event) => {
  const handle = event.target.closest("[data-handle]");
  if (!handle && !event.target.closest("#crop-box")) return;
  event.preventDefault();
  const frame = $("#crop-frame").getBoundingClientRect();
  crop.drag = { handle: handle ? handle.dataset.handle : "move", x: event.clientX, y: event.clientY, start: { ...crop.box }, frame };
  $("#crop-frame").setPointerCapture(event.pointerId);
});

$("#crop-frame").addEventListener("pointermove", (event) => {
  const drag = crop.drag;
  if (!drag) return;
  const dx = (event.clientX - drag.x) / drag.frame.width;
  const dy = (event.clientY - drag.y) / drag.frame.height;
  const s = drag.start;
  let { x, y, w, h } = s;
  if (drag.handle === "move") {
    x = Math.min(Math.max(0, s.x + dx), 1 - s.w);
    y = Math.min(Math.max(0, s.y + dy), 1 - s.h);
  } else {
    const right = s.x + s.w;
    const bottom = s.y + s.h;
    if (drag.handle.includes("w")) x = Math.min(Math.max(0, s.x + dx), right - CROP_MIN);
    if (drag.handle.includes("n")) y = Math.min(Math.max(0, s.y + dy), bottom - CROP_MIN);
    w = drag.handle.includes("w") ? right - x : Math.min(Math.max(CROP_MIN, s.w + dx), 1 - s.x);
    h = drag.handle.includes("n") ? bottom - y : Math.min(Math.max(CROP_MIN, s.h + dy), 1 - s.y);
  }
  crop.box = { x, y, w, h };
  placeCropBox();
  if (crop.anyway) {
    crop.anyway = false;
    showCropProblem("");
  }
});

for (const name of ["pointerup", "pointercancel"]) {
  $("#crop-frame").addEventListener(name, () => (crop.drag = null));
}

$("#crop-box").addEventListener("keydown", (event) => {
  const step = event.shiftKey ? 0.05 : 0.01;
  const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
  if (!moves[event.key]) return;
  event.preventDefault();
  const [dx, dy] = moves[event.key];
  const b = crop.box;
  crop.box = { ...b, x: Math.min(Math.max(0, b.x + dx), 1 - b.w), y: Math.min(Math.max(0, b.y + dy), 1 - b.h) };
  placeCropBox();
});

$("#face-upload").addEventListener("change", (event) => {
  const files = [...event.target.files].slice(0, 6);
  event.target.value = "";
  if (!files.length) return;
  run(null, async () => {
    const name = faceName();
    const photos = [];
    try {
      for (const [index, file] of files.entries()) {
        const choice = await cropPhoto(file, index, files.length, name);
        if (choice === "cancel") return;
        if (choice !== "skip") photos.push(choice);
      }
    } finally {
      $("#crop-sheet").close();
    }
    if (!photos.length) return;
    const note = $("#face-note");
    note.hidden = true;
    toast(photos.length > 1 ? `Adding ${photos.length} photos…` : "Adding the photo…");
    let result;
    try {
      result = await api("/api/faces/upload", { method: "POST", body: { name, photos } });
    } catch (error) {
      note.className = "face-note bad";
      note.replaceChildren(faceProblem(error.message, photos.length));
      note.hidden = false;
      $("#toast").hidePopover?.();
      return;
    }
    state.draft.face = result.person.id;
    await refreshFaces();
    const skipped = result.skipped || [];
    const added = photos.length - skipped.length;
    toast(added === 1 ? "Photo added." : `${added} photos added.`);
    if (skipped.length) {
      note.className = "face-note";
      note.replaceChildren(skipped.map((reason) => faceProblem(reason, photos.length)).join(" "));
      note.hidden = false;
    }
  });
});

// Reachy's reasons, said the way a person would ("photo 2 has more than one face" and so on).
function faceProblem(reason, total) {
  const text = String(reason || "");
  if (/; /.test(text)) return text.split("; ").map((part) => faceProblem(part, total)).join(" ");
  const photo = text.match(/photo (\d+)/i);
  const which = photo && total > 1 ? `Photo ${photo[1]}` : "The photo";
  if (/uncropped|no clear/i.test(text)) return `${which} wasn't added: Reachy couldn't see a whole face. Give their head a bit more room.`;
  if (/more than one face/i.test(text)) return `${which} wasn't added: it shows more than one face. Crop to just them.`;
  if (/same person/i.test(text)) return `${which} wasn't added: it doesn't look like the same person.`;
  if (/different people/i.test(text)) return "Nothing was added: the photos seem to show different people.";
  if (/already enrolled as/i.test(text)) return `Nothing was added: this face already belongs to ${text.split("as ").pop()}.`;
  if (/could not be read/i.test(text)) return `${which} couldn't be read.`;
  return `Nothing was added: ${text}`;
}

function enrollFromCamera(button) {
  run(button, async () => {
    const name = faceName();
    toast(`Ask ${state.draft.name.trim() || name} to look at Reachy.`);
    const result = await api("/api/faces/enroll", { method: "POST", body: { name } });
    state.draft.face = result.person.id;
    await refreshFaces();
    toast("Face added.");
  });
}

function groupOption({ checked, badge, label, detail, onPick, add = false }) {
  const option = el("button", { className: `option ${add ? "add" : ""}`, type: "button", role: add ? "button" : "radio" }, [
    el("span", { className: "group-badge" }, icon(badge)),
    el("span", { className: "label" }, [label, detail ? el("small", {}, detail) : null]),
    add ? null : el("span", { className: "tick" }, icon("check")),
  ]);
  if (!add) option.setAttribute("aria-checked", String(checked));
  option.addEventListener("click", onPick);
  return option;
}

function renderGroups() {
  const draft = state.draft;
  const pick = (chat) => () => {
    draft.chat = chat;
    renderGroups();
  };
  const options = [groupOption({ checked: !draft.chat, badge: "x", label: "Nowhere", onPick: pick("") })];
  for (const group of state.groups || []) {
    options.push(groupOption({ checked: draft.chat === group.id, badge: "chat", label: group.name, onPick: pick(group.id) }));
  }
  if (draft.chat && state.groups && !state.groups.some((g) => g.id === draft.chat)) {
    options.push(groupOption({ checked: true, badge: "chat", label: "A group Reachy left", detail: "Pick another one", onPick: pick(draft.chat) }));
  }
  const canCreate = state.groups !== null && !state.groupsError && digits(draft.phone).length >= 7;
  if (canCreate) {
    options.push(groupOption({
      badge: "plus", label: `New group with ${draft.name.trim() || "them"}`, add: true,
      onPick: () => {
        state.creatingGroup = true;
        $("#new-group-name").value = `Reachy & ${draft.name.trim() || "family"}`;
        renderGroups();
        $("#new-group-name").focus();
      },
    }));
  }
  $("#group-list").replaceChildren(...options);
  $("#new-group").hidden = !(state.creatingGroup && canCreate);

  const help = $("#group-help");
  if (state.groupsError) {
    help.replaceChildren(state.groupsError);
  } else if (state.groups === null) {
    help.replaceChildren("Loading groups…");
  } else if (state.number) {
    const copy = el("button", { className: "copy", type: "button" }, state.number);
    copy.addEventListener("click", () => navigator.clipboard.writeText(state.number).then(() => toast("Number copied.")).catch(() => {}));
    help.replaceChildren(canCreate ? "Or add Reachy to any WhatsApp group: " : "Add Reachy to a WhatsApp group to see it here: ", copy);
  } else {
    help.replaceChildren(canCreate ? "" : "Add their number to start a new group with them.");
  }
}

$("#new-group-create").addEventListener("click", (event) =>
  run(event.currentTarget, async () => {
    const title = $("#new-group-name").value.trim();
    if (!title) throw new Error("Give the group a name.");
    const group = await api("/api/groups", { method: "POST", body: { title, phones: [state.draft.phone] } });
    state.creatingGroup = false;
    state.draft.chat = group.id;
    state.created.push(group);
    state.groups = [...(state.groups || []), group];
    renderGroups();
    toast(`Created “${group.name}”.`);
    loadGroups();
  })
);

function renderSay() {
  const box = $("#say-chips");
  const input = $("#say-input");
  box.replaceChildren(...state.draft.say.map((said, index) => {
    const remove = el("button", { className: "remove", type: "button", ariaLabel: `Remove ${said}` }, icon("x"));
    remove.addEventListener("click", () => {
      state.draft.say.splice(index, 1);
      renderSay();
    });
    return el("span", { className: "chip" }, [said, remove]);
  }), input);
}

function addSaid() {
  const input = $("#say-input");
  for (const part of input.value.split(",")) {
    const said = part.trim();
    if (said && !state.draft.say.some((s) => s.toLowerCase() === said.toLowerCase())) state.draft.say.push(said);
  }
  input.value = "";
  renderSay();
  input.focus();
}

$("#say-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === ",") {
    event.preventDefault();
    addSaid();
  } else if (event.key === "Backspace" && !event.target.value && state.draft.say.length) {
    state.draft.say.pop();
    renderSay();
    $("#say-input").focus();
  }
});
$("#say-input").addEventListener("input", (event) => {
  if (event.target.value.includes(",")) addSaid();
});
$("#say-input").addEventListener("blur", () => {
  if ($("#say-input").value.trim()) addSaid();
});

$("#person-form").name.addEventListener("input", (event) => {
  state.draft.name = event.target.value;
  const current = $("#person-avatar");
  if (!faceById(state.draft.face)) {
    current.textContent = event.target.value.trim().slice(0, 1).toUpperCase() || "?";
    current.style.setProperty("--hue", hue(event.target.value || "?"));
  }
  renderGroups();
});
$("#person-form").phone.addEventListener("input", (event) => {
  state.draft.phone = event.target.value;
  renderGroups();
});

async function savePeople(people) {
  takePeople(await api("/api/people", { method: "PUT", body: { people, versions: state.versions } }));
  renderPeople();
}

$("#person-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const draft = state.draft;
  if ($("#say-input").value.trim()) addSaid();
  const person = { name: draft.name.trim(), say: draft.say, chat: draft.chat, phone: draft.phone.trim(), face: draft.face };
  const error = $("#person-error");
  if (!person.name) {
    error.textContent = "Add their name.";
    error.hidden = false;
    $("#person-form").name.focus();
    return;
  }
  let people = state.people.map((p, i) => (i === state.editing ? person : p));
  if (state.editing === null) people.push(person);
  // A face picked from a face-only card moves here, so that card goes.
  people = people.filter((p) => p === person || !(p.face === person.face && person.face && !p.chat && !p.phone && !p.say.length));
  run($("#person-save"), async () => {
    try {
      await savePeople(people);
      $("#person-sheet").close();
      toast(`${person.name} saved.`);
    } catch (problem) {
      error.textContent = problem.message;
      error.hidden = false;
    }
  });
});

$("#person-cancel").addEventListener("click", () => $("#person-sheet").close());
$("#person-sheet").addEventListener("close", () => (state.draft = null));
$("#add-person").addEventListener("click", () => openPerson(null));

$("#person-delete").addEventListener("click", async (event) => {
  const person = state.people[state.editing];
  const face = faceById(person.face);
  const yes = await ask({
    title: `Remove ${person.name}?`,
    body: face ? "Reachy forgets their face, number and group." : "Reachy won't message or call them any more.",
    yes: "Remove",
    danger: true,
  });
  if (!yes) return;
  const button = event.currentTarget;
  run(button, async () => {
    if (face) await api("/api/faces/forget", { method: "POST", body: { person_id: face.id } });
    const fresh = await api("/api/people");
    takePeople(fresh);
    await savePeople(state.people.filter((p) => p.name !== person.name && !(face && p.face === face.id)));
    $("#person-sheet").close();
    toast(`${person.name} removed.`);
  });
});

// Camera ----------------------------------------------------------------------------------------

async function openCamera() {
  const image = $("#camera");
  const note = $("#camera-note");
  const showNote = (message) => {
    closeCamera();
    note.querySelector("p").textContent = message;
    note.hidden = false;
    $("#live").hidden = true;
  };
  note.hidden = true;
  let status;
  try {
    status = await api("/api/status");
  } catch (error) {
    showNote(error.message);
    return;
  }
  if (currentTab !== "camera") return;
  state.status = status;
  showPrivacy(status.privacy.on);
  const asleep = status.app.running && status.app.sleeping;
  $("#look-up").hidden = !asleep || status.privacy.on;
  $("#camera-hint").hidden = !asleep || status.privacy.on;
  for (const button of document.querySelectorAll("[data-head]")) button.disabled = !status.app.running || status.privacy.on;
  if (!status.app.running) return showNote("Reachy isn't running.");
  if (status.privacy.on) return showNote("Privacy is on, so his camera is off.");
  image.onerror = () => showNote("The camera stopped. Tap to try again.");
  image.onload = () => ($("#live").hidden = false);
  image.src = `/api/camera?t=${Date.now()}`;
  $("#live").hidden = false;
}

function closeCamera() {
  const image = $("#camera");
  image.onerror = null;
  image.onload = null;
  image.removeAttribute("src");
}

$("#camera-note").addEventListener("click", () => openCamera());

for (const button of document.querySelectorAll("[data-head]")) {
  button.addEventListener("click", () =>
    run(null, () => api("/api/head", { method: "POST", body: { direction: button.dataset.head } }))
  );
}

$("#look-up").addEventListener("click", (event) =>
  run(event.currentTarget, async () => {
    await api("/api/look-up", { method: "POST" });
    toast("Head up for two minutes.");
  })
);

// Intercom --------------------------------------------------------------------------------------
// Hear the room through Reachy's mic; hold to talk through his speaker (he chimes first). One phone at a time.

const INTERCOM_RATE = 16000;
const PLAY_LEAD_S = 0.15; // a little buffer against Tailscale's jitter
const PLAY_MAX_BEHIND_S = 0.6; // further behind than this, it skips ahead to stay live
const TALK_CHUNK = 1600; // 100 ms of the phone's voice per message
const TALK_TAIL_MS = 600; // the room stays muted this long after letting go, so you don't hear your own voice back

const MIC_WORKLET = `
class IntercomMic extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) this.port.postMessage(channel.slice(0));
    return true;
  }
}
registerProcessor("intercom-mic", IntercomMic);
`;

// Fun voices Reachy says your words in (made on Reachy, see intercom_voices.py). Remembered on this phone.
const VOICES = [
  ["normal", "Normal"],
  ["robot", "Robot"],
  ["mouse", "Mouse"],
  ["giant", "Giant"],
  ["alien", "Alien"],
  ["echo", "Echo"],
];

function savedVoice() {
  try {
    const name = localStorage.getItem("reachy-intercom-voice");
    return VOICES.some(([key]) => key === name) ? name : "normal";
  } catch (error) {
    return "normal";
  }
}

const intercom = { socket: null, context: null, gain: null, playAt: 0, ready: false, talking: false, heard: true, mutedUntil: 0, mic: null, pending: [], voice: savedVoice() };

function chooseVoice(name) {
  intercom.voice = name;
  try {
    localStorage.setItem("reachy-intercom-voice", name);
  } catch (error) {
    // private mode: it just isn't remembered
  }
  voicesShown();
}

function voicesShown() {
  for (const chip of document.querySelectorAll("#voices .chip")) chip.setAttribute("aria-checked", String(chip.dataset.voice === intercom.voice));
  const cycle = $("#be-reachy-voice");
  const label = VOICES.find(([key]) => key === intercom.voice)[1];
  cycle.textContent = label;
  cycle.setAttribute("aria-label", `Your voice: ${label}. Tap to change.`);
  cycle.classList.toggle("on", intercom.voice !== "normal");
}

$("#voices").append(
  ...VOICES.map(([key, label]) => {
    const chip = el("button", { className: "chip", type: "button", role: "radio" }, label);
    chip.dataset.voice = key;
    chip.addEventListener("click", () => chooseVoice(key));
    return chip;
  })
);
$("#be-reachy-voice").addEventListener("click", () => {
  const at = VOICES.findIndex(([key]) => key === intercom.voice);
  chooseVoice(VOICES[(at + 1) % VOICES.length][0]);
  if (navigator.vibrate) navigator.vibrate(10);
});
voicesShown();

function intercomShown() {
  const listening = Boolean(intercom.socket);
  const button = $("#listen");
  button.setAttribute("aria-pressed", String(listening));
  button.querySelector("span").textContent = !listening ? "Listen" : intercom.ready ? "Listening" : "Connecting…";
  $("#talk").hidden = !listening;
  $("#voices").hidden = !listening;
  for (const talk of document.querySelectorAll(".talk")) {
    talk.disabled = !intercom.ready;
    talk.classList.toggle("on", intercom.talking);
    talk.querySelector("span").textContent = intercom.talking ? "Talking… let go to listen" : "Hold to talk";
  }
}

function startIntercom() {
  if (intercom.socket) return;
  // Made on a tap, so the phone lets it play.
  if (!intercom.context) {
    intercom.context = new AudioContext({ sampleRate: INTERCOM_RATE, latencyHint: "interactive" });
    intercom.gain = intercom.context.createGain();
    intercom.gain.connect(intercom.context.destination);
  }
  intercom.context.resume();
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/intercom`);
  socket.binaryType = "arraybuffer";
  intercom.socket = socket;
  intercom.ready = false;
  intercom.playAt = 0;
  socket.onmessage = (event) => {
    if (typeof event.data !== "string") return playHeard(event.data);
    let message = {};
    try {
      message = JSON.parse(event.data);
    } catch (error) {
      return;
    }
    if (message.error) {
      toast(message.error, "bad");
      stopIntercom();
    } else if (message.ready) {
      intercom.ready = true;
      intercomShown();
    }
  };
  socket.onclose = () => {
    if (intercom.socket !== socket) return;
    if (intercom.ready) toast("The intercom closed.", "bad");
    stopIntercom();
  };
  intercomShown();
}

function stopIntercom() {
  const socket = intercom.socket;
  intercom.socket = null;
  intercom.ready = false;
  intercom.talking = false;
  if (socket && socket.readyState <= WebSocket.OPEN) socket.close();
  if (intercom.mic) {
    intercom.mic.stream.getTracks().forEach((track) => track.stop());
    intercom.mic.node.disconnect();
    intercom.mic = null;
  }
  intercomShown();
}

function playHeard(buffer) {
  const context = intercom.context;
  if (!context || !intercom.heard || intercom.talking || performance.now() < intercom.mutedUntil) return;
  const samples = new Int16Array(buffer);
  if (!samples.length) return;
  const audio = context.createBuffer(1, samples.length, INTERCOM_RATE);
  const channel = audio.getChannelData(0);
  for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32768;
  const now = context.currentTime;
  if (intercom.playAt < now || intercom.playAt > now + PLAY_MAX_BEHIND_S) intercom.playAt = now + PLAY_LEAD_S;
  const source = context.createBufferSource();
  source.buffer = audio;
  source.connect(intercom.gain);
  source.start(intercom.playAt);
  intercom.playAt += audio.duration;
}

async function openMic() {
  if (intercom.mic) return intercom.mic;
  const context = intercom.context;
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  if (!openMic.loaded) {
    const url = URL.createObjectURL(new Blob([MIC_WORKLET], { type: "text/javascript" }));
    await context.audioWorklet.addModule(url);
    URL.revokeObjectURL(url);
    openMic.loaded = true;
  }
  const node = new AudioWorkletNode(context, "intercom-mic");
  const silent = context.createGain();
  silent.gain.value = 0;
  context.createMediaStreamSource(stream).connect(node);
  node.connect(silent).connect(context.destination); // kept in the graph so it runs
  node.port.onmessage = (event) => sendVoice(event.data);
  intercom.mic = { stream, node };
  return intercom.mic;
}

function sendVoice(floats, flush = false) {
  if (!intercom.talking) return;
  if (floats) intercom.pending.push(floats);
  const total = intercom.pending.reduce((sum, part) => sum + part.length, 0);
  if (!total || (total < TALK_CHUNK && !flush)) return;
  const pcm = new Int16Array(total);
  let at = 0;
  for (const part of intercom.pending) {
    for (let i = 0; i < part.length; i++) pcm[at++] = Math.max(-32768, Math.min(32767, Math.round(part[i] * 32767)));
  }
  intercom.pending = [];
  if (intercom.socket && intercom.socket.readyState === WebSocket.OPEN) intercom.socket.send(pcm.buffer);
}

async function startTalking() {
  if (!intercom.ready || intercom.talking) return;
  try {
    await openMic();
  } catch (error) {
    toast("The phone's mic isn't allowed. Allow it for this site, then try again.", "bad");
    return;
  }
  if (!intercom.ready) return;
  intercom.talking = true;
  intercom.pending = [];
  intercom.socket.send(JSON.stringify({ talk: true, voice: intercom.voice }));
  if (navigator.vibrate) navigator.vibrate(20);
  intercomShown();
}

function stopTalking() {
  if (!intercom.talking) return;
  sendVoice(null, true); // the last words before letting go
  intercom.talking = false;
  intercom.pending = [];
  intercom.mutedUntil = performance.now() + TALK_TAIL_MS;
  if (intercom.socket && intercom.socket.readyState === WebSocket.OPEN) intercom.socket.send(JSON.stringify({ talk: false }));
  intercomShown();
}

for (const talk of document.querySelectorAll(".talk")) {
  talk.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    talk.setPointerCapture(event.pointerId);
    startTalking();
  });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) talk.addEventListener(type, stopTalking);
  talk.addEventListener("contextmenu", (event) => event.preventDefault());
}

$("#listen").addEventListener("click", () => (intercom.socket ? stopIntercom() : startIntercom()));

// Be Reachy --------------------------------------------------------------------------------------
// Full screen: his head follows where the back of the phone points; drag on the picture to look around too.

const LOOK_SEND_MS = 66; // about 15 a second
const LOOK_KEEPALIVE_MS = 1000; // he stops following after 3 s without word
const LOOK_DRAG_DEG_PER_PX = 0.25;

const look = { socket: null, zero: null, phone: null, drag: { yaw: 0, pitch: 0 }, sent: null, sentAt: 0, timer: 0, startedIntercom: false, wakeLock: null, pointer: null };

// Where the back of the phone points, from the sensor's angles: yaw (left positive) and elevation, in degrees.
function phoneAim(alpha, beta, gamma) {
  const r = Math.PI / 180;
  const [ca, sa, cb, sb, cg, sg] = [Math.cos(alpha * r), Math.sin(alpha * r), Math.cos(beta * r), Math.sin(beta * r), Math.cos(gamma * r), Math.sin(gamma * r)];
  // The device's -z axis in the world frame (x east, y north, z up).
  const x = -(ca * sg + sa * sb * cg);
  const y = -(sa * sg - ca * sb * cg);
  const z = -(cb * cg);
  return { yaw: Math.atan2(y, x) / r, up: Math.asin(Math.max(-1, Math.min(1, z))) / r };
}

const wrap180 = (degrees) => ((((degrees + 180) % 360) + 360) % 360) - 180;

function onOrientation(event) {
  if (event.alpha === null || event.beta === null || event.gamma === null) return;
  look.phone = phoneAim(event.alpha, event.beta, event.gamma);
  if (!look.zero) look.zero = look.phone;
}

function lookTarget() {
  let yaw = look.drag.yaw;
  let pitch = look.drag.pitch;
  if (look.phone && look.zero) {
    yaw += wrap180(look.phone.yaw - look.zero.yaw);
    pitch -= look.phone.up; // Reachy's pitch is positive looking down
  }
  return { yaw: Math.max(-150, Math.min(150, yaw)), pitch: Math.max(-35, Math.min(35, pitch)) };
}

function sendLook() {
  const socket = look.socket;
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  const target = lookTarget();
  const now = performance.now();
  const moved = !look.sent || Math.abs(target.yaw - look.sent.yaw) > 0.4 || Math.abs(target.pitch - look.sent.pitch) > 0.4;
  if (!moved && now - look.sentAt < LOOK_KEEPALIVE_MS) return;
  socket.send(JSON.stringify({ yaw: Math.round(target.yaw * 10) / 10, pitch: Math.round(target.pitch * 10) / 10 }));
  look.sent = target;
  look.sentAt = now;
}

function recenter() {
  look.zero = look.phone;
  look.drag = { yaw: 0, pitch: 0 };
}

async function openBeReachy() {
  const status = state.status;
  if (status && status.privacy.on) return toast("Privacy is on, so his camera is off.", "bad");
  const overlay = $("#be-reachy");
  overlay.hidden = false;
  closeCamera();
  const image = $("#be-reachy-camera");
  image.onerror = () => {
    toast("The camera stopped.", "bad");
    closeBeReachy();
  };
  image.src = `/api/camera?fast=1&t=${Date.now()}`;
  look.zero = null;
  look.phone = null;
  look.sent = null;
  look.drag = { yaw: 0, pitch: 0 };
  $("#be-reachy-hint").classList.remove("gone");
  setTimeout(() => $("#be-reachy-hint").classList.add("gone"), 4000);
  window.addEventListener("deviceorientation", onOrientation);
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/look`);
  socket.onmessage = (event) => {
    try {
      const message = JSON.parse(event.data);
      if (message.error) toast(message.error, "bad");
    } catch (error) {
      // only errors come this way
    }
  };
  look.socket = socket;
  look.timer = setInterval(sendLook, LOOK_SEND_MS);
  look.startedIntercom = !intercom.socket;
  if (look.startedIntercom) startIntercom();
  $("#be-reachy-sound").setAttribute("aria-pressed", String(intercom.heard));
  try {
    await overlay.requestFullscreen({ navigationUI: "hide" });
    await screen.orientation.lock("landscape");
  } catch (error) {
    // Not every browser goes full screen or turns; the view still works.
  }
  try {
    look.wakeLock = await navigator.wakeLock.request("screen");
  } catch (error) {
    look.wakeLock = null;
  }
}

function closeBeReachy() {
  const overlay = $("#be-reachy");
  if (overlay.hidden) return;
  overlay.hidden = true;
  window.removeEventListener("deviceorientation", onOrientation);
  clearInterval(look.timer);
  if (look.socket && look.socket.readyState <= WebSocket.OPEN) look.socket.close();
  look.socket = null;
  const image = $("#be-reachy-camera");
  image.onerror = null;
  image.removeAttribute("src");
  stopTalking();
  if (look.startedIntercom) stopIntercom();
  look.startedIntercom = false;
  intercom.heard = true;
  if (look.wakeLock) look.wakeLock.release().catch(() => {});
  look.wakeLock = null;
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  if (currentTab === "camera" && !document.hidden) openCamera();
}

$("#be-reachy-open").addEventListener("click", openBeReachy);
$("#be-reachy-close").addEventListener("click", closeBeReachy);
$("#be-reachy-center").addEventListener("click", recenter);
$("#be-reachy-sound").addEventListener("click", (event) => {
  intercom.heard = !intercom.heard;
  event.currentTarget.setAttribute("aria-pressed", String(intercom.heard));
});
document.addEventListener("fullscreenchange", () => {
  if (!document.fullscreenElement) closeBeReachy(); // the phone's back gesture leaves full screen
});

const stage = $("#be-reachy-camera");
stage.addEventListener("pointerdown", (event) => {
  look.pointer = { x: event.clientX, y: event.clientY, from: { ...look.drag } };
  stage.setPointerCapture(event.pointerId);
});
stage.addEventListener("pointermove", (event) => {
  if (!look.pointer) return;
  // Dragging the picture right shows what is to his left, as dragging a photo would.
  look.drag = {
    yaw: look.pointer.from.yaw + (event.clientX - look.pointer.x) * LOOK_DRAG_DEG_PER_PX,
    pitch: look.pointer.from.pitch - (event.clientY - look.pointer.y) * LOOK_DRAG_DEG_PER_PX,
  };
});
for (const type of ["pointerup", "pointercancel"]) stage.addEventListener(type, () => (look.pointer = null));

document.addEventListener("visibilitychange", () => {
  if (currentTab === "camera") {
    if (document.hidden) {
      closeBeReachy();
      stopIntercom();
      closeCamera();
    } else openCamera();
  }
  if (currentTab === "home" && !document.hidden) loadHome();
  if (currentTab === "gallery" && !document.hidden && !$("#viewer").open) loadGallery();
});

// Activity --------------------------------------------------------------------------------------

const OUTCOMES = {
  declined_privacy: "Declined, privacy was on",
  declined_quiet_hours: "Declined, quiet hours",
  declined: "Declined",
  failed: "Didn't go through",
  no_answer: "No answer",
};

function minutes(seconds) {
  if (!seconds) return "";
  const whole = Math.round(seconds / 60);
  return whole < 1 ? "Under a minute" : `${whole} min`;
}

function describeActivity(entry) {
  const who = entry.who || "Someone";
  const detail = OUTCOMES[entry.outcome] || minutes(entry.seconds);
  switch (entry.kind) {
    case "call_out":
      return { badge: "call", icon: "phone-out", title: `Called ${who}`, detail };
    case "call_in":
      if (entry.outcome === "missed") return { badge: "missed", icon: "phone-missed", title: `Missed call from ${who}`, detail: "" };
      return { badge: "call", icon: "phone-in", title: `${who} called`, detail };
    case "voice_note":
      return { badge: "note", icon: "mic", title: `Voice note to ${who}`, detail: entry.outcome === "failed" ? OUTCOMES.failed : "" };
    case "photo":
      return { badge: "photo", icon: "image", title: `Photo to ${who}`, detail: entry.outcome === "failed" ? OUTCOMES.failed : "" };
    default:
      return { badge: "", icon: "spark", title: `${entry.kind} ${entry.who || ""}`.trim(), detail };
  }
}

function personFor(login) {
  const local = String(login || "").split("@")[0].toLowerCase();
  if (state.me && state.me.login === login) return firstName(state.me.name) || "You";
  const match = state.people.find((p) => {
    const first = firstName(p.name).toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");
    return first.length >= 3 && local.startsWith(first);
  });
  return match ? firstName(match.name) : local;
}

const CHANGES = {
  "privacy on": () => "turned privacy on",
  "privacy off": () => "turned privacy off",
  "put to sleep": () => "put Reachy to sleep",
  "woken up": () => "woke Reachy up",
  "volume set": (t) => `set the volume to ${t}`,
  "restarted Reachy": () => "restarted Reachy",
  "people saved": () => "updated people",
  "settings changed": () => "changed settings",
  "group created": (t) => `created the group “${t}”`,
  "face photos added": (t) => (t ? `added face photos of ${t}` : "added face photos"),
  "face enrolled from the camera": (t) => (t ? `added ${t}'s face from the camera` : "added a face from the camera"),
  "face photo deleted": () => "deleted a face photo",
  "face forgotten": (t) => (t ? `made Reachy forget ${t}` : "made Reachy forget a face"),
  "personality changed": () => "changed Reachy's personality",
  "personality reset": () => "put Reachy's personality back to the original",
  "hat linked": (t) => `made the hat on Reachy's head ${hatName(t)}`,
  "card made": (t) => `made a card for ${gameName(t)}`,
  "hat cleared": () => "cleared the hat or card on Reachy's head",
  "memory corrected": (t) => (t ? `corrected something Reachy remembers about ${subjectName(t)}` : "corrected a memory"),
  "memory forgotten": (t) => (t ? `made Reachy forget something about ${subjectName(t)}` : "made Reachy forget something"),
  "picture deleted": (t) => (t === "photos" ? "deleted a photo" : "deleted a picture"),
  "wake clip checked": () => "checked a wake word clip",
  "wake miss marked": () => "said Reachy missed a call",
  "false wake marked": () => "said Reachy woke for nothing",
  "wake call recorded": (t) => (t ? `recorded ${t} calling Reachy` : "recorded a call to Reachy"),
  "wake model switched": () => "switched Reachy's wake model",
  "wake model kept": () => "kept Reachy's wake model",
  "wake model switch undone": () => "undid the wake model switch",
};

function describeChange(entry) {
  const phrase = (CHANGES[entry.action] || ((t) => `${entry.action}${t ? ` ${t}` : ""}`))(entry.target || "");
  return { badge: "", icon: "settings", title: `${personFor(entry.who)} ${phrase}`, detail: "" };
}

function dayLabel(date) {
  const today = new Date();
  const yesterday = new Date(Date.now() - 86400000);
  if (date.toDateString() === today.toDateString()) return "Today";
  if (date.toDateString() === yesterday.toDateString()) return "Yesterday";
  return date.toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long" });
}

function renderLog(entries, describe, emptyText) {
  const box = $("#log");
  if (!entries.length) {
    box.replaceChildren(el("div", { className: "empty" }, [icon("activity"), el("p", {}, emptyText)]));
    return;
  }
  const days = [];
  for (const entry of entries) {
    const date = when(entry.at) || new Date();
    const label = dayLabel(date);
    if (!days.length || days[days.length - 1].label !== label) days.push({ label, items: [] });
    const text = describe(entry);
    days[days.length - 1].items.push(el("li", { className: "event" }, [
      el("span", { className: `badge ${text.badge}` }, icon(text.icon)),
      el("span", { className: "event-text" }, [el("b", {}, text.title), text.detail ? el("span", {}, text.detail) : null]),
      el("time", { dateTime: date.toISOString() }, clock(entry.at)),
    ]));
  }
  box.replaceChildren(...days.flatMap((day) => [el("h3", { className: "day" }, day.label), el("ul", { className: "events" }, day.items)]));
}

async function loadActivity() {
  const [payload] = await Promise.all([
    run(null, () => api("/api/activity")),
    state.people.length ? null : api("/api/people").then(takePeople).catch(() => {}),
  ]);
  if (!payload) return;
  state.activity = payload;
  renderActivity();
}

function renderActivity() {
  const payload = state.activity;
  for (const button of document.querySelectorAll("[data-log]")) button.setAttribute("aria-selected", String(button.dataset.log === state.log));
  const totals = (payload.usage && payload.usage.totals) || {};
  const usage = $("#usage");
  usage.hidden = state.log !== "activity" || totals.today === undefined;
  if (!usage.hidden) {
    const cost = (value, label) => el("div", { className: "cost" }, [el("b", {}, `$${Number(value || 0).toFixed(2)}`), el("span", {}, label)]);
    usage.replaceChildren(
      el("div", { className: "cost-row" }, [cost(totals.today, "AI today"), cost(totals.last_7_days, "This week"), cost(totals.last_30_days, "This month")]),
      el("span", { className: "more" }, ["See where it goes", icon("chevron")]),
    );
  }
  if (state.log === "activity") renderLog(payload.activity, describeActivity, "Calls, voice notes and photos show up here.");
  else renderLog(payload.changes, describeChange, "Changes made in this app show up here.");
}

for (const button of document.querySelectorAll("[data-log]")) {
  button.addEventListener("click", () => {
    state.log = button.dataset.log;
    if (state.activity) renderActivity();
  });
}

// Gallery ---------------------------------------------------------------------------------------

const KINDS = {
  photo: { label: "Photos", one: "Photo", icon: "camera" },
  drawing: { label: "Drawings", one: "Drawing", icon: "pencil" },
  lesson: { label: "Lessons", one: "Drawing lesson", icon: "steps" },
  picture: { label: "Pictures", one: "Picture from the web", icon: "globe" },
};
const gallery = { items: [], kind: "all", query: "", shown: [], index: 0 };

function fileUrl(item, thumb = false) {
  return `/api/gallery/file?id=${encodeURIComponent(item.id)}${thumb ? "&thumb=1" : ""}`;
}

function fold(text) {
  return String(text || "").toLowerCase().normalize("NFD").replace(/[̀-ͯ]/g, "");
}

async function loadGallery() {
  const payload = await run(null, () => api("/api/gallery"));
  if (!payload) return;
  gallery.items = payload.items;
  renderGallery();
}

function matches(item) {
  if (gallery.kind !== "all" && item.kind !== gallery.kind) return false;
  if (!gallery.query) return true;
  const haystack = fold([item.title, item.who, item.edit, KINDS[item.kind].label, ...(item.steps || [])].join(" "));
  return fold(gallery.query).split(/\s+/).every((word) => haystack.includes(word));
}

function renderGallery() {
  const counts = {};
  for (const item of gallery.items) counts[item.kind] = (counts[item.kind] || 0) + 1;
  const filter = (kind, label, count) => {
    const chip = el("button", { className: "chip", type: "button", role: "tab" }, [label, el("span", {}, String(count))]);
    chip.setAttribute("aria-selected", String(gallery.kind === kind));
    chip.addEventListener("click", () => {
      gallery.kind = kind;
      renderGallery();
    });
    return chip;
  };
  $("#gallery-filters").replaceChildren(
    filter("all", "All", gallery.items.length),
    ...Object.entries(KINDS).filter(([kind]) => counts[kind]).map(([kind, info]) => filter(kind, info.label, counts[kind])),
  );

  gallery.shown = gallery.items.filter(matches);
  const box = $("#gallery");
  if (!gallery.shown.length) {
    const text = gallery.query
      ? `Nothing matches “${gallery.query}”.`
      : gallery.kind === "photo" ? "Photos Reachy takes show up here." : "Pictures Reachy makes show up here.";
    box.replaceChildren(el("div", { className: "empty" }, [icon(gallery.query ? "search" : "gallery"), el("p", {}, text)]));
    return;
  }
  const days = [];
  gallery.shown.forEach((item, index) => {
    const label = dayLabel(when(item.at) || new Date());
    if (!days.length || days[days.length - 1].label !== label) days.push({ label, tiles: [] });
    const image = el("img", { src: fileUrl(item, true), alt: item.title, loading: "lazy", decoding: "async" });
    image.setAttribute("data-loading", "");
    image.addEventListener("load", () => image.removeAttribute("data-loading"));
    const tile = el("button", { className: "shot", type: "button", ariaLabel: item.title }, [
      image,
      gallery.kind === "all" ? el("span", { className: "kind" }, icon(KINDS[item.kind].icon)) : null,
    ]);
    tile.addEventListener("click", () => openViewer(index));
    days[days.length - 1].tiles.push(tile);
  });
  box.replaceChildren(...days.flatMap((day) => [el("h3", { className: "day" }, day.label), el("div", { className: "grid" }, day.tiles)]));
}

let searchTimer = null;
$("#gallery-search").addEventListener("input", (event) => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    gallery.query = event.target.value.trim();
    renderGallery();
  }, 150);
});

function openViewer(index) {
  gallery.index = index;
  showViewerItem();
  if (!$("#viewer").open) $("#viewer").showModal();
}

function showViewerItem() {
  const item = gallery.shown[gallery.index];
  if (!item) return;
  const image = $("#viewer-image");
  image.src = fileUrl(item);
  image.alt = item.title;
  image.classList.toggle("ink", item.kind !== "photo");
  image.style.transform = "";
  $("#viewer-title").textContent = item.title;
  const date = when(item.at);
  const day = date ? dayLabel(date) : "";
  const meta = $("#viewer-meta");
  meta.replaceChildren(
    item.kind !== "photo" ? KINDS[item.kind].one : item.edit ? "Photo edit" : "Taken",
    date ? `, ${["Today", "Yesterday"].includes(day) ? day.toLowerCase() : day} at ${clock(item.at)}` : "",
  );
  if (item.source) meta.append(". ", el("a", { className: "source", href: item.source, target: "_blank", rel: "noopener noreferrer" }, "Where it's from"));
  if (item.old_style) meta.append(". An older drawing style");
  const steps = $("#viewer-steps");
  steps.hidden = !(item.steps && item.steps.length);
  steps.replaceChildren(...(item.steps || []).map((step) => el("li", {}, step)));
  $("#viewer-count").textContent = `${gallery.index + 1} of ${gallery.shown.length}`;
  const save = $("#viewer-save");
  save.href = fileUrl(item);
  save.download = `${item.title}.${item.id.endsWith(".jpg") ? "jpg" : "png"}`;
  $("#viewer-prev").hidden = gallery.index === 0;
  $("#viewer-next").hidden = gallery.index >= gallery.shown.length - 1;
  for (const offset of [-1, 1]) {
    const neighbour = gallery.shown[gallery.index + offset];
    if (neighbour) new Image().src = fileUrl(neighbour);
  }
}

function stepViewer(offset) {
  const next = gallery.index + offset;
  if (next < 0 || next >= gallery.shown.length) return;
  gallery.index = next;
  showViewerItem();
}

$("#viewer-close").addEventListener("click", () => $("#viewer").close());
$("#viewer-prev").addEventListener("click", () => stepViewer(-1));
$("#viewer-next").addEventListener("click", () => stepViewer(1));
$("#viewer").addEventListener("keydown", (event) => {
  if (event.key === "ArrowLeft") stepViewer(-1);
  if (event.key === "ArrowRight") stepViewer(1);
});

let swipe = null;
$("#viewer-stage").addEventListener("pointerdown", (event) => {
  if (event.target.closest("button")) return;
  swipe = { x: event.clientX, y: event.clientY };
});
$("#viewer-stage").addEventListener("pointermove", (event) => {
  if (!swipe) return;
  $("#viewer-image").style.transform = `translateX(${(event.clientX - swipe.x) * 0.6}px)`;
});
for (const name of ["pointerup", "pointercancel"]) {
  $("#viewer-stage").addEventListener(name, (event) => {
    if (!swipe) return;
    const dx = event.clientX - swipe.x;
    const dy = event.clientY - swipe.y;
    swipe = null;
    $("#viewer-image").style.transform = "";
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy)) stepViewer(dx < 0 ? 1 : -1);
    else if (dy > 90) $("#viewer").close();
  });
}

$("#viewer-share").addEventListener("click", (event) =>
  run(event.currentTarget, async () => {
    const item = gallery.shown[gallery.index];
    const response = await fetch(fileUrl(item));
    const blob = await response.blob();
    const file = new File([blob], `${item.title}.${blob.type === "image/jpeg" ? "jpg" : "png"}`, { type: blob.type });
    if (navigator.canShare && navigator.canShare({ files: [file] })) {
      try {
        await navigator.share({ files: [file], title: item.title });
      } catch (error) {
        if (error.name !== "AbortError") throw new Error("Sharing didn't work.");
      }
    } else {
      $("#viewer-save").click();
    }
  })
);

$("#viewer-delete").addEventListener("click", async (event) => {
  const item = gallery.shown[gallery.index];
  const button = event.currentTarget;
  const yes = await ask({
    title: item.kind === "photo" ? "Delete this photo?" : `Delete “${item.title}”?`,
    body: item.kind === "photo" ? "It stays in WhatsApp if it was sent." : "Reachy makes it again if someone asks for it.",
    yes: "Delete",
    danger: true,
  });
  if (!yes) return;
  run(button, async () => {
    await api("/api/gallery/delete", { method: "POST", body: { id: item.id } });
    gallery.items = gallery.items.filter((i) => i.id !== item.id);
    renderGallery();
    toast("Deleted.");
    if (!gallery.shown.length) $("#viewer").close();
    else {
      gallery.index = Math.min(gallery.index, gallery.shown.length - 1);
      showViewerItem();
    }
  });
});

// Costs -----------------------------------------------------------------------------------------

const FEATURES = {
  conversation: ["Conversations", "Talking with him"],
  memory_capture: ["Remembering", "Noting what's worth keeping"],
  memory_review: ["Tidying memories", ""],
  quick_reply_speech: ["Quick replies", "Short spoken answers"],
  addressee_check: ["Was that for him?", "Checking who was spoken to"],
  display_drawing: ["Drawings", "For the e-ink screen"],
  display_photo_edit: ["Photo edits", "Pirates, astronauts and friends"],
  display_picture_search: ["Picture search", "Finding pictures on the web"],
  display_picture_check: ["Picture checks", "Making sure pictures are OK for kids"],
  display_lesson: ["Drawing lessons", ""],
  display_lesson_captions: ["Lesson captions", ""],
  game_check: ["Games", "Checking what is shown to his camera, and quiz answers"],
  game_color_check: ["Color hunt", "Checking the colors shown to his camera"],
  delegation: ["Tool brain (Luna)", "Running tools for GPT-Live"],
};
const PARTS = {
  input_text: ["Reading", "His instructions, memories and what was said"],
  input_audio: ["Hearing", "Listening to the room"],
  input_image: ["Seeing", "Camera frames"],
  output_audio: ["Speaking", "His voice"],
  output_text: ["Writing", "Text he produced"],
  thinking: ["Thinking", "Working things out"],
  session_audio_s: ["Live voice", "Active GPT-Live audio time"],
  session_video_s: ["Live video", "Active GPT-Live camera time"],
};
const costs = { days: 7, data: null, picked: null };

function money(value) {
  if (!value) return "$0";
  return value < 0.01 ? "<$0.01" : `$${value.toFixed(2)}`;
}

function openCosts() {
  $("#costs-sheet").showModal();
  loadCosts();
}

async function loadCosts() {
  for (const button of document.querySelectorAll("[data-days]")) button.setAttribute("aria-selected", String(Number(button.dataset.days) === costs.days));
  const data = await run(null, () => api(`/api/costs?days=${costs.days}`));
  if (!data) return;
  costs.data = data;
  costs.picked = null;
  renderCosts();
}

for (const button of document.querySelectorAll("[data-days]")) {
  button.addEventListener("click", () => {
    costs.days = Number(button.dataset.days);
    loadCosts();
  });
}

function share(fraction) {
  const percent = Math.round(fraction * 100);
  return fraction > 0 && percent === 0 ? "<1%" : `${percent}%`;
}

function breakdownList(rows) {
  const top = Math.max(...rows.map((row) => row.cost), 0.0001);
  const total = rows.reduce((sum, row) => sum + row.cost, 0) || 1;
  return el("ul", { className: "breakdown" }, rows.map((row) => {
    const meter = el("span", { className: "meter" }, el("i"));
    meter.firstChild.style.width = `${Math.max(1, (row.cost / top) * 100)}%`;
    return el("li", {}, [
      el("span", { className: "what" }, [row.label, row.detail ? el("small", {}, row.detail) : null]),
      el("span", { className: "amount" }, [money(row.cost), el("small", {}, share(row.cost / total))]),
      meter,
    ]);
  }));
}

function chart(data) {
  const series = data.series;
  const top = Math.max(...series.map((point) => point.cost), 0);
  const box = el("div", { className: "chart" });
  const tip = el("span", { className: "tip", hidden: true });
  const label = (point) => {
    if (data.days === 1) return `${Number(point.label)}:00`;
    return new Date(`${point.label}T12:00`).toLocaleDateString(undefined, { weekday: data.days <= 7 ? "short" : undefined, day: "numeric", month: "short" });
  };
  const bars = el("div", { className: "bars", role: "list" }, series.map((point, index) => {
    const bar = el("button", { className: `bar ${point.cost ? "" : "zero"}`, type: "button", role: "listitem", ariaLabel: `${label(point)}: ${money(point.cost)}` }, el("i"));
    bar.firstChild.style.height = top ? `${Math.max(2, (point.cost / top) * 100)}%` : "2px";
    const show = () => {
      for (const other of bars.children) other.removeAttribute("aria-pressed");
      bar.setAttribute("aria-pressed", "true");
      tip.textContent = `${label(point)}: ${money(point.cost)}`;
      tip.hidden = false;
      tip.style.left = `${Math.min(85, Math.max(15, ((index + 0.5) / series.length) * 100))}%`;
    };
    bar.addEventListener("click", show);
    bar.addEventListener("mouseenter", show);
    return bar;
  }));
  bars.addEventListener("mouseleave", () => {
    tip.hidden = true;
    for (const other of bars.children) other.removeAttribute("aria-pressed");
  });
  const first = series[0];
  const last = series[series.length - 1];
  box.append(
    el("span", { className: "grid-label" }, money(top)),
    el("span", { className: "grid-line" }),
    tip,
    bars,
    el("div", { className: "axis" }, [el("span", {}, data.days === 1 ? "Midnight" : label(first)), el("span", {}, data.days === 1 ? "11 pm" : label(last))]),
  );
  return box;
}

function renderCosts() {
  const data = costs.data;
  const box = $("#costs");
  const period = { 1: "today", 7: "the last 7 days", 30: "the last 30 days" }[data.days];
  const before = { 1: "yesterday", 7: "the 7 days before", 30: "the 30 days before" }[data.days];
  let comparison = `Nothing ${before}.`;
  if (data.previous) {
    const change = Math.round(((data.total - data.previous) / data.previous) * 100);
    comparison = change === 0 ? `Same as ${before}.` : `${change > 0 ? "Up" : "Down"} ${Math.abs(change)}% on ${before} (${money(data.previous)}).`;
  }
  const parts = [
    el("div", { className: "hero" }, [el("b", {}, money(data.total)), el("span", {}, `Spent ${period}. ${comparison}`)]),
    chart(data),
  ];
  if (data.features.length) {
    parts.push(el("h3", { className: "section-title" }, "Where it goes"));
    parts.push(breakdownList(data.features.map((feature) => {
      const [label, detail] = FEATURES[feature.name] || [feature.name.replace(/_/g, " "), ""];
      const count = feature.name === "conversation" ? `${feature.count} conversation${feature.count === 1 ? "" : "s"}` : `${feature.count} time${feature.count === 1 ? "" : "s"}`;
      return { label, detail: detail ? `${detail}, ${count}` : count, cost: feature.cost };
    })));
  }
  const talk = data.conversations;
  if (talk.count) {
    const each = money(talk.cost / talk.count);
    parts.push(el("h3", { className: "section-title" }, "Inside a conversation"));
    parts.push(el("p", { className: "hint lead" }, `${talk.count} conversations, ${Math.round(talk.minutes)} minutes in all, about ${each} each.`));
    parts.push(breakdownList(talk.parts.map((part) => {
      const [label, detail] = PARTS[part.name] || [part.name.replace(/_/g, " "), ""];
      return { label, detail, cost: part.cost };
    })));
  }
  if (data.models.length) {
    parts.push(el("details", {}, [
      el("summary", {}, "By AI model"),
      breakdownList(data.models.map((model) => ({ label: model.name, detail: "", cost: model.cost }))),
    ]));
  }
  if (!data.total && !data.features.length) parts.push(el("div", { className: "empty" }, [icon("spark"), el("p", {}, `Nothing spent ${period}.`)]));
  const unpriced = data.unpriced ? ` ${data.unpriced} use${data.unpriced === 1 ? " has" : "s have"} no price and ${data.unpriced === 1 ? "isn't" : "aren't"} counted.` : "";
  parts.push(el("p", { className: "footnote" }, `Estimated from usage at list prices; the bills can differ a little.${unpriced}`));
  box.replaceChildren(...parts);
}

$("#usage").addEventListener("click", openCosts);

// Personality -----------------------------------------------------------------------------------

const personality = { data: null, sections: [] };

function splitSections(text) {
  const sections = [];
  let current = { title: "", body: [] };
  for (const line of text.split("\n")) {
    const heading = line.match(/^##\s+(.+?)\s*$/);
    if (heading) {
      if (current.title || current.body.join("").trim()) sections.push(current);
      current = { title: heading[1], body: [] };
    } else {
      current.body.push(line);
    }
  }
  if (current.title || current.body.join("").trim()) sections.push(current);
  return sections.map((section) => ({ title: section.title, body: section.body.join("\n").trim() }));
}

function joinSections(sections) {
  return sections.filter((s) => s.title || s.body.trim())
    .map((s) => (s.title ? `## ${s.title}\n${s.body.trim()}` : s.body.trim())).join("\n\n");
}

function sectionName(title) {
  if (!title) return "Opening";
  const lower = title.toLowerCase();
  return lower[0].toUpperCase() + lower.slice(1);
}

function grow(area) {
  area.style.height = "auto";
  area.style.height = `${area.scrollHeight + 4}px`;
}

async function openPersonality() {
  const data = await run(null, () => api("/api/personality"));
  if (!data) return;
  personality.data = data;
  personality.sections = splitSections(data.text);
  $("#personality-error").hidden = true;
  renderPersonality();
  $("#personality-sheet").showModal();
  $("#personality-sheet .sheet-body").scrollTop = 0;
  for (const area of document.querySelectorAll(".prompt-section textarea")) grow(area);
}

function renderPersonality() {
  const original = new Map(splitSections(personality.data.original).map((s) => [s.title, s.body]));
  const edited = joinSections(personality.sections) !== personality.data.original;
  const notice = $("#personality-edited");
  notice.hidden = !edited;
  if (edited) {
    const undo = el("button", { className: "copy", type: "button" }, "Go back to the original");
    undo.addEventListener("click", async () => {
      if (!(await ask({ title: "Go back to the original?", body: "All the changes to his personality are undone when you save.", yes: "Go back" }))) return;
      personality.sections = splitSections(personality.data.original);
      renderPersonality();
      for (const area of document.querySelectorAll(".prompt-section textarea")) grow(area);
    });
    notice.replaceChildren(icon("pencil"), el("span", {}, ["This has been changed from the original. ", undo]));
  }
  $("#personality-sections").replaceChildren(...personality.sections.map((section, index) => {
    const changed = original.get(section.title) !== section.body;
    const area = el("textarea", { value: section.body, ariaLabel: sectionName(section.title), spellcheck: true });
    area.addEventListener("input", () => {
      section.body = area.value;
      grow(area);
      const nowChanged = original.get(section.title) !== section.body;
      if (nowChanged !== changed) {
        renderPersonality();
        const again = document.querySelectorAll(".prompt-section textarea")[index];
        again.focus();
        again.setSelectionRange(area.selectionStart, area.selectionEnd);
        for (const each of document.querySelectorAll(".prompt-section textarea")) grow(each);
      }
    });
    const header = [el("h4", {}, sectionName(section.title))];
    if (changed) {
      header.push(el("span", { className: "badge-edited" }, original.has(section.title) ? "Edited" : "New"));
      const undo = el("button", { className: "text-button", type: "button" }, original.has(section.title) ? "Undo" : "Remove");
      undo.addEventListener("click", () => {
        if (original.has(section.title)) section.body = original.get(section.title);
        else personality.sections.splice(index, 1);
        renderPersonality();
        for (const each of document.querySelectorAll(".prompt-section textarea")) grow(each);
      });
      header.push(undo);
    }
    return el("section", { className: "prompt-section" }, [el("header", {}, header), area]);
  }));
}

$("#new-section-add").addEventListener("click", () => {
  const input = $("#new-section-name");
  const title = input.value.trim().replace(/^#+\s*/, "");
  if (!title) {
    input.focus();
    return;
  }
  personality.sections.push({ title: title.toUpperCase(), body: "" });
  input.value = "";
  renderPersonality();
  const areas = document.querySelectorAll(".prompt-section textarea");
  areas[areas.length - 1].focus();
});

$("#personality-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = joinSections(personality.sections);
  run($("#personality-save"), async () => {
    try {
      personality.data = await api("/api/personality", { method: "PUT", body: { text, version: personality.data.version } });
      $("#personality-sheet").close();
      toast(personality.data.edited ? "Saved. He'll use it next time he wakes up." : "Back to the original.");
    } catch (problem) {
      $("#personality-error").textContent = problem.message;
      $("#personality-error").hidden = false;
    }
  });
});

for (const button of document.querySelectorAll("[data-close]")) {
  button.addEventListener("click", () => button.closest("dialog").close());
}

// Hats and cards ------------------------------------------------------------------------------------------

const HAT_NAMES = { captain_circuit: "Captain Circuit", chef_bot_appetit: "Chef Bot Appétit", queen_antennette: "King Antennón (crown)" };

function hatName(profile) {
  const name = profile.split("/").pop();
  return HAT_NAMES[name] || titleCase(name.replace(/[_-]+/g, " "));
}

async function openHats() {
  $("#hats-body").replaceChildren(el("p", { className: "hint" }, "Loading…"));
  if (!$("#hats-sheet").open) $("#hats-sheet").showModal();
  const hats = await run(null, () => api("/api/hats"));
  if (hats) renderHats(hats);
  else $("#hats-body").replaceChildren(el("div", { className: "empty" }, [icon("alert"), el("p", {}, "The hat reader can't be checked right now.")]));
}

const LANGUAGE_NAMES = { es: "Spanish", it: "Italian", en: "English" };

function tagName(hat) {
  if (hat.profile) return hatName(hat.profile);
  if (hat.card) return `${gameName(hat.card.game)}, in ${LANGUAGE_NAMES[hat.card.language]}`;
  return hat.unknown ? "A tag from another robot" : "A blank hat or card";
}

// Stories are told in the language picked here, as on the Stories tab; games in the Games tab's.
function cardRows(hats) {
  const { language, storyLanguage } = gamePrefs();
  const languages = el("div", { className: "segmented", role: "tablist", ariaLabel: "Story language" }, STORY_LANGUAGES.map(([code, label]) => {
    const button = el("button", { type: "button", role: "tab", ariaSelected: String(code === storyLanguage) }, label);
    button.addEventListener("click", () => {
      saveGamePrefs({ storyLanguage: code });
      showGameOptions();
      renderHats(hats);
    });
    return button;
  }));
  const rows = hats.cards.map(({ game, languages: spoken }) => {
    const wanted = isStory(game) ? storyLanguage : language;
    const card = { game, language: spoken.includes(wanted) ? wanted : spoken[0] };
    const current = hats.hat.card && hats.hat.card.game === card.game && hats.hat.card.language === card.language;
    const row = el("button", { className: "row", type: "button", disabled: Boolean(current) }, [
      el("span", { className: "row-text" }, el("span", { className: "row-label" }, gameName(game))),
      current ? icon("check") : null,
    ]);
    row.addEventListener("click", () => linkCard(row, card, hats.hat));
    return row;
  });
  return [el("p", { className: "hint" }, "Make it a card that plays:"), languages, el("div", { className: "panel" }, rows)];
}

function renderHats(hats) {
  if (!hats.reader) {
    $("#hats-body").replaceChildren(el("div", { className: "empty" }, [icon("plug"), el("p", {}, hats.problem || "The hat reader is not working.")]));
    return;
  }
  const hat = hats.hat;
  const now = hat ? tagName(hat) : "Nothing on his head";
  const parts = [el("div", { className: "panel" }, el("div", { className: "row" }, [
    icon("kid"),
    el("span", { className: "row-text" }, [el("span", { className: "row-sub" }, "On his head now"), el("span", { className: "row-label" }, now)]),
  ]))];
  if (hat) {
    parts.push(...cardRows(hats));
    parts.push(el("p", { className: "hint" }, "Or a hat with a character:"));
    parts.push(el("div", { className: "panel" }, hats.choices.map((profile) => {
      const current = hat.profile === profile;
      const row = el("button", { className: "row", type: "button", disabled: current }, [
        el("span", { className: "row-text" }, el("span", { className: "row-label" }, hatName(profile))),
        current ? icon("check") : null,
      ]);
      row.addEventListener("click", () => linkHat(row, profile, hat));
      return row;
    })));
    if (!hat.blank) {
      const clear = el("button", { className: "pill soft small", type: "button" }, [icon("x"), "Clear it"]);
      clear.addEventListener("click", async () => {
        if (!(await ask({ title: "Clear it?", body: "The hat or card goes back to blank.", yes: "Clear", danger: true }))) return;
        const updated = await run(clear, () => api("/api/hats/clear", { method: "POST", body: {} }));
        if (updated) {
          toast("Cleared.");
          renderHats(updated);
        }
      });
      parts.push(clear);
    }
  } else {
    parts.push(el("p", { className: "hint" }, "Put a hat on his head, or a card in his hat, to set it up."));
  }
  $("#hats-body").replaceChildren(...parts);
}

async function confirmChange(name, hat) {
  return hat.blank || ask({ title: `Make it ${name}?`, body: `Now: ${tagName(hat)}.`, yes: "Change" });
}

async function linkCard(row, card, hat) {
  if (!(await confirmChange(gameName(card.game), hat))) return;
  const updated = await run(row, () => api("/api/hats/card", { method: "POST", body: card }));
  if (updated) {
    toast("Card ready. Take it out and put it back in to play it.");
    renderHats(updated);
  }
}

async function linkHat(row, profile, hat) {
  if (!(await confirmChange(hatName(profile), hat))) return;
  const updated = await run(row, () => api("/api/hats/link", { method: "POST", body: { profile } }));
  if (updated) {
    toast(`This hat is ${hatName(profile)} now.`);
    renderHats(updated);
  }
}

$("#hats-refresh").addEventListener("click", () => openHats());

// Memory ----------------------------------------------------------------------------------------

const MEMORY_KINDS = [
  ["fact", "What he knows"],
  ["note", "Notes"],
  ["plan", "Plans"],
  ["situation", "For now"],
];
const memory = { entries: null, subject: "all", query: "", editing: null, showOld: false };

function subjectName(subject) {
  if (!subject) return "Nobody in particular";
  if (subject === "household") return "The family";
  const person = state.people.find((p) => p.face === subject || fold(firstName(p.name)) === fold(subject) || fold(p.name) === fold(subject));
  return person ? person.name : subject[0].toUpperCase() + subject.slice(1);
}

function shortDate(value) {
  const date = typeof value === "string" && /^\d{4}-\d{2}-\d{2}$/.test(value) ? new Date(`${value}T12:00`) : when(value);
  return date ? date.toLocaleDateString(undefined, { day: "numeric", month: "short" }) : "";
}

async function fetchMemory() {
  const payload = await api("/api/memory");
  memory.entries = payload.entries;
  return memory.entries;
}

async function openMemory(subject = "all") {
  memory.subject = subject;
  memory.query = "";
  memory.editing = null;
  memory.showOld = false;
  $("#memory-search").value = "";
  $("#memory-list").replaceChildren(el("p", { className: "hint" }, "Loading…"));
  $("#memory-filters").replaceChildren();
  if (!$("#memory-sheet").open) $("#memory-sheet").showModal();
  const [entries] = await Promise.all([
    run(null, fetchMemory),
    state.people.length ? null : api("/api/people").then(takePeople).catch(() => {}),
  ]);
  if (!entries) {
    $("#memory-list").replaceChildren(el("div", { className: "empty" }, [icon("brain"), el("p", {}, "His memory can't be read right now.")]));
    return;
  }
  renderMemory();
}

function renderMemory() {
  const current = memory.entries.filter((entry) => entry.status === "current");
  const counts = new Map();
  for (const entry of current) counts.set(entry.subject || "", (counts.get(entry.subject || "") || 0) + 1);
  const chip = (subject, label, count) => {
    const button = el("button", { className: "chip", type: "button", role: "tab" }, [label, el("span", {}, String(count))]);
    button.setAttribute("aria-selected", String(memory.subject === subject));
    button.addEventListener("click", () => {
      memory.subject = subject;
      memory.editing = null;
      renderMemory();
    });
    return button;
  };
  $("#memory-filters").replaceChildren(
    chip("all", "Everyone", current.length),
    ...[...counts.entries()].sort((a, b) => b[1] - a[1]).map(([subject, count]) => chip(subject, subjectName(subject), count)),
  );

  const query = fold(memory.query);
  const matches = (entry) =>
    (memory.subject === "all" || (entry.subject || "") === memory.subject) &&
    (!query || query.split(/\s+/).every((word) => fold(`${entry.text} ${subjectName(entry.subject)}`).includes(word)));
  const shown = current.filter(matches);
  const older = memory.entries.filter((entry) => entry.status !== "current" && matches(entry));
  const box = $("#memory-list");
  if (!shown.length && !older.length) {
    const text = query ? `Nothing matches “${memory.query}”.` : "He hasn't saved anything here yet.";
    box.replaceChildren(el("div", { className: "empty" }, [icon("brain"), el("p", {}, text)]));
    return;
  }
  const parts = [];
  for (const [kind, label] of MEMORY_KINDS) {
    const group = shown.filter((entry) => entry.kind === kind)
      .sort((a, b) => String(b.learned_at).localeCompare(String(a.learned_at)));
    if (!group.length) continue;
    parts.push(el("h3", { className: "section-title" }, label));
    parts.push(el("ul", { className: "memories" }, group.map(memoryRow)));
  }
  if (older.length) {
    if (memory.showOld) {
      parts.push(el("h3", { className: "section-title" }, "Replaced or done"));
      parts.push(el("ul", { className: "memories" }, older.map(memoryRow)));
    } else {
      const more = el("button", { className: "text-button show-older", type: "button" }, `Show ${older.length} replaced or done`);
      more.addEventListener("click", () => {
        memory.showOld = true;
        renderMemory();
      });
      parts.push(more);
    }
  }
  parts.push(el("p", { className: "footnote" }, "Changes reach him at his next conversation."));
  box.replaceChildren(...parts);
}

function memoryMeta(entry) {
  const bits = [];
  if (memory.subject === "all") bits.push(subjectName(entry.subject));
  bits.push(`saved ${shortDate(entry.learned_at)}`);
  if (entry.event_start) bits.push(entry.event_end && entry.event_end !== entry.event_start ? `${shortDate(entry.event_start)} to ${shortDate(entry.event_end)}` : `on ${shortDate(entry.event_start)}`);
  else if (entry.active_until && entry.status === "current") bits.push(`until ${shortDate(entry.active_until)}`);
  const text = bits.join(", ");
  return [text[0].toUpperCase() + text.slice(1), entry.certainty === "tentative" ? el("span", { className: "maybe" }, ". Not sure yet") : null];
}

function memoryRow(entry) {
  const row = el("li", { className: `memory ${entry.status === "current" ? "" : "old"}` });
  const view = el("button", { type: "button", ariaExpanded: String(memory.editing === entry.id) }, [
    el("span", { className: "text" }, entry.text),
    el("span", { className: "meta" }, memoryMeta(entry)),
  ]);
  view.addEventListener("click", () => {
    memory.editing = memory.editing === entry.id ? null : entry.id;
    renderMemory();
    if (memory.editing) document.querySelector(".memory-edit textarea")?.focus();
  });
  row.append(view);
  if (memory.editing === entry.id) {
    const area = el("textarea", { value: entry.text, maxLength: 280, ariaLabel: "Memory" });
    const save = el("button", { className: "pill sun small", type: "button" }, "Save");
    const forget = el("button", { className: "text-button danger", type: "button" }, [icon("trash"), "Forget"]);
    const cancel = el("button", { className: "pill ghost small", type: "button" }, "Cancel");
    cancel.addEventListener("click", () => {
      memory.editing = null;
      renderMemory();
    });
    save.addEventListener("click", () => run(save, async () => {
      const text = area.value.trim();
      if (!text || text === entry.text) {
        memory.editing = null;
        renderMemory();
        return;
      }
      const { entry: updated } = await api("/api/memory/update", { method: "POST", body: { id: entry.id, text } });
      memory.entries = memory.entries.map((e) => (e.id === entry.id ? updated : e));
      memory.editing = null;
      renderMemory();
      toast("Corrected.");
    }));
    forget.addEventListener("click", async () => {
      if (!(await ask({ title: "Forget this?", body: `“${entry.text}”`, yes: "Forget", danger: true }))) return;
      run(forget, async () => {
        await api("/api/memory/forget", { method: "POST", body: { id: entry.id } });
        memory.entries = memory.entries.filter((e) => e.id !== entry.id);
        memory.editing = null;
        renderMemory();
        toast("Forgotten.");
      });
    });
    row.append(el("div", { className: "memory-edit" }, [area, el("div", { className: "buttons-row" }, [forget, cancel, save])]));
  }
  return row;
}

let memorySearchTimer = null;
$("#memory-search").addEventListener("input", (event) => {
  clearTimeout(memorySearchTimer);
  memorySearchTimer = setTimeout(() => {
    memory.query = event.target.value.trim();
    memory.editing = null;
    renderMemory();
  }, 150);
});

function subjectFor(person) {
  const keys = new Set([person.face, fold(firstName(person.name)), fold(person.name)].filter(Boolean));
  const subjects = new Set((memory.entries || []).map((entry) => entry.subject).filter(Boolean));
  return [...subjects].find((subject) => keys.has(subject) || keys.has(fold(subject))) || null;
}

async function showPersonMemories(person) {
  const link = $("#person-memories");
  link.hidden = true;
  if (!person.name) return;
  try {
    if (memory.entries === null) await fetchMemory();
  } catch (error) {
    return;
  }
  const subject = subjectFor(person);
  const count = subject ? memory.entries.filter((e) => e.subject === subject && e.status === "current").length : 0;
  if (!count || !state.draft) return;
  $("#person-memories-label").textContent = `What he remembers about ${person.name} (${count})`;
  link.hidden = false;
  link.onclick = () => openMemory(subject);
}

// Settings --------------------------------------------------------------------------------------

const LANGUAGES = { auto: "Detect automatically", es: "Español", en: "English", it: "Italiano", pt: "Português" };
const WAKE = { low: 0.05, high: 0.99 };
const LIVE_VOICES = {
  lino: "Lino (Español · España)",
  senda: "Senda (Español · España)",
  luciernaga: "Luciérnaga (Español · México)",
  destello: "Destello (Español · México)",
  calandria: "Calandria (Español · Argentina)",
  compas: "Compás (Español · Argentina)",
  hornero: "Hornero (Español · Argentina)",
  marin: "Marin (English)",
};
const LIVE_EAGERNESS = { low: "Patient (low)", medium: "Balanced (medium)", high: "Quick (high)" };
// Kept as the .env has them ("" when unset): the app's own defaults differ from what the card shows, so turning
// GPT-Live 1.2 on writes every one of them (an unset OPENAI_LIVE_MODEL would run gpt-live-1).
const OPENAI_LIVE_KEYS = ["OPENAI_LIVE_MODEL", "OPENAI_LIVE_VOICE", "OPENAI_LIVE_VIDEO_ENABLED", "OPENAI_LIVE_SPEECH_EAGERNESS"];
const LIVE_MODEL = "gpt-live-1.2";

function settingRow({ iconName, label, sub, control, body }) {
  return el("div", { className: "setting" }, [
    el("div", { className: "setting-head" }, [
      icon(iconName),
      el("span", { className: "row-text" }, [el("span", { className: "row-label" }, label), sub ? el("span", { className: "row-sub" }, sub) : null]),
      control || null,
    ]),
    body ? el("div", { className: "setting-body" }, body) : null,
  ]);
}

function settingValue(key) {
  const { draft, meta } = state.settings;
  return draft[key] || meta[key].default;
}

function switchFor(key, label) {
  const toggle = el("button", { className: "switch", type: "button", role: "switch", ariaLabel: label });
  toggle.setAttribute("aria-checked", String(settingValue(key) === "1"));
  toggle.addEventListener("click", () => {
    state.settings.draft[key] = settingValue(key) === "1" ? "0" : "1";
    toggle.setAttribute("aria-checked", String(state.settings.draft[key] === "1"));
    settingsChanged();
  });
  return toggle;
}

function selectFor(key, choices, label, names = LANGUAGES) {
  const select = el("select", { ariaLabel: label }, choices.map((choice) => el("option", { value: choice }, names[choice] || choice.charAt(0).toUpperCase() + choice.slice(1))));
  select.value = settingValue(key) || choices[0];
  select.addEventListener("change", () => {
    state.settings.draft[key] = select.value;
    settingsChanged();
  });
  return select;
}

async function loadSettings() {
  const [payload] = await Promise.all([
    run(null, () => api("/api/settings")),
    api("/api/people").then(takePeople).catch(() => {}),
  ]);
  if (!payload) return;
  const original = {};
  const meta = {};
  for (const setting of payload.settings) {
    original[setting.key] = OPENAI_LIVE_KEYS.includes(setting.key) ? setting.value : setting.value || setting.default;
    meta[setting.key] = setting;
  }
  state.settings = { original, draft: { ...original }, meta };
  renderSettings();
}

function renderSettings() {
  const { draft, meta } = state.settings;
  const form = $("#settings");
  const panels = [];
  const open = el("button", { className: "row open-row", type: "button" }, [
    icon("spark"),
    el("span", { className: "row-text" }, [el("span", { className: "row-label" }, "Personality"), el("span", { className: "row-sub" }, "How he talks and behaves")]),
    icon("chevron"),
  ]);
  open.addEventListener("click", () => openPersonality());
  const hatsRow = el("button", { className: "row open-row", type: "button" }, [
    icon("kid"),
    el("span", { className: "row-text" }, [el("span", { className: "row-label" }, "Hats and cards"), el("span", { className: "row-sub" }, "Characters he wears, and cards that play a story")]),
    icon("chevron"),
  ]);
  hatsRow.addEventListener("click", () => openHats());
  const remembered = el("button", { className: "row open-row", type: "button" }, [
    icon("brain"),
    el("span", { className: "row-text" }, [el("span", { className: "row-label" }, "Memory"), el("span", { className: "row-sub" }, "What he remembers about everyone")]),
    icon("chevron"),
  ]);
  remembered.addEventListener("click", () => openMemory());
  const people = el("a", { className: "row open-row", href: "#people" }, [
    icon("people"),
    el("span", { className: "row-text" }, [el("span", { className: "row-label" }, "People"), el("span", { className: "row-sub" }, "Who he knows: names, faces and voices")]),
    icon("chevron"),
  ]);
  panels.push(el("div", { className: "panel" }, [people, open, hatsRow, remembered]));

  if (meta.QUIET_HOURS) {
    const [from, to] = (draft.QUIET_HOURS || "21:30-07:00").split("-");
    const on = Boolean(draft.QUIET_HOURS);
    const toggle = el("button", { className: "switch", type: "button", role: "switch", ariaLabel: "Quiet hours" });
    toggle.setAttribute("aria-checked", String(on));
    const time = (label, value, index) => {
      const input = el("input", { type: "time", value, required: true });
      input.addEventListener("change", () => {
        const parts = (state.settings.draft.QUIET_HOURS || "21:30-07:00").split("-");
        parts[index] = input.value || parts[index];
        state.settings.draft.QUIET_HOURS = parts.join("-");
        settingsChanged();
      });
      return el("label", {}, [label, input]);
    };
    toggle.addEventListener("click", () => {
      state.settings.draft.QUIET_HOURS = on ? "" : `${from}-${to}`;
      renderSettings();
      settingsChanged();
    });
    panels.push(el("div", { className: "panel" }, settingRow({
      iconName: "moon", label: "Quiet hours", sub: "No listening, no calls", control: toggle,
      body: on ? el("div", { className: "times" }, [time("From", from, 0), time("Until", to, 1)]) : null,
    })));
  }

  const languages = [];
  if (meta.REALTIME_TRANSCRIPTION_LANGUAGE) {
    languages.push(settingRow({ iconName: "mic", label: "Language he listens for", body: selectFor("REALTIME_TRANSCRIPTION_LANGUAGE", meta.REALTIME_TRANSCRIPTION_LANGUAGE.choices, "Language he listens for") }));
  }
  if (meta.WHATSAPP_CALLS_LANGUAGE) {
    languages.push(settingRow({ iconName: "phone-in", label: "Language for incoming calls", body: selectFor("WHATSAPP_CALLS_LANGUAGE", meta.WHATSAPP_CALLS_LANGUAGE.choices, "Language for incoming calls") }));
  }
  if (languages.length) panels.push(el("div", { className: "panel" }, languages));

  if (meta.WHATSAPP_CALLERS) {
    const chosen = new Set((draft.WHATSAPP_CALLERS || "").split(",").filter(Boolean));
    const known = state.faces.length ? state.faces : [...chosen].map((id) => ({ id, name: id }));
    const chips = known.map((face) => {
      const chip = el("button", { className: `chip ${chosen.has(face.id) ? "on" : ""}`, type: "button" }, [avatar(face.name, face.id, "sm"), face.name]);
      chip.setAttribute("aria-pressed", String(chosen.has(face.id)));
      chip.addEventListener("click", () => {
        if (chosen.has(face.id)) chosen.delete(face.id);
        else chosen.add(face.id);
        state.settings.draft.WHATSAPP_CALLERS = [...chosen].join(",");
        renderSettings();
        settingsChanged();
      });
      return chip;
    });
    panels.push(el("div", { className: "panel" }, settingRow({
      iconName: "phone-out", label: "Who can ask him to call", sub: "He checks their face first",
      body: chips.length ? el("div", { className: "chips" }, chips) : el("p", { className: "hint" }, "Add faces in People first."),
    })));
  }

  if (meta.LOCAL_ACOUSTIC_WAKE_THRESHOLD) {
    const threshold = Number(draft.LOCAL_ACOUSTIC_WAKE_THRESHOLD || meta.LOCAL_ACOUSTIC_WAKE_THRESHOLD.default || 0.5);
    const slider = el("input", { type: "range", min: 0, max: 100, step: 1, ariaLabel: "Wake sensitivity" });
    slider.value = Math.round(((WAKE.high - threshold) / (WAKE.high - WAKE.low)) * 100);
    setFill(slider);
    slider.addEventListener("input", () => {
      setFill(slider);
      const value = WAKE.high - (slider.value / 100) * (WAKE.high - WAKE.low);
      state.settings.draft.LOCAL_ACOUSTIC_WAKE_THRESHOLD = String(Math.round(value * 100) / 100);
      settingsChanged();
    });
    const reset = el("button", { className: "text-button reset", type: "button" }, "Reset");
    reset.hidden = String(threshold) === String(Number(meta.LOCAL_ACOUSTIC_WAKE_THRESHOLD.default));
    reset.addEventListener("click", () => {
      state.settings.draft.LOCAL_ACOUSTIC_WAKE_THRESHOLD = meta.LOCAL_ACOUSTIC_WAKE_THRESHOLD.default;
      renderSettings();
      settingsChanged();
    });
    panels.push(el("div", { className: "panel" }, settingRow({
      iconName: "spark", label: "Wake sensitivity", control: reset,
      body: [slider, el("div", { className: "scale" }, [el("span", {}, "Harder to wake"), el("span", {}, "Wakes easily")])],
    })));
  }

  const flags = [
    ["FACE_RECOGNITION_ENABLED", "face", "Recognize faces", "Greets people by name"],
    ["SPEAKER_FOLLOWING_ENABLED", "speaker", "Turn toward voices", "Looks at whoever is talking"],
    ["DISPLAY_NOW_PLAYING", "screen", "Show the song on the e-ink screen", ""],
    ["DISPLAY_MORNING_PAGE", "screen", "Morning page", "7:00–10:00: the day, the weather and a phrase in Spanish and Italian"],
    ["PHOTO_ARCHIVE_ENABLED", "gallery", "Keep photos in the gallery", "Photos he takes stay on the Mac mini"],
  ].filter(([key]) => meta[key]);
  if (flags.length) {
    panels.push(el("div", { className: "panel" }, flags.map(([key, iconName, label, sub]) => settingRow({ iconName, label, sub, control: switchFor(key, label) }))));
  }

  if (meta.REALTIME_PROVIDER && OPENAI_LIVE_KEYS.every((key) => meta[key])) {
    const { original } = state.settings;
    const live = draft.REALTIME_PROVIDER === "openai_live";
    const on = live && draft.OPENAI_LIVE_MODEL === LIVE_MODEL;
    const label = "Use GPT-Live 1.2 (Experimental)";
    const toggle = el("button", { className: "switch", type: "button", role: "switch", ariaLabel: label });
    toggle.setAttribute("aria-checked", String(on));
    toggle.addEventListener("click", () => {
      const next = state.settings.draft;
      if (on) {
        // Back to what was saved unless that was GPT-Live, so on-then-off changes nothing; GEMINI_LIVE_MODEL is never touched.
        next.REALTIME_PROVIDER = original.REALTIME_PROVIDER === "openai_live" ? "gemini" : original.REALTIME_PROVIDER;
        for (const key of OPENAI_LIVE_KEYS) next[key] = original[key];
      } else {
        next.REALTIME_PROVIDER = "openai_live";
        next.OPENAI_LIVE_MODEL = LIVE_MODEL;
        for (const key of OPENAI_LIVE_KEYS) next[key] = settingValue(key);
      }
      renderSettings();
      settingsChanged();
    });
    const sub = live && !on
      ? `Now ${draft.OPENAI_LIVE_MODEL || "gpt-live-1"}, set in the .env file. On: GPT-Live 1.2 with live video and Luna tools.`
      : "Off: Gemini Live. On: OpenAI GPT-Live 1.2 with live video and Luna tools.";
    const rows = [settingRow({ iconName: "spark", label, sub, control: toggle })];
    if (on) {
      rows.push(
        settingRow({ iconName: "speaker", label: "Voice", body: selectFor("OPENAI_LIVE_VOICE", meta.OPENAI_LIVE_VOICE.choices, "Voice", LIVE_VOICES) }),
        settingRow({ iconName: "camera", label: "Live camera video", sub: "Continuous camera stream (~$0.07/min vs $0.05/min)", control: switchFor("OPENAI_LIVE_VIDEO_ENABLED", "Live camera video") }),
        settingRow({ iconName: "chat", label: "Reply speed", body: selectFor("OPENAI_LIVE_SPEECH_EAGERNESS", meta.OPENAI_LIVE_SPEECH_EAGERNESS.choices, "Reply speed", LIVE_EAGERNESS) }),
      );
    }
    panels.push(el("h3", { className: "section-title" }, "Voice model (Experimental)"), el("div", { className: "panel" }, rows));
  }
  form.replaceChildren(...panels);
}

function settingsChanged() {
  const { original, draft } = state.settings;
  $("#save-bar").hidden = !Object.keys(draft).some((key) => draft[key] !== original[key]);
}

$("#settings-discard").addEventListener("click", () => {
  state.settings.draft = { ...state.settings.original };
  renderSettings();
  settingsChanged();
});

$("#settings").addEventListener("submit", (event) => {
  event.preventDefault();
  const { original, draft } = state.settings;
  const changes = {};
  for (const key of Object.keys(draft)) if (draft[key] !== original[key]) changes[key] = draft[key];
  if (!Object.keys(changes).length) return;
  run($("#settings-save"), async () => {
    await api("/api/settings", { method: "PUT", body: { changes } });
    $("#save-bar").hidden = true;
    try {
      await api("/api/restart", { method: "POST" });
      toast("Saved. Reachy is restarting.");
    } catch (error) {
      toast(`Saved. Restart Reachy for it to apply. ${error.message}`, "bad");
    }
    loadSettings();
  });
});

// Start -----------------------------------------------------------------------------------------

sessionStorage.removeItem("reachy-retry");  // loaded: a refused load starts counting again from zero
window.addEventListener("hashchange", showTab);
if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
api("/api/me").then((me) => {
  state.me = me;
  showTitle();
}).catch(() => {});
api("/api/status").then((status) => showPrivacy(status.privacy.on)).catch(() => {});
showTab();
