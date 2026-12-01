/** Settings view: Hugging Face connection, voice, and runtime status. */

import {
  applyVoice,
  describeError,
  getCurrentVoice,
  getStatus,
  listVoices,
  saveBackendConfig,
  saveVoice,
  saveSpeechConfig,
  setGesturesEnabled,
  setGesturesLevel,
  untilReady,
} from "../api.js";
import { SHOW_LATENCIES_KEY } from "../constants.js";
import { h } from "../ui.js";
import { ROUTES } from "../constants.js";

const HF_CONNECTION_MODES = Object.freeze({
  DEPLOYED: "deployed",
  LOCAL: "local",
});

const DEFAULT_HF_HOST = "localhost";
const DEFAULT_HF_PORT = 8765;

const HF_MODE_HINTS = Object.freeze({
  [HF_CONNECTION_MODES.DEPLOYED]: "Uses the hosted Hugging Face backend. No API key required.",
  [HF_CONNECTION_MODES.LOCAL]: "Connects directly to the host and port below.",
});

export async function mountSettingsView({ outlet, signal, navigate }) {
  const connectionSection = buildConnectionSection({
    onSaved: () =>
      Promise.all([
        refreshStatus({ statusSection, connectionSection, speechSection, movementSection, signal }),
        refreshVoices({ voiceSection, signal }),
      ]),
  });
  const voiceSection = buildVoiceSection();
  const statusSection = buildStatusSection({ navigate });
  const speechSection = buildSpeechSection();
  const movementSection = buildMovementSection();
  const developerSection = buildDeveloperSection();

  const view = h(
    "section",
    { class: "view view--settings" },
    h(
      "header",
      { class: "view-header" },
      h("h1", { class: "view-title" }, "Settings"),
      h("p", { class: "view-subtitle" }, "Connection, voice, speech behavior, movement, and runtime state for Reachy Mini.")
    ),
    connectionSection.element,
    voiceSection.element,
    speechSection.element,
    movementSection.element,
    statusSection.element,
    developerSection
  );
  outlet.replaceChildren(view);

  await Promise.all([
    refreshStatus({ statusSection, connectionSection, speechSection, movementSection, signal }),
    refreshVoices({ voiceSection, signal }),
  ]);
}

function buildConnectionSection({ onSaved } = {}) {
  const hfModeSelect = h(
    "select",
    { class: "settings-select", name: "hf_mode" },
    h("option", { value: HF_CONNECTION_MODES.DEPLOYED }, "Hosted"),
    h("option", { value: HF_CONNECTION_MODES.LOCAL }, "Local")
  );
  const hfHostInput = h("input", {
    type: "text",
    name: "hf_host",
    autocomplete: "off",
    placeholder: DEFAULT_HF_HOST,
    value: DEFAULT_HF_HOST,
    class: "settings-input",
  });
  const hfPortInput = h("input", {
    type: "number",
    name: "hf_port",
    min: "1",
    max: "65535",
    step: "1",
    inputmode: "numeric",
    value: String(DEFAULT_HF_PORT),
    class: "settings-input",
  });
  const hfLocalFields = h(
    "div",
    { class: "settings-field-row", "data-role": "hf-local-fields" },
    h(
      "label",
      { class: "settings-field" },
      h("span", { class: "settings-label" }, "Host/IP"),
      hfHostInput
    ),
    h(
      "label",
      { class: "settings-field" },
      h("span", { class: "settings-label" }, "Port"),
      hfPortInput
    )
  );
  const hint = h("p", { class: "settings-hint" }, "");
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  const submitButton = h("button", { type: "submit", class: "btn btn--primary" }, "Save connection");

  const form = h(
    "form",
    { class: "settings-form" },
    h(
      "label",
      { class: "settings-field" },
      h("span", { class: "settings-label" }, "Hugging Face connection"),
      hfModeSelect
    ),
    hfLocalFields,
    hint,
    h("div", { class: "settings-actions" }, submitButton),
    status
  );

  const element = h(
    "section",
    { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Connection"),
    form
  );

  function syncLocalFields() {
    const isLocal = hfModeSelect.value === HF_CONNECTION_MODES.LOCAL;
    hfLocalFields.style.display = isLocal ? "" : "none";
    hfHostInput.disabled = !isLocal;
    hfPortInput.disabled = !isLocal;
    hfHostInput.required = isLocal;
    hfPortInput.required = isLocal;
    hint.textContent = HF_MODE_HINTS[hfModeSelect.value] || "";
  }

  hfModeSelect.addEventListener("change", syncLocalFields);

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submitButton.disabled) return;
    submitButton.disabled = true;
    hfModeSelect.disabled = true;
    hfHostInput.disabled = true;
    hfPortInput.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      const payload = { hf_mode: hfModeSelect.value };
      if (hfModeSelect.value === HF_CONNECTION_MODES.LOCAL) {
        payload.hf_host = hfHostInput.value.trim();
        if (hfPortInput.value) {
          payload.hf_port = Number.parseInt(hfPortInput.value, 10);
        }
      }
      const result = await saveBackendConfig(payload);
      status.textContent =
        result?.message || (result?.requires_restart ? "Saved. Restart the app to apply." : "Saved.");
      await onSaved?.();
    } catch (error) {
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      submitButton.disabled = false;
      hfModeSelect.disabled = false;
      syncLocalFields();
      form.removeAttribute("aria-busy");
    }
  });

  syncLocalFields();

  return {
    element,
    syncFromStatus(payload) {
      if (Object.values(HF_CONNECTION_MODES).includes(payload?.hf_connection_mode)) {
        hfModeSelect.value = payload.hf_connection_mode;
      }
      if (payload?.hf_direct_host) {
        hfHostInput.value = payload.hf_direct_host;
      }
      if (payload?.hf_direct_port != null) {
        hfPortInput.value = String(payload.hf_direct_port);
      }
      syncLocalFields();
    },
  };
}

function buildVoiceSection() {
  const select = h(
    "select",
    { class: "settings-select", name: "voice", disabled: "disabled" },
    h("option", { value: "" }, "Loading voices…")
  );
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  // Apply lasts until the personality changes; Save makes it the personality's own voice.
  const submitButton = h(
    "button",
    { type: "submit", class: "btn btn--primary", disabled: "disabled" },
    "Apply voice"
  );
  const saveButton = h(
    "button",
    { type: "button", class: "btn btn--secondary", disabled: "disabled" },
    "Save for personality"
  );
  const form = h(
    "form",
    { class: "settings-form" },
    h("label", { class: "settings-field" }, h("span", { class: "settings-label" }, "Voice"), select),
    h("div", { class: "settings-actions" }, submitButton, saveButton),
    status
  );

  const element = h(
    "section",
    { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Voice"),
    form
  );

  async function runVoiceAction({ action, pending, done, failure }) {
    if (submitButton.disabled || !select.value) return;
    submitButton.disabled = true;
    saveButton.disabled = true;
    select.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.classList.remove("is-error");
    status.textContent = pending;
    try {
      const result = await action(select.value);
      status.textContent = result?.status || done;
    } catch (error) {
      status.textContent = `${failure}: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      submitButton.disabled = !select.value;
      saveButton.disabled = !select.value;
      select.disabled = !select.value;
      form.removeAttribute("aria-busy");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    runVoiceAction({
      action: applyVoice,
      pending: "Applying…",
      done: "Voice applied.",
      failure: "Failed to apply",
    });
  });

  saveButton.addEventListener("click", () => {
    runVoiceAction({
      action: saveVoice,
      pending: "Saving…",
      done: "Voice saved for this personality.",
      failure: "Failed to save",
    });
  });

  return {
    element,
    setOptions(voices, current) {
      select.replaceChildren();
      if (!voices.length) {
        select.appendChild(h("option", { value: "" }, "No voices available"));
        select.disabled = true;
        submitButton.disabled = true;
        saveButton.disabled = true;
        status.textContent = "Voices are unavailable right now.";
        return;
      }
      for (const v of voices) {
        const opt = h("option", { value: v }, v);
        if (v === current) opt.selected = true;
        select.appendChild(opt);
      }
      select.disabled = false;
      submitButton.disabled = false;
      saveButton.disabled = false;
      status.textContent = "";
    },
  };
}

function buildSpeechSection() {
  const localVad = h("input", { type: "checkbox", name: "local_vad_enabled", disabled: "disabled" });
  const localBargeIn = h("input", { type: "checkbox", name: "local_barge_in_enabled", disabled: "disabled" });
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  const submitButton = h("button", { type: "submit", class: "btn btn--primary", disabled: "disabled" }, "Save speech settings");
  const form = h("form", { class: "settings-form" },
    h("label", { class: "settings-toggle" }, localVad,
      h("span", {}, h("strong", {}, "Local speech detection"),
        h("span", { class: "settings-hint" }, "Detect speech on the robot to pause antenna and idle movement sooner."))),
    h("label", { class: "settings-toggle" }, localBargeIn,
      h("span", {}, h("strong", {}, "Local barge-in"),
        h("span", { class: "settings-hint" }, "Stop the robot's speech sooner when you speak. Requires local speech detection."))),
    h("p", { class: "settings-hint" }, "Changes are saved and reconnect the conversation to apply."),
    h("div", { class: "settings-actions" }, submitButton), status);
  const element = h("section", { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Speech behavior"), form);

  localVad.addEventListener("change", () => { localBargeIn.disabled = !localVad.checked; });

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (submitButton.disabled) return;
    submitButton.disabled = true;
    localVad.disabled = true;
    localBargeIn.disabled = true;
    form.setAttribute("aria-busy", "true");
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      const result = await saveSpeechConfig({ local_vad_enabled: localVad.checked, local_barge_in_enabled: localBargeIn.checked });
      localVad.checked = result.local_vad_enabled;
      localBargeIn.checked = result.local_barge_in_enabled;
      status.textContent = result.message || "Saved.";
    } catch (error) {
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      submitButton.disabled = false;
      localVad.disabled = false;
      localBargeIn.disabled = !localVad.checked;
      form.removeAttribute("aria-busy");
    }
  });
  return {
    element,
    syncFromStatus(payload) {
      localVad.checked = payload.local_vad_enabled;
      localBargeIn.checked = payload.local_barge_in_enabled;
      localVad.disabled = false;
      localBargeIn.disabled = !localVad.checked;
      submitButton.disabled = false;
    },
  };
}

// Expressiveness stops, calmest first; the backend maps each to how sure the gesture model must be.
const GESTURE_LEVELS = [
  { value: "when_necessary", label: "When necessary", hint: "Only for clearly emotional sentences." },
  { value: "when_sure", label: "When sure", hint: "When the model is confident a gesture fits. The default." },
  { value: "when_unsure", label: "Even when unsure", hint: "More gestures, including some that don't fit." },
  {
    value: "every_sentence",
    label: "Every sentence",
    hint: "Also fills the robot's other sentences with a calm nod or thinking look, unless it already reacted to you.",
  },
];
const DEFAULT_GESTURE_STOP = GESTURE_LEVELS.findIndex((level) => level.value === "when_sure");

function gestureStop(level) {
  const index = GESTURE_LEVELS.findIndex((entry) => entry.value === level);
  return index === -1 ? DEFAULT_GESTURE_STOP : index;
}

function buildMovementSection() {
  const gestures = h("input", { type: "checkbox", name: "gestures_enabled", disabled: "disabled" });
  const status = h("p", { class: "settings-status", role: "status", "aria-live": "polite" });
  const expressiveness = h("input", {
    type: "range",
    name: "gestures_expressiveness",
    min: "0",
    max: String(GESTURE_LEVELS.length - 1),
    step: "1",
    value: String(DEFAULT_GESTURE_STOP),
    disabled: "disabled",
    "aria-label": "Expressiveness",
  });
  const expressivenessValue = h("span", { class: "settings-range-value" });
  const expressivenessHint = h("p", { class: "settings-hint" });
  const showGestureStop = (index) => {
    expressivenessValue.textContent = GESTURE_LEVELS[index].label;
    expressivenessHint.textContent = GESTURE_LEVELS[index].hint;
  };
  showGestureStop(DEFAULT_GESTURE_STOP);
  const expressivenessPanel = h("details", { class: "settings-subsection" },
    h("summary", {}, "Expressiveness"),
    h("div", { class: "settings-range" },
      h("div", { class: "settings-range-row" },
        h("span", { class: "settings-hint" }, "Calm"),
        expressiveness,
        h("span", { class: "settings-hint" }, "Lively")),
      expressivenessValue,
      expressivenessHint));
  const element = h("section", { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Movement"),
    h("div", { class: "settings-form" },
      h("label", { class: "settings-toggle" }, gestures,
        h("span", {}, h("strong", {}, "Gestures while talking"),
          h("span", { class: "settings-hint" },
            "Play a short emotion that fits what the robot says and hears. The first time, a 118 MB model downloads after the next reply."))),
      expressivenessPanel,
      status));

  // Saved and applied as soon as it is switched: the conversation reads it for every sentence.
  gestures.addEventListener("change", async () => {
    const wanted = gestures.checked;
    gestures.disabled = true;
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      const result = await setGesturesEnabled(wanted);
      gestures.checked = result.enabled;
      status.textContent = result.enabled ? "Gestures on." : "Gestures off.";
    } catch (error) {
      gestures.checked = !wanted;
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      gestures.disabled = false;
      expressiveness.disabled = !gestures.checked;
    }
  });

  let savedStop = DEFAULT_GESTURE_STOP;
  expressiveness.addEventListener("input", () => {
    showGestureStop(Number(expressiveness.value));
  });
  // Saved when the slider is released, not on every step it passes through.
  expressiveness.addEventListener("change", async () => {
    const wanted = Number(expressiveness.value);
    expressiveness.disabled = true;
    status.classList.remove("is-error");
    status.textContent = "Saving…";
    try {
      const result = await setGesturesLevel(GESTURE_LEVELS[wanted].value);
      savedStop = gestureStop(result.level);
      status.textContent = "Expressiveness saved.";
    } catch (error) {
      status.textContent = `Failed to save: ${describeError(error)}`;
      status.classList.add("is-error");
    } finally {
      expressiveness.value = String(savedStop);
      showGestureStop(savedStop);
      expressiveness.disabled = !gestures.checked;
    }
  });
  return {
    element,
    syncFromStatus(payload) {
      gestures.checked = Boolean(payload.gestures_enabled);
      gestures.disabled = false;
      if (typeof payload.gestures_level === "string") {
        savedStop = gestureStop(payload.gestures_level);
        expressiveness.value = String(savedStop);
        showGestureStop(savedStop);
      }
      expressiveness.disabled = !gestures.checked;
    },
  };
}

function buildDeveloperSection() {
  const showLatencies = h("input", {
    type: "checkbox",
    name: "show_latencies",
    checked: localStorage.getItem(SHOW_LATENCIES_KEY) === "1",
    onChange: (event) => localStorage.setItem(SHOW_LATENCIES_KEY, event.target.checked ? "1" : "0"),
  });
  return h(
    "details",
    { class: "settings-section settings-developer" },
    h("summary", { class: "settings-section-title" }, "Developer options"),
    h(
      "div",
      { class: "settings-form" },
      h(
        "label",
        { class: "settings-toggle" },
        showLatencies,
        h(
          "span",
          {},
          h("strong", {}, "Show response latencies"),
          h("span", { class: "settings-hint" }, "Adds the backend's timing breakdown under each reply in the conversation panel.")
        )
      )
    )
  );
}

function buildStatusSection({ navigate } = {}) {
  const list = h(
    "dl",
    { class: "settings-status-grid" },
    statusRow("Backend", "Loading…")
  );
  const element = h(
    "section",
    { class: "settings-section" },
    h("h2", { class: "settings-section-title" }, "Current state"),
    list
  );

  return {
    element,
    render(payload) {
      list.replaceChildren();
      list.appendChild(statusRow("HF connection", formatHfMode(payload.hf_connection_mode)));
      if (payload.hf_connection_mode === HF_CONNECTION_MODES.LOCAL) {
        list.appendChild(statusRow("HF target", formatHfTarget(payload)));
      }
      list.appendChild(
        statusRow(
          "Configuration",
          payload.has_hf_connection ? "Ready" : "Missing",
          payload.has_hf_connection ? "ok" : "warn"
        )
      );
      const backendState = payload.backend_connected
        ? "connected"
        : payload.backend_connection_state || "not_started";
      const backendLabels = {
        connected: "Connected",
        connecting: "Connecting…",
        disconnected: "Disconnected",
        not_started: "Not started",
        restart_required: "Restart required",
        waiting_for_config: "Waiting for configuration",
      };
      list.appendChild(
        statusRow(
          "Backend",
          backendLabels[backendState] || "Unavailable",
          backendState === "connected" ? "ok" : backendState === "not_started" ? undefined : "warn"
        )
      );
      if (payload.backend_error) {
        list.appendChild(statusRow("Backend error", payload.backend_error, "warn"));
      }
      if (payload.requires_restart) {
        list.appendChild(statusRow("Restart", "Required to apply changes", "warn"));
      }
      list.append(...accessoryReaderRows(payload, navigate));
    },
    renderUnavailable(error) {
      list.replaceChildren(statusRow("Backend", `Unavailable: ${describeError(error)}`, "warn"));
    },
  };
}

/**
 * The NFC accessory reader. No add-on fitted is the ordinary state of a robot,
 * not a warning, so it stays grey and offers the explanation instead. Only a
 * genuine fault — port busy, link lost — is amber and says what went wrong.
 */
function accessoryReaderRows(payload, navigate) {
  const rows = [];
  if (payload.nfc_connected) {
    rows.push(statusRow("Accessory reader", "Connected", "ok"));
  } else if (payload.nfc_enabled === false) {
    // Someone switched it off on purpose: nothing to explain or to buy.
    rows.push(statusRow("Accessory reader", "Turned off"));
  } else {
    const label = payload.nfc_supported ? "Not connected" : "Not installed on this robot";
    rows.push(statusRow("Accessory reader", [label, accessoryHelpButton(navigate)]));
  }
  // The daemon clears it as soon as the chip answers, and console.py drops the
  // one that only means "no add-on fitted", so this is a fault worth the amber.
  if (payload.nfc_error) {
    rows.push(statusRow("Accessory reader error", payload.nfc_error, "warn"));
  }
  return rows;
}

/** Sends the reader to the page that explains what the feature needs. */
function accessoryHelpButton(navigate) {
  if (!navigate) return null;
  return h(
    "button",
    {
      type: "button",
      class: "settings-status-help",
      "aria-label": "What does the accessory feature require?",
      title: "What does the accessory feature require?",
      onClick: () => navigate(ROUTES.ACCESSORY),
    },
    "?"
  );
}

function statusRow(label, value, tone) {
  return h(
    "div",
    { class: ["settings-status-row", tone && `is-${tone}`] },
    h("dt", { class: "settings-status-label" }, label),
    h("dd", { class: "settings-status-value" }, value)
  );
}

function formatHfMode(mode) {
  if (mode === HF_CONNECTION_MODES.LOCAL) return "Local";
  if (mode === HF_CONNECTION_MODES.DEPLOYED) return "Hosted";
  return "-";
}

function formatHfTarget(payload) {
  const host = payload?.hf_direct_host;
  const port = payload?.hf_direct_port;
  if (!host) return "-";
  return `${host}:${port || DEFAULT_HF_PORT}`;
}

async function refreshStatus({ statusSection, connectionSection, speechSection, movementSection, signal }) {
  try {
    const payload = await untilReady(getStatus, signal);
    if (signal.aborted) return;
    statusSection.render(payload);
    connectionSection.syncFromStatus(payload);
    speechSection.syncFromStatus(payload);
    movementSection.syncFromStatus(payload);
  } catch (error) {
    if (signal.aborted) return;
    statusSection.renderUnavailable(error);
  }
}

async function refreshVoices({ voiceSection, signal }) {
  let voices = [];
  let current = "";
  try {
    voices = await untilReady(listVoices, signal);
  } catch {
    voices = [];
  }
  if (signal.aborted) return;
  try {
    const data = await getCurrentVoice();
    current = data?.voice || "";
  } catch {
    current = "";
  }
  if (signal.aborted) return;
  voiceSection.setOptions(voices, current);
}
