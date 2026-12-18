import { h, prettifyProfileName } from "../ui.js";

const languages = new Intl.DisplayNames(["en"], { type: "language" });
const specialGroups = ["Presets", "Multilingual", "Robotic"];

// Only labels come from the ID format. Always send the original catalog value.
export function describeVoice(id) {
  const match = id.match(/^([a-z]{2}|auto)-(.+)_([fmr])$/i);
  const code = match?.[1].toLowerCase();
  const name = match?.[2] || id;
  const kind = match?.[3].toLowerCase();
  const label = name === "pro" ? "News anchor" : prettifyProfileName(name) || id;
  if (!code) return { id, group: "Presets", label };
  const language = code === "zh" ? "Mandarin" : code === "auto" ? "Multilingual" : languages.of(code);
  if (kind === "r") return { id, code, group: "Robotic", label: language, detail: label };
  return { id, code, group: language, label, detail: kind === "f" ? "Female" : "Male" };
}

/** Only language-specific voices have a known mismatch. */
export function voiceLanguageWarning(id, target) {
  const { code, group, label } = describeVoice(id);
  if (!code || code === "auto" || code === target.code) return "";
  const source = group === "Robotic" ? label : group;
  const destination = target.code === "auto" ? "other languages" : target.name;
  return `Your selected voice is set up for ${source}. It may sound different in ${destination}. You can change it in Settings → Voice.`;
}

/** Build the same voice chooser for live settings and saved personality edits. */
export function voicePicker(voices, current, { allowDefault = false } = {}) {
  const choices = voices.map(describeVoice);
  const match = choices.find(({ id }) => id.toLowerCase() === current.toLowerCase());
  // Keep a hosted choice intact when editing a personality offline or in local mode.
  const unavailable = allowDefault && current && !match ? describeVoice(current) : null;
  let selected = match || (allowDefault ? unavailable : choices[0]);
  const value = h("input", { type: "hidden", name: "voice" });
  const summary = h("span", { class: "voice-summary", "aria-live": "polite" });
  const grid = h("div", { class: "voice-grid" });
  const groups = [...new Set(choices.map(({ group }) => group))];
  const byLanguage = groups.filter((group) => !specialGroups.includes(group)).sort();
  const filter = h("select", { class: "settings-select", onChange: render },
    ...specialGroups.filter((group) => groups.includes(group)).map((group) => h("option", { value: group }, group)),
    byLanguage.length > 0 && h("optgroup", { label: "Languages" },
      ...byLanguage.map((group) => h("option", { value: group }, group)))
  );
  if (match) filter.value = match.group;

  function choose(voice) {
    selected = voice;
    value.value = voice?.id || "";
    summary.textContent = voice ? `Selected · ${voice.label}` : "Default voice";
    if (voice?.group === "Robotic") summary.textContent = `Selected · ${voice.detail} · ${voice.label}`;
    if (voice && filter.value !== voice.group) summary.textContent += ` · ${voice.group}`;
    if (voice && voice === unavailable) summary.textContent += " (unavailable)";
  }

  function card(voice) {
    const id = voice?.id || "";
    return h("label", { class: "voice-card" },
      h("input", { type: "radio", name: "voice-choice", value: id, checked: value.value === id,
        onChange: () => choose(voice) }),
      voice?.label || "Default voice",
      voice?.detail && h("small", {}, voice.detail)
    );
  }

  function render() {
    choose(selected);
    const visible = choices.filter(({ group }) => group === filter.value);
    visible.sort((a, b) => a.label.localeCompare(b.label) || a.id.localeCompare(b.id));
    grid.replaceChildren(...visible.map(card));
  }

  render();
  return h("fieldset", { class: "voice-picker", "aria-label": "Voice" },
    value,
    h("div", { class: "voice-heading" }, h("h2", { class: "settings-section-title" }, "Voice"), summary),
    groups.length > 1 && h("label", { class: "settings-field" }, "Voice group", filter),
    allowDefault && card(null),
    grid
  );
}
