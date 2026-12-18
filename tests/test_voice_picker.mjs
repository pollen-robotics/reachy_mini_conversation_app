import assert from "node:assert/strict";
import test from "node:test";
import { describeVoice, voiceChoices, voiceLanguageWarning } from "../src/reachy_mini_conversation_app/static/js/components/voice-picker.js";

test("language and multilingual choices keep distinct backend IDs", () => {
  assert.deepEqual(describeVoice("en-clara_f"), {
    id: "en-clara_f", group: "English", code: "en", label: "Clara", detail: "Female",
  });
  assert.deepEqual(describeVoice("auto-clara_f"), {
    id: "auto-clara_f", group: "Multilingual", code: "auto", label: "Clara", detail: "Female",
  });
  assert.equal(describeVoice("fr-pro_f").label, "News anchor");
});

test("Reachy appears once under Presets and preserves existing profile IDs", () => {
  const ids = ["Aiden", "en-reachy_r", "fr-reachy_r", "zh-reachy_r"];
  assert.deepEqual(voiceChoices(ids, "FR-Reachy_R"), [
    { id: "Aiden", group: "Presets", label: "Aiden" },
    { id: "fr-reachy_r", group: "Presets", label: "Robotic" },
  ]);
  assert.equal(voiceChoices(ids, "Aiden").length, 2);
  assert.equal(voiceChoices(["Aiden"], "").length, 1);
});

test("presets and unfamiliar IDs stay selectable", () => {
  assert.deepEqual(describeVoice("Ono_Anna"), { id: "Ono_Anna", group: "Presets", label: "Ono Anna" });
  assert.equal(describeVoice("future-voice").id, "future-voice");
});

test("warn before switching away from a voice's language, including auto-detection", () => {
  const german = { code: "de", name: "German" };
  assert.match(voiceLanguageWarning("fr-warm_f", german), /French.*German/);
  assert.equal(voiceLanguageWarning("fr-reachy_r", german), "");
  assert.equal(voiceLanguageWarning("fr-reachy_r", { code: "auto" }), "");
  assert.match(voiceLanguageWarning("it-warm_f", { code: "auto" }), /Italian.*other languages/);
  for (const id of ["de-emma_f", "de-reachy_r", "auto-nora_f", "Aiden"]) {
    assert.equal(voiceLanguageWarning(id, german), "");
  }
});
