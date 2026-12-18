import assert from "node:assert/strict";
import test from "node:test";
import { describeVoice } from "../src/reachy_mini_conversation_app/static/js/components/voice-picker.js";

test("language and multilingual choices keep distinct backend IDs", () => {
  assert.deepEqual(describeVoice("en-clara_f"), {
    id: "en-clara_f", group: "English", code: "en", label: "Clara", detail: "Female",
  });
  assert.deepEqual(describeVoice("auto-clara_f"), {
    id: "auto-clara_f", group: "Multilingual", code: "auto", label: "Clara", detail: "Female",
  });
  assert.equal(describeVoice("fr-pro_f").label, "News anchor");
});

test("Robotic choices show the language of each Reachy voice", () => {
  assert.deepEqual(describeVoice("fr-reachy_r"), {
    id: "fr-reachy_r", group: "Robotic", code: "fr", label: "French", detail: "Reachy",
  });
  assert.equal(describeVoice("zh-reachy_r").label, "Mandarin");
});

test("presets and unfamiliar IDs stay selectable", () => {
  assert.deepEqual(describeVoice("Ono_Anna"), { id: "Ono_Anna", group: "Presets", label: "Ono Anna" });
  assert.equal(describeVoice("future-voice").id, "future-voice");
});
