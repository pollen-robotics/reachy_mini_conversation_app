/**
 * What is on the NFC reader right now: drives the header's accessory icon and
 * the Talk view's "Accessory: …" toast.
 *
 * Tracked for the life of the page (the views come and go), from the poller's
 * `rfid.tag` broadcasts and one status read at start.
 */

import { getRfidStatus, subscribe, untilReady } from "./api.js";
import { prettifyProfileName } from "./ui.js";

// What to show before the first answer, and whenever the reader cannot be read.
const NO_READER = Object.freeze({ state: "unavailable", personality: null });
const ON_READER = Object.freeze(["blank", "known", "unknown"]);

let started = false;
let lastAccessory = NO_READER;
const listeners = new Set();
// Tracking lives as long as the page, unlike a view that unmounts.
const neverAborts = new AbortController().signal;

/** Start tracking the reader, and keep the header's accessory icon in step. Safe to call twice. */
export function startAccessoryTracking() {
  if (started) return;
  started = true;

  const link = document.querySelector('[data-component="accessory-link"]');
  if (link) {
    onAccessoryChange((accessory) => {
      link.hidden = accessory.state === "unavailable";
      link.toggleAttribute("data-on", isOnReader(accessory));
      link.dataset.state = accessory.state;
    });
  }

  // The poller broadcasts whether or not there is a reader to read, so the
  // state in the payload is what says which of the two this is.
  subscribe("rfid.tag", (payload) => update(payload?.accessory));

  void (async () => {
    try {
      // The desktop panel loads this page as the app starts, well before /rpc
      // answers; without the retry the reader would read "Unavailable" all session.
      const status = await untilReady(getRfidStatus, neverAborts);
      update(status?.accessory);
    } catch (error) {
      console.warn("Accessory reader unavailable:", error);
      update(NO_READER);
    }
  })();
}

/** True while an accessory (blank, linked or unrecognized) sits on the reader. */
export function isOnReader(accessory) {
  return ON_READER.includes(accessory.state);
}

/**
 * The toast for an accessory put on or taken off the reader, or null.
 *
 * Coming from `unavailable` is the first reading (or the reader coming back),
 * and going to it is the reader going away: neither is someone handling an
 * accessory, so both stay quiet. Same rules as the mobile app.
 */
export function accessoryChangeText(prev, next) {
  if (prev.state === "unavailable" || next.state === "unavailable") return null;
  const was = isOnReader(prev);
  if (!isOnReader(next)) return was ? "Accessory removed" : null;
  if (was && prev.state === next.state && prev.personality === next.personality) return null;
  if (next.state === "known") return `Accessory: ${prettifyProfileName(next.personality)}`;
  return next.state === "blank" ? "Blank accessory" : "Unrecognized accessory";
}

function update(accessory) {
  lastAccessory = accessory || NO_READER;
  for (const listener of listeners) {
    try {
      listener(lastAccessory);
    } catch (error) {
      console.error("accessory listener threw:", error);
    }
  }
}

/** Observe accessory changes, starting with the current one. Returns an unsubscribe function. */
export function onAccessoryChange(listener) {
  listeners.add(listener);
  listener(lastAccessory);
  return () => listeners.delete(listener);
}
