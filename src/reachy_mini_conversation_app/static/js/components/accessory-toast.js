/**
 * "Accessory: …" / "Accessory removed": a short pill under the Talk caption
 * when an accessory is put on or taken off the reader, like the mobile app's.
 */

import { accessoryChangeText, onAccessoryChange } from "../accessory-badge.js";
import { h } from "../ui.js";

const TOAST_MS = 3000;

// The conversation app's hat, as in the header.
const HAT_SVG = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <path d="M7 14.5V5.5A1.5 1.5 0 0 1 8.5 4h7A1.5 1.5 0 0 1 17 5.5v9"/>
  <path d="M7 11.5h10"/>
  <path d="M7 14.5C4.3 14.9 2.5 15.6 2.5 16.5c0 1.4 4.3 2.5 9.5 2.5s9.5-1.1 9.5-2.5c0-.9-1.8-1.6-4.5-2"/>
  <path d="M7 14.5c1.4.4 3.1.6 5 .6s3.6-.2 5-.6"/>
</svg>`;

/** @returns {HTMLElement} the pill, which keeps its room while hidden. */
export function createAccessoryToast({ signal }) {
  let accessory = null;
  let timer = 0;
  const text = h("span");
  const toast = h(
    "div",
    { class: "talk__toast", role: "status", "aria-live": "polite", dataset: { visible: "false" } },
    h("span", { class: "talk__toast-icon", html: HAT_SVG }),
    text
  );

  // The first call is the current accessory: a baseline, not a change.
  const stop = onAccessoryChange((next) => {
    const message = accessory && accessoryChangeText(accessory, next);
    accessory = next;
    if (!message) return;
    text.textContent = message;
    toast.dataset.visible = "true";
    window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      toast.dataset.visible = "false";
    }, TOAST_MS);
  });
  signal.addEventListener(
    "abort",
    () => {
      stop();
      window.clearTimeout(timer);
    },
    { once: true }
  );

  return toast;
}
