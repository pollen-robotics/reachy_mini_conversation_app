/** JSON-RPC-over-WebSocket client for the settings backend (/rpc). */

const DEFAULT_TIMEOUT_MS = 8000;
const TOOL_SPACE_TIMEOUT_MS = 60000;

const RPC_URL = `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/rpc`;

class RpcError extends Error {
  constructor(message, reason, data = {}) {
    super(message || reason || "rpc error");
    // Views branch on error.body.error (the stable reason); keep that contract.
    this.body = { ...data, error: reason };
    this.reason = reason;
  }
}

let socket = null;
let connecting = null;
let rpcCounter = 0;
const pending = new Map(); // id -> { resolve, reject, timer }
const subscribers = new Map(); // method -> Set<cb>

/** Open (or reuse) the shared /rpc socket. Resolves once OPEN, rejects on fail. */
function connect() {
  if (socket && socket.readyState === WebSocket.OPEN) return Promise.resolve();
  if (connecting) return connecting;
  connecting = new Promise((resolve, reject) => {
    let opened = false;
    const ws = new WebSocket(RPC_URL);
    socket = ws;
    ws.onopen = () => {
      opened = true;
      connecting = null;
      resolve();
    };
    ws.onmessage = (ev) => handleMessage(JSON.parse(ev.data));
    ws.onclose = () => {
      socket = null;
      connecting = null;
      for (const p of pending.values()) {
        clearTimeout(p.timer);
        p.reject(new RpcError("connection closed", "disconnected"));
      }
      pending.clear();
      if (!opened) reject(new RpcError("cannot reach /rpc", "disconnected"));
      // Keep the event stream alive while anyone is listening, across drops and
      // when the page loads before the app has mounted /rpc.
      if (subscribers.size > 0) setTimeout(() => connect().catch(() => {}), 1000);
    };
  });
  return connecting;
}

function handleMessage(msg) {
  if (msg.id != null && ("result" in msg || "error" in msg)) {
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    clearTimeout(p.timer);
    if (msg.error) p.reject(new RpcError(msg.error.message, msg.error.data?.reason, msg.error.data));
    else p.resolve(msg.result);
    return;
  }
  if (typeof msg.method === "string") {
    const cbs = subscribers.get(msg.method);
    if (cbs) for (const cb of cbs) {
      try {
        cb(msg.params || {});
      } catch (e) {
        console.error(`subscribe(${msg.method}) callback threw:`, e);
      }
    }
  }
}

/** Call a JSON-RPC method and await its result. Rejects with RpcError. */
export async function rpcCall(method, params = {}, { timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
  await connect();
  if (!socket || socket.readyState !== WebSocket.OPEN) {
    throw new RpcError("not connected", "disconnected");
  }
  const id = `ui-${++rpcCounter}`;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new RpcError(`timed out: ${method}`, "timeout"));
    }, timeoutMs);
    pending.set(id, { resolve, reject, timer });
    socket.send(JSON.stringify({ jsonrpc: "2.0", id, method, params }));
  });
}

/** Subscribe to a one-way notification (event). Returns an unsubscribe fn. */
export function subscribe(method, cb) {
  let set = subscribers.get(method);
  if (!set) {
    set = new Set();
    subscribers.set(method, set);
  }
  set.add(cb);
  connect().catch(() => {});
  return () => {
    const current = subscribers.get(method);
    current?.delete(cb);
    if (current?.size === 0) subscribers.delete(method);
  };
}

const STARTUP_POLL_MS = 2000;
const STARTUP_DEADLINE_MS = 90000;
// Errors a backend still coming up returns; anything else is real and surfaces at once.
const STARTUP_REASONS = new Set(["disconnected", "timeout", "loop_unavailable"]);

/** Retry a request while the backend is still coming up at startup. */
export async function untilReady(requestFn, signal, onRetry) {
  const deadline = Date.now() + STARTUP_DEADLINE_MS;
  let notified = false;
  for (;;) {
    try {
      return await requestFn();
    } catch (error) {
      if (!STARTUP_REASONS.has(error?.reason) || signal.aborted || Date.now() >= deadline) throw error;
      if (!notified) {
        notified = true;
        onRetry?.();
      }
    }
    await new Promise((resolve) => setTimeout(resolve, STARTUP_POLL_MS));
    if (signal.aborted) throw new Error("view unmounted");
  }
}

export const getStatus = () => rpcCall("conversation.status");

export const listPersonalities = () => rpcCall("personalities.list");
export const loadPersonality = (name) => rpcCall("personalities.load", { name });
export const savePersonality = (payload) => rpcCall("personalities.save", payload);
export const applyPersonality = (name, { persist = false, force = false } = {}) =>
  rpcCall("personalities.apply", { name, persist, force });
export const deletePersonality = (name) => rpcCall("personalities.delete", { name });

export const getConversationHistory = () => rpcCall("conversation.history");
export const getMicState = () => rpcCall("conversation.mic", {});
export const setMicMuted = (muted) => rpcCall("conversation.mic", { muted });

export const listVoices = () => rpcCall("voices.list");
export const getCurrentVoice = () => rpcCall("voices.current");
export const applyVoice = (voice) => rpcCall("voices.apply", { voice });
export const saveVoice = (voice) => rpcCall("voices.save", { voice });

export const getLanguage = () => rpcCall("language.get");
/** scope: "profile" saves for the active personality only, "all" for every personality. */
export const setLanguage = (language, scope) => rpcCall("language.set", { language, scope });

export const saveBackendConfig = (payload) => rpcCall("backend.config", payload);
export const saveSpeechConfig = (payload) => rpcCall("speech.config", payload);
export const setGesturesEnabled = (enabled) => rpcCall("gestures.set_enabled", { enabled });
/** level: "when_necessary", "when_sure", "when_unsure" or "every_sentence", calmest first. */
export const setGesturesLevel = (level) => rpcCall("gestures.set_level", { level });

export const listToolSpaces = () => rpcCall("tool_spaces.list");
/** options, for a custom MCP server only: alias, token, allow_insecure_http. */
export const addToolSpace = (slug, options = {}) =>
  rpcCall("tool_spaces.add", { slug, ...options }, { timeoutMs: TOOL_SPACE_TIMEOUT_MS });
export const removeToolSpace = (slug) =>
  rpcCall("tool_spaces.remove", { slug }, { timeoutMs: TOOL_SPACE_TIMEOUT_MS });
export const getToolSpaceStatuses = () =>
  rpcCall("tool_spaces.status", {}, { timeoutMs: TOOL_SPACE_TIMEOUT_MS });
export const searchToolSpaces = (query) =>
  rpcCall("tool_spaces.search", { query }, { timeoutMs: TOOL_SPACE_TIMEOUT_MS });

export const getProfileTools = (profile) =>
  rpcCall("profile_tools.get", profile ? { profile } : {});
export const saveProfileTools = (profile, enabledTools) =>
  rpcCall("profile_tools.save", { profile, enabled_tools: enabledTools });
export const getRfidStatus = () => rpcCall("rfid.status");
export const linkRfidTag = (personality) =>
  rpcCall("rfid.link_tag", { personality }, { timeoutMs: TOOL_SPACE_TIMEOUT_MS });
export const eraseRfidTag = (full = false) =>
  rpcCall("rfid.erase", { full }, { timeoutMs: TOOL_SPACE_TIMEOUT_MS });
export const openAddOnStore = () => rpcCall("rfid.open_add_on_store");

export const resetProfileTools = (profile) =>
  rpcCall("profile_tools.reset", { profile });

/** Backend error codes that need friendlier copy than the raw code. */
const ERROR_MESSAGES = Object.freeze({
  invalid_backend: "Unknown backend selected.",
  empty_key: "An API key is required for this backend.",
  empty_hf_host: "Enter a Hugging Face host.",
  invalid_hf_host: "That Hugging Face host doesn't look right.",
  invalid_hf_port: "That Hugging Face port doesn't look right.",
  invalid_hf_mode: "Unknown Hugging Face mode.",
  missing_hf_session_url: "Couldn't reach the Hugging Face Space. Check it's running.",
  invalid_name: "Enter a valid profile name.",
  invalid_instructions: "Enter personality instructions.",
  profile_exists: "A personality with this name already exists.",
  invalid_tool_selection: "One or more selected tools are no longer available.",
  unknown_profile: "That personality is no longer available.",
  missing_voice: "Choose a voice first.",
  voice_save_unavailable: "Saving a voice isn't available right now.",
  profile_locked: "Profile switching is locked by the administrator.",
  profile_in_use: "This personality is active or set to load at startup. Switch to another one first.",
  not_deletable: "This personality can't be deleted.",
  loop_unavailable: "Reachy is still starting up. Try again in a moment.",
  tool_space_not_installed: "That Tool Space is no longer installed.",
});

/** Map a thrown error to user-facing copy, falling back to its raw message. */
export function describeError(error) {
  const code = error?.body?.error;
  return ERROR_MESSAGES[code] || error?.body?.detail || error?.message || String(error);
}
