// One id per browser tab, kept for the tab's lifetime.
//
// The backend stores it on the `sessions` row and on each translation, so
// Postgres really holds session data (Slide 15) instead of leaving the only
// notion of a session inside the WebSocket process. sessionStorage is used
// rather than localStorage: a new tab is a new session.

const KEY = 'isl.session_id';

export const SESSION_STORAGE_KEY = KEY;

function randomId() {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID();
  }

  // RFC 4122 v4 fallback for older browsers.
  const bytes = new Uint8Array(16);
  if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
    crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < 16; i += 1) bytes[i] = Math.floor(Math.random() * 256);
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0'));
  return [
    hex.slice(0, 4).join(''),
    hex.slice(4, 6).join(''),
    hex.slice(6, 8).join(''),
    hex.slice(8, 10).join(''),
    hex.slice(10, 16).join(''),
  ].join('-');
}

export function getSessionId() {
  try {
    const existing = window.sessionStorage.getItem(KEY);
    if (existing) return existing;
    const created = randomId();
    window.sessionStorage.setItem(KEY, created);
    return created;
  } catch {
    // Storage can throw in private/locked-down contexts; the request must
    // still carry a valid id, it just will not be shared across calls.
    return randomId();
  }
}
