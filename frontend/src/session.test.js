import { beforeEach, describe, expect, it, vi } from 'vitest';

import { getSessionId, SESSION_STORAGE_KEY } from './session';

const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

describe('session id', () => {
  beforeEach(() => {
    window.sessionStorage.clear();
  });

  it('creates a UUID once per tab and reuses it', () => {
    const first = getSessionId();
    const second = getSessionId();

    expect(first).toMatch(UUID_V4);
    expect(second).toBe(first);
    expect(window.sessionStorage.getItem(SESSION_STORAGE_KEY)).toBe(first);
  });

  it('still returns a valid id when storage is unavailable', () => {
    vi.spyOn(window.sessionStorage, 'getItem').mockImplementation(() => {
      throw new Error('storage disabled');
    });

    const id = getSessionId();
    expect(id).toMatch(UUID_V4);
  });
});
