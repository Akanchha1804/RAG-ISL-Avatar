import { describe, expect, it, vi } from 'vitest';
import { loadAvatarModel } from './avatarModelLoader';

function model() {
  const geometry = { dispose: vi.fn() };
  const material = { dispose: vi.fn() };
  return { scene: { traverse: (callback) => callback({ geometry, material }) }, geometry, material };
}

describe('avatar model lifecycle', () => {
  it('ignores and disposes an old model that arrives after the new viewport loads', () => {
    const requests = [];
    const loader = { load: (_url, done, _progress, error) => requests.push({ done, error }) };
    let current;
    const onLoad = vi.fn((gltf) => { current = gltf; });
    const onError = vi.fn();
    const cancelOld = loadAvatarModel(loader, '/avatar/model.vrm', onLoad, onError);
    cancelOld();
    loadAvatarModel(loader, '/avatar/model.vrm', onLoad, onError);
    const old = model();
    const fresh = model();
    requests[1].done(fresh);
    requests[0].done(old);
    expect(current).toBe(fresh);
    expect(onLoad).toHaveBeenCalledTimes(1);
    expect(old.geometry.dispose).toHaveBeenCalledOnce();
    expect(old.material.dispose).toHaveBeenCalledOnce();
    expect(fresh.geometry.dispose).not.toHaveBeenCalled();
    requests[0].error(new Error('late old failure'));
    expect(onError).not.toHaveBeenCalled();
  });

  it('reports failures for the active viewport', () => {
    let failure;
    const loader = { load: (_url, _done, _progress, error) => { failure = error; } };
    const onError = vi.fn();
    loadAvatarModel(loader, '/avatar/model.vrm', vi.fn(), onError);
    const error = new Error('model unavailable');
    failure(error);
    expect(onError).toHaveBeenCalledWith(error);
  });
});
