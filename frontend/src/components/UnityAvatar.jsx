// Unity WebGL viewport for the same baked clips the three.js player uses.
//
// The player is an iframe (/unity/index.html) so a Unity crash or a slow WASM
// boot cannot take the React app down with it. Messages are exchanged with
// postMessage in both directions:
//
//   host  -> player  { source: 'isl-host',  type: 'play', payload } | 'stop'
//   player -> host   { source: 'isl-unity', type: 'loaded' | 'ready' | 'clip'
//                      | 'clipMissing' | 'done' | 'error', ... }
//
// The player reports which gloss it is signing and which baked clips are
// missing, so an unsupported sign is shown as text instead of silently ignored.
import { useEffect, useMemo, useRef, useState } from 'react';

import { playbackPayload, UNITY_PLAYER_URL } from './unityPlayback';

export default function UnityAvatar({ result, hasResult = false }) {
  const frameRef = useRef(null);
  const [status, setStatus] = useState('loading'); // loading | ready | error
  const [error, setError] = useState(null);
  const [currentGloss, setCurrentGloss] = useState(null);
  const [missing, setMissing] = useState([]);
  const [replay, setReplay] = useState(0);

  const payload = useMemo(() => playbackPayload(result), [result]);

  useEffect(() => {
    const onMessage = (event) => {
      if (event.source !== frameRef.current?.contentWindow) return;
      const data = event.data;
      if (!data || data.source !== 'isl-unity') return;

      switch (data.type) {
        case 'loaded':
          break;
        case 'ready':
          setStatus('ready');
          setError(null);
          break;
        case 'clip':
          setCurrentGloss(data.gloss || null);
          break;
        case 'clipMissing':
          setMissing((previous) =>
            previous.includes(data.gloss) ? previous : [...previous, data.gloss]
          );
          break;
        case 'done':
          setCurrentGloss(null);
          break;
        case 'error':
          setStatus('error');
          setError(data.message || 'The avatar player failed.');
          break;
        default:
          break;
      }
    };

    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, []);

  // Send every new playlist once, and only once the VRM is on screen.
  // `result` is a dependency as well as `payload`: re-translating the same
  // sentence produces the same payload string, and the avatar must still
  // replay it now that playback stops after one pass instead of looping.
  useEffect(() => {
    if (status !== 'ready') return;
    const target = frameRef.current?.contentWindow;
    if (!target) return;

    setMissing([]);
    if (!payload) {
      target.postMessage({ source: 'isl-host', type: 'stop' }, '*');
      return;
    }
    target.postMessage({ source: 'isl-host', type: 'play', payload }, '*');
  }, [status, result, payload, replay]);

  return (
    <div className="flex w-full flex-col items-center gap-2">
      <div className="relative aspect-[4/3] w-full max-w-[480px] overflow-hidden rounded-lg border border-dashed border-white/15 bg-slate-950/80">
        <iframe
          ref={frameRef}
          src={UNITY_PLAYER_URL}
          title="Unity ISL avatar"
          className="h-full w-full border-0"
          allow="autoplay"
        />

        {status === 'loading' && (
          <span className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center bg-slate-950/70 px-6 text-center text-xs text-blue-400">
            Loading Unity player…
          </span>
        )}

        {status === 'error' && (
          <span className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center bg-slate-950/85 px-6 text-center text-xs text-red-400">
            {error}
          </span>
        )}

        {status === 'ready' && hasResult && !payload && (
          <span className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center px-6 text-center text-xs text-slate-300">
            No baked sign for this sentence — gloss text only.
          </span>
        )}
      </div>

      {status === 'ready' && currentGloss && (
        <p className="text-center text-xs text-blue-300">Signing: {currentGloss}</p>
      )}

      {status === 'ready' && missing.length > 0 && (
        <p className="text-center text-xs text-amber-300">
          No baked clip for: {missing.join(' · ')} — reported, not faked.
        </p>
      )}

      {status === 'ready' && payload && (
        <button
          type="button"
          onClick={() => setReplay((n) => n + 1)}
          className="rounded-md border border-white/20 px-3 py-1 text-xs text-slate-200 hover:bg-white/10"
        >
          Replay
        </button>
      )}
    </div>
  );
}
