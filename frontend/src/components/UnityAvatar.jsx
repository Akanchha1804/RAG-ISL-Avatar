// Unity WebGL is the sole avatar viewport; plays the backend's baked clips.
//
// The player is a versioned same-origin iframe so a Unity crash or a slow WASM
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
      if (event.source !== frameRef.current?.contentWindow || event.origin !== window.location.origin) return;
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

  // A missing or unusable build should show a clear error, never another renderer.
  useEffect(() => {
    if (status !== 'loading') return;
    const timeout = window.setTimeout(() => {
      setStatus('error');
      setError('Unity player did not start. Reload the page or check that the Unity WebGL build is available.');
    }, 60000);
    return () => window.clearTimeout(timeout);
  }, [status]);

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
      target.postMessage({ source: 'isl-host', type: 'stop' }, window.location.origin);
      return;
    }
    target.postMessage({ source: 'isl-host', type: 'play', payload }, window.location.origin);
  }, [status, result, payload, replay]);

  return (
    <div className="flex w-full flex-col items-center gap-3">
      {/* Keep a stable, generous signing area while switching camera angles. */}
      <div className="unity-signing-viewport relative w-full overflow-hidden rounded-xl border border-[#2C3038] bg-[#141619]/80 shadow-[0_4px_24px_rgba(0,0,0,0.3)]">
        <iframe
          ref={frameRef}
          src={UNITY_PLAYER_URL}
          title="Unity ISL avatar"
          className="h-full w-full border-0"
          allow="autoplay"
        />

        {status === 'loading' && (
          <div className="pointer-events-none absolute inset-0 z-10 flex flex-col items-center justify-center bg-[#141619]/90 px-6 text-center backdrop-blur-sm">
            <svg className="animate-spin w-8 h-8 mb-2 text-[#7AB8A4]" viewBox="0 0 24 24" aria-hidden="true">
              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
            </svg>
            <span className="text-sm text-[#7AB8A4]">Loading Unity player…</span>
          </div>
        )}

        {status === 'error' && (
          <div role="alert" className="pointer-events-none absolute inset-0 z-10 flex flex-col items-center justify-center bg-[#141619]/95 px-6 text-center backdrop-blur-sm">
            <svg className="w-8 h-8 mb-2 text-red-400" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd"/></svg>
            <p className="text-red-300 text-sm">{error}</p>
          </div>
        )}

        {status === 'ready' && hasResult && !payload && (
          <div className="pointer-events-none absolute inset-0 z-10 flex flex-col items-center justify-center px-6 text-center">
            <svg className="w-8 h-8 mb-2 text-[#9A9E9C]/50" fill="currentColor" viewBox="0 0 20 20"><path d="M2 10a8 8 0 018-8v8H2zm16 0a8 8 0 01-8 8v-8h8zM10 2a8 8 0 00-8 8h8V2z"/></svg>
            <p className="text-sm text-[#9A9E9C]">No baked sign for this sentence</p>
            <p className="text-xs text-[#9A9E9C]/70 mt-1">Gloss text only — check the translation panel</p>
          </div>
        )}
      </div>

      {status === 'ready' && currentGloss && (
        <p className="text-center text-xs text-[#7AB8A4] flex items-center justify-center gap-1">
          <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path d="M2 10a8 8 0 018-8v8H2zm16 0a8 8 0 01-8 8v-8h8zM10 2a8 8 0 00-8 8h8V2z"/></svg>
          Signing: <span className="font-mono text-[#E5E3DD]">{currentGloss}</span>
        </p>
      )}

      {status === 'ready' && missing.length > 0 && (
        <p className="text-center text-xs text-amber-300 max-w-[480px] px-2 flex items-center justify-center gap-1">
          <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd"/></svg>
          No baked clip for: <span className="font-mono">{missing.join(' · ')}</span> — reported, not faked
        </p>
      )}

      {status === 'ready' && payload && (
        <button
          type="button"
          onClick={() => setReplay((n) => n + 1)}
          className="px-4 py-2 bg-gradient-to-r from-[#7AB8A4] to-[#6aa896] text-[#141619] font-medium rounded-xl hover:from-[#6aa896] hover:to-[#5d9888] shadow-[0_4px_16px_rgba(122,184,164,0.3)] hover:shadow-[0_6px_20px_rgba(122,184,164,0.4)] transition-all duration-200 focus:outline-none focus:ring-2 focus:ring-[#7AB8A4]/50 focus:ring-offset-2 focus:ring-offset-[#141619]"
        >
          <svg className="w-4 h-4 inline mr-1" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"/></svg>
          Replay
        </button>
      )}
    </div>
  );
}
