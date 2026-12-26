import { useState, useCallback, useEffect, useRef } from 'react';
import TextInput from './components/TextInput';
import MicRecorder from './components/MicRecorder';
import GlossDisplay from './components/GlossDisplay';
import UnityAvatar from './components/UnityAvatar';
import ReferenceSigner from './components/ReferenceSigner';
import { fullPipeline, translateText } from './api';
import {
  connectPipeline,
  sendTextForTranslation,
  sendAudioForTranslation,
  disconnectPipeline,
  isConnected,
} from './ws';

// A pipeline run that never reports back must not spin forever.
// 180s: first voice request pays the STT cold-start (model + VAD load on
// CPU); warm requests finish in seconds. Do not lower this without first
// warming the STT model at backend startup.
const REQUEST_TIMEOUT_MS = 180000;

const STAGE_ORDER = ['transcribing', 'retrieving', 'generating', 'animating'];

const stageLabel = {
  transcribing: 'Transcribing speech...',
  retrieving: 'Searching for ISL match...',
  generating: 'Generating ISL glosses...',
  animating: 'Loading avatar animation...',
};

function App() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [mode, setMode] = useState('text');
  const [pipelineStage, setPipelineStage] = useState(null);
  const [wsConnected, setWsConnected] = useState(false);
  const timeoutRef = useRef(null);
  const avatarRef = useRef(null);
  const handleWsMessageRef = useRef(null);

  const clearPending = useCallback(() => {
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }
  }, []);

  const fail = useCallback(
    (message) => {
      clearPending();
      setLoading(false);
      setPipelineStage(null);
      setError(message);
    },
    [clearPending],
  );

  const handleWsMessage = useCallback(
    (data) => {
      // Errors arrive as {stage, status:'error', message} and the terminal
      // frame as {stage:'complete', status:'error', result:{error}}. Without
      // this the UI rendered an empty card showing "Method: undefined".
      if (data.status === 'error') {
        const message = data.message || data.result?.error;
        if (data.stage === 'complete' || message) {
          fail(message || 'Pipeline failed');
        }
        return;
      }

      if (data.stage === 'complete') {
        clearPending();
        setLoading(false);
        setPipelineStage(null);
        setError(null);
        setResult(data.result);
        return;
      }

      if (STAGE_ORDER.includes(data.stage)) {
        setPipelineStage(data.stage);
        if (data.status === 'done') {
          const next = STAGE_ORDER[STAGE_ORDER.indexOf(data.stage) + 1];
          setPipelineStage(next || null);
        }
      }
    },
    [clearPending, fail],
  );

  // Keep the latest handler reachable from the connection effect without
  // reconnecting every time it changes.
  useEffect(() => {
    handleWsMessageRef.current = handleWsMessage;
  }, [handleWsMessage]);

  useEffect(() => {
    connectPipeline({
      onMessage: (data) => handleWsMessageRef.current(data),
      onError: () => setWsConnected(false),
      onOpen: () => setWsConnected(true),
      onClose: () => setWsConnected(false),
    });

    return () => disconnectPipeline();
  }, []);

  // On a phone, bring the signing area into view when a requested result
  // arrives. Otherwise the short animation can finish below the fold.
  useEffect(() => {
    if (result && window.matchMedia?.('(max-width: 1023px)')?.matches) {
      avatarRef.current?.scrollIntoView?.({ block: 'start', behavior: 'instant' });
    }
  }, [result]);

  // Release the timeout if the component unmounts mid-request.
  useEffect(() => clearPending, [clearPending]);

  const startRequest = useCallback((initialStage = 'transcribing') => {
    clearPending();
    setLoading(true);
    setError(null);
    setResult(null);
    setPipelineStage(initialStage);
    timeoutRef.current = setTimeout(() => {
      fail('The request timed out. Is the backend running? See the README quick start.');
    }, REQUEST_TIMEOUT_MS);
  }, [clearPending, fail]);

  // Text input prefers the WebSocket (it streams stage progress) and falls
  // back to REST when the socket is unavailable.
  const handleTextTranslate = useCallback(
    async (text, useRag, topK = 5) => {
      startRequest('retrieving');
      if (isConnected()) {
        try {
          sendTextForTranslation(text, useRag, topK);
          return;
        } catch (err) {
          console.warn('[App] WS send failed, falling back to REST:', err);
        }
      }
      try {
        const data = await translateText(text, useRag, topK);
        clearPending();
        setLoading(false);
        setPipelineStage(null);
        setResult(data);
      } catch (err) {
        fail(err.message);
      }
    },
    [startRequest, clearPending, fail],
  );

  const handleRecording = useCallback(
    async (audioBase64) => {
      startRequest();
      if (isConnected()) {
        try {
          sendAudioForTranslation(audioBase64);
          return;
        } catch (err) {
          console.warn('[App] WS send failed, falling back to REST:', err);
        }
      }

      try {
        const bytes = Uint8Array.from(atob(audioBase64), (c) => c.charCodeAt(0));
        const file = new File([bytes], 'audio.webm', { type: 'audio/webm' });
        const data = await fullPipeline(file);
        clearPending();
        setLoading(false);
        setPipelineStage(null);
        setResult(data);
      } catch (err) {
        fail(err.message);
      }
    },
    [startRequest, clearPending, fail],
  );

  return (
    <div className="isl-glass min-h-screen text-[#E5E3DD]">
      <div className="relative">
        <div className="container mx-auto px-4 py-8 max-w-7xl relative">
          <header className="text-center mb-8">
            <h1 className="text-4xl font-bold mb-2 bg-gradient-to-r from-[#E5E3DD] to-[#7AB8A4] bg-clip-text text-transparent">
              ISL Avatar Translator
            </h1>
            <div className="glass-status mt-3 flex items-center justify-center gap-2 text-sm">
              <span
                className={`w-2 h-2 rounded-full transition-all ${
                  wsConnected ? 'bg-[#7AB8A4] shadow-[0_0_8px_#7AB8A4]' : 'bg-yellow-400 shadow-[0_0_8px_yellow]'
                }`}
                aria-hidden="true"
              />
              <span className="text-[#9A9E9C]">
                {wsConnected ? 'Real-time connected' : 'REST mode'}
              </span>
            </div>
          </header>

          <div className="grid grid-cols-1 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:grid-rows-[auto_1fr] gap-6 xl:gap-8 items-start">
            <div className="glass-panel min-w-0 p-6 lg:col-start-1 lg:row-start-1">
                <div className="glass-tabs flex gap-2 mb-5">
                  <button
                    type="button"
                    aria-pressed={mode === 'text'}
                    onClick={() => setMode('text')}
                    className={`px-5 py-2.5 rounded-xl text-sm font-medium transition-all duration-200 flex-1 ${
                      mode === 'text'
                        ? 'bg-gradient-to-r from-[#7AB8A4] to-[#6aa896] text-[#141619] shadow-[0_4px_16px_rgba(122,184,164,0.3)] hover:shadow-[0_6px_20px_rgba(122,184,164,0.4)]'
                        : 'bg-[#141619]/60 text-[#E5E3DD] hover:bg-[#1E2126] border border-[#2C3038] hover:border-[#3a3f4a]'
                    }`}
                  >
                    Text Input
                  </button>
                  <button
                    type="button"
                    aria-pressed={mode === 'voice'}
                    onClick={() => setMode('voice')}
                    className={`px-5 py-2.5 rounded-xl text-sm font-medium transition-all duration-200 flex-1 ${
                      mode === 'voice'
                        ? 'bg-gradient-to-r from-[#7AB8A4] to-[#6aa896] text-[#141619] shadow-[0_4px_16px_rgba(122,184,164,0.3)] hover:shadow-[0_6px_20px_rgba(122,184,164,0.4)]'
                        : 'bg-[#141619]/60 text-[#E5E3DD] hover:bg-[#1E2126] border border-[#2C3038] hover:border-[#3a3f4a]'
                    }`}
                  >
                    Voice Input
                  </button>
                </div>

                {mode === 'text' ? (
                  <TextInput onTranslate={handleTextTranslate} loading={loading} />
                ) : (
                  <MicRecorder onAudioReady={handleRecording} />
                )}

                {loading && (
                  <div className="mt-5 space-y-3" role="status" aria-live="polite">
                    <div className="flex items-center gap-3 text-[#7AB8A4]">
                      <div className="relative w-5 h-5">
                        <svg className="animate-spin w-full h-full" viewBox="0 0 24 24" aria-hidden="true">
                          <circle
                            className="opacity-25"
                            cx="12"
                            cy="12"
                            r="10"
                            stroke="currentColor"
                            strokeWidth="4"
                            fill="none"
                          />
                          <path
                            className="opacity-75"
                            fill="currentColor"
                            d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
                          />
                        </svg>
                      </div>
                      <span className="font-medium">
                        {pipelineStage ? stageLabel[pipelineStage] : 'Processing...'}
                      </span>
                    </div>
                    {pipelineStage && (
                      <div className="flex gap-1.5">
                        {STAGE_ORDER.map((stage, i) => (
                          <div
                            key={stage}
                            className={`h-1.5 flex-1 rounded-full transition-all duration-500 ease-out ${
                              STAGE_ORDER.indexOf(pipelineStage) >= i
                                ? 'bg-gradient-to-r from-[#7AB8A4] to-[#6aa896] shadow-[0_0_8px_#7AB8A4]'
                                : 'bg-[#141619] border border-[#2C3038]'
                            }`}
                          />
                        ))}
                      </div>
                    )}
                  </div>
                )}

                {error && (
                  <div
                    role="alert"
                    className="mt-4 p-4 bg-red-500/10 border border-red-500/30 rounded-xl text-red-200 text-sm backdrop-blur-sm"
                  >
                    {error}
                  </div>
                )}
            </div>

            <div ref={avatarRef} className="glass-panel glass-viewport-panel min-w-0 p-4 sm:p-6 lg:col-start-2 lg:row-start-1 lg:row-span-2 scroll-mt-4">
              <h2 className="text-lg font-semibold mb-5 text-center text-[#E5E3DD]">Avatar Viewport</h2>

              <div className="glass-stage rounded-xl overflow-hidden border">
                <UnityAvatar result={result} hasResult={!!result} />
              </div>
              <ReferenceSigner
                clipPlaylist={result?.animation?.clip_playlist}
                sentenceSource={result?.animation?.sentence_source}
              />
            </div>
            {result && (
              <div className="min-w-0 lg:col-start-1 lg:row-start-2">
                <GlossDisplay result={result} />
              </div>
            )}
          </div>
          <footer className="mt-8 pb-2 text-center text-sm text-[#B7C5C4]">
            <p>Research prototype. Not a substitute for a qualified ISL interpreter.</p>
            <details className="mt-2 mx-auto max-w-xl">
              <summary className="cursor-pointer">About accuracy and privacy</summary>
              <p className="mt-2">Generated signs may be incomplete or inaccurate. Source clips are references, not proof of linguistic validation. Avoid sensitive or high-stakes conversations. The production service processes text and audio to translate; it does not retain translation history. Optional feedback may be stored only when deliberately shared.</p>
            </details>
          </footer>
        </div>
      </div>
    </div>
  );
}

export default App;