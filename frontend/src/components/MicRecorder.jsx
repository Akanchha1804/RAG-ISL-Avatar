import { useState, useRef, useCallback, useEffect } from 'react';

// Safari does not implement audio/webm; probe for a supported container
// instead of letting the MediaRecorder constructor throw.
function pickMimeType() {
  if (typeof MediaRecorder === 'undefined') return null;
  const candidates = ['audio/webm', 'audio/webm;codecs=opus', 'audio/mp4', 'audio/ogg'];
  for (const type of candidates) {
    if (MediaRecorder.isTypeSupported?.(type)) return type;
  }
  return '';
}

// The UI guard is 180 s and CPU transcription runs at roughly 1/10 real time,
// so an unbounded recording turns into a multi-minute wait that looks hung.
// One sentence fits comfortably in 30 s.
const MAX_RECORDING_MS = 30000;

export default function MicRecorder({ onAudioReady }) {
  const [isRecording, setIsRecording] = useState(false);
  const [audioURL, setAudioURL] = useState(null);
  const [error, setError] = useState(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const chunksRef = useRef([]);
  const urlRef = useRef(null);
  const autoStopRef = useRef(null);

  const clearAutoStop = useCallback(() => {
    if (autoStopRef.current) {
      clearTimeout(autoStopRef.current);
      autoStopRef.current = null;
    }
  }, []);

  const releaseMedia = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  }, []);

  // Unmounting mid-recording used to leave the microphone light on.
  useEffect(
    () => () => {
      clearAutoStop();
      try {
        if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
          mediaRecorderRef.current.stop();
        }
      } catch (e) {
        console.warn('[MicRecorder] stop on unmount failed:', e);
      }
      releaseMedia();
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    },
    [releaseMedia, clearAutoStop],
  );

  const startRecording = useCallback(async () => {
    setError(null);
    // getUserMedia only exists in a secure context. Reaching the dev server as
    // http://192.168.x.x:5173 is not one, so without this check the button just
    // failed with a misleading "could not access" message.
    if (!navigator.mediaDevices?.getUserMedia) {
      setError(
        window.isSecureContext
          ? 'This browser cannot record audio. Try Chrome, Edge or Firefox.'
          : 'The microphone needs a secure page: open http://localhost:5173 on this computer, or serve the UI over HTTPS for other devices.',
      );
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const mimeType = pickMimeType();
      const mediaRecorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;
      chunksRef.current = [];

      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };

      mediaRecorder.onerror = () => {
        clearAutoStop();
        setError('Recording failed. Please try again.');
        setIsRecording(false);
        releaseMedia();
      };

      mediaRecorder.onstop = () => {
        clearAutoStop();
        setIsRecording(false);
        const type = mediaRecorder.mimeType || 'audio/webm';
        const blob = new Blob(chunksRef.current, { type });

        if (urlRef.current) URL.revokeObjectURL(urlRef.current);
        const url = URL.createObjectURL(blob);
        urlRef.current = url;
        setAudioURL(url);

        if (onAudioReady) {
          const reader = new FileReader();
          reader.onloadend = () => {
            const base64 = String(reader.result).split(',')[1];
            if (base64) onAudioReady(base64);
          };
          reader.onerror = () => setError('Could not read the recording.');
          reader.readAsDataURL(blob);
        }

        releaseMedia();
      };

      mediaRecorder.start();
      setIsRecording(true);
      autoStopRef.current = setTimeout(() => {
        const active = mediaRecorderRef.current;
        if (active && active.state === 'recording') active.stop();
      }, MAX_RECORDING_MS);
    } catch (err) {
      console.error('Microphone error:', err);
      clearAutoStop();
      releaseMedia();
      if (err.name === 'NotAllowedError' || err.name === 'SecurityError') {
        setError('Microphone access denied. Please allow microphone access and retry.');
      } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        setError('No microphone found. Connect one and retry.');
      } else if (err.name === 'NotReadableError') {
        setError('The microphone is in use by another app. Close it and retry.');
      } else {
        setError('Could not access the microphone on this device.');
      }
    }
  }, [onAudioReady, releaseMedia, clearAutoStop]);

  const stopRecording = useCallback(() => {
    clearAutoStop();
    const recorder = mediaRecorderRef.current;
    if (recorder && recorder.state === 'recording') {
      recorder.stop();
      setIsRecording(false);
    }
  }, [clearAutoStop]);

  return (
    <div className="flex flex-col items-center gap-4">
      <div className="relative">
        <button
          type="button"
          onClick={isRecording ? stopRecording : startRecording}
          aria-label={isRecording ? 'Stop recording' : 'Start recording'}
          className={`w-20 h-20 rounded-full flex items-center justify-center transition-all duration-300 relative ${
            isRecording
              ? 'bg-gradient-to-br from-red-500 to-red-600 animate-pulse shadow-[0_0_0_4px_rgba(239,68,68,0.4),0_8px_32px_rgba(239,68,68,0.3)]'
              : 'bg-gradient-to-br from-[#7AB8A4] to-[#6aa896] shadow-[0_0_0_4px_rgba(122,184,164,0.2),0_8px_32px_rgba(122,184,164,0.2)] hover:shadow-[0_0_0_4px_rgba(122,184,164,0.4),0_12px_40px_rgba(122,184,164,0.3)]'
          } text-white focus:outline-none focus:ring-2 focus:ring-[#7AB8A4]/50 focus:ring-offset-2 focus:ring-offset-[#141619]`
          }
        >
          {isRecording ? (
            <svg className="w-10 h-10" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true">
              <rect x="6" y="6" width="12" height="12" rx="2" />
            </svg>
          ) : (
            <svg className="w-10 h-10" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true">
              <path d="M12 14c1.66 0 3-1.34 3-3V5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z" />
              <path d="M17 11c0 2.76-2.24 5-5 5s-5-2.24-5-5H5c0 3.53 2.61 6.43 6 6.92V21h2v-3.08c3.39-.49 6-3.39 6-6.92h-2z" />
            </svg>
          )}
          {/* Recording indicator ring */}
          {isRecording && (
            <div className="absolute inset-[-4px] rounded-full border-2 border-red-500/50 animate-ping" aria-hidden="true" />
          )}
        </button>
      </div>

      <span className="text-sm text-[#9A9E9C] text-center max-w-xs">
        {isRecording ? 'Recording... Click to stop (max 30s)' : 'Click to record audio'}
      </span>

      {error && (
        <p role="alert" className="text-sm text-red-200 text-center bg-red-500/10 border border-red-500/20 rounded-xl px-4 py-2 max-w-xs backdrop-blur-sm">
          {error}
        </p>
      )}

      {audioURL && (
        <div className="w-full max-w-xs">
          <audio
            controls
            src={audioURL}
            className="w-full rounded-lg bg-[#141619] border border-[#2C3038] focus:outline-none focus:ring-2 focus:ring-[#7AB8A4]/50"
          />
        </div>
      )}
    </div>
  );
}
