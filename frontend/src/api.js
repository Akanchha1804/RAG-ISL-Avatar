import { apiUrl } from './config';
import { getSessionId } from './session';

async function fetchJSON(url, options = {}) {
  const res = await fetch(apiUrl(url), options);
  if (!res.ok) {
    const body = await res.text();
    // FastAPI reports failures as {"detail": "..."}; show that sentence rather
    // than raw JSON, so "No speech detected" reaches the user as written.
    let message = `API Error ${res.status}: ${body}`;
    try {
      const parsed = JSON.parse(body);
      if (typeof parsed?.detail === 'string') message = parsed.detail;
      else if (typeof parsed?.error === 'string') message = parsed.error;
    } catch {
      // Not JSON (proxy error page) — keep the status-and-body message.
    }
    throw new Error(message);
  }
  return res.json();
}

export async function translateText(text, useRag = true, topK = 5) {
  return fetchJSON('/api/translate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      use_rag: useRag,
      top_k: topK,
      session_id: getSessionId(),
    }),
  });
}

export async function transcribeAudio(blob) {
  const formData = new FormData();
  formData.append('file', blob, 'audio.wav');
  return fetchJSON('/api/transcribe', {
    method: 'POST',
    body: formData,
  });
}

export async function fullPipeline(blob) {
  const formData = new FormData();
  // The blob already carries its real MIME type; renaming it to .wav made the
  // backend hand a webm payload to the STT engine under a wav name.
  formData.append('file', blob, blob.name || 'audio.webm');
  const sessionId = encodeURIComponent(getSessionId());
  return fetchJSON(`/api/pipeline?session_id=${sessionId}`, {
    method: 'POST',
    body: formData,
  });
}

// One reviewer fluency rating (Slide 13: evaluation pairs BLEU with ratings).
// Nothing is sent until the reviewer clicks a score.
export async function submitRating({ text, glosses, method, useRag, rating }) {
  const sequence = Array.isArray(glosses) ? glosses.join(' ') : String(glosses || '');
  return fetchJSON('/api/ratings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      glosses: sequence,
      method: method || null,
      use_rag: typeof useRag === 'boolean' ? useRag : null,
      rating,
    }),
  });
}

export async function getSentences() {
  return fetchJSON('/api/sentences');
}

export async function searchSentences(query) {
  return fetchJSON(`/api/search?q=${encodeURIComponent(query)}&top_k=5`);
}

export async function getGlossVocabulary(limit = 100) {
  return fetchJSON(`/api/gloss-vocabulary?limit=${limit}`);
}

export async function healthCheck() {
  return fetchJSON('/api/health');
}
