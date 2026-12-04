import { useState } from 'react';

import { submitRating } from '../api';

const LABELS = ['Poor', 'Weak', 'Fair', 'Good', 'Excellent'];

// Slide 13 pairs BLEU with human ratings because BLEU cannot judge sign
// grammar. This only records a score the reviewer actually clicks; it never
// guesses one. Nothing is sent until a star is pressed.
export default function RatingPanel({ result }) {
  const [rating, setRating] = useState(0);
  const [status, setStatus] = useState('idle');
  const [message, setMessage] = useState('');

  if (!result?.input_text) return null;

  const glosses = Array.isArray(result.gloss_sequence) && result.gloss_sequence.length > 0
    ? result.gloss_sequence
    : String(result.glosses || '').split(/\s+/).filter(Boolean);
  if (glosses.length === 0) return null;

  async function rate(value) {
    setRating(value);
    setStatus('saving');
    setMessage('');
    try {
      await submitRating({
        text: result.input_text,
        glosses,
        method: result.method,
        useRag: result.rag_mode === 'context',
        rating: value,
      });
      setStatus('saved');
      setMessage('Rating saved.');
    } catch (error) {
      setStatus('error');
      setMessage(error?.message || 'Could not save rating.');
    }
  }

  return (
    <div className="border-t border-white/10 pt-3 space-y-1">
      <span className="text-xs text-slate-400 uppercase">Rate this gloss</span>
      <div className="flex items-center gap-1" role="group" aria-label="Gloss quality rating">
        {LABELS.map((label, index) => {
          const value = index + 1;
          const selected = rating >= value;
          return (
            <button
              key={label}
              type="button"
              aria-label={`${value} - ${label}`}
              aria-pressed={rating === value}
              disabled={status === 'saving'}
              onClick={() => rate(value)}
              className={`px-2 py-1 rounded border text-sm ${
                selected
                  ? 'border-amber-300/60 bg-amber-300/20 text-amber-200'
                  : 'border-white/10 text-slate-400 hover:bg-white/10'
              }`}
            >
              {value}
            </button>
          );
        })}
        {rating > 0 && (
          <span className="text-xs text-slate-400 ml-1">{LABELS[rating - 1]}</span>
        )}
      </div>
      {message && (
        <p
          role="status"
          className={`text-xs ${status === 'error' ? 'text-amber-300' : 'text-emerald-300'}`}
        >
          {message}
        </p>
      )}
    </div>
  );
}
