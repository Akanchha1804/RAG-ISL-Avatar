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

  if (import.meta.env.PROD && import.meta.env.VITE_ENABLE_PUBLIC_RATINGS !== "1") return null;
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
    <div className="border-t border-[#2C3038] pt-4 space-y-2">
      <span className="text-xs uppercase tracking-wider text-[#9A9E9C]/70 flex items-center gap-1">
        <svg className="w-3 h-3 text-[#7AB8A4]" fill="currentColor" viewBox="0 0 20 20"><path d="M9.049 2.927c.3-.921 1.603-.921 1.902 0l1.07 3.292a1 1 0 00.95.69h3.462c.969 0 1.371 1.24.588 1.81l-2.8 2.034a1 1 0 00-.364 1.118l1.07 3.292c.3.921-.755 1.688-1.54 1.118l-2.8-2.034a1 1 0 00-1.175 0l-2.8 2.034c-.784.57-1.838-.197-1.539-1.118l1.07-3.292a1 1 0 00-.364-1.118L2.98 8.72c-.783-.57-.38-1.81.588-1.81h3.461a1 1 0 00.951-.69l1.07-3.292z"/></svg>
        Rate this gloss (optional feedback)
      </span>
      <p className="text-xs text-[#B7C5C4]">Choosing a rating shares the input text, glosses and score with the project team. Do not rate private or sensitive text.</p>
      <div className="flex items-center gap-1.5" role="group" aria-label="Gloss quality rating">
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
              className={`w-8 h-8 rounded-lg flex items-center justify-center text-sm font-medium transition-all duration-200 ${
                selected
                  ? 'bg-gradient-to-br from-amber-400 to-amber-500 text-[#141619] shadow-[0_4px_16px_rgba(245,158,11,0.3)]'
                  : 'bg-[#141619]/60 text-[#9A9E9C] hover:bg-[#1E2126] border border-[#2C3038] hover:border-[#3a3f4a] hover:text-[#E5E3DD]'
              } disabled:opacity-50 disabled:cursor-not-allowed`}
            >
              <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 20 20"><path d="M9.049 2.927c.3-.921 1.603-.921 1.902 0l1.07 3.292a1 1 0 00.95.69h3.462c.969 0 1.371 1.24.588 1.81l-2.8 2.034a1 1 0 00-.364 1.118l1.07 3.292c.3.921-.755 1.688-1.54 1.118l-2.8-2.034a1 1 0 00-1.175 0l-2.8 2.034c-.784.57-1.838-.197-1.539-1.118l1.07-3.292a1 1 0 00-.364-1.118L2.98 8.72c-.783-.57-.38-1.81.588-1.81h3.461a1 1 0 00.951-.69l1.07-3.292z"/></svg>
            </button>
          );
        })}
        {rating > 0 && (
          <span className="text-sm text-[#E5E3DD] ml-2 font-medium">{LABELS[rating - 1]}</span>
        )}
      </div>
      {message && (
        <p
          role="status"
          className={`text-sm flex items-center gap-1.5 ${
            status === 'error' ? 'text-amber-300' : 'text-emerald-300'
          }`}
        >
          {status === 'saved' && (
            <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd"/></svg>
          )}
          {status === 'error' && (
            <svg className="w-4 h-4" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd"/></svg>
          )}
          {status === 'saving' && (
            <svg className="animate-spin w-4 h-4" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"/><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"/></svg>
          )}
          {message}
        </p>
      )}
    </div>
  );
}
