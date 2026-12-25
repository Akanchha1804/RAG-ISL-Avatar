import { useState } from 'react';

// One-click demo sentences. Every entry is a curated corpus sentence whose
// glosses all have landmark clips (verified against the running backend), so
// a click cannot land on "Signed 0 of N". The first four are the short demo
// run, ordered for a brief walkthrough; the rest are extras. The Hindi entry
// also demonstrates the hi->en translation stage.
const EXAMPLES = [
  'hi how are you',
  'help me',
  'do not worry',
  'congratulations',
  'are you free today',
  'can you repeat that please',
  'सुप्रभात',
];

export default function TextInput({ onTranslate, loading }) {
  const [text, setText] = useState('');
  const [useRag, setUseRag] = useState(true);
  const [topK, setTopK] = useState(5);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!text.trim() || loading) return;
    // App owns loading/error/result state for both the WS and REST paths.
    await onTranslate(text.trim(), useRag, topK);
  };

  const tryExample = (sentence) => {
    if (loading) return;
    setText(sentence);
    onTranslate(sentence, useRag, topK);
  };

  return (
    <form onSubmit={handleSubmit} className="flex flex-col gap-4">
      <div className="relative">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Type in English, or Hindi in Devanagari (e.g. सुप्रभात)..."
          maxLength={2000}
          aria-label="Text to translate"
          className="w-full h-24 p-4 border border-[#2C3038] rounded-xl resize-none bg-[#141619]/80 text-[#E5E3DD] placeholder:text-[#9A9E9C] focus:outline-none focus:ring-2 focus:ring-[#7AB8A4]/50 focus:border-[#7AB8A4] transition-all duration-200 disabled:opacity-50 disabled:cursor-not-allowed"
          disabled={loading}
        />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs uppercase tracking-wider text-[#9A9E9C]/70">Quick try</span>
        {EXAMPLES.map((sentence) => (
          <button
            key={sentence}
            type="button"
            onClick={() => tryExample(sentence)}
            disabled={loading}
            className="px-3 py-1.5 rounded-full border border-[#2C3038] text-xs text-[#E5E3DD] bg-[#141619]/60 hover:border-[#7AB8A4] hover:text-[#7AB8A4] hover:bg-[#7AB8A4]/10 disabled:opacity-40 disabled:cursor-not-allowed transition-all duration-200"
          >
            {sentence}
          </button>
        ))}
      </div>
      <div className="flex flex-col sm:flex-row items-center justify-between gap-3 pt-1">
        <div className="flex flex-wrap items-center gap-4">
          <label className="flex items-center gap-2 text-sm text-[#E5E3DD] cursor-pointer">
            <input
              type="checkbox"
              checked={useRag}
              onChange={(e) => setUseRag(e.target.checked)}
              className="w-4 h-4 rounded border-[#2C3038] bg-[#141619] text-[#7AB8A4] focus:ring-2 focus:ring-[#7AB8A4]/50 accent-[#7AB8A4] cursor-pointer"
            />
            <span className="text-[#E5E3DD]">Use RAG retrieval</span>
          </label>
          <label className="flex items-center gap-2 text-sm text-[#E5E3DD]">
            <span className="text-[#9A9E9C]">Top-k</span>
            <select
              aria-label="Retrieved examples"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              disabled={loading}
              className="rounded-lg border border-[#2C3038] bg-[#141619]/80 px-3 py-1.5 text-xs text-[#E5E3DD] focus:outline-none focus:ring-2 focus:ring-[#7AB8A4]/50 focus:border-[#7AB8A4] disabled:opacity-40 appearance-none"
            >
              {[2, 3, 4, 5].map((k) => (
                <option key={k} value={k} className="bg-[#1E2126]">
                  {k}
                </option>
              ))}
            </select>
          </label>
        </div>
        <button
          type="submit"
          disabled={!text.trim() || loading}
          className="flex-1 sm:flex-none px-6 py-3 bg-gradient-to-r from-[#7AB8A4] to-[#6aa896] text-[#141619] font-medium rounded-xl hover:from-[#6aa896] hover:to-[#5d9888] shadow-[0_4px_16px_rgba(122,184,164,0.3)] hover:shadow-[0_6px_20px_rgba(122,184,164,0.4)] disabled:opacity-50 disabled:cursor-not-allowed disabled:shadow-none transition-all duration-200 focus:outline-none focus:ring-2 focus:ring-[#7AB8A4]/50 focus:ring-offset-2 focus:ring-offset-[#141619]"
        >
          {loading ? (
            <span className="flex items-center justify-center gap-2">
              <svg className="animate-spin w-4 h-4" viewBox="0 0 24 24" aria-hidden="true">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
              </svg>
              Translating...
            </span>
          ) : 'Translate to ISL'}
        </button>
      </div>
      <p className="text-xs text-[#9A9E9C]/70">
        Hindi is translated to English before glossing. The first translation
        can take ~30 s while the models warm up; after that it is a few seconds.
      </p>
    </form>
  );
}
