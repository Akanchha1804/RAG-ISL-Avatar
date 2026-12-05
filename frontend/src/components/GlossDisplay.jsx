import RatingPanel from './RatingPanel';

export default function GlossDisplay({ result }) {
  if (!result) return null;

  // Glosses arrive as a string from the API; tolerate an array too so a
  // schema change cannot crash the panel. Prefer the token sequence when
  // present so a multi-word gloss (e.g. "THANK YOU") renders as one sign.
  const glosses = Array.isArray(result.gloss_sequence) && result.gloss_sequence.length > 0
    ? result.gloss_sequence.map((g) => String(g))
    : Array.isArray(result.glosses)
      ? result.glosses
      : String(result.glosses || '')
          .split(/\s+/)
          .filter(Boolean);

  // Vocabulary/video coverage differs from avatar coverage. Compare against
  // the actual baked playlist, preserving repeated signs and multi-word glosses.
  const remainingClips = new Map();
  for (const clip of result.animation_clips || []) {
    if (!clip?.url || !clip.gloss) continue;
    if (clip.kind === 'fingerspelling' && clip.letter_index !== 0) continue;
    const key = String(clip.gloss).trim().toUpperCase();
    remainingClips.set(key, (remainingClips.get(key) || 0) + 1);
  }
  const omittedGlosses = result.animation_url ? [] : glosses.filter((gloss) => {
    const key = String(gloss).trim().toUpperCase();
    const available = remainingClips.get(key) || 0;
    if (!available) return true;
    remainingClips.set(key, available - 1);
    return false;
  });
  const signedCount = glosses.length - omittedGlosses.length;

  const similarity =
    typeof result.similarity === 'number' ? result.similarity : null;

  // The avatar renders baked clips for reviewer-approved sentences. For a
  // sentence with no baked clip the panel says so instead of implying that
  // the glosses are being signed.
  return (
    <div className="bg-white/5 border border-white/10 rounded-lg p-4 space-y-3">
      <h3 className="font-semibold text-white">Translation Result</h3>

      {result.input_text && (
        <div>
          <span className="text-xs text-slate-400 uppercase">Input</span>
          <p className="text-slate-100">{result.input_text}</p>
        </div>
      )}

      {result.transcript && result.transcript !== result.input_text && (
        <div>
          <span className="text-xs text-slate-400 uppercase">Transcript</span>
          <p className="text-slate-100">{result.transcript}</p>
          {result.stt && (result.stt.language || result.stt.duration) && (
            <span className="text-xs text-slate-400">
              {result.stt.language ? `Language: ${result.stt.language}` : ''}
              {result.stt.language_probability
                ? ` (${(result.stt.language_probability * 100).toFixed(0)}%)`
                : ''}
              {result.stt.duration ? ` · ${result.stt.duration}s` : ''}
            </span>
          )}
          {result.stt && typeof result.stt.transcript_confidence === 'number'
            && result.stt.transcript_confidence < 0.5 && (
            <span className="text-xs text-amber-300">
              Low transcription confidence — please speak clearly and retry.
            </span>
          )}
        </div>
      )}

      {result.translation
        && (result.translation.translated_text || result.translation.warning) && (
        <div>
          {result.translation.translated_text && (
            <>
              <span className="text-xs text-slate-400 uppercase">
                Translated ({result.translation.detected_language} → en)
              </span>
              <p className="text-slate-100">{result.translation.translated_text}</p>
            </>
          )}
          {result.translation.warning && (
            <span className="text-xs text-amber-300">{result.translation.warning}</span>
          )}
        </div>
      )}
      {result.translation && result.translation.detected_language === 'unsupported' && (
        <div>
          <span className="text-xs text-amber-300">
            This language is not supported yet — English and Hindi (Devanagari) only.
          </span>
        </div>
      )}
      {result.translation && result.translation.detected_language === 'hi-latn' && (
        <div>
          <span className="text-xs text-amber-300">
            Romanized Hindi is not translated yet — please type in Devanagari or English.
          </span>
        </div>
      )}

      {result.matched_sentence && (
        <div>
          <span className="text-xs text-slate-400 uppercase">Matched Sentence</span>
          <p className="text-slate-100 font-medium">{result.matched_sentence}</p>
          {similarity !== null && (
            <span className="text-xs text-blue-400">
              Similarity: {(similarity * 100).toFixed(1)}%
            </span>
          )}
        </div>
      )}

      {glosses.length > 0 && (
        <div>
          <span className="text-xs text-slate-400 uppercase">ISL Glosses</span>
          <div className="flex flex-wrap gap-2 mt-1">
            {glosses.map((gloss, i) => (
              <span
                key={i}
                className="px-2 py-1 bg-blue-400/20 text-blue-200 rounded text-sm font-mono"
              >
                {gloss}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-4 text-xs text-slate-400">
        {result.animation_url ? (
          <span className="text-emerald-300">Playing baked avatar animation.</span>
        ) : signedCount > 0 ? (
          <span className="text-amber-300">
            Signing {signedCount} of {glosses.length} glosses in ISL order
            {' '}(gloss-by-gloss playback, not full ISL grammar).
          </span>
        ) : (
          <span>No baked sign for these glosses: text only.</span>
        )}
        {omittedGlosses.length > 0 && (
          <div role="alert" className="w-full rounded border border-amber-300/40 bg-amber-300/10 p-3 text-sm text-amber-200">
            <p>Avatar playback incomplete. No 3D animation is baked for: {[...new Set(omittedGlosses)].join(', ')}.</p>
            <p>
              The source-signer videos on the right are reference clips from the
              dataset, not avatar animations. The avatar skips these signs, so
              the sentence’s meaning may be incomplete. Check the full text above.
            </p>
          </div>
        )}
        {result.animation?.fingerspelling?.words?.length > 0 && (
          <p className="w-full text-blue-200">
            Fingerspelled words: {result.animation.fingerspelling.words
              .map(({ word, letters }) => `${word} (${letters.join('–')})`).join(', ')}.
            {' '}These words are spelled letter by letter, rather than translated into a word sign.
          </p>
        )}
        {result.animation?.fingerspelling?.unavailable?.map((entry, index) => (
          <p key={`${entry.word}-${index}`} className="w-full text-amber-200">
            {entry.reason === 'word_animation_missing'
              ? `${entry.word}: a recorded sign exists, but its avatar animation is missing.`
              : entry.reason === 'missing_reviewed_letters'
                ? `${entry.word}: fingerspelling unavailable. Reviewed ISL letter animations are missing: ${entry.missing_letters.join(', ')}.`
                : `${entry.word}: fingerspelling supports English letters only, up to 32 letters per word.`}
          </p>
        ))}
        {Array.isArray(result.animation?.unresolved_tokens) &&
          result.animation.unresolved_tokens.length > 0 && !result.animation?.fingerspelling && (
            <span className="text-amber-300">
              Not in vocabulary: {result.animation.unresolved_tokens.join(', ')}
            </span>
          )}
        {result.animation?.suggestions &&
          Object.keys(result.animation.suggestions).length > 0 && (
            <span className="text-slate-400">
              Did you mean:{' '}
              {Object.entries(result.animation.suggestions)
                .map(([t, s]) => `${t} → ${s.join('/')}`)
                .join('; ')}
            </span>
          )}
      </div>

      <RatingPanel result={result} />

      {(result.method || result.landmark_file || result.animation?.retrieval_detail) && (
        <details className="text-xs text-slate-500">
          <summary className="cursor-pointer text-slate-400">Technical details</summary>
          <div className="mt-1 flex flex-wrap gap-4">
            {result.method && <span>Method: {result.method}</span>}
            {result.landmark_file && <span>Landmarks: {result.landmark_file}</span>}
            {result.animation?.retrieval_detail && (
              <span>
                Retrieval: {result.animation.retrieval_detail.level}
                ({result.animation.retrieval_detail.store})
              </span>
            )}
          </div>
        </details>
      )}
    </div>
  );
}
