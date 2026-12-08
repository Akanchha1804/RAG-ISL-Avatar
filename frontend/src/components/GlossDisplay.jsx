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
    <div className="bg-[#1E2126]/80 backdrop-blur-xl border border-[#2C3038] rounded-2xl p-5 space-y-4 shadow-[0_4px_24px_rgba(0,0,0,0.3)]">
      <h3 className="font-semibold text-[#E5E3DD] text-lg">Translation Result</h3>

      {result.input_text && (
        <div className="space-y-1">
          <span className="text-xs uppercase tracking-wider text-[#9A9E9C]/70">Input</span>
          <p className="text-[#E5E3DD]">{result.input_text}</p>
        </div>
      )}

      {result.transcript && result.transcript !== result.input_text && (
        <div className="space-y-1">
          <span className="text-xs uppercase tracking-wider text-[#9A9E9C]/70">Transcript</span>
          <p className="text-[#E5E3DD]">{result.transcript}</p>
          {result.stt && (result.stt.language || result.stt.duration) && (
            <span className="text-xs text-[#9A9E9C]">
              {result.stt.language ? `Language: ${result.stt.language}` : ''}
              {result.stt.language_probability
                ? ` (${(result.stt.language_probability * 100).toFixed(0)}%)`
                : ''}
              {result.stt.duration ? ` · ${result.stt.duration}s` : ''}
            </span>
          )}
          {result.stt && typeof result.stt.transcript_confidence === 'number'
            && result.stt.transcript_confidence < 0.5 && (
            <span className="text-xs text-amber-300 flex items-center gap-1">
              <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd"/></svg>
              Low transcription confidence — please speak clearly and retry.
            </span>
          )}
        </div>
      )}

      {result.translation
        && (result.translation.translated_text || result.translation.warning) && (
        <div className="space-y-1">
          {result.translation.translated_text && (
            <>
              <span className="text-xs uppercase tracking-wider text-[#9A9E9C]/70">
                Translated ({result.translation.detected_language} → en)
              </span>
              <p className="text-[#E5E3DD]">{result.translation.translated_text}</p>
            </>
          )}
          {result.translation.warning && (
            <span className="text-xs text-amber-300 flex items-center gap-1">
              <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd"/></svg>
              {result.translation.warning}
            </span>
          )}
        </div>
      )}
      {result.translation && result.translation.detected_language === 'unsupported' && (
        <div className="text-xs text-amber-300 flex items-center gap-1">
          <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd"/></svg>
          This language is not supported yet — English and Hindi (Devanagari) only.
        </div>
      )}
      {result.translation && result.translation.detected_language === 'hi-latn' && (
        <div className="text-xs text-amber-300 flex items-center gap-1">
          <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd"/></svg>
          Romanized Hindi is not translated yet — please type in Devanagari or English.
        </div>
      )}

      {result.matched_sentence && (
        <div className="space-y-1">
          <span className="text-xs uppercase tracking-wider text-[#9A9E9C]/70">Matched Sentence</span>
          <p className="text-[#E5E3DD] font-medium">{result.matched_sentence}</p>
          {similarity !== null && (
            <span className="text-xs text-[#7AB8A4] font-medium">
              Similarity: {(similarity * 100).toFixed(1)}%
            </span>
          )}
        </div>
      )}

      {glosses.length > 0 && (
        <div className="space-y-2">
          <span className="text-xs uppercase tracking-wider text-[#9A9E9C]/70">ISL Glosses</span>
          <div className="flex flex-wrap gap-2">
            {glosses.map((gloss, i) => (
              <span
                key={i}
                className="px-3 py-1.5 bg-[#7AB8A4]/15 text-[#7AB8A4] border border-[#7AB8A4]/30 rounded-lg text-sm font-mono transition-all hover:bg-[#7AB8A4]/25 hover:border-[#7AB8A4]/50"
              >
                {gloss}
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-4 text-xs text-[#9A9E9C] pt-2 border-t border-[#2C3038]">
        {result.animation_url ? (
          <span className="text-emerald-300 flex items-center gap-1">
            <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clipRule="evenodd"/></svg>
            Playing baked avatar animation
          </span>
        ) : signedCount > 0 ? (
          <span className="text-amber-300 flex items-center gap-1">
            <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clipRule="evenodd"/></svg>
            Signing {signedCount} of {glosses.length} glosses in ISL order (gloss-by-gloss playback)
          </span>
        ) : (
          <span className="flex items-center gap-1">
            <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clipRule="evenodd"/></svg>
            No baked sign for these glosses: text only.
          </span>
        )}
      </div>

      {omittedGlosses.length > 0 && (
        <div role="alert" className="rounded-xl border border-amber-300/30 bg-amber-300/10 p-4 text-sm text-amber-200 backdrop-blur-sm">
          <p className="font-medium mb-2">Avatar playback incomplete</p>
          <p>No 3D animation is baked for: <span className="font-mono">{[...new Set(omittedGlosses)].join(', ')}</span>.</p>
          <p className="mt-2 text-[#9A9E9C]">
            The source-signer videos on the right are reference clips from the
            dataset, not avatar animations. The avatar skips these signs, so
            the sentence's meaning may be incomplete. Check the full text above.
          </p>
        </div>
      )}

      {result.animation?.fingerspelling?.words?.length > 0 && (
        <p className="text-xs text-[#7AB8A4] flex items-center gap-1">
          <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path d="M13.586 3.586a2 2 0 112.828 2.828l-.793.793-2.828-2.828.793-.793zM11.379 5.793L3 14.172V17h2.828l8.38-8.379-2.83-2.828z"/></svg>
          Fingerspelled words: {result.animation.fingerspelling.words
            .map(({ word, letters }) => `${word} (${letters.join('–')})`).join(', ')}.
          {' '}These words are spelled letter by letter.
        </p>
      )}

      {result.animation?.fingerspelling?.unavailable?.map((entry, index) => (
        <p key={`${entry.word}-${index}`} className="text-xs text-amber-200 flex items-center gap-1">
          <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd"/></svg>
          {entry.reason === 'word_animation_missing'
            ? `${entry.word}: a recorded sign exists, but its avatar animation is missing.`
            : entry.reason === 'missing_reviewed_letters'
              ? `${entry.word}: fingerspelling unavailable. Reviewed ISL letter animations are missing: ${entry.missing_letters.join(', ')}.`
              : `${entry.word}: fingerspelling supports English letters only, up to 32 letters per word.`}
        </p>
      ))}

      {Array.isArray(result.animation?.unresolved_tokens) &&
        result.animation.unresolved_tokens.length > 0 && !result.animation?.fingerspelling && (
          <span className="text-xs text-amber-300 flex items-center gap-1">
            <svg className="w-3 h-3" fill="currentColor" viewBox="0 0 20 20"><path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd"/></svg>
            Not in vocabulary: {result.animation.unresolved_tokens.join(', ')}
          </span>
        )}

      {result.animation?.suggestions &&
        Object.keys(result.animation.suggestions).length > 0 && (
          <span className="text-xs text-[#9A9E9C]">
            Did you mean:{' '}
            {Object.entries(result.animation.suggestions)
              .map(([t, s]) => `${t} → ${s.join('/')}`)
              .join('; ')}
          </span>
        )}

      <RatingPanel result={result} />

      {(result.method || result.landmark_file || result.animation?.retrieval_detail) && (
        <details className="text-xs text-[#9A9E9C] group">
          <summary className="cursor-pointer flex items-center gap-1 text-[#9A9E9C] hover:text-[#7AB8A4] transition-colors">
            Technical details
            <svg className="w-4 h-4 transition-transform group-open:rotate-90" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7"/></svg>
          </summary>
          <div className="mt-2 p-3 bg-[#141619]/60 rounded-xl border border-[#2C3038] space-y-1">
            {result.method && <span className="font-mono">Method: {result.method}</span>}
            {result.landmark_file && <span className="font-mono">Landmarks: {result.landmark_file}</span>}
            {result.animation?.retrieval_detail && (
              <span className="font-mono">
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
