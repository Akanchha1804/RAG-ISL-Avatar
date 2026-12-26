import { useEffect, useId, useState } from 'react';

// Source-signer reference panel.
//
// For sentence-level playback the avatar plays one clip baked from an
// ISL-CSLTR sentence recording, so the panel shows that exact recording
// (`sentenceSource`). For composed playback the avatar concatenates the baked
// per-gloss clips, so the panel shows the original CISLR dictionary clips
// those glosses came from. In both cases the reference footage is the actual
// signer, not a rendering of them, and it is not frame-synchronised.
//
// Per-gloss clips are annotated with the measured handshape agreement between
// the avatar's baked animation for that gloss and this signer's landmarks, so
// the claim "the avatar signs what this person signed" can be checked per gloss
// rather than taken on trust. The sentence clip is not scored that way.
export default function ReferenceSigner({ clipPlaylist, sentenceSource }) {
  const [expanded, setExpanded] = useState(false);
  const panelId = useId();
  const available = Boolean(sentenceSource?.clip_url)
    || (Array.isArray(clipPlaylist) && clipPlaylist.some((clip) => clip?.clip_url));
  if (!available) return null;

  return (
    <section className="mt-6 pt-4 border-t border-[#2C3038]">
      <button
        type="button"
        aria-expanded={expanded}
        aria-controls={panelId}
        onClick={() => setExpanded((value) => !value)}
        className="w-full flex items-center justify-between gap-3 px-3 py-2.5 rounded-xl border border-[#2C3038] bg-[#141619]/60 hover:border-[#7AB8A4] text-[#E5E3DD] text-sm font-medium"
      >
        <span className="flex items-center gap-2">
          <svg aria-hidden="true" className="w-4 h-4 text-[#7AB8A4]" fill="currentColor" viewBox="0 0 20 20"><path d="M4 4a2 2 0 00-2 2v1h16V6a2 2 0 00-2-2H4z"/><path fillRule="evenodd" d="M18 9H2v5a2 2 0 002 2h12a2 2 0 002-2V9zM4 13a1 1 0 011-1h1a1 1 0 110 2H5a1 1 0 01-1-1zm5-1a1 1 0 100 2h1a1 1 0 100-2H9z" clipRule="evenodd"/></svg>
          Source signer
        </span>
        <svg aria-hidden="true" className={`w-4 h-4 transition-transform ${expanded ? 'rotate-180' : ''}`} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="m6 9 6 6 6-6" strokeLinecap="round" strokeLinejoin="round"/></svg>
      </button>
      <div id={panelId} hidden={!expanded}>
        {expanded && <ReferenceSignerContent clipPlaylist={clipPlaylist} sentenceSource={sentenceSource} />}
      </div>
    </section>
  );
}

// Mount the videos only when expanded, so a hidden looping reference
// cannot consume bandwidth and decoding resources during avatar playback.
function ReferenceSignerContent({ clipPlaylist, sentenceSource }) {
  const sentenceClip =
    sentenceSource && sentenceSource.clip_url ? sentenceSource : null;
  const clips = sentenceClip
    ? []
    : Array.isArray(clipPlaylist)
      ? clipPlaylist.filter((c) => c && c.clip_url)
      : [];
  const [fidelity, setFidelity] = useState(null);

  useEffect(() => {
    if (clips.length === 0) return undefined;
    let cancelled = false;
    fetch('/api/fidelity')
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!cancelled && data) setFidelity(data);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
    // Re-fetch only when the set of glosses changes.
  }, [clips.length]);

  if (!sentenceClip && clips.length === 0) return null;

  if (sentenceClip) {
    return (
      <div className="mt-3">
        <div className="overflow-hidden rounded-xl border border-[#2C3038] bg-[#141619]/80 shadow-[0_4px_16px_rgba(0,0,0,0.3)]">
          <video
            src={sentenceClip.clip_url}
            controls
            autoPlay
            muted
            loop
            playsInline
            preload="auto"
            className="w-full rounded-t-xl"
          />
          <div className="flex items-baseline justify-between px-3 py-2 bg-[#1E2126]/60 border-t border-[#2C3038]">
            <span className="font-mono text-xs text-[#E5E3DD]">
              {sentenceClip.sentence || 'sentence'}
            </span>
            <span className="text-[11px] text-[#9A9E9C]/70 px-2 py-0.5 rounded-full bg-[#9A9E9C]/10 border border-[#9A9E9C]/20">
              sentence footage
            </span>
          </div>
        </div>
        <p className="mt-3 text-center text-[11px] text-[#9A9E9C]/60">
          Original sentence recording behind this avatar clip. Not
          frame-synchronised to the avatar.
        </p>
      </div>
    );
  }

  // The source dataset is MPEG-4 Part 2, which browsers cannot decode. The
  // backend transcodes to H.264 on first request under /clips_web.
  const webSrc = (url) => String(url).replace(/^\/clips\//, '/clips_web/');

  const glossStat = (gloss) => {
    if (!fidelity || !gloss) return null;
    const key = String(gloss).toLowerCase();
    return (fidelity.per_gloss || []).find((g) => g.gloss === key) || null;
  };

  return (
    <div className="mt-3">
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {clips.map((clip, i) => {
          const stat = glossStat(clip.gloss);
          return (
            <div
              key={`${clip.clip_id || i}-${i}`}
              className="overflow-hidden rounded-xl border border-[#2C3038] bg-[#141619]/80 shadow-[0_4px_16px_rgba(0,0,0,0.3)] transition-all duration-200 hover:shadow-[0_8px_24px_rgba(0,0,0,0.4)]"
            >
              {/* Muted autoplay is the only autoplay browsers allow, and it is
                  what makes the signer visible without the user pressing play. */}
              <video
                src={webSrc(clip.clip_url)}
                controls
                autoPlay
                muted
                loop
                playsInline
                preload="auto"
                className="w-full rounded-t-xl"
              />
              <div className="flex items-baseline justify-between px-3 py-2 bg-[#1E2126]/60 border-t border-[#2C3038]">
                <span className="font-mono text-xs text-[#E5E3DD]">
                  {clip.gloss || 'clip'}
                </span>
                {stat && (
                  <span
                    className="text-[11px] text-[#7AB8A4] font-medium px-2 py-0.5 rounded-full bg-[#7AB8A4]/15 border border-[#7AB8A4]/30"
                    title={
                      `Mean handshape error ${stat.mae}° across ${stat.samples} ` +
                      `joint samples; ${Math.round(stat.within_20deg * 100)}% of ` +
                      `them within 20° of this signer.`
                    }
                  >
                    avatar match {Math.round(stat.within_10deg * 100)}%
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>
      <p className="mt-3 text-center text-[11px] text-[#9A9E9C]/60">
        Original clips behind these glosses. Not frame-synchronised to the avatar.
        {fidelity && (
          <>
            {' '}
            Match = share of handshape joint angles within 10° of the signer
            (mean error {fidelity.overall_mae_deg}° across{' '}
            {fidelity.glosses_analyzed} glosses).
          </>
        )}
      </p>
    </div>
  );
}
