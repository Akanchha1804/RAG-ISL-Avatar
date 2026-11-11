import { useEffect, useState } from 'react';

// Source-signer reference panel.
//
// Shows the recorded CISLR clips the glosses were learned from, next to the
// avatar. These are the actual signers, not a rendering of them. They are not
// frame-synchronised to the avatar: the sentence animation is a concatenation
// of per-gloss bakes, while these are the original clips.
//
// Each clip is annotated with the measured handshape agreement between the
// avatar's baked animation for that gloss and this signer's landmarks, so the
// claim "the avatar signs what this person signed" can be checked per gloss
// rather than taken on trust.
export default function ReferenceSigner({ clipPlaylist }) {
  const clips = Array.isArray(clipPlaylist)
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

  if (clips.length === 0) return null;

  // The source dataset is MPEG-4 Part 2, which browsers cannot decode. The
  // backend transcodes to H.264 on first request under /clips_web.
  const webSrc = (url) => String(url).replace(/^\/clips\//, '/clips_web/');

  const glossStat = (gloss) => {
    if (!fidelity || !gloss) return null;
    const key = String(gloss).toLowerCase();
    return (fidelity.per_gloss || []).find((g) => g.gloss === key) || null;
  };

  return (
    <div className="mt-6 border-t border-white/10 pt-4">
      <h3 className="mb-3 text-center text-xs uppercase tracking-widest text-slate-400">
        Source signer
      </h3>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {clips.map((clip, i) => {
          const stat = glossStat(clip.gloss);
          return (
            <div
              key={`${clip.clip_id || i}-${i}`}
              className="overflow-hidden rounded-lg border border-white/10 bg-black/40"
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
                className="w-full"
              />
              <div className="flex items-baseline justify-between px-2 py-1">
                <span className="font-mono text-xs text-slate-300">
                  {clip.gloss || 'clip'}
                </span>
                {stat && (
                  <span
                    className="text-[11px] text-slate-400"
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
      <p className="mt-2 text-center text-[11px] text-slate-500">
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
