// Contract between the React app and the Unity WebGL player.
//
// The backend has already resolved the gloss sequence into ordered clip URLs
// (`animation_clips`) or one reviewer-approved sentence clip (`animation_url`).
// The Unity player only replays that list, so this module turns a pipeline
// result into the exact payload the player accepts — and nothing more. It does
// not re-resolve glosses or invent a fallback order; the existing backend
// resolver stays the single source of truth.

export const UNITY_PLAYER_URL = '/unity/warm-grade-20261226/index.html?mesh=wrist-adaptive';

// Ordered playback segments, preserving the backend's signing order.
export function playbackSegments(result) {
  if (!result) return [];

  const clips = Array.isArray(result.animation_clips) ? result.animation_clips : [];
  if (clips.length) {
    return clips
      .filter((clip) => clip && clip.url)
      .map((clip) => ({
        // A fingerspelled letter is its own sign, so show the letter rather
        // than repeating the whole word for every frame of the word. Word
        // clips carry `gloss`.
        gloss:
          clip.kind === 'fingerspelling'
            ? clip.letter || clip.gloss || null
            : clip.gloss || clip.letter || null,
        // The browser/Unity cache keys by URL. Force the corrected reviewed
        // Congratulations dictionary clip to reload.
        url: clip.url === '/animations/anim_gloss_congratulations.json'
          ? clip.url + '?rev=20261226-congratulations-open-hand'
          : clip.url === '/animations/anim_gloss_good.json'
            ? clip.url + '?rev=20261226-good-pinch'
            : clip.url === '/animations/anim_gloss_food.json'
              ? clip.url + '?rev=20261226-food-wrist-roll'
              : clip.url === '/animations/anim_gloss_namaste.json'
                ? clip.url + '?rev=20261226-namaste-alignment'
                : clip.url,
      }));
  }

  if (result.animation_url) return [{ gloss: null, url: result.animation_url }];
  return [];
}

// JSON string for SignWebPlayer.PlayJson, or null when there is nothing baked.
//
// Play once by default. A looping sentence never reports `done`, so the
// "Signing: <gloss>" label stays on the last sign and the avatar restarts the
// same sequence forever - which reads as being stuck on a word. Pass
// `{ loop: true }` only for an explicit repeat mode.
export function playbackPayload(result, { loop = false } = {}) {
  const segments = playbackSegments(result);
  if (!segments.length) return null;
  return JSON.stringify({ segments, loop });
}
