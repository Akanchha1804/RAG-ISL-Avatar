import { describe, expect, it } from 'vitest';

import { playbackPayload, playbackSegments } from './unityPlayback';

describe('playbackSegments', () => {
  it('reloads the reviewed NAMASTE clip used by HI and HELLO', () => {
    expect(playbackSegments({animation_clips: [{gloss: 'NAMASTE', url: '/animations/anim_gloss_namaste.json'}]})).toEqual([{gloss: 'NAMASTE', url: '/animations/anim_gloss_namaste.json?rev=20261226-namaste-alignment'}]);
  });

  it('reloads the reviewed CONGRATULATIONS clip without changing the signing order', () => {
    expect(playbackSegments({animation_clips: [
      {gloss: 'CONGRATULATIONS', url: '/animations/anim_gloss_congratulations.json'}
    ]})).toEqual([{gloss: 'CONGRATULATIONS', url: '/animations/anim_gloss_congratulations.json?rev=20261226-congratulations-open-hand'}]);
  });

  it('keeps the backend signing order for composed gloss clips', () => {
    const result = {
      animation_clips: [
        { gloss: 'I', url: '/animations/anim_gloss_i.json' },
        { gloss: 'FINE', url: '/animations/anim_gloss_fine.json' },
        { gloss: 'THANK YOU', url: '/animations/anim_gloss_thank_you.json' },
      ],
    };

    expect(playbackSegments(result)).toEqual([
      { gloss: 'I', url: '/animations/anim_gloss_i.json' },
      { gloss: 'FINE', url: '/animations/anim_gloss_fine.json' },
      { gloss: 'THANK YOU', url: '/animations/anim_gloss_thank_you.json' },
    ]);
  });

  it('reloads the reviewed FOOD clip without changing the signing order', () => {
    expect(playbackSegments({animation_clips: [
      {gloss: 'FOOD', url: '/animations/anim_gloss_food.json'}
    ]})).toEqual([{gloss: 'FOOD', url: '/animations/anim_gloss_food.json?rev=20261226-food-wrist-roll'}]);
  });

  it('uses the letter for fingerspelling entries', () => {
    const result = {
      animation_clips: [
        { gloss: 'A', letter: 'A', kind: 'fingerspelling', url: '/animations/fingerspell_a.json' },
      ],
    };

    expect(playbackSegments(result)).toEqual([
      { gloss: 'A', url: '/animations/fingerspell_a.json' },
    ]);
  });

  it('labels a spelled letter, not the whole word, for each letter clip', () => {
    const result = {
      animation_clips: [
        { gloss: 'WALLET', letter: 'W', kind: 'fingerspelling', url: '/animations/fingerspell_w.json' },
        { gloss: 'WALLET', letter: 'A', kind: 'fingerspelling', url: '/animations/fingerspell_a.json' },
      ],
    };

    expect(playbackSegments(result)).toEqual([
      { gloss: 'W', url: '/animations/fingerspell_w.json' },
      { gloss: 'A', url: '/animations/fingerspell_a.json' },
    ]);
  });

  it('falls back to one reviewed sentence clip', () => {
    const result = { animation_url: '/animations/anim_help_me.json' };

    expect(playbackSegments(result)).toEqual([
      { gloss: null, url: '/animations/anim_help_me.json' },
    ]);
  });

  it('returns nothing when the backend baked nothing', () => {
    expect(playbackSegments({ gloss_sequence: ['WHO'] })).toEqual([]);
    expect(playbackSegments(null)).toEqual([]);
  });

  it('drops malformed entries instead of sending an empty url', () => {
    const result = { animation_clips: [{ gloss: 'I' }, null, { gloss: 'GO', url: '/x.json' }] };

    expect(playbackSegments(result)).toEqual([{ gloss: 'GO', url: '/x.json' }]);
  });
});

describe('playbackPayload', () => {
  it('plays once by default so the sequence can finish', () => {
    const payload = playbackPayload({ animation_clips: [{ gloss: 'I', url: '/a.json' }] });

    expect(JSON.parse(payload)).toEqual({
      segments: [{ gloss: 'I', url: '/a.json' }],
      loop: false,
    });
  });

  it('serialises an explicit loop for the C# player', () => {
    const payload = playbackPayload(
      { animation_clips: [{ gloss: 'I', url: '/a.json' }] },
      { loop: true }
    );

    expect(JSON.parse(payload)).toEqual({
      segments: [{ gloss: 'I', url: '/a.json' }],
      loop: true,
    });
  });

  it('returns null when there is nothing to play', () => {
    expect(playbackPayload({ animation_clips: [] })).toBeNull();
  });
});
