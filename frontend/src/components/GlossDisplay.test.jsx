import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import GlossDisplay from './GlossDisplay';

function result(overrides = {}) {
  return {
    input_text: 'hello morning',
    glosses: 'HELLO MORNING',
    gloss_sequence: ['HELLO', 'MORNING'],
    method: 'word_by_word',
    landmark_url: '',
    landmark_file: '',
    animation: {
      clip_playlist: [],
      unresolved_tokens: [],
      unsupported_tokens: ['MORNING'],
      retrieval_detail: { level: 'composed', store: 'json' },
    },
    ...overrides,
  };
}

describe('GlossDisplay', () => {
  it('states that this result has no baked sign', () => {
    render(<GlossDisplay result={result()} />);
    expect(screen.getByText('No baked sign for these glosses: text only.')).toBeTruthy();
    expect(screen.queryByText(/Playing baked avatar animation/)).toBeNull();
  });

  it('reports experimental gloss-by-gloss playback when clips exist', () => {
    render(
      <GlossDisplay
        result={result({
          animation_clips: [
            { gloss: 'HELLO', url: '/animations/anim_gloss_namaste.json' },
          ],
        })}
      />,
    );
    expect(screen.getByText(/Signing 1 of 2 glosses/)).toBeTruthy();
  });

  it('names tokens that are not in the vocabulary', () => {
    render(
      <GlossDisplay
        result={result({
          gloss_sequence: ['HELLO', 'Rahul'],
          glosses: 'HELLO Rahul',
          animation: {
            clip_playlist: [],
            unresolved_tokens: ['Rahul'],
            unsupported_tokens: ['Rahul'],
          },
        })}
      />,
    );
    expect(screen.getByText('Not in vocabulary: Rahul')).toBeTruthy();
  });

  it('shows the English conversion for Hindi input', () => {
    render(
      <GlossDisplay
        result={result({
          input_text: 'सुप्रभात',
          gloss_sequence: ['GOOD', 'MORNING'],
          glosses: 'GOOD MORNING',
          translation: {
            detected_language: 'hi',
            source_text: 'सुप्रभात',
            translated_text: 'Good morning',
          },
        })}
      />,
    );
    expect(screen.getByText('Translated (hi → en)')).toBeTruthy();
    expect(screen.getByText('Good morning')).toBeTruthy();
  });

  it('shows why Hindi input was not translated', () => {
    render(
      <GlossDisplay
        result={result({
          input_text: 'सुप्रभात',
          translation: {
            detected_language: 'hi',
            source_text: 'सुप्रभात',
            translated_text: null,
            warning: 'translation unavailable; original text used',
          },
        })}
      />,
    );
    expect(screen.getByText('translation unavailable; original text used')).toBeTruthy();
  });
});


describe('avatar coverage warnings', () => {
  it('names both an unknown sign and a video-only sign omitted by the avatar', () => {
    render(<GlossDisplay result={result({
      gloss_sequence: ['I', 'LOST', 'MY', 'WALLET'],
      animation_clips: [{gloss: 'I', url: '/i.json'}, {gloss: 'MY', url: '/my.json'}],
      animation: {unresolved_tokens: ['LOST'], resolved_tokens: ['I', 'MY', 'WALLET']},
    })} />);
    expect(screen.getByText(/Signing 2 of 4 glosses/)).toBeTruthy();
    expect(screen.getByRole('alert').textContent).toContain('No 3D animation is baked for: LOST, WALLET.');
    expect(screen.getByRole('alert').textContent).toContain('meaning may be incomplete');
  });

  it('does not warn for complete sentence playback despite missing per-gloss clips', () => {
    render(<GlossDisplay result={result({animation_url: '/sentence.json'})} />);
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('does not warn for complete composed playback', () => {
    render(<GlossDisplay result={result({animation_clips: [
      {gloss: 'HELLO', url: '/hello.json'}, {gloss: 'MORNING', url: '/morning.json'},
    ]})} />);
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('names every omitted sign when no avatar animation is available', () => {
    render(<GlossDisplay result={result()} />);
    expect(screen.getByRole('alert').textContent).toContain('No 3D animation is baked for: HELLO, MORNING.');
  });

  it('counts repeated multi-word glosses separately and ignores clips without a URL', () => {
    render(<GlossDisplay result={result({
      gloss_sequence: ['THANK YOU', 'THANK YOU', 'MORNING'],
      animation_clips: [{gloss: 'thank you', url: '/thanks.json'}, {gloss: 'MORNING', url: ''}],
    })} />);
    expect(screen.getByText(/Signing 1 of 3 glosses/)).toBeTruthy();
    expect(screen.getByRole('alert').textContent).toContain('No 3D animation is baked for: THANK YOU, MORNING.');
  });
});


describe('fingerspelling fallback', () => {
  it('counts a complete fingerspelled word once, including repeated letters', () => {
    render(<GlossDisplay result={result({
      gloss_sequence: ['ABBA', 'ABBA'],
      animation_clips: [0, 1].flatMap(() => [...'ABBA'].map((letter, letter_index) => ({
        gloss: 'ABBA', url: `/animations/fingerspell_${letter.toLowerCase()}.json`,
        kind: 'fingerspelling', letter, letter_index,
      }))),
      animation: {unresolved_tokens: ['ABBA'], fingerspelling: {
        words: [{word: 'ABBA', letters: [...'ABBA']}], unavailable: [],
      }},
    })} />);
    expect(screen.getByText(/Signing 2 of 2 glosses/)).toBeTruthy();
    expect(screen.getByText(/Fingerspelled words: ABBA/)).toBeTruthy();
    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.queryByText(/Not in vocabulary/)).toBeNull();
  });

  it('explains missing letter assets separately from missing word animations', () => {
    render(<GlossDisplay result={result({animation: {fingerspelling: {
      words: [], unavailable: [
        {word: 'RAHUL', reason: 'missing_reviewed_letters', missing_letters: ['R', 'A']},
        {word: 'WALLET', reason: 'word_animation_missing'},
      ],
    }}})} />);
    expect(screen.getByText(/RAHUL: fingerspelling unavailable/)).toBeTruthy();
    expect(screen.getByText(/WALLET: a recorded sign exists/)).toBeTruthy();
  });
});
