import { fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import ReferenceSigner from './ReferenceSigner';

vi.mock('../api', () => ({}));

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('ReferenceSigner', () => {
  it('shows the sentence recording instead of per-gloss clips for a sentence bake', () => {
    const fetchMock = vi.fn(() =>
      Promise.resolve({ ok: true, json: () => Promise.resolve({ per_gloss: [] }) }),
    );
    vi.stubGlobal('fetch', fetchMock);

    const { container } = render(
      <ReferenceSigner
        clipPlaylist={[
          { gloss: 'WORRY', clip_url: '/clips/worry.mp4' },
          { gloss: 'NOT', clip_url: '/clips/not.mp4' },
        ]}
        sentenceSource={{
          sentence: 'do not worry',
          clip_url: '/sentence_clips/do%20not%20worry/MVI_6633.MP4',
          landmark_file: 'do_not_worry_landmarks.json',
        }}
      />,
    );

    expect(container.querySelector('video')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Source signer' }));
    expect(screen.getByText('do not worry')).toBeTruthy();
    expect(screen.getByText('sentence footage')).toBeTruthy();
    const videos = container.querySelectorAll('video');
    expect(videos).toHaveLength(1);
    expect(videos[0].getAttribute('src')).toBe(
      '/sentence_clips/do%20not%20worry/MVI_6633.MP4',
    );
    expect(screen.queryByText('WORRY')).toBeNull();
    expect(screen.queryByText('NOT')).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('keeps per-gloss clips and their web transcoding for composed playback', () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.resolve({ ok: false })),
    );

    const { container } = render(
      <ReferenceSigner
        clipPlaylist={[{ gloss: 'HELLO', clip_url: '/clips/uid-hello.mp4' }]}
      />,
    );

    const toggle = screen.getByRole('button', { name: 'Source signer' });
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(container.querySelector('video')).toBeNull();
    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByText('HELLO')).toBeTruthy();
    const video = container.querySelector('video');
    expect(video.getAttribute('src')).toBe('/clips_web/uid-hello.mp4');
    fireEvent.click(toggle);
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(container.querySelector('video')).toBeNull();
    fireEvent.click(toggle);
    expect(container.querySelector('video')).toBeTruthy();
  });

  it('renders nothing when there is no reference footage', () => {
    const { container } = render(
      <ReferenceSigner clipPlaylist={[]} sentenceSource={null} />,
    );
    expect(container.firstChild).toBeNull();
  });
});
