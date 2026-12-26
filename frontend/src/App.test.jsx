import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import App from './App';
import { UNITY_PLAYER_URL } from './components/unityPlayback';

vi.mock('./ws', () => ({
  connectPipeline: vi.fn(),
  sendTextForTranslation: vi.fn(),
  sendAudioForTranslation: vi.fn(),
  disconnectPipeline: vi.fn(),
  isConnected: vi.fn(() => false),
}));

describe('Unity-only application', () => {
  it('mounts the current Unity WebGL player directly, with no alternate renderer', () => {
    render(<App />);
    expect(screen.getByTitle('Unity ISL avatar').getAttribute('src')).toBe(UNITY_PLAYER_URL);
    expect(screen.queryByRole('button', { name: /three.js/i })).toBeNull();
    expect(screen.queryByRole('button', { name: /unity webgl/i })).toBeNull();
    expect(screen.getByText('Avatar Viewport')).toBeTruthy();
  });
});
