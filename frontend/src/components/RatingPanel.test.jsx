import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import RatingPanel from './RatingPanel';
import { submitRating } from '../api';

vi.mock('../api', () => ({ submitRating: vi.fn() }));

const RESULT = {
  input_text: 'i need water',
  gloss_sequence: ['WATER', 'I'],
  method: 't5_context',
  rag_mode: 'context',
};

describe('RatingPanel', () => {
  beforeEach(() => {
    submitRating.mockReset();
    submitRating.mockResolvedValue({ stored: true });
  });

  it('does not submit anything until a score is clicked', () => {
    render(<RatingPanel result={RESULT} />);
    expect(submitRating).not.toHaveBeenCalled();
  });

  it('records the clicked score with the judged glosses and RAG mode', async () => {
    render(<RatingPanel result={RESULT} />);

    fireEvent.click(screen.getByRole('button', { name: '5 - Excellent' }));

    await waitFor(() => expect(submitRating).toHaveBeenCalledTimes(1));
    expect(submitRating).toHaveBeenCalledWith({
      text: 'i need water',
      glosses: ['WATER', 'I'],
      method: 't5_context',
      useRag: true,
      rating: 5,
    });
    expect(await screen.findByText('Rating saved.')).toBeTruthy();
  });

  it('shows the error when the store is unavailable', async () => {
    submitRating.mockRejectedValue(new Error('Rating store unavailable'));
    render(<RatingPanel result={RESULT} />);

    fireEvent.click(screen.getByRole('button', { name: '3 - Fair' }));

    expect(await screen.findByText('Rating store unavailable')).toBeTruthy();
  });

  it('renders nothing when there are no glosses to judge', () => {
    const { container } = render(
      <RatingPanel result={{ input_text: 'hello', glosses: '' }} />,
    );
    expect(container.firstChild).toBeNull();
  });
});
