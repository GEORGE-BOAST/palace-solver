import { describe, expect, it } from 'vitest';
import type { Evaluation, Move } from '../engine/types';
import { narrate } from './narrate';

// play.ts pulls in the worker client; only its pure helpers are under test here
import { addToSession, gradeChoice, tooClose, winMargin } from './play';

const moves: Move[] = [
  { i: 0, kind: 'play', rank: 2, n: 1, up: 0, label: 'play 1x 4' },
  { i: 1, kind: 'play', rank: 12, n: 1, up: 0, label: 'play 1x A' },
  { i: 2, kind: 'pickup', label: 'pick up the pile' },
];
const evaluation: Evaluation = {
  samples: 600,
  best: 0,
  moves: [
    { i: 0, win: 61.2, loss: 0, se: 0, grade: 0 },
    // 0.9 points worse but within noise: the engine grades it Best
    { i: 1, win: 60.3, loss: 0.9, se: 1.4, grade: 0 },
    { i: 2, win: 48.0, loss: 13.2, se: 1.9, grade: 4 },
  ],
};

describe('grading', () => {
  it('charges nothing for moves graded Best, as the terminal trainer does', () => {
    expect(gradeChoice(moves, evaluation, 1, false)).toMatchObject({ grade: 0, loss: 0 });
    expect(gradeChoice(moves, evaluation, 2, false)).toMatchObject({ grade: 4, loss: 13.2 });
  });

  it('does not call a move Best unless it is the top move', () => {
    // the top move itself is not "too close"; a move 0.9 behind within the margin is
    expect(tooClose(evaluation, 0)).toBe(false);
    expect(tooClose(evaluation, 1)).toBe(true);
    expect(tooClose(evaluation, 2)).toBe(false);
    expect(gradeChoice(moves, evaluation, 1, false)).toMatchObject({
      close: true,
      gap: 0.9,
      margin: 2.8,
    });
    expect(gradeChoice(moves, evaluation, 0, false).close).toBe(false);
    // about +-4 points on a win chance from 600 play-outs
    expect(winMargin(50, 600)).toBeCloseTo(4, 0);
  });

  it('keeps hinted decisions out of the session summary', () => {
    let s = { decisions: 0, lost: 0, counts: [0, 0, 0, 0, 0], games: 0, wins: 0 } as Parameters<
      typeof addToSession
    >[0];
    s = addToSession(s, gradeChoice(moves, evaluation, 2, false));
    s = addToSession(s, gradeChoice(moves, evaluation, 0, false));
    s = addToSession(s, gradeChoice(moves, evaluation, 2, true));
    expect(s.decisions).toBe(2);
    expect(s.counts).toEqual([1, 0, 0, 0, 1]);
    expect(s.lost).toBeCloseTo(13.2);
  });
});

describe('narrate', () => {
  const name = (seat: number) => (seat === 0 ? 'You' : `Player ${seat + 1}`);
  const base = {
    rank: 8,
    count: 1,
    took: 0,
    flipPlayed: false,
    burn: false,
    over: false,
    winner: -1,
    label: '',
  };
  it('describes plays, burns and failed flips', () => {
    expect(narrate({ ...base, seat: 0, kind: 'play', burn: true }, name)).toMatchObject({
      text: 'You played 10. The pile burns! You go again.',
      tone: 'burn',
    });
    expect(narrate({ ...base, seat: 1, kind: 'play', rank: 3, count: 3 }, name).text).toBe(
      'Player 2 played 5 ×3.',
    );
    expect(narrate({ ...base, seat: 1, kind: 'flip', rank: 2, took: 5 }, name)).toMatchObject({
      text: 'Player 2 flipped a face-down 4: no good, takes it and the pile (5 cards).',
      tone: 'bad',
    });
    expect(
      narrate({ ...base, seat: 1, kind: 'flip', flipPlayed: true, over: true, winner: 1 }, name)
        .text,
    ).toBe('Player 2 flipped a face-down 10: it plays. Player 2 wins!');
  });
});
