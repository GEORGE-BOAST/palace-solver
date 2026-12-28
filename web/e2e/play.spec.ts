import { expect, test, type Page } from '@playwright/test';

const settings = (patch: Record<string, unknown>) => (page: Page) =>
  page.addInitScript((value) => {
    localStorage.setItem('palace.settings.v1', JSON.stringify(value));
  }, patch);

test('plays a full game by always choosing the first legal move', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  // instant opponents and light grading keep the test short; the rules are unchanged
  await settings({ players: 2, opponent: 'table', pace: 'instant', gradeSamples: 60 })(page);
  await page.goto('./');

  await expect(page.getByTestId('table-status')).toContainText('Strategy table ready');
  await page.getByTestId('deal').click();

  // choose the first three of the six cards to put face-up
  await expect(page.getByTestId('setup-cards')).toBeVisible();
  await expect(page.getByTestId('setup-cards').getByRole('button')).toHaveCount(6);
  for (const k of [0, 1, 2]) await page.getByTestId(`setup-card-${k}`).click();
  await page.getByTestId('confirm-setup').click();
  await expect(page.getByTestId('pile')).toBeVisible();

  const prompt = page.getByTestId('prompt');
  const ready = page.locator('[data-testid="prompt"][data-my-turn="true"]');
  const over = page.locator('[data-testid="prompt"][data-status="over"]');
  let moves = 0;
  let sawGrade = false;
  for (;;) {
    await expect(ready.or(over)).toBeVisible({ timeout: 60_000 });
    if ((await prompt.getAttribute('data-status')) === 'over') break;
    const options = await page.getByTestId('moves').getByRole('button').count();
    const ply = await prompt.getAttribute('data-ply');
    await page.getByTestId('move-0').click();
    if (options > 1 && !sawGrade) {
      // a real choice is graded: label, every option's win chance, and the choice marked
      await expect(page.getByTestId('grade')).toBeVisible();
      await expect(page.getByTestId('grade-label').first()).toHaveText(
        /Best|Too close to call|Good|Inaccuracy|Mistake|Blunder/,
      );
      await expect(page.getByTestId('eval-list')).toContainText('%');
      await expect(page.getByTestId('eval-list')).toContainText('you');
      sawGrade = true;
    }
    // wait until the move has been applied before looking at the table again
    await expect(prompt).not.toHaveAttribute('data-ply', ply ?? '');
    expect(++moves).toBeLessThanOrEqual(400);
  }

  expect(sawGrade).toBe(true);
  await expect(prompt).toHaveText(/You win!|Player \d wins\.|Game drawn/);
  const decisions = Number(await page.getByTestId('summary-decisions').textContent());
  expect(decisions).toBeGreaterThan(0);
  expect(decisions).toBeLessThanOrEqual(moves + 1);
  await expect(page.getByTestId('summary')).toContainText(/Games won: [01] of 1/);

  // the summary is kept on the device: it is still there after a reload
  await page.reload();
  await page.getByTestId('deal').click();
  await expect(page.getByTestId('summary')).toContainText(/Games won: [01] of 1/);
  // a game in progress is not thrown away without asking
  await page.getByTestId('new-game').click();
  await expect(page.getByText('Abandon this game?')).toBeVisible();
  await page.getByTestId('new-game-cancel').click();
  await expect(page.getByTestId('setup-cards')).toBeVisible();
  expect(errors).toEqual([]);
});

test('hint shows the numbers first and keeps the move out of the summary', async ({ page }) => {
  await settings({ players: 3, opponent: 'casual', pace: 'instant', gradeSamples: 40 })(page);
  await page.goto('./');
  await page.getByTestId('deal').click();
  await expect(page.getByTestId('setup-cards')).toBeVisible({ timeout: 60_000 });

  await page.getByTestId('hint-button').click();
  await expect(page.getByTestId('eval-list')).toContainText('%');
  for (const k of [0, 1, 2]) await page.getByTestId(`setup-card-${k}`).click();
  await page.getByTestId('confirm-setup').click();
  await expect(page.getByTestId('grade')).toContainText('Hint used');
  await expect(page.getByTestId('summary-decisions')).toHaveText('0');

  // the card count covers exactly the cards this seat has not seen
  await expect(page.getByTestId('pile')).toBeVisible({ timeout: 60_000 });
  await page.getByTestId('count-button').click();
  await expect(page.getByTestId('count-panel').getByRole('listitem')).toHaveCount(13);
  await expect(page.getByRole('dialog')).toContainText('unseen in total');
});
