import { expect, test } from '@playwright/test';

test('explainer shows what the solver looks at and both of its opinions on each move', async ({
  page,
}) => {
  await page.goto('./#/how');
  await expect(page.getByRole('heading', { name: 'How the solver thinks' })).toBeVisible();

  // a live decision: the facts the table looks at, and a weight for every listed move
  await expect(page.getByTestId('how-sees').locator('dt').first()).toBeVisible({ timeout: 60_000 });
  const moves = page.getByTestId('how-moves').getByRole('listitem');
  await expect(moves.first()).toContainText('habit');

  // the look-ahead finishes, gives a verdict, and its move can be played to reach the next decision
  const next = page.getByTestId('how-next');
  for (let k = 0; k < 3; k++) {
    await expect(next).toBeEnabled({ timeout: 60_000 });
    await expect(page.getByTestId('how-verdict')).toContainText(/agree|pick different|disagree/);
    await next.click();
  }
  await expect(next).toBeEnabled({ timeout: 60_000 });
  await expect(page.getByTestId('how-sees')).toContainText('The pile asks for');
});
