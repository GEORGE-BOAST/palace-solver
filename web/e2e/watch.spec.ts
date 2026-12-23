import { expect, test } from '@playwright/test';

test('runs a watched game to the end with every hand visible', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.addInitScript(() => {
    localStorage.setItem(
      'palace.settings.v1',
      JSON.stringify({
        watchPlayers: 3,
        watchPolicies: ['table', 'casual', 'lowest', 'random'],
        watchSpeed: 4,
        watchAuto: false,
      }),
    );
  });
  await page.goto('./');
  await page.getByTestId('nav-watch').click();
  await expect(page).toHaveURL(/#\/watch$/);

  const status = page.getByTestId('watch-status');
  await expect(status).toHaveAttribute('data-status', 'ready');
  await expect(page.getByTestId('seat')).toHaveCount(3);
  // nothing is hidden in watch mode
  await expect(page.getByLabel(/hidden hand cards/)).toHaveCount(0);

  // step through the three face-up choices by hand, then let it run
  for (let k = 0; k < 3; k++) {
    await page.getByTestId('watch-step').click();
    await expect(page.getByTestId('log').getByRole('listitem')).toHaveCount(k + 1);
  }
  await expect(page.getByTestId('pile')).toBeVisible();

  await page.getByTestId('watch-toggle').click();
  await expect(status).toHaveAttribute('data-status', 'over', { timeout: 120_000 });
  await expect(status).toContainText(/Player \d wins\.|Game drawn/);
  await expect(page.getByTestId('watch-toggle')).toHaveText(/Play next game/);
  await expect(page.locator('h2', { hasText: 'Results' })).toContainText('1 game');
  expect(errors).toEqual([]);

  // a deep link straight to the page works on a plain static host
  await page.reload();
  await expect(page.getByTestId('watch-status')).toHaveAttribute('data-status', 'ready');
});
