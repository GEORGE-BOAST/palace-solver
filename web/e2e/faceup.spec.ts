import { expect, test } from '@playwright/test';

test('face-up tools compute live: six-card splits and the ranking of sets', async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem('palace.settings.v1', JSON.stringify({ players: 2, gradeSamples: 60 }));
  });
  await page.goto('./#/faceup');

  // the ranking starts simulating by itself and fills in all 455 sets
  const progress = page.getByTestId('rank-progress');
  await expect(progress).not.toHaveAttribute('data-games', '0', { timeout: 60_000 });
  await expect(page.getByText('455 of 455 sets')).toBeVisible();
  await page.getByTestId('rank-toggle').click();
  await expect(page.getByTestId('rank-toggle')).toHaveText(/Simulate/);

  // "is 3-3-10 better than 2-3-10?": filter to the sets holding a 3 and a 10
  await page.getByTestId('need-add-1').click();
  await page.getByTestId('need-add-8').click();
  const list = page.getByTestId('rank-list').getByRole('listitem');
  await expect(list).toHaveCount(13);
  await expect(page.locator('[data-set="1-1-8"]')).toContainText('%');
  await expect(page.locator('[data-set="0-1-8"]')).toContainText('%');

  // the grid: a 10 fixed, rows and columns the other two cards; tap a cell for the set
  await expect(page.getByTestId('set-grid').getByRole('cell').getByRole('button')).toHaveCount(169);
  await page.getByRole('button', { name: /^10, 3, 3:/ }).click();
  await expect(page.getByTestId('grid-detail')).toContainText(/of 455 sets/);
  await page.getByTestId('anchor-12').click();
  await expect(page.getByRole('button', { name: /^A, A, A:/ })).toBeVisible();

  // six cards 3 3 2 10 5 J: 14 different ways to choose the face-up three
  for (const r of [1, 1, 0, 8, 3, 9]) await page.getByTestId(`six-add-${r}`).click();
  const results = page.getByTestId('six-results').getByRole('listitem');
  await expect(results).toHaveCount(14, { timeout: 60_000 });
  await expect(results.first()).toContainText('best');

  // results survive a reload (kept per strategy table in the browser)
  const games = await progress.getAttribute('data-games');
  await page.reload();
  await expect
    .poll(async () => Number(await page.getByTestId('rank-progress').getAttribute('data-games')))
    .toBeGreaterThanOrEqual(Number(games));
});
