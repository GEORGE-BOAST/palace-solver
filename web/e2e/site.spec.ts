import { expect, test } from '@playwright/test';

test('footer links to the source, the licence and the strategy', async ({ page }) => {
  await page.goto('./');
  const footer = page.getByTestId('footer');
  await expect(footer.getByRole('link', { name: 'Source on GitHub' })).toHaveAttribute(
    'href',
    'https://github.com/GEORGE-BOAST/palace-solver',
  );
  await expect(footer.getByRole('link', { name: 'MIT licence' })).toHaveAttribute(
    'href',
    /\/LICENSE$/,
  );
  await page.getByTestId('strategy-open').click();
  await expect(page.getByTestId('strategy').getByRole('listitem')).toHaveCount(9);
  await expect(page.getByText('Measured, not proven.')).toBeVisible();
});

test('share tags point at the public address', async ({ page }) => {
  await page.goto('./');
  await expect(page.locator('link[rel="canonical"]')).toHaveAttribute(
    'href',
    'https://palace.georgeboast.com/',
  );
  await expect(page.locator('meta[property="og:image"]')).toHaveAttribute(
    'content',
    'https://palace.georgeboast.com/og.png',
  );
  // the picture itself ships with the site
  const res = await page.request.get('./og.png');
  expect(res.ok()).toBe(true);
});

test('an unknown address says so and offers a way back', async ({ page }) => {
  await page.goto('./#/nowhere');
  await expect(
    page.getByRole('heading', { name: 'There is no page at this address' }),
  ).toBeVisible();
  await page.getByRole('link', { name: 'Go to Play' }).click();
  await expect(page.getByTestId('deal')).toBeVisible();
});

test('the face-up choice fits a phone screen', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 800 });
  await page.addInitScript(() => {
    localStorage.setItem(
      'palace.settings.v1',
      JSON.stringify({ players: 2, opponent: 'table', pace: 'instant', gradeSamples: 60 }),
    );
  });
  await page.goto('./');
  await page.getByTestId('deal').click();
  const cards = page.getByTestId('setup-cards').getByRole('button');
  await expect(cards).toHaveCount(6, { timeout: 60_000 });
  for (const k of [0, 5]) {
    const box = (await cards.nth(k).boundingBox())!;
    expect(box.x).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width).toBeLessThanOrEqual(375);
  }
});
