import { expect, test } from '@playwright/test';

test('face-up chart shows the matrix and explains a tapped cell', async ({ page }) => {
  await page.goto('./#/chart');
  // the 10 is the best face-up card for every player count
  await expect(page.getByTestId('priority').getByRole('listitem').first()).toHaveAttribute(
    'data-rank',
    '8',
  );
  await expect(page.getByTestId('matrix').getByRole('button')).toHaveCount(13 * 12);

  await page.getByRole('button', { name: /^10 face-up, 5 in hand/ }).click();
  await expect(page.getByTestId('cell-detail')).toContainText('put the 10 face-up and keep the 5');
  await page.getByRole('radio', { name: '4' }).click();
  await expect(page.getByTestId('matrix').getByRole('button')).toHaveCount(13 * 12);
  await expect(page.getByText(/random deals for 4 players/)).toBeVisible();
});
