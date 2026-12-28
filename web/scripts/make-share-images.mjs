// Draws the two PNGs the page head points at: public/og.png (the picture shown when the
// site is shared, 1200 x 630) and public/apple-touch-icon.png (180 x 180). Run it again
// only if the artwork should change:  node scripts/make-share-images.mjs
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from '@playwright/test';

const out = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../public');
const felt = 'radial-gradient(120% 90% at 50% 0%, #17573a 0%, #0b2e1c 60%, #071f13 100%)';
const card = (rank, suit, red, rotate, w) => `
  <div style="width:${w}px;height:${w * 1.4}px;border-radius:${w * 0.09}px;background:#fdfaf1;
    box-shadow:0 ${w * 0.06}px ${w * 0.16}px rgba(0,0,0,.45);transform:rotate(${rotate}deg);
    position:relative;color:${red ? '#b4232a' : '#1c1917'};font-family:Georgia,serif;font-weight:700">
    <div style="position:absolute;top:${w * 0.07}px;left:${w * 0.1}px;font-size:${w * 0.36}px">${rank}</div>
    <div style="position:absolute;left:0;right:0;bottom:${w * 0.1}px;text-align:center;
      font-size:${w * 0.6}px;font-family:system-ui,sans-serif;font-weight:400">${suit}</div>
  </div>`;

const og = `<body style="margin:0;width:1200px;height:630px;background:${felt};display:flex;
  align-items:center;justify-content:space-between;padding:0 90px;box-sizing:border-box;
  font-family:ui-rounded,'Avenir Next','Segoe UI',system-ui,sans-serif;color:#dff3e6">
  <div style="max-width:600px">
    <div style="font-family:Georgia,serif;font-weight:700;font-size:92px;letter-spacing:-2px">
      Palace <span style="color:#8fcfa9">trainer</span></div>
    <div style="font-size:38px;line-height:1.25;margin-top:22px">Practise the card game against a
      solver. Every move graded.</div>
    <div style="font-size:26px;color:#8fcfa9;margin-top:26px">Free and open source · 2 to 4 players</div>
  </div>
  <div style="display:flex;gap:0;margin-right:10px">
    <div style="margin-right:-46px;margin-top:26px">${card('10', '♥', true, -12, 170)}</div>
    <div style="z-index:1">${card('A', '♠', false, 0, 170)}</div>
    <div style="margin-left:-46px;margin-top:26px">${card('3', '♦', true, 12, 170)}</div>
  </div></body>`;

const icon = `<body style="margin:0;width:180px;height:180px;background:${felt};display:flex;
  align-items:center;justify-content:center">${card('10', '♥', true, 0, 92)}</body>`;

const browser = await chromium.launch();
for (const [name, html, width, height] of [
  ['og.png', og, 1200, 630],
  ['apple-touch-icon.png', icon, 180, 180],
]) {
  const page = await browser.newPage({ viewport: { width, height } });
  await page.setContent(html);
  await page.screenshot({ path: path.join(out, name) });
  await page.close();
  console.log(`wrote public/${name}`);
}
await browser.close();
