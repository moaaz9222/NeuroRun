// Visual and browser QA against the running local application.
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { mkdir, writeFile } from 'node:fs/promises';
const require = createRequire(import.meta.url);
const { chromium } = process.env.NEURORUN_NODE_MODULES
  ? require(resolve(process.env.NEURORUN_NODE_MODULES, 'playwright')) : require('playwright');
const browser = await chromium.launch({ channel: 'msedge', headless: true });
const errors = [];
try {
  await mkdir('reports/screenshots', { recursive: true });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1050 } });
  page.on('pageerror', e => errors.push(e.message));
  await page.goto('http://127.0.0.1:8501/');
  await page.getByRole('radio', { name: 'Overview', exact: true }).waitFor();
  const checks = [];
  for (const name of ['Overview', 'Signal Lab', 'Model Evaluation', 'BCI Game', 'Manual Game', 'Experiments']) {
    await page.getByRole('radio', { name, exact: true }).check({ force: true });
    await page.waitForTimeout(1500);
    if (['Signal Lab', 'Model Evaluation', 'Experiments'].includes(name)) {
      await page.locator('.js-plotly-plot').first().waitFor({ state: 'visible', timeout: 30000 });
      await page.waitForTimeout(1200);
    }
    if (name === 'BCI Game') {
      const slider = page.getByRole('slider');
      await slider.focus();
      await slider.press('End');
      await page.getByRole('button', { name: '▶ Start / Resume', exact: true }).click();
      await page.waitForTimeout(2800);
    }
    const file = `reports/screenshots/${name.toLowerCase().replaceAll(' ', '_')}.png`;
    await page.screenshot({ path: file, fullPage: false });
    if (name === 'Signal Lab') {
      for (const [tab, slug] of [['DWT analysis', 'dwt'], ['Explicit filter bank', 'filterbank']]) {
        await page.getByRole('tab', { name: tab, exact: true }).click();
        await page.waitForTimeout(1800);
        await page.screenshot({ path: `reports/screenshots/signal_${slug}.png`, fullPage: true });
      }
    }
    const exceptions = await page.locator('[data-testid="stException"]').allTextContents();
    checks.push({ page: name, screenshot: file, exceptions });
    if (exceptions.length) throw new Error(`${name}: ${exceptions.join('; ')}`);
    if (name === 'BCI Game') await page.getByRole('button', { name: '■ Stop', exact: true }).click();
    console.log(`Browser passed: ${name}`);
  }
  await writeFile('reports/browser_check.json', JSON.stringify({ passed: errors.length === 0, errors, checks }, null, 2));
  if (errors.length) throw new Error(errors.join('; '));
} finally { await browser.close(); }
