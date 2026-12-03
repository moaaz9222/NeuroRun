// Chromium shapes Arabic text and exports the locally generated report.
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const require = createRequire(import.meta.url);
const { chromium } = process.env.NEURORUN_NODE_MODULES
  ? require(resolve(process.env.NEURORUN_NODE_MODULES, 'playwright')) : require('playwright');
const browser = await chromium.launch({ channel: 'msedge', headless: true });
try {
  const page = await browser.newPage();
  const input=process.argv[2] || 'reports/ACADEMIC_REPORT_AR.html';
  const output=process.argv[3] || 'reports/ACADEMIC_REPORT_AR.pdf';
  await page.goto(pathToFileURL(resolve(input)).href);
  await page.evaluate(() => document.fonts.ready);
  await page.pdf({ path: resolve(output), format: 'A4',
    printBackground: true, preferCSSPageSize: true,
    displayHeaderFooter: process.argv[4] !== '--no-footer', headerTemplate: '<div></div>',
    footerTemplate: '<div style="font-size:9px;width:100%;text-align:center;color:#587180">NeuroRun · <span class="pageNumber"></span> / <span class="totalPages"></span></div>',
    margin: { top: '0', right: '0', bottom: '0', left: '0' } });
  console.log('Arabic PDF exported with Chromium: '+output);
} finally { await browser.close(); }
