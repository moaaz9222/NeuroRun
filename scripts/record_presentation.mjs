import {createRequire} from 'node:module';
import {resolve} from 'node:path';
import {mkdir} from 'node:fs/promises';
const require=createRequire(import.meta.url);
const {chromium}=require(resolve(process.env.NEURORUN_NODE_MODULES,'playwright'));
const browser=await chromium.launch({channel:'msedge',headless:true});
await mkdir(resolve('reports/v3/presentation-video'),{recursive:true});
const context=await browser.newContext({viewport:{width:1536,height:1100},
  recordVideo:{dir:resolve('reports/v3/presentation-video'),size:{width:1536,height:1100}}});
const page=await context.newPage();page.setDefaultTimeout(90000);
await page.goto('http://127.0.0.1:8501');
await page.waitForFunction(()=>document.querySelector('#start') && !document.querySelector('#start').disabled);
await page.selectOption('#speed','8');await page.click('#start');
await page.waitForFunction(()=>Object.values(window.neuroRunPerformance().actionCounts||{}).length===4 &&
  Object.values(window.neuroRunPerformance().actionCounts).every(n=>n>0));
await page.locator('.canvas-wrap').screenshot({path:resolve('reports/v3/screenshots/four-action-canvas.png')});
await page.screenshot({path:resolve('reports/v3/screenshots/presentation-playground.png'),fullPage:true});
await page.click('#pause');
await page.click('[data-page="lab"]');await page.waitForTimeout(6500);
await page.click('[data-page="results"]');await page.waitForTimeout(8500);
await page.click('[data-page="about"]');await page.waitForTimeout(6500);
await page.click('[data-page="play"]');await page.click('[data-mode="manual"]');
await page.waitForFunction(()=>!document.querySelector('#start').disabled);await page.click('#start');
for(const key of ['ArrowRight','ArrowLeft','ArrowUp','ArrowDown']){
  await page.keyboard.press(key);await page.waitForTimeout(1800);
}
await page.click('#pause');
const video=page.video();await context.close();
await video.saveAs(resolve('reports/v3/DEMO_RECORDING.webm'));
await browser.close();console.log('Presentation recording and canvas screenshot saved');
