import {createRequire} from 'node:module';
import {resolve} from 'node:path';
import {mkdir,writeFile} from 'node:fs/promises';
const require=createRequire(import.meta.url);
const {chromium}=require(resolve(process.env.NEURORUN_NODE_MODULES,'playwright'));
const browser=await chromium.launch({channel:'msedge',headless:true});
const out=resolve('reports/fusion/screenshots');await mkdir(out,{recursive:true});
const context=await browser.newContext({viewport:{width:1536,height:1100},deviceScaleFactor:1,
  recordVideo:{dir:resolve('reports/fusion/video'),size:{width:1536,height:1100}}});
const page=await context.newPage(),errors=[];
page.setDefaultTimeout(90000);
page.on('pageerror',e=>errors.push(e.message));
await page.goto('http://127.0.0.1:8501');
await page.waitForFunction(()=>document.querySelector('#start') && !document.querySelector('#start').disabled);
if(await page.inputValue('#source')!=='bnci_fusion')throw new Error('Locally trained source is not the default');
if(!(await page.textContent('#model-note')).includes('random weights'))throw new Error('Training provenance missing');
await page.screenshot({path:resolve(out,'trained-model-ready.png'),fullPage:true});
await page.selectOption('#speed','8');await page.click('#start');
await page.waitForFunction(()=>window.neuroRunPerformance().latest?.probabilities?.length===4);
await page.waitForTimeout(18000);
const performance=await page.evaluate(()=>window.neuroRunPerformance());
await page.screenshot({path:resolve(out,'trained-model-playground.png'),fullPage:true});
await page.locator('#game').screenshot({path:resolve(out,'trained-model-canvas.png')});
await page.click('#pause');await page.waitForFunction(()=>window.neuroRunPerformance().state==='paused');
const paused=await page.evaluate(()=>window.neuroRunPerformance());
await page.waitForTimeout(600);
const pausedAfter=await page.evaluate(()=>window.neuroRunPerformance());
if(paused.gameElapsed!==pausedAfter.gameElapsed)throw new Error('Pause did not freeze the game');
await page.click('[data-page="lab"]');
await page.waitForFunction(()=>document.querySelector('#wave-chart').classList.contains('js-plotly-plot'));
await page.screenshot({path:resolve(out,'signal-studio.png'),fullPage:true});
await page.click('[data-page="results"]');
await page.waitForFunction(()=>document.querySelectorAll('.result-section').length===4);
const resultsText=await page.textContent('#page-results');
if(!resultsText.includes('NeuroWaveFusion')||!resultsText.includes('Branch comparison'))throw new Error('Measured fusion results missing');
await page.waitForTimeout(500);
await page.screenshot({path:resolve(out,'trained-model-results.png'),fullPage:true});
await page.locator('.result-section').first().screenshot({path:resolve(out,'fusion-results-detail.png')});
await page.click('[data-page="about"]');
await page.screenshot({path:resolve(out,'how-it-was-trained.png'),fullPage:true});
await page.click('[data-page="play"]');await page.click('#stop');
await page.waitForFunction(()=>window.neuroRunPerformance().state==='stopped');
await page.click('#reset');await page.waitForFunction(()=>window.neuroRunPerformance().state==='ready');
await page.click('[data-mode="manual"]');
await page.waitForFunction(()=>!document.querySelector('#start').disabled);await page.click('#start');
await page.waitForFunction(()=>window.neuroRunPerformance().state==='running');
await page.keyboard.press('ArrowRight');await page.waitForFunction(()=>window.neuroRunPerformance().gameLane===1);
await page.keyboard.press('ArrowLeft');await page.waitForFunction(()=>window.neuroRunPerformance().gameLane===0);
await page.keyboard.press('ArrowUp');await page.waitForFunction(()=>window.neuroRunPerformance().gameAction==='jump');
await page.keyboard.press('ArrowDown');await page.waitForFunction(()=>window.neuroRunPerformance().gameAction==='duck');
await page.click('#pause');
await page.click('[data-mode="bci"]');await page.waitForFunction(()=>!document.querySelector('#start').disabled);
for(const source of ['physionet','bnci','bnci4']){
  await page.selectOption('#source',source);await page.click('#load');
  await page.waitForFunction(s=>window.neuroRunPerformance().source===s,source);
  await page.click('#start');
  await page.waitForFunction(n=>window.neuroRunPerformance().latest?.probabilities?.length===n,source==='bnci4'?4:2);
  await page.click('#stop');
}
await page.selectOption('#source','bnci_fusion');await page.click('#load');
await page.waitForFunction(()=>window.neuroRunPerformance().source==='bnci_fusion');
await page.setViewportSize({width:430,height:932});
await page.screenshot({path:resolve(out,'mobile.png'),fullPage:true});
const horizontalOverflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
const result={errors,performance,measured_fps:1000/performance.meanFrameMs,
  pausedClockStable:paused.gameElapsed===pausedAfter.gameElapsed,
  trainedModelFourProbabilitiesObserved:true,observedEEGActionCounts:performance.actionCounts,
  manualFourActionsTested:true,allThreePriorSourcesTested:true,
  measuredFusionAndBranchResultsDisplayed:true,horizontalOverflow};
await writeFile(resolve('reports/fusion/browser_check.json'),JSON.stringify(result,null,2));
const video=page.video();await context.close();await video.saveAs(resolve('reports/fusion/DEMO_RECORDING.webm'));
await browser.close();console.log(JSON.stringify(result,null,2));
if(errors.length||horizontalOverflow)process.exitCode=1;
