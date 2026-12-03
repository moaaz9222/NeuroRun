import {createRequire} from 'node:module';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const require=createRequire(import.meta.url);
const {chromium}=require(resolve(process.env.NEURORUN_NODE_MODULES,'playwright'));
const browser=await chromium.launch({channel:'msedge',headless:true});
try{
  const page=await browser.newPage({viewport:{width:1000,height:1200}});
  await page.goto(pathToFileURL(resolve('output/pdf/NeuroRun_From_Scratch_AR.html')).href);
  await page.evaluate(()=>document.fonts.ready);
  const problems=await page.evaluate(()=>{
    const problems=[];
    document.querySelectorAll('.page').forEach((section,i)=>{
      const bounds=section.getBoundingClientRect(),footer=section.querySelector('.footer').getBoundingClientRect();
      section.querySelectorAll('h1,h2,h3,p,table,img,.pipeline,.metrics').forEach(el=>{
        const rect=el.getBoundingClientRect();
        if(rect.bottom>footer.top-5||rect.left<bounds.left||rect.right>bounds.right){
          problems.push({page:i+1,element:el.tagName,text:el.textContent.slice(0,50),bottom:rect.bottom,footer:footer.top});
        }
        if(el.tagName==='IMG'&&(!el.complete||!el.naturalWidth))problems.push({page:i+1,missingImage:el.src});
      });
    });
    return problems;
  });
  if(problems.length)throw new Error('PDF layout problems: '+JSON.stringify(problems));
  await page.pdf({path:resolve('output/pdf/NeuroRun_From_Scratch_AR.pdf'),format:'A4',
    printBackground:true,preferCSSPageSize:true,displayHeaderFooter:false,
    margin:{top:'0',right:'0',bottom:'0',left:'0'}});
  console.log('Three-page Arabic PDF exported; all images loaded and page content fits.');
}finally{await browser.close();}
