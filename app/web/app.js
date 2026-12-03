/* The server owns decisions and game state. Canvas owns only presentation. */
'use strict';
const $ = id => document.getElementById(id);
const client = crypto.randomUUID();
let catalog, config, state, receivedAt = 0, configured = false, generation = 0;
let mode = 'bci', page = 'play', decisionKey = '', frameHistory = [], previousFrame = 0;
let playerLane = 0, lastSession = '', toastTimer, lastDOM = 0, labBusy = false;
let evaluations = [];
const palette = ['#9679de', '#56b9b0', '#e5aa73'];
const charts = new Set();
const actionNames = {left:'← LEFT',right:'RIGHT →',jump:'↑ JUMP',duck:'↓ DUCK'};

function toast(message) {
  $('toast').textContent = message;
  $('toast').classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('visible'), 4500);
}

async function api(path, body) {
  const result = await fetch('/api/' + path, body ? {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
  } : {});
  if (!result.ok) {
    const error = await result.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : 'Request failed');
  }
  return result.json();
}

function seconds(value) {
  value = Math.max(0, Math.floor(value || 0));
  return `${String(Math.floor(value/60)).padStart(2,'0')}:${String(value%60).padStart(2,'0')}`;
}
const percentage = n => n == null ? '—' : `${(n*100).toFixed(1)}%`;
function escapeHTML(text) {
  return String(text).replace(/[&<>"']/g,c => ({'&':'&amp;','<':'&lt;','>':'&gt;',
    '"':'&quot;',"'":'&#39;'}[c]));
}

function updateSelectors() {
  const source = catalog.sources.find(item => item.id === $('source').value);
  if (!source) return;
  const current = Number($('subject').value) || 1;
  const isBnci = source.id.startsWith('bnci');
  $('subject').innerHTML = source.subjects.map(s =>
    `<option value="${s}">${isBnci ? 'A' : 'S'}${String(s).padStart(3,'0')}</option>`).join('');
  if (source.subjects.includes(current)) $('subject').value = current;
  $('session-label').hidden = !isBnci;
  $('run').innerHTML = (isBnci ? [1,2,3,4,5,6] : [4,8,12]).map(r =>
    `<option value="${r}">Run ${String(r).padStart(2,'0')}</option>`).join('');
  if (source.id === 'physionet') $('run').value = '12';
}

async function loadSession() {
  generation++;
  configured = false;
  state = null;
  $('load').disabled = true;
  $('load').textContent = 'Loading…';
  $('start').disabled = true;
  $('model-name').textContent = $('source').value === 'bnci4' && mode === 'bci' ?
    'Preparing ATCNet…' : 'Loading session…';
  $('model-note').textContent = 'Loading local model and recording. First load takes a moment.';
  try {
    config = await api('configure', {client, mode, source:$('source').value,
      subject:Number($('subject').value), run:Number($('run').value), session:$('session').value});
    configured = true;
    document.body.classList.toggle('four-actions', config.n_classes === 4);
    $('start').disabled = false;
    $('reset').disabled = false;
    decisionKey = '';
    $('game-mode').textContent = mode === 'manual' ? 'MANUAL CONTROL' : 'EEG REPLAY';
    $('sampling').textContent = config.fs ? `${config.fs} Hz` : 'No EEG';
    $('channels').textContent = config.channels?.length ?? '—';
    $('threshold').textContent = percentage(config.threshold);
    $('model-name').textContent = config.candidate ?
      `${config.candidate.kind.replaceAll('_',' ')} + ${config.candidate.classifier.toUpperCase()}` : 'Keyboard control';
    $('model-badge').textContent = mode === 'manual' ? 'MANUAL' : config.n_classes === 4 ? 'DEEP AI' : 'SPATIAL';
    $('model-note').textContent = config.source === 'bnci4' ?
      'Official ATCNet checkpoint · 4 imagery classes · T-only normalization.' : config.source === 'bnci_fusion' ?
      'NeuroWaveFusion · trained here from random weights · temporal + Wavelet.' : config.source === 'bnci_neurocross' ?
      'NeuroRun-MI · trained here from random weights · four-action recorded EEG.' : mode === 'bci' ?
      `Participant ${config.subject} · ${config.channels.length} EEG channels · frozen development threshold.` :
      'A / D: lanes · W / ↑: jump · S / ↓: duck · P: pause.';
    $('action-guide').hidden = config.n_classes !== 4;
    $('session').options[0].textContent = ['bnci4','bnci_fusion','bnci_neurocross'].includes(config.source) ? 'E · Benchmark replay' : 'E · Held-out recording';
    $('latency').textContent = '—';
    toast(mode === 'manual' ? 'Keyboard control is ready.' : 'Recording loaded. Ready to start.');
  } catch (error) {
    toast(error.message);
  } finally {
    $('load').disabled = false;
    $('load').innerHTML = 'Load session <span>↗</span>';
  }
}

async function command(action) {
  if (!configured) return;
  try {
    await api('command', {client, action, speed:mode==='bci' ? Number($('speed').value) : 1});
  } catch (error) { toast(error.message); }
}

async function poll() {
  const began = performance.now();
  const currentGeneration = generation;
  if (configured) {
    try {
      const snapshot = await api('state?client=' + client);
      if (currentGeneration === generation) {
        if (snapshot.session_id !== lastSession) {
          playerLane = snapshot.game.lane;
          lastSession = snapshot.session_id;
          decisionKey = '';
        }
        state = snapshot;
        receivedAt = performance.now();
        $('connection').innerHTML = '<span class="dot green"></span> Local engine connected';
      }
    } catch (error) {
      $('connection').innerHTML = '<span class="dot"></span> Connection interrupted';
      if (state) state = {...state, state:'disconnected', game:{...state.game, running:false}};
    }
  }
  setTimeout(poll, Math.max(0, 50 - (performance.now()-began)));
}

function updateDOM(now) {
  if (now - lastDOM < 100) return;
  lastDOM = now;
  const current = state?.state || 'ready';
  $('start').disabled = !configured || !['ready','paused'].includes(current);
  $('start').querySelector('span').textContent = current === 'paused' ? 'Resume replay' :
    mode === 'manual' ? 'Start game' : 'Start replay';
  $('pause').disabled = current !== 'running';
  $('stop').disabled = !['running','paused'].includes(current);
  $('clock').textContent = seconds(state?.seconds);
  $('duration').textContent = mode === 'manual' ? '∞' : seconds(state?.duration);
  $('progress').style.width = (state?.duration ? Math.min(100,state.seconds/state.duration*100) : 0) + '%';
  $('state-text').textContent = current === 'ready' ? 'Ready to replay' : current;
  $('score').textContent = String(state?.game.score || 0).padStart(2,'0');
  $('collisions').textContent = String(state?.game.collisions || 0).padStart(2,'0');
  $('signal-state').textContent = mode === 'manual' ? 'MANUAL' : current === 'running' ? 'LIVE' : current.toUpperCase();
  $('signal-state').classList.toggle('live', current === 'running' && mode === 'bci');
  $('game-overlay').hidden = current === 'running';
  const overlayTexts = {
    ready:['Ready when you are.',configured ? 'Press start and follow the signal.' : 'Load a recording, then start your replay.'],
    paused:['Take a breath.','Your replay is paused. Resume whenever you’re ready.'],
    stopped:['Session stopped.','Reset to replay from the beginning.'],
    finished:['Recording complete.','Your decision stream is saved. Reset to play again.'],
    game_over:['Run complete.','Reset for another run.'],
    disconnected:['Connection interrupted.','Check that the local NeuroRun server is running.']
  };
  const texts = overlayTexts[current] || overlayTexts.ready;
  $('game-overlay').querySelector('h2').textContent = texts[0];
  $('overlay-description').textContent = texts[1];
  const latest = state?.latest;
  const probabilities = latest?.probabilities;
  $('p-left').textContent = probabilities ? `${Math.round(probabilities[0]*100)}%` : '—';
  $('p-right').textContent = probabilities ? `${Math.round(probabilities[1]*100)}%` : '—';
  $('left-bar').style.width = (probabilities?.[0] || 0)*100 + '%';
  $('right-bar').style.width = (probabilities?.[1] || 0)*100 + '%';
  for(const [index,name] of [[2,'jump'],[3,'duck']]) {
    $('p-'+name).textContent = probabilities?.[index] != null ? `${Math.round(probabilities[index]*100)}%` : '—';
    $(name+'-bar').style.width = (probabilities?.[index] || 0)*100 + '%';
  }
  $('current-action').textContent = current !== 'running' ? current.toUpperCase() : state?.game.action === 'jump' ? '↑ JUMP' :
    state?.game.action === 'duck' ? '↓ DUCK' : 'RUNNING';
  $('current-action').className = 'current-action '+(state?.game.action || 'run');
  const status = latest?.status || 'waiting';
  $('decision').className = 'decision ' + (['accepted','uncertain'].includes(status) ? status : '');
  $('decision').textContent = status === 'accepted' ?
    `Command accepted · ${actionNames[latest.action] || (latest.target_lane === 0 ? '← LEFT' : 'RIGHT →')}` :
    status === 'uncertain' ? 'Low confidence · holding current lane' :
    latest?.quality === 'invalid' ? 'Signal quality gate · holding current lane' :
    mode === 'manual' ? 'Keyboard · A / D / W / S' : 'Waiting for a complete EEG window';
  if (latest?.feature_inference_command_ms != null)
    $('latency').textContent = latest.feature_inference_command_ms.toFixed(1) + ' ms';
  const key = state ? state.session_id + ':' + (state.trace.at(-1)?.trial_id || '') : '';
  if (key !== decisionKey) {
    decisionKey = key;
    const rows = state?.trace || [];
    $('decision-count').textContent = rows.length ? `${rows.length === 12 ? 'Latest 12' : rows.length} decisions` : 'No decisions yet';
    $('decision-stream').innerHTML = rows.length ? rows.slice(-6).reverse().map(row => {
      const lane = row.target_lane ?? row.predicted_class;
      const action = row.action || (lane === 0 ? 'left' : lane === 1 ? 'right' : lane === 2 ? 'jump' : 'duck');
      return `<div class="decision-chip ${row.status === 'accepted' ? 'accepted' : ''}"><b>${row.status === 'accepted' ? actionNames[action] : '· HOLD'}</b><time>${seconds(row.recorded_seconds)}</time><span>${row.probabilities ? Math.round(Math.max(...row.probabilities)*100)+'%' : mode === 'manual' ? 'KEY' : 'QC'}</span></div>`;
    }).join('') : '<div class="empty-activity">The next complete EEG window will appear here.</div>';
  }
}

// Responsive logical canvas sizes; capped DPR avoids rendering four times too many pixels.
function resizeCanvas(canvas) {
  const rect = canvas.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1,2);
  const width = Math.max(1,Math.round(rect.width*dpr)), height = Math.max(1,Math.round(rect.height*dpr));
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  return {ctx:canvas.getContext('2d'),w:rect.width,h:rect.height,dpr};
}
let gameSize, signalSize;
const resizeObserver = new ResizeObserver(() => {
  gameSize = resizeCanvas($('game'));
  signalSize = resizeCanvas($('signal'));
});
resizeObserver.observe($('game')); resizeObserver.observe($('signal'));

function polygon(ctx,points,fill,stroke) {
  ctx.beginPath(); ctx.moveTo(...points[0]);
  points.slice(1).forEach(p => ctx.lineTo(...p)); ctx.closePath();
  if(fill){ctx.fillStyle=fill;ctx.fill();}
  if(stroke){ctx.strokeStyle=stroke;ctx.stroke();}
}

function drawGame(dt, now) {
  if (!gameSize || !gameSize.w) return;
  const {ctx:c,w,h,dpr}=gameSize;
  c.setTransform(dpr,0,0,dpr,0,0);
  const g = state?.game;
  const active = state?.state === 'running' && g?.running;
  const ahead = active ? Math.min(.12,(now-receivedAt)/1000) : 0;
  const elapsed = (g?.elapsed || 0) + ahead;
  const sky = c.createLinearGradient(0,0,0,h);
  sky.addColorStop(0,'#18102c');sky.addColorStop(.47,'#26123e');sky.addColorStop(1,'#16132c');
  c.fillStyle=sky;c.fillRect(0,0,w,h);
  const horizon = h*.35, bottom = h*.92, center=w/2;
  const haze=c.createRadialGradient(center,horizon,0,center,horizon,w*.55);
  haze.addColorStop(0,'#9253cf35');haze.addColorStop(.5,'#7136970b');haze.addColorStop(1,'#71369700');
  c.fillStyle=haze;c.fillRect(0,0,w,h);
  // Deterministic stars and distant buildings are decorative, independent of all labels.
  for(let i=0;i<55;i++){
    const sx=((i*127.3+37)%997)/997*w, sy=((i*59.9+11)%557)/557*horizon*.86;
    c.fillStyle=`rgba(218,194,255,${.08+(i%4)*.08})`;c.fillRect(sx,sy,i%11===0?2:1,1);
  }
  c.fillStyle='#1d1534';
  for(let i=0;i<22;i++){
    const bx=i*w/21, bh=12+((i*17)%43);
    c.fillRect(bx,horizon-bh,w/26,bh);
    if(i%3===0){c.fillStyle='#b377dd13';c.fillRect(bx+5,horizon-bh+10,2,2);c.fillStyle='#1d1534';}
  }
  const moonX=w*.75,moonY=h*.14;
  const glow=c.createRadialGradient(moonX,moonY,2,moonX,moonY,40);
  glow.addColorStop(0,'#bb8bf126');glow.addColorStop(1,'#bb8bf100');c.fillStyle=glow;
  c.beginPath();c.arc(moonX,moonY,40,0,Math.PI*2);c.fill();
  c.strokeStyle='#b895e142';c.lineWidth=.8;c.beginPath();c.arc(moonX,moonY,14,Math.PI*.23,Math.PI*1.85);c.stroke();
  const roadTop=w*.105,roadBottom=w*.78;
  polygon(c,[[center-roadTop/2,horizon],[center+roadTop/2,horizon],
    [center+roadBottom/2,bottom+38],[center-roadBottom/2,bottom+38]],'#16142a');
  function project(p,lane){
    const t=Math.pow(Math.max(0,p),1.7),half=(roadTop/2)+(roadBottom/2-roadTop/2)*t;
    return {x:center+(lane===0?-.48:.48)*half,y:horizon+(bottom-horizon)*t,half,t};
  }
  c.lineWidth=1;
  const edge=c.createLinearGradient(0,horizon,0,bottom);edge.addColorStop(0,'#68439230');edge.addColorStop(1,'#9472f5bb');
  c.strokeStyle=edge;
  for(const sign of [-1,1]){c.beginPath();c.moveTo(center+sign*roadTop/2,horizon);
    c.lineTo(center+sign*roadBottom/2,bottom+38);c.stroke();}
  c.strokeStyle='#8766cd3e';
  for(let i=0;i<18;i++){
    const p=(i/18+(elapsed*.027)% (1/18))%1;
    const pos=project(p,0);c.globalAlpha=.15+.5*pos.t;
    c.beginPath();c.moveTo(center-pos.half,pos.y);c.lineTo(center+pos.half,pos.y);c.stroke();
  }
  c.globalAlpha=1;
  for(let i=0;i<13;i++){
    const p=(i/13+(elapsed*.08)% (1/13))%1,p2=Math.min(1,p+.023);
    const a=project(p,0),b=project(p2,0);
    c.strokeStyle=`rgba(167,127,238,${.05+a.t*.35})`;c.lineWidth=1+a.t*1.5;
    c.beginPath();c.moveTo(center,a.y);c.lineTo(center,b.y);c.stroke();
  }
  const obstacles=(g?.obstacles||[]).map(o=>({...o,progress:Math.min(1,o.progress+ahead/(state.obstacle_travel_seconds||8))}));
  obstacles.sort((a,b)=>a.progress-b.progress).forEach(o=>{
    const q=project(o.progress,o.lane),size=8+q.t*34,depth=size*.28;
    if(o.kind==='beam'){
      c.strokeStyle='#64e8d2';c.lineWidth=3+q.t*5;c.shadowColor='#64e8d2';c.shadowBlur=12*q.t;
      c.beginPath();c.moveTo(q.x-size*.75,q.y-size*1.8);c.lineTo(q.x+size*.75,q.y-size*1.8);c.stroke();
      c.shadowBlur=0;c.strokeStyle='#39766d';c.lineWidth=2;
      for(const sign of [-1,1]){c.beginPath();c.moveTo(q.x+sign*size*.75,q.y);c.lineTo(q.x+sign*size*.75,q.y-size*1.8);c.stroke();}
      return;
    }
    if(o.kind==='hurdle'){
      c.shadowColor='#ffb85e';c.shadowBlur=10*q.t;
      polygon(c,[[q.x-size*.7,q.y],[q.x-size*.5,q.y-size*.6],[q.x+size*.5,q.y-size*.6],[q.x+size*.7,q.y]],'#87452d','#ffb85e');
      c.shadowBlur=0;return;
    }
    c.shadowColor='#f078b8';c.shadowBlur=10*q.t;
    polygon(c,[[q.x-size/2,q.y-size],[q.x+size/2,q.y-size],[q.x+size/2,q.y],[q.x-size/2,q.y]],'#472144','#df71b6aa');
    polygon(c,[[q.x-size/2,q.y-size],[q.x-size/2+depth,q.y-size-depth],
      [q.x+size/2+depth,q.y-size-depth],[q.x+size/2,q.y-size]],'#60315c','#df71b670');
    polygon(c,[[q.x+size/2,q.y-size],[q.x+size/2+depth,q.y-size-depth],
      [q.x+size/2+depth,q.y-depth],[q.x+size/2,q.y]],'#331a36','#df71b650');
    c.shadowBlur=0;c.strokeStyle='#f099ce70';c.lineWidth=1;
    c.beginPath();c.moveTo(q.x-size*.23,q.y-size*.7);c.lineTo(q.x+size*.23,q.y-size*.3);c.stroke();
  });
  const target=g?.lane||0;
  playerLane += (target-playerLane)*(1-Math.exp(-dt*15));
  const pos=project(.98,0),x=center+(playerLane-.5)*pos.half*.96,y=pos.y-14;
  const shadow=c.createRadialGradient(x,y+19,0,x,y+19,42);
  shadow.addColorStop(0,'#a287ff40');shadow.addColorStop(1,'#a287ff00');c.fillStyle=shadow;
  c.save();c.translate(x,y+19);c.scale(1,.28);c.beginPath();c.arc(0,0,42,0,Math.PI*2);c.fill();c.restore();
  const tilt=(target-playerLane)*-.17;
  const remaining = Math.max(0,(g?.action_remaining||0)-ahead);
  const phase = 1-remaining/(g?.action_duration||2);
  const lift = g?.action==='jump' && remaining>0 ? Math.sin(phase*Math.PI)*75 : 0;
  const crouch = g?.action==='duck' && remaining>0 ? .48 : 1;
  c.save();c.translate(x,y-lift+(1-crouch)*22);c.scale(1,crouch);c.rotate(tilt);c.shadowColor='#a08bff';c.shadowBlur=16;
  // A floating geometric runner with a visible visor and subtle lane-change banking.
  polygon(c,[[-20,-20],[-12,-30],[12,-30],[20,-20],[18,13],[10,22],[-10,22],[-18,13]],'#a290e7','#d4c5ff');
  c.shadowBlur=0;c.fillStyle='#32244f';c.beginPath();c.roundRect(-13,-13,26,14,5);c.fill();
  c.fillStyle='#d7d1ff';c.fillRect(-8,-9,4,4);c.fillRect(4,-9,4,4);
  c.strokeStyle='#e3d9ff90';c.beginPath();c.moveTo(-7,11);c.lineTo(7,11);c.stroke();
  c.fillStyle='#e4caffaa';c.fillRect(-27,-3,6,14);c.fillRect(21,-3,6,14);c.restore();
  if(g?.flash>0){c.fillStyle=`rgba(241,102,141,${g.flash*.15})`;c.fillRect(0,0,w,h);}
  // Fade road at the bottom so labels remain quiet and readable.
  const fade=c.createLinearGradient(0,h*.91,0,h);fade.addColorStop(0,'#17132900');fade.addColorStop(1,'#171329');
  c.fillStyle=fade;c.fillRect(0,h*.91,w,h*.09);
}

function drawSignal() {
  if(!signalSize?.w) return;
  const {ctx:c,w,h,dpr}=signalSize;c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);
  c.strokeStyle='#f1eef6';c.lineWidth=.6;
  for(let i=1;i<4;i++){c.beginPath();c.moveTo(0,i*h/4);c.lineTo(w,i*h/4);c.stroke();}
  const signals=state?.signal || [];
  if(mode==='manual' || !signals[0]?.length){
    c.fillStyle='#c5bfd0';c.font='9px Segoe UI';c.textAlign='center';
    c.fillText(mode==='manual'?'Manual mode · no EEG signal':'Waiting for recorded samples',w/2,h/2+3);return;
  }
  const max=Math.max(10,...signals.flat().map(Math.abs));
  signals.forEach((signal,index)=>{
    c.strokeStyle=palette[index];c.lineWidth=1;c.beginPath();
    signal.forEach((v,i)=>{const x=i/(signal.length-1)*w,y=h*(index+.5)/3-v/max*(h/7);
      if(i===0)c.moveTo(x,y);else c.lineTo(x,y);});c.stroke();
  });
}

function animate(now) {
  const dt=previousFrame ? Math.min(.05,(now-previousFrame)/1000) : 1/60;
  if(previousFrame && document.visibilityState==='visible'){
    frameHistory.push(now-previousFrame);if(frameHistory.length>240)frameHistory.shift();
  }
  previousFrame=now;
  if(page==='play'){drawGame(dt,now);drawSignal();updateDOM(now);}
  if(frameHistory.length>30 && Math.floor(now/1000)!==Math.floor((now-dt*1000)/1000)){
    const fps=1000/(frameHistory.reduce((a,b)=>a+b,0)/frameHistory.length);
    $('fps').textContent=`${Math.round(fps)} FPS`;
  }
  requestAnimationFrame(animate);
}

const plotLayout = {font:{family:'Segoe UI',size:10,color:'#9b91ac'},
  paper_bgcolor:'transparent',plot_bgcolor:'transparent',margin:{l:42,r:15,t:14,b:34},
  xaxis:{gridcolor:'#f0edf5',zeroline:false},yaxis:{gridcolor:'#f0edf5',zeroline:false},
  showlegend:false,hoverlabel:{font:{family:'Segoe UI'}},dragmode:false};
function plot(id,data,extra={}) {
  const layout={...plotLayout,...extra};
  Plotly.react(id,data,layout,{displayModeBar:false,responsive:true});charts.add(id);
}

async function refreshLab() {
  if(!configured || mode==='manual' || labBusy) return;
  labBusy=true;$('refresh-lab').disabled=true;
  try {
    const data=await api('lab?client='+client);
    $('lab-empty').hidden=data.ready;$('lab-content').hidden=!data.ready;
    if(!data.ready)return;
    const traces=[];
    data.channels.forEach((channel,i)=>{
      traces.push({x:data.time,y:data.raw[i],type:'scatter',mode:'lines',name:channel+' raw',
        line:{color:palette[i],width:.6},opacity:.3});
      traces.push({x:data.time,y:data.filtered[i],type:'scatter',mode:'lines',name:channel+' filtered',
        line:{color:palette[i],width:1.2}});
    });
    plot('wave-chart',traces,{xaxis:{...plotLayout.xaxis,title:{text:'Past-window time (s)'}},
      yaxis:{...plotLayout.yaxis,title:{text:'µV'}}});
    plot('psd-chart',data.channels.map((ch,i)=>({x:data.frequencies,y:data.psd[i],type:'scatter',
      name:ch,mode:'lines',line:{color:palette[i],width:1.5}})),
      {xaxis:{...plotLayout.xaxis,range:[0,50],title:{text:'Frequency (Hz)'}},
       yaxis:{...plotLayout.yaxis,title:{text:'dB µV²/Hz'}}});
    const energy=data.wavelet.energies[0],sum=energy.reduce((a,b)=>a+b,0);
    plot('dwt-chart',[{x:['A4','D4','D3','D2','D1'],y:energy.map(e=>e/sum*100),type:'bar',
      marker:{color:['#dad0f3','#a892dd','#8d78d2','#715cc3','#5644a9']},width:.48}],
      {yaxis:{...plotLayout.yaxis,title:{text:'Relative energy (%)'}}});
    $('reconstruction').textContent='C3 · reconstruction relative error: '+
      data.wavelet.relative_reconstruction_error.toExponential(2);
    plot('bank-chart',[{x:data.bands.map(b=>`${b[0]}–${b[1]}`),
      y:data.bank_energy.map(e=>e*1e12),type:'bar',marker:{color:'#a29bd9'},width:.5}],
      {xaxis:{...plotLayout.xaxis,title:{text:'Passband (Hz)'}},
       yaxis:{...plotLayout.yaxis,title:{text:'Mean variance (µV²)'}}});
  }catch(error){toast(error.message);}finally{labBusy=false;$('refresh-lab').disabled=false;}
}

async function refreshResults() {
  try {
    const response=await api('evaluation');evaluations=response.results;
    evaluations.forEach(report=>report.per_subject.sort((a,b)=>a.subject-b.subject));
    $('results-content').innerHTML=evaluations.length ? evaluations.map(report=>{
      if(report.n_classes===4) return fourResults(report);
      const source=report.source,independent=source==='bnci',ci=report.subject_bootstrap_95_ci;
      return `<div class="result-section"><div class="result-header"><h2>${independent?'BCI Competition IV · 2a':'PhysioNet · EEGMMIDB'}</h2><span class="result-status ${independent?'':'retrospective'}">${independent?'HELD-OUT SESSION E':'RETROSPECTIVE RUN 12'}</span></div><div class="metric-grid"><div class="card metric"><span>Mean balanced accuracy</span><b>${percentage(report.mean_balanced_accuracy)}</b><small>All eligible trials · equal participant weight</small></div><div class="card metric"><span>Median participant</span><b>${percentage(report.median_balanced_accuracy)}</b><small>Participant-level balanced accuracy</small></div><div class="card metric"><span>Participants</span><b>${report.participants}</b><small>Every participant included</small></div><div class="card metric"><span>Evaluation trials</span><b>${report.trials.toLocaleString()}</b><small>Left / right hand imagery only</small></div></div><div class="card chart-card"><div class="card-heading"><h3>Balanced accuracy by participant</h3><span class="subtle">Dashed line = 50% chance</span></div><div id="results-chart-${source}" class="result-chart"></div></div><div class="table-card card"><table><thead><tr><th>PARTICIPANT</th><th>MODEL</th><th>TEST BA</th><th>VALIDATION BA</th><th>TRIALS</th><th>COMMAND COVERAGE</th><th>ACCEPTED ACCURACY</th></tr></thead><tbody>${report.per_subject.map(row=>`<tr><td>${independent?'A':'S'}${String(row.subject).padStart(3,'0')}</td><td>${escapeHTML(row.candidate.kind.replaceAll('_',' '))} + ${row.candidate.classifier.toUpperCase()}</td><td>${percentage(row.balanced_accuracy)}<span class="score-bar"><i style="width:${row.balanced_accuracy*100}%"></i></span></td><td>${percentage(row.validation_ba)}</td><td>${row.trials}</td><td>${percentage(row.coverage)}</td><td>${percentage(row.accepted_accuracy)}</td></tr>`).join('')}</tbody></table></div><div class="result-footnote">Subject bootstrap 95% interval: ${percentage(ci[0])}–${percentage(ci[1])}. ${independent?'All nine models and confidence thresholds were frozen before session E evaluation. No test feedback retuning.':'The original test scores were already observed. This is a follow-up comparison, not a new independent test.'} Accepted accuracy excludes low-confidence windows; it is not the headline score.</div></div>`;
    }).join('') : '<div class="card empty-panel"><h2>Evaluation is still running</h2><p>Frozen test results will appear here when evaluation finishes.</p></div>';
    evaluations.forEach(report=>plot('results-chart-'+report.source,[{
      x:report.per_subject.map(r=>String(r.subject).padStart(3,'0')),
      y:report.per_subject.map(r=>r.balanced_accuracy*100),type:'bar',
      marker:{color:report.per_subject.map(r=>r.balanced_accuracy>=.7?'#9882d6':'#d5cce8')},
      hovertemplate:'Participant %{x}<br>BA %{y:.1f}%<extra></extra>'}],
      {yaxis:{...plotLayout.yaxis,range:[0,105],ticksuffix:'%'},
       xaxis:{...plotLayout.xaxis,type:'category',dtick:report.participants>20?5:1},
       shapes:[{type:'line',xref:'paper',x0:0,x1:1,y0:report.n_classes===4?25:50,y1:report.n_classes===4?25:50,
                line:{color:'#cbbddc',width:1,dash:'dash'}}]}));
  }catch(error){toast(error.message);}
}

function fourResults(report) {
  const cross = report.source === 'bnci_neurocross';
  const own = report.source === 'bnci_fusion' || cross;
  const title = cross ? 'NeuroRun-MI · trained from scratch' : own ? 'NeuroWaveFusion · trained from scratch' : 'ATCNet · Four-action decoding';
  const status = cross ? 'LOCAL TRAINING · RETROSPECTIVE E · SEED 42' : own ? 'LOCAL TRAINING · SESSION E EVALUATION' : 'PUBLISHED CHECKPOINT REPRODUCTION';
  const model = cross ? 'NeuroRun-MI · random initialization' : own ? 'Temporal + Wavelet · random initialization' : 'ATCNet · official checkpoint';
  const sourceModels = catalog?.sources.find(item => item.id === report.source)?.models || [];
  const thresholds = [...new Set(sourceModels.map(item => item.threshold).filter(Number.isFinite))];
  const thresholdNote = thresholds.length === 1 ? percentage(thresholds[0]) : thresholds.length > 1 ? 'participant-specific' : cross ? '25.0%' : '40.0%';
  const ablations = own && Object.keys(report.by_variant || {}).length > 1 ?
    `<div class="card chart-card"><h3>Branch comparison · same participants and protocol</h3><p>${Object.entries(report.by_variant).map(([name,r])=>`${escapeHTML(name)}: ${percentage(r.mean_balanced_accuracy)}`).join(' · ')}</p></div>` : '';
  return `<div class="result-section"><div class="result-header"><h2>${title}</h2><span class="result-status retrospective">${status}</span></div><div class="metric-grid"><div class="card metric"><span>Four-class balanced accuracy</span><b>${percentage(report.mean_balanced_accuracy)}</b><small>Chance = 25% · all trials included</small></div><div class="card metric"><span>Imagery classes</span><b>4</b><small>Left hand · right hand · feet · tongue</small></div><div class="card metric"><span>Participants</span><b>${report.participants}</b><small>${own?'Personal models trained in this project':'Official pretrained personal models'}</small></div><div class="card metric"><span>Evaluation trials</span><b>${report.trials.toLocaleString()}</b><small>All six session E runs per participant</small></div></div><div class="card chart-card"><div class="card-heading"><h3>Four-class accuracy by participant</h3><span class="subtle">Dashed line = 25% chance</span></div><div id="results-chart-${report.source}" class="result-chart"></div></div>${ablations}<div class="table-card card"><table><thead><tr><th>PARTICIPANT</th><th>MODEL</th><th>FOUR-CLASS BA</th><th>TRIALS</th><th>COMMAND COVERAGE</th><th>ACCEPTED ACCURACY</th></tr></thead><tbody>${report.per_subject.map(row=>`<tr><td>A${String(row.subject).padStart(2,'0')}</td><td>${model}</td><td>${percentage(row.balanced_accuracy)}</td><td>${row.trials}</td><td>${percentage(row.coverage)}</td><td>${percentage(row.accepted_accuracy)}</td></tr>`).join('')}</tbody></table></div><div class="result-footnote">${escapeHTML(report.evaluation_note)} Command threshold = ${thresholdNote}; accepted accuracy is separate from the headline score. ${own?'Normalization uses T only.': '<a href="https://github.com/Altaheri/EEG-ATCNet" target="_blank" rel="noopener">Original code and checkpoints ↗</a>'}</div></div>`;
}

function changePage(next) {
  page=next;
  document.querySelectorAll('.page').forEach(el=>el.classList.toggle('active',el.id==='page-'+page));
  document.querySelectorAll('.nav').forEach(el=>el.classList.toggle('active',el.dataset.page===page));
  $('breadcrumb').textContent={play:'Playground',lab:'Signal studio',results:'Model results',about:'How it works'}[page];
  if(page==='lab')refreshLab();if(page==='results')refreshResults();
  if(page==='play'){gameSize=resizeCanvas($('game'));signalSize=resizeCanvas($('signal'));}
  for(const id of charts){if($(id)?.offsetParent)Plotly.Plots.resize($(id));}
}

document.querySelectorAll('.nav').forEach(button=>button.addEventListener('click',()=>changePage(button.dataset.page)));
document.querySelectorAll('[data-mode]').forEach(button=>button.addEventListener('click',async()=>{
  if(mode===button.dataset.mode)return;mode=button.dataset.mode;
  document.body.classList.toggle('manual',mode==='manual');
  document.querySelectorAll('[data-mode]').forEach(el=>el.classList.toggle('selected',el.dataset.mode===mode));
  $('session-config').hidden=mode==='manual';$('manual-keys').hidden=mode!=='manual';
  $('speed').closest('label').hidden=mode==='manual';
  await loadSession();
}));
$('source').addEventListener('change',updateSelectors);
$('load').addEventListener('click',loadSession);
['start','pause','stop','reset','left','right','jump','duck'].forEach(action=>$(action).addEventListener('click',()=>command(action)));
$('speed').addEventListener('change',()=>command('heartbeat'));
$('refresh-lab').addEventListener('click',refreshLab);
$('refresh-results').addEventListener('click',refreshResults);
$('export').addEventListener('click',()=>{
  if(!configured){toast('Load a session first.');return;}
  const anchor=document.createElement('a');anchor.href='/api/export?client='+client;anchor.download='';anchor.click();
});
$('fullscreen').addEventListener('click',()=>{
  if(document.fullscreenElement)document.exitFullscreen();else document.querySelector('.game-shell').requestFullscreen();
});
document.addEventListener('keydown',event=>{
  if(mode!=='manual' || page!=='play' || event.repeat || ['INPUT','SELECT','TEXTAREA'].includes(event.target.tagName))return;
  const keys={ArrowLeft:'left',a:'left',A:'left',ArrowRight:'right',d:'right',D:'right',ArrowUp:'jump',w:'jump',W:'jump',ArrowDown:'duck',s:'duck',S:'duck',' ':'jump'};
  if(keys[event.key]){event.preventDefault();command(keys[event.key]);}
  else if(['p','P'].includes(event.key)){event.preventDefault();command(state?.state==='running'?'pause':'start');}
});
// Exposes measured frame intervals for browser verification, never synthetic FPS.
window.neuroRunPerformance=()=>({frames:frameHistory.length,
  meanFrameMs:frameHistory.length?frameHistory.reduce((a,b)=>a+b,0)/frameHistory.length:null,
  p95FrameMs:frameHistory.length?[...frameHistory].sort((a,b)=>a-b)[Math.floor(frameHistory.length*.95)]:null,
  gameElapsed:state?.game.elapsed,gameLane:state?.game.lane,recordedSeconds:state?.seconds,state:state?.state,
  source:config?.source,latest:state?.latest,session:state?.session_id,
  gameAction:state?.game.action,actionCounts:state?.game.action_counts});

async function init() {
  requestAnimationFrame(animate);
  try {
    catalog=await api('catalog');
    $('source').innerHTML=catalog.sources.map(s=>`<option value="${s.id}">${escapeHTML(s.label)}</option>`).join('');
    updateSelectors();
    await loadSession();
    poll();
  }catch(error){toast(error.message);$('connection').textContent='Engine unavailable';}
}
init();
