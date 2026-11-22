'use strict';
const el=id=>document.getElementById(id);
const node=(tag,value,className)=>{const item=document.createElement(tag);if(value!=null)item.textContent=value;if(className)item.className=className;return item;};
const WINDOWS={lung:[-1000,400],tissue:[-160,240],bone:[-500,1500]};
const state={content:null,index:0,caseIndex:0,window:'lung',point:null,meta:null,mask:null,nodule:null,answers:{},space:false,request:0,rects:{},pan:{},drag:null,scaleFeature:null};
let renderer=null,frame=0;

function report(error){if(error?.name==='AbortError')return;el('error').textContent=error.message||String(error);el('error').hidden=false;}
function run(action){Promise.resolve().then(action).catch(report);}
async function json(url,options){const response=await fetch(url,options);const data=await response.json();if(!response.ok)throw new Error(data.detail||`HTTP ${response.status}`);return data;}
async function buffer(url){const response=await fetch(url);if(!response.ok)throw new Error(`Image request failed (HTTP ${response.status})`);return response.arrayBuffer();}
async function binary(url){return new Float32Array(await buffer(url));}
// Where the material comes from and where answers go: the review server, or the offline bundle when offline.js sets window.REVIEW_SOURCE.
const serverSource={
  content:()=>json('/api/review/content'),
  async load(item,entry,scan){
    const query=new URLSearchParams({run:item.run_id,case:entry.case,feature:item.feature});
    const [windowMeta,ct,activity,mask,scanMeta]=await Promise.all([json(`/api/review/context/meta?${query}`),buffer(`/api/review/context/ct/${item.source}/${entry.case}`),binary(scan?`/api/review/context/scanmap?${query}`:`/api/review/context/activity?${query}`),buffer(`/api/review/context/mask/${item.source}/${entry.case}`),scan?json(`/api/review/context/scanmap/meta?${query}`):null]);
    return {windowMeta,ct,activity,mask,scanMeta};
  },
  locator:(item,entry)=>`/api/review/locator/${item.source}/${entry.case}`,
  save:record=>json('/api/review/answers',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(record)}),
  answers:async reviewer=>(await json(`/api/review/answers?${new URLSearchParams({reviewer})}`)).answers,
  address:index=>`/review?feature=${index+1}`,
  requested:()=>Number(new URLSearchParams(location.search).get('feature')),
};
const material=window.REVIEW_SOURCE||serverSource;
const RENDERER_MESSAGES={webgl:'This browser cannot display the 3D images (WebGL2 is unavailable). Please use a current Chrome, Edge, Firefox or Safari with graphics acceleration enabled.',lost:'The graphics connection was interrupted. Please reload the page.',length:'The image data do not match their stated size.',upload:'The images could not be passed to the graphics card. Please reload the page.'};
const current=()=>state.content.features[state.index];
const caseOf=()=>current().cases[state.caseIndex];
// A feature stays blind (no name, description or diagnoses) until the reviewer has saved what they see.
const revealed=item=>Boolean(state.answers[item.key]?.blind);
const caseText=(item,entry,number)=>`${entry.group==='high'?'Case':'Weak'} ${number}${revealed(item)?` · ${entry.diagnosis}`:''} · ${entry.diameter_mm} mm`;

function featureList(){
  const list=node('ol');
  state.content.features.forEach((item,index)=>{
    const button=node('button');button.setAttribute('aria-current',String(index===state.index));
    const saved=state.answers[item.key],status=saved?.matches||saved?.relevant?'✓ saved':saved?.blind?'step 1 saved':'';
    const label=node('span');label.append(node('span',revealed(item)?item.name:`Feature ${index+1}`),node('span',state.content.groups[item.group],'where'));
    button.append(node('span',String(index+1),'number'),label,node('span',status,'done'));
    button.onclick=()=>selectFeature(index);const entry=node('li');entry.append(button);list.append(entry);
  });
  el('feature-list').replaceChildren(node('h3','In order of priority'),list);
}
// The page shows the features in the priority order of the material; its features array keeps the original order, which other analyses index.
function prioritised(content){
  const byKey=new Map(content.features.map(item=>[item.key,item]));
  if(content.order.length!==byKey.size||new Set(content.order).size!==byKey.size||content.order.some(key=>!byKey.has(key)))throw new Error('The review material lists an invalid feature order.');
  return {...content,features:content.order.map(key=>byKey.get(key))};
}
function caseTabs(){
  const rows={high:[],low:[]};
  current().cases.forEach((item,index)=>{
    const number=rows[item.group].length+1;
    const button=node('button',caseText(current(),item,number));button.setAttribute('role','tab');button.setAttribute('aria-selected',String(index===state.caseIndex));
    if(item.group==='low')button.classList.add('weak');
    button.onclick=()=>{if(index!==state.caseIndex){state.caseIndex=index;caseTabs();run(loadCase);}};rows[item.group].push(button);
  });
  el('cases-high').replaceChildren(...rows.high);el('cases-low').replaceChildren(...rows.low);
}
function fillForm(){
  const item=current(),saved=state.answers[item.key],open=revealed(item);
  for(const name of ['matches','relevant'])for(const input of document.querySelectorAll(`input[name="${name}"]`))input.checked=saved?.[name]===input.value;
  el('blind').value=saved?.blind||'';el('blind').readOnly=open;el('blind-actions').hidden=open;el('after-reveal').hidden=!open;
  el('note').value=saved?.note||'';el('saved').textContent=saved?`Saved ${new Date(saved.saved_at).toLocaleString()}`:'';
  el('feature-name').textContent=open?item.name:`Feature ${state.index+1}`;el('description').hidden=!open;el('blind-hint').hidden=open;
}
async function saveAnswer(answer){
  const reviewer=el('reviewer').value.trim();if(!reviewer){el('reviewer').focus();throw new Error('Please enter your name at the top before saving.');}
  const record={reviewer,feature:current().key,...answer};
  const saved=await material.save(record);
  state.answers[current().key]={...record,saved_at:saved.saved_at};el('error').hidden=true;
}
function selectFeature(index){
  state.index=index;state.caseIndex=0;const item=current();
  el('feature-number').textContent=`Feature ${index+1} of ${state.content.features.length}`;
  el('responds-to').textContent=item.responds_to;el('why-shown').textContent=item.why_shown;el('question-two').textContent=`3. ${item.question}`;
  el('reading-note').textContent=item.note||'';el('reading-note').hidden=!item.note;el('note-label').hidden=!item.note;
  state.window=item.window||'lung';document.querySelectorAll('[data-window]').forEach(button=>button.classList.toggle('active',button.dataset.window===state.window));
  el('threshold').value=Math.round((item.threshold||0)*100);el('threshold-value').textContent=`${el('threshold').value}%`;
  el('zoom').value=String(item.zoom||1);state.pan={};
  el('layer-control').hidden=!state.content.whole_scan_features.includes(item.key);el('layer').value='window';
  history.replaceState(null,'',material.address(index));featureList();caseTabs();fillForm();run(loadCase);
}

async function loadCase(){
  const id=++state.request,item=current(),entry=caseOf();
  el('loading').hidden=false;el('error').hidden=true;
  // A nodule-centred 240 mm cube of the whole scan; the response exists only inside the computed box.
  // The whole-scan layer replaces the window response with the dictionary tiled across the scan, on its own grid.
  const scan=el('layer').value==='scan';
  const {windowMeta,ct:ctRaw,activity,mask:maskRaw,scanMeta}=await material.load(item,entry,scan);
  if(id!==state.request)return;
  const meta=scan?{...windowMeta,map_shape:scanMeta.map_shape,map_origin:scanMeta.map_origin,map_spacing_mm:scanMeta.map_spacing_mm,whole:true}:windowMeta;
  const ct=Float32Array.from(new Int16Array(ctRaw)),mask=new Uint8Array(maskRaw);
  if(!renderer)renderer=new WholeVolumeRenderer(RENDERER_MESSAGES);
  // Weak-response cases open at the nodule: their response peak can be anywhere or absent.
  renderer.upload(meta,ct,activity,'spatial');state.meta=meta;state.mask=mask;state.nodule=centre(mask,meta.shape);state.point=entry.group==='low'?[...state.nodule]:[...meta.peak];state.pan={};
  if(state.scaleFeature!==item.key){el('scale').value=Number(meta.scale.toPrecision(4));state.scaleFeature=item.key;}
  for(const axis of [0,1,2])el(`slice-${axis}`).max=meta.shape[axis]-1;
  showCaseLabel();el('locator').src=material.locator(item,entry);
  el('loading').hidden=true;paint();
}
function showCaseLabel(){
  const item=current(),entry=caseOf(),number=item.cases.slice(0,state.caseIndex+1).filter(value=>value.group===entry.group).length;
  el('case-label').textContent=`${entry.group==='high'?'Strong-response':'Weak-response'} ${caseText(item,entry,number).toLowerCase()}`;
}
function centre(mask,shape){
  const sum=[0,0,0];let count=0;
  for(let i=0;i<shape[0];i++)for(let j=0;j<shape[1];j++)for(let k=0;k<shape[2];k++){if(mask[(i*shape[1]+j)*shape[2]+k]>.5){sum[0]+=i;sum[1]+=j;sum[2]+=k;count++;}}
  return count?sum.map(value=>Math.round(value/count)):shape.map(size=>Math.floor(size/2));
}
function draw(axis){
  const meta=state.meta,canvas=el(`canvas-${axis}`),box=canvas.getBoundingClientRect(),dpr=devicePixelRatio||1;if(!box.width||!box.height)return;
  const widthPx=Math.round(box.width*dpr),heightPx=Math.round(box.height*dpr);if(canvas.width!==widthPx||canvas.height!==heightPx){canvas.width=widthPx;canvas.height=heightPx;}
  const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#0b151a';ctx.fillRect(0,0,box.width,box.height);
  const [u,v]=[0,1,2].filter(value=>value!==axis),nx=meta.shape[u],ny=meta.shape[v],physical=[nx*meta.spacing[u],ny*meta.spacing[v]],unit=Math.min((box.width-24)/physical[0],(box.height-24)/physical[1])*Number(el('zoom').value);
  const pan=state.pan[axis]||[0,0],width=physical[0]*unit,height=physical[1]*unit,left=(box.width-width)/2+pan[0],top=(box.height-height)/2+pan[1];state.rects[axis]={left,top,width,height,nx,ny,u,v};
  const overlay=el('overlay').checked&&!state.space,scale=Math.max(.001,Number(el('scale').value)||meta.scale);
  // Radiological display: every view is mirrored so patient right and anterior appear on the left.
  ctx.save();ctx.translate(2*left+width,0);ctx.scale(-1,1);
  const image=renderer.render(axis,state.point[axis],{window:WINDOWS[state.window],scale,opacity:overlay?Number(el('opacity').value)/100:0,threshold:Number(el('threshold').value)/100});ctx.imageSmoothingEnabled=false;ctx.drawImage(image,left,top,width,height);
  const shape=meta.shape,cw=width/nx,ch=height/ny,position=state.point[axis];
  if(el('outline').checked&&!state.space){
  const value=(i,j)=>{if(i<0||j<0||i>=nx||j>=ny)return 0;const p=[0,0,0];p[axis]=position;p[u]=i;p[v]=j;return state.mask[(p[0]*shape[1]+p[1])*shape[2]+p[2]];};
  ctx.beginPath();
  for(let i=0;i<nx;i++)for(let j=0;j<ny;j++){
    if(value(i,j)<.5)continue;const x0=left+i*cw,y0=top+(ny-1-j)*ch;
    if(value(i-1,j)<.5){ctx.moveTo(x0,y0);ctx.lineTo(x0,y0+ch);}if(value(i+1,j)<.5){ctx.moveTo(x0+cw,y0);ctx.lineTo(x0+cw,y0+ch);}
    if(value(i,j-1)<.5){ctx.moveTo(x0,y0+ch);ctx.lineTo(x0+cw,y0+ch);}if(value(i,j+1)<.5){ctx.moveTo(x0,y0);ctx.lineTo(x0+cw,y0);}
  }
  ctx.strokeStyle='rgba(116,240,140,.95)';ctx.lineWidth=1.5;ctx.stroke();
  }
  const [low,high]=meta.computed_box;
  if(el('computed').checked&&!meta.whole&&position>=low[axis]&&position<=high[axis]){
    const x0=left+(low[u]+.5)*cw,x1=left+(high[u]+.5)*cw,y0=top+(ny-high[v]-.5)*ch,y1=top+(ny-low[v]-.5)*ch;
    ctx.setLineDash([6,4]);ctx.strokeStyle='rgba(120,223,205,.85)';ctx.lineWidth=1.2;ctx.strokeRect(x0,y0,x1-x0,y1-y0);ctx.setLineDash([]);
  }
  const x=left+(state.point[u]+.5)/nx*width,y=top+(ny-state.point[v]-.5)/ny*height;ctx.strokeStyle='rgba(120,223,205,.55)';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x,top);ctx.lineTo(x,top+height);ctx.moveTo(left,y);ctx.lineTo(left+width,y);ctx.stroke();
  ctx.restore();
  const directions=axis===2?['R','L','A','P']:axis===1?['R','L','S','I']:['A','P','S','I'];
  ctx.fillStyle='#dce8e8';ctx.font='12px "Segoe UI",sans-serif';ctx.textAlign='center';ctx.fillText(directions[0],10,box.height/2);ctx.fillText(directions[1],box.width-10,box.height/2);ctx.fillText(directions[2],box.width/2,14);ctx.fillText(directions[3],box.width/2,box.height-6);
  el(`position-${axis}`).textContent=`${state.point[axis]+1} / ${meta.shape[axis]}`;el(`slice-${axis}`).value=state.point[axis];
}
function paint(){
  if(!state.meta)return;[0,1,2].forEach(draw);
  const [hu,response]=renderer.point(state.point);el('point-value').textContent=`At crosshair: ${Math.round(hu)} HU · response ${response.toFixed(2)}`;
  el('legend-high').textContent=Number(el('scale').value).toPrecision(3);
}
function schedule(){if(!frame)frame=requestAnimationFrame(()=>{frame=0;run(paint);});}
function move(point){if(state.meta){state.point=point;schedule();}}
function step(axis,delta){if(!state.meta)return;const point=[...state.point];point[axis]=Math.max(0,Math.min(state.meta.shape[axis]-1,point[axis]+delta));move(point);}

for(const axis of [0,1,2]){
  const canvas=el(`canvas-${axis}`);
  el(`slice-${axis}`).addEventListener('input',event=>{if(state.meta){const point=[...state.point];point[axis]=Number(event.target.value);move(point);}});
  canvas.addEventListener('wheel',event=>{event.preventDefault();step(axis,event.deltaY>0?1:-1);},{passive:false});
  canvas.addEventListener('keydown',event=>{if(['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(event.key)){event.preventDefault();step(axis,['ArrowUp','ArrowRight'].includes(event.key)?1:-1);}});
  canvas.addEventListener('pointerdown',event=>{
    const r=state.rects[axis];if(!r||!state.meta||!event.isPrimary)return;canvas.focus({preventScroll:true});
    if(event.shiftKey){state.drag={axis,pointer:event.pointerId,x:event.clientX,y:event.clientY,pan:state.pan[axis]||[0,0]};canvas.setPointerCapture(event.pointerId);return;}
    const box=canvas.getBoundingClientRect(),point=[...state.point];point[r.u]=Math.max(0,Math.min(r.nx-1,Math.floor((r.width-(event.clientX-box.left-r.left))/r.width*r.nx)));point[r.v]=Math.max(0,Math.min(r.ny-1,r.ny-1-Math.floor((event.clientY-box.top-r.top)/r.height*r.ny)));move(point);
  });
  canvas.addEventListener('pointermove',event=>{const drag=state.drag;if(drag?.axis!==axis||drag.pointer!==event.pointerId)return;state.pan[axis]=[drag.pan[0]+event.clientX-drag.x,drag.pan[1]+event.clientY-drag.y];schedule();});
  for(const name of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(name,()=>{state.drag=null;});
  canvas.addEventListener('dblclick',()=>{state.pan={};el('zoom').value=String(current().zoom||1);schedule();});
}
for(const button of document.querySelectorAll('[data-window]'))button.onclick=()=>{state.window=button.dataset.window;document.querySelectorAll('[data-window]').forEach(item=>item.classList.toggle('active',item===button));schedule();};
for(const id of ['overlay','outline','computed','zoom'])el(id).onchange=schedule;
el('layer').onchange=()=>{const point=state.point;run(async()=>{await loadCase();if(point)move(point);});};
for(const id of ['opacity','threshold'])el(id).oninput=()=>{el(`${id}-value`).textContent=`${el(id).value}%`;schedule();};
el('scale').onchange=()=>{if(!(Number(el('scale').value)>0)&&state.meta)el('scale').value=Number(state.meta.scale.toPrecision(4));schedule();};
el('reset-scale').onclick=()=>{if(state.meta){el('scale').value=Number(state.meta.scale.toPrecision(4));schedule();}};
document.querySelectorAll('.expand').forEach(button=>button.onclick=()=>{
  const viewer=el('viewer'),view=button.closest('.viewport'),expanded=!viewer.classList.contains('expanded')||!view.classList.contains('selected-view');
  viewer.classList.toggle('expanded',expanded);document.querySelectorAll('.viewport').forEach(item=>item.classList.toggle('selected-view',expanded&&item===view));
  document.querySelectorAll('.expand').forEach(item=>item.textContent=expanded&&item===button?'Restore':'Enlarge');schedule();
});
el('to-peak').onclick=()=>{if(state.meta)move([...state.meta.peak]);};el('to-nodule').onclick=()=>{if(state.nodule)move([...state.nodule]);};
document.addEventListener('keydown',event=>{if(event.code==='Space'&&!['INPUT','TEXTAREA','BUTTON'].includes(document.activeElement.tagName)){event.preventDefault();state.space=true;schedule();}});
document.addEventListener('keyup',event=>{if(event.code==='Space'){state.space=false;schedule();}});
new ResizeObserver(schedule).observe(el('viewer'));

el('reveal').onclick=()=>run(async()=>{
  const blind=el('blind').value.trim();if(!blind){el('blind').focus();throw new Error('Please write a few words (or "nothing in common") before seeing our description.');}
  await saveAnswer({blind});fillForm();featureList();caseTabs();showCaseLabel();
});
el('questions').onsubmit=event=>{event.preventDefault();run(async()=>{
  const form=new FormData(el('questions'));
  await saveAnswer({blind:state.answers[current().key].blind,matches:form.get('matches'),relevant:form.get('relevant'),note:el('note').value});fillForm();featureList();
});};
el('next').onclick=()=>selectFeature((state.index+1)%state.content.features.length);
el('reviewer').onchange=()=>run(async()=>{const reviewer=el('reviewer').value.trim();try{localStorage.setItem('nodule-review-name',reviewer);}catch(error){}state.answers=reviewer?await material.answers(reviewer):{};featureList();fillForm();caseTabs();if(state.meta)showCaseLabel();});

run(async()=>{
  state.content=prioritised(await material.content());
  el('page-title').textContent=state.content.title;document.title=state.content.title;
  el('intro').replaceChildren(...state.content.introduction.map(paragraph=>node('p',paragraph)));
  let saved='';try{saved=localStorage.getItem('nodule-review-name')||'';}catch(error){}
  if(saved){el('reviewer').value=saved;state.answers=await material.answers(saved);}
  el('main').hidden=false;
  const requested=material.requested();
  selectFeature(Number.isInteger(requested)&&requested>=1&&requested<=state.content.features.length?requested-1:0);
});
