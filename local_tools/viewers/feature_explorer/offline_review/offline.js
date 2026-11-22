'use strict';
// Offline data source for review.js: the review material comes from the bundle's data scripts, answers stay in this browser and are exported as a file.
(()=>{
  const items=new Map(),decoded=new Map(),CACHE=6;
  let content=null,memory=[],persistent=true;
  window.REVIEW_BUNDLE={setContent(value){content=value;},add(key,value){items.set(key,value);}};
  // Answers persist only where the browser allows stored data for local files; otherwise they live in memory and the page says so.
  try{localStorage.setItem('scl-vmi-review:probe','1');localStorage.removeItem('scl-vmi-review:probe');}catch(error){persistent=false;}

  const storeKey=()=>`scl-vmi-review:${content.bundle.id}`;
  const missing=path=>new Error(`Could not read ${path}. Unzip the whole folder first, keep its files together, and open review.html from the unzipped folder.`);
  function script(path){
    return new Promise((resolve,reject)=>{const tag=document.createElement('script');tag.src=path;tag.onload=()=>{tag.remove();resolve();};tag.onerror=()=>{tag.remove();reject(missing(path));};document.head.append(tag);});
  }
  async function take(path){
    if(!items.has(path))await script(path);
    if(!items.has(path))throw missing(path);
    const value=items.get(path);items.delete(path);return value;
  }
  async function inflate(text){
    if(typeof DecompressionStream!=='function')throw new Error('This browser is too old to open the review images. Please use a current Chrome, Edge, Firefox or Safari.');
    const binary=atob(text),bytes=new Uint8Array(binary.length);
    for(let i=0;i<binary.length;i++)bytes[i]=binary.charCodeAt(i);
    return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  }
  async function cached(path,decode){
    if(!decoded.has(path))decoded.set(path,take(path).then(decode));
    const value=decoded.get(path);decoded.delete(path);decoded.set(path,value);
    while(decoded.size>CACHE)decoded.delete(decoded.keys().next().value);
    try{return await value;}catch(error){decoded.delete(path);throw error;}
  }
  const crop=path=>cached(path,async value=>({ct:await inflate(value.ct),mask:await inflate(value.mask)}));
  const map=path=>cached(path,async value=>({meta:value.meta,activity:new Float32Array(await inflate(value.activity)),scanMeta:value.scan_meta||null,scan:value.scan?new Float32Array(await inflate(value.scan)):null}));

  function records(){
    if(!persistent)return memory;
    const text=localStorage.getItem(storeKey());
    return text?JSON.parse(text):[];
  }
  function keep(list){
    if(persistent)localStorage.setItem(storeKey(),JSON.stringify(list));else memory=list;
  }
  function latest(reviewer){
    const result={};
    for(const record of records())if(record.reviewer===reviewer)result[record.feature]=record;
    return result;
  }
  function progress(){
    // The bar is built on DOMContentLoaded; review.js may ask for answers before that, and the bar then fills itself.
    if(!document.getElementById('offline-progress'))return;
    const reviewer=document.getElementById('reviewer').value.trim(),answers=latest(reviewer),total=content.features.length;
    const complete=content.features.filter(item=>answers[item.key]?.matches||answers[item.key]?.relevant).length,started=content.features.filter(item=>answers[item.key]?.blind).length;
    document.getElementById('offline-progress').textContent=reviewer?`${complete} of ${total} features answered${started>complete?`, ${started-complete} with step 1 only`:''}`:'';
  }
  const today=()=>{const now=new Date(),two=value=>String(value).padStart(2,'0');return `${now.getFullYear()}-${two(now.getMonth()+1)}-${two(now.getDate())}`;};
  const fileName=reviewer=>`SCL-VMI_review_answers_${(reviewer||'reviewer').replace(/[^A-Za-z0-9._-]+/g,'_')}_${today()}.json`;
  function download(){
    const list=records();
    if(!list.length)throw new Error('No answers have been saved yet.');
    const reviewer=document.getElementById('reviewer').value.trim()||list[list.length-1].reviewer;
    const exported={bundle:content.bundle.id,review_run:content.bundle.review_run,exported_at:new Date().toISOString(),features:content.features.length,records:list};
    const url=URL.createObjectURL(new Blob([JSON.stringify(exported,null,1)],{type:'application/json'}));
    const link=document.createElement('a');link.href=url;link.download=fileName(reviewer);document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(url),10000);
  }
  async function load(file){
    const data=JSON.parse(await file.text());
    if(data.bundle!==content.bundle.id||!Array.isArray(data.records))throw new Error('This file does not hold answers for this review folder.');
    const known=new Set(content.features.map(item=>item.key)),list=records(),seen=new Set(list.map(record=>`${record.reviewer}|${record.feature}|${record.saved_at}`));
    for(const record of data.records){
      if(!known.has(record.feature)||typeof record.reviewer!=='string'||typeof record.saved_at!=='string')throw new Error('This answers file is damaged.');
      const key=`${record.reviewer}|${record.feature}|${record.saved_at}`;if(!seen.has(key)){seen.add(key);list.push(record);}
    }
    list.sort((a,b)=>a.saved_at<b.saved_at?-1:a.saved_at>b.saved_at?1:0);keep(list);
    const reviewers=[...new Set(data.records.map(record=>record.reviewer))];
    if(reviewers.length===1)localStorage.setItem('nodule-review-name',reviewers[0]);
    location.reload();
  }
  function shout(error){const box=document.getElementById('error');box.textContent=error.message||String(error);box.hidden=false;}

  function bar(){
    const header=document.querySelector('header.top'),panel=document.createElement('div');panel.className='offline-bar';
    const guide=document.createElement('a');guide.href='START_HERE.html';guide.textContent='Instructions';
    const save=document.createElement('button');save.type='button';save.id='offline-download';save.textContent='Download my answers';save.onclick=()=>{try{download();}catch(error){shout(error);}};
    const input=document.createElement('input');input.type='file';input.accept='.json,application/json';input.hidden=true;input.onchange=()=>{if(input.files[0])load(input.files[0]).catch(shout);};
    const open=document.createElement('button');open.type='button';open.id='offline-load';open.textContent='Load answers file';open.onclick=()=>input.click();open.disabled=!persistent;
    const status=document.createElement('span');status.id='offline-progress';status.className='offline-progress';status.setAttribute('aria-live','polite');
    panel.append(status,guide,open,save,input);header.append(panel);
    if(!persistent){const notice=document.createElement('div');notice.className='offline-notice';notice.textContent='This browser does not keep answers after the page is closed (stored data is blocked). Please click "Download my answers" before closing the page.';header.after(notice);}
    document.getElementById('reviewer').addEventListener('change',progress);
    progress();
  }

  window.REVIEW_SOURCE={
    async content(){
      if(!content)throw missing('data/content.js');
      return content;
    },
    async load(item,entry,scan){
      const [volume,values]=await Promise.all([crop(entry.files.crop),map(entry.files.map)]);
      if(scan&&!values.scan)throw new Error('No whole-scan response is stored for this feature.');
      return {windowMeta:values.meta,ct:volume.ct,activity:scan?values.scan:values.activity,mask:volume.mask,scanMeta:scan?values.scanMeta:null};
    },
    locator:(item,entry)=>entry.files.locator,
    async save(record){
      const saved={...record,saved_at:new Date().toISOString()},list=records();list.push(saved);keep(list);
      setTimeout(progress);return {saved_at:saved.saved_at};
    },
    async answers(reviewer){setTimeout(progress);return latest(reviewer.trim());},
    address:index=>`#feature=${index+1}`,
    requested:()=>Number(new URLSearchParams(location.hash.slice(1)).get('feature')),
  };

  document.addEventListener('DOMContentLoaded',()=>{if(content)bar();});
})();
