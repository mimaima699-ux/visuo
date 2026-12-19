'use strict';
const $ = id => document.getElementById(id);
let latest=null, paused=false, selected={}, lastSession=null, moduleIds=[];
let vendorLayout=null;
const cards={};
function buildCards(ids){
  if(ids.join(',')===moduleIds.join(','))return;
  moduleIds=ids;$('boards').replaceChildren();
  for(const key of Object.keys(cards))delete cards[key];
  $('chart-legend').replaceChildren(...ids.map(id=>{const label=document.createElement('span');label.textContent=`模块 ${id}`;return label;}));
for(const id of ids){
  selected[id]=58;
  const card=document.createElement('article');card.className='board';card.dataset.module=id;
  card.innerHTML=`<header><div><h2>模块 ${id}</h2><div class="module-sub">135 个三轴测点 · 当前物理侧对应待核对</div></div><span class="contact">等待数据</span></header>
  <div class="stats">${['Fx','Fy','Fz','最大测点'].map((label,i)=>`<div class="stat"><small>${i<3?'合力 ':''}${label}</small><b data-stat="${i}">—</b></div>`).join('')}</div>
  <div class="heat-head"><strong class="heat-label">Fz · 原始读数</strong><span>编号 0 → 134</span></div><div class="matrix" role="group" aria-label="模块 ${id} 测点"></div>
  <div class="legend"><span>0 N</span><div class="gradient"></div><span class="limit">≥ 1 N</span></div>
  <div class="details"><div><span class="picked">选中测点 #58</span><div class="selected-values">等待数据</div></div><div><span>接触检测</span><div class="detection">未建立空载基线</div></div></div>`;
  const grid=card.querySelector('.matrix');
  for(let index=0;index<135;index++){
    const dot=document.createElement('button');dot.type='button';dot.className='dot';dot.innerHTML=`<span>${index}</span>`;
    dot.setAttribute('aria-label',`模块${id} 测点${index}，等待数据`);
    dot.addEventListener('click',()=>{selected[id]=index;render();});
    grid.append(dot);
  }
  $('boards').append(card);cards[id]=card;
}
}
const colors=[[27,49,74],[49,141,166],[87,210,186],[233,194,109],[244,117,103]];
function color(value,max){
  const level=Math.min(1,Math.max(0,Math.abs(value)/max))*(colors.length-1);
  const i=Math.min(colors.length-2,Math.floor(level)),f=level-i;
  return `rgb(${colors[i].map((c,j)=>Math.round(c+(colors[i+1][j]-c)*f)).join(',')})`;
}
function fmt(n){return Number.isFinite(n)?n.toFixed(2):'—';}
function value(v,component){return component==='norm'?Math.hypot(...v):v[Number(component)];}
function drawChart(data){
  const canvas=$('chart'),rect=canvas.getBoundingClientRect(),dpr=devicePixelRatio||1;
  canvas.width=Math.max(1,Math.round(rect.width*dpr));canvas.height=Math.round(rect.height*dpr);
  const c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);
  const w=rect.width,h=rect.height,l=43,t=12,r=12,b=23;
  const history=data.history||[],last=history.at(-1)?.t||0;
  const rows=history.filter(row=>row.t>=last-60);
  let max=0.5;for(const row of rows)for(const n of Object.values(row.values))max=Math.max(max,n);
  max=Math.ceil(max*1.15*10)/10;c.font='10px system-ui';
  for(let i=0;i<=4;i++){const y=t+(h-t-b)*i/4;c.strokeStyle='#26364a';c.beginPath();c.moveTo(l,y);c.lineTo(w-r,y);c.stroke();c.fillStyle='#8296ae';c.fillText((max*(1-i/4)).toFixed(1),5,y+4);}
  c.fillStyle='#8296ae';c.fillText('−60 s',l,h-3);c.fillText('现在',w-35,h-3);
  for(const [i,id]of moduleIds.entries()){
    c.strokeStyle=i?'#ffbf75':'#69dbec';c.lineWidth=2;c.beginPath();let connected=false;
    rows.forEach(row=>{if(!Number.isFinite(row.values[id])){connected=false;return;}const x=l+(1-(last-row.t)/60)*(w-l-r),y=t+(1-row.values[id]/max)*(h-t-b);connected?c.lineTo(x,y):c.moveTo(x,y);connected=true;});c.stroke();
  }
}
function render(){
  const data=latest;if(!data)return;
  const sample=data.sample,live=['live','partial'].includes(data.status)&&!paused;
  if(sample?.module_ids)buildCards(sample.module_ids.map(String));
  const badge=$('status');badge.className='badge '+(paused?'':data.status);
  const labels={live:'实时更新',partial:'部分模块异常',stale:'数据已过期',error:'读取异常',calibrating:'空载基线采集中',stopped:'采集已停止',waiting:'等待数据'};
  badge.textContent=paused?'画面已暂停':labels[data.status]||'等待数据';
  $('message').style.display=data.status==='live'?'none':'block';$('message').textContent=data.message||'';
  const sourceLabel=data.source==='diagnostic'?'人工诊断记录 · 仅显示':data.source==='capture'?'共享探测采集':data.source==='sensor_zeroed'?'传感器直读 · 已载入空载零点':'传感器直读 · 原始力';
  $('source').textContent=sample?sourceLabel:'等待采集';
  $('rate').textContent=Number.isFinite(data.hz)?`${data.hz.toFixed(1)} Hz`:'—';
  $('age').textContent=Number.isFinite(data.age_s)?`${Math.round(data.age_s*1000)} ms`:'—';
  $('sequence').textContent=sample?sample.sequence:'—';
  $('width').textContent=Number.isFinite(sample?.width_mm)?`${sample.width_mm.toFixed(2)} mm`:'—';
  $('path').textContent=data.source_path||data.port||'';
  const deltaAvailable=!!sample&&Object.values(sample.modules).some(m=>!!m?.delta_n);
  $('mode').options[1].disabled=!deltaAvailable;
  if(!deltaAvailable)$('mode').value='raw';
  const component=$('component').value,delta=$('mode').value==='delta',max=Number($('scale').value);
  const physical=$('layout').value==='vendor'&&!!vendorLayout;
  $('layout-note').textContent=physical?'暂按 GEN4 GR-M2824 厂家 XY 布局；编号方向和安装坐标待核验，两块独立显示。':'点阵按编号排列：15 列 × 9 行，编号 0–134。';
  const componentName=component==='norm'?'三轴模长':['Fx','Fy','Fz'][Number(component)];
  if(sample&&sample.session_id!==lastSession){lastSession=sample.session_id;if(deltaAvailable)$('mode').value='delta';return render();}
  for(const id of moduleIds){
    const card=cards[id],m=sample?.modules[id],moduleLive=live&&!!m;card.classList.toggle('stopped',!moduleLive);
    card.querySelector('.heat-label').textContent=`${componentName} · ${delta?'相对空载变化 Δ':'原始读数'} / N`;
    card.querySelector('.limit').textContent=`≥ ${max} N`;
    card.querySelector('.matrix').classList.toggle('hide-labels',!$('numbers').checked);
    const matrix=card.querySelector('.matrix');
    matrix.style.cssText=physical?'display:block;position:relative;aspect-ratio:1;overflow:visible;padding:0':'';
    const detection=m?.detection,b=card.querySelector('.contact');
    b.classList.toggle('on',moduleLive&&!!detection?.contact);
    b.textContent=!live?'非实时画面':!m?'模块数据无效':!detection?'未归零':detection.contact?'检测到接触':'未接触';
    const points=m&&(delta?m.delta_n:m.raw_n),force=m&&(delta?m.resultant_delta_n:m.resultant_raw_n);
    const values=points?.map(v=>value(v,component));
    for(let i=0;i<4;i++){
      const stat=card.querySelector(`[data-stat="${i}"]`);
      const n=i<3?force?.[i]:values&&Math.max(...values.map(Math.abs));
      stat.innerHTML=`${fmt(n)}<i>N</i>`;
      if(i<3)stat.previousElementSibling.textContent=`${delta?'Δ合力':'合力'} ${['Fx','Fy','Fz'][i]}`;
    }
    for(const [index,dot]of [...card.querySelectorAll('.dot')].entries()){
      if(physical){
        const p=vendorLayout.points_mm_assumed[index], bounds=vendorLayout.xy_bounds_mm_assumed;
        const span=Math.max(bounds[1][0]-bounds[0][0],bounds[1][1]-bounds[0][1]);
        const x=50+80*(p[0]-(bounds[0][0]+bounds[1][0])/2)/span;
        const y=50-80*(p[1]-(bounds[0][1]+bounds[1][1])/2)/span;
        dot.style.position='absolute';dot.style.left=`${x}%`;dot.style.top=`${y}%`;
        dot.style.width='3.2%';dot.style.transform='translate(-50%,-50%)';
      }else{
        for(const property of ['position','left','top','width','transform'])dot.style[property]='';
      }
      dot.style.background=values?color(values[index],max):'#182c42';
      dot.style.color=values&&Math.abs(values[index])/max>0.35?'#07131d':'#b3c6db';
      dot.classList.toggle('active',!!detection?.active_taxel_indices.includes(index));
      dot.classList.toggle('selected',selected[id]===index);
      dot.title=points?`#${index} · Fx ${fmt(points[index][0])} · Fy ${fmt(points[index][1])} · Fz ${fmt(points[index][2])} N`:`#${index} 等待数据`;
      dot.setAttribute('aria-label',dot.title);
    }
    card.querySelector('.picked').textContent=`选中测点 #${selected[id]} · ${delta?'Δ力':'原始力'}`;
    const v=points?.[selected[id]];
    card.querySelector('.selected-values').textContent=v?`Fx ${fmt(v[0])} · Fy ${fmt(v[1])} · Fz ${fmt(v[2])} N`:'等待数据';
    if(physical){
      const p=vendorLayout.points_mm_assumed[selected[id]];
      card.querySelector('.selected-values').append(document.createElement('br'),document.createTextNode(`候选 XYZ (${p.map(fmt).join(', ')}) mm · 厂家编号 ${selected[id]+1}`));
    }
    card.querySelector('.detection').textContent=!m?'本模块没有有效读数':detection?`最大变化 ${fmt(detection.signal_n)} N / 门限 ${fmt(detection.on_threshold_n)} N；激活 [${detection.active_taxel_indices.join(', ')}]`:'原始模式不判接触；启动探测后共享空载基线';
  }
  const event=sample?.last_contact;
  $('event').textContent=event?`本会话最近接触：${event.reason} · 第 ${event.sequence} 帧（历史记录）`:'尚无本轮接触记录';
  $('chart-title').textContent=`${deltaAvailable?'相对空载的合力变化模长':'原始合力矢量模长'} / N · 最近 60 秒`;
  drawChart(data);
}
for(const id of ['component','mode','scale','numbers','layout'])$(id).addEventListener('change',render);
$('pause').addEventListener('click',()=>{paused=!paused;$('pause').textContent=paused?'恢复画面':'暂停画面';render();});
window.addEventListener('resize',render);
async function poll(){
  try{
    const response=await fetch('/api/state',{cache:'no-store',signal:AbortSignal.timeout(2500)});
    if(!response.ok)throw new Error(`HTTP ${response.status}`);
    const data=await response.json();if(!paused){latest=data;render();}
  }catch(error){if(!paused){latest={...(latest||{}),status:'error',message:'网页与采集服务连接中断，显示为最后一帧。'};render();}}
  setTimeout(poll,180);
}
poll();
fetch('/layout.json',{cache:'no-store'}).then(r=>{if(!r.ok)throw new Error('layout');return r.json();}).then(data=>{
  if(data.calibrated!==false||data.points_mm_assumed?.length!==135||
    !data.points_mm_assumed.every(p=>p.length===3&&p.every(Number.isFinite))||
    data.xy_bounds_mm_assumed?.length!==2)return;
  vendorLayout=data;$('layout').options[1].disabled=false;render();
}).catch(()=>{});
