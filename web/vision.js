'use strict';
const byId = id => document.getElementById(id);
const {items,cases,matrices,names,stats,whole,cold,probes,single,dual} = window.STUDY;
const pct = n => (100*n).toFixed(1).replace('.',',')+'%';
const escapeText = text => String(text).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const localImage = g => `<img alt="" src="vision-covers/${g.id}.jpg">`;
const gameURL = g => `href="https://yandex.ru/games/app/${g.id}" rel="noopener noreferrer" target="_blank"`;
function options(id, pairs, selected){
  const node=byId(id);
  node.replaceChildren(...pairs.map(([value,text])=>new Option(text,value)));
  if(selected && pairs.some(([value])=>value===selected))node.value=selected;
}
for(const id of ['area','group']){
  options(id,Object.keys(matrices).sort().map(g=>[g,g]),'Вождение');
}
options('one',Object.entries(names),'mix');
options('two',Object.entries(names),'turns');

function targets(){
  const pairs=cases.filter(x=>x.group===byId('group').value && x.variant===1)
    .map(x=>[x.target.join(' + '),x.target.join(' + ')]);
  options('target',pairs,'Грузовики + Дрифт');
}
function drawRow(example,key){
  const cards=example.top[key].map(i=>items[i]);
  const hits=cards.filter(g=>example.target.includes(g.tag));
  const distinct=new Set(hits.map(g=>g.tag)).size;
  const label=example.target.length>1 ? `<small>Интересов в выдаче ${distinct} из 2</small>`:'';
  return `<div class="row-title"><div>${names[key]}${label}</div><b>${hits.length} / 5</b></div>
    <div class="cards">${cards.map(g=>{
      const idx=example.target.indexOf(g.tag);
      return `<a class="card ${idx===0?'hit':idx===1?'hit alt':''}" ${gameURL(g)}>
        ${localImage(g)}<em>${escapeText(g.tag)}</em><strong>${escapeText(g.title)}</strong></a>`;
    }).join('')}</div>`;
}
function draw(){
  const sample=cases.find(x=>x.group===byId('group').value && x.variant===Number(byId('turn').value) &&
    x.target.join(' + ')===byId('target').value);
  const pill=(i,like)=>`<span class="${like?'like':'skip'}">${like?'♥':'×'} &nbsp;${escapeText(items[i].title)}</span>`;
  byId('actions').innerHTML=sample.likes.map((i,j)=>pill(i,true)+pill(sample.skips[j],false)).join('');
  byId('result').innerHTML=drawRow(sample,byId('one').value)+drawRow(sample,byId('two').value);
  for(const row of byId('metrics').rows)row.classList.toggle('active',row.dataset.key===byId('two').value);
}
const total=k=>stats[k].single+stats[k].dual;
byId('metrics').innerHTML=Object.keys(names).sort((a,b)=>total(b)-total(a)).map(key=>{
  const r=stats[key],w=whole[key];
  return `<tr data-key="${key}"><td><button>${names[key]}</button></td>
    <td>${pct(total(key)/((single+dual)*5))}</td><td>${pct(r.single/(5*single))}</td><td>${pct(r.dual/(5*dual))}</td>
    <td>${r.both} / ${dual}</td><td>${w?pct(w.hits/((single+dual)*5)):'—'}</td>
    <td>${w?(1000*w.ms[0]).toFixed(1).replace('.',',')+' мкс':'—'}</td></tr>`;
}).join('');
byId('cold').innerHTML=Object.entries(cold).map(([key,v])=>
  `<div>${probes[key]}<b>${v.hit2} / ${v.trials}</b><small>В среднем ещё ${v.mean.toFixed(2).replace('.',',')} карточки</small></div>`).join('');
byId('metrics').onclick=event=>{
  const row=event.target.closest('tr');
  if(!row)return;
  byId('two').value=row.dataset.key;
  draw();
  byId('one').focus({preventScroll:true});
  byId('replay').scrollIntoView();
};
byId('group').onchange=()=>{targets();draw()};
for(const id of ['target','turn','one','two'])byId(id).onchange=draw;
targets();
draw();

// Local free play never reads the scenario labels. Persist only while this page is open.
const state = new Map();
let current=null;
const mean = xs => xs.reduce((a,b)=>a+b,0)/Math.max(xs.length,1);
function best(ids, fn){
  let winner, high=-Infinity;
  for(const i of ids){
    const value=fn(i);
    if(value>high){winner=i;high=value}
  }
  return winner;
}
function choose(data,history,mode){
  const seen=new Set(history.map(r=>r.id));
  const open=data.ids.map((_,i)=>i).filter(i=>!seen.has(i));
  if(!open.length)return null;
  const yes=history.filter(r=>r.like).map(r=>r.id);
  const no=history.filter(r=>!r.like).map(r=>r.id);
  const sim=(i,j)=>mode==='e5'||mode==='clip'?data[mode][i][j]:(data.e5[i][j]+data.clip[i][j])/2;
  const cost=i=>.45*mean(no.map(j=>sim(i,j)));
  if(!yes.length){
    const covered=open.map(j=>Math.max(0,...no.map(i=>sim(i,j))));
    const id=best(open,i=>open.reduce((acc,j,n)=>acc+Math.max(0,sim(i,j)-covered[n]),0));
    return {id,why:no.length?'Ищу новую тему, которая объединяет ещё не показанные игры.':'Для начала покажу игру с большим числом похожих соседей.'};
  }
  // Online variant cycles on every answer. A fresh like joins the queue.
  const cursor=history.length-1-history.findIndex(r=>r.like);
  const anchors=mode==='turns'?[yes[cursor%yes.length]]:yes;
  const id=best(open,i=>mean(anchors.map(j=>sim(i,j)))-cost(i));
  const closest=best(anchors,i=>sim(i,id));
  const basis=mode==='e5'?'название':mode==='clip'?'обложку':'название и обложку';
  return {id,closest,basis};
}
function active(){
  const group=byId('area').value;
  if(!state.has(group))state.set(group,[]);
  return {data:matrices[group],history:state.get(group)};
}
function stage(){
  const {data,history}=active();
  current=choose(data,history,byId('algo').value);
  const game=id=>items[data.ids[id]];
  byId('startover').disabled=byId('undo').disabled=!history.length;
  byId('skip').disabled=byId('like').disabled=!current;
  byId('saved').innerHTML=history.filter(r=>r.like).map(r=>game(r.id)).reverse()
    .map(g=>`<a ${gameURL(g)}>♥ &nbsp;${escapeText(g.title)} ↗</a>`).join('');
  if(!current){
    byId('stage').innerHTML='<div class="hero"><h2>Все игры раздела просмотрены.</h2></div>';
    byId('reason').textContent='Выбери другой раздел или начни сначала.';
    return;
  }
  const g=game(current.id);
  byId('stage').innerHTML=`<div class="hero">${localImage(g)}<span class="counter">${history.length+1} / ${data.ids.length}</span>
    <div><h2>${escapeText(g.title)}</h2><a ${gameURL(g)}>Открыть в Яндекс Играх ↗</a></div></div>`;
  byId('reason').textContent=current.why||`Учитываю ${current.basis}. Ближайший лайк в этом подборе — «${game(current.closest).title}».`;
}
function vote(like){
  if(!current)return;
  active().history.push({like,id:current.id});
  stage();
}
byId('area').onchange=byId('algo').onchange=stage;
byId('like').onclick=()=>vote(true);
byId('skip').onclick=()=>vote(false);
byId('undo').onclick=()=>{active().history.pop();stage()};
byId('startover').onclick=()=>{active().history.length=0;stage()};
document.addEventListener('keydown',e=>{
  if(byId('sandbox').hidden||e.repeat||e.target.tagName==='SELECT'||e.metaKey||e.altKey||e.ctrlKey)return;
  if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();vote(e.key==='ArrowRight')}
});
function demo(live){
  byId('compare').setAttribute('aria-pressed',String(!live));
  byId('live').setAttribute('aria-pressed',String(live));
  byId('replay').hidden=live;
  byId('sandbox').hidden=!live;
  if(live)stage();
}
byId('live').onclick=()=>demo(true);
byId('compare').onclick=()=>demo(false);
if(location.hash==='#live')demo(true);