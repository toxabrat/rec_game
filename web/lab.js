const $=id=>document.getElementById(id);
const fmt=(n,d=2)=>n.toFixed(d).replace('.',',');
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const names={fixed:'Порядок каталога',votes:'Прежние веса жанров',tfidf:'TF-IDF по описанию',centroid:'TF-IDF + жанры',game_bandit:'Playdeck · game_bandit (β = 0)',softmax:'LogMeanExp',linucb:'LinUCB',hybrid:'LogMeanExp + проекция',bge:'Game BGE',gamespace:'gamespace.2',e5:'E5 small'};
function nameOf(key){
  if(names[key]) return names[key];
  const [name,lang]=key.split('+')[0].split('_');
  return `${names[name]} · ${lang.toUpperCase()}${key.includes('+')?' + признаки':''}`;
}
for(const p of report.profiles) $('profile').add(new Option(p.name,p.id));
for(const key of Object.keys(report.yandex)) $('method').add(new Option(nameOf(key),key));
$('method').value='game_bandit';
function draw(){
  const profile=report.profiles.find(p=>p.id===$('profile').value);
  const scope=$('scope').value, key=$('method').value, n=Number($('step').value);
  const models=report[scope];
  const label=report.labels[profile.id];
  $('taste').textContent=label.rule;
  $('actions').innerHTML=`<span>${esc(profile.genres.join(' · ') || 'Жанры не выбраны')}</span>`+
    profile.feedback.slice(0,n).map(([id,v])=>`<span class="${v}">${v==='like'?'♥':'×'} ${esc(report.catalog[id])}</span>`).join('');
  function row(method){
    const ids=models[method].top[profile.id][n];
    const count=ids.filter(i=>label.relevant.includes(i)).length;
    return `<div class="row-title">${nameOf(method)}<b>${count} / 5</b></div><div class="cards">`+
      ids.map(id=>{
        const hit=label.relevant.includes(id);
        return `<div class="card${hit?' hit':''}"><img alt="" src="assets/${id}.jpg">${hit?'<i aria-label="Подходит">✓</i>':''}${esc(report.catalog[id])}</div>`;
      }).join('')+'</div>';
  }
  $('picks').innerHTML=row(key)+(key==='fixed'?'':row('fixed'));
  $('explain').textContent=`После ${n} ${n===1?'ответа':'ответов'} максимум Precision@5 при этой разметке равен ${fmt(report.ceilings[scope])}. Нажми на название алгоритма в таблице, чтобы посмотреть его пятёрку.`;
  $('results').innerHTML=Object.entries(models).sort((a,b)=>b[1].precision_by_steps[n]-a[1].precision_by_steps[n]).map(([m,v])=>{
    const prec=v.precision_by_steps[n];
    const cell=(value,d)=>n===4?fmt(value,d):'—';
    return `<tr class="${m===key?'active':''}"><td><button data-key="${m}">${nameOf(m)}</button></td><td><span class="bar"><i style="width:${prec*100}%"></i></span>${fmt(prec)}</td><td>${cell(v.ndcg,3)}</td><td>${cell(v.median_ms,4)}</td><td>${cell(v.p95_ms,4)}</td></tr>`;
  }).join('');
  $('timing').textContent=n===4
    ?`nDCG@5 учитывает порядок попаданий. Время измерено на готовых признаках, по ${report.n} повторов для каждого профиля.`
    :'Выбери 4 ответа, чтобы увидеть nDCG@5 и замеры скорости.';
}
$('results').addEventListener('click',e=>{
  const button=e.target.closest('button');
  if(!button)return;
  $('method').value=button.dataset.key;
  draw();
  $('picks').scrollIntoView({block:'center'});
});
document.querySelectorAll('select').forEach(el=>el.addEventListener('change',draw));
draw();
