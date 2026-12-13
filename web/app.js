import {steamCovers,titleScreen,genreScreen,genreLibrary,refreshHand,dealGenres,collectGenres,revealGame} from './deck.js';
import {icon} from './icons.js';
import {posterFor} from './posters.js';
import {loadScreenshots, mountGallery, galleryKeys} from './gallery.js';
const $ = selector => document.querySelector(selector);
const main = $('#main'), dialog = $('#dialog'), modal = $('#modal-content');

const pages={start:'Во что сыграть дальше?',genres:'Выбор жанров',feed:'Подбор',collection:'Коллекция'};
const collectionTabs = {liked:'Интересные'};
const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let state, games, busy=false;
let collectionTab='liked', collectionQuery='', toastTimer, draft=new Set();
let baselineIndex=0;
const collectionGenres=new Set();
const accountChanges=typeof BroadcastChannel==='function'?new BroadcastChannel('playdeck-accounts'):null;
function currentPage() {
  const page=location.hash.slice(1);
  if(page==='start' || page==='genres') return page;
  if(page==='baseline') return 'feed';
  if(!state?.configured) return 'start';
  return Object.hasOwn(pages,page) ? page : 'feed';
}
const likes = () => Object.keys(state.reactions).filter(id => state.reactions[id]==='like');
function notify(message) {
  const box = $('#toast');
  box.textContent = message;
  box.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(()=>box.classList.remove('show'),2550);
}
async function request(path, body) {
  const options = body===undefined ? {} : {method:'POST',keepalive:path==='event',headers:{'Content-Type':'application/json'},body:JSON.stringify({...body,activeUser:state?.user})};
  if(body!==undefined && state?.catalog) options.headers['X-Playdeck-Compact']='1';
  const response = await fetch('/api/'+path,options);
  const data = await response.json();
  if(!response.ok) throw new Error(data.error || 'Не удалось связаться с сервером.');
  return data;
}
function record(kind,game) {
  request('event',{kind,game}).catch(e=>notify(e.message));
}
function accept(data) {
  if(data.catalog) games=Object.fromEntries(data.catalog.map(game=>[game.id,game]));
  state={supportsSwipe:state?.supportsSwipe, ...data, catalog:data.catalog ?? state.catalog};
}
async function change(path, body) {
  const data=await request(path,body);
  accept(data);
  await present();
  return data;
}
async function present() {
  if(currentPage()==='feed' && state.configured && state.feed.length && !state.current) {
    accept(await request('card',{}));
    if(state.roundStarted) notify('Все игры просмотрены · Новый круг');
  }
  render();
}
function showDialog(html) {
  modal.innerHTML=html;
  if(!dialog.open) dialog.showModal();
}
function dismiss() {
  if(dialog.open) dialog.close();
}
const closeButton = () => `<button class="square" data-act="close" aria-label="Закрыть">${icon('close',17)}</button>`;
function modalHeader(title) {
  return `<div class="modal-top"><h2 id="modal-title">${title}</h2>${closeButton()}</div>`;
}
async function finishChoice() {
  const picker=$('.picker');
  const genres=[...draft];
  picker.inert=true;
  try {
    const [data]=await Promise.all([
      request('preferences',{genres}),
      collectGenres(draft)
    ]);
    accept(data);
    draft=new Set(state.preferences);
    if(!picker.isConnected) return;
    if(!state.current && state.feed.length) accept(await request('card',{}));
    if(!picker.isConnected) return;
    history.replaceState(null,'','#feed');
    window.scrollTo(0,0);
    render();
    revealGame();
    main.focus({preventScroll:true});
  } catch (error) {
    if(picker.isConnected) render();
    throw error;
  }
}
function genreLine(g) {
  const labels=g.store==='steam'?[...new Set([g.genre,...g.store_genres])].slice(0,3):g.genres;
  return `<span class="game-genres">${labels.map(label=>`<span>${esc(label)}</span>`).join('')}</span>`;
}
function launch(g) {
  return `<a class="play-link" href="/play/${g.id}" target="_blank" rel="noopener noreferrer">${g.store==='steam'?icon('steam',19)+'Открыть в Steam':icon('play',16)+'Играть в браузере'}</a>`;
}
function avatar(name) {
  if(!name) return `<span class="avatar">${icon('user',19)}</span>`;
  const tint=[...name].reduce((n,c)=>(n*31+c.codePointAt(0))%360,0);
  return `<span aria-hidden="true" class="avatar named" style="--hue:${tint}">${esc(name[0].toUpperCase())}</span>`;
}
function accountButton(name,quick=false) {
  const active=name===state.user;
  const label=active?'Текущий аккаунт':'Переключиться на';
  return `<button class="${quick?'quick-user':'account-row'}" data-act="switch" data-value="${esc(name)}"
    title="${esc(name)}" aria-label="${label} ${esc(name)}" ${active?'aria-current="true" disabled':''}>
    ${avatar(name)}${quick?'':`<span>${esc(name)}</span>${active?icon('check',18):''}`}</button>`;
}
function menuItems(){
  const accounts=state.accounts.length?`<div class="account-list">${state.accounts.map(name=>accountButton(name)).join('')}</div>`:'';
  return `${accounts}
    <button data-act="auth" data-value="login">${icon(state.user?'plus':'user',18)}${state.user?'Добавить аккаунт':'Войти в профиль'}</button>
    ${!state.user?'<button data-act="auth" data-value="register">'+icon('plus',18)+'Создать аккаунт</button>':''}
    ${state.catalog[0].store==='steam' && state.configured?`<button data-act="import">${icon('steam',18)}Импорт из Steam</button>`:''}
    ${state.configured?`<button data-act="edit-genres">${icon('layers',18)}Любимые жанры</button>`:''}
    ${state.user?`<button data-act="logout">${icon('logout',18)}Выйти из аккаунта</button>`:''}`;
}
function toggleMenu(show){
  $('#account-menu').hidden=!show;
  $('#profile').setAttribute('aria-expanded',String(show));
}
function nav() {
  const page=currentPage();
  const link=(key,label)=>`<a href="#${key}" aria-label="${label}" ${page===key?'aria-current="page"':''} class="nav-link">${label}${key==='collection' && likes().length ? `<span class="like-count">${likes().length}</span>` : ''}</a>`;
  $('#nav').innerHTML=state.configured?link('feed','Подбор')+link('collection','Коллекция'):'';
  const name=state.user;
  const profile=$('#profile');
  profile.setAttribute('aria-label',name?`Профиль ${name}`:'Гостевой профиль');
  profile.innerHTML=`${avatar(name)}<span class="account-name">${esc(name||'Гость')}</span>${icon('chevrondown',16)}`;
  $('#quick-accounts').innerHTML=name?
    state.accounts.slice(1,4).map(n=>accountButton(n,true)).join('')+
    `<button class="quick-add" data-act="auth" data-value="login" title="Добавить аккаунт" aria-label="Добавить аккаунт">${icon('plus',18)}</button>`:'';
  $('#account-menu').innerHTML=menuItems();
  toggleMenu(false);
}
function editGenres(){
  draft=new Set(state.preferences);
  showDialog(genreLibrary(state.genres,draft,true));
  dialog.scrollTop=0;
}
function pageHead(title,trailing='') {
  return `<header class="page-head"><h1>${title}<span>.</span></h1>${trailing}</header>`;
}
// Decorative previews never create impressions or reserve either game's place.
function backs(lane){
  let upcoming;
  if(lane==='baseline'){
    upcoming=[-1,1].map(step=>state.catalog[baselineOffset(step)].id);
  } else {
    const pool=state.feed.filter(id=>id!==state.current && id!==state.trendGame);
    upcoming=lane==='trend'?state.trendNext:pool;
  }
  return upcoming.slice(0,2).map((id,i)=>`<div class="back-card ${i?'right':'left'}" aria-hidden="true">
    <img src="${games[id].art}" draggable="false" alt="" fetchpriority="low">
  </div>`).join('');
}
function baselineOffset(step){
  return (baselineIndex+step+state.catalog.length)%state.catalog.length;
}
function browseControls(){
  return `<div class="browse-controls" role="group" aria-label="Листать каталог">
    <button data-act="browse" data-value="-1" aria-label="Предыдущая игра" aria-keyshortcuts="ArrowLeft">${icon('back',23)}</button>
    <div class="browse-status" aria-live="polite" aria-atomic="true">
      <span class="browse-title">${esc(state.catalog[baselineIndex].title)}</span>
      <b>${baselineIndex+1}</b> / ${state.catalog.length}
    </div>
    <button data-act="browse" data-value="1" aria-label="Следующая игра" aria-keyshortcuts="ArrowRight">${icon('arrow',23)}</button>
  </div>`;
}
function hero(lane) {
  const trend=lane==='trend', baseline=lane==='baseline';
  const id=baseline?state.catalog[baselineIndex].id:trend?state.trendGame:state.current;
  if(!id) {
    if(!trend && state.strictGenres) return `<section class="hero empty"><h2>Нет игр в выбранных жанрах</h2>
      <button class="btn primary" data-act="edit-genres">Выбрать жанры</button></section>`;
    return `<section class="hero empty">${icon('deck',34)}<h2>Нет доступных игр</h2>
      <p>Сохранённые игры доступны в коллекции.</p>
      <a class="btn primary" data-collection="liked" href="#collection">Открыть коллекцию</a></section>`;
  }
  const collected=!baseline && state.reactions[id]==='like';
  const g=games[id], {copy,tone,x}=posterFor(g);
  const size=g.title.length>24?'long':g.title.length>12?'medium':'';
  const metric=trend && state.trendMetric;
  const popularity=metric?.likes ? 'Лайки Playdeck · '+metric.likes :
    metric?.reviews ? metric.reviews.toLocaleString('ru-RU')+' отзывов в Steam' : 'Стартовый рейтинг · демо';
  return `<article class="hero" aria-label="${baseline?'Игра из каталога':trend?'В трендах':'Текущая рекомендация'}" style="--tone:${tone};--focus:${x}%">
    <div class="poster-stack">
      ${backs(lane)}
      <div class="hero-art" data-swipe="${id}">
        <img class="hero-image" src="${g.art}" alt="" draggable="false" fetchpriority="${lane==='feed'?'high':'auto'}">
        <div class="hero-copy">
          ${metric?`<span class="growth">${icon('trend',17)}${popularity}</span>`:''}
          ${genreLine(g)}
          ${collected?`<span class="in-collection">${icon('check',15)}В коллекции</span>`:''}
          <h2 class="hero-title ${size}"><button data-act="details" data-game="${id}">${esc(g.title)}</button></h2>
          <p${g.store==='steam'?' lang="en"':''}>${esc(copy)}</p>
          <div class="hero-links">${launch(g)}<button class="hero-detail" data-act="details" data-game="${id}">Подробнее ${icon('chevron',16)}</button></div>
        </div>
        ${baseline?'':`<span class="signal" aria-hidden="true">${icon('heart',34)}${icon('close',38)}</span>`}
      </div>
    </div>
    ${baseline?browseControls():`<div class="reaction-bar" role="group" aria-label="Оценить игру">
      <button class="vote pass" data-act="skip" data-game="${id}" aria-keyshortcuts="ArrowLeft">${icon('close',23)}${collected?'Пропустить':'Неинтересно'}</button>
      <button class="vote like" data-act="like" data-game="${id}" aria-keyshortcuts="ArrowRight">${icon('heart',20)}Интересно</button>
    </div>`}
  </article>`;
}
function browse(step){
  const lane=$('[data-lane=baseline]');
  if(!lane) return;
  baselineIndex=baselineOffset(step);
  const template=document.createElement('template');
  template.innerHTML=hero('baseline');
  const next=template.content.querySelector('.hero');
  const heroElement=lane.querySelector('.hero');
  const face=next.querySelector('.poster-stack');
  heroElement.style.cssText=next.style.cssText;
  heroElement.querySelector('.poster-stack').replaceWith(face);
  heroElement.querySelector('.browse-status').innerHTML=next.querySelector('.browse-status').innerHTML;
  if(!reduced.matches) face.querySelector('.hero-art').animate([
    {transform:`translateX(${step*5}%) scale(.98)`,opacity:.45},
    {transform:'translateX(0) scale(1)',opacity:1}
  ],{duration:245,easing:'cubic-bezier(.15,.78,.28,1)'});
}
function profileMode() {
  const {mode,groups}=state.recommendation;
  if(mode==='genres') return state.preferences.length?'По жанрам':'Стартовая колода';
  if(mode==='centroid') return 'Один центр';
  return (mode==='multi_turns'?'Чередование':'Multi-Max')+' · '+groups.length+' центра';
}
function rankingControl(){
  if(state.recommendation.method==='fusion') {
    const visuals=state.recommendation.fusion_share && state.recommendation.weights.visual;
    return `<span class="demo-info">Bandit · ${visuals?'SigLIP 2':'Без изображений'}</span>`;
  }
  if(state.recommendation.method==='bandit_plus') return '<span class="demo-info">Game Bandit+ · Steam</span>';
  if(state.recommendation.method!=='adaptive') return state.recommendation.catalog==='steam'?
    '<span class="demo-info">Game Bandit · Steam</span>':'';
  return `<button class="ranking-mode" data-act="ranking-info" aria-haspopup="dialog">
    ${icon('layers',16)}${profileMode()}${icon('info',15)}</button>`;
}
function rankingInfo(){
  const {mode,groups,multiAt,likes:count}=state.recommendation;
  const messages={
    genres:state.preferences.length?'Сначала показываем игры выбранных жанров. Первый лайк поможет подобрать похожие игры.':'Начинаем с порядка каталога. С первым лайком подбор начнёт учитывать сходство игр.',
    centroid:count<multiAt?
      'Сравниваем игры со всеми твоими лайками вместе. После четырёх лайков сможем разделить разные интересы.':
      'Понравившиеся игры пока похожи друг на друга. Когда появится другой интерес, выделим его отдельно.',
    multi_max:'Группируем похожие лайки. Для каждой игры берём её лучшее совпадение с одной из групп.',
    multi_turns:'Каждую третью карточку отдаём интересу, который реже встречался в последних показах. Учитываем, какие игры ещё остались в колоде.'
  };
  const collections=groups.map(ids=>{
    const titles=ids.map(id=>games[id].title);
    const genres=[...new Set(ids.map(id=>games[id].genre))];
    return `<div class="interest-row">
      <img alt="" src="${games[ids[0]].art}">
      <div><h3>${groups.length===1?'Понравившиеся игры':esc(genres.join(' · '))} <small>${ids.length}</small></h3>
      <p>${esc(titles.join(' · '))}</p></div></div>`;
  }).join('');
  showDialog(`<div class="modal-pad ranking-detail">${modalHeader(profileMode())}
    <p class="modal-copy">${messages[mode]}</p>
    ${collections}
    <div class="mode-note">Учитываем жанры, теги и описания. Пропуски снижают оценку похожих игр.</div></div>`);
  dialog.scrollTop=0;
}
function feedPage(){
  const baseline=`<section class="lane" id="baseline" data-lane="baseline" aria-label="Без рекомендаций">
      <header class="lane-head"><h2>Без рекомендаций<span>.</span></h2>
        <span class="demo-info">Все игры в порядке каталога</span>
      </header>
      ${hero('baseline')}
    </section>`;
  if(!state.configured) return `<div class="single-feed catalog-only">${baseline}</div>`;
  const controls=`<div class="deck-tools">
    ${state.preferences.length?`<button data-act="strict" class="strict-switch" role="switch" aria-checked="${state.strictGenres}" aria-label="Только выбранные жанры"><span aria-hidden="true"></span>Только выбранные</button>`:''}
    <button data-act="edit-genres">${icon('settings',17)}Жанры${state.preferences.length?` · ${state.preferences.length}`:''}</button>
  </div>`;
  const periods=`<div class="segmented" role="group" aria-label="Период трендов">${[['day','За сутки'],['week','За неделю']].map(([key,title])=>`<button data-act="period" data-value="${key}" aria-pressed="${state.trendPeriod===key}">${title}</button>`).join('')}</div>`;
  return `<div class="single-feed">
    <section class="lane" data-lane="feed" aria-label="Для тебя">
      <header class="lane-head"><h1>Для тебя<span>.</span></h1>${rankingControl()}${controls}</header>
      ${hero('feed')}
    </section>
    ${state.strictGenres && !state.trendGame?'':`<section class="lane" data-lane="trend" aria-label="Тренды">
      <header class="lane-head"><h2>Тренды<span>.</span></h2>
        <span class="demo-info">По лайкам · при равенстве ${state.catalog[0].store==='steam'?'по отзывам в Steam':'по деморейтингу'}</span>${periods}</header>
      ${hero('trend')}
    </section>`}
    ${baseline}
  </div>`;
}
let observer;
function watchTrend(){
  const el=$('[data-lane=trend] .hero-art');
  if(!el || state.trendShown) return;
  const game=el.dataset.swipe;
  observer=new IntersectionObserver(entries=>{
    if(!el.isConnected || !entries.some(e=>e.intersectionRatio>=.4)) return;
    observer.disconnect();
    request('trend-shown',{game}).then(data=>{
      if(el.isConnected && data.trendGame===game && state.trendGame===game) {
        if(state.nextRound && data.trendShown) notify('Новый круг');
        state.trendShown=data.trendShown;
        state.nextRound=data.nextRound;
      } else if(el.isConnected && state.trendGame===game && data.trendGame!==game && !busy) {
        accept(data);render();
      }
    }).catch(formError);
  },{threshold:.4});
  observer.observe(el);
}
function tile(id) {
  const g=games[id];
  return `<button class="tile" data-act="details" data-game="${id}" aria-label="Подробнее об игре ${esc(g.title)}">
    <span class="tile-art"><img src="${g.art}" alt="" loading="lazy" style="object-position:${posterFor(g).x}% center"></span>
    <span class="tile-copy"><span class="tile-name" title="${esc(g.title)}">${esc(g.title)}</span><span class="tile-meta">${esc(g.platform)}</span></span>
    ${icon('chevron',18)}
  </button>`;
}
const collectionItems=()=>collectionTab==='owned'?state.owned:likes();
function filterCollection(){
  const available=[...new Set(collectionItems().flatMap(id=>games[id].genres))].sort();
  showDialog(`<div class="modal-pad">${modalHeader('Жанры коллекции')}
    <div class="shelf-options">${available.map(genre=>`<button data-act="filter-option" data-value="${esc(genre)}"
      aria-pressed="${collectionGenres.has(genre)}">${esc(genre)}</button>`).join('')}</div>
    <div class="modal-actions"><button class="btn" data-act="clear-filter">Все жанры</button>
    <button class="btn primary" data-act="apply-filter">Готово ${icon('check',16)}</button></div></div>`);
}
function collectionResults(){
  const sections=new Map();
  const term=collectionQuery.trim().toLowerCase();
  for(const id of collectionItems()){
    const g=games[id];
    if(!g.title.toLowerCase().includes(term)) continue;
    const group=collectionGenres.size?g.genres.find(genre=>collectionGenres.has(genre)):g.genre;
    if(!group) continue;
    if(!sections.has(group)) sections.set(group,[]);
    sections.get(group).push(id);
  }
  if(!sections.size) return `<div class="empty"><h2>Ничего не найдено</h2><p>Попробуй другое название${collectionGenres.size?' или сбрось фильтр жанров':''}.</p></div>`;
  return [...sections].map(([genre,ids])=>`<section class="shelf" style="--count:${ids.length}"><h2>${esc(genre)} <span>${ids.length}</span></h2><div class="games-grid">${ids.map(tile).join('')}</div></section>`).join('');
}
function collectionPage() {
  const groups={liked:likes(),owned:state.owned}, items=collectionItems();
  const tabs=state.owned.length?{...collectionTabs,owned:'Из Steam'}:collectionTabs;
  const fromSteam=collectionTab==='owned';
  const importer=`<button class="btn" data-act="import">${icon('steam',17)}Импорт из Steam</button>`;
  const search=`<div class="collection-tools"><button class="collection-filter" data-act="filter-collection" aria-haspopup="dialog">${icon('settings',17)}Жанры${collectionGenres.size?` · ${collectionGenres.size}`:''}</button><label class="collection-search">${icon('search',18)}<input type="search" id="collection-search" aria-label="Поиск по коллекции" placeholder="Найти игру" value="${esc(collectionQuery)}"></label></div>`;
  return pageHead('Коллекция',fromSteam && items.length?importer:'')+
    `<div class="page-tools"><div class="tabs" role="group" aria-label="Раздел коллекции">${Object.entries(tabs).map(([key,label])=>`<button data-act="tab" data-value="${key}" aria-pressed="${collectionTab===key}">${label} <span>${groups[key].length}</span></button>`).join('')}</div>${items.length?search:''}</div>`+
    (items.length?`<div id="collection-results">${collectionResults()}</div>`:
    `<div class="empty">${icon(fromSteam?'steam':'heart',32)}<h2>${fromSteam?'Библиотека Steam пока пуста':'Здесь будут твои игры'}</h2><p>${fromSteam?'Добавь игры по Steam App ID или ссылкам на магазин.':'Нажми «Интересно» в подборе. Мы разложим игры по жанрам.'}</p>${fromSteam?importer:'<a class="btn primary" href="#feed">Перейти к подбору</a>'}</div>`);
}
function render() {
  observer?.disconnect();
  const page=currentPage();
  const entry=page==='start' || page==='genres';
  document.body.dataset.page=page;
  $('.topbar').hidden=entry && !(page==='genres' && state.accounts.length>1);
  const {method,catalog}=state.recommendation;
  const model={adaptive:'Multi',bandit_plus:'Bandit+',game_bandit:'Bandit',fusion:'Fusion'}[method];
  document.title=pages[page]+' · Playdeck Duo'+(catalog==='steam'?` · ${model} · Steam`:
    method==='fusion'?' · Fusion · Яндекс Игры':'');
  if(!$('.topbar').hidden) nav();
  switch(page){
    case 'start': main.innerHTML=titleScreen(state); break;
    case 'genres':
      main.innerHTML=genreScreen(state.genres,draft);
      dealGenres();
      break;
    case 'feed': main.innerHTML=feedPage();watchTrend();break;
    case 'collection': main.innerHTML=collectionPage(); break;
  }
}
function details(id, baseline=false) {
  const g=games[id], steam=g.store==='steam';
  if(!baseline) record('details',id);
  showDialog(`<article class="game-detail">
    <div class="detail-art" style="--tone:${posterFor(g).tone}">
      <img class="detail-image" src="${g.art}" alt="">
      ${closeButton()}
    </div>
    <div class="detail-body">
      <div class="byline">${esc(g.platform)}${steam?' · '+esc(g.developers.join(', '))+' · '+g.year:''}</div>
      <h2 id="modal-title">${esc(g.title)}</h2>
      <p${steam?' lang="en"':''}>${esc(g.description)}</p>
      ${steam?`<p class="steam-summary">${esc(g.store_genres.join(' · '))}</p>
        <p class="steam-summary">${g.positive}% положительных из ${g.review_count.toLocaleString('ru-RU')} отзывов в Steam</p>`:''}

      <div class="game-tags">${(steam?g.tags.slice(0,10):[...new Set([...g.genres,...g.tags])]).map(t=>`<span>${esc(t)}</span>`).join('')}</div>
      <div class="detail-actions">${launch(g)} ${!baseline && state.reactions[id]==='like'?`<button class="save-game" data-act="remove-like" data-game="${id}">Убрать из коллекции</button>`:''}
      </div>
    </div>
  </article>`);
  mountGallery(modal.querySelector('.game-detail'),g);
  dialog.scrollTop=0;
}
function auth(mode='register') {
  const register=mode==='register';
  const title=register?'Регистрация':state.user?'Добавить аккаунт':'Вход в Playdeck';
  const copy=state.user
    ? (register?'У нового аккаунта будут свои жанры и коллекция.':'Войди ещё в один аккаунт. Переключаться можно по аватаркам вверху.')
    : (register?'Твои жанры, ответы и коллекция сохранятся в новом профиле.':'Введи ник и пароль от аккаунта Playdeck.');
  showDialog(`<div class="modal-pad">${modalHeader(title)}<p class="modal-copy">${copy}</p>
    <form class="modal-form" id="auth-form" data-mode="${mode}"><label>Ник<input name="name" required minlength="3" maxlength="32" autocomplete="username"></label>
    <label>Пароль<input type="password" name="password" required minlength="8" maxlength="128" placeholder="От 8 символов" autocomplete="${register?'new-password':'current-password'}"></label>
    <p class="form-error" role="alert"></p><button class="btn primary">${register?'Зарегистрироваться':'Войти'}</button></form>
    <div class="auth-switch">${register?'Уже есть профиль?':'Нет профиля?'} <button class="helper-link" data-act="auth" data-value="${register?'login':'register'}">${register?'Войти':'Зарегистрироваться'}</button></div>
    </div>`);
}
function account(){
  showDialog(`<div class="modal-pad">${modalHeader(esc(state.user||'Профиль'))}<div class="menu-items">${menuItems()}</div></div>`);
}
function resetDialog(){
  showDialog(`<div class="modal-pad">${modalHeader('Сбросить профиль?')}<p class="modal-copy">${state.user?'Этот аккаунт будет удалён вместе с ником и паролем. ':''}Жанры, ответы, коллекция, импорт и журнал этого профиля будут удалены. ${state.accounts.length>1?'Остальные аккаунты сохранятся.':'Следующий подбор начнётся с чистого гостевого профиля.'}</p>
    <div class="modal-actions"><button class="btn" data-act="edit-genres" autofocus>Отмена</button><button class="btn danger" data-act="reset">Сбросить полностью</button></div></div>`);
}

function importDialog() {
  const lookup=state.steamLookup && state.user;
  showDialog(`<div class="modal-pad">${modalHeader('Импорт из Steam')}
    <p class="modal-copy">Совпадения попадут в «Интересные» и повлияют на подбор. Твои прошлые ответы сохранятся.</p>
    <form id="import-form" class="modal-form">
      <a class="helper-link" href="https://store.steampowered.com/dynamicstore/userdata/" target="_blank" rel="noopener noreferrer">Открыть мои данные в Steam ↗</a>
      <label>${lookup?'Свой SteamID64 для открытой библиотеки или список игр':'Войди в Steam и вставь список с открывшейся страницы'}
      <textarea name="ids" required maxlength="2000000" placeholder="${lookup?'SteamID64, ':''}JSON, App ID или ссылки на игры"></textarea></label>
      <small>Из JSON отправим только номера игр из каталога. Пароль Steam не нужен.</small>
      <p class="form-error" role="alert"></p><div class="result" role="status"></div>
      <button class="btn primary">${icon('import',16)}Импортировать</button>
    </form></div>`);
}
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
function moveOut(face,like,offset) {
  const box=face.parentElement.getBoundingClientRect();
  const link=$('#nav [href="#collection"]').getBoundingClientRect();
  const inView=link.top>=0 && link.bottom<box.top;
  const x=inView?link.left+link.width/2-box.left-box.width/2:0;
  const y=inView?link.top+link.height/2-box.top-box.height/2:-box.height*.9;
  const fling=-Math.max(box.width*.95,innerWidth*.62);
  const start=`translate3d(${offset}px,0,0) rotate(${offset*.026}deg) scale(1)`;
  // Keep the departing cover opaque until the new title is fully uncovered.
  const frames=like?[
    {transform:start,opacity:1},
    {transform:`translate3d(${offset*.6+x*.16}px,${y*.2}px,0) rotate(0deg) scale(.86)`,offset:.24,opacity:1},
    {transform:`translate3d(${x*.84}px,${y*.82}px,0) rotate(0deg) scale(.24)`,offset:.8,opacity:1},
    {transform:`translate3d(${x}px,${y}px,0) rotate(0deg) scale(.065)`,opacity:0}
  ]:[
    {transform:start,opacity:1},
    {transform:`translate3d(${offset*.75+fling*.25}px,1%,0) rotate(-5deg) scale(.98)`,opacity:1,offset:.36},
    {transform:`translate3d(${fling*.8}px,10%,0) rotate(-12deg) scale(.94)`,opacity:1,offset:.83},
    {transform:`translate3d(${fling}px,16%,0) rotate(-15deg) scale(.93)`,opacity:0}
  ];
  const slide=face.animate(frames,{duration:like?395:340,easing:'cubic-bezier(.36,.03,.36,1)',fill:'forwards'});
  const copy=face.querySelector('.hero-copy').animate([{opacity:1},{opacity:0}],{duration:like?130:190,fill:'forwards'});
  return {finished:Promise.all([slide.finished,copy.finished]),cancel(){slide.cancel();copy.cancel();}};
}
async function dealUnderneath(stack,lane) {
  // The response can reorder the games. Place the actual new face behind
  // the outgoing one without replacing the controls midway through a gesture.
  const template=document.createElement('template');
  template.innerHTML=hero(lane);
  const next=template.content.querySelector('.hero-art');
  if(!next) return;
  const style=template.content.querySelector('.hero').style;
  next.style.setProperty('--tone',style.getPropertyValue('--tone'));
  next.style.setProperty('--focus',style.getPropertyValue('--focus'));
  next.inert=true;
  next.setAttribute('aria-hidden','true');
  next.removeAttribute('data-swipe');
  next.classList.add('incoming');
  const covers=[...template.content.querySelectorAll('.back-card')];
  stack.append(...covers,next);
  for(const cover of covers) cover.animate([{opacity:0},{opacity:1}],{duration:220,fill:'both'});
  await next.querySelector('img').decode().catch(()=>{});
  if(!stack.isConnected) return;
  const deal=next.animate([
    {transform:'translate3d(0,3%,0) scale(.92)',opacity:.45},
    {transform:'translate3d(0,0,0) scale(1)',opacity:1}
  ],{duration:280,easing:'cubic-bezier(.2,.72,.24,1)',fill:'both'});
  await deal.finished;
}
async function reaction(kind,id,lane,offset=0){
  if(currentPage()!=='feed' || !state.configured || !id || (lane==='trend'?state.trendGame:state.current)!==id) return;
  const face=$(`[data-lane=${lane}] [data-swipe]`);
  if(!face || face.dataset.swipe!==id) return;
  const stack=face.parentElement, like=kind==='like';
  const added=like && state.reactions[id]!=='like';
  const exit=!reduced.matches && moveOut(face,like,offset);
  try {
    let data=await request(state.supportsSwipe?'swipe':'react',{kind,game:id,lane});
    if(!state.supportsSwipe && !data.current && data.feed.length && currentPage()==='feed') {
      data=await request('card',{});
    }
    accept(data);
    if(exit && face.isConnected) await Promise.all([exit.finished,dealUnderneath(stack,lane)]);
    if(!face.isConnected) {await present();return;}
    render();
    if(data.roundStarted) notify(added?'Добавлено · Все игры просмотрены · Новый круг':'Все игры просмотрены · Новый круг');
    else if(added) notify('Добавлено в коллекцию');
    if(added){
      if(!reduced.matches) $('.like-count')?.animate([
        {transform:'scale(1)'},{transform:'scale(1.38)'},{transform:'scale(1)'}
      ],{duration:265,easing:'ease-out'});
    }
  } finally {
    if(exit) exit.cancel();
    stack.querySelector('.incoming')?.remove();
  }
}
function parseSteam(text) {
  text=text.trim();
  if(text.startsWith('{') || text.startsWith('[')){
    let apps;
    try {
      const obj=JSON.parse(text);
      apps=Array.isArray(obj)?obj:obj.rgOwnedApps ?? obj.response?.games;
    } catch {}
    if(!Array.isArray(apps)) throw new Error('Вставь JSON целиком или перечисли App ID игр.');
    if(!apps.length) throw new Error('Список пуст. Проверь вход в Steam в этом браузере.');
    const ids=[...new Set(apps.map(app=>String(app?.appid ?? app)).filter(app=>games['steam-'+app]))];
    if(!ids.length) throw new Error('Совпадений с каталогом нет.');
    return {ids};
  }
  if(/^(?:https:\/\/steamcommunity\.com\/profiles\/)?7656\d{13}\/?$/.test(text)){
    if(!state.steamLookup) throw new Error('Импорт по SteamID не настроен. Вставь JSON из Steam.');
    if(!state.user) throw new Error('Для импорта по SteamID войди в аккаунт Playdeck.');
    return {steamId:text};
  }
  const tokens=text.trim().split(/[\s,;]+/).filter(Boolean);
  const ids=tokens.map(token=>{
    if(/^\d{1,12}$/.test(token)) return token;
    try {
      const url=new URL(token);
      const m=url.pathname.match(/^\/app\/(\d{1,12})(?:\/|$)/);
      if(url.hostname==='store.steampowered.com' && /^https?:$/.test(url.protocol) && m) return m[1];
    } catch {}
    throw new Error('Введи Steam App ID или ссылку на игру в магазине Steam.');
  });
  return {ids};
}
function filterGenres(input) {
  const normalize=s=>s.trim().toLowerCase().replaceAll('ё','е');
  const term=normalize(input.value);
  const cards=modal.querySelectorAll('.library-grid .genre-card');
  for(const card of cards) card.hidden=!normalize(card.dataset.genre).includes(term);
  modal.querySelector('[data-act=clear-search]').hidden=!input.value;
  modal.querySelector('.no-genres').hidden=!!modal.querySelector('.genre-card:not([hidden])');
}
function clearSearch() {
  const input=$('#genre-search');
  input.value='';
  filterGenres(input);
  input.focus({preventScroll:true});
}
function formError(error) {
  const msg=dialog.open && dialog.querySelector('.form-error');
  if(msg) msg.textContent=error.message;
  else notify(error.message);
}
async function safely(action) {
  if(busy) return;
  busy=true;
  try {await action();} catch(e) {formError(e);} finally {busy=false;}
}
async function openAccount(path,body) {
  const data=await request(path,body);
  const stayInCollection=path==='switch' && currentPage()==='collection';
  accept(data);
  accountChanges?.postMessage('changed');
  collectionTab='liked';
  collectionQuery='';
  collectionGenres.clear();
  baselineIndex=0;
  draft=new Set(state.preferences);
  dismiss();
  const next=state.configured?(stayInCollection?'collection':'feed'):(state.user?'genres':'start');
  history.replaceState(null,'','#'+next);
  window.scrollTo(0,0);
  await present();
  notify(state.user?'Активный аккаунт · '+state.user:'Открыт новый гостевой профиль');
}
async function act(button) {
  const {act:action,game:id,value}=button.dataset;
  switch(action) {
    case 'details': details(id,!!button.closest('#baseline'));break;
    case 'browse': browse(Number(value));break;
    case 'edit-genres': editGenres();break;
    case 'strict':
      await change('preferences',{genres:state.preferences,strictGenres:!state.strictGenres});
      $('[data-act=strict]')?.focus({preventScroll:true});
      break;
    case 'ranking-info': rankingInfo();break;
    case 'apply-library':
      await change('preferences',{genres:[...draft]});
      dismiss();
      break;
    case 'remove-like':
      await change('remove-like',{game:id});
      dismiss();notify('Убрано из коллекции');break;
    case 'like': case 'skip': await reaction(action,id,button.closest('[data-lane]').dataset.lane); break;
    case 'begin': location.hash='genres'; break;
    case 'open-deck': showDialog(genreLibrary(state.genres,draft)); break;
    case 'clear-search': clearSearch(); break;
    case 'genre': {
      const genre=button.dataset.genre;
      if(draft.has(genre)) draft.delete(genre); else draft.add(genre);
      if(dialog.open) button.setAttribute('aria-pressed',String(draft.has(genre)));
      else refreshHand(draft);
      break;
    }
    case 'apply-genres': await finishChoice(); break;
    case 'period': if(value!==state.trendPeriod) await change('period',{period:value});break;
    case 'filter-collection': filterCollection();break;
    case 'filter-option':
      button.setAttribute('aria-pressed',String(button.getAttribute('aria-pressed')!=='true'));
      break;
    case 'clear-filter': case 'apply-filter':
      collectionGenres.clear();
      if(action==='apply-filter') modal.querySelectorAll('.shelf-options [aria-pressed=true]').forEach(b=>collectionGenres.add(b.dataset.value));
      dismiss();render();break;
    case 'tab': collectionTab=value;collectionQuery='';collectionGenres.clear();render();break;
    case 'auth': auth(value);break;
    case 'account': account();break;
    case 'confirm-reset': resetDialog();break;
    case 'reset': await openAccount('reset',{confirm:true});break;
    case 'switch': await openAccount('switch',{name:value});break;
    case 'close': dismiss();break;
    case 'import': importDialog();break;
    case 'logout': await openAccount('logout',{});break;
    case 'retry': location.reload();break;
  }
}
document.addEventListener('click',event=>{
  if(!event.target.closest('#profile')) toggleMenu(false);
  if(event.target.closest('[data-collection=liked]')) {collectionTab='liked';collectionQuery='';}
  const link=event.target.closest('[data-out]');
  if(link) record('store_open',link.dataset.out);
  const steam=event.target.closest('[data-steam-launch]');
  if(steam) record('launch_click',steam.dataset.steamLaunch);
  const button=event.target.closest('[data-act]');
  if(button) safely(()=>act(button));
});
document.addEventListener('submit',event=>{
  const form=event.target;
  if(!['auth-form','import-form'].includes(form.id)) return;
  event.preventDefault();
  safely(async()=>{
    form.querySelector('.form-error').textContent='';
    const data=new FormData(form);
    if(form.id==='auth-form') {
      await openAccount(form.dataset.mode,Object.fromEntries(data));
    } else {
      const payload=parseSteam(data.get('ids'));
      const submit=form.querySelector('button[type=submit],button.primary');
      submit.disabled=true;
      let res;
      try {res=await change('import',payload);}
      finally {submit.disabled=false;}
      form.reset();
      const box=form.querySelector('.result');
      box.textContent=`Добавлено игр — ${res.imported}. Уже в библиотеке — ${res.matched-res.imported}.`+
        (res.outside || res.unmatched?` Вне каталога — ${res.outside || res.unmatched}.`:'');
      if(res.matched) {
        const link=document.createElement('a');
        link.className='helper-link';
        link.href='#collection';link.textContent='Открыть коллекцию';
        link.addEventListener('click',()=>{collectionTab='owned';collectionQuery='';collectionGenres.clear();dismiss();render();});
        box.append(document.createElement('br'),link);
      }
    }
  });
});
$('#profile').addEventListener('click',()=>toggleMenu($('#account-menu').hidden));
document.addEventListener('focusin',event=>{
  if(!event.target.closest('.nav-tools')) toggleMenu(false);
});
main.addEventListener('input',event=>{
  if(event.target.id!=='collection-search') return;
  collectionQuery=event.target.value;
  $('#collection-results').innerHTML=collectionResults();
});
dialog.addEventListener('click',event=>{if(event.target===dialog){const r=dialog.getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)dismiss();}});
dialog.addEventListener('input',event=>{
  if(event.target.id==='genre-search') filterGenres(event.target);
});
dialog.addEventListener('keydown',galleryKeys);
dialog.addEventListener('keydown',event=>{
  if(event.key==='Escape' && $('#genre-search')?.value) {
    event.preventDefault();
    clearSearch();
  }
});
dialog.addEventListener('close',()=>{
  if(dialog.open) return;
  if(modal.querySelector('.library[data-editing=false]') && currentPage()==='genres') refreshHand(draft);
  modal.replaceChildren();
});
document.addEventListener('keydown',event=>{
  if(currentPage()==='start' && !dialog.open && event.key==='Enter' && !event.repeat && event.target===document.body) {
    document.querySelector('.play-start')?.click();
    return;
  }
  if(!$('#account-menu').hidden){
    if(event.key==='Escape'){toggleMenu(false);$('#profile').focus();}
    return;
  }
  if(!state || dialog.open || currentPage()!=='feed' || event.repeat || event.metaKey || event.ctrlKey || event.altKey || /INPUT|TEXTAREA|SELECT/.test(event.target.tagName)) return;
  if(['ArrowLeft','ArrowRight'].includes(event.key)) {
    const visible=el=>{const r=el.getBoundingClientRect();return Math.max(0,Math.min(innerHeight,r.bottom)-Math.max(0,r.top));};
    const focused=event.target.closest('.lane')?.querySelector('[data-swipe]');
    const art=focused && visible(focused)>focused.clientHeight*.5?focused:
      [...main.querySelectorAll('[data-swipe]')].sort((a,b)=>visible(b)-visible(a))[0];
    if(!art || !visible(art)) return;
    event.preventDefault();
    const lane=art.closest('[data-lane]').dataset.lane;
    const right=event.key==='ArrowRight';
    safely(()=>lane==='baseline'?browse(right?1:-1):reaction(right?'like':'skip',art.dataset.swipe,lane));
  }
});
let drag;
const tapSlop=10;
function isSwipe(dx,dy,threshold){
  return Math.abs(dx)>=threshold && Math.abs(dx)>Math.abs(dy)*1.25;
}
main.addEventListener('pointerdown',e=>{
  const art=e.target.closest('[data-swipe]');
  if(!art || !e.isPrimary || e.button!==0 || busy) return;
  if(e.target.closest('button,a') && !e.target.closest('.hero-title')) return;
  const threshold=Math.max(24,Math.min(36,Math.round(art.clientWidth*.07)));
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,art,threshold,moved:false};
  art.setPointerCapture(e.pointerId);
});
main.addEventListener('pointermove',e=>{
  if(!drag || drag.id!==e.pointerId) return;
  const {x,y,art,threshold}=drag,dx=e.clientX-x,dy=e.clientY-y;
  if(Math.hypot(dx,dy)>=tapSlop) drag.moved=true;
  if(Math.abs(dx)<6 || Math.abs(dx)<Math.abs(dy)){
    art.style.removeProperty('transform');
    delete art.dataset.direction;
    return;
  }
  // Show the reaction only when releasing now would commit it.
  art.dataset.direction=art.closest('#baseline')?'browse':
    !isSwipe(dx,dy,threshold)?'pending':dx>0?'like':'skip';
  if(!reduced.matches) art.style.transform=`translate3d(${dx}px,0,0) rotate(${dx*.026}deg)`;
});
function release(e){
  if(!drag || drag.id!==e.pointerId) return;
  const {art,x,y,moved,threshold}=drag,dx=e.clientX-x,dy=e.clientY-y;
  drag=null;
  delete art.dataset.direction;
  art.style.removeProperty('transform');
  if(e.type!=='pointerup') return;
  if(!moved && Math.hypot(dx,dy)<tapSlop){
    art.querySelector('.hero-detail').click();
    return;
  }
  if(isSwipe(dx,dy,threshold)){
    const lane=art.closest('[data-lane]').dataset.lane;
    safely(()=>lane==='baseline'?browse(dx<0?1:-1):reaction(dx>0?'like':'skip',art.dataset.swipe,lane,dx));
  }
}
for(const type of ['pointerup','pointercancel','lostpointercapture']) main.addEventListener(type,release);
window.addEventListener('hashchange',()=>{
  if(!state) return;
  toggleMenu(false);
  dismiss();
  $('#toast').classList.remove('show');
  draft=new Set(state.preferences);
  present().then(scrollToLane).catch(formError);
});
function scrollToLane(){
  if(location.hash==='#baseline' && $('#baseline')) $('#baseline').scrollIntoView({block:'start'});
  else window.scrollTo(0,0);
}
async function init() {
  try {
    const data=await request('state');
    accept(data); draft=new Set(state.preferences);
    if(data.catalog[0]?.store==='steam') {
      steamCovers();
      await loadScreenshots();
      document.body.classList.add('steam-catalog');
    }
    if(!state.configured && location.hash==='#feed') accept(await request('preferences',{genres:[]}));
    record('visit');await present();
    if(location.hash==='#baseline') scrollToLane();

  } catch(e) {
    main.innerHTML=`<div class="empty"><h2>Колоду не удалось загрузить</h2><p>${esc(e.message)}</p><button class="btn" data-act="retry">Повторить</button></div>`;
  }
}
accountChanges?.addEventListener('message',()=>{
  // The session cookie is shared by tabs. Never leave another profile's draft on screen.
  history.replaceState(null,'',location.pathname+location.search);
  location.reload();
});
init();

