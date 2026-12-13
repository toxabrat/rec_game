import {icon} from './icons.js';

let covers = {
  'Головоломки':['yandex-383850',50], 'Стратегии':['yandex-416027',55],
  'Аркады':['yandex-384131',50], 'Гонки':['yandex-207425',50],
  'Карточные':['yandex-96447',50], 'Викторины':['yandex-507569',50],
  'Спорт':['yandex-526227',50]
};
const handSize = 7;

// Use text-free library artwork from the same games that are in the feed.
export function steamCovers() {
  const picks = {
    RPG:[292030,61], Racing:[1551360,66], Shooter:[730,79], Adventure:[1174180,76],
    Strategy:[289070,44], Puzzle:[620,49], Survival:[264710,38], Platformer:[367520,75],
    Simulation:[413150,6], Roguelike:[1145360,50], Action:[1593500,52],
    Horror:[2050650,13], Fighting:[1778820,15], 'Open World':[1091500,66],
    // Extra store genres available when filtering a collection.
    Casual:[477160,50], 'Early Access':[3241660,58], 'Free To Play':[440,55],
    Indie:[105600,58], 'Massively Multiplayer':[578080,56], Sports:[690790,60]
  };
  covers=Object.fromEntries(Object.entries(picks).map(([label,[id,x]])=>[label,['steam200/'+id,x]]));
}

function poster(genre, className='') {
  const [id,x]=covers[genre];
  return `<img class="${className}" alt="" draggable="false" src="/assets/${id}.jpg" style="object-position:${x}% 50%">`;
}
const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
function titleScreen({configured,user}) {
  const fan=Object.keys(covers).slice(0,3).map(g=>poster(g,'title-card')).join('');
  return `<section class="intro entry-screen" aria-label="Playdeck">
    <div class="intro-center">
      <div class="brand-fan" aria-hidden="true">${fan}</div>
      <h1 aria-label="Playdeck">playdeck<span>.</span></h1>
      <p class="slogan">Найди, во что сыграть дальше</p>
      ${user && configured
        ? `<a class="arcade play-start" href="#feed">Продолжить ${icon('arrow',27)}</a>`
        : `<button class="arcade play-start" data-act="begin">Начать ${icon('arrow',27)}</button>`}
      ${user
        ? '<button class="under-button" data-act="account">Мой профиль</button>'
        : '<button class="under-button" data-act="auth" data-value="login">Войти</button>'}
    </div>
  </section>`;
}
// Retain selected slots. A new pick can only displace an unselected poster.
function arrangeHand(hand, draft) {
  const slots=[...hand];
  for(const genre of draft) {
    if(slots.includes(genre)) continue;
    let index=slots.length-1;
    while(index>=0 && draft.has(slots[index])) index--;
    if(index<0) break;
    slots[index]=genre;
  }
  return {slots, extra:[...draft].filter(g=>!slots.includes(g))};
}

function genreCard(genre, selected, index) {
  const offset=index===undefined ? 0 : (index-(handSize-1)/2)/((handSize-1)/2);
  return `<button type="button" class="genre-card" aria-pressed="${selected}" data-act="genre"
      data-genre="${genre}" aria-label="${genre}" style="--tilt:${offset*5}deg;--arc:${offset*offset}">
    <span class="face">
      ${poster(genre)}
      <span class="chosen">${icon('check',19)}</span>
      <span class="genre-label">${genre}</span>
    </span>
  </button>`;
}

function stackCover(extra) {
  const [front,middle,back]=extra.slice(-3).reverse();
  return `<span class="stack-art" aria-hidden="true">
    <span class="stack-back">${back?poster(back):''}</span>
    <span class="stack-back">${middle?poster(middle):''}</span>
    <span class="stack-front">${front?poster(front):''}
      <span class="stack-symbol">${extra.length ? '+'+extra.length : icon('plus',26)}</span>
    </span>
  </span>
  <span class="stack-title">Все жанры</span>`;
}

function genreScreen(genres, draft) {
  const {slots,extra}=arrangeHand(genres.slice(0,handSize),draft);
  return `<section class="picker entry-screen">
    <div class="picker-heading"><h1>Чего хочется<span>?</span></h1></div>
    <div class="tableau">
      <div class="hand" role="group" aria-label="Любимые жанры">
        ${slots.map((g,i)=>genreCard(g,draft.has(g),i)).join('')}
      </div>
      ${genres.length>handSize?`<button class="more-deck" data-act="open-deck" aria-haspopup="dialog"
          data-extra="${extra.length}" title="${extra.join(', ')}">${stackCover(extra)}</button>`:''}
    </div>
    <div class="choice-footer">
      <button class="arcade" data-act="apply-genres"><span>${draft.size?'Продолжить':'Пропустить'}</span> ${icon('arrow',22)}</button>
    </div>
  </section>`;
}

function genreLibrary(genres,draft,mode='start') {
  const collection=mode==='collection';
  const apply={start:'close',profile:'apply-library',collection:'apply-filter'}[mode];
  return `<section class="library" data-mode="${mode}">
    <h2 id="modal-title">${collection?'Жанры коллекции':'Все жанры'}<span>.</span></h2>
    <div class="genre-search">
      ${icon('search',19)}
      <input type="search" id="genre-search" autocomplete="off" spellcheck="false"
        placeholder="Поиск по названию" aria-label="Поиск по названию жанра" aria-controls="genre-results">
      <button data-act="clear-search" aria-label="Очистить поиск" hidden>${icon('close',18)}</button>
    </div>
    <div class="library-grid" role="group" id="genre-results" aria-labelledby="modal-title">
      ${genres.map(g=>genreCard(g,draft.has(g))).join('')}
      <p class="no-genres" role="status" hidden>Такого жанра пока нет</p>
    </div>
    <div class="library-footer">
      ${collection?'<button class="reset-link" data-act="clear-filter">Все жанры</button>':''}
      ${mode==='profile'?'<button class="reset-link" data-act="confirm-reset">Сбросить профиль</button>':''}
      <button class="arcade" data-act="${apply}">Готово ${icon('check',20)}</button>
    </div>
  </section>`;
}

function refreshHand(draft) {
  const hand=document.querySelector('.hand');
  if(!hand) return;
  document.querySelector('[data-act=apply-genres] span').textContent=draft.size?'Продолжить':'Пропустить';
  const cards=[...hand.children];
  const {slots,extra}=arrangeHand(cards.map(el=>el.dataset.genre),draft);
  const deck=document.querySelector('.more-deck');
  if(deck) {
    deck.dataset.extra=String(extra.length);
    deck.title=extra.join(', ');
    deck.innerHTML=stackCover(extra);
  }
  const incoming=[];
  cards.forEach((card,i)=>{
    const g=slots[i];
    if(card.dataset.genre===g) {
      card.setAttribute('aria-pressed',String(draft.has(g)));
      return;
    }
    const focused=document.activeElement===card;
    card.outerHTML=genreCard(g,true,i);
    const next=hand.children[i];
    if(focused) next.focus({preventScroll:true});
    incoming.push(next);
  });
  if(!incoming.length || !deck || reduced.matches) return;
  const source=deck.querySelector('.stack-front').getBoundingClientRect();
  incoming.forEach((next,index)=>{
    const target=next.querySelector('.face').getBoundingClientRect();
    const dx=source.left+source.width/2-target.left-target.width/2;
    const dy=source.top+source.height/2-target.top-target.height/2;
    next.animate([
      {transform:`translate(${dx}px,${dy}px) rotate(13deg) scale(.5)`,opacity:.1},
      {transform:`translate(${dx*.56}px,${dy*.52-42}px) rotate(-8deg) scale(.92)`,opacity:1,offset:.46},
      {transform:'none'}
    ],{duration:420,delay:index*36,easing:'cubic-bezier(.15,.74,.27,1.08)',fill:'backwards'});
  });
}

// The slot owns the deal animation. Its inner face can lift independently on tap.
function dealGenres() {
  if(reduced.matches) return;
  const hand=document.querySelector('.hand');
  const bounds=hand.parentElement.getBoundingClientRect();
  const cx=bounds.left+bounds.width/2;
  const cy=bounds.top+bounds.height/2;
  [...hand.children].forEach((slot,i)=>{
    const b=slot.getBoundingClientRect();
    const dx=cx-b.left-b.width/2;
    const dy=cy-b.top-b.height/2;
    const pose=getComputedStyle(slot).transform;
    slot.animate([
      {transform:`translate(${dx}px,${dy+65}px) rotate(-10deg) scale(.8)`,opacity:0},
      {transform:`translate(${dx*.9}px,${dy*.9+25}px) rotate(-6deg) scale(.93)`,opacity:1,offset:.21},
      {transform:pose,opacity:1}
    ],{duration:480,delay:i*42,easing:'cubic-bezier(.15,.83,.3,1.08)',fill:'backwards'});
  });
}

async function collectGenres(draft) {
  if(reduced.matches) return;
  const picker=document.querySelector('.picker');
  const slots=[...picker.querySelectorAll('.genre-card')];
  const chosen=slots.filter(el=>draft.has(el.dataset.genre));
  const stack=chosen.length ? chosen : [...slots];
  const source=picker.querySelector('.stack-front')?.getBoundingClientRect();
  const bounds=slots[0].getBoundingClientRect();
  // Give each selected card in the side pile its own flight to the centre.
  for(const genre of draft) {
    if(!source || chosen.some(el=>el.dataset.genre===genre)) continue;
    picker.insertAdjacentHTML('beforeend',genreCard(genre,true));
    const extra=picker.lastElementChild;
    extra.classList.add('flight');
    extra.setAttribute('aria-hidden','true');
    Object.assign(extra.style,{
      position:'fixed',width:bounds.width+'px',height:bounds.height+'px',
      left:source.left+(source.width-bounds.width)/2+'px',
      top:source.top+(source.height-bounds.height)/2+'px'
    });
    slots.push(extra);
    stack.push(extra);
  }
  const motions=[];
  picker.querySelectorAll('.picker-heading,.choice-footer,.more-deck').forEach(el=>{
    motions.push(el.animate([{opacity:1},{opacity:0}],{duration:170,fill:'forwards'}));
  });
  const centerX=document.documentElement.clientWidth/2;
  const centerY=window.innerHeight/2;
  slots.forEach((slot,i)=>{
    slot.getAnimations().forEach(motion=>motion.cancel());
    const index=stack.indexOf(slot);
    const face=slot.querySelector('.face');
    const box=face.getBoundingClientRect();
    const dx=centerX-box.left-box.width/2;
    const dy=centerY-box.top-box.height/2;
    const start=slot.classList.contains('flight') ? 'rotate(8deg) scale(.5)' : 'none';
    if(index===-1){
      motions.push(slot.animate([
        {transform:start,opacity:1},
        {transform:`translateY(45vh) rotate(${(i-3)*7}deg) scale(.83)`,opacity:0}
      ],{duration:300,easing:'cubic-bezier(.5,0,.8,.36)',fill:'forwards'}));
      return;
    }
    const spread=index-(stack.length-1)/2;
    const gather=`translate(${dx+spread*10}px,${dy}px) rotate(${spread*5}deg) scale(1.12)`;
    slot.style.zIndex=String(20+index);
    motions.push(slot.animate([
      {transform:start,offset:0,easing:'cubic-bezier(.31,-.1,.12,1)'},
      {transform:gather,offset:.61,easing:'ease-out'},
      {transform:`translate(${dx}px,${dy}px) scale(1.06)`,offset:.78,easing:'ease-in'},
      {transform:`perspective(850px) translate(${dx}px,${dy}px) rotateY(89deg) scale(1.25)`,offset:1}
    ],{duration:620,delay:index*Math.min(36,250/stack.length),fill:'both'}));
  });
  await Promise.allSettled(motions.map(motion=>motion.finished));
}

function revealGame() {
  if(reduced.matches) return;
  const hero=document.querySelector('.hero');
  if(!hero) return;
  hero.animate([
    {transform:'perspective(1300px) rotateY(-87deg) scale(.56)',opacity:.5},
    {transform:'perspective(1300px) rotateY(2deg) scale(1.015)',opacity:1,offset:.79},
    {transform:'none',opacity:1}
  ],{duration:395,easing:'cubic-bezier(.2,.8,.26,1)'});
}

export {titleScreen, genreScreen, genreLibrary, refreshHand, dealGenres, collectGenres, revealGame};

