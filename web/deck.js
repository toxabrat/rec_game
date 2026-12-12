import {icon} from './icons.js';

const covers = {
  'Головоломки':['yandex-383850',50], 'Стратегии':['yandex-416027',55],
  'Аркады':['yandex-384131',50], 'Гонки':['yandex-207425',50],
  'Карточные':['yandex-96447',50], 'Викторины':['yandex-507569',50],
  'Спорт':['yandex-526227',50]
};
const handSize = 7;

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

function genreScreen(genres, draft) {
  const slots=genres;
  return `<section class="picker entry-screen">
    <div class="picker-heading"><h1>Чего хочется<span>?</span></h1></div>
    <div class="tableau">
      <div class="hand" role="group" aria-label="Любимые жанры">
        ${slots.map((g,i)=>genreCard(g,draft.has(g),i)).join('')}
      </div>
    </div>
    <div class="choice-footer">
      <button class="arcade" data-act="apply-genres">Продолжить ${icon('arrow',22)}</button>
    </div>
  </section>`;
}

function genreLibrary(genres,draft,editing=false) {
  const ordered=genres;
  return `<section class="library" data-editing="${editing}">
    <h2 id="modal-title">Все жанры<span>.</span></h2>
    <div class="genre-search">
      ${icon('search',19)}
      <input type="search" id="genre-search" autocomplete="off" spellcheck="false"
        placeholder="Поиск по названию" aria-label="Поиск по названию жанра" aria-controls="genre-results">
      <button data-act="clear-search" aria-label="Очистить поиск" hidden>${icon('close',18)}</button>
    </div>
    <div class="library-grid" role="group" id="genre-results" aria-labelledby="modal-title">
      ${ordered.map(g=>genreCard(g,draft.has(g))).join('')}
      <p class="no-genres" role="status" hidden>Такого жанра пока нет</p>
    </div>
    <div class="library-footer">
      ${editing?'<button class="reset-link" data-act="confirm-reset">Сбросить профиль</button>':''}
      <button class="arcade" data-act="${editing?'apply-library':'close'}">Готово ${icon('check',20)}</button>
    </div>
  </section>`;
}

function refreshHand(draft) {
  const hand=document.querySelector('.hand');
  if(!hand) return;
  for(const card of hand.children) {
    card.setAttribute('aria-pressed',String(draft.has(card.dataset.genre)));
  }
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
  const motions=[];
  picker.querySelectorAll('.picker-heading,.choice-footer').forEach(el=>{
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

