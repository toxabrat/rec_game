import {icon} from './icons.js';

// Keep media outside the recommendation features and the per-vote state payload.
let manifest = {};
export async function loadScreenshots() {
  try {
    const response = await fetch('/steam-shots.json');
    if (response.ok) manifest = await response.json();
  } catch {
    // The existing cover and description still work if media is unavailable.
  }
}

function shotsFor(game) {
  return game.store === 'steam' ? manifest[game.source_id] || [] : [];
}

export function mountGallery(article, game) {
  const sources = shotsFor(game);
  if (!sources.length) return;
  const dialog = article.closest('dialog');
  const stage = article.querySelector('.detail-art');
  const cover = stage.querySelector('.detail-image');
  const preview = i => '/assets/shots/' + game.source_id + '-' + (i + 1) + '.jpg';
  article.classList.add('with-gallery');
  stage.setAttribute('role','group');
  stage.setAttribute('aria-label','Скриншоты игры');
  cover.insertAdjacentHTML('afterend', `
    <button class="shot-frame" aria-label="Увеличить скриншот">
      <img class="shot-preview" draggable="false" alt="">
      <span class="shot-expand">${icon('expand',18)}</span>
    </button>
    <button class="shot-arrow shot-left" aria-label="Предыдущий скриншот" aria-keyshortcuts="ArrowLeft">${icon('chevron',22)}</button>
    <button class="shot-arrow shot-right" aria-label="Следующий скриншот" aria-keyshortcuts="ArrowRight">${icon('chevron',22)}</button>
    <span class="shot-count" aria-live="polite" aria-atomic="true"></span>`);
  stage.insertAdjacentHTML('afterend', `
    <div class="shot-strip" role="group" aria-label="Выбрать скриншот">
      ${sources.map((_,i)=>`<button aria-label="Скриншот ${i+1}"><img src="${preview(i)}" draggable="false" alt=""></button>`).join('')}
    </div>`);
  const frame = stage.querySelector('.shot-frame');
  const low = frame.querySelector('.shot-preview');
  const full = frame.querySelector('.shot-expand');
  const counter = stage.querySelector('.shot-count');
  const thumbs = [...article.querySelectorAll('.shot-strip button')];
  let index = 0, pending, pointer;

  function select(next) {
    index = (next + sources.length) % sources.length;
    thumbs.forEach((thumb,i) => thumb.setAttribute('aria-pressed',String(i===index)));
    counter.textContent = (index+1) + ' / ' + sources.length;
    low.alt = game.title + ' — скриншот ' + (index+1);
    low.src = preview(index);
    // Swap only the active frame to full resolution. A failed or late download
    // must not replace the current preview or move the strip.
    frame.querySelector('.shot-hd')?.remove();
    const hd = new Image();
    pending = hd;
    hd.className = 'shot-hd';
    hd.draggable = false;
    hd.alt = '';
    hd.referrerPolicy = 'no-referrer';
    hd.decoding = 'async';
    hd.onload = () => {
      if (pending === hd && article.isConnected) frame.insertBefore(hd,full);
    };
    hd.src = sources[index];
  }

  function zoom() {
    const enlarged = article.classList.toggle('shot-zoom');
    frame.setAttribute('aria-label',enlarged?'Уменьшить скриншот':'Увеличить скриншот');
    full.innerHTML = icon(enlarged?'shrink':'expand',18);
    dialog.scrollTop = 0;
  }
  thumbs.forEach((thumb,i) => {
    thumb.onclick = () => select(i);
    thumb.querySelector('img').onerror = () => { thumb.hidden = true; };
  });
  low.onerror = () => {
    if (low.getAttribute('src') !== game.art) low.src = game.art;
  };
  stage.querySelector('.shot-left').onclick = () => select(index - 1);
  stage.querySelector('.shot-right').onclick = () => select(index + 1);
  frame.onpointerdown = e => {
    if (!e.isPrimary || e.button !== 0) return;
    pointer = {id:e.pointerId,x:e.clientX,y:e.clientY};
    frame.setPointerCapture(e.pointerId);
  };
  frame.onpointercancel = () => { pointer = null; };
  frame.onpointerup = e => {
    if (!pointer || e.pointerId!==pointer.id) return;
    const dx=e.clientX-pointer.x, dy=e.clientY-pointer.y;
    pointer=null;
    if (Math.abs(dx) > 36 && Math.abs(dx) > Math.abs(dy)*1.3) select(index + (dx<0?1:-1));
    else if (Math.hypot(dx,dy)<10) zoom();
  };
  frame.onclick = e => { if (!e.detail) zoom(); }; // Keyboard and assistive activation.
  select(0);
}

export function galleryKeys(event) {
  const gallery = event.currentTarget.querySelector('.with-gallery');
  if (!gallery || event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key === 'Escape' && gallery.classList.contains('shot-zoom')) {
    event.preventDefault();
    gallery.querySelector('.shot-frame').click();
    return;
  }
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
  event.preventDefault();
  gallery.querySelector(event.key === 'ArrowLeft' ? '.shot-left' : '.shot-right').click();
  if (event.target.closest('.shot-strip')) gallery.querySelector('[aria-pressed=true]').focus({preventScroll:true});
}
