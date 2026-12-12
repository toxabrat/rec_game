// Each suit has its own mirrored line engraving and cut stone.
const brass=`<g fill="none" stroke="currentColor">
  <path d="M3 105V32L32 3H105M9 85V42L42 9H85" opacity=".8"/>
  <path d="M5 71L15 51V36L36 15H51L71 5M16 24V16H24" stroke-width="2"/>
  <path d="M3 38L9 28 28 9 38 3H12L3 12Z" fill="#40291c"/>
  <path d="M11 21L13 13 21 11 19 19Z" fill="#ff803b"/>
  <path d="M25 42L30 30 42 25 36 36Z" fill="currentColor"/>
  <path d="M4 82L7 88 4 94 1 88ZM82 4L88 7 94 4 88 1Z" fill="currentColor"/>
</g>`;
const silver=`<g fill="none" stroke="currentColor">
  <path d="M3 106V42Q3 3 42 3H106M11 77C8 27 27 8 77 11"/>
  <path d="M3 76C3 52 38 57 29 29 57 38 52 3 76 3M5 38Q19 37 21 21Q37 19 38 5" stroke-width="2"/>
  <path d="M11 24L13 13 24 11 20 20Z" fill="#6ba6fd"/>
  <path d="M31 49Q38 38 49 31Q45 45 31 49Z" fill="currentColor"/>
  <circle cx="4" cy="82" r="3"/><circle cx="82" cy="4" r="3"/>
</g>`;
const sun=`<path d="M1 30H53L65 22 75 22 90 2 105 22 115 22 127 30H179L121 37 109 46 102 46 90 62 78 46 71 46 59 37Z" stroke="currentColor" stroke-width="2" fill="#36271e"/>
  <path d="M42 31L71 28 76 40ZM138 31L109 28 104 40Z" fill="#c88a50"/>
  <path d="M90 10L108 32 90 55 72 32Z" stroke="#fff1b7" stroke-width="2" fill="#ff5b30"/>
  <path d="M90 10V32H72Z" fill="#ffbc5d"/><path d="M90 55V32H108Z" fill="#bd3218"/>
  <path d="M90 18L94 29 102 32 94 35 90 46 86 35 78 32 86 29Z" fill="#fff3c1"/>`;
const moon=`<path d="M2 32H41Q67 32 65 9Q73 19 90 6Q107 19 115 9Q113 32 139 32H178Q118 37 111 47L90 63 69 47Q62 37 2 32Z" stroke="currentColor" stroke-width="2" fill="#182446"/>
  <circle cx="90" cy="32" r="20" fill="#4576ce" stroke="#d4f7ff" stroke-width="2"/>
  <path d="M100 16A19 19 0 1 0 107 40Q79 43 100 16Z" fill="#a3e4ff"/>
  <path d="M95 19Q96 29 105 30Q96 31 95 39Q94 31 85 30Q94 29 95 19Z" fill="white"/>`;
export function frame(trend) {
  return `<span class="foil" aria-hidden="true">
    ${['nw','ne','se','sw'].map(side=>`<svg class="corner ${side}" viewBox="0 0 106 106">${trend?silver:brass}</svg>`).join('')}
    <svg class="jewel" viewBox="0 0 180 67">${trend?moon:sun}</svg>
    <svg class="foot" viewBox="0 0 142 22"><path d="M0 10L58 8 71 1 84 8 142 10 84 13 71 21 58 13Z" fill="#1e1d22" stroke="currentColor"/><path d="M63 11L71 6 79 11 71 16Z" fill="currentColor"/></svg>
  </span>`;
}