import { createRenderer } from './renderer.js';
import { shots, duration, pathAt, shotAt, divider, clamp } from './flight.js';

const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
const canvas = $('flight'),
  timeline = $('timeline'),
  handle = $('handle');
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
const coarse = matchMedia('(pointer:coarse)').matches;
const clock = (t) => '0:' + String(Math.floor(t)).padStart(2, '0');
let playing = !reduced && !query.has('paused');
let t = clamp(Number(query.get('t')) || 0, 0, duration);
let replay = playing && query.has('replay') && t < duration ? shots[shotAt(t)] : null;
let mode = 'tour',
  manual = query.has('compare') ? 0.5 : null,
  quality = 'auto',
  speed = 1;
let shot = -1,
  lastStamp = 0,
  reset = true,
  stillFrames = 0,
  renderer;
let frames = 0,
  statsStart = 0,
  lastRate = 0,
  autoLimit = coarse ? 590000 : 2800000;
let renderWidth = 0,
  renderHeight = 0,
  dragging = false,
  seeking = false,
  suppressWipe = false;
let freeYaw = 0,
  freePitch = 0,
  zoom = 0,
  move = [0, 0, 0];
const keys = new Set();
const panels = { scene: 'scenes', settings: 'options' };

function panel(button) {
  for (const [id, name] of Object.entries(panels)) {
    const open = button === id && $(name).hidden;
    $(name).hidden = !open;
    $(id).setAttribute('aria-expanded', open);
  }
}
for (const [id, name] of Object.entries(panels)) {
  $(id).onclick = () => panel(id);
  $(name).querySelector('.close').onclick = () => {
    panel();
    $(id).focus();
  };
}
document.addEventListener('pointerdown', (e) => {
  if (!e.target.closest('.panel,#scene,#settings')) panel();
});
function visible(show = true) {
  if (show) replay = null;
  document.body.classList.toggle('clean', !show);
  for (const el of document.querySelectorAll('.chrome')) el.inert = !show;
  if (!show) panel();
}
function refresh() {
  stillFrames = 0;
}
function center() {
  freeYaw = freePitch = zoom = 0;
  move = [0, 0, 0];
  $('recenter').hidden = true;
  reset = true;
  refresh();
}
function play(value) {
  playing = value;
  if (playing && t === duration) t = 0;
  $('toggle')
    .querySelector('use')
    .setAttribute('href', playing ? '#pause' : '#play');
  const label = playing ? 'Pause' : 'Play';
  $('toggle').setAttribute('aria-label', label);
  $('toggle').title = label + ' (Space)';
  lastStamp = 0;
  refresh();
}
function seek(v) {
  t = clamp(v, 0, duration);
  center();
}
function go(index) {
  const i = (index + shots.length) % shots.length;
  seek(shots[i].start);
  suppressWipe = false;
  panel();
}
function setShot(i) {
  shot = i;
  suppressWipe = false;
  center();
  $('scene').querySelector('span').textContent = shots[i].name;
  for (const [j, button] of [...$('items').children].entries())
    button.setAttribute('aria-current', j === i);
}
shots.forEach(({ name, start, image }, i) => {
  const b = document.createElement('button');
  b.innerHTML =
    '<img alt="" loading="lazy" src="volumes/' +
    image +
    '.webp">' +
    name +
    '<small>' +
    clock(start) +
    '</small>';
  b.onclick = () => {
    go(i);
    $('scene').focus();
  };
  $('items').append(b);
});
$('back').onclick = () => go(shot - 1);
$('next').onclick = () => go(shot + 1);
$('toggle').onclick = () => play(!playing);
$('recenter').onclick = center;
timeline.addEventListener('pointerdown', () => {
  seeking = true;
});
for (const event of ['pointerup', 'pointercancel'])
  window.addEventListener(event, () => {
    seeking = false;
  });
timeline.oninput = () => seek(timeline.valueAsNumber);

function compare() {
  manual = manual === null ? 0.5 : null;
  suppressWipe = manual === null && shot === 1;
  refresh();
}
$('compare').onclick = compare;
function splitPosition() {
  if (manual !== null) return manual;
  if (mode === 'direct') return 1;
  return mode === 'tour' && !suppressWipe ? divider(t) : 0;
}
function updateUI(split) {
  $('current').textContent = clock(t);
  if (!seeking) timeline.value = t;
  timeline.style.setProperty('--played', (t / duration) * 100 + '%');
  const moving = manual === null && playing && !seeking;
  $('wipe').hidden = split <= 0 || split >= 1;
  $('wipe').classList.toggle('tour', moving);
  $('wipe').style.setProperty('--division', split * 100 + '%');
  handle.setAttribute('aria-valuenow', Math.round(split * 100));
  $('compare').setAttribute('aria-pressed', manual !== null);
}
function setManual(v) {
  manual = clamp(v, 0.035, 0.965);
  refresh();
}
handle.onpointerdown = (e) => {
  handle.setPointerCapture(e.pointerId);
  setManual(e.clientX / innerWidth);
};
handle.onpointermove = (e) => {
  if (handle.hasPointerCapture(e.pointerId)) setManual(e.clientX / innerWidth);
};
handle.onkeydown = (e) => {
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.stopPropagation();
    e.preventDefault();
    setManual(splitPosition() + (e.key === 'ArrowLeft' ? -0.025 : 0.025));
  }
};
for (const el of document.querySelectorAll('input[type=radio]')) {
  el.onchange = () => {
    if (el.name === 'mode') {
      mode = el.value;
      manual = null;
      suppressWipe = false;
      $('mode-info').textContent = {
        tour: 'The tour reveals neural scattering at 12 seconds.',
        neural: 'First bounce plus the learned indirect light.',
        direct: 'Direct sunlight with a small ambient term.',
      }[mode];
    }
    if (el.name === 'quality') quality = el.value;
    if (el.name === 'speed') speed = Number(el.value);
    reset = true;
    refresh();
  };
}
function full() {
  if (document.fullscreenElement) document.exitFullscreen();
  else if (document.fullscreenEnabled)
    document.documentElement.requestFullscreen().catch(() => visible(false));
}
$('fullscreen').hidden = !document.fullscreenEnabled;
$('fullscreen').onclick = full;
document.onfullscreenchange = () => {
  const on = !!document.fullscreenElement;
  $('fullscreen')
    .querySelector('use')
    .setAttribute('href', on ? '#shrink' : '#expand');
  const label = on ? 'Exit full screen' : 'Full screen';
  $('fullscreen').setAttribute('aria-label', label);
  $('fullscreen').title = label + ' (F)';
};

const movement = 'wasdqe';
window.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const key = e.key.toLowerCase();
  if (replay) {
    visible();
    if (key === 'h' || key === 'escape') return;
  }
  if (key === 'escape') {
    visible();
    panel();
    if (manual !== null) compare();
    return;
  }
  if (e.target.matches('input') && key !== ' ') return;
  if (key === ' ' && e.target.closest('button,a')) return;
  if (e.repeat && !['arrowleft', 'arrowright'].includes(key)) return;
  if (key === ' ') {
    e.preventDefault();
    play(!playing);
  }
  if (key === 'f') full();
  if (key === 'c') compare();
  if (key === 'h') visible(document.body.classList.contains('clean'));
  if (key === 'r') center();
  if (key === 'arrowleft' || key === 'arrowright') {
    e.preventDefault();
    seek(t + (key === 'arrowleft' ? -1 : 1));
  }
  if (movement.includes(key)) {
    keys.add(key);
    play(false);
    $('recenter').hidden = false;
  }
});
window.onkeyup = (e) => keys.delete(e.key.toLowerCase());
window.onblur = () => {
  keys.clear();
  dragging = seeking = false;
};
let pointer;
canvas.onpointerdown = (e) => {
  if (document.body.classList.contains('clean')) {
    visible();
    return;
  }
  if (!e.isPrimary) return;
  canvas.setPointerCapture(e.pointerId);
  pointer = { x: e.clientX, y: e.clientY, yaw: freeYaw, pitch: freePitch };
};
canvas.onpointermove = (e) => {
  if (!canvas.hasPointerCapture(e.pointerId) || !pointer) return;
  const dx = e.clientX - pointer.x,
    dy = e.clientY - pointer.y;
  if (Math.abs(dx) + Math.abs(dy) < 3 && !dragging) return;
  if (!dragging) play(false);
  dragging = true;
  $('recenter').hidden = false;
  const scale = (60 + zoom) / innerHeight;
  freeYaw = pointer.yaw - dx * scale;
  freePitch = clamp(pointer.pitch + dy * scale, -90, 90);
  refresh();
};
canvas.onlostpointercapture = () => {
  dragging = false;
  pointer = null;
};
canvas.addEventListener(
  'wheel',
  (e) => {
    e.preventDefault();
    if (replay) visible();
    zoom = clamp(zoom + e.deltaY * 0.028, -32, 24);
    $('recenter').hidden = false;
    play(false);
  },
  { passive: false }
);
canvas.ondblclick = center;
function currentPose(dt) {
  const pose = pathAt(t, innerWidth / innerHeight);
  pose.yaw += freeYaw;
  pose.pitch = clamp(pose.pitch + freePitch, -86, 86);
  pose.fov = clamp(pose.fov + zoom, 22, 90);
  if (keys.size) {
    const a = (pose.yaw * Math.PI) / 180,
      b = (pose.pitch * Math.PI) / 180;
    const forward = Number(keys.has('w')) - Number(keys.has('s'));
    const side = Number(keys.has('d')) - Number(keys.has('a'));
    const up = Number(keys.has('e')) - Number(keys.has('q'));
    move[0] += (forward * Math.sin(a) * Math.cos(b) + side * Math.cos(a)) * dt * 565;
    move[1] += (forward * Math.sin(b) + up) * dt * 565;
    move[2] += (forward * Math.cos(a) * Math.cos(b) - side * Math.sin(a)) * dt * 565;
    move[1] = clamp(move[1], 40 - pose.origin[1], 6200 - pose.origin[1]);
  }
  pose.origin = pose.origin.map((x, i) => x + move[i]);
  return pose;
}
function resolution() {
  const pixels = innerWidth * innerHeight;
  const ratio = Math.min(devicePixelRatio, Math.sqrt(8847360 / pixels));
  const w = Math.round(innerWidth * ratio),
    h = Math.round(innerHeight * ratio);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const limit = quality === 'high' ? 9437184 : quality === 'eco' ? 320000 : autoLimit;
  // At native resolution spend excess GPU time on subpixel detail.
  const samples = quality === 'high' ? 1.6 : quality === 'auto' && !coarse ? 1.3 : 1;
  const scale = Math.min(ratio * samples, Math.sqrt(limit / pixels));
  renderWidth = Math.max(1, Math.round(innerWidth * scale));
  renderHeight = Math.max(1, Math.round(innerHeight * scale));
  renderer.resize(renderWidth, renderHeight);
}
function updateRate(now, running) {
  if (!statsStart) statsStart = now;
  frames++;
  if (now - statsStart >= 850) {
    lastRate = (frames * 1000) / (now - statsStart);
    if (quality === 'auto' && running && !seeking) {
      if (lastRate < 37) autoLimit = Math.max(78000, autoLimit * 0.63);
      else if (lastRate > 52) autoLimit = Math.min(coarse ? 2900000 : 8847360, autoLimit * 1.27);
    }
    statsStart = now;
    frames = 0;
  }
  $('stats').textContent =
    'WebGL 2  ·  ' +
    renderWidth +
    ' × ' +
    renderHeight +
    '  ·  ' +
    (running ? (lastRate ? Math.round(lastRate) + ' fps' : 'Measuring…') : 'Paused');
}
function animate(now) {
  const dt = lastStamp ? clamp((now - lastStamp) * 0.001, 0, 0.12) : 0;
  lastStamp = now;
  const running = playing && !seeking;
  if (running) {
    t += dt * (replay ? 0.5 : speed);
    if (replay && t >= replay.end) {
      t = replay.start + (t - replay.end);
      reset = true;
    }
    t %= duration;
  }
  if (shot !== shotAt(t)) setShot(shotAt(t));
  const stationary = !running && !dragging && !keys.size && !seeking;
  if (!stationary || stillFrames < 32) {
    if (stationary) stillFrames++;
    else refresh();
    const pose = currentPose(dt);
    const split = splitPosition();
    updateUI(split);
    resolution();
    const step =
      quality === 'high'
        ? 0.38
        : quality === 'eco'
          ? 1.5
          : autoLimit < 390000
            ? 1.4
            : autoLimit < 1100000
              ? 1
              : autoLimit < 2300000
                ? 0.77
                : 0.53;
    renderer.draw(pose, { time: t, split, step, reset, still: stationary });
    reset = false;
    updateRate(now, running);
  } else {
    statsStart = frames = 0;
  }
  requestAnimationFrame(animate);
}
window.addEventListener('resize', () => {
  reset = true;
  refresh();
});
document.addEventListener('visibilitychange', () => {
  lastStamp = statsStart = frames = 0;
  refresh();
});
canvas.onwebglcontextlost = (e) => {
  e.preventDefault();
  showError('Graphics context lost. Waiting for recovery…');
};
canvas.onwebglcontextrestored = () => location.reload();
function showError(message) {
  $('intro').hidden = false;
  $('intro').textContent = message;
  canvas.hidden = $('dock').hidden = $('settings').hidden = $('wipe').hidden = true;
}
async function start() {
  if (replay) visible(false);
  play(playing);
  setShot(shotAt(t));
  try {
    renderer = await createRenderer(canvas);
    const gl = renderer.gl;
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    if (info && /swiftshader|llvmpipe/i.test(gl.getParameter(info.UNMASKED_RENDERER_WEBGL)))
      autoLimit = 120000;
    $('intro').hidden = true;
    requestAnimationFrame(animate);
  } catch (e) {
    console.error(e);
    showError('The live flight needs WebGL 2. Open How it works to compare the rendered views.');
  }
}
start();
