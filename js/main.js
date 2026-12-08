import {
  selectionField, maxInto, makeCanvas, grayToCanvas, fieldToMask, resizeGray, buildView,
  canvasToBlob, downloadBlob,
} from './imaging.js';

const SHORT_SIDE = 512; // the network was trained on 512x512 crops
// Longest side the page sends to the network. DINO's attention grows with the square of the
// pixel count; past ~7,200 tokens it no longer fits in the memory of common 8 GB laptop GPUs.
const LONG_SIDE = 896;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const SELECTION_RGB = [255, 77, 109];
const $ = (id) => document.getElementById(id);

/*
 * Image: { id, name, bitmap, thumb, origW, origH, procW, procH, encodeMs,
 *          status: 'waiting' | 'encoding' | 'ready' | 'error' }
 * Click: { id, imageId, u, v, sign }  — (u, v) in [0, 1) of the image it was placed on.
 */
const state = {
  images: [],
  current: null,
  clicks: [],
  tPos: 0.5,
  tNeg: 0.5,
  tool: 'add',
  mode: 'overlay',
  crossImage: true,
  view: { scale: 1, tx: 0, ty: 0 },
  undo: [],
  ready: false,
  lastDecodeMs: null,
};
let uid = 0;
const nextId = () => ++uid;

// `${source}:${row}:${col}>${target}` -> { status: 'pending' | 'ready' | 'error', data }
const scores = new Map();

// ====================================================================== worker

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });

worker.onmessage = ({ data: m }) => {
  if (m.type === 'progress') {
    const pct = (100 * m.loaded) / m.total;
    $('loadingBar').style.width = `${pct}%`;
    $('loadingText').textContent = m.loaded < m.total
      ? `Downloading the model… ${(m.loaded / 2 ** 20).toFixed(0)} / ${(m.total / 2 ** 20).toFixed(0)} MB`
      : 'Initializing the model…';
    setStatus('', m.loaded < m.total ? `Downloading model ${pct.toFixed(0)}%` : 'Initializing…');
  } else if (m.type === 'ready') {
    state.ready = true;
    $('loading').classList.add('hidden');
    if (m.backend === 'webgpu') setStatus('ok', 'WebGPU · ready');
    else {
      setStatus('warn', 'CPU (no WebGPU) · slow');
      toast('WebGPU is not available in this browser, so the model runs on the CPU: expect about a minute per image. Chrome or Edge on desktop are recommended.', 'info', 12000);
    }
    for (const img of state.images) if (img.status === 'waiting') encode(img);
  } else if (m.type === 'encoded') {
    const img = state.images.find((i) => i.id === m.id);
    if (!img) return;
    img.status = 'ready';
    img.encodeMs = m.ms;
    afterImageChange(img);
  } else if (m.type === 'scores') {
    scores.set(scoreKey(m.source, m.row, m.col, m.target), { status: 'ready', data: m.data });
    state.lastDecodeMs = m.ms;
    updateTiming();
    contentChanged();
    updateBusy();
  } else if (m.type === 'error') {
    if (m.request === 'init') {
      setStatus('err', 'Model failed to load');
      $('loadingText').textContent = `Could not load the model: ${m.message}`;
    } else if (m.request === 'encode') {
      const img = state.images.find((i) => i.id === m.id);
      if (img) { img.status = 'error'; afterImageChange(img); }
      toast(`Could not process the image: ${m.message}`);
    } else if (m.request === 'query') {
      scores.set(scoreKey(m.source, m.row, m.col, m.target), { status: 'error' });
      toast(`Could not compute the selection: ${m.message}`);
      contentChanged();
      updateBusy();
    }
  }
};
worker.onerror = (e) => {
  setStatus('err', 'Model failed to load');
  $('loadingText').textContent = `Could not start the model: ${e.message || 'worker error'}`;
};
worker.postMessage({ type: 'init' });

// ================================================================= selections

const imageById = (id) => state.images.find((i) => i.id === id);
const clicksFor = (img) => state.clicks.filter((c) => state.crossImage || c.imageId === img.id);
const scoreKey = (source, row, col, target) => `${source}:${row}:${col}>${target}`;

/** Query pixel of a click, in the network resolution of the image it was placed on. */
function clickPixel(c) {
  const src = imageById(c.imageId);
  return {
    row: Math.min(src.procH - 1, Math.floor(c.v * src.procH)),
    col: Math.min(src.procW - 1, Math.floor(c.u * src.procW)),
  };
}

function clickScores(c, img) {
  const { row, col } = clickPixel(c);
  return scores.get(scoreKey(c.imageId, row, col, img.id));
}

function requestScores(img = state.current) {
  if (!img || img.status !== 'ready') return;
  for (const c of clicksFor(img)) {
    const src = imageById(c.imageId);
    if (!src || src.status !== 'ready') continue;
    const { row, col } = clickPixel(c);
    const key = scoreKey(src.id, row, col, img.id);
    if (scores.has(key)) continue;
    scores.set(key, { status: 'pending' });
    worker.postMessage({ type: 'query', target: img.id, source: src.id, row, col });
  }
  updateBusy();
}

let memo = { sig: null, value: null };

/** { P: max score of positive clicks (Uint8), f: selection field } for an image. */
function selection(img) {
  if (!img || img.status !== 'ready') return null;
  const ready = [];
  for (const c of clicksFor(img)) {
    const e = clickScores(c, img);
    if (e?.status === 'ready') ready.push([c, e.data]);
  }
  const sig = `${img.id}|${state.tPos}|${state.tNeg}|${ready.map(([c]) => c.id).join(',')}`;
  if (memo.sig === sig) return memo.value;
  let P = null, N = null;
  for (const [c, d] of ready) {
    if (c.sign > 0) P ? maxInto(P, d) : (P = d.slice());
    else N ? maxInto(N, d) : (N = d.slice());
  }
  memo = { sig, value: P ? { P, f: selectionField(P, N, state.tPos, state.tNeg) } : null };
  return memo.value;
}

// ===================================================================== images

function processingSize(w, h) {
  // Same rule as tools/verify_onnx.py: short side 512, long side at most 896, multiples of 8.
  let s = SHORT_SIDE / Math.min(w, h);
  if (Math.max(w, h) * s > LONG_SIDE) s = LONG_SIDE / Math.max(w, h);
  return [Math.max(8, Math.round((w * s) / 8) * 8), Math.max(8, Math.round((h * s) / 8) * 8)];
}

function preprocess(img) {
  const W = img.procW, H = img.procH, n = W * H;
  const c = makeCanvas(W, H);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img.bitmap, 0, 0, W, H);
  const d = ctx.getImageData(0, 0, W, H).data;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    for (let ch = 0; ch < 3; ch++) out[ch * n + i] = (d[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
  }
  return out;
}

function encode(img) {
  img.status = 'encoding';
  const pixels = preprocess(img);
  worker.postMessage({ type: 'encode', id: img.id, pixels, width: img.procW, height: img.procH }, [pixels.buffer]);
  afterImageChange(img);
}

async function addFiles(files) {
  for (const f of files) if (f.type.startsWith('image/')) await addImage(f);
}

async function addImage(file) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    toast(`Could not read ${file.name}`);
    return;
  }
  const [procW, procH] = processingSize(bitmap.width, bitmap.height);
  const img = {
    id: nextId(), name: file.name || 'image.png', bitmap, thumb: makeThumb(bitmap),
    origW: bitmap.width, origH: bitmap.height, procW, procH, status: 'waiting',
  };
  state.images.push(img);
  selectImage(img);
  if (state.ready) encode(img);
}

function afterImageChange(img) {
  renderThumbs();
  updateTiming();
  updateBusy();
  if (img.status === 'ready') requestScores();
  contentChanged();
}

function makeThumb(bitmap) {
  const s = 96, c = makeCanvas(s, s), k = Math.max(s / bitmap.width, s / bitmap.height);
  const w = bitmap.width * k, h = bitmap.height * k;
  c.getContext('2d').drawImage(bitmap, (s - w) / 2, (s - h) / 2, w, h);
  return c.toDataURL('image/jpeg', 0.8);
}

function selectImage(img) {
  state.current = img;
  fit();
  requestScores(img);
  renderThumbs();
  updateCounts();
  updateBusy();
  updateTiming();
  contentChanged();
}

function removeImage(img) {
  state.images = state.images.filter((i) => i !== img);
  worker.postMessage({ type: 'release', id: img.id });
  for (const k of [...scores.keys()]) if (k.startsWith(`${img.id}:`) || k.endsWith(`>${img.id}`)) scores.delete(k);
  state.clicks = state.clicks.filter((c) => c.imageId !== img.id);
  state.undo = state.undo.filter((a) => (a.click ? a.click.imageId !== img.id : true));
  if (state.current === img) selectImage(state.images[state.images.length - 1] || null);
  else { renderThumbs(); updateCounts(); contentChanged(); }
}

function renderThumbs() {
  $('thumbs').replaceChildren(...state.images.map((img) => {
    const li = document.createElement('li');
    li.className = (img === state.current ? 'active ' : '') + (img.status !== 'ready' ? 'loading' : '');
    li.title = `${img.name} — ${img.origW}×${img.origH} (network: ${img.procW}×${img.procH})`;
    const im = document.createElement('img');
    im.src = img.thumb;
    im.alt = img.name;
    const x = document.createElement('button');
    x.className = 'x';
    x.textContent = '×';
    x.title = 'Remove image';
    x.onclick = (e) => { e.stopPropagation(); removeImage(img); };
    li.append(im, x);
    li.onclick = () => img !== state.current && selectImage(img);
    return li;
  }));
}

// ===================================================================== clicks

function addClick(img, u, v, sign) {
  const click = { id: nextId(), imageId: img.id, u, v, sign };
  state.clicks.push(click);
  state.undo.push({ type: 'add', click });
  requestScores(img);
  updateCounts();
  contentChanged();
}

function removeClick(click) {
  const index = state.clicks.indexOf(click);
  state.clicks.splice(index, 1);
  state.undo.push({ type: 'remove', click, index });
  updateCounts();
  contentChanged();
}

function clearClicks() {
  if (!state.clicks.length) return;
  state.undo.push({ type: 'clear', clicks: state.clicks });
  state.clicks = [];
  updateCounts();
  contentChanged();
}

function undo() {
  const a = state.undo.pop();
  if (!a) return;
  if (a.type === 'add') state.clicks = state.clicks.filter((c) => c !== a.click);
  else if (a.type === 'remove') state.clicks.splice(a.index, 0, a.click);
  else if (a.type === 'clear') state.clicks = a.clicks;
  requestScores();
  updateCounts();
  contentChanged();
}

function updateCounts() {
  const img = state.current;
  const here = img ? state.clicks.filter((c) => c.imageId === img.id) : [];
  const pos = here.filter((c) => c.sign > 0).length, neg = here.length - pos;
  const others = state.clicks.length - here.length;
  const el = $('counts');
  if (!state.clicks.length) { el.textContent = 'No clicks'; return; }
  el.innerHTML = `<span class="pos">${pos} +</span> · <span class="neg">${neg} −</span> on this image` +
    (others ? ` <span class="muted">(${others} on other images${state.crossImage ? ', applied here' : ''})</span>` : '');
}

// ===================================================================== viewer

const stage = $('stage');
const canvas = $('view');
const ctx = canvas.getContext('2d');
let dpr = window.devicePixelRatio || 1;
let viewCanvas = null, viewDirty = true, renderQueued = false;

function requestRender() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => { renderQueued = false; render(); });
}

function contentChanged() {
  viewDirty = true;
  requestRender();
}

const toScreen = (x, y) => ({ x: state.view.tx + x * state.view.scale, y: state.view.ty + y * state.view.scale });
const toImage = (x, y) => ({ x: (x - state.view.tx) / state.view.scale, y: (y - state.view.ty) / state.view.scale });

function fit() {
  const img = state.current;
  if (!img) return requestRender();
  const r = stage.getBoundingClientRect();
  const s = Math.min((r.width - 48) / img.origW, (r.height - 48) / img.origH);
  state.view = { scale: s, tx: (r.width - img.origW * s) / 2, ty: (r.height - img.origH * s) / 2 };
  requestRender();
}

function rebuildView(img) {
  viewDirty = false;
  const sel = selection(img);
  if (!sel) { viewCanvas = null; return; }
  if (!viewCanvas || viewCanvas.width !== img.procW || viewCanvas.height !== img.procH) {
    viewCanvas = makeCanvas(img.procW, img.procH);
  }
  viewCanvas.getContext('2d').putImageData(buildView(state.mode, img.procW, img.procH, sel, SELECTION_RGB), 0, 0);
}

function render() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const img = state.current;
  $('empty').classList.toggle('hidden', !!img);
  if (!img) return;
  if (viewDirty) rebuildView(img);

  const { scale, tx, ty } = state.view;
  const W = img.origW, H = img.origH;
  ctx.setTransform(dpr * scale, 0, 0, dpr * scale, dpr * tx, dpr * ty);
  ctx.imageSmoothingEnabled = scale < 3;
  ctx.imageSmoothingQuality = 'high';
  if (state.mode === 'overlay' || !viewCanvas) ctx.drawImage(img.bitmap, 0, 0, W, H);
  if (viewCanvas) {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(viewCanvas, 0, 0, W, H);
  }
  drawMarkers(img);
}

function drawMarkers(img) {
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  let animating = false;
  for (const c of state.clicks) {
    if (c.imageId !== img.id) continue;
    const p = toScreen(c.u * img.origW, c.v * img.origH);
    const r = 7;
    ctx.beginPath();
    ctx.arc(p.x, p.y, r + 2, 0, Math.PI * 2);
    ctx.fillStyle = '#fff';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.fillStyle = c.sign > 0 ? '#1f9d55' : '#d63447';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(p.x - r * 0.5, p.y);
    ctx.lineTo(p.x + r * 0.5, p.y);
    if (c.sign > 0) { ctx.moveTo(p.x, p.y - r * 0.5); ctx.lineTo(p.x, p.y + r * 0.5); }
    ctx.stroke();
    if (img.status !== 'ready' || clickScores(c, img)?.status === 'pending') {
      animating = true;
      ctx.setLineDash([4, 4]);
      ctx.lineDashOffset = -performance.now() / 60;
      ctx.beginPath();
      ctx.arc(p.x, p.y, r + 6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  if (animating) requestRender();
}

function resizeCanvas() {
  const r = stage.getBoundingClientRect();
  dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(r.width * dpr));
  canvas.height = Math.max(1, Math.round(r.height * dpr));
  requestRender();
}
new ResizeObserver(resizeCanvas).observe(stage);

// ------------------------------------------------------------ pointer & keys

let drag = null;
let spaceDown = false;

canvas.addEventListener('pointerdown', (e) => {
  if (!state.current) return;
  canvas.setPointerCapture(e.pointerId);
  drag = {
    x: e.clientX, y: e.clientY, tx: state.view.tx, ty: state.view.ty, moved: false,
    pan: state.tool === 'pan' || spaceDown || e.button === 1,
    sign: e.button === 2 || e.altKey || state.tool === 'sub' ? -1 : 1,
  };
});

canvas.addEventListener('pointermove', (e) => {
  const img = state.current;
  if (img) {
    const rect = canvas.getBoundingClientRect();
    const p = toImage(e.clientX - rect.left, e.clientY - rect.top);
    const inside = p.x >= 0 && p.y >= 0 && p.x < img.origW && p.y < img.origH;
    let txt = inside ? `x ${Math.floor(p.x)}  y ${Math.floor(p.y)}` : '—';
    const sel = inside && selection(img);
    if (sel) {
      const i = Math.floor((p.y / img.origH) * img.procH) * img.procW + Math.floor((p.x / img.origW) * img.procW);
      txt += `   score ${(sel.P[i] / 255).toFixed(2)}`;
    }
    $('sbCoords').textContent = txt;
  }
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (!drag.moved && Math.hypot(dx, dy) > 4) {
    drag.moved = true;
    stage.classList.add('dragging');
  }
  if (drag.moved) {
    state.view.tx = drag.tx + dx;
    state.view.ty = drag.ty + dy;
    requestRender();
  }
});

canvas.addEventListener('pointerup', (e) => {
  const d = drag;
  drag = null;
  stage.classList.remove('dragging');
  if (d && !d.moved && !d.pan) handleClick(e, d.sign);
});
canvas.addEventListener('pointercancel', () => { drag = null; stage.classList.remove('dragging'); });
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
canvas.addEventListener('mousedown', (e) => { if (e.button === 1) e.preventDefault(); });

function handleClick(e, sign) {
  const img = state.current;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left, sy = e.clientY - rect.top;
  for (const c of state.clicks) { // clicking a marker deletes it
    if (c.imageId !== img.id) continue;
    const p = toScreen(c.u * img.origW, c.v * img.origH);
    if (Math.hypot(p.x - sx, p.y - sy) < 10) return removeClick(c);
  }
  if (img.status === 'error') return toast('This image could not be processed. Remove it and try again.');
  if (img.status !== 'ready') return toast('Please wait: the image is still being analyzed.', 'info');
  const p = toImage(sx, sy);
  if (p.x < 0 || p.y < 0 || p.x >= img.origW || p.y >= img.origH) return;
  addClick(img, p.x / img.origW, p.y / img.origH, sign);
}

canvas.addEventListener('wheel', (e) => {
  if (!state.current) return;
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const v = state.view;
  const s = Math.min(40, Math.max(0.02, v.scale * Math.exp(-e.deltaY * 0.0015)));
  v.tx = mx - (mx - v.tx) * (s / v.scale);
  v.ty = my - (my - v.ty) * (s / v.scale);
  v.scale = s;
  requestRender();
}, { passive: false });

function setTool(tool) {
  state.tool = tool;
  for (const b of document.querySelectorAll('.tool[data-tool]')) b.classList.toggle('active', b.dataset.tool === tool);
  stage.classList.remove('tool-add', 'tool-sub', 'tool-pan');
  stage.classList.add(`tool-${tool}`);
}

const MODES = ['overlay', 'mask', 'scores'];

function setMode(mode) {
  state.mode = mode;
  for (const b of $('modes').children) b.classList.toggle('active', b.dataset.mode === mode);
  contentChanged();
}

window.addEventListener('keydown', (e) => {
  const typing = e.target.matches?.('input:not([type=range]):not([type=checkbox]), select, textarea');
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z' && !typing) {
    e.preventDefault();
    undo();
    return;
  }
  if (typing || e.ctrlKey || e.metaKey) return;
  const k = e.key.toLowerCase();
  if (k === 'a') setTool('add');
  else if (k === 's') setTool('sub');
  else if (k === 'h') setTool('pan');
  else if (k === 'f') fit();
  else if (k >= '1' && k <= '3') setMode(MODES[Number(k) - 1]);
  else if (k === 'delete' || k === 'backspace') clearClicks();
  else if (k === ' ') {
    e.preventDefault();
    spaceDown = true;
    stage.classList.add('panning');
  } else if (k === 'alt') e.preventDefault();
});
window.addEventListener('keyup', (e) => {
  if (e.key === ' ') { spaceDown = false; stage.classList.remove('panning'); }
});

// ===================================================================== export

async function download(kind) {
  const img = state.current;
  const sel = selection(img);
  if (!sel) return toast('There is no selection on this image yet.', 'info');
  const W = img.origW, H = img.origH;
  let values;
  if (kind === 'mask') {
    values = resizeGray(grayToCanvas(fieldToMask(sel.f), img.procW, img.procH), W, H);
    for (let i = 0; i < values.length; i++) values[i] = values[i] >= 128 ? 255 : 0;
  } else {
    values = resizeGray(grayToCanvas(sel.P, img.procW, img.procH), W, H);
  }
  const base = img.name.replace(/\.[^.]+$/, '');
  downloadBlob(await canvasToBlob(grayToCanvas(values, W, H)), `${base}_${kind}.png`);
}

// ============================================================ status & toasts

function setStatus(kind, text) {
  $('status').className = `status ${kind}`;
  $('statusText').textContent = text;
}

function updateBusy() {
  const img = state.current;
  let text = null;
  if (img?.status === 'waiting') text = 'Waiting for the model to load…';
  else if (img?.status === 'encoding') text = 'Analyzing image (DINO ViT-B/8)…';
  else if (img?.status === 'ready' && clicksFor(img).some((c) => clickScores(c, img)?.status === 'pending')) {
    text = 'Computing selection…';
  }
  $('busy').classList.toggle('hidden', !text);
  if (text) $('busyText').textContent = text;
}

function updateTiming() {
  const img = state.current;
  const parts = [];
  if (img) parts.push(`network input ${img.procW}×${img.procH}`);
  if (img?.encodeMs) parts.push(`image encoding ${Math.round(img.encodeMs)} ms`);
  if (state.lastDecodeMs != null) parts.push(`last click ${Math.round(state.lastDecodeMs)} ms`);
  $('sbTiming').textContent = parts.join(' · ');
}

function toast(msg, kind = 'error', ms = kind === 'error' ? 6000 : 3500) {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  $('toasts').append(el);
  setTimeout(() => el.remove(), ms);
}

// ===================================================================== wiring

for (const b of document.querySelectorAll('.tool[data-tool]')) b.onclick = () => setTool(b.dataset.tool);
for (const b of $('modes').children) b.onclick = () => setMode(b.dataset.mode);
for (const b of document.querySelectorAll('[data-export]')) b.onclick = () => download(b.dataset.export);
$('btnFit').onclick = fit;
$('btnUndo').onclick = undo;
$('btnClear').onclick = clearClicks;
$('btnAddImage').onclick = $('btnOpenEmpty').onclick = () => $('fileInput').click();
$('fileInput').onchange = (e) => { addFiles([...e.target.files]); e.target.value = ''; };

$('crossImage').onchange = (e) => {
  state.crossImage = e.target.checked;
  requestScores();
  updateCounts();
  contentChanged();
};

for (const [id, key] of [['tPos', 'tPos'], ['tNeg', 'tNeg']]) {
  $(id).oninput = (e) => {
    state[key] = Number(e.target.value);
    $(`${id}Val`).textContent = state[key].toFixed(2);
    contentChanged();
  };
}

let dragDepth = 0;
stage.addEventListener('dragenter', (e) => { e.preventDefault(); dragDepth++; $('drop').classList.remove('hidden'); });
stage.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; $('drop').classList.add('hidden'); } });
stage.addEventListener('dragover', (e) => e.preventDefault());
stage.addEventListener('drop', (e) => {
  e.preventDefault();
  dragDepth = 0;
  $('drop').classList.add('hidden');
  addFiles([...e.dataTransfer.files]);
});
window.addEventListener('paste', (e) => {
  const files = [...(e.clipboardData?.files || [])];
  if (files.length) addFiles(files);
});

setTool('add');
