// Runs the network with ONNX Runtime Web, off the main thread.
//
// Messages in:  init | encode {id, pixels, width, height} | query {target, source, row, col}
//               | release {id}
// Messages out: progress {loaded, total} | ready {backend} | encoded {id, ms}
//               | scores {target, source, row, col, data (Uint8, 0..255), ms} | error {...}

import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs';
import { bicubicMatrix } from './posembed.js';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

const MODEL_DIR = new URL('../models/', import.meta.url);
const CACHE_NAME = 'materialistic-models-v1';
const MAX_ENCODED = 3; // encoded images kept in (GPU) memory

let backend = null;
let sessions = null;
const images = new Map(); // id -> { pixels, width, height, ctx: Tensor[] | null }
const refs = new Map(); // `${id}:${row}:${col}` -> Tensor[] (reference embeddings)

// --------------------------------------------------------------- download

async function fetchCached(url, onBytes) {
  const cache = await caches.open(CACHE_NAME).catch(() => null);
  const hit = cache && (await cache.match(url));
  if (hit) {
    const buf = new Uint8Array(await hit.arrayBuffer());
    onBytes(buf.length);
    return buf;
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url} (${res.status})`);
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    n += value.length;
    onBytes(value.length);
  }
  const buf = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) { buf.set(c, o); o += c.length; }
  if (cache) await cache.put(url, new Response(buf)).catch(() => {});
  return buf;
}

// Parts are cached under a URL that includes their content hash, so a new export is never
// mixed with stale weights.
const partUrl = (p) => `${new URL(p.file, MODEL_DIR).href}?v=${p.sha256.slice(0, 16)}`;

async function dropStaleParts(entries) {
  const cache = await caches.open(CACHE_NAME).catch(() => null);
  if (!cache) return;
  const keep = new Set(Object.values(entries).flatMap((e) => e.parts.map(partUrl)));
  for (const req of await cache.keys()) if (!keep.has(req.url)) await cache.delete(req);
}

async function loadModel(entry, onBytes) {
  const parts = await Promise.all(entry.parts.map((p) => fetchCached(partUrl(p), onBytes)));
  if (parts.length === 1) return parts[0];
  const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function init() {
  const manifest = await (await fetch(new URL('manifest.json', MODEL_DIR), { cache: 'no-cache' })).json();
  const entries = manifest.models;
  await dropStaleParts(entries);
  const total = Object.values(entries).reduce((s, e) => s + e.bytes, 0);
  let loaded = 0;
  let last = 0;
  const onBytes = (n) => {
    loaded += n;
    const now = performance.now();
    if (now - last > 100 || loaded >= total) { last = now; postMessage({ type: 'progress', loaded, total }); }
  };
  const [enc, ref, dec] = await Promise.all(['encoder', 'reference', 'decoder'].map((k) => loadModel(entries[k], onBytes)));

  backend = 'gpu' in navigator && (await navigator.gpu.requestAdapter().catch(() => null)) ? 'webgpu' : 'wasm';
  // 'lazyRelease' frees intermediate GPU buffers after each run instead of keeping a size-bucketed
  // cache; the default cache can grow past the VRAM of laptop GPUs and make inference page to RAM.
  const ep = backend === 'webgpu' ? { name: 'webgpu', storageBufferCacheMode: 'lazyRelease' } : 'wasm';
  const create = (buf, extra = {}) => ort.InferenceSession.create(buf, {
    executionProviders: [ep], graphOptimizationLevel: 'all', ...extra,
  });
  // Context maps stay on the GPU between the encoder and the decoder.
  const keepOnGpu = backend === 'webgpu' ? { preferredOutputLocation: 'gpu-buffer' } : {};
  sessions = { encoder: await create(enc, keepOnGpu), reference: await create(ref), decoder: await create(dec) };
  postMessage({ type: 'ready', backend });
}

// ---------------------------------------------------------------- inference

async function encoded(id) {
  const img = images.get(id);
  if (!img) throw new Error(`Unknown image ${id}`);
  if (img.ctx) {
    images.delete(id);
    images.set(id, img); // mark as recently used
    return img.ctx;
  }
  const h = img.height / 8, w = img.width / 8;
  const out = await sessions.encoder.run({
    image: new ort.Tensor('float32', img.pixels, [1, 3, img.height, img.width]),
    interp_h: new ort.Tensor('float32', bicubicMatrix(h), [h, 28]),
    interp_w: new ort.Tensor('float32', bicubicMatrix(w), [w, 28]),
  });
  img.ctx = ['ctx1', 'ctx2', 'ctx3', 'ctx4'].map((k) => out[k]);
  images.delete(id);
  images.set(id, img);
  // Evict the least recently used encodings (they are recomputed if needed again).
  for (const [k, v] of images) {
    if ([...images.values()].filter((i) => i.ctx).length <= MAX_ENCODED) break;
    if (k !== id && v.ctx) { v.ctx.forEach((t) => t.dispose()); v.ctx = null; }
  }
  return img.ctx;
}

const ctxFeeds = (ctx) => ({ ctx1: ctx[0], ctx2: ctx[1], ctx3: ctx[2], ctx4: ctx[3] });

async function reference(source, row, col) {
  const key = `${source}:${row}:${col}`;
  if (!refs.has(key)) {
    const ctx = await encoded(source);
    const out = await sessions.reference.run({
      ...ctxFeeds(ctx),
      point: new ort.Tensor('int64', BigInt64Array.from([BigInt(row), BigInt(col)]), [2]),
    });
    refs.set(key, ['ref1', 'ref2', 'ref3', 'ref4'].map((k) => out[k]));
  }
  return refs.get(key);
}

async function query({ target, source, row, col }) {
  const t0 = performance.now();
  const r = await reference(source, row, col);
  const ctx = await encoded(target);
  const out = await sessions.decoder.run({
    ...ctxFeeds(ctx), ref1: r[0], ref2: r[1], ref3: r[2], ref4: r[3],
  });
  const s = await out.scores.getData();
  out.scores.dispose?.();
  const data = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) data[i] = Math.round(Math.min(1, Math.max(0, s[i])) * 255);
  return { data, ms: performance.now() - t0 };
}

// ---------------------------------------------------------------- messages

let queue = Promise.resolve(); // sessions must not run concurrently

onmessage = (e) => {
  const msg = e.data;
  queue = queue.then(async () => {
    try {
      if (msg.type === 'init') await init();
      else if (msg.type === 'encode') {
        images.set(msg.id, { pixels: msg.pixels, width: msg.width, height: msg.height, ctx: null });
        const t0 = performance.now();
        await encoded(msg.id);
        postMessage({ type: 'encoded', id: msg.id, ms: performance.now() - t0 });
      } else if (msg.type === 'query') {
        const { data, ms } = await query(msg);
        postMessage({ type: 'scores', target: msg.target, source: msg.source, row: msg.row, col: msg.col, data, ms },
          [data.buffer]);
      } else if (msg.type === 'release') {
        const img = images.get(msg.id);
        img?.ctx?.forEach((t) => t.dispose());
        images.delete(msg.id);
        for (const k of [...refs.keys()]) if (k.startsWith(`${msg.id}:`)) refs.delete(k);
      }
    } catch (err) {
      const { pixels, ...request } = msg; // echo the request (without the image) so the page can match it
      postMessage({ ...request, type: 'error', request: msg.type, message: String(err?.message || err) });
    }
  });
};
