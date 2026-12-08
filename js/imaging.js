// Pixel helpers: combining clicks into a selection and drawing it.

/**
 * Selection rule from the paper: positive clicks are merged with a per-pixel
 * max of their scores and thresholded; negative clicks are merged the same
 * way with their own threshold, and that region is removed from the selection.
 *
 * Returns a signed field f in score units; a pixel is selected iff f > 0.
 * Keeping it continuous lets the mask be resized with smooth edges.
 */
export function selectionField(P, N, tPos, tNeg) {
  const f = new Float32Array(P.length);
  const tp = tPos * 255;
  const tn = tNeg * 255;
  for (let i = 0; i < P.length; i++) {
    const a = P[i] - tp;
    f[i] = (N ? Math.min(a, tn - N[i]) : a) / 255;
  }
  return f;
}

export function maxInto(target, src) {
  for (let i = 0; i < src.length; i++) if (src[i] > target[i]) target[i] = src[i];
}

function smooth(f) {
  const soft = 0.015;
  const t = Math.min(1, Math.max(0, (f + soft) / (2 * soft)));
  return 255 * t * t * (3 - 2 * t);
}

export function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  return c;
}

export function grayToCanvas(values, w, h) {
  const c = makeCanvas(w, h);
  const id = new ImageData(w, h);
  for (let i = 0, j = 0; i < values.length; i++, j += 4) {
    id.data[j] = id.data[j + 1] = id.data[j + 2] = values[i];
    id.data[j + 3] = 255;
  }
  c.getContext('2d').putImageData(id, 0, 0);
  return c;
}

/** Anti-aliased selection mask (0..255) of a field. */
export function fieldToMask(f) {
  const m = new Uint8ClampedArray(f.length);
  for (let i = 0; i < f.length; i++) m[i] = smooth(f[i]);
  return m;
}

/** Resizes a grayscale canvas to outW x outH (bilinear) and returns one channel. */
export function resizeGray(src, outW, outH) {
  const c = makeCanvas(outW, outH);
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, 0, 0, outW, outH);
  const d = ctx.getImageData(0, 0, outW, outH).data;
  const out = new Uint8ClampedArray(outW * outH);
  for (let i = 0, j = 0; i < out.length; i++, j += 4) out[i] = d[j];
  return out;
}

/**
 * Image at network resolution for one view:
 *  'overlay': selection tinted in `rgb` with an outline (transparent elsewhere)
 *  'mask':    selection in white on black
 *  'scores':  max score of the positive clicks, in grayscale
 */
export function buildView(mode, w, h, sel, rgb) {
  const id = new ImageData(w, h);
  const d = id.data;
  if (mode === 'scores') {
    for (let i = 0, j = 0; i < sel.P.length; i++, j += 4) {
      d[j] = d[j + 1] = d[j + 2] = sel.P[i];
      d[j + 3] = 255;
    }
    return id;
  }
  if (mode === 'mask') {
    for (let i = 0, j = 0; i < sel.f.length; i++, j += 4) {
      d[j] = d[j + 1] = d[j + 2] = smooth(sel.f[i]);
      d[j + 3] = 255;
    }
    return id;
  }
  const f = sel.f;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (f[i] <= 0) continue;
      const j = i * 4;
      const edge = (x > 0 && f[i - 1] <= 0) || (x < w - 1 && f[i + 1] <= 0) ||
                   (y > 0 && f[i - w] <= 0) || (y < h - 1 && f[i + w] <= 0);
      d[j] = rgb[0]; d[j + 1] = rgb[1]; d[j + 2] = rgb[2];
      d[j + 3] = edge ? 255 : 120;
    }
  }
  return id;
}

export function canvasToBlob(canvas) {
  return new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
}

export function downloadBlob(blob, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
