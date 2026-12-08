// Bicubic interpolation weights for DINO's positional embedding.
// Mirrors bicubic_matrix() in tools/model_parts.py: PyTorch upsample_bicubic2d
// with align_corners=False, scale (outSize + 0.1) / inSize, A = -0.75 and
// clamped borders, which is how DINO resizes its 28x28 grid.

export function bicubicMatrix(outSize, inSize = 28) {
  const A = -0.75;
  const scale = (outSize + 0.1) / inSize;
  const m = new Float64Array(outSize * inSize);
  for (let i = 0; i < outSize; i++) {
    const src = (i + 0.5) / scale - 0.5;
    const x0 = Math.floor(src);
    const t = src - x0;
    const w = [
      ((A * (t + 1) - 5 * A) * (t + 1) + 8 * A) * (t + 1) - 4 * A,
      ((A + 2) * t - (A + 3)) * t * t + 1,
      ((A + 2) * (1 - t) - (A + 3)) * (1 - t) * (1 - t) + 1,
      ((A * (2 - t) - 5 * A) * (2 - t) + 8 * A) * (2 - t) - 4 * A,
    ];
    for (let k = 0; k < 4; k++) {
      const j = Math.min(Math.max(x0 - 1 + k, 0), inSize - 1);
      m[i * inSize + j] += w[k];
    }
  }
  return Float32Array.from(m);
}
