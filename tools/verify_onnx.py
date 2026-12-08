"""Checks the exported ONNX models against the upstream PyTorch network.

    python tools/verify_onnx.py --upstream ../materialistic \
        --checkpoint ../materialistic/checkpoints/materialistic_checkpoint/model.ckpt \
        --image some_photo.jpg [--image other.jpg ...]

For each image it compares, at a few query pixels, the scores of the ONNX
pipeline with:
  * the upstream Transformer.forward, on a 512x512 resize (the only size the
    upstream code accepts), and
  * the PyTorch parts in model_parts.py at the aspect-preserving size the page uses.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from model_parts import Decoder, Encoder, Reference, bicubic_matrix, load_upstream_network

MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def processing_size(w, h, short_side=512, long_side=896):
    """Same rule as js/main.js: short side 512, long side at most 896, multiples of 8."""
    s = short_side / min(w, h)
    if max(w, h) * s > long_side:
        s = long_side / max(w, h)
    return max(8, round(w * s / 8) * 8), max(8, round(h * s / 8) * 8)


def load(path, size):
    img = Image.open(path).convert("RGB").resize(size, Image.BICUBIC)
    x = np.asarray(img, np.float32).transpose(2, 0, 1)[None] / 255.0
    return ((x - MEAN) / STD).astype(np.float32)


def session(models, name):
    parts = sorted(f for f in os.listdir(models) if f.startswith(name + ".onnx"))
    data = b"".join(open(os.path.join(models, f), "rb").read() for f in parts)
    return ort.InferenceSession(data, providers=["CPUExecutionProvider"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", action="append", required=True)
    p.add_argument("--models", default=os.path.join(os.path.dirname(__file__), "..", "models"))
    args = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_upstream_network(args.upstream, args.checkpoint).to(dev)
    enc_pt, ref_pt, dec_pt = Encoder(net).eval(), Reference(net).eval(), Decoder(net).eval()
    enc, ref, dec = (session(args.models, n) for n in ("encoder", "reference", "decoder"))

    def run_onnx(x, pt):
        h, w = x.shape[2] // 8, x.shape[3] // 8
        ctx = enc.run(None, {"image": x, "interp_h": bicubic_matrix(h), "interp_w": bicubic_matrix(w)})
        feeds = dict(zip(["ctx1", "ctx2", "ctx3", "ctx4"], ctx))
        refs = ref.run(None, {**feeds, "point": np.array(pt, np.int64)})
        return dec.run(None, {**feeds, **dict(zip(["ref1", "ref2", "ref3", "ref4"], refs))})[0][0]

    for path in args.image:
        w0, h0 = Image.open(path).size
        for label, size in (("512x512 vs upstream forward", (512, 512)),
                            ("aspect-preserving vs PyTorch parts", processing_size(w0, h0))):
            x = load(path, size)
            H, W = x.shape[2:]
            for fy, fx in ((0.3, 0.3), (0.5, 0.5), (0.75, 0.6)):
                pt = (int(H * fy), int(W * fx))
                ours = run_onnx(x, pt)
                with torch.no_grad():
                    xt = torch.from_numpy(x).to(dev)
                    if size == (512, 512):
                        theirs = net(xt, torch.tensor([pt]))[0][0].float().cpu().numpy()
                    else:
                        ctx = enc_pt(xt, *(torch.from_numpy(bicubic_matrix(n)).to(dev) for n in (H // 8, W // 8)))
                        theirs = dec_pt(*ctx, *ref_pt(*ctx, torch.tensor(pt, device=dev)))[0].float().cpu().numpy()
                d = np.abs(ours - theirs)
                agree = ((ours > 0.5) == (theirs > 0.5)).mean() * 100
                print(f"{os.path.basename(path)} {W}x{H} [{label}] point {pt}: "
                      f"max|diff| {d.max():.4f}  mean {d.mean():.5f}  mask agreement {agree:.3f}%  "
                      f"selected {(theirs > 0.5).mean() * 100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
