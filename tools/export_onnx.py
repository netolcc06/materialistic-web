"""Exports the Materialistic network to ONNX models for the web page.

    python tools/export_onnx.py --upstream ../materialistic \
        --checkpoint ../materialistic/checkpoints/materialistic_checkpoint/model.ckpt

Writes models/{encoder,reference,decoder}.onnx (the encoder split into parts
under 50 MB, the size GitHub accepts without warnings) and models/manifest.json.
Weights are stored as float16 and cast back to float32 when the model loads, so
computation stays in float32 while the download is half the size.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

sys.path.insert(0, os.path.dirname(__file__))
from model_parts import Decoder, Encoder, Reference, bicubic_matrix, load_upstream_network

PART_BYTES = 45 * 1024 * 1024


def export(module, args, path, input_names, output_names, dynamic_shapes):
    program = torch.onnx.export(module, args, dynamo=True, input_names=input_names,
                                output_names=output_names, dynamic_shapes=dynamic_shapes,
                                optimize=True)
    program.save(path)


def store_weights_as_fp16(path: str):
    """Rewrites float32 initializers as float16 + a Cast node back to float32."""
    model = onnx.load(path, load_external_data=True)
    g = model.graph
    casts = []
    for init in list(g.initializer):
        if init.data_type != onnx.TensorProto.FLOAT or np.prod(init.dims) < 16:
            continue
        arr = numpy_helper.to_array(init)
        name = init.name
        half = numpy_helper.from_array(arr.astype(np.float16), name + "__fp16")
        g.initializer.remove(init)
        g.initializer.append(half)
        casts.append(helper.make_node("Cast", [half.name], [name], to=onnx.TensorProto.FLOAT,
                                      name=name + "__cast"))
    for i, node in enumerate(casts):
        g.node.insert(i, node)
    onnx.checker.check_model(model)
    for f in os.listdir(os.path.dirname(path)):  # drop external data written by the exporter
        if f.startswith(os.path.basename(path)) and f != os.path.basename(path):
            os.remove(os.path.join(os.path.dirname(path), f))
    onnx.save(model, path)


def split(path: str) -> list[str]:
    data = open(path, "rb").read()
    if len(data) <= PART_BYTES:
        return [os.path.basename(path)]
    os.remove(path)
    names = []
    for i in range(0, len(data), PART_BYTES):
        name = f"{os.path.basename(path)}.part{len(names)}"
        open(os.path.join(os.path.dirname(path), name), "wb").write(data[i:i + PART_BYTES])
        names.append(name)
    return names


def write_manifest(out: str):
    """Lists each model's parts with a content hash, which the page uses as cache key."""
    models = {}
    for name in ("encoder", "reference", "decoder"):
        files = sorted((f for f in os.listdir(out) if f == f"{name}.onnx" or f.startswith(f"{name}.onnx.part")),
                       key=lambda f: int(f.rsplit("part", 1)[1]) if ".part" in f else 0)
        parts = []
        for f in files:
            data = open(os.path.join(out, f), "rb").read()
            parts.append({"file": f, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        models[name] = {"parts": parts, "bytes": sum(x["bytes"] for x in parts)}
    manifest = {"models": models,
                "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", help="Clone of github.com/prafull7/materialistic")
    p.add_argument("--checkpoint", help="Released model.ckpt")
    p.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "models"))
    p.add_argument("--manifest-only", action="store_true", help="Only rewrite models/manifest.json")
    args = p.parse_args()
    if args.manifest_only:
        return write_manifest(args.out)
    if not (args.upstream and args.checkpoint):
        p.error("--upstream and --checkpoint are required")
    os.makedirs(args.out, exist_ok=True)
    tmp = os.path.join(args.out, "_tmp")
    os.makedirs(tmp, exist_ok=True)

    net = load_upstream_network(args.upstream, args.checkpoint)
    encoder, reference, decoder = Encoder(net).eval(), Reference(net).eval(), Decoder(net).eval()

    # Non-square example so the exporter does not tie height to width.
    H, W = 512, 640
    h, w = H // 8, W // 8
    image = torch.randn(1, 3, H, W)
    ih, iw = torch.from_numpy(bicubic_matrix(h)), torch.from_numpy(bicubic_matrix(w))
    with torch.no_grad():
        ctxs = encoder(image, ih, iw)
        point = torch.tensor([200, 300], dtype=torch.int64)
        refs = reference(*ctxs, point)

    Dim = torch.export.Dim
    hd, wd = Dim("h", min=8, max=256), Dim("w", min=8, max=256)
    ctx_shapes = tuple({2: s * hd, 3: s * wd} for s in (4, 2, 1, 1))
    ctx_names = ["ctx1", "ctx2", "ctx3", "ctx4"]
    ref_names = ["ref1", "ref2", "ref3", "ref4"]

    jobs = [
        ("encoder", encoder, (image, ih, iw), ["image", "interp_h", "interp_w"], ctx_names,
         ({2: 8 * hd, 3: 8 * wd}, {0: hd}, {0: wd})),
        ("reference", reference, (*ctxs, point), ctx_names + ["point"], ref_names,
         ctx_shapes + (None,)),
        ("decoder", decoder, (*ctxs, *refs), ctx_names + ref_names, ["scores"],
         ctx_shapes + (None,) * 4),
    ]
    for name, module, ex, inames, onames, dyn in jobs:
        print(f"exporting {name} ...", flush=True)
        path = os.path.join(tmp, f"{name}.onnx")
        with torch.no_grad():
            export(module, ex, path, inames, onames, dyn)
        store_weights_as_fp16(path)
        for f in os.listdir(args.out):  # parts left by a previous export
            if f.startswith(f"{name}.onnx"):
                os.remove(os.path.join(args.out, f))
        final = os.path.join(args.out, f"{name}.onnx")
        os.replace(path, final)
        print(f"  {split(final)}", flush=True)
    os.rmdir(tmp) if not os.listdir(tmp) else None
    write_manifest(args.out)
    print("done")


if __name__ == "__main__":
    main()
