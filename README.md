# Materialistic in the browser

**Live demo: https://netolcc06.github.io/materialistic-web/**

An unofficial browser port of
[**Materialistic: Selecting Similar Materials in Images**](https://arxiv.org/abs/2305.13291)
(Prafull Sharma, Julien Philip, Michaël Gharbi, William T. Freeman, Frédo Durand, Valentin Deschaintre —
ACM Transactions on Graphics, SIGGRAPH 2023).
Click a pixel and the network selects every region of the image made of the same material.

The pretrained model released with the [original code](https://github.com/prafull7/materialistic)
runs entirely in the browser with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) on WebGPU.
Images never leave your computer.

## Features

Only what the paper and the authors' demo describe:

- **Click to select** a material; the network predicts a per-pixel similarity score in [0, 1].
- **Positive and negative clicks**, each with its own threshold. As in the paper, positive scores
  are merged with a per-pixel maximum and thresholded; the same is done for negative clicks and
  that region is removed from the selection.
- **Cross-image selection**: a click on one image also selects the same material in the other open
  images, by reusing the reference embedding of the clicked pixel.
- Views of the result as an **overlay**, a **binary mask** or the **per-pixel scores**, and PNG
  downloads of the mask and the scores at the original image resolution.

## Browser requirements

A browser with WebGPU (recent Chrome or Edge on desktop). Without WebGPU the page falls back to the
CPU, which works but takes about a minute per image. The first visit downloads ~200 MB of weights,
which are then cached by the browser.

## How it works

The upstream network runs everything for every click. Here it is split in three ONNX models so the
expensive part runs once per image:

| Model | Input → output | When |
| --- | --- | --- |
| `encoder` | image → four context maps (DINO ViT-B/8 blocks 3, 6, 9, 12, readout projection, 1×1 conv, upsampling) | once per image |
| `reference` | context maps + clicked pixel → four reference embeddings | once per click |
| `decoder` | context maps + reference embeddings → scores (sigmoid cross-attention, DPT-style fusion, per-pixel MLP) | once per click and image |

The parts reuse the upstream modules and weights unchanged ([tools/model_parts.py](tools/model_parts.py)).
Images keep their aspect ratio: the short side is resized to 512 px (the training resolution), the long
side is capped at 896 px (so DINO's attention fits in the memory of 8 GB GPUs), and both are rounded
to multiples of 8. DINO's positional embedding is
interpolated with the same bicubic weights PyTorch uses, computed in [js/posembed.js](js/posembed.js).
Weights are stored as float16 to halve the download and cast back to float32 for inference.

Against the upstream PyTorch model, the exported models give binary masks (threshold 0.5) that agree
on more than 99.9% of the pixels; the mean absolute score difference is about 1e-4.

## Regenerating the models

```bash
git clone https://github.com/prafull7/materialistic ../materialistic
# download the pretrained checkpoint linked in its README into ../materialistic/checkpoints/
pip install torch onnx onnxscript onnxruntime
python tools/export_onnx.py --upstream ../materialistic \
    --checkpoint ../materialistic/checkpoints/materialistic_checkpoint/model.ckpt
python tools/verify_onnx.py --upstream ../materialistic \
    --checkpoint ../materialistic/checkpoints/materialistic_checkpoint/model.ckpt --image photo.jpg
```

## Credits and license

The method, the network and the pretrained weights are the work of the paper's authors. This
repository only converts the released checkpoint and adds the web interface. The original repository
does not state a license; please refer to the authors for terms of use of the model.

```bibtex
@article{10.1145/3592390,
  author = {Sharma, Prafull and Philip, Julien and Gharbi, Micha\"{e}l and Freeman, Bill and Durand, Fredo and Deschaintre, Valentin},
  title = {Materialistic: Selecting Similar Materials in Images},
  year = {2023},
  journal = {ACM Trans. Graph.},
  volume = {42},
  number = {4},
  articleno = {154},
  doi = {10.1145/3592390}
}
```
