<div align="center">

<h1>CODI: Improving Self-Supervised Vision Transformers with Cross Distillation</h1>

<p>Siran Dai · Qianqian Xu · Peisong Wen · Yang Liu · Xiaochun Cao · Qingming Huang</p>

<p><b>NeurIPS 2026</b></p>

<p>
<a href="https://eldercatsam.github.io/CODI/static/CODI_paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-e0452f?style=flat-square" alt="Paper"></a>
<a href="https://eldercatsam.github.io/CODI/"><img src="https://img.shields.io/badge/Project-Page-7a4fd0?style=flat-square" alt="Project page"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2a7f62?style=flat-square" alt="License"></a>
</p>

</div>

This repository contains the PyTorch code to pretrain CODI on ImageNet-1k from scratch and the pretrained checkpoints reported in the paper.

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of CODI">
</p>

## Method

CODI keeps the DINOv2 architecture and recipe and changes only the target of the masked-patch (iBOT) loss. The teacher patch distribution of every masked patch is mixed with the teacher `[CLS]` distribution of the same view:

```math
\tilde{p}^{\,p}_t(x_i) = (1-\alpha)\, p^{\,p}_t(x_i) + \alpha\, p^{\,cls}_t(x), \qquad \alpha = 0.1
```

This is implemented in [`iBOTPatchLoss.mix_cls_into_patch_targets`](codi/loss/ibot_patch_loss.py), and the targets are built in [`SSLMetaArch.forward_backward`](codi/train/ssl_meta_arch.py). The config key is `ibot.cls_mix_ratio`.

## Pretrained models

All models use patch size 14 and 4 register tokens and are pretrained on ImageNet-1k. The files contain backbone weights only.

<table>
<thead>
<tr><th rowspan="2">Model</th><th rowspan="2">Params</th><th rowspan="2">Epochs</th><th colspan="3">Segmentation (mIoU)</th><th colspan="2">k-NN</th><th colspan="2">Linear</th><th rowspan="2">Download</th></tr>
<tr><th>COCO</th><th>ADE20K</th><th>VOC</th><th>top-1</th><th>top-5</th><th>top-1</th><th>top-5</th></tr>
</thead>
<tbody>
<tr><td nowrap><b>ViT-S/14</b></td><td align="center">21M</td><td align="center">800</td><td align="center">50.3</td><td align="center">30.8</td><td align="center">73.1</td><td align="center">77.1</td><td align="center">91.7</td><td align="center">78.3</td><td align="center">94.1</td><td align="center"><a href="https://github.com/EldercatSAM/CODI/raw/main/checkpoints/codi_vits14_reg4_in1k_800ep.pth">checkpoint</a></td></tr>
<tr><td nowrap><b>ViT-B/14</b></td><td align="center">86M</td><td align="center">400</td><td align="center">55.1</td><td align="center">36.3</td><td align="center">77.2</td><td align="center">79.2</td><td align="center">90.8</td><td align="center">81.2</td><td align="center">95.5</td><td align="center"><a href="VITB_URL">checkpoint</a></td></tr>
<tr><td nowrap><b>ViT-L/14</b></td><td align="center">304M</td><td align="center">200</td><td align="center">58.1</td><td align="center">40.6</td><td align="center">80.1</td><td align="center">81.2</td><td align="center">91.7</td><td align="center">82.6</td><td align="center">96.2</td><td align="center"><a href="VITL_URL">checkpoint</a></td></tr>
</tbody>
</table>

Segmentation uses a linear head and classification uses k-NN and linear probes, all on frozen features. See the paper for the evaluation protocols.


```python
import torch
from codi.models.vision_transformer import vit_small  # vit_small / vit_base / vit_large

model = vit_small(
    img_size=224, patch_size=14, init_values=1e-5, block_chunks=0,
    num_register_tokens=4, interpolate_antialias=True, interpolate_offset=0.0,
)
model.load_state_dict(torch.load("checkpoints/codi_vits14_reg4_in1k_800ep.pth", map_location="cpu"))
model = model.cuda().eval()

with torch.no_grad():
    out = model.forward_features(images.cuda())  # images: (B, 3, H, W), ImageNet-normalized, H and W multiples of 14
cls_token, patch_tokens = out["x_norm_clstoken"], out["x_norm_patchtokens"]
```

With xFormers installed, the attention layers run on GPU only. To run on CPU, set `XFORMERS_DISABLED=1`.

## Reproducing the pretraining

### 1. Installation

The code was tested with Python 3.9, CUDA 11.8, PyTorch 2.2.1 and xFormers 0.0.25. Training requires xFormers.

```bash
git clone https://github.com/EldercatSAM/CODI.git && cd CODI
conda create -n codi python=3.9 -y && conda activate codi
pip install -r requirements.txt
```

### 2. Data preparation

Pretraining uses the ImageNet-1k training set in the [DINOv2 layout](https://github.com/facebookresearch/dinov2#data-preparation):

```
<IMAGENET_ROOT>/
├── train/n01440764/n01440764_10026.JPEG ...
├── val/n01440764/ILSVRC2012_val_00000293.JPEG ...
└── labels.txt        # one "<wnid>,<class name>" line per class, e.g. "n01440764,tench"
```

The dataset class reads metadata files (`entries-TRAIN.npy`, `class-ids-TRAIN.npy`, ...) from an `<IMAGENET_EXTRA>` folder, which can be the same as `<IMAGENET_ROOT>`. Generate them once (this can take a while):

```python
from codi.data.datasets import ImageNet

for split in ImageNet.Split:
    ImageNet(split=split, root="<IMAGENET_ROOT>", extra="<IMAGENET_EXTRA>").dump_extra()
```

### 3. Pretraining

All models were trained on a single node with 8 GPUs:

```bash
bash scripts/train.sh vits14 <IMAGENET_ROOT> <IMAGENET_EXTRA> <OUTPUT_DIR>  
```

- **Overrides.** Extra `key=value` arguments override the config, e.g. `train.num_workers=8`. The configs are [`codi/configs/ssl_default_config.yaml`](codi/configs/ssl_default_config.yaml) plus the per-model files in [`codi/configs/train/`](codi/configs/train/).
- **GPU count.** The learning rate is `2e-3 · sqrt(global_batch / 1024)`. Changing the number of GPUs (`NGPUS=...`) or `train.batch_size_per_gpu` therefore changes the recipe.
- **Resuming.** Training resumes automatically from the latest checkpoint in `<OUTPUT_DIR>`. Use a new `<OUTPUT_DIR>` to start from scratch.
- **Outputs.** Every `evaluation.eval_period_iterations` iterations, the student and teacher weights are written to `<OUTPUT_DIR>/eval/training_<iteration>/{student,teacher}_checkpoint.pth`.


## Code structure

```
codi/
├── train/ssl_meta_arch.py     teacher/student, target construction (CODI mixing), losses
├── train/train.py             training loop, schedules, checkpointing
├── loss/                      DINO, CODI and KoLeo losses
├── layers/attention.py        xFormers attention, with optional CLS->patch attention capture for the teacher
├── models/vision_transformer.py
├── data/                      ImageNet dataset, multi-crop augmentation, masking, samplers
└── configs/                   default config and per-model configs
checkpoints/                   model weights 
scripts/train.sh               launcher (torchrun)
scripts/export_backbone.py     training checkpoint -> backbone state_dict
```

## Acknowledgement

CODI is built on [DINOv2](https://github.com/facebookresearch/dinov2) by Meta AI Research. The `codi` package is derived from the DINOv2 code base and has been modified for CODI.

## License

This repository is released under the Apache License 2.0, the same license as DINOv2. See [LICENSE](LICENSE).

## Citation

```bibtex
@inproceedings{dai2026codi,
  title     = {CODI: Improving Self-Supervised Vision Transformers with Cross Distillation},
  author    = {Dai, Siran and Xu, Qianqian and Wen, Peisong and Liu, Yang and Cao, Xiaochun and Huang, Qingming},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
