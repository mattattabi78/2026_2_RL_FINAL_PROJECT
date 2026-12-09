# Contextual Seed Bandit in ODE Diffusion Model with Drift (SRD)

2026 Introduction to Reinforcement Learning — final project 20211044 손정우

**Report (PDF)**: [google drive link](https://drive.google.com/file/d/1TwF0IWkYph3IBeNI9S_jX3-2Y8uCEgeX/view?usp=sharing)

SRD learns a small policy that perturbs the **initial noise seed** of a frozen flow-matching model (SiT-XL/2) so that the generated image becomes **rarer**, measured by the Rarity Score. The generator is never fine-tuned; only the seed changes.

## Method

- **Setup (contextual bandit)**: state = initial seed `z` and class `c`; action = perturbation `δ`; reward = Rarity Score of the generated image `r(G(z ⊕ δ, c))`.
- **Low-frequency action**: `δ` lives in a 64-dim low-frequency space (4 × 4 × 4 average-pooled seed). `z ⊕ δ` rotates the low-frequency component while preserving its norm, so the perturbed seed stays a valid Gaussian sample.
- **Policy**: a one-step generative policy

  $$\delta = \sigma\epsilon + g_\theta(z, c, \epsilon), \qquad \epsilon \sim \mathcal{N}(0, I)$$

  where `σ` is a fixed exploration scale and `g_θ` is a simple MLP.
- **Drift update**: for each sample `δ_i`,

```math
V(\delta_i) = \frac{\sum_j k(\delta_i, \delta'_j)\, w_j\, \delta'_j}{\sum_j k(\delta_i, \delta'_j)\, w_j} - \frac{\sum_{l \ne i} k(\delta_i, \delta_l)\, \delta_l}{\sum_{l \ne i} k(\delta_i, \delta_l)}, \qquad w_j = \mathrm{softmax}_j(r'_j / \beta)
```

  - Positive term: pulls toward high-reward samples of the previous policy (`δ'_j`, `r'_j`).
  - Negative term: pushes away from crowded samples of the current policy.
  - `k` is a Gaussian kernel with width `h = σ√64`.

  The policy is regressed onto the drifted targets:

  $$\mathcal{L}(\theta) = \frac{1}{N}\sum_i \big\| \delta_i - \mathrm{sg}(\delta_i + \eta\, V(\delta_i)) \big\|^2$$

## Environment

- Python 3.12.14
- PyTorch 2.14.1 (CUDA 13.0, cuDNN 9.24), torchvision 0.29.1
- GPU: NVIDIA GB10 (driver 580.159.03)

```bash
conda create -n srd python=3.12 -y && conda activate srd
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Setup

Repository layout:

```
.
├── README.md
├── requirements.txt
├── train_drift.py                    # training script (all classes, saves results as .pt)
├── [SiT_drift_training].ipynb        # low- vs high-frequency perturbation, drift test training, comparison with GRPO
├── [train check].ipynb               # loads results_drift_concepts/*.pt: before/after rarity histogram, 3×3 image grids
├── SiT/                              # SiT code (models.py, download.py)
├── Rarity-Score-main/src/            # rarity_score.py, improved_precision_recall.py
└── pretrained_models/
    └── SiT-XL-2-256x256.pt           # SiT-XL/2 checkpoint
```

### 1. SiT code and checkpoint

```bash
git clone https://github.com/willisma/SiT.git
```

- The checkpoint is downloaded automatically on the first run: `find_model('SiT-XL-2-256x256.pt')` saves it to `pretrained_models/` under the directory where you run the script.
- To download it manually, use the pre-trained SiT-XL/2 (256×256) link in the [SiT README](https://github.com/willisma/SiT) and save it as `pretrained_models/SiT-XL-2-256x256.pt`.
- The SD VAE (`stabilityai/sd-vae-ft-ema`) is downloaded automatically from Hugging Face.

### 2. ImageNet-1k (real images for the Rarity Score)

We use the parquet version of ImageNet-1k on Hugging Face ([ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k)). It is a gated dataset, so first accept the ImageNet terms of access on the dataset page, then log in and download the training shards:

```bash
pip install -U huggingface_hub
hf auth login                         # paste a Hugging Face access token
hf download ILSVRC/imagenet-1k --repo-type dataset --include "data/train-*" --local-dir imagenet-1k
```

- Set `IMAGENET_DIR = 'imagenet-1k/data'` in `train_drift.py` and `[SiT_drift_training].ipynb`.
- Images of one class are spread across all shards, so download every training shard (`train-*.parquet`).
- For each class, all training images (about 1,300, resized to 256 × 256) define the real manifold for the Rarity Score.

### 3. Paths

Edit the paths to match your machine: `sys.path` and `IMAGENET_DIR` at the top of `train_drift.py`, and `YOUR_DIR` and `IMAGENET_DIR` in `[SiT_drift_training].ipynb`.
## Usage

```bash
nohup python train_drift.py > train_drift.log 2>&1 &
tail -f train_drift.log
```

- `LABELS`: ImageNet classes to train on (`name: label`).
- `ANCHOR_SEEDS`: anchor seeds per class. A class that is not listed gets 9 seeds automatically: among seeds 0–99, the ones with the lowest non-zero Rarity Score.
- Default hyperparameters: 20 epochs, 16 samples per anchor, `σ = 0.1`, `β = 3.0`, `η = 1.0`, Adam with lr `3e-3`, 20-step Euler ODE sampling with CFG 4.0.
- Classes that already have a result file are skipped, so the script can be resumed.

### Output

One file per class: `results_drift_concepts/{class}.pt`

| Key | Shape | Description |
|---|---|---|
| `rewards` | (epochs, anchors, samples) | Rarity Score of every explored sample |
| `sample_rarity` | (epochs, anchors) | Mean reward per anchor |
| `spread` | (epochs, anchors) | Spread of `δ` per anchor |
| `sample_delta` | (epochs, anchors, samples, 64) | Explored perturbations |
| `sample_images` | (epochs, anchors, samples, 3, 256, 256) | Explored images (uint8) |
| `anchor_seeds`, `anchor_rarity`, `anchor_images` | | Anchor seeds and their original images and scores |
| `policy`, `config` | | Trained policy weights and hyperparameters |

```python
run = torch.load('results_drift_concepts/zebra.pt', weights_only=False)
```
