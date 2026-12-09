# 개념 4개 × 개념별 앵커 시드 9개: drift 정책 학습 후 history를 pt로 저장
import sys, os, io, contextlib
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import pyarrow.dataset as pads
from PIL import Image, ImageOps
from tqdm import tqdm
from diffusers.models import AutoencoderKL
from torchvision.transforms.functional import normalize

sys.path += ['/home/jeongwoo/workspace/RL/Final/SiT', '/home/jeongwoo/workspace/RL/Final/Rarity-Score-main/src']
from models import SiT_models
from download import find_model
from rarity_score import MANIFOLD
from improved_precision_recall import IPR



LABELS = {
    'airliner': 404, 'rocking_chair': 765, 'tabby_cat': 281, 'golden_retriever': 207,
    'goldfish': 1, 'ostrich': 9, 'bald_eagle': 22, 'macaw': 88, 'hummingbird': 94, 'jellyfish': 107, 'flamingo': 130, 'king_penguin': 145,
    'siberian_husky': 250, 'arctic_fox': 279, 'lion': 291, 'tiger': 292, 'monarch_butterfly': 323, 'wood_rabbit': 330, 'zebra': 340, 'giant_panda': 388,
    'balloon': 417, 'castle': 483, 'convertible': 511, 'school_bus': 779, 'sports_car': 817,
    'cheeseburger': 933, 'granny_smith': 948, 'pizza': 963, 'alp': 970, 'volcano': 980,
}
ANCHOR_SEEDS = {}   

NUM_ANCHORS, SEARCH_SEEDS = 9, list(range(100))

EPOCHS, NUM_EXPLORE, SIGMA, BETA, DRIFT_SIZE, LR = 20, 16, 0.1, 3.0, 1.0, 3e-3      # 에폭, 앵커당 샘플 수, 탐색 σ, β, drift 보폭, 학습률
IMAGENET_DIR = '/home/jeongwoo/workspace/imagenet-1k/data'
NEAREST_K = 20
INFERENCE_STEPS = 20
DIFFUSION_SEED_DIM = 4 * 32 * 32
ACT_RES = 4
ACT_DIM = 4 * ACT_RES * ACT_RES                                                      # 저주파 행동 차원 (64)
KERNEL_WIDTH = SIGMA * ACT_DIM ** 0.5                                                # 커널 폭
RESULT_DIR = 'results_drift_concepts'

# ---------------- Real images and rarity score ----------------
ipr = IPR(batch_size=64)

def feat(img):   # img: (n, 3, H, W), [0, 1] → VGG16 fc2 특징
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):  
        return ipr.extract_features(normalize(img.contiguous(), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))

real_images = pads.dataset([os.path.join(IMAGENET_DIR, f) for f in sorted(os.listdir(IMAGENET_DIR)) if f.startswith('train-')])
MANIFOLDS = {}
for name, label in LABELS.items():
    tbl = real_images.to_table(columns=['image'], filter=pads.field('label') == label)
    real = torch.stack([torch.from_numpy(np.array(ImageOps.fit(Image.open(io.BytesIO(r['bytes'])).convert('RGB'), (256, 256))))
                        for r in tbl.column('image').to_pylist()]).permute(0, 3, 1, 2) / 255
    real_feat = feat(real)
    MANIFOLDS[name] = MANIFOLD(real_features=real_feat, fake_features=real_feat, device='cuda')   

def compute_rarity(images, name):   
    return torch.as_tensor(MANIFOLDS[name].rarity(k=NEAREST_K, samples=feat(images))[0]).float()

# ---------------- Diffusion model ----------------
model = SiT_models['SiT-XL/2'](input_size=32, num_classes=1000).cuda().eval().requires_grad_(False)
model.load_state_dict(find_model('SiT-XL-2-256x256.pt'))
vae = AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-ema').cuda().requires_grad_(False)

@torch.no_grad()
def sample(y, x, T=20, cfg=4.0):   # x: 초기 노이즈 (n, 4, 32, 32)
    y_null = torch.full_like(y, 1000)                                              
    for i in range(T, 0, -1):                                                
        t = torch.full((len(y),), 1 - i / T, device='cuda')                      
        with torch.autocast('cuda', dtype=torch.bfloat16):                         
            v_c, v_u = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, y_null])).float().chunk(2)
        x = x + (v_u + cfg * (v_c - v_u)) / T                                      
    return ((vae.decode(x / 0.18215).sample + 1) / 2).clamp(0, 1).cpu()           

def generate_images(seeds, label):
    return torch.cat([sample(torch.full((len(x),), label, device='cuda'), x.view(-1, 4, 32, 32), T=INFERENCE_STEPS) for x in seeds.split(32)])

# ---------------- Low-frequency perturbation ----------------
def extract_low_frequency(z):
    return F.avg_pool2d(z.view(-1, 4, 32, 32), 32 // ACT_RES).flatten(1)

def upsample(a):
    return F.interpolate(a.view(-1, 4, ACT_RES, ACT_RES), size=32, mode='nearest').flatten(1)

def perturb_seed_low(z, delta):   
    low_freq = extract_low_frequency(z)
    new_low_freq = low_freq.norm(dim=1, keepdim=True) * F.normalize(low_freq + delta, dim=1)
    return z + upsample(new_low_freq - low_freq)

def make_seeds(seeds):
    return torch.cat([torch.randn(1, DIFFUSION_SEED_DIM, generator=torch.Generator().manual_seed(s)) for s in seeds]).cuda()

# ---------------- Policy, drift ----------------
class Policy(nn.Module):   # δ = σε + g_θ(z, c, ε)
    def __init__(self, E=16, h=768):
        super().__init__()
        self.emb = nn.Embedding(1000, E)
        self.net = nn.Sequential(
            nn.Linear(2 * ACT_DIM + E, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
            nn.Linear(h, ACT_DIM)
        )
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)   

    def forward(self, z, c, eps):
        return SIGMA * eps + self.net(torch.cat([8 * extract_low_frequency(z), self.emb(c), eps], 1))

def kernel_matrix(X, P):  
    return torch.exp(-torch.cdist(X, P) ** 2 / (2 * KERNEL_WIDTH ** 2))

def to_uint8(images):  
    return (images * 255).round().to(torch.uint8)

def find_anchor_seeds(name, label):  
    r = compute_rarity(generate_images(make_seeds(SEARCH_SEEDS), label), name)
    nonzero = (r > 0).nonzero().squeeze(1)
    return [SEARCH_SEEDS[i] for i in nonzero[r[nonzero].argsort()[:NUM_ANCHORS]]]

def train(name, label, anchor_seeds):
    torch.manual_seed(0)
    num_anchors = len(anchor_seeds)
    anchor_z = make_seeds(anchor_seeds)                                             
    anchor_batch = anchor_z.repeat_interleave(NUM_EXPLORE, 0)                        
    anchor_labels = torch.full((len(anchor_batch),), label, device='cuda')
    anchor_id = torch.arange(num_anchors, device='cuda').repeat_interleave(NUM_EXPLORE)
    same_anchor = (anchor_id[:, None] == anchor_id[None, :]).float()             

    policy = Policy().cuda()
    optimizer = torch.optim.Adam(policy.parameters(), LR)
    history = {'rewards': [], 'sample_rarity': [], 'spread': [], 'sample_delta': [], 'sample_images': []}

    previous = None
    for epoch in tqdm(range(EPOCHS), desc=name):
        eps = torch.randn(len(anchor_batch), ACT_DIM, device='cuda')
        delta = policy(anchor_batch, anchor_labels, eps)                             
        with torch.no_grad():
            current = delta.detach()
            sample_images = generate_images(perturb_seed_low(anchor_batch, current), label)
            rewards = compute_rarity(sample_images, name).cuda()                   
            if previous is not None:
                previous_delta, previous_rewards = previous
                reward_weights = torch.softmax(previous_rewards.view(num_anchors, NUM_EXPLORE) / BETA, 1).view(-1)   
                positive_weights = kernel_matrix(current, previous_delta) * same_anchor * reward_weights[None]
                negative_weights = (kernel_matrix(current, current) * same_anchor).fill_diagonal_(0)
                drift = positive_weights @ previous_delta / positive_weights.sum(1, keepdim=True) - negative_weights @ current / negative_weights.sum(1, keepdim=True)

        if previous is not None:
            loss = ((delta - (current + DRIFT_SIZE * drift)) ** 2).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        previous = (current, rewards)

        history['rewards'].append(rewards.view(num_anchors, NUM_EXPLORE).cpu())                                   # (A, N) 샘플별 rarity
        history['sample_rarity'].append(rewards.view(num_anchors, NUM_EXPLORE).mean(1).cpu())                     # (A,)
        history['spread'].append(current.view(num_anchors, NUM_EXPLORE, -1).std(1).norm(dim=-1).cpu())           # (A,)
        history['sample_delta'].append(current.view(num_anchors, NUM_EXPLORE, -1).cpu())                          # (A, N, ACT_DIM)
        history['sample_images'].append(to_uint8(sample_images).view(num_anchors, NUM_EXPLORE, *sample_images.shape[1:]))   # (A, N, 3, 256, 256) 

    with torch.no_grad(): anchor_images = generate_images(anchor_z, label)
    run = {k: torch.stack(v) for k, v in history.items()}                           
    run.update(concept=name, label=label, anchor_seeds=anchor_seeds,
               anchor_rarity=compute_rarity(anchor_images, name), anchor_images=to_uint8(anchor_images),
               policy=policy.state_dict(),
               config=dict(EPOCHS=EPOCHS, NUM_EXPLORE=NUM_EXPLORE, SIGMA=SIGMA, BETA=BETA, DRIFT_SIZE=DRIFT_SIZE, LR=LR, KERNEL_WIDTH=KERNEL_WIDTH))
    return run

# ---------------- 실행 ----------------
os.makedirs(RESULT_DIR, exist_ok=True)
for name, label in LABELS.items():
    path = os.path.join(RESULT_DIR, f'{name}.pt')
    if os.path.exists(path): continue                                               
    anchor_seeds = ANCHOR_SEEDS.get(name) or find_anchor_seeds(name, label)
    print(f'[{name}] anchor seeds {anchor_seeds}', flush=True)
    run = train(name, label, anchor_seeds)
    torch.save(run, path)
    mean_r = (run['rewards'] * (run['rewards'] > 0)).sum((1, 2)) / (run['rewards'] > 0).sum((1, 2))  
    