"""
Batch size vs speed benchmark for DINOv2 adversarial training.
Tests: PGD-7 attack + model update step (simulated training step).
Reports: images/sec, time/epoch (1.28M imgs), peak GPU mem.
"""
import os, sys, time, torch, torch.nn as nn, torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import glob

STORE    = "/groups/binxuwang/binxuwanglab/Harvard_Transfer"
HUB_DIR  = f"{STORE}/torch_cache/hub"
VAL_DIR  = f"{STORE}/Datasets/imagenet-valid/valid"
VAL_TXT  = f"{STORE}/Datasets/imagenet-valid/val.txt"
CACHE_4L = f"{HUB_DIR}/checkpoints/dinov2_vitb14_reg4_linear4_head.pth"

device = 'cuda'
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Total GPU mem: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB\n")

# ── Load model ────────────────────────────────────────────────────────────────
sys.path.insert(0, f"{HUB_DIR}/facebookresearch_dinov2_main")
os.environ['TORCH_HOME'] = f"{STORE}/torch_cache"
from dinov2.models.vision_transformer import vit_base

model = vit_base(patch_size=14, img_size=518, num_register_tokens=4,
                 block_chunks=0, init_values=1e-5)
model.load_state_dict(torch.load(f"{HUB_DIR}/checkpoints/dinov2_vitb14_reg4_pretrain.pth",
                                  map_location='cpu', weights_only=False))
model = model.to(device).train()

# Linear head (4-layer)
head = nn.Linear(3840, 1000)
head.load_state_dict(torch.load(CACHE_4L, map_location='cpu', weights_only=False))
head = head.to(device).train()

optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()),
                               lr=1e-4, weight_decay=0.05)

MEAN = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).to(device)
STD  = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).to(device)
norm = lambda x: (x - MEAN) / STD

IN1K_TRAIN = 1_281_167

# ── PGD-7 attack ──────────────────────────────────────────────────────────────
def pgd7_attack(imgs, labels, eps=4/255):
    step_size = 2.5 * eps / 7
    delta = torch.zeros_like(imgs).uniform_(-eps, eps)
    delta = (torch.clamp(imgs + delta, 0, 1) - imgs).detach().requires_grad_(True)
    for _ in range(7):
        feats = model.get_intermediate_layers(norm(imgs + delta), n=4, return_class_token=True)
        lin_in = torch.cat([feats[0][1], feats[1][1], feats[2][1], feats[3][1],
                            feats[3][0].mean(1)], dim=1)
        loss = F.cross_entropy(head(lin_in), labels)
        loss.backward()
        with torch.no_grad():
            d = torch.clamp(delta + step_size * delta.grad.sign(), -eps, eps)
            d = torch.clamp(imgs + d, 0, 1) - imgs
        delta = d.detach().requires_grad_(True)
    return (imgs + delta).detach()

# ── Load images ───────────────────────────────────────────────────────────────
with open(VAL_TXT) as f:
    entries = [(l.split()[0], int(l.split()[1])) for l in f]

transform = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                       T.CenterCrop(224), T.ToTensor()])

# Preload enough images for the largest batch
MAX_IMGS = 512
imgs_preloaded, labs_preloaded = [], []
for fname, lbl in entries[:MAX_IMGS]:
    imgs_preloaded.append(transform(Image.open(f"{VAL_DIR}/{fname}").convert('RGB')))
    labs_preloaded.append(lbl)
imgs_preloaded = torch.stack(imgs_preloaded).to(device)
labs_preloaded = torch.tensor(labs_preloaded, dtype=torch.long).to(device)
print(f"Preloaded {MAX_IMGS} images\n")

# ── Benchmark ─────────────────────────────────────────────────────────────────
BATCH_SIZES = [16, 32, 64, 128, 256]
N_WARMUP = 1   # warmup steps (excluded from timing)
N_STEPS  = 3   # timed steps

print(f"{'Batch':>6}  {'img/s':>8}  {'s/step':>8}  {'hrs/epoch':>10}  {'peak_mem':>10}  {'status'}")
print("-" * 70)

for bs in BATCH_SIZES:
    if bs > MAX_IMGS:
        print(f"{bs:>6}  {'—':>8}  {'—':>8}  {'—':>10}  {'—':>10}  skipped (need more preloaded imgs)")
        continue

    xb = imgs_preloaded[:bs]
    lb = labs_preloaded[:bs]

    try:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        # Warmup
        for _ in range(N_WARMUP):
            adv = pgd7_attack(xb, lb)
            feats = model.get_intermediate_layers(norm(adv), n=4, return_class_token=True)
            lin_in = torch.cat([feats[0][1], feats[1][1], feats[2][1], feats[3][1],
                                feats[3][0].mean(1)], dim=1)
            loss = F.cross_entropy(head(lin_in), lb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        torch.cuda.synchronize()

        # Timed steps
        t0 = time.time()
        for _ in range(N_STEPS):
            adv = pgd7_attack(xb, lb)
            feats = model.get_intermediate_layers(norm(adv), n=4, return_class_token=True)
            lin_in = torch.cat([feats[0][1], feats[1][1], feats[2][1], feats[3][1],
                                feats[3][0].mean(1)], dim=1)
            loss = F.cross_entropy(head(lin_in), lb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        torch.cuda.synchronize()

        elapsed = (time.time() - t0) / N_STEPS
        imgs_per_sec = bs / elapsed
        hrs_per_epoch = (IN1K_TRAIN / bs) * elapsed / 3600
        mem_gb = torch.cuda.max_memory_allocated() / 1e9

        print(f"{bs:>6}  {imgs_per_sec:>8.1f}  {elapsed:>8.2f}s  {hrs_per_epoch:>9.2f}h  {mem_gb:>8.2f} GB  ok")

    except torch.cuda.OutOfMemoryError:
        mem_total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"{bs:>6}  {'OOM':>8}  {'—':>8}  {'—':>10}  {mem_total:>8.1f} GB  OOM")
        torch.cuda.empty_cache()

print("\nDone.")
