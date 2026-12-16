"""
Adversarial fine-tuning of DINOv2 ViT-B/14 + reg4 on ImageNet-1K.
Produces Perceptually Aligned Gradients (PAG) analogous to CLIPAG.

Three objectives (--objective):
  ce-at    : CE loss on adversarial examples only (standard AdvTrain baseline)
  feat-at  : CE(adv) + feat_lambda * MSE(CLS_adv, CLS_teacher)
  feat-only: MSE(CLS_adv, CLS_teacher) only — pure PAG, direct CLIPAG analog

Attack: L2 PGD-5, eps=1.5  (matching CLIPAG training recipe)
Eval:   L2 PGD-20, eps=1.5

Architecture:
  - Student: DINOv2 ViT-B/14 + reg4  (backbone finetuned with LLRD)
  - Teacher: same pretrained DINOv2   (frozen, eval, no_grad)
  - Head:    4-layer linear probe 3840->1000  (frozen)

LR schedule (step-based):
  - Linear warmup: 0 -> peak_lr over warmup_steps
  - Cosine decay:  peak_lr -> min_lr over remaining steps

Checkpoints saved to output_dir every ckpt_every steps (all kept).
  checkpoint.latest.pt  — for resume
  checkpoint.best.pt    — best eval adv_acc so far

Usage (single GPU):
  python adv_finetune_dinov2_imagenet.py --objective feat-only --output_dir /path/out

Usage (multi-GPU):
  torchrun --nproc_per_node=4 adv_finetune_dinov2_imagenet.py --objective feat-only --output_dir /path/out
"""

import os, sys, time, math, argparse, json, shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Dataset
import torchvision.transforms as T
import torchvision.datasets as datasets
from torch.utils.tensorboard import SummaryWriter
from PIL import Image

# ── Paths ─────────────────────────────────────────────────────────────────────
STORE        = "/groups/binxuwang/binxuwanglab/Harvard_Transfer"
HUB_DIR      = f"{STORE}/torch_cache/hub"
DINOV2_REPO  = f"{HUB_DIR}/facebookresearch_dinov2_main"
CKPT_B14R    = f"{HUB_DIR}/checkpoints/dinov2_vitb14_reg4_pretrain.pth"
CACHE_4L     = f"{HUB_DIR}/checkpoints/dinov2_vitb14_reg4_linear4_head.pth"
# ImageNet paths (train: ImageFolder layout; val: flat + val.txt)
IMAGENET_TRAIN = f"{STORE}/Datasets/ILSVRC/Data/CLS-LOC/train"
IMAGENET_VAL   = f"{STORE}/Datasets/imagenet-valid/valid"
IMAGENET_VALTXT= f"{STORE}/Datasets/imagenet-valid/val.txt"

# ── Args ──────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--objective', default='feat-only',
                   choices=['ce-at', 'feat-at', 'feat-only'])
    p.add_argument('--output_dir', required=True)
    p.add_argument('--total_steps',  type=int,   default=50_000)
    p.add_argument('--lr_total_steps', type=int, default=None,
                   help='Steps used for LR schedule (default: total_steps). '
                        'Set larger than total_steps to match a longer-run schedule.')
    p.add_argument('--warmup_steps', type=int,   default=2_000)
    p.add_argument('--batch_size',   type=int,   default=64,
                   help='per-GPU batch size')
    p.add_argument('--peak_lr',      type=float, default=2e-5)
    p.add_argument('--min_lr',       type=float, default=1e-7)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--llrd',         type=float, default=0.75,
                   help='layer-wise LR decay factor per block')
    p.add_argument('--invert_llrd',  action='store_true',
                   help='Invert LLRD: early layers get peak_lr, deep layers get decayed LR')
    p.add_argument('--eps',          type=float, default=1.5,
                   help='L2 attack radius (default: 1.5, matching CLIPAG)')
    p.add_argument('--pgd_steps',    type=int,   default=5,
                   help='PGD steps during training (CLIPAG uses 5)')
    p.add_argument('--feat_lambda',  type=float, default=1.0,
                   help='weight for MSE feature loss in feat-at')
    p.add_argument('--eval_every',   type=int,   default=500)
    p.add_argument('--ckpt_every',   type=int,   default=5_000)
    p.add_argument('--eval_pgd_steps', type=int, default=20,
                   help='PGD steps for evaluation')
    p.add_argument('--eval_n',       type=int,   default=1000,
                   help='number of val images for quick eval (0 = full)')
    p.add_argument('--num_workers',  type=int,   default=8)
    p.add_argument('--resume',       action='store_true')
    p.add_argument('--local_rank',   type=int,
                   default=int(os.environ.get('LOCAL_RANK', 0)))
    return p.parse_args()

# ── Distributed helpers ───────────────────────────────────────────────────────
def setup_dist():
    if 'WORLD_SIZE' not in os.environ or int(os.environ['WORLD_SIZE']) < 2:
        return False
    dist.init_process_group('nccl')
    return True

def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0

def barrier():
    if dist.is_initialized():
        dist.barrier()

# ── LLRD parameter groups ─────────────────────────────────────────────────────
def build_param_groups(model, peak_lr, llrd, weight_decay, invert_llrd=False):
    """
    Layer-wise LR decay for DINOv2 ViT-B (12 blocks).
    Standard (invert_llrd=False):
      Block 11 (last) -> peak_lr,  Block k -> peak_lr * llrd^(11-k)
      Patch embed / cls / pos -> peak_lr * llrd^12  (lowest)
    Inverted (invert_llrd=True):
      Block 0 (first) -> peak_lr,  Block k -> peak_lr * llrd^k
      Patch embed / cls / pos -> peak_lr  (highest, same as block 0)
    """
    no_decay_keys = {'bias', 'norm', 'gamma', 'beta'}
    n_layers = len(model.blocks)  # 12 for ViT-B

    def lr_scale(name):
        if name.startswith('blocks.'):
            depth = int(name.split('.')[1])
            if invert_llrd:
                return llrd ** depth
            else:
                return llrd ** (n_layers - 1 - depth)
        if any(name.startswith(p) for p in
               ['patch_embed', 'cls_token', 'pos_embed',
                'register_tokens', 'mask_token']):
            return 1.0 if invert_llrd else llrd ** n_layers
        return 1.0

    groups, seen = [], set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        wd  = 0.0 if any(k in name for k in no_decay_keys) else weight_decay
        lr  = peak_lr * lr_scale(name)
        groups.append({'params': [param], 'lr': lr, 'weight_decay': wd,
                       '_name': name})
    return groups

# ── LR schedule ───────────────────────────────────────────────────────────────
def cosine_lr(step, warmup, total, peak, floor):
    if step < warmup:
        return peak * step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return floor + (peak - floor) * 0.5 * (1 + math.cos(math.pi * t))

def update_lr(optimizer, step, warmup, total, peak, floor, peak_lrs):
    scale = cosine_lr(step, warmup, total, peak, floor) / peak
    for pg, p0 in zip(optimizer.param_groups, peak_lrs):
        pg['lr'] = p0 * scale

# ── L2 PGD attack ─────────────────────────────────────────────────────────────
def pgd_l2(imgs, loss_fn, eps, steps):
    """
    L2-norm PGD. imgs in [0,1]. Maximizes loss_fn(imgs + delta).
    Uses standard L2 projection and clipping to [0,1].
    """
    step_size = 2.5 * eps / steps
    B = imgs.shape[0]

    # Random init inside L2 ball
    noise = torch.randn_like(imgs)
    noise_flat = noise.view(B, -1)
    noise_norm = noise_flat.norm(dim=1, keepdim=True).clamp(min=1e-8)
    scale = torch.rand(B, 1, device=imgs.device) * eps
    delta = (noise_flat / noise_norm * scale).view_as(imgs)
    delta = torch.clamp(imgs + delta, 0, 1) - imgs
    delta = delta.detach().requires_grad_(True)

    for _ in range(steps):
        loss = loss_fn(imgs + delta)
        loss.backward()
        with torch.no_grad():
            # Gradient step in L2
            g = delta.grad.view(B, -1)
            g_norm = g.norm(dim=1, keepdim=True).clamp(min=1e-8)
            d = (delta.view(B, -1) + step_size * g / g_norm).view_as(imgs)
            # Project onto L2 ball
            d_flat = d.view(B, -1)
            d_norm = d_flat.norm(dim=1, keepdim=True).clamp(min=1e-8)
            d_proj = (d_flat / d_norm * torch.clamp(d_norm, max=eps)).view_as(imgs)
            # Clip to valid pixel range
            d_proj = torch.clamp(imgs + d_proj, 0, 1) - imgs
        delta = d_proj.detach().requires_grad_(True)

    return (imgs + delta).detach()

# ── ImageNet normalization ────────────────────────────────────────────────────
_MEAN = _STD = None

def norm(x):
    global _MEAN, _STD
    if _MEAN is None or _MEAN.device != x.device:
        _MEAN = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1,3,1,1)
        _STD  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1,3,1,1)
    return (x - _MEAN) / _STD

# ── Feature extraction ────────────────────────────────────────────────────────
def get_4layer_feat(model, xn):
    """4 CLS concat + last mean patch -> [B, 3840]."""
    feats = model.get_intermediate_layers(xn, n=4, return_class_token=True)
    return torch.cat([feats[0][1], feats[1][1], feats[2][1], feats[3][1],
                      feats[3][0].mean(dim=1)], dim=1)

def get_4layer_feat_and_cls(model, xn):
    """Single forward pass returning both 4-layer feat [B,3840] and last CLS [B,768].
    Uses last-block CLS (pre-final-LayerNorm) for MSE in feat-at to avoid a second
    forward pass through forward_features.
    """
    feats = model.get_intermediate_layers(xn, n=4, return_class_token=True)
    feat  = torch.cat([feats[0][1], feats[1][1], feats[2][1], feats[3][1],
                       feats[3][0].mean(dim=1)], dim=1)
    cls   = feats[3][1]  # last block CLS, pre-final-LayerNorm
    return feat, cls

def get_cls_token(model, xn):
    """Final normalized CLS token -> [B, 768]."""
    return model.forward_features(xn)['x_norm_clstoken']

# ── Eval ─────────────────────────────────────────────────────────────────────
@torch.no_grad()
def eval_clean_acc(model, head, loader, device, n_max):
    model.eval()
    correct, total = 0, 0
    for imgs, labels in loader:
        if n_max > 0 and total >= n_max:
            break
        imgs, labels = imgs.to(device), labels.to(device)
        preds = head(get_4layer_feat(model, norm(imgs))).argmax(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    model.train()
    return correct / max(total, 1)

def eval_adv_acc(model, head, loader, device, eps, pgd_steps, n_max):
    model.eval()
    correct, total = 0, 0
    for imgs, labels in loader:
        if n_max > 0 and total >= n_max:
            break
        imgs, labels = imgs.to(device), labels.to(device)

        def loss_fn(x):
            return F.cross_entropy(head(get_4layer_feat(model, norm(x))), labels)

        adv = pgd_l2(imgs, loss_fn, eps, pgd_steps)
        with torch.no_grad():
            preds = head(get_4layer_feat(model, norm(adv))).argmax(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    model.train()
    return correct / max(total, 1)

@torch.no_grad()
def eval_cls_cos(student, teacher, loader, device, n_max):
    """Mean cosine similarity between student and teacher CLS tokens (clean)."""
    student.eval()
    cos_sum, total = 0.0, 0
    for imgs, _ in loader:
        if n_max > 0 and total >= n_max:
            break
        imgs = imgs.to(device)
        xn = norm(imgs)
        cs = get_cls_token(student, xn)
        ct = get_cls_token(teacher, xn)
        cos_sum += F.cosine_similarity(cs, ct).sum().item()
        total   += imgs.size(0)
    student.train()
    return cos_sum / max(total, 1)

# ── Flat val dataset (reads from val.txt) ────────────────────────────────────
class FlatValDataset(Dataset):
    """ImageNet val set stored as flat files with a val.txt label file."""
    def __init__(self, img_dir, val_txt, transform=None):
        self.img_dir   = img_dir
        self.transform = transform
        with open(val_txt) as f:
            entries = [line.split() for line in f]
        self.fnames = [e[0] for e in entries]
        self.labels = [int(e[1]) for e in entries]

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.img_dir, self.fnames[idx])).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

# ── Checkpoint ────────────────────────────────────────────────────────────────
def save_ckpt(state, out_dir, step, is_best):
    path = os.path.join(out_dir, f"checkpoint_{step:07d}.pt")
    torch.save(state, path)
    shutil.copy(path, os.path.join(out_dir, "checkpoint.latest.pt"))
    if is_best:
        shutil.copy(path, os.path.join(out_dir, "checkpoint.best.pt"))

def load_ckpt(path, model, optimizer):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    sd = {k.replace('module.', ''): v for k, v in ckpt['student'].items()}
    model.load_state_dict(sd, strict=True)
    optimizer.load_state_dict(ckpt['optimizer'])
    return ckpt['step'], ckpt.get('best_adv_acc', 0.0)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = get_args()
    if args.lr_total_steps is None:
        args.lr_total_steps = args.total_steps
    dist_on = setup_dist()
    device  = torch.device(f'cuda:{args.local_rank}')
    torch.cuda.set_device(device)

    if is_main():
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, 'args.json'), 'w') as f:
            json.dump(vars(args), f, indent=2)

    # ── Load DINOv2 ──────────────────────────────────────────────────────────
    sys.path.insert(0, DINOV2_REPO)
    os.environ['TORCH_HOME'] = f"{STORE}/torch_cache"
    from dinov2.models.vision_transformer import vit_base

    def make_backbone():
        m = vit_base(patch_size=14, img_size=518, num_register_tokens=4,
                     block_chunks=0, init_values=1e-5)
        m.load_state_dict(torch.load(CKPT_B14R, map_location='cpu',
                                     weights_only=False), strict=True)
        return m

    if is_main():
        print(f"Loading DINOv2 ViT-B/14 + reg4 ...", flush=True)

    student = make_backbone().to(device).train()
    teacher = make_backbone().to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # ── Frozen linear head ────────────────────────────────────────────────────
    head = nn.Linear(3840, 1000)
    head.load_state_dict(torch.load(CACHE_4L, map_location='cpu',
                                     weights_only=False), strict=True)
    head = head.to(device).eval()
    for p in head.parameters():
        p.requires_grad_(False)

    if is_main():
        n_params = sum(p.numel() for p in student.parameters()) / 1e6
        print(f"Student: {n_params:.1f}M params  |  Teacher: frozen  |  Head: frozen")
        print(f"Objective: {args.objective}  |  L2 eps={args.eps}  PGD-{args.pgd_steps}")
        print(f"LR: {args.peak_lr}  WD: {args.weight_decay}  LLRD: {args.llrd}")
        print(f"Batch: {args.batch_size}  Warmup: {args.warmup_steps}  "
              f"Total: {args.total_steps}  LR schedule over: {args.lr_total_steps}", flush=True)

    # ── DDP ───────────────────────────────────────────────────────────────────
    if dist_on:
        student = DDP(student, device_ids=[args.local_rank])
    raw_student = student.module if dist_on else student

    # ── Optimizer ─────────────────────────────────────────────────────────────
    param_groups = build_param_groups(raw_student, args.peak_lr,
                                       args.llrd, args.weight_decay,
                                       invert_llrd=args.invert_llrd)
    peak_lrs = [pg['lr'] for pg in param_groups]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_tf = T.Compose([
        T.RandomResizedCrop(224, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])
    val_tf = T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
    ])

    # Train: ImageFolder (class-subdir layout)
    # Val: flat files + val.txt (0-indexed torchvision labels)
    train_ds = datasets.ImageFolder(IMAGENET_TRAIN, train_tf)
    val_ds   = FlatValDataset(IMAGENET_VAL, IMAGENET_VALTXT, val_tf)

    train_sampler = DistributedSampler(train_ds, shuffle=True) if dist_on else None
    train_loader  = DataLoader(train_ds,
                               batch_size=args.batch_size,
                               sampler=train_sampler,
                               shuffle=(train_sampler is None),
                               num_workers=args.num_workers,
                               pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # ── TensorBoard ───────────────────────────────────────────────────────────
    writer = SummaryWriter(os.path.join(args.output_dir, 'tb')) if is_main() else None

    # ── Resume ────────────────────────────────────────────────────────────────
    step, best_adv_acc = 0, 0.0
    latest = os.path.join(args.output_dir, 'checkpoint.latest.pt')
    if args.resume and os.path.exists(latest):
        step, best_adv_acc = load_ckpt(latest, raw_student, optimizer)
        if is_main():
            print(f"Resumed from step {step}  best_adv={best_adv_acc:.4f}", flush=True)

    # ── Training loop ─────────────────────────────────────────────────────────
    data_iter  = iter(train_loader)
    epoch      = 0
    t0         = time.time()
    acc_loss   = acc_ce = acc_mse = 0.0

    while step < args.total_steps:
        # Refill iterator
        try:
            imgs, labels = next(data_iter)
        except StopIteration:
            epoch += 1
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            data_iter = iter(train_loader)
            imgs, labels = next(data_iter)

        imgs   = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Update LR
        update_lr(optimizer, step, args.warmup_steps, args.lr_total_steps,
                  args.peak_lr, args.min_lr, peak_lrs)
        cur_lr = optimizer.param_groups[0]['lr']

        # ── Build adversarial examples (student in eval for BN) ──────────────
        student.eval()

        if args.objective == 'ce-at':
            def attack_loss(x):
                return F.cross_entropy(
                    head(get_4layer_feat(student, norm(x))), labels)

        elif args.objective == 'feat-at':
            with torch.no_grad():
                _, cls_t = get_4layer_feat_and_cls(teacher, norm(imgs))
            def attack_loss(x):
                feat, cls = get_4layer_feat_and_cls(student, norm(x))
                ce  = F.cross_entropy(head(feat), labels)
                mse = F.mse_loss(cls, cls_t)
                return ce + args.feat_lambda * mse

        else:  # feat-only
            with torch.no_grad():
                cls_t = get_cls_token(teacher, norm(imgs))
            def attack_loss(x):
                return F.mse_loss(get_cls_token(student, norm(x)), cls_t)

        adv = pgd_l2(imgs, attack_loss, args.eps, args.pgd_steps)

        # ── Training step ─────────────────────────────────────────────────────
        student.train()
        optimizer.zero_grad()

        xn_adv = norm(adv)
        if args.objective == 'ce-at':
            ce_loss  = F.cross_entropy(head(get_4layer_feat(student, xn_adv)), labels)
            mse_loss = torch.tensor(0.0, device=device)
            loss     = ce_loss

        elif args.objective == 'feat-at':
            feat_adv, cls_adv = get_4layer_feat_and_cls(student, xn_adv)
            ce_loss  = F.cross_entropy(head(feat_adv), labels)
            mse_loss = F.mse_loss(cls_adv, cls_t)
            loss     = ce_loss + args.feat_lambda * mse_loss

        else:  # feat-only
            ce_loss  = torch.tensor(0.0, device=device)
            mse_loss = F.mse_loss(get_cls_token(student, xn_adv), cls_t)
            loss     = mse_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        step += 1

        acc_loss += loss.item()
        acc_ce   += ce_loss.item()
        acc_mse  += mse_loss.item()

        # ── Periodic train logging ────────────────────────────────────────────
        log_every = 50
        if step % log_every == 0 and is_main():
            dt = time.time() - t0
            ips = args.batch_size * log_every / dt
            avg_l, avg_ce, avg_mse = (acc_loss/log_every,
                                       acc_ce/log_every,
                                       acc_mse/log_every)
            acc_loss = acc_ce = acc_mse = 0.0
            t0 = time.time()
            print(f"step {step:6d}/{args.total_steps}  lr={cur_lr:.2e}  "
                  f"loss={avg_l:.4f}  ce={avg_ce:.4f}  mse={avg_mse:.4f}  "
                  f"img/s={ips:.0f}  epoch={epoch}", flush=True)
            if writer:
                writer.add_scalar('train/loss',     avg_l,   step)
                writer.add_scalar('train/ce_loss',  avg_ce,  step)
                writer.add_scalar('train/mse_loss', avg_mse, step)
                writer.add_scalar('train/lr',       cur_lr,  step)

        # ── Eval ──────────────────────────────────────────────────────────────
        if step % args.eval_every == 0 and is_main():
            barrier()
            nat  = eval_clean_acc(raw_student, head, val_loader, device, args.eval_n)
            adv  = eval_adv_acc  (raw_student, head, val_loader, device,
                                  args.eps, args.eval_pgd_steps, args.eval_n)
            ccos = eval_cls_cos  (raw_student, teacher, val_loader, device, args.eval_n)
            print(f"  [eval {step}]  nat={nat*100:.2f}%  adv={adv*100:.2f}%  "
                  f"cls_cos={ccos:.4f}", flush=True)
            if writer:
                writer.add_scalar('eval/nat_acc', nat,  step)
                writer.add_scalar('eval/adv_acc', adv,  step)
                writer.add_scalar('eval/cls_cos', ccos, step)

        # ── Checkpoint ────────────────────────────────────────────────────────
        if step % args.ckpt_every == 0 and is_main():
            barrier()
            adv = eval_adv_acc(raw_student, head, val_loader, device,
                               args.eps, args.eval_pgd_steps, args.eval_n)
            is_best = adv > best_adv_acc
            if is_best:
                best_adv_acc = adv
            state = dict(step=step, objective=args.objective,
                         best_adv_acc=best_adv_acc,
                         student=raw_student.state_dict(),
                         optimizer=optimizer.state_dict(),
                         args=vars(args))
            save_ckpt(state, args.output_dir, step, is_best)
            print(f"  [ckpt {step}]  adv={adv*100:.2f}%  "
                  f"best={best_adv_acc*100:.2f}%  is_best={is_best}", flush=True)

    # ── Final save ────────────────────────────────────────────────────────────
    if is_main():
        adv = eval_adv_acc(raw_student, head, val_loader, device,
                           args.eps, args.eval_pgd_steps, args.eval_n)
        is_best = adv > best_adv_acc
        state = dict(step=step, objective=args.objective,
                     best_adv_acc=max(best_adv_acc, adv),
                     student=raw_student.state_dict(),
                     optimizer=optimizer.state_dict(),
                     args=vars(args))
        save_ckpt(state, args.output_dir, step, is_best)
        print(f"\nDone. Final adv acc: {adv*100:.2f}%  steps={step}", flush=True)

    if writer:
        writer.close()
    if dist_on:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
