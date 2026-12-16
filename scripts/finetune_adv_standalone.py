"""
Fine-tuning a pretrained ResNet18 for adversarial robustness on CIFAR-10.

Identical training loop to train_cifar10_adv_standalone.py, but:
  - Loads a pretrained checkpoint via --finetune-from
  - Selectively freezes layers via --freeze-layers

Freeze modes
------------
  none       All parameters trainable (same as full adv training from pretrained init)
  early      Freeze conv1+bn1+layer1+layer2; train layer3+layer4+linear
  late       Freeze layer3+layer4+linear;   train conv1+bn1+layer1+layer2
  bn         Train only BatchNorm parameters (affine: weight+bias)
  head       Train only the final linear classifier
  backbone   Train everything except the final linear classifier

Usage
-----
    # Fine-tune all layers from a clean pretrained model
    python scripts/finetune_adv_standalone.py \\
        --finetune-from /path/to/clean/checkpoint.pt.best \\
        --freeze-layers none \\
        --eps 0.5 --attack-steps 7 \\
        --epochs 50 --lr 0.01

    # Fine-tune only late layers
    python scripts/finetune_adv_standalone.py \\
        --finetune-from /path/to/clean/checkpoint.pt.best \\
        --freeze-layers early \\
        --exp-name cifar10_finetune_latelayers_eps0p5

    # Batch via SLURM sweep
    See bash/sweep_finetune_adv.sh
"""

import argparse
import csv
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465])
CIFAR_STD  = torch.tensor([0.2023, 0.1994, 0.2010])

STORE_DIR    = "/groups/binxuwang/binxuwanglab/Harvard_Transfer"
DEFAULT_DATA = os.path.join(STORE_DIR, "Datasets")
DEFAULT_OUT  = os.path.join(STORE_DIR, "DL_Projects", "adv_train_image_score_study")


# ---------------------------------------------------------------------------
# Model (identical to train_cifar10_adv_standalone.py)
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1  = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1    = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64,  2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.linear = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        layers = [BasicBlock(self.in_planes, planes, stride)]
        self.in_planes = planes
        for _ in range(num_blocks - 1):
            layers.append(BasicBlock(planes, planes, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.linear(out)


class NormalizedModel(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', mean.view(1, 3, 1, 1))
        self.register_buffer('std',  std.view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


# ---------------------------------------------------------------------------
# Layer freezing
# ---------------------------------------------------------------------------

# Maps freeze mode → submodule names inside NormalizedModel.model (the ResNet18)
FREEZE_MAP = {
    # freeze these paths; train everything else
    'none':       [],
    'early':      ['conv1', 'bn1', 'layer1', 'layer2'],
    'late':       ['layer3', 'layer4', 'linear'],
    'early3':     ['layer4', 'linear'],  # freeze only layer4+linear; train conv1+bn1+layer1+layer2+layer3
    'bn':         None,   # special: invert — train ONLY bn params
    'late_bn':    None,   # special: train conv1+layer1+layer2 + all BN affine params
    'head':       None,   # special: train ONLY linear
    'backbone':   ['linear'],
    'conv1only':  ['layer1', 'layer2', 'layer3', 'layer4', 'linear'],  # train only conv1+bn1
    'layer1only': ['conv1', 'bn1', 'layer2', 'layer3', 'layer4', 'linear'],  # train only layer1 block (not conv1/bn1)
    'early1':     ['layer2', 'layer3', 'layer4', 'linear'],  # freeze from layer2 onwards; train conv1+bn1+layer1
}


def apply_freeze(model, mode):
    """
    Freeze/unfreeze parameters of NormalizedModel according to mode.
    Returns (n_trainable, n_total) parameter counts.
    """
    inner = model.model   # the ResNet18

    if mode == 'none':
        # All trainable — nothing to do
        pass

    elif mode == 'bn':
        # Freeze everything, then unfreeze BatchNorm affine params
        for p in model.parameters():
            p.requires_grad_(False)
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                if m.weight is not None: m.weight.requires_grad_(True)
                if m.bias   is not None: m.bias.requires_grad_(True)
                m.train()   # keep BN in train mode even during forward passes

    elif mode == 'head':
        # Freeze everything, then unfreeze final linear
        for p in model.parameters():
            p.requires_grad_(False)
        for p in inner.linear.parameters():
            p.requires_grad_(True)

    elif mode == 'late_bn':
        # Train conv1+bn1+layer1+layer2 (same as 'late') PLUS all BN affine params
        # Start by freezing everything, then selectively unfreeze
        for p in model.parameters():
            p.requires_grad_(False)
        # Unfreeze early layers (conv1, bn1, layer1, layer2)
        for name, submod in inner.named_children():
            if name in ('conv1', 'bn1', 'layer1', 'layer2'):
                for p in submod.parameters():
                    p.requires_grad_(True)
        # Also unfreeze all BN affine params (including those in frozen layer3/layer4)
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                if m.weight is not None: m.weight.requires_grad_(True)
                if m.bias   is not None: m.bias.requires_grad_(True)

    elif mode in ('early', 'late', 'early3', 'early1', 'backbone', 'conv1only', 'layer1only'):
        frozen_names = FREEZE_MAP[mode]
        # Freeze specified submodules
        for name, submod in inner.named_children():
            if name in frozen_names:
                for p in submod.parameters():
                    p.requires_grad_(False)

    else:
        raise ValueError(f"Unknown freeze mode: {mode!r}")

    n_total     = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n_trainable, n_total


def frozen_eval_mode(model, mode):
    """
    During training, frozen BN layers should stay in eval mode so their
    running stats don't update.  Call this after model.train().
    """
    if mode in ('early', 'late', 'early3', 'early1', 'backbone', 'conv1only', 'layer1only'):
        frozen_names = FREEZE_MAP[mode]
        for name, submod in model.model.named_children():
            if name in frozen_names:
                submod.eval()
    elif mode == 'late_bn':
        # Frozen submodules: layer3, layer4, linear — but their BN stays in train mode
        for name, submod in model.model.named_children():
            if name in ('layer3', 'layer4', 'linear'):
                submod.eval()
                # Re-enable train mode on BN layers within frozen blocks
                for m in submod.modules():
                    if isinstance(m, nn.BatchNorm2d):
                        m.train()
    # 'bn' mode: BN is explicitly kept in train mode by apply_freeze
    # 'head': everything else is frozen and can stay in eval


# ---------------------------------------------------------------------------
# PGD attack
# ---------------------------------------------------------------------------

def pgd_attack(model, x, y, constraint, eps, step_size, n_steps,
               random_start=True, use_best=True, flip=False):
    """
    PGD attack.  flip=True → cooperative perturbation: gradient is negated so
    the perturbation *minimises* the loss (maximises model confidence on y).
    """
    model.eval()
    x_orig = x.detach()
    sign   = -1 if flip else 1   # negate gradient direction when flipping

    if random_start:
        if constraint == 'inf':
            delta = (2 * torch.rand_like(x) - 1) * eps
        else:
            l = x.ndim - 1
            noise = torch.randn_like(x)
            norm  = noise.view(noise.shape[0], -1).norm(dim=1).view(-1, *([1]*l))
            delta = eps * noise / (norm + 1e-10)
        x_adv = (x_orig + delta).clamp(0, 1)
    else:
        x_adv = x_orig.clone()

    # For flipped attack track min loss; for standard track max loss
    best_loss = torch.full((x.shape[0],), 1e9 if flip else -1e9, device=x.device)
    best_x    = x_adv.clone()
    criterion = nn.CrossEntropyLoss(reduction='none')

    for _ in range(n_steps):
        x_adv = x_adv.detach().requires_grad_(True)
        losses = criterion(model(x_adv), y)
        losses.mean().backward()
        with torch.no_grad():
            grad = x_adv.grad
            if constraint == 'inf':
                x_adv = x_adv + sign * step_size * grad.sign()
            else:
                l = grad.ndim - 1
                g_norm = grad.view(grad.shape[0], -1).norm(dim=1).view(-1, *([1]*l))
                x_adv  = x_adv + sign * step_size * grad / (g_norm + 1e-10)
            delta = x_adv - x_orig
            if constraint == 'inf':
                delta = delta.clamp(-eps, eps)
            else:
                l = delta.ndim - 1
                d_norm = delta.view(delta.shape[0], -1).norm(dim=1).view(-1, *([1]*l))
                delta  = delta * (eps / d_norm.clamp(min=eps)).clamp(max=1)
            x_adv = (x_orig + delta).clamp(0, 1)
            if use_best:
                improved = (losses < best_loss) if flip else (losses > best_loss)
                best_loss[improved] = losses[improved]
                best_x[improved]    = x_adv[improved]

    return best_x if use_best else x_adv.detach()


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------

class AverageMeter:
    def __init__(self):
        self.sum = self.count = 0.0

    def update(self, val, n=1):
        self.sum += val * n; self.count += n

    @property
    def avg(self):
        return self.sum / max(self.count, 1)


def accuracy(logits, targets):
    return (logits.argmax(1) == targets).float().mean().item() * 100.0


def train_epoch(model, loader, optimizer, args, device):
    model.train()
    frozen_eval_mode(model, args.freeze_layers)   # keep frozen BN in eval
    loss_m = AverageMeter()
    acc_m  = AverageMeter()
    criterion = nn.CrossEntropyLoss()

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if args.adv_train:
            x_adv = pgd_attack(model, x, y,
                                constraint=args.constraint,
                                eps=args.eps,
                                step_size=args.attack_lr,
                                n_steps=args.attack_steps,
                                random_start=bool(args.random_start),
                                use_best=True,
                                flip=args.flip_attack)
            model.train()
            frozen_eval_mode(model, args.freeze_layers)
            inp = x_adv
        else:
            inp = x

        optimizer.zero_grad()
        logits = model(inp)
        loss   = criterion(logits, y)
        loss.backward()
        optimizer.step()
        loss_m.update(loss.item(), x.shape[0])
        acc_m.update(accuracy(logits.detach(), y), x.shape[0])

    return loss_m.avg, acc_m.avg


@torch.no_grad()
def eval_clean(model, loader, device):
    model.eval()
    acc_m = AverageMeter(); loss_m = AverageMeter()
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_m.update(criterion(logits, y).item(), x.shape[0])
        acc_m.update(accuracy(logits, y), x.shape[0])
    return loss_m.avg, acc_m.avg


def eval_adv(model, loader, args, device):
    model.eval()
    acc_m = AverageMeter(); loss_m = AverageMeter()
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = pgd_attack(model, x, y,
                            constraint=args.constraint,
                            eps=args.eps,
                            step_size=args.attack_lr,
                            n_steps=args.attack_steps,
                            random_start=True, use_best=True)
        with torch.no_grad():
            logits = model(x_adv)
            loss_m.update(criterion(logits, y).item(), x.shape[0])
            acc_m.update(accuracy(logits, y), x.shape[0])
    return loss_m.avg, acc_m.avg


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # Save to /tmp first (avoids Lustre ZIP-writer bug on large files)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def get_args():
    p = argparse.ArgumentParser(
        description="Fine-tune pretrained ResNet18 for adversarial robustness on CIFAR-10")

    # paths
    p.add_argument("--data",           type=str, default=DEFAULT_DATA)
    p.add_argument("--out-dir",        type=str, default=DEFAULT_OUT)
    p.add_argument("--exp-name",       type=str, default=None)
    p.add_argument("--finetune-from",  type=str, default=None,
                   help="Path to pretrained checkpoint to start from")

    # training
    p.add_argument("--epochs",          type=int,   default=50)
    p.add_argument("--batch-size",      type=int,   default=128)
    p.add_argument("--lr",              type=float, default=0.01,
                   help="Smaller LR than scratch training (default 0.01 vs 0.1)")
    p.add_argument("--weight-decay",    type=float, default=5e-4)
    p.add_argument("--momentum",        type=float, default=0.9)
    p.add_argument("--step-lr",         type=int,   default=20)
    p.add_argument("--step-lr-gamma",   type=float, default=0.1)
    p.add_argument("--workers",         type=int,   default=8)
    p.add_argument("--save-ckpt-iters", type=int,   default=10)

    # freeze
    p.add_argument("--freeze-layers", type=str, default="none",
                   choices=list(FREEZE_MAP.keys()),
                   help=(
                       "none      — all layers trainable (full finetune)\n"
                       "early     — freeze conv1+bn1+layer1+layer2, train layer3+layer4+linear\n"
                       "late      — freeze layer3+layer4+linear, train conv1+bn1+layer1+layer2\n"
                       "backbone  — freeze linear, train all conv/bn layers\n"
                       "bn        — train only BatchNorm affine params\n"
                       "head      — train only final linear classifier\n"
                       "conv1only — train only conv1+bn1 (first stem conv)\n"
                       "layer1only— train only layer1 block\n"
                   ))

    # adversarial
    p.add_argument("--adv-train",    type=int,   default=1, choices=[0, 1])
    p.add_argument("--constraint",   type=str,   default="2", choices=["2", "inf"])
    p.add_argument("--eps",          type=float, default=0.5)
    p.add_argument("--attack-lr",    type=float, default=None)
    p.add_argument("--attack-steps", type=int,   default=7)
    p.add_argument("--random-start", type=int,   default=1, choices=[0, 1])
    p.add_argument("--flip-attack",  action="store_true",
                   help="Flip attack sign: minimise loss (cooperative) instead of maximise (adversarial)")

    # misc
    p.add_argument("--resume",     type=str,  default=None)
    p.add_argument("--smoke-test", action="store_true")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = get_args()

    if args.smoke_test:
        args.epochs     = 3
        args.batch_size = 64
        print("[smoke-test] 3 epochs, batch_size=64")

    if args.attack_lr is None:
        args.attack_lr = round(2.5 * args.eps / args.attack_steps, 6)

    if args.exp_name is None:
        constraint_str = "linf" if args.constraint == "inf" else "l2"
        mode = "adv" if args.adv_train else "std"
        args.exp_name = (f"cifar10_resnet18_finetune_{args.freeze_layers}"
                         f"_{mode}_{constraint_str}_eps{args.eps}_steps{args.attack_steps}")
        if args.smoke_test:
            args.exp_name += "_smoketest"

    out_dir  = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "log.csv")

    print(f"Experiment    : {args.exp_name}")
    print(f"Output dir    : {out_dir}")
    print(f"Freeze mode   : {args.freeze_layers}")
    print(f"Finetune from : {args.finetune_from}")
    print(f"Constraint    : {args.constraint}  eps={args.eps}  "
          f"attack_lr={args.attack_lr}  steps={args.attack_steps}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device        : {device}")

    # --- Data ---
    tf_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    train_set = datasets.CIFAR10(args.data, train=True,  transform=tf_train, download=False)
    val_set   = datasets.CIFAR10(args.data, train=False, transform=transforms.ToTensor(), download=False)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    # --- Model ---
    model = NormalizedModel(ResNet18(), CIFAR_MEAN, CIFAR_STD).to(device)

    # Load pretrained weights
    if args.finetune_from:
        if not os.path.isfile(args.finetune_from):
            raise FileNotFoundError(f"--finetune-from checkpoint not found: {args.finetune_from}")
        ckpt = torch.load(args.finetune_from, map_location=device)
        state = ckpt.get('model', ckpt)   # handle both raw state_dict and wrapped checkpoint
        model.load_state_dict(state)
        print(f"Loaded weights from: {args.finetune_from}")
    else:
        print("No --finetune-from provided; training from random init (same as scratch).")

    # Apply layer freezing
    n_train, n_total = apply_freeze(model, args.freeze_layers)
    print(f"Trainable params : {n_train:,} / {n_total:,}  "
          f"({100*n_train/n_total:.1f}%)")

    # --- Optimizer: only pass trainable params ---
    optimizer = SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = StepLR(optimizer, step_size=args.step_lr, gamma=args.step_lr_gamma)

    start_epoch  = 0
    best_adv_acc = 0.0

    # Resume fine-tuning run (not the pretrained source)
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch  = ckpt['epoch']
        best_adv_acc = ckpt.get('best_adv_acc', 0.0)
        print(f"Resumed fine-tune run from epoch {start_epoch}")

    # CSV header
    if start_epoch == 0:
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(
                ['epoch', 'train_loss', 'train_prec1',
                 'nat_loss', 'nat_prec1', 'adv_loss', 'adv_prec1', 'time'])

    t0 = time.time()

    for epoch in range(start_epoch + 1, args.epochs + 1):
        ep_t0 = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, optimizer, args, device)
        nat_loss,   nat_acc   = eval_clean(model, val_loader, device)

        if args.adv_train:
            adv_loss, adv_acc = eval_adv(model, val_loader, args, device)
        else:
            adv_loss, adv_acc = nat_loss, nat_acc

        scheduler.step()

        ep_time = time.time() - ep_t0
        elapsed = time.time() - t0

        print(f"Ep {epoch:3d}/{args.epochs}  "
              f"train={train_acc:.1f}%  nat={nat_acc:.1f}%  adv={adv_acc:.1f}%  "
              f"lr={scheduler.get_last_lr()[0]:.6f}  {ep_time:.1f}s")

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                epoch, f"{train_loss:.6f}", f"{train_acc:.4f}",
                f"{nat_loss:.6f}", f"{nat_acc:.4f}",
                f"{adv_loss:.6f}", f"{adv_acc:.4f}",
                f"{elapsed:.2f}"])

        state = {
            'epoch':         epoch,
            'model':         model.state_dict(),
            'optimizer':     optimizer.state_dict(),
            'scheduler':     scheduler.state_dict(),
            'best_adv_acc':  best_adv_acc,
            'args':          vars(args),
        }

        save_checkpoint(state, os.path.join(out_dir, 'checkpoint.pt.latest'))

        if adv_acc >= best_adv_acc:
            best_adv_acc = adv_acc
            save_checkpoint(state, os.path.join(out_dir, 'checkpoint.pt.best'))
            print(f"  -> New best adv acc: {best_adv_acc:.2f}%")

        if args.save_ckpt_iters > 0 and epoch % args.save_ckpt_iters == 0:
            save_checkpoint(state, os.path.join(out_dir, f'{epoch}_checkpoint.pt'))

    print(f"\nDone. Best adv acc: {best_adv_acc:.2f}%  "
          f"Total time: {(time.time()-t0)/60:.1f} min")
    print(f"Log: {log_path}")


if __name__ == '__main__':
    main()
