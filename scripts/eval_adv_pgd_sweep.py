"""
Evaluate a batch of checkpoints with standardized PGD attacks.

Sweeps over --eval-steps (e.g. 1 3 5 7 11 20) and reports clean + adv accuracy
for each model × step count combination. All models are evaluated at the same
eps used during training (read from checkpoint args) or overridden with --eps.

Usage:
    # Evaluate all eps-sweep checkpoints with steps 1 3 5 7 11 20
    python scripts/eval_adv_pgd_sweep.py \
        --ckpt-glob "$STORE/cifar10_resnet18_adv_l2_eps*/checkpoint.pt.best" \
        --eval-steps 1 3 5 7 11 20 \
        --out tables/eval_pgd_sweep.csv

    # Single checkpoint
    python scripts/eval_adv_pgd_sweep.py \
        --ckpt /path/to/checkpoint.pt.best \
        --eval-steps 1 3 5 7 11 20
"""

import argparse
import csv
import glob
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# Re-use model definitions from standalone training script
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    'standalone', os.path.join(os.path.dirname(__file__), 'train_cifar10_adv_standalone.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

NormalizedModel = _mod.NormalizedModel
ResNet18        = _mod.ResNet18
CIFAR_MEAN      = _mod.CIFAR_MEAN
CIFAR_STD       = _mod.CIFAR_STD
pgd_attack      = _mod.pgd_attack
DEFAULT_DATA    = _mod.DEFAULT_DATA
DEFAULT_OUT     = _mod.DEFAULT_OUT

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_checkpoint(path, device='cuda'):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    model = NormalizedModel(ResNet18(), CIFAR_MEAN, CIFAR_STD)
    model.load_state_dict(raw['model'])
    model = model.to(device).eval()
    args  = raw.get('args', {})
    epoch = raw.get('epoch', '?')
    return model, args, epoch


def get_val_loader(data_root, batch_size=256, workers=4):
    tf = transforms.ToTensor()
    ds = datasets.CIFAR10(root=data_root, train=False, download=False, transform=tf)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                       num_workers=workers, pin_memory=True)


@torch.no_grad()
def eval_clean(model, loader, device):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total   += y.size(0)
    return 100.0 * correct / total


def eval_adv(model, loader, eps, n_steps, constraint='2', device='cuda'):
    step_size = 2.5 * eps / n_steps
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = pgd_attack(model, x, y,
                           constraint=constraint,
                           eps=eps,
                           step_size=step_size,
                           n_steps=n_steps,
                           random_start=True,
                           use_best=True)
        with torch.no_grad():
            pred = model(x_adv).argmax(1)
        correct += (pred == y).sum().item()
        total   += y.size(0)
    return 100.0 * correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description='Evaluate checkpoints with PGD step sweep')
    p.add_argument('--ckpt',        type=str, nargs='+', default=None,
                   help='Checkpoint path(s). Supports multiple paths.')
    p.add_argument('--ckpt-glob',   type=str, default=None,
                   help='Glob pattern for checkpoint paths (shell-expanded)')
    p.add_argument('--eval-steps',  type=int, nargs='+', default=[1, 3, 5, 7, 11, 20],
                   help='PGD step counts to evaluate with')
    p.add_argument('--eps',         type=float, default=None,
                   help='Override eps (default: read from checkpoint args)')
    p.add_argument('--constraint',  type=str, default='2', choices=['2', 'inf'])
    p.add_argument('--batch-size',  type=int, default=256)
    p.add_argument('--workers',     type=int, default=4)
    p.add_argument('--data',        type=str, default=DEFAULT_DATA)
    p.add_argument('--out',         type=str, default=None,
                   help='Output CSV path')
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # collect checkpoints
    ckpts = []
    if args.ckpt:
        ckpts.extend(args.ckpt)
    if args.ckpt_glob:
        ckpts.extend(sorted(glob.glob(args.ckpt_glob)))
    if not ckpts:
        print("No checkpoints provided. Use --ckpt or --ckpt-glob.")
        sys.exit(1)

    loader = get_val_loader(args.data, args.batch_size, args.workers)

    # CSV output
    csv_rows = []
    header   = ['exp_name', 'ckpt_epoch', 'train_eps', 'train_steps',
                 'clean_acc'] + [f'adv_acc_steps{s}' for s in args.eval_steps]

    print(f"\n{'Experiment':50s} | {'ep':>4} | {'eps':>5} | {'tr_st':>5} | "
          f"{'clean':>6} | " + ' | '.join(f's={s:>2}' for s in args.eval_steps))
    print('-' * (50 + 7 + 7 + 7 + 8 + len(args.eval_steps) * 9))

    for ckpt_path in ckpts:
        exp_name = os.path.basename(os.path.dirname(ckpt_path))
        t0 = time.time()

        model, ckpt_args, epoch = load_checkpoint(ckpt_path, device)
        eps = args.eps if args.eps is not None else float(ckpt_args.get('eps', 0.5))
        train_steps = int(ckpt_args.get('attack_steps', '?') or 0)

        clean = eval_clean(model, loader, device)
        adv_accs = []
        for n_steps in args.eval_steps:
            acc = eval_adv(model, loader, eps=eps, n_steps=n_steps,
                           constraint=args.constraint, device=device)
            adv_accs.append(acc)

        elapsed = time.time() - t0
        print(f"{exp_name:50s} | {str(epoch):>4} | {eps:>5.3f} | {train_steps:>5} | "
              f"{clean:>6.2f} | " + ' | '.join(f'{a:>5.2f}' for a in adv_accs) +
              f"  ({elapsed:.0f}s)")

        csv_rows.append([exp_name, epoch, eps, train_steps, f'{clean:.4f}'] +
                        [f'{a:.4f}' for a in adv_accs])

    # Save CSV
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(csv_rows)
        print(f"\nSaved → {args.out}")


if __name__ == '__main__':
    main()
