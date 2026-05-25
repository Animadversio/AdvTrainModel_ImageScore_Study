"""
Adversarial training of ResNet18 on CIFAR-10 using the MadryLab robustness library.

Supports L2 and L-inf threat models. Experiment outputs (logs, checkpoints)
are saved under --out-dir/<exp-name>/ using cox for structured logging.

Usage:
    # Adversarial training, L2 eps=0.5 (default)
    python scripts/train_cifar10_adv.py --out-dir /path/to/outputs

    # Standard (non-adversarial) training baseline
    python scripts/train_cifar10_adv.py --out-dir /path/to/outputs --adv-train 0

    # L-inf eps=8/255
    python scripts/train_cifar10_adv.py --out-dir /path/to/outputs \
        --constraint inf --eps 0.03137

    # Different L2 eps values
    python scripts/train_cifar10_adv.py --out-dir /path/to/outputs --eps 0.25
    python scripts/train_cifar10_adv.py --out-dir /path/to/outputs --eps 1.0

    # Smoke test (5 epochs, small batch)
    python scripts/train_cifar10_adv.py --out-dir /tmp/test --smoke-test
"""

import argparse
import os
import sys

# Allow running from any directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robustness import model_utils, train, defaults
from robustness.datasets import CIFAR
from cox.utils import Parameters
import cox.store

STORE_DIR = "/n/holylfs06/LABS/kempner_fellow_binxuwang/Users/binxuwang"
DEFAULT_DATA = os.path.join(STORE_DIR, "Datasets")
DEFAULT_OUT  = os.path.join(STORE_DIR, "DL_Projects", "adv_train_image_score_study")


def get_args():
    p = argparse.ArgumentParser(description="Adversarial training on CIFAR-10")

    # --- paths ---
    p.add_argument("--data",    type=str, default=DEFAULT_DATA,
                   help="Root of CIFAR-10 dataset (parent of cifar-10-batches-py/)")
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT,
                   help="Base output directory; experiment saved in out-dir/exp-name/")
    p.add_argument("--exp-name", type=str, default=None,
                   help="Experiment subfolder name (auto-generated if not set)")

    # --- model ---
    p.add_argument("--arch", type=str, default="resnet18",
                   help="Architecture (must be in robustness cifar_models)")

    # --- training ---
    p.add_argument("--epochs",       type=int,   default=150)
    p.add_argument("--batch-size",   type=int,   default=128)
    p.add_argument("--lr",           type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--momentum",     type=float, default=0.9)
    p.add_argument("--step-lr",      type=int,   default=50,
                   help="Drop LR by step-lr-gamma every this many epochs")
    p.add_argument("--step-lr-gamma",type=float, default=0.1)
    p.add_argument("--workers",      type=int,   default=8)
    p.add_argument("--log-iters",    type=int,   default=1,
                   help="Log every N epochs")
    p.add_argument("--save-ckpt-iters", type=int, default=-1,
                   help="Save checkpoint every N epochs (-1 = only best + last)")

    # --- adversarial ---
    p.add_argument("--adv-train",    type=int,   default=1, choices=[0, 1],
                   help="1 = adversarial training, 0 = standard training")
    p.add_argument("--constraint",   type=str,   default="2", choices=["2", "inf"],
                   help="Threat model: '2' for L2, 'inf' for L-inf")
    p.add_argument("--eps",          type=float, default=0.5,
                   help="Perturbation budget (L2: 0.25/0.5/1.0; L-inf: 8/255=0.03137)")
    p.add_argument("--attack-lr",    type=float, default=None,
                   help="PGD step size (default: 2.5 * eps / attack_steps)")
    p.add_argument("--attack-steps", type=int,   default=7,
                   help="Number of PGD steps during training")
    p.add_argument("--random-start", type=int,   default=1, choices=[0, 1])

    # --- misc ---
    p.add_argument("--smoke-test", action="store_true",
                   help="Quick 5-epoch run to verify the pipeline")
    p.add_argument("--resume",  type=str, default=None,
                   help="Path to checkpoint to resume from")

    return p.parse_args()


def make_exp_name(args):
    constraint_str = "linf" if args.constraint == "inf" else "l2"
    mode = "adv" if args.adv_train else "std"
    name = f"cifar10_{args.arch}_{mode}_{constraint_str}_eps{args.eps}"
    if args.smoke_test:
        name += "_smoketest"
    return name


def main():
    args = get_args()

    if args.smoke_test:
        args.epochs = 5
        args.batch_size = 64
        args.log_iters = 1
        print("[smoke-test] Running 5 epochs with batch_size=64")

    # Auto step size: 2.5 * eps / steps (standard heuristic)
    attack_lr = args.attack_lr if args.attack_lr is not None \
                else round(2.5 * args.eps / args.attack_steps, 6)

    if args.exp_name is None:
        args.exp_name = make_exp_name(args)

    out_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Experiment : {args.exp_name}")
    print(f"Output dir : {out_dir}")
    print(f"Data path  : {args.data}")
    print(f"Threat model: {args.constraint}  eps={args.eps}  "
          f"attack_lr={attack_lr}  steps={args.attack_steps}")

    # ---- Dataset ----
    ds = CIFAR(args.data)
    train_loader, val_loader = ds.make_loaders(
        batch_size=args.batch_size, workers=args.workers)

    # ---- Model ----
    resume_path = args.resume
    m, checkpoint = model_utils.make_and_restore_model(
        arch=args.arch, dataset=ds,
        resume_path=resume_path)

    # ---- Cox store ----
    store = cox.store.Store(out_dir)

    # ---- Training args ----
    train_kwargs = {
        "out_dir":          out_dir,
        "adv_train":        args.adv_train,
        "adv_eval":         args.adv_train,   # eval adversarially if training adversarially
        "epochs":           args.epochs,
        "lr":               args.lr,
        "weight_decay":     args.weight_decay,
        "momentum":         args.momentum,
        "step_lr":          args.step_lr,
        "step_lr_gamma":    args.step_lr_gamma,
        "log_iters":        args.log_iters,
        "save_ckpt_iters":  args.save_ckpt_iters,
        # PGD
        "constraint":       args.constraint,
        "eps":              args.eps,
        "attack_lr":        attack_lr,
        "attack_steps":     args.attack_steps,
        "random_start":     args.random_start,
        "use_best":         1,
        "random_restarts":  0,
    }
    train_args = Parameters(train_kwargs)
    train_args = defaults.check_and_fill_args(train_args, defaults.TRAINING_ARGS, CIFAR)
    train_args = defaults.check_and_fill_args(train_args, defaults.PGD_ARGS, CIFAR)

    train.train_model(
        train_args, m, (train_loader, val_loader),
        checkpoint=checkpoint,
        store=store)


if __name__ == "__main__":
    main()
