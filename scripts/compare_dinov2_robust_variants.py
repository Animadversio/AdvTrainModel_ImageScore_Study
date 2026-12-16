"""
Head-to-head evaluation of two families of adversarially fine-tuned DINOv2 ViT-B/14 + reg4
under ONE protocol:

  ours  : L2 PGD-5, CLS-token MSE to a frozen teacher (feat-only), plus feat-at / ce-at
          (scripts/adv_finetune_dinov2_imagenet.py; registry dinov2_pag_registry.json)
  jacob : L-inf PGD-7, all-token MSE to a frozen teacher (FARE-style)
          (github.com/jacob-prince/dinov2-robust; weights in ~/code/dinov2-robust)

The two repos report numbers that cannot be compared directly (different norm, val subset,
attack steps). Here every model sees the same images, the same frozen Meta 4-layer head and
the same attacks in BOTH norms.

Per model:
  clean      : top-1 of Meta's 4-layer and 1-layer linear heads; k-NN top-1 on the last-layer
               CLS token (head-free; class-balanced train subset)
  fidelity   : CLS cosine / all-token MSE / patch cosine to the original DINOv2 on clean images
  robust acc : PGD-10 on CE through the 4-layer head, L-inf r/255 and L2 eps
  feat stab. : PGD-10 maximizing all-token MSE to the model's OWN clean tokens (head-free);
               reports CLS cosine and relative token distortion after the attack
  gradients  : norm and radial-frequency centroid of d(CLS . fixed random direction)/dx

Run (two GPUs):
    CUDA_VISIBLE_DEVICES=0 python scripts/compare_dinov2_robust_variants.py --shard 0 --nshards 2
    CUDA_VISIBLE_DEVICES=1 python scripts/compare_dinov2_robust_variants.py --shard 1 --nshards 2
Then scripts/plot_compare_dinov2_robust_variants.py.
"""
import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder

STORE = "/groups/binxuwang/binxuwanglab/Harvard_Transfer"
OUT = f"{STORE}/DL_Projects/adv_train_image_score_study"
HUB = f"{STORE}/torch_cache/hub"
HUB_REPO = f"{HUB}/facebookresearch_dinov2_main"
BASE_W = f"{HUB}/checkpoints/dinov2_vitb14_reg4_pretrain.pth"
HEAD4 = f"{HUB}/checkpoints/dinov2_vitb14_reg4_linear4_head.pth"
HEAD1 = f"{HUB}/checkpoints/dinov2_vitb14_reg4_linear_head.pth"
REGISTRY = f"{OUT}/dinov2_pag_registry.json"
IMAGENET_TRAIN = f"{STORE}/Datasets/ILSVRC/Data/CLS-LOC/train"
IMAGENET_VAL = f"{STORE}/Datasets/imagenet-valid/valid"
IMAGENET_TXT = f"{STORE}/Datasets/imagenet-valid/val.txt"
JACOB_DIR = os.path.expanduser("~/code/dinov2-robust")
DEFAULT_RESULTS = f"{OUT}/dinov2_compare_jacob"

EMBED = 768
LINF_RADII = [1, 2, 4, 8]            # /255
L2_EPS = [1.5, 3.0, 6.0, 12.0]       # r/255 * sqrt(3*224*224) = 1.52 r  -> matched pairs
FEAT_LINF, FEAT_L2 = 4, 6.0


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n-val", type=int, default=2000)
    p.add_argument("--n-attack", type=int, default=1000)
    p.add_argument("--train-per-class", type=int, default=50)
    p.add_argument("--attack-steps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--attack-batch-size", type=int, default=100)
    p.add_argument("--n-grad", type=int, default=64)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshards", type=int, default=1)
    p.add_argument("--only", nargs="*", default=None, help="Evaluate only these tags")
    p.add_argument("--results-dir", default=DEFAULT_RESULTS)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ── Model zoo ─────────────────────────────────────────────────────────────────
def model_zoo():
    """[(tag, family, meta, ckpt_path, state_key)], pretrained first."""
    zoo = [("pretrained", "pretrained", dict(norm="none", radius=0.0, steps=0, objective="none"), None, None)]
    reg = json.load(open(REGISTRY))["models"]
    for tag, e in reg.items():
        zoo.append((f"ours_{tag}", "ours",
                    dict(norm="l2", radius=e["eps"], steps=e["total_steps"], objective=e["objective"]),
                    e["ckpt"], "student"))
    zoo.append(("ours_pag_feat-only_eps18_20k", "ours",
                dict(norm="l2", radius=18.0, steps=20000, objective="feat-only"),
                f"{OUT}/dinov2_pag_feat-only_l2eps18_pgd5_20ksteps/checkpoint.latest.pt", "student"))
    for r, steps in [(1, [5000]), (2, [5000]), (4, [5000]),
                     (8, [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 40000])]:
        for s in steps:
            zoo.append((f"jacob_at{r}_s{s}", "jacob",
                        dict(norm="linf", radius=float(r), steps=s, objective="token-mse"),
                        f"{JACOB_DIR}/dinov2_vitb14_reg_at{r}_s{s}.pt", None))
    return zoo


def build_model(ckpt, key, device):
    model = torch.hub.load(HUB_REPO, "dinov2_vitb14_reg", source="local", pretrained=False)
    if ckpt is None:
        sd = torch.load(BASE_W, map_location="cpu", weights_only=True)
    else:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd[key] if key else sd
    model.load_state_dict(sd, strict=True)
    return model.eval().to(device).requires_grad_(False)


# ── Data (cached as uint8 tensors so every model sees identical pixels) ───────
EVAL_TF = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
                     T.CenterCrop(224), T.PILToTensor()])


class FlatVal(Dataset):
    def __init__(self, picks):
        entries = [line.split() for line in open(IMAGENET_TXT)]
        self.items = [(entries[i][0], int(entries[i][1])) for i in picks]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, y = self.items[i]
        return EVAL_TF(Image.open(os.path.join(IMAGENET_VAL, f)).convert("RGB")), y


def load_all(ds, workers):
    xs, ys = [], []
    for x, y in DataLoader(ds, batch_size=256, num_workers=workers):
        xs.append(x); ys.append(y)
    return torch.cat(xs), torch.cat(ys)


def get_data(args):
    os.makedirs(args.results_dir, exist_ok=True)
    cache = os.path.join(args.results_dir, f"_data_val{args.n_val}_train{args.train_per_class}pc_seed{args.seed}.pt")
    if os.path.isfile(cache):
        return torch.load(cache)
    rng = np.random.default_rng(args.seed)
    picks = np.sort(rng.choice(50000, args.n_val, replace=False))
    val_x, val_y = load_all(FlatVal(picks), args.workers)
    train = ImageFolder(IMAGENET_TRAIN, EVAL_TF)
    targets = np.asarray(train.targets)
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(targets == c), args.train_per_class, replace=False)
                                  for c in range(1000)]))
    train_x, train_y = load_all(torch.utils.data.Subset(train, idx.tolist()), args.workers)
    data = dict(val_x=val_x, val_y=val_y, val_idx=torch.from_numpy(picks),
                train_x=train_x, train_y=train_y, train_idx=torch.from_numpy(idx))
    tmp = cache + f".tmp{os.getpid()}"
    torch.save(data, tmp)
    os.replace(tmp, cache)
    return data


# ── Features ──────────────────────────────────────────────────────────────────
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def head_feat(model, x):
    """Pixels in [0,1] -> 4 CLS (last four blocks) + last-block mean patch token [B, 3840]."""
    f = model.get_intermediate_layers((x - MEAN.to(x.device)) / STD.to(x.device), n=4, return_class_token=True)
    return torch.cat([f[0][1], f[1][1], f[2][1], f[3][1], f[3][0].mean(dim=1)], dim=1)


def tokens(model, x):
    """Final-LayerNorm class + register + patch tokens [B, 261, 768] (Jacob's training target)."""
    out = model.forward_features((x - MEAN.to(x.device)) / STD.to(x.device))
    return model.norm(out["x_prenorm"])


def to_float(xb, device):
    return xb.to(device, non_blocking=True).float().div_(255)


# ── Attacks: identical code for every model, final iterate, random start ──────
def pgd(x, loss_fn, norm, eps, steps):
    step = 2.5 * eps / steps
    B = x.shape[0]
    if norm == "linf":
        delta = (torch.rand_like(x) * 2 - 1) * eps
    else:
        d = torch.randn_like(x).view(B, -1)
        delta = (d / d.norm(dim=1, keepdim=True) * torch.rand(B, 1, device=x.device) * eps).view_as(x)
    delta = ((x + delta).clamp(0, 1) - x).requires_grad_(True)
    for _ in range(steps):
        g, = torch.autograd.grad(loss_fn(x + delta), delta)
        with torch.no_grad():
            if norm == "linf":
                d = (delta + step * g.sign()).clamp(-eps, eps)
            else:
                gf = g.view(B, -1)
                d = delta.view(B, -1) + step * gf / gf.norm(dim=1, keepdim=True).clamp(min=1e-12)
                dn = d.norm(dim=1, keepdim=True).clamp(min=1e-12)
                d = (d / dn * dn.clamp(max=eps)).view_as(x)
            d = (x + d).clamp(0, 1) - x
        delta = d.detach().requires_grad_(True)
    return (x + delta).detach()


def radial_freq_centroid(g):
    gg = g.mean(1)
    spec = torch.fft.fftshift(torch.fft.fft2(gg)).abs()
    H, W = gg.shape[-2:]
    fy = torch.fft.fftshift(torch.fft.fftfreq(H, device=g.device))
    fx = torch.fft.fftshift(torch.fft.fftfreq(W, device=g.device))
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    return ((spec / spec.sum(dim=(-2, -1), keepdim=True)) * r).sum(dim=(-2, -1))


# ── Per-model evaluation ──────────────────────────────────────────────────────
def evaluate(model, teacher_ref, head4, head1, data, args, device):
    res, per_image = {}, {}
    val_x, val_y = data["val_x"], data["val_y"].to(device)

    # clean heads + fidelity to the original model
    feats, cls_cos, tok_mse, patch_cos = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(val_x), args.batch_size):
            x = to_float(val_x[i:i + args.batch_size], device)
            feats.append(head_feat(model, x))
            tk = tokens(model, x)
            ref = teacher_ref[i:i + args.batch_size].to(device).float()
            cls_cos.append(F.cosine_similarity(tk[:, 0], ref[:, 0], dim=1))
            patch_cos.append(F.cosine_similarity(tk[:, 5:], ref[:, 5:], dim=2).mean(1))
            tok_mse.append((tk - ref).square().mean(dim=(1, 2)))
        feats = torch.cat(feats)
        per_image["head4"] = (head4(feats).argmax(1) == val_y).cpu().numpy()
        per_image["head1"] = (head1(feats[:, 3 * EMBED:]).argmax(1) == val_y).cpu().numpy()
        res["clean_head4"] = float(per_image["head4"].mean())
        res["clean_head1"] = float(per_image["head1"].mean())
        res["cls_cos_teacher"] = torch.cat(cls_cos).mean().item()
        res["patch_cos_teacher"] = torch.cat(patch_cos).mean().item()
        res["token_mse_teacher"] = torch.cat(tok_mse).mean().item()

        # k-NN on last-layer CLS (DINO protocol: k=20, T=0.07)
        tr = []
        for i in range(0, len(data["train_x"]), args.batch_size):
            tr.append(head_feat(model, to_float(data["train_x"][i:i + args.batch_size], device))[:, 3 * EMBED:4 * EMBED])
        tr = F.normalize(torch.cat(tr), dim=1)
        tr_y = data["train_y"].to(device)
        sim, idx = (F.normalize(feats[:, 3 * EMBED:4 * EMBED], dim=1) @ tr.T).topk(20, dim=1)
        votes = torch.zeros(len(feats), 1000, device=device).scatter_add_(1, tr_y[idx], (sim / 0.07).exp())
        per_image["knn"] = (votes.argmax(1) == val_y).cpu().numpy()
        res["clean_knn"] = float(per_image["knn"].mean())
        del tr, feats

    # attacks
    na = args.n_attack
    specs = ([("linf", r, r / 255) for r in LINF_RADII] + [("l2", e, e) for e in L2_EPS])
    acc = {f"adv_{n}_{r:g}": [] for n, r, _ in specs}
    stab = {k: [] for k in ("featadv_linf_cls_cos", "featadv_linf_rel_dist", "featadv_l2_cls_cos", "featadv_l2_rel_dist")}
    clean_sub = []
    torch.manual_seed(args.seed)
    for i in range(0, na, args.attack_batch_size):
        x = to_float(val_x[i:min(i + args.attack_batch_size, na)], device)
        y = val_y[i:i + len(x)]
        with torch.no_grad():
            clean_sub.append((head4(head_feat(model, x)).argmax(1) == y).cpu())
            own = tokens(model, x)
            var = own.var(dim=(1, 2))
        for n, r, eps in specs:
            adv = pgd(x, lambda z: F.cross_entropy(head4(head_feat(model, z)), y), n, eps, args.attack_steps)
            with torch.no_grad():
                acc[f"adv_{n}_{r:g}"].append((head4(head_feat(model, adv)).argmax(1) == y).cpu())
        for n, eps in (("linf", FEAT_LINF / 255), ("l2", FEAT_L2)):
            adv = pgd(x, lambda z: (tokens(model, z) - own).square().mean(), n, eps, args.attack_steps)
            with torch.no_grad():
                ta = tokens(model, adv)
                stab[f"featadv_{n}_cls_cos"].append(F.cosine_similarity(ta[:, 0], own[:, 0], dim=1).cpu())
                stab[f"featadv_{n}_rel_dist"].append(((ta - own).square().mean(dim=(1, 2)) / var).cpu())
    res["clean_head4_attack_subset"] = torch.cat(clean_sub).float().mean().item()
    for k, v in acc.items():
        per_image[k] = torch.cat(v).numpy()
        res[k] = float(per_image[k].mean())
    for k, v in stab.items():
        res[k] = torch.cat(v).mean().item()

    # input-gradient statistics, same readout for every model
    direction = F.normalize(torch.randn(EMBED, generator=torch.Generator().manual_seed(0)), dim=0).to(device)
    grads = []
    for i in range(0, args.n_grad, 32):
        x = to_float(val_x[i:i + 32], device).requires_grad_(True)
        cls = tokens(model, x)[:, 0]
        g, = torch.autograd.grad((cls @ direction).sum(), x)
        grads.append(g)
    g = torch.cat(grads)
    res["grad_norm"] = g.flatten(1).norm(dim=1).mean().item()
    res["grad_freq_centroid"] = radial_freq_centroid(g).mean().item()
    return res, per_image


def main():
    args = get_args()
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = get_data(args)
    print(f"val {tuple(data['val_x'].shape)}  train {tuple(data['train_x'].shape)}", flush=True)

    head4 = torch.nn.Linear(5 * EMBED, 1000)
    head4.load_state_dict(torch.load(HEAD4, map_location="cpu", weights_only=True))
    head1 = torch.nn.Linear(2 * EMBED, 1000)
    head1.load_state_dict(torch.load(HEAD1, map_location="cpu", weights_only=True))
    head4, head1 = head4.to(device).requires_grad_(False), head1.to(device).requires_grad_(False)

    teacher = build_model(None, None, device)
    with torch.no_grad():
        teacher_ref = torch.cat([tokens(teacher, to_float(data["val_x"][i:i + args.batch_size], device)).half().cpu()
                                 for i in range(0, len(data["val_x"]), args.batch_size)])
    del teacher

    zoo = model_zoo()
    if args.only:
        by_tag = {z[0]: z for z in zoo}
        zoo = [by_tag[t] for t in args.only if t in by_tag]      # keep the order given
    zoo = zoo[args.shard::args.nshards]
    for tag, family, meta, ckpt, key in zoo:
        out_json = os.path.join(args.results_dir, f"{tag}.json")
        if os.path.isfile(out_json):
            print(f"skip {tag}", flush=True)
            continue
        t0 = time.time()
        model = build_model(ckpt, key, device)
        res, per_image = evaluate(model, teacher_ref, head4, head1, data, args, device)
        res.update(tag=tag, family=family, ckpt=ckpt, n_val=args.n_val, n_attack=args.n_attack,
                   attack_steps=args.attack_steps, train_per_class=args.train_per_class, **meta)
        np.savez_compressed(os.path.join(args.results_dir, f"{tag}.npz"), **per_image)
        json.dump(res, open(out_json, "w"), indent=1)
        print(f"{tag:34s} head4 {res['clean_head4']:.3f} knn {res['clean_knn']:.3f} cls_cos {res['cls_cos_teacher']:.3f} "
              f"| linf4 {res['adv_linf_4']:.3f} l2_3 {res['adv_l2_3']:.3f} | {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
