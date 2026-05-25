# adv_train_image_score_study

Experimental repo for studying adversarial training and image scoring on the Kempner cluster.

## Directory Layout

| Dir | Purpose |
|-----|---------|
| `scripts/` | Experiment scripts: training, evaluation, analysis, CLI tools |
| `core/` | Reusable Python functions and library code (importable as `core`) |
| `bash/` | Slurm batch scripts for cluster job submission |
| `figures/` | Output figures (gitignored by default, commit selectively) |
| `tables/` | Output tables — CSV, LaTeX (gitignored by default) |
| `notebooks/` | Jupyter notebooks for exploration and visualization |

## Key Dependencies

- `robustness` library at `/n/home12/binxuwang/Github/robustness/` (see its CLAUDE.md)
- `torch2` conda env (default on this cluster)
- `cox` for experiment logging

## Cluster Conventions

- Large outputs (checkpoints, datasets) go to `$STORE_DIR/DL_Projects/adv_train_image_score_study/`
- Use `sbatch bash/<script>.sh` for long training runs
- Use `salloc` for interactive debugging (see cluster docs)
- Slurm account: `kempner_binxuwang_lab`

## Typical Slurm Flags

```bash
#SBATCH -p kempner_h100          # H100 partition (72hr max)
#SBATCH --mem 150gb
#SBATCH -c 16
#SBATCH --gres=gpu:1
#SBATCH -A kempner_binxuwang_lab
```

## Importing core

```python
import sys
sys.path.insert(0, '/n/home12/binxuwang/Github/adv_train_image_score_study')
from core import ...
```
