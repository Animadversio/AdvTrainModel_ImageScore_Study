#!/bin/bash
#SBATCH --job-name=dinov2_invllrd
#SBATCH --output=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_dinov2_invllrd_%a.out
#SBATCH --error=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_dinov2_invllrd_%a.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --array=0-2

# Task mapping (feat-only, inverted LLRD, 20K steps):
#   0 : L2 eps=3.0
#   1 : L2 eps=6.0
#   2 : L2 eps=9.0

EPS_LIST=(3.0 6.0 9.0)
EPS=${EPS_LIST[$SLURM_ARRAY_TASK_ID]}

# Format eps for directory name (replace .0 suffix, then . with p)
EPS_STR=$(echo "$EPS" | sed 's/\.0$//' | sed 's/\./p/')

STORE="/groups/binxuwang/binxuwanglab/Harvard_Transfer"
OUT_BASE="${STORE}/DL_Projects/adv_train_image_score_study"
OUTPUT_DIR="${OUT_BASE}/dinov2_pag_feat-only_l2eps${EPS_STR}_invllrd_pgd5_20ksteps"

mkdir -p "$OUTPUT_DIR"
mkdir -p /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs

echo "Task ${SLURM_ARRAY_TASK_ID}: feat-only  eps=${EPS}  inverted LLRD"
echo "Output: ${OUTPUT_DIR}"
echo "Node: $(hostname)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
conda activate /n/home12/binxuwang/.conda/envs/torch2

python /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/scripts/adv_finetune_dinov2_imagenet.py \
    --objective      feat-only \
    --output_dir     "${OUTPUT_DIR}" \
    --total_steps    20000 \
    --lr_total_steps 50000 \
    --warmup_steps   2000 \
    --batch_size     64 \
    --peak_lr        2e-5 \
    --min_lr         1e-7 \
    --weight_decay   1e-4 \
    --llrd           0.75 \
    --invert_llrd \
    --eps            "${EPS}" \
    --pgd_steps      5 \
    --eval_every     500 \
    --ckpt_every     5000 \
    --eval_pgd_steps 20 \
    --eval_n         1000 \
    --num_workers    16
