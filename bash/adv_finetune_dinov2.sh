#!/bin/bash
#SBATCH --job-name=dinov2_pag
#SBATCH --output=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_dinov2_pag_%a.out
#SBATCH --error=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_dinov2_pag_%a.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=36:00:00
#SBATCH --array=0-2

# Task mapping:
#   0 : feat-only  (pure PAG, CLIPAG analog)
#   1 : feat-at    (PAG + classification)
#   2 : ce-at      (standard AdvTrain baseline)

OBJECTIVES=(feat-only feat-at ce-at)
OBJECTIVE=${OBJECTIVES[$SLURM_ARRAY_TASK_ID]}

STORE="/groups/binxuwang/binxuwanglab/Harvard_Transfer"
OUT_BASE="${STORE}/DL_Projects/adv_train_image_score_study"
OUTPUT_DIR="${OUT_BASE}/dinov2_pag_${OBJECTIVE}_l2eps1p5_pgd5_50ksteps"
# Run names:
#   dinov2_pag_feat-only_l2eps1p5_pgd5_50ksteps  (pure PAG)
#   dinov2_pag_feat-at_l2eps1p5_pgd5_50ksteps    (PAG + CE)
#   dinov2_pag_ce-at_l2eps1p5_pgd5_50ksteps      (AdvTrain baseline)

mkdir -p "$OUTPUT_DIR"
mkdir -p /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs

echo "Task ${SLURM_ARRAY_TASK_ID}: objective=${OBJECTIVE}"
echo "Output: ${OUTPUT_DIR}"
echo "Node: $(hostname)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
conda activate /n/home12/binxuwang/.conda/envs/torch2

python /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/scripts/adv_finetune_dinov2_imagenet.py \
    --objective   "${OBJECTIVE}" \
    --output_dir  "${OUTPUT_DIR}" \
    --total_steps  50000 \
    --warmup_steps 2000 \
    --batch_size   64 \
    --peak_lr      2e-5 \
    --min_lr       1e-7 \
    --weight_decay 1e-4 \
    --llrd         0.75 \
    --eps          1.5 \
    --pgd_steps    5 \
    --feat_lambda  1.0 \
    --eval_every   500 \
    --ckpt_every   5000 \
    --eval_pgd_steps 20 \
    --eval_n       1000 \
    --num_workers  16
