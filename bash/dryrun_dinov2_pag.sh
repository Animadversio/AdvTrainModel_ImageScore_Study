#!/bin/bash
#SBATCH --job-name=dryrun_dinov2
#SBATCH --output=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_dryrun_dinov2.out
#SBATCH --error=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_dryrun_dinov2.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00

STORE="/groups/binxuwang/binxuwanglab/Harvard_Transfer"
OUTPUT_DIR="/tmp/dryrun_dinov2_pag_$$"
mkdir -p "$OUTPUT_DIR"

echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
conda activate /n/home12/binxuwang/.conda/envs/torch2

# Run feat-only for 10 steps + 1 eval + 1 ckpt to test all code paths
python /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/scripts/adv_finetune_dinov2_imagenet.py \
    --objective   feat-only \
    --output_dir  "$OUTPUT_DIR" \
    --total_steps  10 \
    --warmup_steps 3 \
    --batch_size   16 \
    --peak_lr      2e-5 \
    --min_lr       1e-7 \
    --weight_decay 1e-4 \
    --llrd         0.75 \
    --eps          1.5 \
    --pgd_steps    5 \
    --eval_every   5 \
    --ckpt_every   10 \
    --eval_pgd_steps 5 \
    --eval_n       64 \
    --num_workers  4

echo "Dry run complete. Output:"
ls -lh "$OUTPUT_DIR"
echo "args.json:"
cat "$OUTPUT_DIR/args.json"
