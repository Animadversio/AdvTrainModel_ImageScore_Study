#!/bin/bash
#SBATCH -J cifar10_adv_l2_0p5
#SBATCH -p kempner_h100
#SBATCH --mem 64gb
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH --gres=gpu:1
#SBATCH -A kempner_binxuwang_lab
#SBATCH -o /n/home12/binxuwang/Github/adv_train_image_score_study/bash/logs/%j_cifar10_adv_l2_0p5.log
#SBATCH -e /n/home12/binxuwang/Github/adv_train_image_score_study/bash/logs/%j_cifar10_adv_l2_0p5.err

# ---- Environment ----
source ~/.bashrc
mamba activate torch2

# ---- Paths ----
REPO=/n/home12/binxuwang/Github/adv_train_image_score_study
STORE_DIR=/n/holylfs06/LABS/kempner_fellow_binxuwang/Users/binxuwang
DATA_DIR=$STORE_DIR/Datasets
OUT_DIR=$STORE_DIR/DL_Projects/adv_train_image_score_study

mkdir -p $OUT_DIR
mkdir -p $REPO/bash/logs

echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
echo "GPU:    $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Start:  $(date)"

# ---- Train ----
python $REPO/scripts/train_cifar10_adv.py \
    --data      $DATA_DIR \
    --out-dir   $OUT_DIR \
    --constraint 2 \
    --eps       0.5 \
    --attack-steps 7 \
    --epochs    150 \
    --batch-size 512 \
    --lr        0.2 \
    --workers   16 \
    --save-ckpt-iters 10

echo "Done: $(date)"
