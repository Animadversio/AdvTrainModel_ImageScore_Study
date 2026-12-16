#!/bin/bash
#SBATCH --job-name=cifar10_clean_baseline
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0:30:00
#SBATCH --array=0-2
#SBATCH --output=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%A_%a_clean_baseline.log
#SBATCH --error=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%A_%a_clean_baseline.err

# Standard (non-adversarial) ResNet18 training on CIFAR-10, 3 seeds for variability.

source ~/.bashrc 2>/dev/null || true

SEED=$SLURM_ARRAY_TASK_ID

REPO=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study
FINAL_DIR=/groups/binxuwang/binxuwanglab/Harvard_Transfer/DL_Projects/adv_train_image_score_study
LOCAL_OUT=/tmp/clean_baseline_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
DATA_DIR=/groups/binxuwang/binxuwanglab/Harvard_Transfer/Datasets

EXP_NAME=cifar10_resnet18_std_seed${SEED}

echo "Array Task:     $SLURM_ARRAY_TASK_ID"
echo "Seed:           $SEED"
echo "Exp name:       $EXP_NAME"
echo "Node:           $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p $LOCAL_OUT $FINAL_DIR

/n/home12/binxuwang/.conda/envs/torch2/bin/python $REPO/scripts/train_cifar10_adv_standalone.py \
    --data           $DATA_DIR \
    --out-dir        $LOCAL_OUT \
    --exp-name       $EXP_NAME \
    --adv-train      0 \
    --epochs         150 \
    --batch-size     512 \
    --lr             0.2 \
    --step-lr        50 \
    --workers        16 \
    --save-ckpt-iters 10

echo "Training done, syncing to $FINAL_DIR/$EXP_NAME"
rsync -av $LOCAL_OUT/$EXP_NAME/ $FINAL_DIR/$EXP_NAME/
rm -rf $LOCAL_OUT
echo "Done."
