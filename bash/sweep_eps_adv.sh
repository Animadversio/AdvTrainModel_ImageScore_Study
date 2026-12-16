#!/bin/bash
#SBATCH --job-name=adv_eps_sweep
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:30:00
#SBATCH --array=0-13
#SBATCH --output=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%A_%a_adv_eps_sweep.log
#SBATCH --error=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%A_%a_adv_eps_sweep.err

# ─────────────────────────────────────────────────────────────────────────────
# Sweep: 7 eps × 2 steps, seed=0 = 14 jobs  (array 0-13)
# eps=0.5 skipped (already done for both steps=1 and steps=7, seed=0)
#
# task  0- 6: steps=1, eps=[0.05,0.1,0.25,1.0,1.5,2.0,2.5]
# task  7-13: steps=7, eps=[0.05,0.1,0.25,1.0,1.5,2.0,2.5]
# ─────────────────────────────────────────────────────────────────────────────

source ~/.bashrc 2>/dev/null || true

EPS_ARR=(0.05 0.1 0.25 1.0 1.5 2.0 2.5)   # 7 values — eps=0.5 already done
STEPS_ARR=(1 7)
SEED=0

STEPS_IDX=$(( SLURM_ARRAY_TASK_ID / 7 ))
EPS_IDX=$(( SLURM_ARRAY_TASK_ID % 7 ))
STEPS=${STEPS_ARR[$STEPS_IDX]}
EPS=${EPS_ARR[$EPS_IDX]}
EPS_STR=$(python3 -c "print('${EPS}'.replace('.','p'))")

REPO=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study
FINAL_DIR=/groups/binxuwang/binxuwanglab/Harvard_Transfer/DL_Projects/adv_train_image_score_study
LOCAL_OUT=/tmp/adv_eps_sweep_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
DATA_DIR=/groups/binxuwang/binxuwanglab/Harvard_Transfer/Datasets

EXP_NAME=cifar10_resnet18_adv_l2_eps${EPS_STR}_steps${STEPS}_seed${SEED}

echo "Array Job ID:   $SLURM_ARRAY_JOB_ID"
echo "Array Task:     $SLURM_ARRAY_TASK_ID"
echo "EPS:            $EPS"
echo "Attack steps:   $STEPS"
echo "Seed:           $SEED"
echo "Exp name:       $EXP_NAME"
echo "Node:           $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p $LOCAL_OUT $FINAL_DIR

/n/home12/binxuwang/.conda/envs/torch2/bin/python $REPO/scripts/train_cifar10_adv_standalone.py \
    --data           $DATA_DIR \
    --out-dir        $LOCAL_OUT \
    --exp-name       $EXP_NAME \
    --adv-train      1 \
    --constraint     2 \
    --eps            $EPS \
    --attack-steps   $STEPS \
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
