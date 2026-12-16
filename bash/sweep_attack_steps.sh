#!/bin/bash
#SBATCH -J adv_steps_sweep
#SBATCH -p kempner_h100
#SBATCH --mem 64gb
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH --gres=gpu:1
#SBATCH -A kempner_binxuwang_lab
#SBATCH --array=0-4
#SBATCH -o /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%A_%a_adv_steps_sweep.log
#SBATCH -e /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%A_%a_adv_steps_sweep.err

# ---- Attack steps sweep: 1, 2, 3, 5, 7 ----
# Array index → attack steps
STEPS_ARR=(1 2 3 5 7)
ATTACK_STEPS=${STEPS_ARR[$SLURM_ARRAY_TASK_ID]}

# ---- Environment ----
source ~/.bashrc
# torch2 is the default conda env on this cluster

# ---- Paths ----
REPO=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study
STORE_DIR=/groups/binxuwang/binxuwanglab/Harvard_Transfer
DATA_DIR=$STORE_DIR/Datasets
FINAL_DIR=$STORE_DIR/DL_Projects/adv_train_image_score_study
LOCAL_OUT=/tmp/adv_standalone_sweep_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}

mkdir -p $FINAL_DIR
mkdir -p $LOCAL_OUT
mkdir -p $REPO/bash/logs

echo "Job ID:         $SLURM_JOB_ID"
echo "Array Job ID:   $SLURM_ARRAY_JOB_ID"
echo "Array Task:     $SLURM_ARRAY_TASK_ID"
echo "Attack steps:   $ATTACK_STEPS"
echo "Node:           $SLURMD_NODENAME"
echo "GPU:            $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Start:          $(date)"

# ---- Train (checkpoints go to local /tmp to avoid Lustre I/O errors) ----
# attack-lr is intentionally omitted — the script auto-computes 2.5*eps/steps
EPS=0.5
python $REPO/scripts/train_cifar10_adv_standalone.py \
    --data          $DATA_DIR \
    --out-dir       $LOCAL_OUT \
    --exp-name      cifar10_resnet18_adv_l2_eps0p5_steps${ATTACK_STEPS} \
    --constraint    2 \
    --eps           $EPS \
    --attack-steps  $ATTACK_STEPS \
    --epochs        150 \
    --batch-size    512 \
    --lr            0.2 \
    --workers       16 \
    --save-ckpt-iters 10

echo "Training done: $(date)"

# ---- Copy results to permanent storage ----
echo "Copying results to $FINAL_DIR ..."
rsync -av $LOCAL_OUT/ $FINAL_DIR/
echo "Done: $(date)"
