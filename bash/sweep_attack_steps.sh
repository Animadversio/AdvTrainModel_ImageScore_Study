#!/bin/bash
#SBATCH -J adv_steps_sweep
#SBATCH -p kempner_h100
#SBATCH --mem 64gb
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH --gres=gpu:1
#SBATCH -A kempner_binxuwang_lab
#SBATCH --array=0-4
#SBATCH -o /n/home12/binxuwang/Github/adv_train_image_score_study/bash/logs/%A_%a_adv_steps_sweep.log
#SBATCH -e /n/home12/binxuwang/Github/adv_train_image_score_study/bash/logs/%A_%a_adv_steps_sweep.err

# ---- Attack steps sweep: 1, 2, 3, 5, 7 ----
# Array index → attack steps
STEPS_ARR=(1 2 3 5 7)
ATTACK_STEPS=${STEPS_ARR[$SLURM_ARRAY_TASK_ID]}

# ---- Environment ----
source ~/.bashrc
# torch2 is the default conda env on this cluster

# ---- Paths ----
REPO=/n/home12/binxuwang/Github/adv_train_image_score_study
STORE_DIR=/n/holylfs06/LABS/kempner_fellow_binxuwang/Users/binxuwang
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

# ---- Auto step size: 2.5 * eps / steps ----
# (matches the default in the script, but explicit for logging)
EPS=0.5
ATTACK_LR=$(python -c "print(round(2.5 * $EPS / $ATTACK_STEPS, 6))")
echo "Attack LR:      $ATTACK_LR"

# ---- Train (checkpoints go to local /tmp to avoid Lustre I/O errors) ----
python $REPO/scripts/train_cifar10_adv_standalone.py \
    --data          $DATA_DIR \
    --out-dir       $LOCAL_OUT \
    --exp-name      cifar10_resnet18_adv_l2_eps0p5_steps${ATTACK_STEPS} \
    --constraint    2 \
    --eps           $EPS \
    --attack-steps  $ATTACK_STEPS \
    --attack-lr     $ATTACK_LR \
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
