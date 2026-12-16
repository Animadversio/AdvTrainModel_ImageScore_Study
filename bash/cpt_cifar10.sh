#!/bin/bash
#SBATCH --job-name=cpt_cifar
#SBATCH --output=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_%a_cpt_cifar.out
#SBATCH --error=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_%a_cpt_cifar.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2

# Cooperative Perturbation Training (CPT) vs standard AT on CIFAR-10
# Task mapping:
#   0 : CPT    (flipped attack, eps=0.5, steps=7)
#   1 : AT     (standard attack, eps=0.5, steps=7)  — reference
#   2 : clean  (no adv training)                    — reference

STORE="/groups/binxuwang/binxuwanglab/Harvard_Transfer"
CIFAR_DATA="${STORE}/Datasets"
STD_CKPT="${STORE}/DL_Projects/adv_train_image_score_study/cifar10_resnet18_std_seed0/checkpoint.pt.best"
OUT_BASE="${STORE}/DL_Projects/adv_train_image_score_study"

source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
conda activate /n/home12/binxuwang/.conda/envs/torch2

TASK=${SLURM_ARRAY_TASK_ID}

if [ "$TASK" -eq 0 ]; then
    EXP="cifar10_finetune_cpt_l2_eps0p5_steps7"
    FLIP="--flip-attack"
    ADV="1"
elif [ "$TASK" -eq 1 ]; then
    EXP="cifar10_finetune_at_l2_eps0p5_steps7_ref"
    FLIP=""
    ADV="1"
else
    EXP="cifar10_finetune_clean_ref"
    FLIP=""
    ADV="0"
fi

TMP_OUT="/tmp/${EXP}_${SLURM_JOB_ID}"
FINAL_OUT="${OUT_BASE}/${EXP}"

echo "Task ${TASK}: ${EXP}"
echo "Node: $(hostname)  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"

python /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/scripts/finetune_adv_standalone.py \
    --data           "${CIFAR_DATA}" \
    --finetune-from  "${STD_CKPT}" \
    --out-dir        "${TMP_OUT}" \
    --exp-name       "${EXP}" \
    --freeze-layers  none \
    --epochs         50 \
    --lr             0.01 \
    --adv-train      "${ADV}" \
    --constraint     2 \
    --eps            0.5 \
    --attack-steps   7 \
    ${FLIP}

echo "Rsyncing to ${FINAL_OUT}"
mkdir -p "${FINAL_OUT}"
rsync -av "${TMP_OUT}/${EXP}/" "${FINAL_OUT}/"
echo "Done."
