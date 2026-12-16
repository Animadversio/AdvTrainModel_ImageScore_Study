#!/bin/bash
#SBATCH --job-name=finetune_adv
#SBATCH --output=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_%a_finetune_adv.err
#SBATCH --error=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_%a_finetune_adv.err
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=11

# ── Experiment matrix ───────────────────────────────────────────────────────
# New tasks only; set --array=0-11 to rerun all
#
#  9: early3   (train conv1+layer1+layer2+layer3, freeze only layer4+linear)
# 10: late_bn  (train conv1+layer1+layer2 + all BN affine params in frozen layers)
# 11: early1   (train conv1+bn1+layer1, freeze layer2+layer3+layer4+linear)

FREEZE_MODES=(none none early late backbone bn head conv1only layer1only early3 late_bn early1)
EXP_NAMES=(
    "cifar10_finetune_scratch_adv_l2_eps0p5_steps7"
    "cifar10_finetune_full_adv_l2_eps0p5_steps7"
    "cifar10_finetune_early_adv_l2_eps0p5_steps7"
    "cifar10_finetune_late_adv_l2_eps0p5_steps7"
    "cifar10_finetune_backbone_adv_l2_eps0p5_steps7"
    "cifar10_finetune_bn_adv_l2_eps0p5_steps7"
    "cifar10_finetune_head_adv_l2_eps0p5_steps7"
    "cifar10_finetune_conv1only_adv_l2_eps0p5_steps7"
    "cifar10_finetune_layer1only_adv_l2_eps0p5_steps7"
    "cifar10_finetune_early3_adv_l2_eps0p5_steps7"
    "cifar10_finetune_late_bn_adv_l2_eps0p5_steps7"
    "cifar10_finetune_early1_adv_l2_eps0p5_steps7"
)

TASK=${SLURM_ARRAY_TASK_ID}
FREEZE=${FREEZE_MODES[$TASK]}
FTOPT=${FINETUNE_OPTS[$TASK]}
EXPNAME=${EXP_NAMES[$TASK]}

echo "Task $TASK: freeze=$FREEZE  exp=$EXPNAME"

# ── Environment ─────────────────────────────────────────────────────────────
source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
conda activate /n/home12/binxuwang/.conda/envs/torch2

export STORE_DIR="/groups/binxuwang/binxuwanglab/Harvard_Transfer"
TMP_OUT="/tmp/finetune_${SLURM_JOB_ID}_${TASK}"

# ── Find clean pretrained checkpoint ────────────────────────────────────────
# Use std0 baseline (seed 0 clean model) as the pretrained source
CLEAN_CKPT="${STORE_DIR}/DL_Projects/adv_train_image_score_study/cifar10_resnet18_std_seed0/checkpoint.pt.best"

echo "Clean checkpoint: $CLEAN_CKPT"

# For task 0 (scratch), no --finetune-from
if [ "$TASK" -eq 0 ]; then
    FTARG=""
else
    if [ -z "$CLEAN_CKPT" ] || [ ! -f "$CLEAN_CKPT" ]; then
        echo "ERROR: could not find clean pretrained checkpoint. Exiting."
        exit 1
    fi
    FTARG="--finetune-from $CLEAN_CKPT"
fi

# ── Run ──────────────────────────────────────────────────────────────────────
python /groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/scripts/finetune_adv_standalone.py \
    --data     "${STORE_DIR}/Datasets" \
    --out-dir  "$TMP_OUT" \
    --exp-name "$EXPNAME" \
    $FTARG \
    --freeze-layers "$FREEZE" \
    --constraint 2 \
    --eps 0.5 \
    --attack-steps 7 \
    --epochs 50 \
    --batch-size 512 \
    --lr 0.01 \
    --step-lr 20 \
    --step-lr-gamma 0.1 \
    --workers 16 \
    --save-ckpt-iters 5

# ── Rsync to permanent storage (Lustre) ──────────────────────────────────────
FINAL="${STORE_DIR}/DL_Projects/adv_train_image_score_study/${EXPNAME}"
mkdir -p "$FINAL"
rsync -av "${TMP_OUT}/${EXPNAME}/" "$FINAL/"
echo "Synced to $FINAL"
