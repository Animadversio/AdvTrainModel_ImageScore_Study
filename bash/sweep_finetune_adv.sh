#!/bin/bash
#SBATCH --job-name=finetune_adv
#SBATCH --output=/n/home12/binxuwang/Github/adv_train_image_score_study/bash/logs/%j_%a_finetune_adv.err
#SBATCH --error=/n/home12/binxuwang/Github/adv_train_image_score_study/bash/logs/%j_%a_finetune_adv.err
#SBATCH --partition=kempner
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-6

# ── Experiment matrix ───────────────────────────────────────────────────────
# 7 conditions at eps=0.5 k=7 (same as our reference adv-trained model)
#
#  0: scratch         (train from random init, same as adv training — comparison baseline)
#  1: full            (fine-tune all layers from clean pretrained)
#  2: early freeze    (freeze conv1+bn1+layer1+layer2, train late layers)
#  3: late freeze     (freeze layer3+layer4+linear,   train early layers)
#  4: backbone        (freeze linear, train all conv+bn)
#  5: bn only         (train only BatchNorm affine params)
#  6: head only       (train only final linear)

FREEZE_MODES=(none none early late backbone bn head)
FINETUNE_OPTS=(
    ""
    "--finetune-from ${STORE_DIR}/DL_Projects/adv_train_image_score_study/cifar10_resnet18_std_l2_eps0.5_standalone/checkpoint.pt.best"
    "--finetune-from ${STORE_DIR}/DL_Projects/adv_train_image_score_study/cifar10_resnet18_std_l2_eps0.5_standalone/checkpoint.pt.best"
    "--finetune-from ${STORE_DIR}/DL_Projects/adv_train_image_score_study/cifar10_resnet18_std_l2_eps0.5_standalone/checkpoint.pt.best"
    "--finetune-from ${STORE_DIR}/DL_Projects/adv_train_image_score_study/cifar10_resnet18_std_l2_eps0.5_standalone/checkpoint.pt.best"
    "--finetune-from ${STORE_DIR}/DL_Projects/adv_train_image_score_study/cifar10_resnet18_std_l2_eps0.5_standalone/checkpoint.pt.best"
    "--finetune-from ${STORE_DIR}/DL_Projects/adv_train_image_score_study/cifar10_resnet18_std_l2_eps0.5_standalone/checkpoint.pt.best"
)
EXP_NAMES=(
    "cifar10_finetune_scratch_adv_l2_eps0p5_steps7"
    "cifar10_finetune_full_adv_l2_eps0p5_steps7"
    "cifar10_finetune_early_adv_l2_eps0p5_steps7"
    "cifar10_finetune_late_adv_l2_eps0p5_steps7"
    "cifar10_finetune_backbone_adv_l2_eps0p5_steps7"
    "cifar10_finetune_bn_adv_l2_eps0p5_steps7"
    "cifar10_finetune_head_adv_l2_eps0p5_steps7"
)

TASK=${SLURM_ARRAY_TASK_ID}
FREEZE=${FREEZE_MODES[$TASK]}
FTOPT=${FINETUNE_OPTS[$TASK]}
EXPNAME=${EXP_NAMES[$TASK]}

echo "Task $TASK: freeze=$FREEZE  exp=$EXPNAME"

# ── Environment ─────────────────────────────────────────────────────────────
source /n/home12/binxuwang/.bashrc
conda activate torch2

export STORE_DIR="/n/holylfs06/LABS/kempner_fellow_binxuwang/Users/binxuwang"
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
python /n/home12/binxuwang/Github/adv_train_image_score_study/scripts/finetune_adv_standalone.py \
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
