#!/bin/bash
#SBATCH --job-name=viz_grad_dinov2
#SBATCH --output=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_viz_grad.out
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00

source /n/sw/Miniforge3-26.1.0-0/etc/profile.d/conda.sh
conda activate /n/home12/binxuwang/.conda/envs/torch2

SCRIPT="/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/scripts/visualize_gradients_dinov2.py"
FIGDIR="/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/figures"
STORE="/groups/binxuwang/binxuwanglab/Harvard_Transfer/DL_Projects/adv_train_image_score_study"

CKPT_FEAT_ONLY="${STORE}/dinov2_pag_feat-only_l2eps1p5_pgd5_50ksteps/checkpoint_0020000.pt"
CKPT_FEAT_AT="${STORE}/dinov2_pag_feat-at_l2eps1p5_pgd5_50ksteps/checkpoint_0020000.pt"
CKPT_CE_AT="${STORE}/dinov2_pag_ce-at_l2eps1p5_pgd5_50ksteps/checkpoint_0020000.pt"

for INPUT_TYPE in val noise; do
    echo "=== input_type=$INPUT_TYPE ==="

    python $SCRIPT \
        --checkpoint pretrained \
        --input_type $INPUT_TYPE \
        --output "${FIGDIR}/grad_pretrained_${INPUT_TYPE}.png" \
        --title "pretrained DINOv2  input=${INPUT_TYPE}"

    python $SCRIPT \
        --checkpoint $CKPT_FEAT_ONLY \
        --input_type $INPUT_TYPE \
        --output "${FIGDIR}/grad_feat-only_step20k_${INPUT_TYPE}.png" \
        --title "feat-only  step=20000  input=${INPUT_TYPE}"

    python $SCRIPT \
        --checkpoint $CKPT_FEAT_AT \
        --input_type $INPUT_TYPE \
        --output "${FIGDIR}/grad_feat-at_step20k_${INPUT_TYPE}.png" \
        --title "feat-at  step=20000  input=${INPUT_TYPE}"

    python $SCRIPT \
        --checkpoint $CKPT_CE_AT \
        --input_type $INPUT_TYPE \
        --output "${FIGDIR}/grad_ce-at_step20k_${INPUT_TYPE}.png" \
        --title "ce-at  step=20000  input=${INPUT_TYPE}"
done

echo "All figures done."
