#!/bin/bash
#SBATCH --job-name=eval_pgd_sweep
#SBATCH --partition=kempner_h100
#SBATCH --account=kempner_binxuwang_lab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_eval_pgd_sweep.log
#SBATCH --error=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study/bash/logs/%j_eval_pgd_sweep.err

REPO=/groups/binxuwang/binxuwanglab/home_backup_20261201/Github/adv_train_image_score_study
STORE=/groups/binxuwang/binxuwanglab/Harvard_Transfer/DL_Projects/adv_train_image_score_study
DATA=/groups/binxuwang/binxuwanglab/Harvard_Transfer/Datasets

echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name --format=csv,noheader)"

/n/home12/binxuwang/.conda/envs/torch2/bin/python $REPO/scripts/eval_adv_pgd_sweep.py \
    --ckpt-glob "$STORE/cifar10_resnet18_adv_l2_eps*/checkpoint.pt.best" \
    --eval-steps 1 3 5 7 11 20 \
    --batch-size 512 \
    --workers 8 \
    --data $DATA \
    --out $REPO/tables/eval_pgd_sweep_all_models.csv

echo "Done."
