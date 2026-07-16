#!/bin/bash
# ================================================================
# train_pancreas_unet_fold0.sh
# Train synt.pancreas.fold0.no_pretrain.unet (Linux version)
#
# 单卡模式 + AMP 混合精度 + batch_size=4
# 数据路径: Pixel2Cancer/data/
# ================================================================

set -e

# 激活 conda 环境（torch-2.0-env）
source /gpfs/spack/opt/linux-rocky8-icelake/gcc-8.5.0/anaconda3-2022.10-4dp3trddxrrzcg6rozuot7ckgh3zjche/bin/activate /gpfs/spack/opt/linux-rocky8-icelake/gcc-8.5.0/anaconda3-2022.10-4dp3trddxrrzcg6rozuot7ckgh3zjche/envs/torch-2.0-env

# 切换到项目目录
cd "$(dirname "$0")"

echo ""
echo "========================================"
echo "Training: synt.pancreas.fold0.no_pretrain.unet"
echo "Organ:    pancreas | Model: UNet"
echo "BS: 4 | AMP: ON | Epochs: 2000 | Val every: 200"
echo "Data:     ./data"
echo "========================================"
echo ""

DATA_DIR="$(pwd)/data"

echo "[DEBUG] Starting python..." && python -u -W ignore main.py \
    --optim_lr=4e-4 \
    --batch_size=4 \
    --lrschedule=warmup_cosine \
    --optim_name=adamw \
    --model_name=unet \
    --val_every=200 \
    --max_epochs=2000 \
    --save_checkpoint \
    --workers=0 \
    --cache_num=32 \
    --val_overlap=0.5 \
    --syn \
    --logdir="runs_pancreas/synt.pancreas.fold0.no_pretrain.unet" \
    --train_dir "$DATA_DIR" \
    --val_dir "$DATA_DIR" \
    --organ=pancreas \
    --json_dir datafolds/5_fold/pancreas/pancreas_tumor_0.json

echo ""
echo "Training completed!"
echo "Output in: runs_pancreas/synt.pancreas.fold0.no_pretrain.unet"
