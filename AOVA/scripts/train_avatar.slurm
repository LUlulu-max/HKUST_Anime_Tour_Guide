#!/bin/bash
#SBATCH --job-name=aova_avatar
#SBATCH --output=logs/avatar_%j.out
#SBATCH --error=logs/avatar_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=gpu

###############################################################################
# AOVA Avatar Training - Slurm Job Script
#
# 使用方法:
#   sbatch train_avatar.slurm <avatar_id> <images_dir> <output_dir>
#
# 示例:
#   sbatch train_avatar.slurm avatar_123 uploads/avatars/avatar_123 outputs/avatar_123
###############################################################################

# 打印作业信息
echo "========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
echo "Start Time: $(date)"
echo "========================================="

# 检查参数
if [ $# -lt 3 ]; then
    echo "Error: Missing arguments"
    echo "Usage: sbatch train_avatar.slurm <avatar_id> <images_dir> <output_dir>"
    exit 1
fi

AVATAR_ID=$1
IMAGES_DIR=$2
OUTPUT_DIR=$3

echo "Avatar ID: $AVATAR_ID"
echo "Images Dir: $IMAGES_DIR"
echo "Output Dir: $OUTPUT_DIR"
echo ""

# 加载环境
echo "Loading environment..."
module load anaconda3
source activate aova

# 验证环境
echo "Python: $(which python)"
echo "CUDA Available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")')"
echo ""

# 进入工作目录
cd ~/AOVA/backend

# 设置环境变量
export PYTHONPATH=$PYTHONPATH:~/AOVA/backend
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=8

# 创建输出目录
mkdir -p $OUTPUT_DIR

# 运行训练脚本
echo "Starting training..."
echo "========================================="

python avatar_generation/train_avatar.py \
    --avatar_id $AVATAR_ID \
    --images_dir $IMAGES_DIR \
    --output_dir $OUTPUT_DIR \
    --base_model ~/AOVA/models/sd15/v1-5-pruned.safetensors \
    --steps 1000 \
    --lr 1e-4 \
    --batch_size 1 \
    --lora_rank 32 \
    --save_every 100

# 检查退出状态
if [ $? -eq 0 ]; then
    echo "========================================="
    echo "Training completed successfully!"
    echo "End Time: $(date)"
    echo "========================================="
    
    # 更新数据库状态（如果有API）
    # curl -X POST http://api.aova.com/avatars/$AVATAR_ID/status \
    #     -d '{"status": "completed"}'
    
else
    echo "========================================="
    echo "Training failed!"
    echo "End Time: $(date)"
    echo "========================================="
    exit 1
fi

# 显示输出文件
echo ""
echo "Output files:"
ls -lh $OUTPUT_DIR/

echo ""
echo "Job finished!"






