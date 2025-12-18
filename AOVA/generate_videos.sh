#!/bin/bash
# 生成动作库视频脚本

echo "=========================================="
echo "生成动作库视频"
echo "=========================================="

cd /home/llien/AOVA

# 使用rendering环境
micromamba run -n rendering python generate_action_videos.py \
    --avatar-dir backend/avatar_generation/avatars_output/onetest \
    --duration 3.0 \
    --fps 25 \
    --loop-type static

echo ""
echo "=========================================="
echo "检查生成结果"
echo "=========================================="
python check_action_videos.py --avatar-dir backend/avatar_generation/avatars_output/onetest
