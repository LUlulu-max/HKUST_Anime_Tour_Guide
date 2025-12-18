#!/bin/bash
# AOVA Avatar Creation - 使用示例脚本

echo "AOVA Avatar Creation V2 - 使用示例"
echo "=================================="

# 创建必要的目录
mkdir -p /home/llien/AOVA/scripts/logs
mkdir -p /home/llien/AOVA/backend/avatar_generation/photos

echo ""
echo "使用方法:"
echo ""

echo "1. 快速测试（推荐）:"
echo "   sbatch run_avatar_creation.slurm photos test_avatar"
echo ""

echo "2. 指定输出目录:"
echo "   sbatch run_avatar_creation.slurm photos my_avatar ../../output"
echo ""

echo "3. 使用ComfyUI（需要ComfyUI服务器）:"
echo "   sbatch run_avatar_creation.slurm photos my_avatar ../../output true"
echo ""

echo "4. 查看任务状态:"
echo "   squeue -u \$USER"
echo ""

echo "5. 查看输出日志:"
echo "   tail -f logs/avatar_*.out"
echo ""

echo "准备步骤:"
echo "1. 将您的图片放入 photos/ 目录"
echo "2. 确保conda环境 'aova' 已激活"
echo "3. 根据需要安装依赖: pip install insightface rembg"
echo ""

echo "示例命令:"
echo "  # 准备图片"
echo "  cp your_images/*.png /home/llien/AOVA/backend/avatar_generation/photos/"
echo ""
echo "  # 提交任务"
echo "  cd /home/llien/AOVA/scripts"
echo "  sbatch run_avatar_creation.slurm photos test_avatar"
echo ""

echo "输出位置:"
echo "  /home/llien/AOVA/avatars_output/test_avatar/"
echo "  ├── 01_processed/          # 预处理图像"
echo "  ├── 02_poses/              # 姿态骨架"
echo "  ├── 03_action_frames/      # 动作帧"
echo "  ├── 04_action_frames_nobg/ # 去背景版本"
echo "  ├── 05_preview.mp4         # 预览视频"
echo "  └── metadata.json          # 元数据"
echo ""

echo "V2改进功能:"
echo "  ✓ 多策略人脸检测（支持动漫图片）"
echo "  ✓ 6种新姿态（wave左手、present右手等）"
echo "  ✓ 表情-动作固定搭配"
echo "  ✓ action-neutral-action平滑过渡"
echo "  ✓ 可选依赖支持"
echo ""


