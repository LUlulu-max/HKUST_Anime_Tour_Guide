#!/bin/bash
#SBATCH --job-name=AOVA_Avatar
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --account=msccsit2024
#SBATCH --partition=normal           # 修改为您的GPU分区名称
#SBATCH --output=logs/avatar_%j.out
#SBATCH --error=logs/avatar_%j.err
#SBATCH --mem=8G                     # 内存需求
#SBATCH --cpus-per-task=4            # CPU核心数

# AOVA Avatar Creation - SLURM Job Script (V2增强版)
# 用于在学校Superpod上运行avatar creation流水线
# 
# 主要改进：
# - 多策略人脸检测（支持动漫图片）
# - 6种新姿态定义（wave左手、present右手等）
# - 表情-动作固定搭配
# - action-neutral-action平滑过渡
# - 可选依赖支持（insightface、rembg）

module purge
set -e

echo "========================================="
echo "AOVA Avatar Creation V2"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "========================================="

# 激活conda环境
source ~/anaconda3/bin/activate aova
echo "Conda env: $CONDA_DEFAULT_ENV"

# 检查Python环境
python --version
pip list | grep -E "(opencv|numpy|pillow)" | head -5

# 检查GPU（如果可用）
if command -v nvidia-smi &> /dev/null; then
    echo ""
    echo "GPU信息:"
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits
else
    echo "⚠ GPU不可用，将使用CPU模式"
fi

# 进入工作目录
cd /home/llien/AOVA/backend/avatar_generation

# 检查输入目录
INPUT_DIR=${1:-"photos"}
AVATAR_NAME=${2:-"test_avatar"}
OUTPUT_DIR=${3:-"../../avatars_output"}
USE_COMFYUI=${4:-"false"}  # 是否使用ComfyUI

echo ""
echo "配置:"
echo "  输入目录: $INPUT_DIR"
echo "  Avatar名称: $AVATAR_NAME"
echo "  输出目录: $OUTPUT_DIR"
echo "  使用ComfyUI: $USE_COMFYUI"
echo ""

# 检查输入目录是否存在
if [ ! -d "$INPUT_DIR" ]; then
    echo "错误: 输入目录不存在: $INPUT_DIR"
    echo "请创建目录并放入1-20张照片"
    echo ""
    echo "示例:"
    echo "  mkdir -p photos"
    echo "  cp your_images/*.png photos/"
    exit 1
fi

# 检查是否有图片
NUM_IMAGES=$(ls -1 $INPUT_DIR/*.{jpg,jpeg,png,JPG,JPEG,PNG} 2>/dev/null | wc -l)
if [ $NUM_IMAGES -eq 0 ]; then
    echo "错误: 输入目录中没有图片"
    echo "支持的格式: jpg, jpeg, png"
    exit 1
fi

echo "找到 $NUM_IMAGES 张图片"
echo ""

# 检查依赖
echo "检查依赖..."
python -c "
try:
    from preprocess import ImagePreprocessor
    print('✓ ImagePreprocessor (支持多策略检测)')
except Exception as e:
    print(f'✗ ImagePreprocessor: {e}')

try:
    from pose_generator import PoseGenerator, ACTION_CONFIGS
    print(f'✓ PoseGenerator (6种姿态: {list(ACTION_CONFIGS.keys())})')
except Exception as e:
    print(f'✗ PoseGenerator: {e}')

try:
    from frame_interpolation import VideoComposer
    print('✓ VideoComposer (平滑过渡)')
except Exception as e:
    print(f'✗ VideoComposer: {e}')

try:
    import insightface
    print('✓ InsightFace (人脸检测)')
except ImportError:
    print('⚠ InsightFace 未安装 (将使用备用检测)')

try:
    import rembg
    print('✓ rembg (背景去除)')
except ImportError:
    print('⚠ rembg 未安装 (将跳过背景去除)')
"

echo ""

# 运行avatar creation流水线
echo "===== 开始Avatar Creation流水线 V2 ====="
echo "改进功能:"
echo "  - 多策略人脸检测（支持动漫图片）"
echo "  - 6种新姿态（wave左手、present右手等）"
echo "  - 表情-动作固定搭配"
echo "  - action-neutral-action平滑过渡"
echo ""

if [ "$USE_COMFYUI" = "true" ]; then
    echo "使用ComfyUI模式（需要ComfyUI服务器）..."
    python pipeline.py \
        --input_dir "$INPUT_DIR" \
        --name "$AVATAR_NAME" \
        --output_dir "$OUTPUT_DIR" \
        --comfyui_server 127.0.0.1:8188
else
    echo "使用快速模式（跳过ComfyUI）..."
    python pipeline.py \
        --input_dir "$INPUT_DIR" \
        --name "$AVATAR_NAME" \
        --output_dir "$OUTPUT_DIR" \
        --skip_comfyui
fi

# 检查输出
if [ -d "$OUTPUT_DIR/$AVATAR_NAME" ]; then
    echo ""
    echo "输出文件:"
    ls -la "$OUTPUT_DIR/$AVATAR_NAME/"
    echo ""
    
    # 检查关键文件
    if [ -f "$OUTPUT_DIR/$AVATAR_NAME/05_preview.mp4" ]; then
        echo "✓ 预览视频已生成"
    fi
    
    if [ -d "$OUTPUT_DIR/$AVATAR_NAME/04_action_frames_nobg" ]; then
        NOBG_COUNT=$(ls "$OUTPUT_DIR/$AVATAR_NAME/04_action_frames_nobg"/*.png 2>/dev/null | wc -l)
        echo "✓ 去背景动作帧: $NOBG_COUNT 个"
    fi
    
    if [ -d "$OUTPUT_DIR/$AVATAR_NAME/02_poses" ]; then
        POSE_COUNT=$(ls "$OUTPUT_DIR/$AVATAR_NAME/02_poses"/*.png 2>/dev/null | wc -l)
        echo "✓ 姿态骨架图: $POSE_COUNT 个"
    fi
fi

echo ""
echo "========================================="
echo "✅ Avatar Creation V2完成！"
echo "End time: $(date)"
echo "输出目录: $OUTPUT_DIR/$AVATAR_NAME"
echo ""
echo "使用说明:"
echo "  1. 查看预览视频: $OUTPUT_DIR/$AVATAR_NAME/05_preview.mp4"
echo "  2. 动作帧（去背景）: $OUTPUT_DIR/$AVATAR_NAME/04_action_frames_nobg/"
echo "  3. 姿态骨架图: $OUTPUT_DIR/$AVATAR_NAME/02_poses/"
echo "========================================="

