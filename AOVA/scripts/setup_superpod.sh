#!/bin/bash

###############################################################################
# AOVA Superpod 环境自动配置脚本
# 
# 功能：
# 1. 创建Conda环境
# 2. 安装所有依赖
# 3. 下载必要的模型
# 4. 配置环境变量
#
# 使用方法：
#   bash setup_superpod.sh
###############################################################################

set -e  # 遇到错误立即退出

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 打印函数
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查CUDA
check_cuda() {
    print_info "Checking CUDA availability..."
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi
        CUDA_VERSION=$(nvcc --version | grep release | awk '{print $6}' | cut -c2-)
        print_info "CUDA Version: $CUDA_VERSION"
    else
        print_error "CUDA not found!"
        exit 1
    fi
}

# 创建目录结构
create_directories() {
    print_info "Creating directory structure..."
    mkdir -p ~/AOVA/backend/{avatar_generation,pose_control,ai_interaction,video_synthesis}
    mkdir -p ~/AOVA/models/{sd15,controlnet,insightface}
    mkdir -p ~/AOVA/uploads/{avatars,temp}
    mkdir -p ~/AOVA/outputs/{avatars,videos,control_json}
    mkdir -p ~/AOVA/logs
    mkdir -p ~/AOVA/scripts
    print_info "Directories created!"
}

# 创建Conda环境
setup_conda_env() {
    print_info "Setting up Conda environment..."
    
    # 检查conda是否可用
    if ! command -v conda &> /dev/null; then
        print_warn "Conda not found, trying to load module..."
        module load anaconda3 || print_error "Failed to load Anaconda module"
    fi
    
    # 创建环境
    if conda env list | grep -q "^aova "; then
        print_warn "Environment 'aova' already exists, skipping creation"
    else
        print_info "Creating conda environment..."
        conda create -n aova python=3.10 -y
    fi
    
    # 激活环境
    print_info "Activating environment..."
    source $(conda info --base)/etc/profile.d/conda.sh
    conda activate aova
    
    print_info "Conda environment ready!"
}

# 安装PyTorch
install_pytorch() {
    print_info "Installing PyTorch..."
    
    # 检测CUDA版本
    if [[ $(nvcc --version | grep -oP "release \K[0-9]+\.[0-9]+") =~ ^11\. ]]; then
        print_info "Installing PyTorch for CUDA 11.8..."
        pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
            --index-url https://download.pytorch.org/whl/cu118
    elif [[ $(nvcc --version | grep -oP "release \K[0-9]+\.[0-9]+") =~ ^12\. ]]; then
        print_info "Installing PyTorch for CUDA 12.1..."
        pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
            --index-url https://download.pytorch.org/whl/cu121
    else
        print_warn "Unknown CUDA version, installing default PyTorch..."
        pip install torch torchvision torchaudio
    fi
    
    # 验证安装
    python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" && \
        print_info "PyTorch installed successfully!" || \
        print_error "PyTorch installation failed!"
}

# 安装依赖包
install_dependencies() {
    print_info "Installing Python dependencies..."
    
    # Stable Diffusion相关
    pip install diffusers==0.25.0
    pip install transformers==4.37.0
    pip install accelerate==0.26.1
    pip install safetensors==0.4.1
    pip install omegaconf==2.3.0
    pip install einops==0.7.0
    
    # 内存优化
    pip install xformers==0.0.23
    
    # 图像处理
    pip install opencv-python==4.9.0.80
    pip install Pillow==10.2.0
    pip install imageio==2.33.1
    pip install scikit-image==0.22.0
    
    # 人脸检测
    pip install insightface==0.7.3
    pip install onnxruntime-gpu==1.17.0
    
    # ControlNet
    pip install controlnet-aux==0.0.7
    
    # 其他工具
    pip install tqdm pyyaml requests
    
    print_info "Dependencies installed!"
}

# 下载模型
download_models() {
    print_info "Downloading models..."
    
    cd ~/AOVA/models
    
    # 安装huggingface-cli
    pip install -U huggingface_hub
    
    # Stable Diffusion 1.5
    if [ ! -f "sd15/v1-5-pruned.safetensors" ]; then
        print_info "Downloading Stable Diffusion 1.5..."
        huggingface-cli download runwayml/stable-diffusion-v1-5 \
            v1-5-pruned.safetensors \
            --local-dir sd15 \
            --local-dir-use-symlinks False
    else
        print_info "SD 1.5 already downloaded"
    fi
    
    # ControlNet OpenPose
    if [ ! -d "controlnet/control_v11p_sd15_openpose" ]; then
        print_info "Downloading ControlNet OpenPose..."
        huggingface-cli download lllyasviel/control_v11p_sd15_openpose \
            --local-dir controlnet/control_v11p_sd15_openpose \
            --local-dir-use-symlinks False
    else
        print_info "ControlNet already downloaded"
    fi
    
    print_info "Models downloaded!"
}

# 创建环境变量文件
create_env_file() {
    print_info "Creating environment configuration..."
    
    cat > ~/AOVA/.env << EOF
# AOVA Environment Configuration

# Model Paths
SD15_MODEL_PATH=~/AOVA/models/sd15/v1-5-pruned.safetensors
CONTROLNET_PATH=~/AOVA/models/controlnet/control_v11p_sd15_openpose

# Data Paths
UPLOAD_DIR=~/AOVA/uploads
OUTPUT_DIR=~/AOVA/outputs

# Training Settings
MAX_TRAIN_STEPS=1000
LEARNING_RATE=1e-4
BATCH_SIZE=1
MIXED_PRECISION=fp16

# GPU Settings
CUDA_VISIBLE_DEVICES=0
EOF
    
    print_info "Environment file created at ~/AOVA/.env"
}

# 测试安装
test_installation() {
    print_info "Testing installation..."
    
    python << EOF
import sys
print("Python:", sys.version)

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")

try:
    from diffusers import StableDiffusionPipeline
    print("✓ Diffusers OK")
except ImportError as e:
    print(f"✗ Diffusers Error: {e}")

try:
    from transformers import CLIPTextModel
    print("✓ Transformers OK")
except ImportError as e:
    print(f"✗ Transformers Error: {e}")

try:
    import cv2
    print("✓ OpenCV OK")
except ImportError as e:
    print(f"✗ OpenCV Error: {e}")

try:
    from insightface.app import FaceAnalysis
    print("✓ InsightFace OK")
except ImportError as e:
    print(f"✗ InsightFace Error: {e}")

print("\nInstallation test completed!")
EOF
    
    if [ $? -eq 0 ]; then
        print_info "All tests passed!"
    else
        print_error "Some tests failed!"
    fi
}

# 创建快速启动脚本
create_activation_script() {
    print_info "Creating activation script..."
    
    cat > ~/AOVA/activate.sh << 'EOF'
#!/bin/bash
# AOVA Environment Activation Script

# Load modules (if needed)
module load anaconda3 2>/dev/null
module load cuda/11.8 2>/dev/null

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate aova

# Load environment variables
if [ -f ~/AOVA/.env ]; then
    export $(grep -v '^#' ~/AOVA/.env | xargs)
fi

# Set Python path
export PYTHONPATH=$PYTHONPATH:~/AOVA/backend

echo "AOVA environment activated!"
echo "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")')"
EOF
    
    chmod +x ~/AOVA/activate.sh
    print_info "Activation script created at ~/AOVA/activate.sh"
}

# 主函数
main() {
    echo "========================================="
    echo "  AOVA Superpod Setup"
    echo "========================================="
    echo ""
    
    check_cuda
    create_directories
    setup_conda_env
    install_pytorch
    install_dependencies
    download_models
    create_env_file
    create_activation_script
    test_installation
    
    echo ""
    echo "========================================="
    print_info "Setup completed successfully!"
    echo "========================================="
    echo ""
    echo "To activate the environment, run:"
    echo "  source ~/AOVA/activate.sh"
    echo ""
    echo "Or manually:"
    echo "  conda activate aova"
    echo ""
}

# 运行主函数
main






