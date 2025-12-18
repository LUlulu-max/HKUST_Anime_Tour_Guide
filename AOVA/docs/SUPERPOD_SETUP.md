# Superpod环境配置指南

## 准备工作

### 1. 连接到Superpod

```bash
# SSH连接到Superpod
ssh your_username@superpod.hkust.edu.hk

# 或者使用跳板机
ssh -J jumphost.hkust.edu.hk your_username@superpod
```

### 2. 查看可用GPU

```bash
# 查看GPU信息
nvidia-smi

# 查看所有节点的GPU使用情况
squeue -o "%.18i %.9P %.8j %.8u %.2t %.10M %.6D %R %b"
```

## 环境配置步骤

### Step 1: 创建工作目录

```bash
# 在home目录下创建项目文件夹
cd ~
mkdir -p AOVA
cd AOVA

# 克隆代码（或从本地上传）
git clone https://github.com/your-repo/AOVA.git
# 或使用scp上传
```

### Step 2: 创建Conda环境

```bash
# 加载Conda模块（如果需要）
module load anaconda3

# 创建Python 3.10环境
conda create -n aova python=3.10 -y
conda activate aova
```

### Step 3: 安装PyTorch (CUDA版本)

```bash
# 检查CUDA版本
nvcc --version

# 安装PyTorch（根据CUDA版本选择）
# 如果是CUDA 11.8
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# 如果是CUDA 12.1
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121

# 验证安装
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

### Step 4: 安装Avatar生成依赖

```bash
# 安装基础依赖
pip install diffusers==0.25.0
pip install transformers==4.37.0
pip install accelerate==0.26.1
pip install safetensors==0.4.1
pip install xformers==0.0.23
pip install omegaconf==2.3.0

# 安装图像处理库
pip install opencv-python==4.9.0.80
pip install Pillow==10.2.0
pip install insightface==0.7.3
pip install onnxruntime-gpu==1.17.0

# 安装ControlNet
pip install controlnet-aux==0.0.7
```

### Step 5: 下载模型文件

```bash
# 创建模型目录
mkdir -p ~/AOVA/models
cd ~/AOVA/models

# 方法1：使用huggingface-cli下载
pip install huggingface_hub

# 下载Stable Diffusion 1.5
huggingface-cli download runwayml/stable-diffusion-v1-5 \
    --local-dir sd15 \
    --local-dir-use-symlinks False

# 下载ControlNet OpenPose
huggingface-cli download lllyasviel/control_v11p_sd15_openpose \
    --local-dir controlnet_openpose \
    --local-dir-use-symlinks False

# 方法2：直接下载（如果方法1慢）
wget https://huggingface.co/runwayml/stable-diffusion-v1-5/resolve/main/v1-5-pruned.safetensors
```

## 配置Cursor远程开发

### 方法1: VS Code Remote SSH (推荐)

1. **安装VS Code Remote - SSH扩展**
   - 打开VS Code/Cursor
   - 安装 "Remote - SSH" 扩展

2. **配置SSH连接**
   - 按 `Cmd/Ctrl + Shift + P`
   - 选择 "Remote-SSH: Connect to Host"
   - 添加新主机：`your_username@superpod.hkust.edu.hk`

3. **配置SSH Key（推荐）**
   ```bash
   # 本地生成SSH密钥
   ssh-keygen -t rsa -b 4096
   
   # 复制公钥到Superpod
   ssh-copy-id your_username@superpod.hkust.edu.hk
   ```

4. **打开远程文件夹**
   - 连接成功后
   - File → Open Folder
   - 选择 `~/AOVA`

### 方法2: SFTP同步

1. **安装SFTP扩展**
   - 安装 "SFTP" 扩展

2. **配置 `.vscode/sftp.json`**
   ```json
   {
     "name": "Superpod",
     "host": "superpod.hkust.edu.hk",
     "protocol": "sftp",
     "port": 22,
     "username": "your_username",
     "remotePath": "/home/your_username/AOVA",
     "uploadOnSave": true,
     "ignore": [
       ".vscode",
       ".git",
       "__pycache__",
       "*.pyc"
     ]
   }
   ```

3. **使用**
   - 保存文件自动上传
   - 右键选择 "SFTP: Download Folder" 下载

## Slurm作业提交

### 创建训练脚本

创建 `train_avatar.slurm`:

```bash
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

# 加载环境
module load anaconda3
source activate aova

# 进入工作目录
cd ~/AOVA/backend

# 设置环境变量
export PYTHONPATH=$PYTHONPATH:~/AOVA/backend
export CUDA_VISIBLE_DEVICES=0

# 运行训练脚本
python avatar_generation/train_avatar.py \
    --avatar_id $1 \
    --images_dir $2 \
    --output_dir $3 \
    --base_model ~/AOVA/models/sd15/v1-5-pruned.safetensors \
    --steps 1000 \
    --batch_size 1

echo "Training completed!"
```

### 提交作业

```bash
# 创建日志目录
mkdir -p logs

# 提交训练任务
sbatch train_avatar.slurm avatar_123 uploads/avatars/avatar_123 outputs/avatar_123

# 查看作业状态
squeue -u $USER

# 查看作业输出
tail -f logs/avatar_*.out

# 取消作业
scancel JOB_ID
```

## 目录结构（Superpod）

```
~/AOVA/
├── backend/
│   ├── avatar_generation/
│   │   ├── train_avatar.py       # 训练脚本
│   │   ├── preprocess.py         # 图片预处理
│   │   └── generate_base.py      # 生成基础形象
│   ├── uploads/                  # 用户上传
│   └── outputs/                  # 训练输出
├── models/
│   ├── sd15/                     # Stable Diffusion 1.5
│   ├── controlnet_openpose/      # ControlNet
│   └── insightface/              # 人脸模型
├── logs/                         # 训练日志
└── scripts/
    └── train_avatar.slurm        # Slurm脚本
```

## 测试环境

```bash
# 测试GPU
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
print(f'CUDA Version: {torch.version.cuda}')
"

# 测试Diffusers
python -c "
from diffusers import StableDiffusionPipeline
print('Diffusers imported successfully')
"

# 测试InsightFace
python -c "
from insightface.app import FaceAnalysis
print('InsightFace imported successfully')
"
```

## 常见问题

### Q1: CUDA版本不匹配
```bash
# 查看可用CUDA版本
ls /usr/local/cuda*

# 加载特定CUDA版本
module load cuda/11.8
```

### Q2: 磁盘空间不足
```bash
# 查看磁盘使用
du -sh ~/AOVA/*

# 清理缓存
rm -rf ~/.cache/huggingface
rm -rf ~/.cache/torch
```

### Q3: 内存不足
```bash
# 修改Slurm脚本，增加内存
#SBATCH --mem=64G

# 或使用更小的batch size
```

### Q4: 权限问题
```bash
# 确保文件有执行权限
chmod +x scripts/*.sh
chmod +x *.slurm
```

## 性能优化

### 1. 使用多GPU（如果可用）
```bash
#SBATCH --gres=gpu:2

# 代码中使用
export CUDA_VISIBLE_DEVICES=0,1
```

### 2. 启用混合精度
```python
# 在训练脚本中
from accelerate import Accelerator
accelerator = Accelerator(mixed_precision="fp16")
```

### 3. 优化DataLoader
```python
train_dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    num_workers=4,  # 根据CPU数量调整
    pin_memory=True
)
```

## 监控训练

### 使用TensorBoard
```bash
# 启动TensorBoard
tensorboard --logdir=outputs/avatar_123/logs --port=6006

# SSH端口转发（本地查看）
ssh -L 6006:localhost:6006 your_username@superpod.hkust.edu.hk

# 浏览器打开
http://localhost:6006
```

### 实时监控GPU
```bash
# 每秒更新GPU状态
watch -n 1 nvidia-smi
```

## 数据传输

### 上传文件到Superpod
```bash
# 单个文件
scp file.py your_username@superpod.hkust.edu.hk:~/AOVA/

# 整个目录
scp -r local_folder/ your_username@superpod.hkust.edu.hk:~/AOVA/
```

### 从Superpod下载
```bash
# 下载训练好的模型
scp your_username@superpod.hkust.edu.hk:~/AOVA/outputs/avatar_123/lora.safetensors ./
```

## 下一步

1. ✅ 连接到Superpod
2. ✅ 配置环境
3. ✅ 下载模型
4. ➡️ 运行Avatar训练脚本（见下一个文档）
5. ➡️ 测试生成结果

详细的Avatar训练实现请参考 `AVATAR_TRAINING_GUIDE.md`






