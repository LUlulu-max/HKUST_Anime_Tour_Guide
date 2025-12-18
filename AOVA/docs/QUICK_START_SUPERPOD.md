# Superpod 快速开始指南

## 🚀 5分钟快速配置

### Step 1: 连接到Superpod

```bash
# SSH连接
ssh your_username@superpod.hkust.edu.hk

# 输入密码后进入
```

### Step 2: 上传配置脚本

**在本地电脑运行：**

```bash
# 进入AOVA项目目录
cd /Users/lilu/Desktop/IT_Projects/IP/AOVA

# 上传配置脚本到Superpod
scp scripts/setup_superpod.sh your_username@superpod.hkust.edu.hk:~/

# 上传训练脚本
scp scripts/train_avatar.slurm your_username@superpod.hkust.edu.hk:~/

# 上传后端代码（整个backend目录）
scp -r backend/ your_username@superpod.hkust.edu.hk:~/AOVA/
```

### Step 3: 运行自动配置

**在Superpod上运行：**

```bash
# 进入home目录
cd ~

# 运行配置脚本
bash setup_superpod.sh
```

这个脚本会自动：
- ✅ 创建Conda环境
- ✅ 安装PyTorch和所有依赖
- ✅ 下载Stable Diffusion模型
- ✅ 下载ControlNet模型
- ✅ 配置环境变量
- ✅ 运行测试

**预计时间：15-20分钟**（大部分时间在下载模型）

### Step 4: 激活环境

```bash
# 使用快捷脚本
source ~/AOVA/activate.sh

# 或手动激活
conda activate aova
```

### Step 5: 测试训练

```bash
# 创建测试目录
mkdir -p ~/AOVA/test_data
mkdir -p ~/AOVA/logs

# 下载测试图片（或上传自己的）
# 假设你已经有测试图片在 ~/AOVA/test_data/

# 提交训练任务
cd ~/AOVA
sbatch scripts/train_avatar.slurm \
    test_avatar \
    test_data \
    outputs/test_avatar

# 查看作业状态
squeue -u $USER

# 查看实时日志
tail -f logs/avatar_*.out
```

## 📱 完整工作流程

### 1. 在本地开发前端
```bash
# 本地运行前端
cd frontend
npm run dev
```

### 2. 用户上传图片
- 用户在网页上传1-20张照片
- 前端保存到本地 `uploads/avatars/avatar_123/`

### 3. 传输到Superpod
```bash
# 将用户上传的图片传到Superpod
scp -r uploads/avatars/avatar_123 \
    your_username@superpod.hkust.edu.hk:~/AOVA/uploads/avatars/
```

### 4. 提交训练任务
```bash
# SSH到Superpod
ssh your_username@superpod.hkust.edu.hk

# 激活环境
source ~/AOVA/activate.sh

# 提交训练
sbatch scripts/train_avatar.slurm \
    avatar_123 \
    uploads/avatars/avatar_123 \
    outputs/avatar_123
```

### 5. 监控进度
```bash
# 查看队列
squeue -u $USER

# 查看日志
tail -f logs/avatar_*.out

# 查看GPU使用
watch -n 1 nvidia-smi
```

### 6. 下载结果
```bash
# 训练完成后，从Superpod下载结果
scp -r your_username@superpod.hkust.edu.hk:~/AOVA/outputs/avatar_123 \
    ./outputs/
```

### 7. 使用训练好的模型
```bash
# 将LoRA权重和基础图片放到后端
cp outputs/avatar_123/final.safetensors backend/models/avatars/
cp outputs/avatar_123/base_avatar.png backend/models/avatars/
```

## 🔧 常用命令

### Slurm作业管理
```bash
# 查看所有作业
squeue -u $USER

# 查看特定作业详情
scontrol show job JOB_ID

# 取消作业
scancel JOB_ID

# 查看作业历史
sacct -u $USER

# 查看队列优先级
sprio -u $USER
```

### 文件传输
```bash
# 上传单个文件
scp local_file user@superpod:~/AOVA/

# 上传整个目录
scp -r local_dir user@superpod:~/AOVA/

# 下载文件
scp user@superpod:~/AOVA/outputs/file.txt ./

# 使用rsync（更高效）
rsync -avz --progress local_dir/ user@superpod:~/AOVA/dir/
```

### 环境管理
```bash
# 激活环境
conda activate aova

# 查看已安装的包
pip list

# 更新包
pip install --upgrade diffusers

# 冻结环境
pip freeze > requirements_superpod.txt
```

## 📊 监控和调试

### 实时监控
```bash
# GPU使用情况
watch -n 1 nvidia-smi

# 内存使用
htop

# 磁盘空间
df -h

# 查看进程
ps aux | grep python
```

### 调试训练
```bash
# 交互式调试（申请GPU节点）
srun --gres=gpu:1 --mem=32G --pty bash

# 激活环境
conda activate aova

# 交互式运行Python
ipython

# 测试导入
python -c "import torch; print(torch.cuda.is_available())"
```

### 查看日志
```bash
# 实时查看输出
tail -f logs/avatar_*.out

# 查看错误
tail -f logs/avatar_*.err

# 搜索特定内容
grep "Error" logs/avatar_*.err
```

## ⚠️ 注意事项

### 1. 配额限制
- 检查磁盘配额：`quota -s`
- 清理不需要的文件
- 定期备份重要数据

### 2. GPU时间限制
- 默认可能有最大运行时间限制
- 使用checkpoint保存中间结果
- 长时间训练考虑分阶段进行

### 3. 并发任务
- 同时运行多个训练任务
- 注意不要超过配额
- 合理分配资源

### 4. 数据安全
- 定期备份训练好的模型
- 不要在Superpod上存储敏感数据
- 使用`.gitignore`排除大文件

## 🎯 性能优化建议

### 1. 加快训练速度
```python
# 使用更小的LoRA rank
--lora_rank 16  # 默认32

# 减少训练步数（快速测试）
--steps 500

# 启用梯度累积
--gradient_accumulation_steps 4
```

### 2. 节省内存
```python
# 使用更小的batch size
--batch_size 1

# 启用CPU offload
pipe.enable_sequential_cpu_offload()

# 使用8bit优化器
--use_8bit_adam
```

### 3. 批量处理
```bash
# 一次提交多个任务
for i in {1..5}; do
    sbatch train_avatar.slurm avatar_$i data_$i output_$i
done
```

## 🆘 故障排查

### 问题1: CUDA Out of Memory
```bash
# 解决方案：
# 1. 减小batch size
# 2. 使用gradient checkpointing
# 3. 申请更多GPU内存
#SBATCH --gres=gpu:1 --mem=64G
```

### 问题2: 模型下载失败
```bash
# 使用国内镜像
export HF_ENDPOINT=https://hf-mirror.com

# 或手动下载后上传
```

### 问题3: 作业卡住
```bash
# 查看详细状态
scontrol show job JOB_ID

# 如果长时间pending，检查资源是否可用
sinfo
```

### 问题4: 权限问题
```bash
# 确保文件有执行权限
chmod +x scripts/*.sh
chmod +x *.slurm

# 检查目录权限
ls -la ~/AOVA/
```

## 📚 下一步

1. ✅ 完成环境配置
2. ✅ 测试训练流程
3. ➡️ 集成到后端API
4. ➡️ 实现自动化部署
5. ➡️ 优化训练性能

详细的Avatar训练原理请参考 `docs/IMPLEMENTATION_GUIDE.md`






