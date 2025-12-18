# Avatar Creation 模块使用指南

## 概述

Avatar Creation 模块负责根据用户上传的1-20张照片，生成个性化的数字人形象及其5种动作帧。

## 技术架构

### 核心流程

```
用户上传照片 (1-20张)
    ↓
[步骤1] 图像预处理
    ├─ 人脸检测 (InsightFace)
    ├─ 中心裁切 (人像占35-65%)
    ├─ 分辨率统一 (1024x1024)
    └─ 去背景 (rembg)
    ↓
[步骤2] 生成姿态骨架
    └─ 生成6种OpenPose骨架图
        ├─ neutral (中性 + 站立)
        ├─ greeting (微笑 + 挥手)
        ├─ introduce (中性 + 展示)
        ├─ reminder (严肃 + 摇头)
        ├─ encouragement (微笑 + 点头)
        └─ uncertain (思考 + 耸肩)
    ↓
[步骤3] LoRA训练 (可选)
    └─ 基于用户照片训练LoRA权重
    └─ 捕捉用户独特的面部特征和风格
    ↓
[步骤4] 生成动作帧
    └─ ComfyUI: SD1.5 + ControlNet Pose + LoRA
    └─ 根据骨架姿态生成6张数字人图像
    ↓
[步骤5] 后处理
    ├─ 去背景 (透明层版本)
    └─ 生成预览视频 (ffmpeg + 帧插值)
```

## 模块结构

```
backend/avatar_generation/
├── __init__.py              # 模块导出
├── preprocess.py            # 图像预处理
├── pose_generator.py        # 姿态骨架生成
├── train_avatar.py          # LoRA训练
├── comfyui_workflow.py      # ComfyUI工作流集成
├── frame_interpolation.py   # 帧插值和视频合成
└── pipeline.py              # 完整流水线脚本
```

## 5种固定动作配置

根据用户提供的表格，系统生成以下5种动作（加上1个neutral基础姿态）：

| Action | Intent | Tone | Facial Expression | Gesture |
|--------|--------|------|-------------------|---------|
| **neutral** | - | Neutral | Neutral | Stand |
| **greeting** | Greeting | Cheerful | Smile | Wave |
| **introduce** | Introduce | Informative | Neutral | Present |
| **reminder** | Reminder | Serious | Serious | Shake Head |
| **encouragement** | Encouragement | Encouraging | Smile | Nod |
| **uncertain** | Uncertain | Neutral | Think | Shrug |

> **注意**: 这5种动作配置是固定的，不要修改！

## 使用方法

### 方法1: 通过API使用

```bash
# 启动后端服务
cd AOVA/backend
python main.py

# 调用API创建数字人
curl -X POST "http://localhost:8000/api/avatars" \
  -F "name=My Avatar" \
  -F "images=@photo1.jpg" \
  -F "images=@photo2.jpg" \
  -F "images=@photo3.jpg"

# 查询状态
curl "http://localhost:8000/api/avatars/{avatar_id}"
```

### 方法2: 直接使用流水线脚本

```bash
cd AOVA/backend/avatar_generation

# 基础使用（跳过ComfyUI，用于测试）
python pipeline.py \
  --input_dir /path/to/user_photos \
  --name my_avatar \
  --skip_comfyui

# 完整流程（需要ComfyUI服务器）
python pipeline.py \
  --input_dir /path/to/user_photos \
  --name my_avatar \
  --comfyui_server 127.0.0.1:8188

# 使用LoRA
python pipeline.py \
  --input_dir /path/to/user_photos \
  --name my_avatar \
  --lora /path/to/lora.safetensors
```

### 方法3: 在代码中使用

```python
from avatar_generation.pipeline import AvatarCreationPipeline

# 创建流水线
pipeline = AvatarCreationPipeline(
    output_base_dir='./avatars_output',
    comfyui_server='127.0.0.1:8188'
)

# 运行
results = pipeline.run(
    input_images=['photo1.jpg', 'photo2.jpg'],
    avatar_name='my_avatar',
    lora_path=None,
    skip_comfyui=False
)

print(f"输出目录: {results['avatar_dir']}")
```

## 输出结构

```
avatars_output/
└── my_avatar/
    ├── 01_processed/              # 预处理后的图像
    │   ├── processed_000.png
    │   ├── processed_000_nobg.png
    │   └── ...
    ├── 02_poses/                  # 姿态骨架图
    │   ├── pose_neutral.png
    │   ├── pose_neutral.json
    │   ├── pose_greeting.png
    │   ├── pose_greeting.json
    │   └── ...
    ├── 03_action_frames/          # 生成的动作帧（有背景）
    │   ├── neutral.png
    │   ├── greeting.png
    │   ├── introduce.png
    │   ├── reminder.png
    │   ├── encouragement.png
    │   └── uncertain.png
    ├── 04_action_frames_nobg/     # 去背景的动作帧（透明层）
    │   ├── neutral.png
    │   ├── greeting.png
    │   └── ...
    ├── 05_preview.mp4             # 预览视频
    └── metadata.json              # 元数据
```

## 环境配置

### 必需依赖

```bash
# Python包
pip install -r requirements.txt

# InsightFace模型
# 首次运行会自动下载，或手动下载到 ~/.insightface/models/

# rembg模型
# 首次运行会自动下载背景去除模型
```

### ComfyUI配置

1. **安装ComfyUI**
```bash
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
pip install -r requirements.txt
```

2. **下载必需模型**

放置到 `ComfyUI/models/` 对应目录：

- **Stable Diffusion 1.5**: `checkpoints/v1-5-pruned.safetensors`
  - 下载: https://huggingface.co/runwayml/stable-diffusion-v1-5

- **ControlNet OpenPose**: `controlnet/control_v11p_sd15_openpose.pth`
  - 下载: https://huggingface.co/lllyasviel/ControlNet-v1-1

3. **启动ComfyUI服务器**
```bash
python main.py --listen 0.0.0.0 --port 8188
```

4. **配置环境变量**
```bash
# 在 backend/.env 中配置
COMFYUI_SERVER=127.0.0.1:8188
BASE_MODEL_NAME=v1-5-pruned.safetensors
CONTROLNET_MODEL_NAME=control_v11p_sd15_openpose.pth
```

## 性能优化

### GPU加速

- **InsightFace**: 自动使用CUDA（如果可用）
- **ComfyUI**: 在ComfyUI中配置 `--cuda`
- **rembg**: 自动使用GPU加速（如果安装了onnxruntime-gpu）

### 内存优化

```python
# 在preprocess.py中调整批处理大小
preprocessor = ImagePreprocessor(target_size=1024)

# 在comfyui_workflow.py中降低分辨率或步数
action_frames = avatar_generator.generate_all_action_frames(
    width=768,      # 降低分辨率
    height=768,
    steps=20,       # 减少采样步数
    cfg_scale=7.5
)
```

## 故障排查

### 1. 人脸检测失败

**问题**: "No face detected"

**解决方案**:
- 确保照片包含清晰的正面人脸
- 避免侧脸、遮挡、模糊的照片
- 确保照片光线充足

### 2. ComfyUI连接失败

**问题**: "ComfyUI generation failed: Connection refused"

**解决方案**:
- 确保ComfyUI服务器已启动
- 检查端口是否正确（默认8188）
- 使用 `--skip_comfyui` 跳过ComfyUI（测试模式）

### 3. 内存不足

**问题**: "CUDA out of memory"

**解决方案**:
- 降低图像分辨率（512或768）
- 减少采样步数（20-25步）
- 一次处理较少的图片
- 使用CPU模式（较慢）

### 4. 去背景效果不佳

**问题**: 背景去除不完整或有残留

**解决方案**:
- 使用更高质量的rembg模型
- 考虑使用RobustVideoMatting（更准确但更慢）
- 在Photoshop中手动精修

## 进阶使用

### 自定义姿态

如果需要修改或添加姿态，编辑 `pose_generator.py`:

```python
def generate_custom_pose(self) -> np.ndarray:
    """生成自定义姿态"""
    pose = self.base_pose.copy()
    
    # 修改关键点位置
    pose[4] = [x, y, confidence]  # RWrist
    
    return pose
```

### 自定义提示词

在 `comfyui_workflow.py` 中修改提示词策略:

```python
actions = {
    'greeting': {
        'prompt_suffix': 'your custom prompt',
        'negative_suffix': 'your negative prompt'
    }
}
```

### 使用自己的LoRA

```bash
# 训练LoRA
python train_avatar.py \
  --avatar_id my_avatar \
  --images_dir ./processed \
  --output_dir ./lora_output \
  --steps 1000

# 使用LoRA生成
python pipeline.py \
  --input_dir ./photos \
  --name my_avatar \
  --lora ./lora_output/final.safetensors
```

## API参考

### ImagePreprocessor

```python
preprocessor = ImagePreprocessor(
    target_size=1024,                    # 目标分辨率
    face_ratio_range=(0.35, 0.65),      # 人脸占比范围
    detect_model='buffalo_l'             # InsightFace模型
)

results = preprocessor.process_images(
    image_paths=['photo1.jpg', 'photo2.jpg'],
    output_dir='./output',
    remove_bg=True
)
```

### PoseGenerator

```python
generator = PoseGenerator(
    img_width=1024,
    img_height=1024
)

poses = generator.generate_all_poses()
generator.save_all_poses('./poses', save_json=True, save_image=True)
```

### AvatarGenerator

```python
from avatar_generation.comfyui_workflow import ComfyUIClient, AvatarGenerator

client = ComfyUIClient(server_address='127.0.0.1:8188')
generator = AvatarGenerator(comfyui_client=client)

action_frames = generator.generate_all_action_frames(
    pose_dir='./poses',
    output_dir='./action_frames',
    base_prompt='professional portrait',
    lora_path=None,
    width=1024,
    height=1024,
    steps=30,
    cfg_scale=7.5
)
```

## 后续开发

- [ ] 支持更多姿态类型
- [ ] 实时姿态估计（用户自定义姿态）
- [ ] 更快的LoRA训练（使用Lightning）
- [ ] 视频输入支持
- [ ] 3D头像生成
- [ ] 表情迁移

## 参考资源

- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
- [ControlNet](https://github.com/lllyasviel/ControlNet)
- [InsightFace](https://github.com/deepinsight/insightface)
- [rembg](https://github.com/danielgatis/rembg)
- [Stable Diffusion](https://github.com/Stability-AI/stablediffusion)

