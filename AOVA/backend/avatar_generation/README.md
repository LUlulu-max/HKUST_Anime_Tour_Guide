# AOVA - AI Tour Guide System

**AOVA (AI-Optimized Virtual Avatar)** 是一个基于AI的数字导游系统，专为香港科技大学（HKUST）设计。该系统能够从用户上传的图片生成个性化的动漫风格数字导游，并通过LLM、RAG、TTS和唇形同步技术实现自然的人机交互。

## 📋 项目概述

AOVA系统实现了从图片到交互式数字导游的完整流程，主要包括以下核心模块：

### 1. **Avatar Generation（数字人生成）**
- **图像预处理**：使用YOLOv8n-pose检测人体关键点，提取身体比例
- **姿态生成**：基于检测到的身体比例生成6种动漫风格骨架姿态
- **动作帧生成**：使用Stable Diffusion XL + IP-Adapter + T2I-Adapter生成角色动作帧
- **动作视频生成**：通过帧插值生成平滑的动作视频库

### 2. **Video Synthesis（视频合成）**
- **LLM + RAG**：使用Qwen 2.5 3B模型结合RAG知识库生成上下文相关的回复
- **TTS（文本转语音）**：使用XTTS v2生成自然的中文语音
- **唇形同步**：使用Wav2Lip实现精确的唇形同步
- **视频拼接**：根据音频时长智能拼接动作视频，实现音画同步

### 3. **Frontend Interface（前端界面）**
- **图片上传**：支持PNG、JPG格式，包含身体完整性检测
- **实时交互**：基于Next.js的现代化Web界面
- **视频播放**：流畅的视频播放和状态管理

## 🏗️ 技术架构

```
┌─────────────────────────────────────────────────────────┐
│                    Frontend (Next.js)                   │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │ Upload Image │  │ Chat Interface│  │ Video Player │ │
│  └──────────────┘  └──────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│              Backend API (FastAPI)                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │
│  │ Avatar API   │  │ Chat API     │  │ Video API    │ │
│  └──────────────┘  └──────────────┘  └──────────────┘ │
└─────────────────────────────────────────────────────────┘
        │                    │                    │
        ▼                    ▼                    ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ Avatar       │  │ LLM + RAG    │  │ Video        │
│ Generation   │  │ (Qwen 2.5)   │  │ Synthesis    │
│              │  │              │  │ (TTS+Wav2Lip)│
└──────────────┘  └──────────────┘  └──────────────┘
```

## 🔑 核心技术

### 模型与工具
- **YOLOv8n-pose**: 人体姿态检测和关键点提取
- **Stable Diffusion XL (Animagine XL 3.1)**: 动漫风格图像生成
- **IP-Adapter Plus SDXL**: 角色身份一致性保持
- **T2I-Adapter**: 姿态精确控制
- **Control-LoRA**: 额外的姿态约束
- **Qwen 2.5 3B**: 大语言模型，用于意图识别和文本生成
- **XTTS v2**: 多语言文本转语音
- **Wav2Lip**: 唇形同步

### 工作流程
1. **图片上传** → 身体完整性检测（YOLO）
2. **图像预处理** → 去背景、尺寸调整
3. **姿态生成** → 生成6种骨架姿态（neutral, wave, present, shake_head, nod, shrug）
4. **动作帧生成** → ComfyUI工作流生成动作帧
5. **动作视频生成** → 帧插值生成动作视频库
6. **用户提问** → LLM + RAG生成回复
7. **TTS生成** → 文本转语音
8. **视频合成** → 动作视频拼接 + Wav2Lip唇形同步
9. **最终输出** → 交互式视频

## 📁 输出结果说明：`onetest` 文件夹

`onetest` 文件夹包含了完整的数字导游生成结果，展示了从输入图片到最终视频的完整流程。以下是每个子文件夹的详细说明：

### 📂 `01_processed/`
**内容**：预处理后的原始图片
- `processed_000.png`: 经过尺寸调整、中心裁切后的图片（1024×1024）
- **用途**：作为后续生成的基础参考图像

### 📂 `01_processed_nobg/`
**内容**：去背景后的参考图像
- `reference_nobg.png`: 使用rembg去除背景后的角色图像
- **用途**：用于IP-Adapter保持角色身份一致性

### 📂 `02_poses/`
**内容**：生成的6种骨架姿态图
- `neutral_pose.png`: 中性姿态（站立，双臂下垂）
- `wave_pose.png`: 挥手姿态（右臂举起挥手）
- `present_pose.png`: 展示姿态（右臂向前伸展）
- `shake_head_pose.png`: 摇头姿态（双臂交叉，头部倾斜）
- `nod_pose.png`: 点头姿态（头部向前倾斜）
- `shrug_pose.png`: 耸肩姿态（双臂抬起，肩膀抬高）
- **格式**：PNG图像，绿色线条表示肢体，红色点表示关节
- **用途**：作为T2I-Adapter的输入，控制生成动作的精确姿态

### 📂 `03_action_frames/`
**内容**：生成的6种动作帧（最终角色图像）
- `neutral.png`: 中性动作帧
- `wave.png`: 挥手动作帧
- `present.png`: 展示动作帧
- `shake_head.png`: 摇头动作帧
- `nod.png`: 点头动作帧
- `shrug.png`: 耸肩动作帧
- **格式**：PNG图像，1024×1024分辨率
- **生成方法**：Stable Diffusion XL + IP-Adapter + T2I-Adapter
- **用途**：作为动作视频生成的关键帧

### 📂 `action_videos/`
**内容**：基于骨架姿态生成的动作视频（仅包含姿态动画）
- **子文件夹**：
  - `neutral_keyframes/`: 中性姿态的关键帧序列
  - `wave_keyframes/`: 挥手姿态的关键帧序列
  - `present_keyframes/`: 展示姿态的关键帧序列
  - `shake_head_keyframes/`: 摇头姿态的关键帧序列
  - `nod_keyframes/`: 点头姿态的关键帧序列
  - `shrug_keyframes/`: 耸肩姿态的关键帧序列
- **视频文件**：
  - `neutral_video.mp4`, `wave_video.mp4`, `present_video.mp4`, `shake_head_video.mp4`, `nod_video.mp4`, `shrug_video.mp4`
  - `neutral.mp4`, `wave.mp4`, `present.mp4`, `shake_head.mp4`, `nod.mp4`, `shrug.mp4`
- **格式**：MP4视频，3秒，8fps，1024×1024分辨率
- **用途**：骨架姿态的动画序列，用于后续映射到角色动作

### 📂 `animatediff_videos/`
**内容**：使用AnimateDiff生成的初始版本动作视频
- `neutral_character.mp4`: 中性动作视频
- `wave_character.mp4`: 挥手动作视频
- `present_character.mp4`: 展示动作视频
- `shake_head_character.mp4`: 摇头动作视频
- `nod_character.mp4`: 点头动作视频
- `shrug_character.mp4`: 耸肩动作视频
- **格式**：MP4视频，3秒，8fps，1024×1024分辨率
- **特点**：角色清晰，但动作过渡较生硬（AnimateDiff与SDXL架构不完全兼容）
- **用途**：动作视频的初始版本

### 📂 `character_videos/`
**内容**：从骨架视频映射到角色动作的视频（中间版本）
- `wave_character.mp4`, `present_character.mp4`, `shake_head_character.mp4`, `nod_character.mp4`, `shrug_character.mp4`
- **子文件夹**：
  - `temp_pose_to_character_*`: 临时处理文件夹，包含骨架帧和角色帧的映射结果
- **格式**：MP4视频，3秒，8fps，1024×1024分辨率
- **用途**：通过将骨架视频帧映射到对应的动作帧生成的中间版本

### 📂 `character_videos_from_action/`
**内容**：**最终使用的动作视频库**（从动作视频映射到角色）
- `neutral_character.mp4`: 中性动作视频（最终版本）
- `wave_character.mp4`: 挥手动作视频（最终版本）
- `present_character.mp4`: 展示动作视频（最终版本）
- `shake_head_character.mp4`: 摇头动作视频（最终版本）
- `nod_character.mp4`: 点头动作视频（最终版本）
- `shrug_character.mp4`: 耸肩动作视频（最终版本）
- **子文件夹**：
  - `temp_action_to_character_*`: 临时处理文件夹，包含动作帧到角色帧的映射结果
- **格式**：MP4视频，3秒，8fps，1024×1024分辨率
- **特点**：动作平滑，角色清晰，边缘柔和（改进版本）
- **用途**：**这是系统最终使用的动作视频库，用于视频合成阶段**

### 📂 `character_videos_from_action_frames/`
**内容**：从动作帧直接生成的视频（备选方案）
- `neutral_character.mp4`, `wave_character.mp4`, `present_character.mp4`, `shake_head_character.mp4`, `nod_character.mp4`, `shrug_character.mp4`
- **子文件夹**：
  - `temp_action_frame_to_video/`: 临时处理文件夹
- **格式**：MP4视频，3秒，8fps，1024×1024分辨率
- **用途**：备选的视频生成方案

### 📂 `character_videos_from_frames/`
**内容**：从帧序列生成的视频（备选方案）
- **格式**：MP4视频
- **用途**：备选的视频生成方案

### 📂 `video_synthesis_out/`
**内容**：**最终生成的交互式视频**（包含语音和唇形同步）
- **测试视频**：
  - `test_greeting.mp4`: 问候场景测试视频
  - `test_introduce.mp4`: 介绍场景测试视频
  - `test_reminder.mp4`: 提醒场景测试视频
  - `test_encouragement.mp4`: 鼓励场景测试视频
  - `test_uncertain.mp4`: 不确定场景测试视频
  - `test_xtts.mp4`, `test_coqui.mp4`: TTS测试视频
- **对话视频**（最终演示）：
  - `dialogue_greeting.mp4`: "你好"的完整交互视频
  - `dialogue_library.mp4`: "介绍一下港科的图书馆"的完整交互视频
  - `dialogue_recommendation.mp4`: "你觉得我应该去图书馆哪里看看呢？"的完整交互视频
- **测试脚本输出**：
  - `q1_xtts.mp4`, `q2_xtts.mp4`, `q3_xtts.mp4`: 三个问题的XTTS版本
  - `q1.mp4`, `q2.mp4`, `q3.mp4`: 三个问题的标准版本
- **格式**：MP4视频，包含音频和唇形同步
- **特点**：
  - 语音与动作、唇形完全同步
  - 根据音频时长智能拼接动作视频
  - 支持多意图场景（如案例3包含点头→耸肩的动作序列）
- **用途**：**这是系统最终输出的交互式视频，可直接用于演示**

### 📄 `metadata.json`
**内容**：数字导游生成的元数据
- **包含信息**：
  - `avatar_name`: 数字导游名称
  - `generation_mode`: 生成模式（ipadapter）
  - `input_image`: 输入图片路径
  - `processed_image`: 预处理后的图片路径
  - `action_frames`: 6种动作帧的路径
  - `ratio_info`: 检测到的身体比例信息（关键点坐标、置信度等）
  - `action_configs`: 6种动作的配置信息
  - `directories`: 各目录路径
  - `created_at`: 创建时间
- **用途**：记录完整的生成过程信息，便于追踪和调试

### 📄 `sample.mp3`
**内容**：TTS参考音频样本
- **格式**：MP3音频文件
- **用途**：用于XTTS v2多说话人模型的语音克隆，确保生成的语音风格一致

## 🚀 快速开始

### 环境要求
- Python 3.10+
- CUDA 11.8+ (推荐)
- 8GB+ GPU内存（推荐）
- Node.js 18+ (前端)

### 安装步骤

1. **克隆仓库**
```bash
git clone <repository-url>
cd AOVA
```

2. **安装后端依赖**
```bash
cd backend
pip install -r requirements.txt
```

3. **安装前端依赖**
```bash
cd ../frontend
npm install
```

4. **配置模型**
- 将YOLOv8n-pose模型放在 `backend/` 目录
- 配置ComfyUI工作流（如需要）
- 下载必要的Stable Diffusion模型

5. **启动服务**
```bash
# 启动后端
cd backend
python -m uvicorn main:app --host 0.0.0.0 --port 8000

# 启动前端（新终端）
cd frontend
npm run dev
```

## 📊 项目结构

```
AOVA/
├── backend/
│   ├── api/                    # FastAPI路由
│   ├── avatar_generation/      # 数字人生成模块
│   │   ├── avatars_output/     # 输出目录
│   │   │   └── onetest/        # 示例输出（本README重点说明）
│   │   └── ...
│   ├── video_synthesis/        # 视频合成模块
│   │   ├── knowledge/         # RAG知识库
│   │   └── ...
│   └── main.py                # FastAPI入口
├── frontend/                   # Next.js前端
│   ├── app/                    # 页面组件
│   └── ...
├── docs/                       # 文档
└── scripts/                    # 工具脚本
```

## 📝 使用示例

### 1. 创建数字导游
```bash
# 通过API上传图片
curl -X POST http://localhost:8000/api/v1/avatars \
  -F "image=@path/to/image.png" \
  -F "name=my_avatar"
```

### 2. 与数字导游交互
```bash
# 发送问题
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "text": "你好",
    "avatar_id": "your-avatar-id",
    "generate_video": true
  }'
```

## 🔍 技术细节

### 动作视频生成流程
1. **骨架姿态生成**：基于YOLO检测的身体比例生成OpenPose格式骨架
2. **动作帧生成**：使用SDXL + IP-Adapter + T2I-Adapter生成6种动作帧
3. **骨架视频生成**：对`neutral → action → neutral`进行插值生成骨架视频
4. **动作视频生成**：将骨架视频帧映射到动作帧，生成最终动作视频

### 视频合成流程
1. **意图识别**：LLM分析用户问题，识别意图（greeting, introduce, encouragement等）
2. **动作映射**：将意图映射到对应的动作（wave, present, nod等）
3. **TTS生成**：使用XTTS v2生成语音，支持多说话人克隆
4. **视频拼接**：根据音频时长智能拼接动作视频
5. **唇形同步**：使用Wav2Lip实现精确的唇形同步

## 📚 相关文档

- [架构设计文档](../docs/ARCHITECTURE.md)
- [视频合成指南](../docs/VIDEO_SYNTHESIS_GUIDE.md)
- [快速开始指南](../docs/QUICK_START.md)
- [部署指南](../docs/DEPLOYMENT_GUIDE.md)



**注意**：`onetest` 文件夹包含了完整的生成结果，可以作为参考了解系统的输出格式和内容。所有视频和图片都可以直接查看，用于理解系统的工作流程和效果。
