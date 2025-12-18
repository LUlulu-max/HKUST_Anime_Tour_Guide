# AOVA 技术架构设计

## 系统架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                         Frontend Layer                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │ Web UI       │  │ Upload       │  │ Chat         │         │
│  │ (React)      │  │ Interface    │  │ Interface    │         │
│  └──────────────┘  └──────────────┘  └──────────────┘         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                         API Gateway                             │
│                    (FastAPI / GraphQL)                          │
└─────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Module 1   │    │   Module 2   │    │   Module 3   │
│   Avatar     │    │   Pose       │    │   AI         │
│   Generation │    │   Control    │    │   Interaction│
└──────────────┘    └──────────────┘    └──────────────┘
        │                     │                     │
        ▼                     ▼                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                         Module 4                                │
│                    Video Synthesis                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │   TTS    │  │  Face    │  │ Gesture  │  │  Video   │       │
│  │ Engine   │  │Animation │  │Generator │  │Compositor│       │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Storage & Cache Layer                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │ PostgreSQL   │  │   MongoDB    │  │    Redis     │         │
│  │ (Meta Data)  │  │  (Assets)    │  │   (Cache)    │         │
│  └──────────────┘  └──────────────┘  └──────────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

## 模块详细设计

### Module 1: Avatar Generation (数字人生成)

#### 功能流程
1. **图片上传与预处理**
   - 接收1-20张参考图片
   - 人脸检测与对齐
   - 图片质量评估与筛选
   - 数据增强（Data Augmentation）

2. **LoRA训练**
   - 基于Stable Diffusion 1.5/XL
   - 使用Dreambooth/LoRA技术
   - 训练步数：800-1500 steps
   - 学习率：1e-4 to 5e-5

3. **基础形象生成**
   - Prompt工程：生成中性表情的正面照
   - 生成多个候选形象
   - 用户选择最佳形象
   - 固定seed保证一致性

#### 技术实现
```python
# 核心技术栈
- Stable Diffusion WebUI/ComfyUI
- LoRA Training: kohya-ss/sd-scripts
- Face Detection: InsightFace
- Image Processing: OpenCV, PIL
```

#### 输出资产
- `avatar_base.png`: 基础中性表情正面照（512x768或1024x1536）
- `avatar_lora.safetensors`: 训练好的LoRA权重
- `avatar_metadata.json`: 生成参数和配置

---

### Module 2: Pose Control (姿态控制)

#### 功能流程
1. **Pose库构建**
   - 预定义常见导游手势（指向、欢迎、讲解等）
   - 使用OpenPose/DWPose提取骨架
   - 建立Pose模板库

2. **ComfyUI工作流**
   - 加载LoRA和基础模型
   - 输入Pose骨架图
   - ControlNet-Pose控制生成
   - Batch生成多个动作帧

3. **动作序列生成**
   - 根据Control JSON中的gesture参数
   - 选择对应的Pose模板
   - 生成关键帧（keyframes）
   - 应用帧插值生成中间帧

#### 技术实现
```python
# Pose预定义示例
POSE_LIBRARY = {
    "welcome": "poses/welcome.json",
    "pointing_left": "poses/point_left.json",
    "pointing_right": "poses/point_right.json",
    "explaining": "poses/explain.json",
    "waving": "poses/wave.json",
    "neutral": "poses/neutral.json"
}

# ControlNet配置
- ControlNet Model: control_v11p_sd15_openpose
- Guidance Scale: 7-9
- Control Weight: 0.8-1.0
```

#### 输出资产
- `gesture_frames/`: 各种手势的关键帧图片序列
- `pose_templates/`: Pose骨架JSON文件
- `workflow_pose.json`: ComfyUI工作流配置

---

### Module 3: AI Interaction (智能交互)

#### 功能流程
1. **多模态输入处理**
   - 文字：直接接收
   - 语音：ASR转文字（Whisper）
   - 图像：场景识别（VLM）

2. **场景理解（VLM）**
   - 使用GPT-4V/Claude/Qwen-VL
   - 识别校园建筑、景点、标识
   - 提取关键信息（建筑名称、位置等）

3. **内容生成（LLM）**
   - 知识库：HKUST校园信息、历史、特色
   - RAG检索增强生成
   - 生成导游风格的专业讲解
   - 输出结构化的Control JSON

4. **Control JSON格式**
```json
{
  "text": "欢迎来到香港科技大学！我们现在所在的位置是...",
  "prosody": {
    "speed": 1.0,
    "pitch": 1.1,
    "emotion": "enthusiastic"
  },
  "expressions": [
    {
      "timestamp": 0.0,
      "type": "smile",
      "intensity": 0.8
    },
    {
      "timestamp": 3.5,
      "type": "neutral",
      "intensity": 0.5
    }
  ],
  "gestures": [
    {
      "timestamp": 1.0,
      "action": "welcome",
      "duration": 2.0
    },
    {
      "timestamp": 5.0,
      "action": "pointing_right",
      "duration": 1.5
    }
  ]
}
```

#### 技术实现
```python
# VLM选择
- GPT-4V (OpenAI API)
- Claude 3 Opus (Anthropic API)
- Qwen-VL (本地部署)

# LLM选择
- GPT-4 (质量最高)
- Claude 3 (上下文长)
- LLaMA-3-70B (本地部署)

# 知识库
- Vector Database: Pinecone/Chroma
- Embeddings: OpenAI text-embedding-3
- RAG Framework: LangChain
```

#### HKUST知识库构建
- 校园地图与建筑信息
- 学术成就与历史
- 著名校友与教授
- 特色项目与设施
- 常见问题FAQ

---

### Module 4: Video Synthesis (视频生成)

#### 功能流程

##### 4.1 TTS（文字转语音）
```python
# TTS方案选择
方案A：Coqui TTS (开源，可控性强)
方案B：Edge TTS (免费，质量好)
方案C：ElevenLabs (商业，效果最佳)
```

- 输入：Control JSON中的text和prosody
- 输出：音频文件（WAV，44.1kHz）
- Prosody控制：语速、音调、情感

##### 4.2 面部动画（Audio-Driven）
```python
# 音频驱动方案
方案A：SadTalker (稳定，质量中上)
- 输入：avatar_base.png + audio.wav
- 输出：面部视频（包含嘴型和表情）

方案B：EMO (效果最佳，但计算量大)
- 更自然的表情和头部运动
- 需要GPU资源较多

方案C：Wav2Lip (仅嘴型同步)
- 速度快，但表情单一
```

##### 4.3 手势动画生成
1. 解析Control JSON中的gestures数组
2. 从pose_library加载对应的关键帧
3. 使用RIFE进行帧插值
4. 生成流畅的手势视频片段

```python
# 帧插值技术
- RIFE (Real-Time Intermediate Flow Estimation)
- 从关键帧生成中间帧
- 目标帧率：30fps
```

##### 4.4 视频合成
```python
# 合成策略
1. 面部视频作为base layer
2. 手势视频作为overlay layer
3. 使用alpha通道进行融合
4. 添加背景（校园场景或虚拟背景）
```

#### FFmpeg处理流程
```bash
# 1. 提取音频时长
ffmpeg -i audio.wav -f null -

# 2. 面部视频生成（由SadTalker/EMO输出）
# output: face_video.mp4

# 3. 手势关键帧序列
# keyframes: gesture_0000.png, gesture_0001.png, ...

# 4. RIFE帧插值
python inference_video.py --img keyframes/ --output gesture_smooth/

# 5. 视频合成
ffmpeg -i face_video.mp4 -i gesture_smooth.mp4 -i background.jpg \
  -filter_complex "[0:v][1:v]overlay=x=(W-w)/2:y=H-h[fg];[2:v][fg]overlay" \
  -c:v libx264 -preset medium -crf 23 output_final.mp4
```

---

## 数据流图

```
User Input (Image/Text/Voice)
        │
        ▼
    ┌───────────┐
    │   VLM     │ ──→ Scene Recognition
    └───────────┘
        │
        ▼
    ┌───────────┐
    │   LLM     │ ──→ Content Generation
    └───────────┘          │
        │                  │
        ▼                  ▼
    Response Text    Control JSON
        │                  │
        ▼                  │
    ┌───────────┐         │
    │   TTS     │         │
    └───────────┘         │
        │                  │
        ▼                  ▼
    Audio.wav      Gesture/Expression
        │              Parameters
        │                  │
        ▼                  ▼
    ┌───────────┐    ┌───────────┐
    │ SadTalker │    │  Pose     │
    │    EMO    │    │ Generator │
    └───────────┘    └───────────┘
        │                  │
        ▼                  ▼
    Face Video      Gesture Video
        │                  │
        └────────┬─────────┘
                 ▼
          ┌──────────────┐
          │    FFmpeg    │
          │  Compositor  │
          └──────────────┘
                 │
                 ▼
          Final Video Output
```

## 性能优化策略

### 1. 缓存机制
- Redis缓存常见问题的回答
- 预生成常用场景的视频片段
- CDN加速静态资源分发

### 2. 异步处理
- Celery任务队列处理长时间任务
- WebSocket实时推送进度
- 分段生成，提前返回部分结果

### 3. 模型优化
- 模型量化（INT8/FP16）
- TensorRT加速推理
- 批处理提高吞吐量

### 4. 分布式部署
- GPU服务器集群
- 负载均衡
- 任务队列分发

## 安全性考虑

1. **输入验证**
   - 图片格式和大小限制
   - 文本内容过滤
   - 防止恶意Prompt注入

2. **访问控制**
   - API Rate Limiting
   - 用户认证与授权
   - 资源配额管理

3. **数据隐私**
   - 用户上传图片加密存储
   - 定期清理临时文件
   - 遵守GDPR等隐私法规

## 扩展性设计

1. **多语言支持**
   - 中文、英文、粤语
   - TTS多语言模型
   - 翻译模块集成

2. **多场景适配**
   - 不同学校或景点
   - 更换知识库即可
   - 保持系统架构一致

3. **个性化定制**
   - 用户偏好学习
   - 讲解风格调整
   - 互动模式选择








