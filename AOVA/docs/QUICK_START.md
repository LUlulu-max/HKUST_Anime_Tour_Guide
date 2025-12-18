# AOVA 快速开始指南

> 香港科技大学数字人导游系统 - 轻量化实现方案

## 📋 项目概览

AOVA是一个基于AI的个性化数字人导游系统，专为香港科技大学校园导览设计。系统采用轻量化架构，单卡RTX 3090即可完成开发和部署。

### 核心特性

- ✨ **定制化Avatar**: 用户上传1-20张照片，生成专属数字人
- 🎭 **固定行为映射**: 5种意图对应固定的语气、表情、手势
- 🤖 **EMO驱动面部**: 自然的lip-sync和面部表情
- 💡 **轻量化设计**: 优化GPU使用，降低成本
- 🎓 **HKUST知识库**: 智能回答校园相关问题

## 🏗️ 系统架构

```
用户上传照片 → SD+LoRA训练 → 生成Avatar
      ↓
用户提问 → VLM识别场景 → LLM生成讲解 + Control JSON
      ↓
Control JSON → TTS音频 → EMO面部动画 → 手势叠加 → 最终视频
```

### 技术栈

| 模块 | 技术 | 说明 |
|------|------|------|
| **Avatar生成** | Stable Diffusion 1.5 + LoRA | 轻量，24GB显存可训练 |
| **姿态控制** | ControlNet Pose | 仅生成3个额外手势 |
| **VLM** | GPT-4o-mini API | 图像识别 |
| **LLM** | GPT-4o-mini API | 内容生成 |
| **TTS** | Edge TTS | 免费，高质量 |
| **面部动画** | EMO | lip-sync + 表情 + 点头/摇头 |
| **视频合成** | FFmpeg | 高效合成 |
| **后端** | FastAPI + Celery | 异步任务处理 |
| **前端** | Next.js + React | 现代化UI |

## 🚀 快速开始

### 前置要求

- **硬件**: NVIDIA GPU (至少10GB显存，推荐RTX 3090/4090)
- **系统**: Ubuntu 22.04 / Windows 11 + WSL2
- **软件**: Python 3.10+, Node.js 18+, Docker (可选)

### Step 1: 克隆项目

```bash
git clone https://github.com/your-org/aova.git
cd aova
```

### Step 2: 环境配置

```bash
# 创建Python虚拟环境
conda create -n aova python=3.10
conda activate aova

# 安装PyTorch (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装后端依赖
cd backend
pip install -r requirements.txt

# 安装前端依赖
cd ../frontend
npm install
```

### Step 3: 配置API Keys

创建 `.env` 文件：

```env
# OpenAI API
OPENAI_API_KEY=sk-your-openai-key

# 数据库
DATABASE_URL=postgresql://user:pass@localhost:5432/aova_db
REDIS_URL=redis://localhost:6379/0

# JWT密钥
SECRET_KEY=your-secret-key-change-in-production
```

### Step 4: 下载模型

```bash
# Stable Diffusion 1.5
cd models
wget https://huggingface.co/runwayml/stable-diffusion-v1-5/resolve/main/v1-5-pruned.safetensors

# ControlNet OpenPose
wget https://huggingface.co/lllyasviel/control_v11p_sd15_openpose/resolve/main/diffusion_pytorch_model.safetensors

# EMO模型
git clone https://github.com/HumanAIGC/EMO.git
cd EMO
bash download_models.sh
```

### Step 5: 构建知识库

```bash
cd scripts
python build_hkust_knowledge.py
```

这将创建包含HKUST核心信息的知识库。

### Step 6: 启动服务

```bash
# 启动PostgreSQL和Redis (使用Docker)
docker-compose up -d postgres redis

# 启动后端API
cd backend
uvicorn api.main:app --reload --port 8000

# 启动Celery Worker (新终端)
celery -A tasks.celery_app worker --loglevel=info

# 启动前端 (新终端)
cd frontend
npm run dev
```

访问: http://localhost:3000

## 📝 使用流程

### 1. 创建Avatar (首次使用)

1. 注册/登录账号
2. 进入"创建Avatar"页面
3. 上传1-20张参考照片（建议10张以上）
4. 输入Avatar名称，点击"开始训练"
5. 等待15-30分钟，训练完成后即可使用

### 2. 与导游对话

1. 选择已训练好的Avatar
2. 输入文字问题或上传校园场景图片
3. 系统识别场景，生成导游讲解
4. 点击"生成视频"按钮
5. 等待1-2分钟，下载导游讲解视频

### 3. 查看视频历史

在"我的视频"页面可查看和管理所有生成的视频。

## 🎯 Intent映射表

系统使用固定的意图映射，确保行为一致性：

| Intent | Tone | Facial | Gesture | 适用场景 |
|--------|------|--------|---------|----------|
| **Greeting** | Cheerful | Smile | Wave | 欢迎、打招呼 |
| **Introduce** | Informative | Neutral | Present | 介绍建筑、讲解历史 |
| **Reminder** | Serious | Serious | Shake Head | 提醒注意事项 |
| **Encouragement** | Encouraging | Smile | Nod | 鼓励、肯定 |
| **Uncertain** | Neutral | Think | Shrug | 不确定、需查询 |

## 🛠️ 开发指南

### 项目结构

```
AOVA/
├── backend/              # 后端服务
│   ├── api/             # FastAPI路由
│   ├── avatar_generation/  # Avatar生成
│   ├── ai_interaction/  # AI交互
│   ├── video_synthesis/ # 视频合成
│   └── tasks/           # Celery任务
├── frontend/            # 前端应用
│   ├── app/            # Next.js页面
│   ├── components/     # React组件
│   └── lib/            # 工具函数
├── docs/               # 文档
│   ├── ARCHITECTURE.md           # 架构设计
│   ├── IMPLEMENTATION_GUIDE.md   # 实现指南
│   ├── OPTIMIZED_IMPLEMENTATION.md  # 优化方案
│   ├── VIDEO_SYNTHESIS_GUIDE.md  # 视频合成详解
│   ├── BACKEND_API_GUIDE.md      # API开发
│   ├── FRONTEND_GUIDE.md         # 前端开发
│   └── DEPLOYMENT_GUIDE.md       # 部署指南
├── models/             # AI模型文件
├── scripts/            # 工具脚本
└── poses/              # Pose模板
```

### 关键文档

1. **架构设计**: `docs/ARCHITECTURE.md` - 系统整体架构
2. **优化实现**: `docs/OPTIMIZED_IMPLEMENTATION.md` - 轻量化方案（⭐推荐）
3. **视频合成**: `docs/VIDEO_SYNTHESIS_GUIDE.md` - 视频生成详解
4. **后端开发**: `docs/BACKEND_API_GUIDE.md` - API接口设计
5. **前端开发**: `docs/FRONTEND_GUIDE.md` - UI组件开发
6. **部署运维**: `docs/DEPLOYMENT_GUIDE.md` - 生产环境部署

## ⚡ 性能优化

### GPU内存优化

- 使用 **SD 1.5** 而不是SDXL（节省50%显存）
- 启用 **xformers** 内存高效注意力
- 使用 **float16** 半精度推理
- **VAE slicing** 减少显存占用

### 推理速度优化

- **预生成手势库**（仅需生成3个）
- **缓存常见问题**的回答
- **异步任务处理**（Celery）
- **批处理**多个请求

### 成本优化

- **LLM使用API**而不是本地部署（gpt-4o-mini $0.15/1M tokens）
- **Edge TTS免费**无限使用
- **预生成内容**减少实时计算

## 🐛 故障排查

### 常见问题

#### 1. CUDA Out of Memory

```bash
# 减小batch size
# 或使用模型量化
pip install bitsandbytes
```

#### 2. LoRA训练失败

```bash
# 检查图片质量
# 确保至少5张以上清晰照片
# 降低训练步数: --max_train_steps=500
```

#### 3. EMO生成视频失败

```bash
# 检查音频格式（需要WAV或MP3）
# 确保Avatar图片为正面中性表情
# 降低分辨率: --resolution=512
```

#### 4. API调用超时

```bash
# 增加timeout设置
# 检查API key是否有效
# 使用国内代理（如需要）
```

## 📊 性能指标

| 操作 | 时间 | GPU显存 |
|------|------|---------|
| Avatar训练 | 15-30分钟 | 18GB |
| 手势生成（3个） | 5分钟 | 8GB |
| 单次对话 | 5-10秒 | 2GB |
| 视频生成 | 1-2分钟 | 12GB |

## 🔒 安全建议

1. **更换默认密钥**: 修改`.env`中的`SECRET_KEY`
2. **API速率限制**: 防止滥用
3. **输入验证**: 防止恶意Prompt注入
4. **HTTPS部署**: 生产环境必须启用SSL
5. **定期备份**: 数据库和用户上传文件

## 🤝 贡献指南

欢迎贡献！请遵循以下步骤：

1. Fork项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

## 📄 许可证

MIT License - 详见 `LICENSE` 文件

## 🙏 致谢

- [Stable Diffusion](https://github.com/Stability-AI/stablediffusion)
- [EMO](https://github.com/HumanAIGC/EMO)
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Next.js](https://nextjs.org/)

## 📞 联系方式

- 项目主页: https://github.com/your-org/aova
- 问题反馈: https://github.com/your-org/aova/issues
- 邮箱: your-email@example.com

---

**开始创建你的AI导游吧！🚀**







