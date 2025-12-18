# 后端API服务开发指南

## 技术栈

- **框架**: FastAPI
- **异步任务**: Celery + Redis
- **数据库**: PostgreSQL (元数据), MongoDB (资产文件)
- **缓存**: Redis
- **文件存储**: MinIO / AWS S3
- **认证**: JWT

## 项目结构

```
backend/
├── api/
│   ├── __init__.py
│   ├── main.py                 # FastAPI主应用
│   ├── dependencies.py         # 依赖注入
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── avatar.py          # Avatar生成API
│   │   ├── interaction.py     # 交互API
│   │   ├── video.py           # 视频生成API
│   │   └── user.py            # 用户管理API
│   ├── models/
│   │   ├── __init__.py
│   │   ├── database.py        # 数据库模型
│   │   └── schemas.py         # Pydantic schemas
│   └── utils/
│       ├── __init__.py
│       ├── auth.py            # 认证工具
│       └── storage.py         # 文件存储工具
├── avatar_generation/          # Avatar生成模块
├── pose_control/              # 姿态控制模块
├── ai_interaction/            # AI交互模块
├── video_synthesis/           # 视频合成模块
├── tasks/
│   ├── __init__.py
│   ├── celery_app.py          # Celery配置
│   └── video_tasks.py         # 异步任务
└── config.py                  # 配置文件
```

## 核心API实现

### 1. 配置文件

创建 `backend/config.py`:

```python
from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # 应用配置
    APP_NAME: str = "AOVA API"
    VERSION: str = "1.0.0"
    DEBUG: bool = False
    
    # 数据库
    POSTGRES_USER: str = "aova"
    POSTGRES_PASSWORD: str = "password"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "aova_db"
    
    @property
    def DATABASE_URL(self) -> str:
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
    
    # MongoDB
    MONGODB_URL: str = "mongodb://localhost:27017"
    MONGODB_DB: str = "aova_assets"
    
    # Redis
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    
    @property
    def REDIS_URL(self) -> str:
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"
    
    # JWT
    SECRET_KEY: str = "your-secret-key-change-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7  # 7 days
    
    # OpenAI
    OPENAI_API_KEY: Optional[str] = None
    
    # 文件存储
    STORAGE_TYPE: str = "local"  # local, minio, s3
    UPLOAD_DIR: str = "./uploads"
    MAX_UPLOAD_SIZE: int = 20 * 1024 * 1024  # 20MB
    
    # MinIO (如果使用)
    MINIO_ENDPOINT: Optional[str] = None
    MINIO_ACCESS_KEY: Optional[str] = None
    MINIO_SECRET_KEY: Optional[str] = None
    MINIO_BUCKET: str = "aova"
    
    class Config:
        env_file = ".env"

settings = Settings()
```

### 2. 数据库模型

创建 `backend/api/models/database.py`:

```python
from sqlalchemy import Column, Integer, String, DateTime, JSON, ForeignKey, Text, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # 关系
    avatars = relationship("Avatar", back_populates="user")
    videos = relationship("Video", back_populates="user")

class Avatar(Base):
    __tablename__ = "avatars"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    name = Column(String, nullable=False)
    lora_path = Column(String)  # LoRA模型路径
    base_image_path = Column(String)  # 基础形象路径
    status = Column(String, default="pending")  # pending, training, completed, failed
    training_params = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    
    # 关系
    user = relationship("User", back_populates="avatars")
    videos = relationship("Video", back_populates="avatar")

class Conversation(Base):
    __tablename__ = "conversations"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    avatar_id = Column(Integer, ForeignKey("avatars.id"))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # 关系
    messages = relationship("Message", back_populates="conversation")

class Message(Base):
    __tablename__ = "messages"
    
    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"))
    role = Column(String)  # user, assistant
    content_type = Column(String)  # text, image, audio
    content = Column(Text)
    metadata = Column(JSON)  # 存储额外信息（如图片路径）
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # 关系
    conversation = relationship("Conversation", back_populates="messages")

class Video(Base):
    __tablename__ = "videos"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    avatar_id = Column(Integer, ForeignKey("avatars.id"))
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=True)
    
    title = Column(String, nullable=False)
    description = Column(Text)
    control_json_path = Column(String)
    video_path = Column(String)
    duration = Column(Float)
    status = Column(String, default="pending")  # pending, processing, completed, failed
    
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    
    # 关系
    user = relationship("User", back_populates="videos")
    avatar = relationship("Avatar", back_populates="videos")
```

### 3. Pydantic Schemas

创建 `backend/api/models/schemas.py`:

```python
from pydantic import BaseModel, EmailStr
from typing import Optional, List, Dict, Any
from datetime import datetime

# User Schemas
class UserCreate(BaseModel):
    username: str
    email: EmailStr
    password: str

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    created_at: datetime
    
    class Config:
        from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"

# Avatar Schemas
class AvatarCreate(BaseModel):
    name: str
    training_params: Optional[Dict[str, Any]] = None

class AvatarResponse(BaseModel):
    id: int
    name: str
    status: str
    base_image_path: Optional[str]
    created_at: datetime
    completed_at: Optional[datetime]
    
    class Config:
        from_attributes = True

# Interaction Schemas
class InteractionInput(BaseModel):
    text: Optional[str] = None
    image_base64: Optional[str] = None
    audio_base64: Optional[str] = None

class ControlJSON(BaseModel):
    text: str
    prosody: Dict[str, Any]
    expressions: List[Dict[str, Any]]
    gestures: List[Dict[str, Any]]

class InteractionResponse(BaseModel):
    control_json: ControlJSON
    output_path: str

# Video Schemas
class VideoGenerateRequest(BaseModel):
    avatar_id: int
    control_json_path: Optional[str] = None
    interaction_input: Optional[InteractionInput] = None
    background_name: str = "default"
    add_subtitles: bool = True

class VideoResponse(BaseModel):
    id: int
    title: str
    video_path: Optional[str]
    duration: Optional[float]
    status: str
    created_at: datetime
    
    class Config:
        from_attributes = True

class VideoStatusResponse(BaseModel):
    video_id: int
    status: str
    progress: float  # 0-100
    message: str
```

### 4. FastAPI主应用

创建 `backend/api/main.py`:

```python
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time

from .routes import avatar, interaction, video, user
from .models.database import Base
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from backend.config import settings

# 数据库初始化
engine = create_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时
    Base.metadata.create_all(bind=engine)
    print("Database tables created")
    yield
    # 关闭时
    print("Shutting down...")

# 创建FastAPI应用
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    lifespan=lifespan
)

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 请求日志中间件
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    print(f"{request.method} {request.url.path} - {response.status_code} - {process_time:.2f}s")
    return response

# 全局异常处理
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.DEBUG else "An error occurred"
        }
    )

# 路由注册
app.include_router(user.router, prefix="/api/v1/users", tags=["Users"])
app.include_router(avatar.router, prefix="/api/v1/avatars", tags=["Avatars"])
app.include_router(interaction.router, prefix="/api/v1/interact", tags=["Interaction"])
app.include_router(video.router, prefix="/api/v1/videos", tags=["Videos"])

# 健康检查
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "version": settings.VERSION
    }

@app.get("/")
async def root():
    return {
        "message": "Welcome to AOVA API",
        "version": settings.VERSION,
        "docs": "/docs"
    }
```

### 5. Avatar生成API

创建 `backend/api/routes/avatar.py`:

```python
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List
import shutil
import os

from ..models.database import Avatar, User
from ..models.schemas import AvatarCreate, AvatarResponse
from ..dependencies import get_db, get_current_user
from backend.config import settings
from backend.tasks.video_tasks import train_avatar_task

router = APIRouter()

@router.post("/", response_model=AvatarResponse)
async def create_avatar(
    avatar: AvatarCreate,
    images: List[UploadFile] = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    创建新的数字人Avatar
    
    1. 上传1-20张参考图片
    2. 后台启动LoRA训练任务
    3. 返回Avatar ID和状态
    """
    # 验证图片数量
    if not (1 <= len(images) <= 20):
        raise HTTPException(status_code=400, detail="需要上传1-20张图片")
    
    # 创建Avatar记录
    db_avatar = Avatar(
        user_id=current_user.id,
        name=avatar.name,
        status="pending",
        training_params=avatar.training_params or {}
    )
    db.add(db_avatar)
    db.commit()
    db.refresh(db_avatar)
    
    # 保存上传的图片
    avatar_dir = os.path.join(settings.UPLOAD_DIR, f"avatar_{db_avatar.id}")
    os.makedirs(avatar_dir, exist_ok=True)
    
    image_paths = []
    for idx, image in enumerate(images):
        file_path = os.path.join(avatar_dir, f"ref_{idx}.png")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        image_paths.append(file_path)
    
    # 启动后台训练任务
    background_tasks.add_task(
        train_avatar_task.delay,
        avatar_id=db_avatar.id,
        image_paths=image_paths,
        training_params=avatar.training_params or {}
    )
    
    return db_avatar

@router.get("/{avatar_id}", response_model=AvatarResponse)
async def get_avatar(
    avatar_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """获取Avatar详情"""
    avatar = db.query(Avatar).filter(
        Avatar.id == avatar_id,
        Avatar.user_id == current_user.id
    ).first()
    
    if not avatar:
        raise HTTPException(status_code=404, detail="Avatar not found")
    
    return avatar

@router.get("/", response_model=List[AvatarResponse])
async def list_avatars(
    skip: int = 0,
    limit: int = 10,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """获取用户的所有Avatars"""
    avatars = db.query(Avatar).filter(
        Avatar.user_id == current_user.id
    ).offset(skip).limit(limit).all()
    
    return avatars

@router.delete("/{avatar_id}")
async def delete_avatar(
    avatar_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """删除Avatar"""
    avatar = db.query(Avatar).filter(
        Avatar.id == avatar_id,
        Avatar.user_id == current_user.id
    ).first()
    
    if not avatar:
        raise HTTPException(status_code=404, detail="Avatar not found")
    
    # 删除文件
    avatar_dir = os.path.join(settings.UPLOAD_DIR, f"avatar_{avatar_id}")
    if os.path.exists(avatar_dir):
        shutil.rmtree(avatar_dir)
    
    # 删除数据库记录
    db.delete(avatar)
    db.commit()
    
    return {"message": "Avatar deleted successfully"}
```

### 6. 交互API

创建 `backend/api/routes/interaction.py`:

```python
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session
import base64
import os
import json

from ..models.database import User, Conversation, Message
from ..models.schemas import InteractionInput, InteractionResponse
from ..dependencies import get_db, get_current_user
from backend.ai_interaction.interaction_pipeline import InteractionPipeline
from backend.config import settings

router = APIRouter()

# 初始化交互Pipeline
interaction_pipeline = InteractionPipeline()

@router.post("/", response_model=InteractionResponse)
async def process_interaction(
    interaction_input: InteractionInput,
    conversation_id: int = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    处理用户交互（文字、图片、语音）
    
    返回Control JSON用于视频生成
    """
    # 创建或获取会话
    if conversation_id:
        conversation = db.query(Conversation).filter(
            Conversation.id == conversation_id,
            Conversation.user_id == current_user.id
        ).first()
        if not conversation:
            raise HTTPException(status_code=404, detail="Conversation not found")
    else:
        conversation = Conversation(user_id=current_user.id)
        db.add(conversation)
        db.commit()
        db.refresh(conversation)
    
    # 保存用户消息
    user_message = Message(
        conversation_id=conversation.id,
        role="user",
        content_type="text" if interaction_input.text else "image",
        content=interaction_input.text or "",
        metadata={}
    )
    
    # 处理图片
    image_path = None
    if interaction_input.image_base64:
        image_dir = os.path.join(settings.UPLOAD_DIR, f"conversation_{conversation.id}")
        os.makedirs(image_dir, exist_ok=True)
        
        image_path = os.path.join(image_dir, f"image_{len(os.listdir(image_dir))}.jpg")
        
        # 解码base64
        image_data = base64.b64decode(interaction_input.image_base64)
        with open(image_path, "wb") as f:
            f.write(image_data)
        
        user_message.metadata['image_path'] = image_path
    
    db.add(user_message)
    db.commit()
    
    # 处理交互，生成Control JSON
    user_input = {
        "text": interaction_input.text,
        "image": image_path
    }
    
    control_json = interaction_pipeline.process_query(user_input)
    
    # 保存助手回复
    assistant_message = Message(
        conversation_id=conversation.id,
        role="assistant",
        content_type="control_json",
        content=control_json['text'],
        metadata={
            'control_json_path': control_json['_output_path']
        }
    )
    db.add(assistant_message)
    db.commit()
    
    return InteractionResponse(
        control_json=control_json,
        output_path=control_json['_output_path']
    )

@router.get("/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """获取会话历史"""
    conversation = db.query(Conversation).filter(
        Conversation.id == conversation_id,
        Conversation.user_id == current_user.id
    ).first()
    
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    messages = db.query(Message).filter(
        Message.conversation_id == conversation_id
    ).order_by(Message.created_at).all()
    
    return messages
```

### 7. 视频生成API

创建 `backend/api/routes/video.py`:

```python
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List

from ..models.database import Video, Avatar, User
from ..models.schemas import VideoGenerateRequest, VideoResponse, VideoStatusResponse
from ..dependencies import get_db, get_current_user
from backend.tasks.video_tasks import generate_video_task
from backend.config import settings

router = APIRouter()

@router.post("/generate", response_model=VideoResponse)
async def generate_video(
    request: VideoGenerateRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    生成导游讲解视频
    
    可以基于：
    1. 已有的Control JSON
    2. 实时交互输入
    """
    # 验证Avatar
    avatar = db.query(Avatar).filter(
        Avatar.id == request.avatar_id,
        Avatar.user_id == current_user.id,
        Avatar.status == "completed"
    ).first()
    
    if not avatar:
        raise HTTPException(status_code=404, detail="Avatar not found or not ready")
    
    # 如果没有提供control_json_path，需要先生成
    control_json_path = request.control_json_path
    
    if not control_json_path and request.interaction_input:
        # 调用交互API生成Control JSON
        from .interaction import process_interaction
        interaction_result = await process_interaction(
            request.interaction_input,
            db=db,
            current_user=current_user
        )
        control_json_path = interaction_result.output_path
    
    if not control_json_path:
        raise HTTPException(
            status_code=400,
            detail="需要提供control_json_path或interaction_input"
        )
    
    # 创建Video记录
    video = Video(
        user_id=current_user.id,
        avatar_id=request.avatar_id,
        title=f"Tour Guide Video - {avatar.name}",
        control_json_path=control_json_path,
        status="pending"
    )
    db.add(video)
    db.commit()
    db.refresh(video)
    
    # 启动后台任务
    background_tasks.add_task(
        generate_video_task.delay,
        video_id=video.id,
        avatar_base_path=avatar.base_image_path,
        control_json_path=control_json_path,
        background_name=request.background_name
    )
    
    return video

@router.get("/{video_id}", response_model=VideoResponse)
async def get_video(
    video_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """获取视频详情"""
    video = db.query(Video).filter(
        Video.id == video_id,
        Video.user_id == current_user.id
    ).first()
    
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    
    return video

@router.get("/{video_id}/status", response_model=VideoStatusResponse)
async def get_video_status(
    video_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """获取视频生成状态"""
    video = db.query(Video).filter(
        Video.id == video_id,
        Video.user_id == current_user.id
    ).first()
    
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    
    # 从Redis获取进度（如果任务还在进行）
    progress = 0.0
    message = ""
    
    if video.status == "pending":
        message = "等待处理"
        progress = 0.0
    elif video.status == "processing":
        # 从Celery获取任务进度
        # task_id需要在启动任务时存储
        message = "正在生成视频"
        progress = 50.0  # 简化示例
    elif video.status == "completed":
        message = "视频生成完成"
        progress = 100.0
    elif video.status == "failed":
        message = "视频生成失败"
        progress = 0.0
    
    return VideoStatusResponse(
        video_id=video.id,
        status=video.status,
        progress=progress,
        message=message
    )

@router.get("/", response_model=List[VideoResponse])
async def list_videos(
    skip: int = 0,
    limit: int = 10,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """获取用户的所有视频"""
    videos = db.query(Video).filter(
        Video.user_id == current_user.id
    ).order_by(Video.created_at.desc()).offset(skip).limit(limit).all()
    
    return videos
```

### 8. Celery异步任务

创建 `backend/tasks/celery_app.py`:

```python
from celery import Celery
from backend.config import settings

celery_app = Celery(
    'aova',
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
    include=['backend.tasks.video_tasks']
)

celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,  # 1小时超时
)
```

创建 `backend/tasks/video_tasks.py`:

```python
import asyncio
from celery import Task
from .celery_app import celery_app
from sqlalchemy.orm import Session
from datetime import datetime

from backend.api.models.database import Avatar, Video, SessionLocal
from backend.avatar_generation.train_lora import LoRATrainer
from backend.avatar_generation.generate_base_avatar import AvatarGenerator
from backend.video_synthesis.synthesis_pipeline import VideoSynthesisPipeline
from backend.config import settings

class DatabaseTask(Task):
    _db = None
    
    @property
    def db(self):
        if self._db is None:
            self._db = SessionLocal()
        return self._db

@celery_app.task(bind=True, base=DatabaseTask)
def train_avatar_task(self, avatar_id, image_paths, training_params):
    """训练Avatar的LoRA模型"""
    try:
        # 更新状态
        avatar = self.db.query(Avatar).filter(Avatar.id == avatar_id).first()
        avatar.status = "training"
        self.db.commit()
        
        # 执行训练
        trainer = LoRATrainer(
            base_model_path=settings.BASE_SD_MODEL_PATH,
            output_dir=f"{settings.UPLOAD_DIR}/avatar_{avatar_id}"
        )
        
        # 预处理
        from backend.avatar_generation.preprocess import ImagePreprocessor
        preprocessor = ImagePreprocessor()
        processed_images = preprocessor.process_images(
            image_paths,
            f"{settings.UPLOAD_DIR}/avatar_{avatar_id}/processed"
        )
        
        # 准备数据集
        dataset_dir = trainer.prepare_dataset(processed_images)
        
        # 训练
        result = trainer.train(dataset_dir, training_params)
        
        if not result['success']:
            raise Exception(f"Training failed: {result['error']}")
        
        # 生成基础形象
        generator = AvatarGenerator(
            base_model_path=settings.BASE_SD_MODEL_PATH,
            lora_path=f"{settings.UPLOAD_DIR}/avatar_{avatar_id}/lora_output/hkust_guide_lora.safetensors"
        )
        
        base_avatar, seed = generator.generate_base_avatar(
            prompt="professional tour guide, neutral expression",
            negative_prompt=""
        )
        
        base_image_path = f"{settings.UPLOAD_DIR}/avatar_{avatar_id}/base_avatar.png"
        base_avatar.save(base_image_path)
        
        # 更新数据库
        avatar.status = "completed"
        avatar.lora_path = f"{settings.UPLOAD_DIR}/avatar_{avatar_id}/lora_output/hkust_guide_lora.safetensors"
        avatar.base_image_path = base_image_path
        avatar.completed_at = datetime.utcnow()
        self.db.commit()
        
        return {"success": True, "avatar_id": avatar_id}
        
    except Exception as e:
        # 更新失败状态
        avatar = self.db.query(Avatar).filter(Avatar.id == avatar_id).first()
        avatar.status = "failed"
        self.db.commit()
        
        raise e

@celery_app.task(bind=True, base=DatabaseTask)
def generate_video_task(self, video_id, avatar_base_path, control_json_path, background_name):
    """生成视频"""
    try:
        # 更新状态
        video = self.db.query(Video).filter(Video.id == video_id).first()
        video.status = "processing"
        self.db.commit()
        
        # 初始化Pipeline
        pipeline = VideoSynthesisPipeline(
            avatar_base_path=avatar_base_path,
            pose_library_dir=settings.POSE_LIBRARY_DIR,
            background_dir=settings.BACKGROUND_DIR
        )
        
        # 生成视频
        output_path = f"{settings.UPLOAD_DIR}/videos/video_{video_id}.mp4"
        
        loop = asyncio.get_event_loop()
        result = loop.run_until_complete(
            pipeline.generate_video(
                control_json_path,
                output_path,
                background_name
            )
        )
        
        # 更新数据库
        video.status = "completed"
        video.video_path = output_path
        video.duration = result['duration']
        video.completed_at = datetime.utcnow()
        self.db.commit()
        
        return {"success": True, "video_id": video_id, "output_path": output_path}
        
    except Exception as e:
        # 更新失败状态
        video = self.db.query(Video).filter(Video.id == video_id).first()
        video.status = "failed"
        self.db.commit()
        
        raise e
```

## 运行与部署

### 1. 本地开发

```bash
# 启动PostgreSQL
docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=password postgres

# 启动Redis
docker run -d -p 6379:6379 redis

# 启动FastAPI
cd backend
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# 启动Celery Worker
celery -A tasks.celery_app worker --loglevel=info

# 启动Celery Beat (定时任务，可选)
celery -A tasks.celery_app beat --loglevel=info
```

### 2. Docker部署

见 `DEPLOYMENT_GUIDE.md`

## API测试

使用 `pytest` 和 `httpx`:

```python
# tests/test_api.py
import pytest
from httpx import AsyncClient
from backend.api.main import app

@pytest.mark.asyncio
async def test_health_check():
    async with AsyncClient(app=app, base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

@pytest.mark.asyncio
async def test_create_avatar():
    async with AsyncClient(app=app, base_url="http://test") as client:
        # 需要先登录获取token
        # ...
        pass
```

## 下一步

- **前端开发**: 见 `FRONTEND_GUIDE.md`
- **系统部署**: 见 `DEPLOYMENT_GUIDE.md`








