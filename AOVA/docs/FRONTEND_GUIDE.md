# 前端开发指南

## 技术栈

- **框架**: React 18 + Next.js 14
- **UI组件库**: shadcn/ui + Tailwind CSS
- **状态管理**: Zustand
- **3D渲染**: Three.js + React Three Fiber (可选)
- **HTTP客户端**: Axios
- **实时通信**: Socket.IO
- **视频播放**: Video.js
- **文件上传**: React Dropzone

## 项目结构

```
frontend/
├── app/
│   ├── (auth)/
│   │   ├── login/
│   │   └── register/
│   ├── (dashboard)/
│   │   ├── avatars/
│   │   ├── chat/
│   │   ├── videos/
│   │   └── layout.tsx
│   ├── layout.tsx
│   └── page.tsx
├── components/
│   ├── ui/                    # shadcn/ui组件
│   ├── avatar/
│   │   ├── AvatarCreator.tsx
│   │   ├── AvatarList.tsx
│   │   └── AvatarPreview.tsx
│   ├── chat/
│   │   ├── ChatInterface.tsx
│   │   ├── MessageBubble.tsx
│   │   └── InputArea.tsx
│   ├── video/
│   │   ├── VideoPlayer.tsx
│   │   ├── VideoList.tsx
│   │   └── VideoGenerator.tsx
│   └── layout/
│       ├── Header.tsx
│       ├── Sidebar.tsx
│       └── Footer.tsx
├── lib/
│   ├── api.ts                 # API客户端
│   ├── auth.ts                # 认证工具
│   └── utils.ts               # 工具函数
├── hooks/
│   ├── useAuth.ts
│   ├── useAvatar.ts
│   ├── useChat.ts
│   └── useVideo.ts
├── stores/
│   ├── authStore.ts
│   ├── avatarStore.ts
│   └── chatStore.ts
├── types/
│   └── index.ts
├── public/
│   └── assets/
├── styles/
│   └── globals.css
├── next.config.js
├── tailwind.config.js
└── package.json
```

## 核心功能实现

### 1. API客户端封装

创建 `lib/api.ts`:

```typescript
import axios, { AxiosInstance, AxiosRequestConfig } from 'axios';

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

class APIClient {
  private client: AxiosInstance;

  constructor() {
    this.client = axios.create({
      baseURL: API_BASE_URL,
      timeout: 30000,
      headers: {
        'Content-Type': 'application/json',
      },
    });

    // 请求拦截器：添加token
    this.client.interceptors.request.use(
      (config) => {
        const token = localStorage.getItem('access_token');
        if (token) {
          config.headers.Authorization = `Bearer ${token}`;
        }
        return config;
      },
      (error) => Promise.reject(error)
    );

    // 响应拦截器：处理错误
    this.client.interceptors.response.use(
      (response) => response,
      (error) => {
        if (error.response?.status === 401) {
          // Token过期，重定向到登录
          localStorage.removeItem('access_token');
          window.location.href = '/login';
        }
        return Promise.reject(error);
      }
    );
  }

  // 用户认证
  async login(username: string, password: string) {
    const formData = new FormData();
    formData.append('username', username);
    formData.append('password', password);

    const response = await this.client.post('/api/v1/users/login', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });

    const { access_token } = response.data;
    localStorage.setItem('access_token', access_token);
    return response.data;
  }

  async register(username: string, email: string, password: string) {
    const response = await this.client.post('/api/v1/users/register', {
      username,
      email,
      password,
    });
    return response.data;
  }

  // Avatar相关
  async createAvatar(name: string, images: File[], trainingParams?: any) {
    const formData = new FormData();
    formData.append('name', name);
    
    if (trainingParams) {
      formData.append('training_params', JSON.stringify(trainingParams));
    }

    images.forEach((image) => {
      formData.append('images', image);
    });

    const response = await this.client.post('/api/v1/avatars', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return response.data;
  }

  async getAvatar(avatarId: number) {
    const response = await this.client.get(`/api/v1/avatars/${avatarId}`);
    return response.data;
  }

  async listAvatars(skip = 0, limit = 10) {
    const response = await this.client.get('/api/v1/avatars', {
      params: { skip, limit },
    });
    return response.data;
  }

  async deleteAvatar(avatarId: number) {
    const response = await this.client.delete(`/api/v1/avatars/${avatarId}`);
    return response.data;
  }

  // 交互相关
  async sendMessage(
    text?: string,
    imageBase64?: string,
    conversationId?: number
  ) {
    const response = await this.client.post('/api/v1/interact', {
      text,
      image_base64: imageBase64,
      conversation_id: conversationId,
    });
    return response.data;
  }

  async getConversationMessages(conversationId: number) {
    const response = await this.client.get(
      `/api/v1/interact/conversations/${conversationId}/messages`
    );
    return response.data;
  }

  // 视频相关
  async generateVideo(
    avatarId: number,
    interactionInput?: any,
    controlJsonPath?: string,
    backgroundName = 'default'
  ) {
    const response = await this.client.post('/api/v1/videos/generate', {
      avatar_id: avatarId,
      interaction_input: interactionInput,
      control_json_path: controlJsonPath,
      background_name: backgroundName,
      add_subtitles: true,
    });
    return response.data;
  }

  async getVideo(videoId: number) {
    const response = await this.client.get(`/api/v1/videos/${videoId}`);
    return response.data;
  }

  async getVideoStatus(videoId: number) {
    const response = await this.client.get(`/api/v1/videos/${videoId}/status`);
    return response.data;
  }

  async listVideos(skip = 0, limit = 10) {
    const response = await this.client.get('/api/v1/videos', {
      params: { skip, limit },
    });
    return response.data;
  }

  // 获取视频URL
  getVideoUrl(videoPath: string) {
    return `${API_BASE_URL}${videoPath}`;
  }
}

export const apiClient = new APIClient();
```

### 2. 类型定义

创建 `types/index.ts`:

```typescript
export interface User {
  id: number;
  username: string;
  email: string;
  created_at: string;
}

export interface Avatar {
  id: number;
  name: string;
  status: 'pending' | 'training' | 'completed' | 'failed';
  base_image_path?: string;
  created_at: string;
  completed_at?: string;
}

export interface Message {
  id: number;
  conversation_id: number;
  role: 'user' | 'assistant';
  content_type: 'text' | 'image' | 'control_json';
  content: string;
  metadata: Record<string, any>;
  created_at: string;
}

export interface Video {
  id: number;
  title: string;
  video_path?: string;
  duration?: number;
  status: 'pending' | 'processing' | 'completed' | 'failed';
  created_at: string;
}

export interface ControlJSON {
  text: string;
  prosody: {
    speed: number;
    pitch: number;
    emotion: string;
  };
  expressions: Array<{
    timestamp: number;
    type: string;
    intensity: number;
  }>;
  gestures: Array<{
    timestamp: number;
    action: string;
    duration: number;
  }>;
}
```

### 3. Avatar创建组件

创建 `components/avatar/AvatarCreator.tsx`:

```typescript
'use client';

import { useState } from 'react';
import { useDropzone } from 'react-dropzone';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Card } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { apiClient } from '@/lib/api';
import { Upload, X, Loader2 } from 'lucide-react';
import Image from 'next/image';

export default function AvatarCreator() {
  const [name, setName] = useState('');
  const [images, setImages] = useState<File[]>([]);
  const [previews, setPreviews] = useState<string[]>([]);
  const [isCreating, setIsCreating] = useState(false);
  const [progress, setProgress] = useState(0);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    accept: {
      'image/*': ['.png', '.jpg', '.jpeg'],
    },
    maxFiles: 20,
    onDrop: (acceptedFiles) => {
      const newImages = [...images, ...acceptedFiles].slice(0, 20);
      setImages(newImages);

      // 生成预览
      const newPreviews = newImages.map((file) => URL.createObjectURL(file));
      setPreviews(newPreviews);
    },
  });

  const removeImage = (index: number) => {
    const newImages = images.filter((_, i) => i !== index);
    const newPreviews = previews.filter((_, i) => i !== index);
    setImages(newImages);
    setPreviews(newPreviews);
  };

  const handleCreate = async () => {
    if (!name || images.length === 0) {
      alert('请输入名称并上传至少1张图片');
      return;
    }

    setIsCreating(true);
    setProgress(10);

    try {
      const avatar = await apiClient.createAvatar(name, images);
      setProgress(30);

      // 轮询检查训练状态
      const checkStatus = setInterval(async () => {
        const status = await apiClient.getAvatar(avatar.id);
        
        if (status.status === 'training') {
          setProgress((prev) => Math.min(prev + 10, 90));
        } else if (status.status === 'completed') {
          setProgress(100);
          clearInterval(checkStatus);
          alert('Avatar创建成功！');
          // 重定向到Avatar列表
          window.location.href = '/avatars';
        } else if (status.status === 'failed') {
          clearInterval(checkStatus);
          throw new Error('Avatar创建失败');
        }
      }, 5000);

    } catch (error) {
      console.error('创建Avatar失败:', error);
      alert('创建失败，请重试');
    } finally {
      setIsCreating(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto p-6 space-y-6">
      <h1 className="text-3xl font-bold">创建数字人Avatar</h1>

      <Card className="p-6 space-y-4">
        <div>
          <label className="block text-sm font-medium mb-2">Avatar名称</label>
          <Input
            placeholder="例如：HKUST导游小美"
            value={name}
            onChange={(e) => setName(e.target.value)}
            disabled={isCreating}
          />
        </div>

        <div>
          <label className="block text-sm font-medium mb-2">
            参考图片 ({images.length}/20)
          </label>
          
          <div
            {...getRootProps()}
            className={`
              border-2 border-dashed rounded-lg p-8 text-center cursor-pointer
              transition-colors
              ${isDragActive ? 'border-blue-500 bg-blue-50' : 'border-gray-300'}
              ${isCreating ? 'opacity-50 pointer-events-none' : ''}
            `}
          >
            <input {...getInputProps()} />
            <Upload className="mx-auto h-12 w-12 text-gray-400 mb-4" />
            <p className="text-sm text-gray-600">
              {isDragActive
                ? '松开以上传图片'
                : '拖拽图片到此处，或点击选择文件'}
            </p>
            <p className="text-xs text-gray-500 mt-2">
              支持 PNG、JPG 格式，最多20张
            </p>
          </div>

          {/* 图片预览 */}
          {previews.length > 0 && (
            <div className="grid grid-cols-4 gap-4 mt-4">
              {previews.map((preview, index) => (
                <div key={index} className="relative group">
                  <Image
                    src={preview}
                    alt={`Preview ${index}`}
                    width={200}
                    height={200}
                    className="rounded-lg object-cover w-full h-32"
                  />
                  <button
                    onClick={() => removeImage(index)}
                    className="
                      absolute top-2 right-2 p-1 bg-red-500 text-white
                      rounded-full opacity-0 group-hover:opacity-100
                      transition-opacity
                    "
                    disabled={isCreating}
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {isCreating && (
          <div className="space-y-2">
            <Progress value={progress} />
            <p className="text-sm text-gray-600 text-center">
              {progress < 30 ? '上传图片中...' : progress < 90 ? '训练模型中...' : '完成！'}
            </p>
          </div>
        )}

        <Button
          onClick={handleCreate}
          disabled={isCreating || images.length === 0}
          className="w-full"
        >
          {isCreating ? (
            <>
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              创建中...
            </>
          ) : (
            '创建Avatar'
          )}
        </Button>
      </Card>
    </div>
  );
}
```

### 4. 聊天交互界面

创建 `components/chat/ChatInterface.tsx`:

```typescript
'use client';

import { useState, useRef, useEffect } from 'react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Card } from '@/components/ui/card';
import { apiClient } from '@/lib/api';
import { Message } from '@/types';
import { Send, Image as ImageIcon, Video as VideoIcon } from 'lucide-react';
import MessageBubble from './MessageBubble';

interface ChatInterfaceProps {
  avatarId: number;
  onVideoGenerated?: (videoId: number) => void;
}

export default function ChatInterface({ avatarId, onVideoGenerated }: ChatInterfaceProps) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [image, setImage] = useState<File | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [conversationId, setConversationId] = useState<number | undefined>();
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSendMessage = async () => {
    if (!input.trim() && !image) return;

    setIsLoading(true);

    try {
      // 添加用户消息到界面
      const userMessage: Message = {
        id: Date.now(),
        conversation_id: conversationId || 0,
        role: 'user',
        content_type: image ? 'image' : 'text',
        content: input,
        metadata: {},
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, userMessage]);

      // 转换图片为base64
      let imageBase64: string | undefined;
      if (image) {
        const reader = new FileReader();
        imageBase64 = await new Promise((resolve) => {
          reader.onload = () => resolve(reader.result as string);
          reader.readAsDataURL(image);
        });
        imageBase64 = imageBase64.split(',')[1]; // 移除data:image/...;base64,前缀
      }

      // 发送到后端
      const response = await apiClient.sendMessage(input, imageBase64, conversationId);

      // 更新conversation ID
      if (!conversationId && response.conversation_id) {
        setConversationId(response.conversation_id);
      }

      // 添加助手回复
      const assistantMessage: Message = {
        id: Date.now() + 1,
        conversation_id: conversationId || 0,
        role: 'assistant',
        content_type: 'text',
        content: response.control_json.text,
        metadata: {
          control_json_path: response.output_path,
        },
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, assistantMessage]);

      // 清空输入
      setInput('');
      setImage(null);

    } catch (error) {
      console.error('发送消息失败:', error);
      alert('发送失败，请重试');
    } finally {
      setIsLoading(false);
    }
  };

  const handleGenerateVideo = async (controlJsonPath: string) => {
    try {
      const video = await apiClient.generateVideo(
        avatarId,
        undefined,
        controlJsonPath
      );

      alert('视频生成已开始！');
      if (onVideoGenerated) {
        onVideoGenerated(video.id);
      }
    } catch (error) {
      console.error('视频生成失败:', error);
      alert('生成失败，请重试');
    }
  };

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      setImage(file);
    }
  };

  return (
    <div className="flex flex-col h-[600px] bg-white rounded-lg shadow-lg">
      {/* 消息列表 */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {messages.map((message) => (
          <MessageBubble
            key={message.id}
            message={message}
            onGenerateVideo={
              message.metadata.control_json_path
                ? () => handleGenerateVideo(message.metadata.control_json_path)
                : undefined
            }
          />
        ))}
        <div ref={messagesEndRef} />
      </div>

      {/* 输入区域 */}
      <div className="border-t p-4">
        {image && (
          <div className="mb-2 flex items-center gap-2">
            <ImageIcon className="h-4 w-4" />
            <span className="text-sm text-gray-600">{image.name}</span>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setImage(null)}
            >
              移除
            </Button>
          </div>
        )}

        <div className="flex gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={handleImageUpload}
          />

          <Button
            variant="outline"
            size="icon"
            onClick={() => fileInputRef.current?.click()}
            disabled={isLoading}
          >
            <ImageIcon className="h-4 w-4" />
          </Button>

          <Textarea
            placeholder="问我关于香港科技大学的任何问题..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                handleSendMessage();
              }
            }}
            disabled={isLoading}
            className="resize-none"
            rows={2}
          />

          <Button
            onClick={handleSendMessage}
            disabled={isLoading || (!input.trim() && !image)}
          >
            <Send className="h-4 w-4" />
          </Button>
        </div>
      </div>
    </div>
  );
}
```

创建 `components/chat/MessageBubble.tsx`:

```typescript
import { Message } from '@/types';
import { Button } from '@/components/ui/button';
import { Video } from 'lucide-react';

interface MessageBubbleProps {
  message: Message;
  onGenerateVideo?: () => void;
}

export default function MessageBubble({ message, onGenerateVideo }: MessageBubbleProps) {
  const isUser = message.role === 'user';

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`
          max-w-[70%] rounded-lg p-3
          ${isUser ? 'bg-blue-500 text-white' : 'bg-gray-100 text-gray-900'}
        `}
      >
        <p className="whitespace-pre-wrap">{message.content}</p>

        {!isUser && onGenerateVideo && (
          <Button
            size="sm"
            variant="outline"
            className="mt-2"
            onClick={onGenerateVideo}
          >
            <Video className="h-4 w-4 mr-2" />
            生成视频
          </Button>
        )}

        <p className="text-xs opacity-70 mt-1">
          {new Date(message.created_at).toLocaleTimeString()}
        </p>
      </div>
    </div>
  );
}
```

### 5. 视频播放器

创建 `components/video/VideoPlayer.tsx`:

```typescript
'use client';

import { useEffect, useRef } from 'react';
import videojs from 'video.js';
import 'video.js/dist/video-js.css';

interface VideoPlayerProps {
  src: string;
  poster?: string;
  autoplay?: boolean;
}

export default function VideoPlayer({ src, poster, autoplay = false }: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const playerRef = useRef<any>(null);

  useEffect(() => {
    if (!playerRef.current && videoRef.current) {
      playerRef.current = videojs(videoRef.current, {
        controls: true,
        autoplay,
        preload: 'auto',
        poster,
        fluid: true,
        responsive: true,
      });
    }

    return () => {
      if (playerRef.current) {
        playerRef.current.dispose();
        playerRef.current = null;
      }
    };
  }, [autoplay, poster]);

  useEffect(() => {
    if (playerRef.current) {
      playerRef.current.src({ src, type: 'video/mp4' });
    }
  }, [src]);

  return (
    <div data-vjs-player>
      <video ref={videoRef} className="video-js vjs-big-play-centered" />
    </div>
  );
}
```

### 6. 主页面示例

创建 `app/(dashboard)/chat/page.tsx`:

```typescript
'use client';

import { useState, useEffect } from 'react';
import { apiClient } from '@/lib/api';
import { Avatar } from '@/types';
import ChatInterface from '@/components/chat/ChatInterface';
import { Select } from '@/components/ui/select';

export default function ChatPage() {
  const [avatars, setAvatars] = useState<Avatar[]>([]);
  const [selectedAvatar, setSelectedAvatar] = useState<number | null>(null);

  useEffect(() => {
    loadAvatars();
  }, []);

  const loadAvatars = async () => {
    try {
      const data = await apiClient.listAvatars();
      const completed = data.filter((a: Avatar) => a.status === 'completed');
      setAvatars(completed);
      
      if (completed.length > 0) {
        setSelectedAvatar(completed[0].id);
      }
    } catch (error) {
      console.error('加载Avatar失败:', error);
    }
  };

  const handleVideoGenerated = (videoId: number) => {
    // 跳转到视频页面
    window.location.href = `/videos/${videoId}`;
  };

  return (
    <div className="container mx-auto p-6">
      <div className="mb-6">
        <h1 className="text-3xl font-bold mb-4">与HKUST导游对话</h1>
        
        {avatars.length > 0 ? (
          <div className="max-w-xs">
            <label className="block text-sm font-medium mb-2">选择Avatar</label>
            <select
              value={selectedAvatar || ''}
              onChange={(e) => setSelectedAvatar(Number(e.target.value))}
              className="w-full p-2 border rounded-md"
            >
              {avatars.map((avatar) => (
                <option key={avatar.id} value={avatar.id}>
                  {avatar.name}
                </option>
              ))}
            </select>
          </div>
        ) : (
          <p className="text-gray-600">
            请先<a href="/avatars/create" className="text-blue-500">创建Avatar</a>
          </p>
        )}
      </div>

      {selectedAvatar && (
        <ChatInterface
          avatarId={selectedAvatar}
          onVideoGenerated={handleVideoGenerated}
        />
      )}
    </div>
  );
}
```

## 样式配置

`tailwind.config.js`:

```javascript
module.exports = {
  content: [
    './app/**/*.{js,ts,jsx,tsx}',
    './components/**/*.{js,ts,jsx,tsx}',
  ],
  theme: {
    extend: {
      colors: {
        primary: '#0066CC',
        secondary: '#FF6B35',
      },
    },
  },
  plugins: [],
};
```

## 运行

```bash
# 安装依赖
npm install

# 开发模式
npm run dev

# 构建生产版本
npm run build

# 启动生产服务器
npm start
```

## 下一步

- **系统部署**: 见 `DEPLOYMENT_GUIDE.md`
- **性能优化**: 代码分割、图片优化、CDN等








