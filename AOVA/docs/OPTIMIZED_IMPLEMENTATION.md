# AOVA 轻量化优化实现方案

> 基于固定Intent映射 + EMO + 有限GPU资源的实用设计

## 核心优化策略

### 1. 固定Intent映射（避免随机性）

根据Table 1，我们采用**预定义的行为映射表**，确保数字人行为的一致性和可控性。

## Intent-to-Expression 映射实现

创建 `backend/ai_interaction/intent_mapper.py`:

```python
from typing import Dict, List, Optional
from enum import Enum

class Intent(str, Enum):
    GREETING = "greeting"
    INTRODUCE = "introduce"
    REMINDER = "reminder"
    ENCOURAGEMENT = "encouragement"
    UNCERTAIN = "uncertain"

class IntentMapper:
    """
    固定的意图到表情、语气、手势的映射
    基于Table 1: Intent-to-Expression Mapping
    """
    
    # 完整映射表
    INTENT_MAPPING = {
        Intent.GREETING: {
            "tone": "cheerful",
            "facial_expression": "smile",
            "gesture": "wave",
            "prosody": {
                "speed": 1.1,      # 稍快
                "pitch": 1.1,       # 稍高
                "emotion": "enthusiastic"
            }
        },
        Intent.INTRODUCE: {
            "tone": "informative",
            "facial_expression": "neutral",
            "gesture": "present",
            "prosody": {
                "speed": 1.0,       # 正常
                "pitch": 1.0,       # 正常
                "emotion": "professional"
            }
        },
        Intent.REMINDER: {
            "tone": "serious",
            "facial_expression": "serious",
            "gesture": "shake_head",  # EMO原生支持
            "prosody": {
                "speed": 0.95,      # 稍慢
                "pitch": 0.95,      # 稍低
                "emotion": "serious"
            }
        },
        Intent.ENCOURAGEMENT: {
            "tone": "encouraging",
            "facial_expression": "smile",
            "gesture": "nod",      # EMO原生支持
            "prosody": {
                "speed": 1.05,
                "pitch": 1.05,
                "emotion": "warm"
            }
        },
        Intent.UNCERTAIN: {
            "tone": "neutral",
            "facial_expression": "think",
            "gesture": "shrug",
            "prosody": {
                "speed": 0.98,
                "pitch": 1.0,
                "emotion": "thoughtful"
            }
        }
    }
    
    @classmethod
    def detect_intent(cls, text: str, context: Optional[Dict] = None) -> Intent:
        """
        从文本中检测意图（简化版，可用小模型或规则）
        """
        text_lower = text.lower()
        
        # 规则匹配（轻量化方案）
        if any(word in text_lower for word in ["欢迎", "你好", "hello", "hi"]):
            return Intent.GREETING
        
        if any(word in text_lower for word in ["介绍", "这是", "位于", "建于"]):
            return Intent.INTRODUCE
        
        if any(word in text_lower for word in ["注意", "记住", "别忘了", "提醒"]):
            return Intent.REMINDER
        
        if any(word in text_lower for word in ["加油", "继续", "很好", "不错"]):
            return Intent.ENCOURAGEMENT
        
        if any(word in text_lower for word in ["不确定", "可能", "也许", "不太清楚"]):
            return Intent.UNCERTAIN
        
        # 默认为介绍
        return Intent.INTRODUCE
    
    @classmethod
    def get_control_params(cls, intent: Intent) -> Dict:
        """根据意图获取控制参数"""
        return cls.INTENT_MAPPING.get(intent, cls.INTENT_MAPPING[Intent.INTRODUCE])
    
    @classmethod
    def build_control_json(
        cls,
        text: str,
        intent: Optional[Intent] = None,
        duration: Optional[float] = None
    ) -> Dict:
        """
        构建完整的Control JSON
        
        Args:
            text: 讲解文本
            intent: 意图（如果为None则自动检测）
            duration: 预估时长（秒）
        """
        if intent is None:
            intent = cls.detect_intent(text)
        
        params = cls.get_control_params(intent)
        
        # 估算时长（如果未提供）
        if duration is None:
            # 简单估算：中文约2.5字/秒，英文约3词/秒
            char_count = len(text)
            duration = char_count / 2.5 * params["prosody"]["speed"]
        
        control_json = {
            "text": text,
            "intent": intent.value,
            "prosody": params["prosody"],
            "expressions": [
                {
                    "timestamp": 0.0,
                    "type": params["facial_expression"],
                    "intensity": 0.8
                },
                {
                    "timestamp": duration * 0.8,
                    "type": "neutral",
                    "intensity": 0.5
                }
            ],
            "gestures": [
                {
                    "timestamp": 0.5,
                    "action": params["gesture"],
                    "duration": min(2.0, duration * 0.3)
                }
            ]
        }
        
        return control_json

# 使用示例
if __name__ == "__main__":
    mapper = IntentMapper()
    
    # 测试不同意图
    texts = [
        "欢迎来到香港科技大学！",
        "这座建筑是李兆基商学大楼，建于1994年。",
        "请注意，图书馆晚上11点关闭。",
        "你做得很好，继续探索吧！",
        "这个问题我不太确定，让我查一下。"
    ]
    
    for text in texts:
        control = mapper.build_control_json(text)
        print(f"\n文本: {text}")
        print(f"意图: {control['intent']}")
        print(f"手势: {control['gestures'][0]['action']}")
```

---

## 轻量化手势生成方案

### 方案核心：只生成3个额外手势

由于**EMO已原生支持**：
- ✅ Nod（点头）
- ✅ Shake Head（摇头）

我们**只需额外生成**：
- 🔨 Wave（挥手）
- 🔨 Present（展示手势）
- 🔨 Shrug（耸肩）

### 步骤1: 使用ControlNet生成手势关键帧

创建 `backend/gesture_generation/generate_3_gestures.py`:

```python
import os
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from PIL import Image
import torch
import cv2
import numpy as np

class MinimalGestureGenerator:
    """
    轻量化手势生成器
    只生成3个额外手势：wave, present, shrug
    """
    
    def __init__(
        self,
        base_model="runwayml/stable-diffusion-v1-5",  # 使用SD1.5，更轻量
        lora_path="path/to/your/lora.safetensors"
    ):
        # 加载ControlNet（OpenPose）
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_openpose",
            torch_dtype=torch.float16
        )
        
        # 加载Pipeline
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base_model,
            controlnet=controlnet,
            torch_dtype=torch.float16,
            safety_checker=None
        ).to("cuda")
        
        # 加载LoRA
        self.pipe.load_lora_weights(lora_path)
        
        # 启用优化
        self.pipe.enable_xformers_memory_efficient_attention()
        self.pipe.enable_vae_slicing()
    
    def load_pose_skeleton(self, pose_json_path: str, img_size=(512, 768)):
        """
        从JSON加载pose骨架，转换为图像
        """
        import json
        with open(pose_json_path, 'r') as f:
            pose_data = json.load(f)
        
        # 创建空白画布
        canvas = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
        
        # 绘制骨架（简化版）
        keypoints = pose_data['keypoints']
        
        # OpenPose连接
        connections = [
            [0, 1], [1, 2], [2, 3], [3, 4],  # 右臂
            [1, 5], [5, 6], [6, 7],           # 左臂
            [1, 8], [8, 9], [9, 10],          # 右腿
            [1, 11], [11, 12], [12, 13],      # 左腿
        ]
        
        for connection in connections:
            try:
                pt1 = tuple(map(int, keypoints[connection[0]][:2]))
                pt2 = tuple(map(int, keypoints[connection[1]][:2]))
                cv2.line(canvas, pt1, pt2, (255, 255, 255), 2)
            except:
                pass
        
        return Image.fromarray(canvas)
    
    def generate_gesture(
        self,
        gesture_name: str,
        pose_skeleton: Image.Image,
        output_path: str,
        seed: int = 42
    ):
        """
        生成单个手势的静态图像
        """
        generator = torch.Generator(device="cuda").manual_seed(seed)
        
        prompt = "professional tour guide, full body, standing, high quality, detailed"
        negative_prompt = "blurry, low quality, distorted, sitting, cropped"
        
        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=pose_skeleton,
            num_inference_steps=20,  # 减少步数以加快速度
            guidance_scale=7.5,
            generator=generator,
            height=768,
            width=512
        ).images[0]
        
        image.save(output_path)
        return output_path
    
    def generate_all_3_gestures(self, output_dir: str = "gesture_frames"):
        """
        生成3个额外手势
        """
        os.makedirs(output_dir, exist_ok=True)
        
        gestures = ["wave", "present", "shrug"]
        
        for gesture in gestures:
            print(f"Generating {gesture}...")
            
            # 加载预定义的pose骨架
            pose_skeleton = self.load_pose_skeleton(f"poses/{gesture}.json")
            
            # 生成手势图像
            output_path = os.path.join(output_dir, f"{gesture}.png")
            self.generate_gesture(gesture, pose_skeleton, output_path)
            
            print(f"✓ {gesture} saved to {output_path}")
        
        print("All 3 gestures generated!")

# 运行生成
if __name__ == "__main__":
    generator = MinimalGestureGenerator(
        lora_path="models/avatar_lora.safetensors"
    )
    
    generator.generate_all_3_gestures()
```

### 步骤2: 创建预定义Pose骨架

创建 `poses/wave.json`:

```json
{
  "name": "wave",
  "description": "挥手欢迎",
  "keypoints": [
    [256, 80, 1.0],   // 0: 鼻子
    [256, 130, 1.0],  // 1: 颈部
    [230, 150, 1.0],  // 2: 右肩
    [200, 120, 1.0],  // 3: 右肘（抬起）
    [180, 90, 1.0],   // 4: 右手（挥手位置）
    [282, 150, 1.0],  // 5: 左肩
    [300, 220, 1.0],  // 6: 左肘
    [310, 280, 1.0],  // 7: 左手
    [240, 300, 1.0],  // 8: 右臀
    [240, 450, 1.0],  // 9: 右膝
    [240, 600, 1.0],  // 10: 右脚踝
    [272, 300, 1.0],  // 11: 左臀
    [272, 450, 1.0],  // 12: 左膝
    [272, 600, 1.0],  // 13: 左脚踝
    [246, 70, 1.0],   // 14: 右眼
    [266, 70, 1.0],   // 15: 左眼
    [236, 75, 1.0],   // 16: 右耳
    [276, 75, 1.0]    // 17: 左耳
  ]
}
```

创建 `poses/present.json`:

```json
{
  "name": "present",
  "description": "展示手势（单手指向侧面）",
  "keypoints": [
    [256, 80, 1.0],
    [256, 130, 1.0],
    [230, 150, 1.0],
    [200, 180, 1.0],
    [150, 180, 1.0],  // 右手向右侧伸展
    [282, 150, 1.0],
    [300, 220, 1.0],
    [310, 280, 1.0],
    [240, 300, 1.0],
    [240, 450, 1.0],
    [240, 600, 1.0],
    [272, 300, 1.0],
    [272, 450, 1.0],
    [272, 600, 1.0],
    [246, 70, 1.0],
    [266, 70, 1.0],
    [236, 75, 1.0],
    [276, 75, 1.0]
  ]
}
```

创建 `poses/shrug.json`:

```json
{
  "name": "shrug",
  "description": "耸肩（不确定）",
  "keypoints": [
    [256, 80, 1.0],
    [256, 130, 1.0],
    [230, 140, 1.0],  // 右肩抬高
    [220, 200, 1.0],
    [220, 240, 1.0],  // 双手摊开
    [282, 140, 1.0],  // 左肩抬高
    [292, 200, 1.0],
    [292, 240, 1.0],
    [240, 300, 1.0],
    [240, 450, 1.0],
    [240, 600, 1.0],
    [272, 300, 1.0],
    [272, 450, 1.0],
    [272, 600, 1.0],
    [246, 70, 1.0],
    [266, 70, 1.0],
    [236, 75, 1.0],
    [276, 75, 1.0]
  ]
}
```

---

## 视频合成优化方案

### 核心流程（基于Figure 1）

创建 `backend/video_synthesis/optimized_pipeline.py`:

```python
import os
import asyncio
from pathlib import Path
import subprocess
import json

class OptimizedVideoPipeline:
    """
    轻量化视频生成Pipeline
    基于Figure 1的工作流程
    """
    
    def __init__(
        self,
        avatar_base_path: str,
        gesture_library_dir: str = "gesture_library"
    ):
        self.avatar_base = avatar_base_path
        self.gesture_lib = gesture_library_dir
        
        # 预加载手势库
        self.gesture_videos = {
            "wave": os.path.join(gesture_library_dir, "wave.mp4"),
            "present": os.path.join(gesture_library_dir, "present.mp4"),
            "shrug": os.path.join(gesture_library_dir, "shrug.mp4"),
            "nod": "EMO_NATIVE",        # EMO原生支持
            "shake_head": "EMO_NATIVE"  # EMO原生支持
        }
    
    async def generate_video(
        self,
        control_json: dict,
        output_path: str
    ):
        """
        完整视频生成流程
        """
        # Step 1: TTS生成音频
        audio_path = await self._generate_audio(control_json)
        
        # Step 2: EMO生成面部动画（包含lip-sync和表情）
        face_video_path = await self._generate_face_with_emo(
            audio_path,
            control_json
        )
        
        # Step 3: 处理手势
        gesture_action = control_json["gestures"][0]["action"]
        
        if self.gesture_videos[gesture_action] == "EMO_NATIVE":
            # EMO已经生成了手势，直接使用face_video
            final_video = face_video_path
        else:
            # 需要叠加额外手势
            gesture_video = self.gesture_videos[gesture_action]
            final_video = await self._compose_gesture(
                face_video_path,
                gesture_video,
                output_path
            )
        
        return final_video
    
    async def _generate_audio(self, control_json: dict) -> str:
        """使用Edge TTS生成音频（免费且高质量）"""
        import edge_tts
        
        text = control_json["text"]
        prosody = control_json["prosody"]
        
        # 构建SSML
        rate = f"+{int((prosody['speed'] - 1.0) * 100)}%"
        pitch = f"+{int((prosody['pitch'] - 1.0) * 50)}%"
        
        audio_path = "temp_audio.mp3"
        
        communicate = edge_tts.Communicate(
            text,
            voice="zh-CN-XiaoxiaoNeural",
            rate=rate,
            pitch=pitch
        )
        await communicate.save(audio_path)
        
        return audio_path
    
    async def _generate_face_with_emo(
        self,
        audio_path: str,
        control_json: dict
    ) -> str:
        """
        使用EMO生成面部动画
        EMO会自动处理：lip-sync + facial expression + 点头/摇头
        """
        # 这里调用EMO的推理接口
        # EMO GitHub: https://github.com/HumanAIGC/EMO
        
        output_video = "temp_face_emo.mp4"
        
        # EMO推理命令（简化）
        cmd = f"""
        python emo/inference.py \
          --reference_image {self.avatar_base} \
          --audio_path {audio_path} \
          --output_path {output_video} \
          --expression_scale 1.0
        """
        
        subprocess.run(cmd, shell=True, check=True)
        
        return output_video
    
    async def _compose_gesture(
        self,
        face_video: str,
        gesture_video: str,
        output_path: str
    ) -> str:
        """
        合成面部视频和手势视频
        策略：手势视频作为背景，面部视频叠加在上半部分
        """
        cmd = f"""
        ffmpeg -i {gesture_video} -i {face_video} \
          -filter_complex "[1:v]scale=512:768[face];[0:v][face]overlay=x=(W-w)/2:y=0" \
          -c:v libx264 -preset fast -crf 23 \
          {output_path}
        """
        
        subprocess.run(cmd, shell=True, check=True)
        
        return output_path

# 使用示例
async def main():
    pipeline = OptimizedVideoPipeline(
        avatar_base_path="models/avatar_base.png",
        gesture_library_dir="gesture_library"
    )
    
    control_json = {
        "text": "欢迎来到香港科技大学！",
        "intent": "greeting",
        "prosody": {"speed": 1.1, "pitch": 1.1, "emotion": "enthusiastic"},
        "expressions": [{"timestamp": 0.0, "type": "smile", "intensity": 0.8}],
        "gestures": [{"timestamp": 0.5, "action": "wave", "duration": 2.0}]
    }
    
    video_path = await pipeline.generate_video(
        control_json,
        output_path="output/final_video.mp4"
    )
    
    print(f"Video generated: {video_path}")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 手势库生成脚本（neutral + action + neutral 插帧）

创建 `scripts/build_gesture_library.py`:

```python
import cv2
import numpy as np
import os
from pathlib import Path

class GestureLibraryBuilder:
    """
    构建手势库：neutral + action + neutral + 插帧
    """
    
    def __init__(self, fps=30):
        self.fps = fps
    
    def create_gesture_video(
        self,
        neutral_frame_path: str,
        action_frame_path: str,
        output_video_path: str,
        action_duration: float = 2.0
    ):
        """
        创建: neutral(0.5s) -> action(2.0s) -> neutral(0.5s)
        总时长: 3秒
        """
        # 加载帧
        neutral_frame = cv2.imread(neutral_frame_path)
        action_frame = cv2.imread(action_frame_path)
        
        height, width = neutral_frame.shape[:2]
        
        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, self.fps, (width, height))
        
        # 计算帧数
        neutral_frames_start = int(0.5 * self.fps)   # 0.5秒
        action_frames = int(action_duration * self.fps)  # 2.0秒
        neutral_frames_end = int(0.5 * self.fps)     # 0.5秒
        
        # 1. neutral开始（0.5s）
        for _ in range(neutral_frames_start):
            out.write(neutral_frame)
        
        # 2. 插帧 neutral -> action
        transition_frames = int(0.3 * self.fps)  # 0.3秒过渡
        for i in range(transition_frames):
            alpha = i / transition_frames
            blended = cv2.addWeighted(neutral_frame, 1-alpha, action_frame, alpha, 0)
            out.write(blended)
        
        # 3. action主体（保持action姿态）
        for _ in range(action_frames - 2 * transition_frames):
            out.write(action_frame)
        
        # 4. 插帧 action -> neutral
        for i in range(transition_frames):
            alpha = i / transition_frames
            blended = cv2.addWeighted(action_frame, 1-alpha, neutral_frame, alpha, 0)
            out.write(blended)
        
        # 5. neutral结束（0.5s）
        for _ in range(neutral_frames_end):
            out.write(neutral_frame)
        
        out.release()
        print(f"✓ Generated {output_video_path}")
    
    def build_all_gestures(
        self,
        neutral_frame: str,
        gesture_frames_dir: str,
        output_dir: str
    ):
        """构建完整的手势库"""
        os.makedirs(output_dir, exist_ok=True)
        
        gestures = ["wave", "present", "shrug"]
        
        for gesture in gestures:
            action_frame = os.path.join(gesture_frames_dir, f"{gesture}.png")
            output_video = os.path.join(output_dir, f"{gesture}.mp4")
            
            self.create_gesture_video(
                neutral_frame,
                action_frame,
                output_video,
                action_duration=2.0
            )
        
        print("Gesture library built successfully!")

# 使用
if __name__ == "__main__":
    builder = GestureLibraryBuilder(fps=30)
    
    builder.build_all_gestures(
        neutral_frame="gesture_frames/neutral.png",
        gesture_frames_dir="gesture_frames",
        output_dir="gesture_library"
    )
```

---

## GPU资源优化配置

创建 `config/gpu_optimization.yaml`:

```yaml
# 轻量化GPU配置

models:
  # 使用SD1.5而不是SDXL（节省约50%显存）
  stable_diffusion:
    model_id: "runwayml/stable-diffusion-v1-5"
    torch_dtype: "float16"  # 半精度
    enable_xformers: true
    enable_vae_slicing: true
    enable_attention_slicing: true
  
  # LLM使用API而不是本地部署
  llm:
    provider: "openai"  # 或 anthropic
    model: "gpt-4o-mini"  # 更便宜的模型
    # 备选：使用Qwen-7B本地部署（如果需要）
  
  # VLM使用API
  vlm:
    provider: "openai"
    model: "gpt-4o-mini"
  
  # TTS使用Edge TTS（免费，无GPU需求）
  tts:
    provider: "edge_tts"
    voice: "zh-CN-XiaoxiaoNeural"
  
  # EMO配置
  emo:
    model_path: "path/to/emo/checkpoint"
    resolution: [512, 768]  # 较小分辨率
    inference_steps: 20  # 减少步数

optimization:
  # 批处理大小
  batch_size: 1
  
  # 梯度累积
  gradient_accumulation_steps: 1
  
  # 混合精度
  mixed_precision: "fp16"
  
  # GPU内存管理
  max_memory:
    cuda:0: "22GB"  # 根据你的GPU调整
```

---

## HKUST知识库构建（非常简单！）

### 方案：使用爬虫 + 人工整理 + Vector Database

创建 `scripts/build_hkust_knowledge.py`:

```python
import json
import requests
from bs4 import BeautifulSoup

class HKUSTKnowledgeBuilder:
    """
    香港科技大学知识库构建器
    数据来源：HKUST官网 + 维基百科 + 人工整理
    """
    
    def __init__(self):
        self.knowledge = {
            "buildings": [],
            "landmarks": [],
            "history": {},
            "facilities": [],
            "programs": [],
            "faqs": []
        }
    
    def scrape_hkust_website(self):
        """
        爬取HKUST官网基本信息
        """
        # HKUST About页面
        url = "https://hkust.edu.hk/about"
        # ... 爬虫逻辑
        pass
    
    def add_manual_data(self):
        """
        添加人工整理的核心数据
        """
        # 主要建筑（可从谷歌地图/校园地图获取）
        self.knowledge["buildings"] = [
            {
                "name": "李兆基商学大楼",
                "name_en": "Lee Shau Kee Business Building",
                "code": "LSK",
                "description": "商学院主楼，包含教室、演讲厅和研讨室",
                "location": "中央校园",
                "coordinates": [22.3364, 114.2655],
                "year_built": 1991,
                "features": ["演讲厅", "案例研讨室", "金融实验室"],
                "fun_fact": "以香港企业家李兆基命名"
            },
            {
                "name": "大学图书馆",
                "name_en": "HKUST Library",
                "code": "LIB",
                "description": "藏书超过70万册，提供24小时学习空间",
                "location": "中央校园",
                "coordinates": [22.3366, 114.2647],
                "year_built": 1991,
                "features": ["24小时学习区", "小组讨论室", "数字资源中心"],
                "fun_fact": "馆内可欣赏海景"
            },
            {
                "name": "邵逸夫演讲厅",
                "name_en": "Shaw Auditorium",
                "code": "LTA",
                "description": "可容纳1200人的大型演讲厅",
                "location": "演讲厅区域",
                "features": ["大型讲座", "毕业典礼", "文艺演出"]
            }
            # ... 可继续添加更多建筑
        ]
        
        # 地标
        self knowledge["landmarks"] = [
            {
                "name": "红鸟",
                "name_en": "Red Bird",
                "type": "sculpture",
                "description": "校园标志性红色雕塑，是师生常见的集合地点",
                "location": "Piazza广场",
                "photo_spot": True,
                "significance": "校园文化象征，迎新活动地点"
            },
            {
                "name": "海景台",
                "name_en": "Seaside Platform",
                "description": "可俯瞰清水湾和西贡的观景平台",
                "location": "靠海位置",
                "best_visit_time": "日落时分",
                "view": "清水湾、西贡海域",
                "activities": ["休息", "拍照", "学习"]
            }
        ]
        
        # 历史与成就
        self.knowledge["history"] = {
            "founded": 1991,
            "founder": "香港政府",
            "motto": "求进，求新，创未来",
            "motto_en": "Hands on the present to reach the future",
            "key_facts": [
                "香港第三所大学，也是最年轻的",
                "成立仅30年即跻身全球顶尖大学",
                "2024年QS世界大学排名第60位",
                "以科技和商科著称",
                "培养了大疆创新创始人汪滔等杰出校友"
            ],
            "achievements": [
                "亚洲最佳商学院之一",
                "工程学科全球排名前30",
                "多位教授获选中国科学院/工程院院士",
                "超过100家学生创业公司"
            ]
        }
        
        # 常见问题
        self.knowledge["faqs"] = [
            {
                "question": "图书馆开放时间是？",
                "answer": "图书馆提供24小时学习空间。主要服务台周一至周五8:30-22:00，周末9:00-18:00开放。"
            },
            {
                "question": "校园内有餐厅吗？",
                "answer": "有多个食堂和餐厅，包括东亚堂、西亚堂、Subway、Starbucks等，提供中西式餐饮。"
            },
            {
                "question": "如何到达科大？",
                "answer": "可搭乘港铁到彩虹站，再转乘91M/91路巴士；或到坑口站转乘11M/11路巴士。校园也提供穿梭巴士服务。"
            },
            {
                "question": "科大有什么特色项目？",
                "answer": "科大以STEM教育著称，商学院的EMBA项目全球排名第一，工学院的机器人与人工智能研究处于领先地位。"
            }
        ]
    
    def save_knowledge_base(self, output_file="knowledge_base/hkust_info.json"):
        """保存知识库"""
        import os
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.knowledge, f, ensure_ascii=False, indent=2)
        
        print(f"✓ Knowledge base saved to {output_file}")
    
    def build(self):
        """构建完整知识库"""
        print("Building HKUST knowledge base...")
        
        # 1. 人工添加核心数据（最重要）
        self.add_manual_data()
        
        # 2. 可选：爬取官网补充
        # self.scrape_hkust_website()
        
        # 3. 保存
        self.save_knowledge_base()
        
        print("Knowledge base build complete!")
        print(f"- Buildings: {len(self.knowledge['buildings'])}")
        print(f"- Landmarks: {len(self.knowledge['landmarks'])}")
        print(f"- FAQs: {len(self.knowledge['faqs'])}")

# 使用
if __name__ == "__main__":
    builder = HKUSTKnowledgeBuilder()
    builder.build()
```

### 知识库扩展建议

知识库**非常容易扩展**：

1. **初期（MVP）**：人工整理10-20个核心地点 + 10个FAQ（1-2天完成）
2. **中期**：爬取HKUST官网补充详细信息（1周）
3. **长期**：用户反馈不断完善（持续迭代）

**数据来源**：
- ✅ HKUST官网：https://hkust.edu.hk
- ✅ 校园地图：https://pathadvisor.ust.hk
- ✅ 维基百科
- ✅ YouTube校园导览视频
- ✅ 在校学生访谈

---

## 完整开发时间线（轻量化版）

| 阶段 | 任务 | 时间 | GPU需求 |
|------|------|------|---------|
| Week 1 | 环境搭建 + Avatar LoRA训练 | 1周 | 1x RTX 3090 |
| Week 2 | 生成3个手势 + 构建手势库 | 3天 | 1x RTX 3090 |
| Week 2-3 | Intent映射 + 知识库构建 | 4天 | 无 |
| Week 3-4 | EMO集成 + 视频Pipeline | 1周 | 1x RTX 3090 |
| Week 4-5 | 后端API + 前端UI | 1周 | 无 |
| Week 5-6 | 测试优化 + 部署 | 1周 | 1x RTX 3090 |

**总计：6周，单卡RTX 3090即可完成！**

---

## 总结：关键优化点

### ✅ 已优化
1. **固定Intent映射** - 避免随机性，行为可控
2. **只生成3个额外手势** - EMO已支持点头/摇头
3. **使用SD1.5代替SDXL** - 节省50%显存
4. **LLM/VLM用API** - 避免本地部署大模型
5. **Edge TTS** - 免费且高质量
6. **预生成手势库** - 避免实时生成
7. **知识库简化** - 人工整理核心数据即可

### 🎯 GPU需求
- **训练阶段**：1x RTX 3090 (24GB)
- **推理阶段**：1x RTX 3080 (10GB) 足够

### 📊 成本估算
- **GPU云服务**：约$1-2/小时（训练时）
- **API调用**（GPT-4o-mini）：约$0.01/次请求
- **存储**：约$50/月（1TB）

**非常可行！**







