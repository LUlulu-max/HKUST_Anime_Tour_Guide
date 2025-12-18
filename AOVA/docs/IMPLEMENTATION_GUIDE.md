# AOVA 实现指南

## 开发路线图

### Phase 0: 环境准备（1-2周）

#### 硬件要求
- **GPU**: NVIDIA RTX 3090/4090 或更高（至少24GB VRAM）
- **CPU**: 16核以上
- **RAM**: 64GB以上
- **存储**: 2TB SSD（用于模型和素材）

#### 软件环境
```bash
# 操作系统
Ubuntu 22.04 LTS 或 Windows 11 + WSL2

# CUDA环境
CUDA 11.8 或 12.1
cuDNN 8.9+

# Python环境
Python 3.10+
```

#### 基础工具安装
```bash
# 1. 安装Anaconda/Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 2. 创建虚拟环境
conda create -n aova python=3.10
conda activate aova

# 3. 安装PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 4. 安装ComfyUI
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
pip install -r requirements.txt

# 5. 安装ControlNet节点
cd custom_nodes
git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git
cd comfyui_controlnet_aux
pip install -r requirements.txt
```

---

### Phase 1: Avatar Generation（2-3周）

#### Step 1.1: 搭建Stable Diffusion训练环境

```bash
# 安装kohya-ss训练脚本
git clone https://github.com/kohya-ss/sd-scripts.git
cd sd-scripts
pip install -r requirements.txt

# 下载基础模型
# Stable Diffusion 1.5
wget https://huggingface.co/runwayml/stable-diffusion-v1-5/resolve/main/v1-5-pruned.safetensors

# 或者 Stable Diffusion XL
wget https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors
```

#### Step 1.2: 数据预处理模块

创建 `backend/avatar_generation/preprocess.py`:

```python
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image
import os

class ImagePreprocessor:
    def __init__(self):
        self.face_app = FaceAnalysis(
            name='buffalo_l',
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.face_app.prepare(ctx_id=0, det_size=(640, 640))
    
    def process_images(self, image_paths, output_dir):
        """
        处理上传的图片：人脸检测、对齐、裁剪
        """
        processed_images = []
        
        for img_path in image_paths:
            img = cv2.imread(img_path)
            
            # 人脸检测
            faces = self.face_app.get(img)
            
            if len(faces) == 0:
                print(f"No face detected in {img_path}")
                continue
            
            # 选择最大的人脸
            face = sorted(faces, key=lambda x: x.bbox[2] * x.bbox[3], reverse=True)[0]
            
            # 人脸对齐
            aligned_img = self.align_face(img, face)
            
            # 质量评估
            quality_score = self.assess_quality(aligned_img)
            
            if quality_score > 0.6:  # 质量阈值
                output_path = os.path.join(output_dir, os.path.basename(img_path))
                cv2.imwrite(output_path, aligned_img)
                processed_images.append({
                    'path': output_path,
                    'quality': quality_score
                })
        
        return processed_images
    
    def align_face(self, img, face):
        """人脸对齐到标准位置"""
        # 获取关键点
        kps = face.kps
        
        # 参考关键点（眼睛位置）
        ref_pts = np.array([
            [38.2946, 51.6963],
            [73.5318, 51.5014]
        ], dtype=np.float32)
        
        # 计算变换矩阵
        src_pts = kps[:2].astype(np.float32)
        tform = cv2.estimateAffinePartial2D(src_pts, ref_pts)[0]
        
        # 应用变换
        aligned = cv2.warpAffine(img, tform, (112, 112))
        
        return aligned
    
    def assess_quality(self, img):
        """评估图片质量：清晰度、光照等"""
        # 拉普拉斯算子计算清晰度
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 光照评估
        brightness = np.mean(gray)
        
        # 综合评分
        quality = min(sharpness / 1000.0, 1.0) * 0.7 + (1 - abs(brightness - 128) / 128) * 0.3
        
        return quality
```

#### Step 1.3: LoRA训练脚本

创建 `backend/avatar_generation/train_lora.py`:

```python
import subprocess
import json
import os

class LoRATrainer:
    def __init__(self, base_model_path, output_dir):
        self.base_model_path = base_model_path
        self.output_dir = output_dir
    
    def prepare_dataset(self, processed_images, concept_name="hkust_guide"):
        """
        准备训练数据集
        """
        dataset_dir = os.path.join(self.output_dir, "dataset")
        img_dir = os.path.join(dataset_dir, f"10_{concept_name}")
        os.makedirs(img_dir, exist_ok=True)
        
        # 复制图片到训练目录
        for idx, img_info in enumerate(processed_images):
            src = img_info['path']
            dst = os.path.join(img_dir, f"{concept_name}_{idx}.png")
            os.system(f"cp {src} {dst}")
        
        return dataset_dir
    
    def train(self, dataset_dir, config):
        """
        启动LoRA训练
        """
        train_cmd = f"""
        accelerate launch --num_cpu_threads_per_process=2 \
          train_network.py \
          --pretrained_model_name_or_path={self.base_model_path} \
          --train_data_dir={dataset_dir} \
          --output_dir={self.output_dir}/lora_output \
          --output_name=hkust_guide_lora \
          --network_module=networks.lora \
          --network_dim={config.get('network_dim', 32)} \
          --network_alpha={config.get('network_alpha', 16)} \
          --learning_rate={config.get('lr', 1e-4)} \
          --max_train_steps={config.get('steps', 1000)} \
          --train_batch_size=1 \
          --save_every_n_steps=100 \
          --mixed_precision="fp16" \
          --save_precision="fp16" \
          --seed=42 \
          --cache_latents \
          --optimizer_type="AdamW8bit" \
          --xformers
        """
        
        # 执行训练
        result = subprocess.run(train_cmd, shell=True, capture_output=True, text=True)
        
        return {
            'success': result.returncode == 0,
            'output': result.stdout,
            'error': result.stderr
        }
```

#### Step 1.4: 基础形象生成

创建 `backend/avatar_generation/generate_base_avatar.py`:

```python
import torch
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file

class AvatarGenerator:
    def __init__(self, base_model_path, lora_path):
        self.pipe = StableDiffusionPipeline.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            safety_checker=None
        ).to("cuda")
        
        # 加载LoRA权重
        self.load_lora(lora_path)
    
    def load_lora(self, lora_path):
        """加载LoRA权重"""
        lora_weights = load_file(lora_path)
        self.pipe.unet.load_state_dict(lora_weights, strict=False)
    
    def generate_base_avatar(self, prompt, negative_prompt, seed=42):
        """
        生成基础数字人形象
        """
        generator = torch.Generator(device="cuda").manual_seed(seed)
        
        # 优化的prompt
        full_prompt = f"""
        {prompt}, hkust_guide,
        professional portrait, neutral expression, 
        front facing, soft lighting, high quality,
        8k, detailed, photorealistic
        """
        
        full_negative = f"""
        {negative_prompt},
        side view, smiling, laughing, closed eyes,
        blurry, low quality, distorted, ugly
        """
        
        # 生成图像
        image = self.pipe(
            prompt=full_prompt,
            negative_prompt=full_negative,
            num_inference_steps=50,
            guidance_scale=7.5,
            generator=generator,
            height=768,
            width=512
        ).images[0]
        
        return image, seed

# 使用示例
if __name__ == "__main__":
    generator = AvatarGenerator(
        base_model_path="models/sd15/v1-5-pruned.safetensors",
        lora_path="output/lora_output/hkust_guide_lora.safetensors"
    )
    
    avatar, seed = generator.generate_base_avatar(
        prompt="young asian female, professional tour guide, business casual outfit",
        negative_prompt="",
        seed=42
    )
    
    avatar.save("avatar_base.png")
```

---

### Phase 2: Pose Control（2周）

#### Step 2.1: 安装DWPose（更准确的姿态检测）

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/IDEA-Research/DWPose.git
cd DWPose
pip install -r requirements.txt

# 下载模型
mkdir -p models
cd models
wget https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx
```

#### Step 2.2: 创建Pose模板库

创建 `backend/pose_control/create_pose_library.py`:

```python
import json
import numpy as np
import cv2

class PoseLibraryCreator:
    def __init__(self):
        self.pose_keypoints = 18  # OpenPose格式
    
    def create_pose_template(self, name, keypoints, description=""):
        """
        创建一个姿态模板
        keypoints: 18个关键点的坐标 [[x, y, confidence], ...]
        """
        template = {
            "name": name,
            "description": description,
            "keypoints": keypoints,
            "metadata": {
                "format": "openpose",
                "version": "1.0",
                "num_keypoints": len(keypoints)
            }
        }
        return template
    
    def save_template(self, template, output_path):
        """保存姿态模板为JSON"""
        with open(output_path, 'w') as f:
            json.dump(template, f, indent=2)
    
    def visualize_pose(self, keypoints, img_size=(512, 768)):
        """可视化姿态骨架"""
        canvas = np.zeros((img_size[1], img_size[0], 3), dtype=np.uint8)
        
        # OpenPose连接关系
        connections = [
            [0, 1], [1, 2], [2, 3], [3, 4],  # 头部到右臂
            [1, 5], [5, 6], [6, 7],           # 左臂
            [1, 8], [8, 9], [9, 10],          # 右腿
            [1, 11], [11, 12], [12, 13],      # 左腿
            [0, 14], [0, 15], [14, 16], [15, 17]  # 面部
        ]
        
        # 绘制骨架
        for connection in connections:
            pt1 = tuple(map(int, keypoints[connection[0]][:2]))
            pt2 = tuple(map(int, keypoints[connection[1]][:2]))
            cv2.line(canvas, pt1, pt2, (0, 255, 0), 2)
        
        # 绘制关键点
        for kp in keypoints:
            pt = tuple(map(int, kp[:2]))
            cv2.circle(canvas, pt, 4, (0, 0, 255), -1)
        
        return canvas

# 预定义常用姿态
def create_default_poses():
    """创建默认的导游姿态库"""
    creator = PoseLibraryCreator()
    
    # 1. 欢迎姿态（双手打开）
    welcome_pose = [
        [256, 100, 1.0],  # 鼻子
        [256, 150, 1.0],  # 颈部
        [256, 200, 1.0],  # 右肩
        [200, 300, 1.0],  # 右肘
        [150, 400, 1.0],  # 右手
        [312, 200, 1.0],  # 左肩
        [362, 300, 1.0],  # 左肘
        [400, 400, 1.0],  # 左手
        # ... 其他关键点
    ]
    
    welcome_template = creator.create_pose_template(
        "welcome",
        welcome_pose,
        "欢迎手势，双臂打开表示欢迎"
    )
    
    creator.save_template(welcome_template, "poses/welcome.json")
    
    # 2. 指向右侧
    pointing_right_pose = [
        [256, 100, 1.0],
        [256, 150, 1.0],
        [256, 200, 1.0],
        [300, 250, 1.0],
        [350, 250, 1.0],  # 右手指向右侧
        # ...
    ]
    
    # ... 创建更多姿态
    
    return True

if __name__ == "__main__":
    create_default_poses()
```

#### Step 2.3: ComfyUI工作流配置

创建 `workflows/pose_control_workflow.json`:

```json
{
  "1": {
    "class_type": "CheckpointLoaderSimple",
    "inputs": {
      "ckpt_name": "v1-5-pruned.safetensors"
    }
  },
  "2": {
    "class_type": "LoraLoader",
    "inputs": {
      "lora_name": "hkust_guide_lora.safetensors",
      "strength_model": 1.0,
      "strength_clip": 1.0,
      "model": ["1", 0],
      "clip": ["1", 1]
    }
  },
  "3": {
    "class_type": "LoadImage",
    "inputs": {
      "image": "pose_skeleton.png"
    }
  },
  "4": {
    "class_type": "ControlNetLoader",
    "inputs": {
      "control_net_name": "control_v11p_sd15_openpose.pth"
    }
  },
  "5": {
    "class_type": "ControlNetApply",
    "inputs": {
      "strength": 1.0,
      "conditioning": ["6", 0],
      "control_net": ["4", 0],
      "image": ["3", 0]
    }
  },
  "6": {
    "class_type": "CLIPTextEncode",
    "inputs": {
      "text": "hkust_guide, professional, front facing, high quality",
      "clip": ["2", 1]
    }
  },
  "7": {
    "class_type": "KSampler",
    "inputs": {
      "seed": 42,
      "steps": 30,
      "cfg": 8.0,
      "sampler_name": "euler_a",
      "scheduler": "normal",
      "denoise": 1.0,
      "model": ["2", 0],
      "positive": ["5", 0],
      "negative": ["8", 0],
      "latent_image": ["9", 0]
    }
  },
  "8": {
    "class_type": "CLIPTextEncode",
    "inputs": {
      "text": "low quality, blurry, distorted",
      "clip": ["2", 1]
    }
  },
  "9": {
    "class_type": "EmptyLatentImage",
    "inputs": {
      "width": 512,
      "height": 768,
      "batch_size": 1
    }
  },
  "10": {
    "class_type": "VAEDecode",
    "inputs": {
      "samples": ["7", 0],
      "vae": ["1", 2]
    }
  },
  "11": {
    "class_type": "SaveImage",
    "inputs": {
      "filename_prefix": "pose_controlled_",
      "images": ["10", 0]
    }
  }
}
```

#### Step 2.4: 自动化生成脚本

创建 `backend/pose_control/generate_gesture_frames.py`:

```python
import requests
import json
import time
import os

class ComfyUIClient:
    def __init__(self, server_url="http://127.0.0.1:8188"):
        self.server_url = server_url
    
    def queue_prompt(self, workflow):
        """向ComfyUI提交工作流"""
        payload = {"prompt": workflow}
        response = requests.post(f"{self.server_url}/prompt", json=payload)
        return response.json()
    
    def get_history(self, prompt_id):
        """获取生成历史"""
        response = requests.get(f"{self.server_url}/history/{prompt_id}")
        return response.json()
    
    def generate_with_pose(self, pose_image_path, seed=42):
        """
        使用指定的pose图像生成动作帧
        """
        # 加载工作流模板
        with open("workflows/pose_control_workflow.json", 'r') as f:
            workflow = json.load(f)
        
        # 修改参数
        workflow["3"]["inputs"]["image"] = pose_image_path
        workflow["7"]["inputs"]["seed"] = seed
        
        # 提交任务
        result = self.queue_prompt(workflow)
        prompt_id = result['prompt_id']
        
        # 等待完成
        while True:
            history = self.get_history(prompt_id)
            if prompt_id in history:
                break
            time.sleep(1)
        
        # 获取输出图片
        outputs = history[prompt_id]['outputs']
        image_data = outputs['11']['images'][0]
        
        return image_data

# 批量生成所有姿态的动作帧
def generate_all_gesture_frames():
    client = ComfyUIClient()
    
    pose_library = [
        "poses/welcome.json",
        "poses/pointing_left.json",
        "poses/pointing_right.json",
        "poses/explaining.json",
        "poses/neutral.json"
    ]
    
    for pose_file in pose_library:
        pose_name = os.path.splitext(os.path.basename(pose_file))[0]
        
        # 从JSON生成骨架图像
        # (需要实现 JSON -> PNG 的转换)
        
        # 生成动作帧
        image_data = client.generate_with_pose(f"pose_images/{pose_name}.png")
        
        # 保存
        output_path = f"gesture_frames/{pose_name}.png"
        # 保存逻辑...
        
        print(f"Generated {pose_name}")

if __name__ == "__main__":
    generate_all_gesture_frames()
```

---

### Phase 3: AI Interaction（3-4周）

#### Step 3.1: HKUST知识库构建

创建 `backend/ai_interaction/knowledge_base/hkust_info.json`:

```json
{
  "buildings": [
    {
      "name": "学术大楼 (Academic Building)",
      "code": "LSK",
      "description": "李兆基商学大楼是香港科技大学的标志性建筑之一，主要用于商学院的教学和研究。",
      "features": ["演讲厅", "教室", "研讨室"],
      "location": "中央校园",
      "coordinates": [22.3364, 114.2655]
    },
    {
      "name": "图书馆 (Library)",
      "code": "LIB",
      "description": "大学图书馆提供丰富的学术资源，24小时开放的学习空间，以及先进的数字化设施。",
      "features": ["阅览室", "小组讨论室", "咖啡厅"],
      "location": "中央校园",
      "coordinates": [22.3366, 114.2647]
    }
  ],
  "landmarks": [
    {
      "name": "红鸟 (Red Bird)",
      "description": "大型红色雕塑，是香港科技大学的地标之一，常作为集合点和拍照地点。",
      "location": "Piazza广场",
      "significance": "校园文化象征"
    },
    {
      "name": "海景平台 (Seaside Deck)",
      "description": "可以俯瞰清水湾和西贡海域的观景平台，是校园最美的景点之一。",
      "location": "近海位置",
      "best_time": "日落时分"
    }
  ],
  "history": {
    "founded": 1991,
    "facts": [
      "香港科技大学成立于1991年，是香港最年轻但发展最快的大学之一",
      "在短短30年内，跻身全球顶尖大学行列",
      "以科技和商科著称，培养了众多科技创新人才"
    ]
  },
  "notable_alumni": [
    "大疆创始人汪滔",
    "多位独角兽公司创始人"
  ]
}
```

#### Step 3.2: RAG系统搭建

创建 `backend/ai_interaction/rag_system.py`:

```python
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI
import json

class HKUSTKnowledgeBase:
    def __init__(self, knowledge_file="knowledge_base/hkust_info.json"):
        # 加载知识库
        with open(knowledge_file, 'r', encoding='utf-8') as f:
            self.knowledge = json.load(f)
        
        # 初始化embeddings
        self.embeddings = OpenAIEmbeddings(
            openai_api_key="your-api-key"
        )
        
        # 构建向量数据库
        self.vectorstore = self._build_vectorstore()
    
    def _build_vectorstore(self):
        """将知识库转换为向量数据库"""
        documents = []
        
        # 处理建筑信息
        for building in self.knowledge['buildings']:
            text = f"""
            建筑名称：{building['name']}
            代号：{building['code']}
            描述：{building['description']}
            特色设施：{', '.join(building['features'])}
            位置：{building['location']}
            """
            documents.append(text)
        
        # 处理地标信息
        for landmark in self.knowledge['landmarks']:
            text = f"""
            地标名称：{landmark['name']}
            描述：{landmark['description']}
            位置：{landmark['location']}
            """
            documents.append(text)
        
        # 处理历史信息
        history_text = "\n".join(self.knowledge['history']['facts'])
        documents.append(f"香港科技大学历史：\n{history_text}")
        
        # 创建向量存储
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        splits = text_splitter.create_documents(documents)
        
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory="./chroma_db"
        )
        
        return vectorstore
    
    def query(self, question):
        """查询知识库"""
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
        docs = retriever.get_relevant_documents(question)
        return docs
```

#### Step 3.3: VLM图像识别

创建 `backend/ai_interaction/vision_model.py`:

```python
import base64
import requests
from PIL import Image
import io

class VisionLanguageModel:
    def __init__(self, model="gpt-4-vision"):
        self.model = model
        self.api_key = "your-openai-api-key"
    
    def encode_image(self, image_path):
        """将图片编码为base64"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def recognize_scene(self, image_path, context=""):
        """
        识别图片中的校园场景
        """
        base64_image = self.encode_image(image_path)
        
        prompt = f"""
        你是香港科技大学的专业导游。请识别这张图片中的场景。
        
        请重点关注：
        1. 图片中是否包含校园建筑？如果是，请识别建筑名称
        2. 是否有地标或特殊标识？
        3. 图片拍摄位置可能在哪里？
        4. 用户可能对什么信息感兴趣？
        
        {context}
        
        请以JSON格式返回识别结果：
        {{
            "scene_type": "建筑/地标/其他",
            "identified_objects": ["对象1", "对象2"],
            "location": "推测位置",
            "key_features": ["特征1", "特征2"],
            "user_intent": "用户可能想了解的内容"
        }}
        """
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        payload = {
            "model": "gpt-4-vision-preview",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            "max_tokens": 500
        }
        
        response = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers=headers,
            json=payload
        )
        
        result = response.json()
        content = result['choices'][0]['message']['content']
        
        # 解析JSON
        import json
        scene_info = json.loads(content)
        
        return scene_info
```

#### Step 3.4: LLM导游讲解生成

创建 `backend/ai_interaction/guide_llm.py`:

```python
from openai import OpenAI
import json

class TourGuideLLM:
    def __init__(self):
        self.client = OpenAI(api_key="your-api-key")
        self.system_prompt = """
        你是香港科技大学的专业导游数字人，名叫AOVA。你的特点：
        
        1. 热情友好，富有亲和力
        2. 知识渊博，对HKUST的历史、建筑、学术成就了如指掌
        3. 讲解生动有趣，善于使用比喻和故事
        4. 互动性强，会根据游客兴趣调整讲解重点
        
        在回答时，你需要：
        1. 提供准确的信息（基于知识库）
        2. 设计合适的语气、表情、手势来增强表达效果
        3. 输出结构化的Control JSON
        
        Control JSON格式：
        {
            "text": "讲解文本",
            "prosody": {
                "speed": 1.0,  // 语速 0.5-1.5
                "pitch": 1.0,  // 音调 0.8-1.2
                "emotion": "enthusiastic/neutral/warm"
            },
            "expressions": [
                {"timestamp": 0.0, "type": "smile", "intensity": 0.8}
            ],
            "gestures": [
                {"timestamp": 1.0, "action": "welcome", "duration": 2.0}
            ]
        }
        """
    
    def generate_guide_response(self, user_query, scene_info, knowledge_context):
        """
        生成导游讲解内容
        
        Args:
            user_query: 用户提问
            scene_info: VLM识别的场景信息
            knowledge_context: RAG检索的相关知识
        """
        context_text = "\n".join([doc.page_content for doc in knowledge_context])
        
        prompt = f"""
        场景信息：
        {json.dumps(scene_info, ensure_ascii=False, indent=2)}
        
        相关知识：
        {context_text}
        
        用户提问：{user_query}
        
        请生成热情专业的导游讲解，并输出完整的Control JSON。
        讲解时长控制在30-60秒。
        """
        
        response = self.client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.7
        )
        
        control_json = json.loads(response.choices[0].message.content)
        
        # 验证和优化Control JSON
        control_json = self._optimize_control_json(control_json)
        
        return control_json
    
    def _optimize_control_json(self, control_json):
        """优化和验证Control JSON"""
        # 确保必要字段存在
        if "prosody" not in control_json:
            control_json["prosody"] = {
                "speed": 1.0,
                "pitch": 1.0,
                "emotion": "neutral"
            }
        
        if "expressions" not in control_json:
            control_json["expressions"] = []
        
        if "gestures" not in control_json:
            control_json["gestures"] = []
        
        # 添加默认表情（如果为空）
        if not control_json["expressions"]:
            control_json["expressions"].append({
                "timestamp": 0.0,
                "type": "smile",
                "intensity": 0.6
            })
        
        # 根据内容添加合适的手势
        text = control_json["text"]
        if "欢迎" in text and not control_json["gestures"]:
            control_json["gestures"].append({
                "timestamp": 0.5,
                "action": "welcome",
                "duration": 2.0
            })
        
        return control_json
```

#### Step 3.5: 完整的交互流程

创建 `backend/ai_interaction/interaction_pipeline.py`:

```python
from .vision_model import VisionLanguageModel
from .rag_system import HKUSTKnowledgeBase
from .guide_llm import TourGuideLLM
import json

class InteractionPipeline:
    def __init__(self):
        self.vlm = VisionLanguageModel()
        self.knowledge_base = HKUSTKnowledgeBase()
        self.guide_llm = TourGuideLLM()
    
    def process_query(self, user_input):
        """
        处理用户查询的完整流程
        
        Args:
            user_input: {
                "text": "用户文字问题（可选）",
                "image": "图片路径（可选）",
                "audio": "音频路径（可选）"
            }
        
        Returns:
            control_json: 完整的控制JSON，用于视频生成
        """
        # Step 1: 处理输入
        query_text = user_input.get("text", "")
        image_path = user_input.get("image")
        
        # Step 2: 如果有图片，使用VLM识别
        scene_info = None
        if image_path:
            scene_info = self.vlm.recognize_scene(image_path, context=query_text)
            
            # 基于场景信息补充查询
            if not query_text:
                query_text = f"请介绍一下{scene_info.get('location', '这个地方')}"
        
        # Step 3: 从知识库检索相关信息
        knowledge_context = self.knowledge_base.query(query_text)
        
        # Step 4: 生成导游讲解
        control_json = self.guide_llm.generate_guide_response(
            user_query=query_text,
            scene_info=scene_info,
            knowledge_context=knowledge_context
        )
        
        # Step 5: 保存Control JSON供后续使用
        output_path = f"outputs/control_{int(time.time())}.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(control_json, f, ensure_ascii=False, indent=2)
        
        control_json["_output_path"] = output_path
        
        return control_json

# 使用示例
if __name__ == "__main__":
    pipeline = InteractionPipeline()
    
    # 测试1：纯文字查询
    result1 = pipeline.process_query({
        "text": "请介绍一下图书馆"
    })
    print(json.dumps(result1, ensure_ascii=False, indent=2))
    
    # 测试2：图片+文字查询
    result2 = pipeline.process_query({
        "text": "这是什么建筑？",
        "image": "test_images/building1.jpg"
    })
    print(json.dumps(result2, ensure_ascii=False, indent=2))
```

---

### Phase 4: Video Synthesis（4-5周）

这部分将在下一个文档中详细说明...

## 下一步行动

1. **立即开始**: Phase 0环境搭建
2. **并行开发**: 可以同时进行Avatar Generation和知识库构建
3. **迭代测试**: 每个模块完成后立即测试
4. **集成联调**: 所有模块完成后进行端到端测试

## 常见问题

### Q1: GPU资源不足怎么办？
A: 可以使用云GPU服务（AWS/GCP/Azure）或者降低模型规模

### Q2: LoRA训练需要多长时间？
A: 根据图片数量和GPU性能，通常20分钟到2小时

### Q3: 是否可以更换基础模型？
A: 可以，支持SD1.5、SDXL、Realistic Vision等模型

### Q4: 如何提高视频生成速度？
A: 使用模型量化、批处理、预生成缓存等优化手段








