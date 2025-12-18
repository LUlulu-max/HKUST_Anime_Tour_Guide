# 视频合成模块详细指南

## Phase 4: Video Synthesis 完整实现

### Step 4.1: TTS（文字转语音）模块

#### 方案选择

| 方案 | 优点 | 缺点 | 推荐度 |
|------|------|------|--------|
| Coqui TTS | 开源免费，支持中文，可控性强 | 音质中等 | ⭐⭐⭐⭐ |
| Edge TTS | 免费，音质好，简单易用 | 依赖微软服务 | ⭐⭐⭐⭐⭐ |
| ElevenLabs | 音质最佳，情感丰富 | 收费，API调用 | ⭐⭐⭐⭐ |
| GPT-4 TTS | 自然流畅 | 收费 | ⭐⭐⭐⭐ |

#### 实现：Edge TTS（推荐用于生产环境）

创建 `backend/video_synthesis/tts_engine.py`:

```python
import edge_tts
import asyncio
import json
from pydub import AudioSegment
import numpy as np

class TTSEngine:
    def __init__(self):
        # 中文女声（自然友好）
        self.voice_zh = "zh-CN-XiaoxiaoNeural"
        # 英文女声
        self.voice_en = "en-US-JennyNeural"
    
    async def synthesize_with_prosody(self, text, prosody_config, output_path):
        """
        根据prosody配置生成语音
        
        Args:
            text: 要转换的文本
            prosody_config: {
                "speed": 1.0,    # 语速 0.5-2.0
                "pitch": 1.0,    # 音调 0.5-2.0
                "emotion": "enthusiastic"  # 情感
            }
            output_path: 输出音频文件路径
        """
        # 转换为Edge TTS的prosody参数
        speed = prosody_config.get("speed", 1.0)
        pitch = prosody_config.get("pitch", 1.0)
        
        # 将0.5-2.0映射到Edge TTS的百分比
        rate = f"+{int((speed - 1.0) * 100)}%"
        pitch_str = f"+{int((pitch - 1.0) * 50)}%"
        
        # 构建SSML（可选，用于更精细控制）
        ssml_text = self._build_ssml(text, rate, pitch_str, prosody_config.get("emotion"))
        
        # 生成语音
        communicate = edge_tts.Communicate(ssml_text, self.voice_zh)
        await communicate.save(output_path)
        
        return output_path
    
    def _build_ssml(self, text, rate, pitch, emotion):
        """构建SSML用于情感控制"""
        # Edge TTS支持的情感风格
        emotion_styles = {
            "enthusiastic": "cheerful",
            "neutral": "default",
            "warm": "friendly",
            "professional": "customer-support"
        }
        
        style = emotion_styles.get(emotion, "default")
        
        ssml = f'''
        <speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis"
               xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="zh-CN">
            <voice name="{self.voice_zh}">
                <mstts:express-as style="{style}">
                    <prosody rate="{rate}" pitch="{pitch}">
                        {text}
                    </prosody>
                </mstts:express-as>
            </voice>
        </speak>
        '''
        return ssml
    
    def get_audio_duration(self, audio_path):
        """获取音频时长（秒）"""
        audio = AudioSegment.from_file(audio_path)
        return len(audio) / 1000.0
    
    async def generate_audio_from_control_json(self, control_json_path, output_audio_path):
        """
        从Control JSON生成完整的音频
        """
        with open(control_json_path, 'r', encoding='utf-8') as f:
            control_json = json.load(f)
        
        text = control_json['text']
        prosody = control_json['prosody']
        
        await self.synthesize_with_prosody(text, prosody, output_audio_path)
        
        # 返回音频信息
        duration = self.get_audio_duration(output_audio_path)
        
        return {
            "audio_path": output_audio_path,
            "duration": duration,
            "sample_rate": 24000
        }

# 使用示例
async def main():
    tts = TTSEngine()
    
    # 测试
    await tts.synthesize_with_prosody(
        text="欢迎来到香港科技大学！我是你的数字导游AOVA。",
        prosody_config={
            "speed": 1.1,
            "pitch": 1.05,
            "emotion": "enthusiastic"
        },
        output_path="output/test_audio.wav"
    )

if __name__ == "__main__":
    asyncio.run(main())
```

---

### Step 4.2: 音频驱动面部动画

#### 方案A：SadTalker（推荐，稳定性好）

##### 安装SadTalker

```bash
cd /path/to/AOVA
git clone https://github.com/OpenTalker/SadTalker.git
cd SadTalker

# 创建环境
conda create -n sadtalker python=3.8
conda activate sadtalker

# 安装依赖
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -r requirements.txt

# 下载预训练模型
bash scripts/download_models.sh
```

##### 封装SadTalker

创建 `backend/video_synthesis/face_animation.py`:

```python
import os
import sys
sys.path.append('SadTalker')

from src.facerender.animate import AnimateFromCoeff
from src.generate_batch import get_data
from src.generate_facerender_batch import get_facerender_data
from src.utils.preprocess import CropAndExtract
import torch
import yaml

class FaceAnimator:
    def __init__(self, checkpoint_dir='SadTalker/checkpoints'):
        self.checkpoint_dir = checkpoint_dir
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 加载配置
        with open('SadTalker/src/config/facerender.yaml', 'r') as f:
            self.config = yaml.safe_load(f)
        
        # 初始化模型
        self._load_models()
    
    def _load_models(self):
        """加载SadTalker模型"""
        self.preprocess_model = CropAndExtract(
            sadtalker_paths=self.checkpoint_dir,
            device=self.device
        )
        
        self.animate_model = AnimateFromCoeff(
            config=self.config,
            device=self.device
        )
    
    def generate_talking_face(
        self,
        source_image_path,
        audio_path,
        output_video_path,
        expression_scale=1.0,
        pose_style=0
    ):
        """
        生成说话的面部视频
        
        Args:
            source_image_path: 基础数字人图像
            audio_path: 音频文件
            output_video_path: 输出视频路径
            expression_scale: 表情强度 0.0-2.0
            pose_style: 头部运动风格 0-45
        
        Returns:
            生成的视频路径
        """
        # Step 1: 预处理图像（人脸裁剪和对齐）
        first_frame_dir = os.path.join(os.path.dirname(output_video_path), 'first_frame')
        os.makedirs(first_frame_dir, exist_ok=True)
        
        first_coeff_path, crop_pic_path, crop_info = self.preprocess_model.generate(
            source_image_path,
            first_frame_dir,
            'full',  # crop mode
            True,    # source image flag
            preprocess='crop'
        )
        
        # Step 2: 从音频提取系数
        batch = get_data(
            first_coeff_path,
            audio_path,
            self.device,
            ref_eyeblink_coeff_path=None,
            still=False,
            expression_scale=expression_scale,
            pose_style=pose_style
        )
        
        # Step 3: 生成视频
        coeff_path = self.animate_model.generate(
            batch,
            os.path.dirname(output_video_path),
            crop_pic_path,
            crop_info,
            enhancer=None,  # 可选：面部增强器
            background_enhancer=None,
            preprocess='crop'
        )
        
        return output_video_path
    
    def generate_with_expression_control(
        self,
        source_image_path,
        audio_path,
        control_json,
        output_video_path
    ):
        """
        根据Control JSON中的表情参数生成视频
        """
        # 解析表情配置
        expressions = control_json.get('expressions', [])
        
        # 计算平均表情强度
        avg_intensity = sum([exp['intensity'] for exp in expressions]) / max(len(expressions), 1)
        expression_scale = avg_intensity * 1.5  # 映射到SadTalker的scale
        
        # 生成视频
        return self.generate_talking_face(
            source_image_path,
            audio_path,
            output_video_path,
            expression_scale=expression_scale,
            pose_style=0  # 可以根据情感调整
        )

# 使用示例
if __name__ == "__main__":
    animator = FaceAnimator()
    
    animator.generate_talking_face(
        source_image_path="avatar_base.png",
        audio_path="output/test_audio.wav",
        output_video_path="output/face_video.mp4",
        expression_scale=1.2
    )
```

#### 方案B：EMO（效果更好，但资源需求高）

```python
# EMO需要更强大的GPU（至少32GB VRAM）
# 适合追求最佳效果的场景

class EMOAnimator:
    """
    使用EMO模型生成更自然的面部动画
    GitHub: https://github.com/HumanAIGC/EMO
    """
    def __init__(self, model_path):
        # 加载EMO模型
        pass
    
    def generate(self, image, audio, output_path):
        # EMO生成逻辑
        # 特点：更自然的表情、头部运动
        pass
```

---

### Step 4.3: 手势动画生成

#### RIFE帧插值

创建 `backend/video_synthesis/gesture_generator.py`:

```python
import cv2
import numpy as np
import torch
import os
import sys

# 假设RIFE已安装在项目中
sys.path.append('RIFE')
from model.RIFE_HDv3 import Model

class GestureGenerator:
    def __init__(self, rife_model_path='RIFE/train_log'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 加载RIFE模型
        self.model = Model()
        self.model.load_model(rife_model_path, -1)
        self.model.eval()
        self.model.device()
    
    def interpolate_frames(self, frame1, frame2, num_interpolations=5):
        """
        在两帧之间插入中间帧
        
        Args:
            frame1, frame2: numpy arrays (H, W, C)
            num_interpolations: 插入的帧数
        
        Returns:
            list of interpolated frames
        """
        # 转换为tensor
        img0 = torch.from_numpy(frame1).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        img1 = torch.from_numpy(frame2).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        
        interpolated = []
        
        for i in range(num_interpolations):
            timestep = (i + 1) / (num_interpolations + 1)
            
            with torch.no_grad():
                middle = self.model.inference(img0, img1, timestep)
            
            middle_frame = (middle[0].permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
            interpolated.append(middle_frame)
        
        return interpolated
    
    def generate_gesture_sequence(
        self,
        keyframes_dir,
        output_video_path,
        fps=30,
        target_duration=None
    ):
        """
        从关键帧生成流畅的手势视频
        
        Args:
            keyframes_dir: 包含关键帧的目录
            output_video_path: 输出视频路径
            fps: 目标帧率
            target_duration: 目标时长（秒）
        """
        # 加载关键帧
        keyframe_files = sorted([
            f for f in os.listdir(keyframes_dir)
            if f.endswith(('.png', '.jpg'))
        ])
        
        keyframes = [
            cv2.imread(os.path.join(keyframes_dir, f))
            for f in keyframe_files
        ]
        
        if len(keyframes) < 2:
            raise ValueError("至少需要2个关键帧")
        
        # 计算需要插入的帧数
        if target_duration:
            total_frames = int(target_duration * fps)
            interpolations_per_segment = total_frames // (len(keyframes) - 1)
        else:
            interpolations_per_segment = 10  # 默认每段插10帧
        
        # 生成完整序列
        all_frames = [keyframes[0]]
        
        for i in range(len(keyframes) - 1):
            # 插值
            interpolated = self.interpolate_frames(
                keyframes[i],
                keyframes[i + 1],
                num_interpolations=interpolations_per_segment
            )
            all_frames.extend(interpolated)
            all_frames.append(keyframes[i + 1])
        
        # 写入视频
        height, width = all_frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        for frame in all_frames:
            out.write(frame)
        
        out.release()
        
        return output_video_path, len(all_frames) / fps
    
    def generate_gesture_from_control_json(
        self,
        control_json,
        pose_library_dir,
        output_video_path,
        fps=30
    ):
        """
        根据Control JSON中的gesture参数生成手势视频
        """
        gestures = control_json.get('gestures', [])
        
        if not gestures:
            # 如果没有手势，返回中性姿态
            return self._generate_neutral_gesture(output_video_path, fps)
        
        # 创建临时目录存放关键帧
        temp_dir = "temp_gesture_keyframes"
        os.makedirs(temp_dir, exist_ok=True)
        
        # 根据timestamp排序gestures
        gestures_sorted = sorted(gestures, key=lambda x: x['timestamp'])
        
        # 收集关键帧
        keyframe_paths = []
        for gesture in gestures_sorted:
            action = gesture['action']
            pose_path = os.path.join(pose_library_dir, f"{action}.png")
            
            if os.path.exists(pose_path):
                # 复制到临时目录
                temp_path = os.path.join(temp_dir, f"{len(keyframe_paths):04d}.png")
                os.system(f"cp {pose_path} {temp_path}")
                keyframe_paths.append(temp_path)
        
        # 生成插值视频
        gesture_video_path, duration = self.generate_gesture_sequence(
            temp_dir,
            output_video_path,
            fps=fps
        )
        
        # 清理临时文件
        os.system(f"rm -rf {temp_dir}")
        
        return gesture_video_path, duration
    
    def _generate_neutral_gesture(self, output_path, fps):
        """生成中性姿态的视频（静态）"""
        # 简化实现：复制中性pose生成短视频
        pass

# 使用示例
if __name__ == "__main__":
    generator = GestureGenerator()
    
    with open("output/control.json", 'r') as f:
        control_json = json.load(f)
    
    gesture_video, duration = generator.generate_gesture_from_control_json(
        control_json,
        pose_library_dir="gesture_frames",
        output_video_path="output/gesture_video.mp4"
    )
```

---

### Step 4.4: 视频合成

创建 `backend/video_synthesis/video_compositor.py`:

```python
import ffmpeg
import cv2
import numpy as np
import json

class VideoCompositor:
    def __init__(self):
        pass
    
    def composite_face_and_gesture(
        self,
        face_video_path,
        gesture_video_path,
        background_image_path,
        output_path,
        audio_path=None
    ):
        """
        合成面部视频、手势视频和背景
        
        策略：
        1. 背景作为底层
        2. 手势视频（全身）作为中层
        3. 面部视频叠加到手势视频的头部区域
        """
        # 方法1：使用FFmpeg进行合成（推荐）
        return self._composite_with_ffmpeg(
            face_video_path,
            gesture_video_path,
            background_image_path,
            output_path,
            audio_path
        )
    
    def _composite_with_ffmpeg(
        self,
        face_video,
        gesture_video,
        background,
        output,
        audio
    ):
        """
        使用FFmpeg进行高效合成
        """
        # 获取视频信息
        face_probe = ffmpeg.probe(face_video)
        face_duration = float(face_probe['streams'][0]['duration'])
        
        # 构建filter_complex
        # 1. 加载背景图片并循环
        # 2. 叠加手势视频
        # 3. 叠加面部视频到特定位置
        
        filter_complex = """
        [0:v]scale=1920:1080,loop=loop=-1:size=1:start=0[bg];
        [1:v]scale=1080:1920[gesture];
        [2:v]scale=512:768[face];
        [bg][gesture]overlay=x=(W-w)/2:y=(H-h)/2[bg_gesture];
        [bg_gesture][face]overlay=x=(W-w)/2:y=50[final]
        """
        
        inputs = [
            ffmpeg.input(background),
            ffmpeg.input(gesture_video),
            ffmpeg.input(face_video)
        ]
        
        # 合成视频
        stream = ffmpeg.filter(inputs, 'overlay', x='(W-w)/2', y='(H-h)/2')
        
        # 添加音频
        if audio:
            audio_stream = ffmpeg.input(audio)
            stream = ffmpeg.output(
                stream,
                audio_stream,
                output,
                vcodec='libx264',
                acodec='aac',
                t=face_duration
            )
        else:
            stream = ffmpeg.output(
                stream,
                output,
                vcodec='libx264',
                t=face_duration
            )
        
        # 执行
        stream = ffmpeg.overwrite_output(stream)
        ffmpeg.run(stream)
        
        return output
    
    def _composite_with_opencv(
        self,
        face_video,
        gesture_video,
        background,
        output,
        audio=None
    ):
        """
        使用OpenCV进行精细控制（备选方案）
        适合需要更复杂的合成逻辑时使用
        """
        # 打开视频
        face_cap = cv2.VideoCapture(face_video)
        gesture_cap = cv2.VideoCapture(gesture_video)
        
        # 读取背景
        bg_img = cv2.imread(background)
        bg_img = cv2.resize(bg_img, (1920, 1080))
        
        # 获取视频属性
        fps = face_cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(face_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 创建输出视频
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output, fourcc, fps, (1920, 1080))
        
        frame_idx = 0
        while True:
            ret_face, face_frame = face_cap.read()
            ret_gesture, gesture_frame = gesture_cap.read()
            
            if not ret_face:
                break
            
            # 如果手势视频shorter，循环播放或保持最后一帧
            if not ret_gesture:
                gesture_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret_gesture, gesture_frame = gesture_cap.read()
            
            # 合成逻辑
            canvas = bg_img.copy()
            
            # 1. 放置手势（全身）
            gesture_resized = cv2.resize(gesture_frame, (1080, 1920))
            x_offset = (1920 - 1080) // 2
            y_offset = 0
            canvas[y_offset:y_offset+1920, x_offset:x_offset+1080] = gesture_resized
            
            # 2. 叠加面部（使用alpha混合）
            face_resized = cv2.resize(face_frame, (512, 768))
            x_face = (1920 - 512) // 2
            y_face = 50
            
            # Alpha混合（假设face_frame有alpha通道，否则直接覆盖）
            canvas[y_face:y_face+768, x_face:x_face+512] = face_resized
            
            out.write(canvas)
            frame_idx += 1
        
        face_cap.release()
        gesture_cap.release()
        out.release()
        
        # 添加音频（使用FFmpeg）
        if audio:
            temp_output = output.replace('.mp4', '_temp.mp4')
            os.rename(output, temp_output)
            
            os.system(f'''
                ffmpeg -i {temp_output} -i {audio} -c:v copy -c:a aac \
                -map 0:v:0 -map 1:a:0 -shortest {output}
            ''')
            
            os.remove(temp_output)
        
        return output
    
    def add_subtitles(self, video_path, text, output_path):
        """
        添加字幕到视频
        """
        # 创建字幕文件
        srt_content = f"""1
00:00:00,000 --> 00:00:10,000
{text}
"""
        srt_file = "temp_subtitle.srt"
        with open(srt_file, 'w', encoding='utf-8') as f:
            f.write(srt_content)
        
        # 使用FFmpeg添加字幕
        os.system(f'''
            ffmpeg -i {video_path} -vf "subtitles={srt_file}:force_style='FontName=Arial,FontSize=24'" \
            -c:a copy {output_path}
        ''')
        
        os.remove(srt_file)
        
        return output_path

# 使用示例
if __name__ == "__main__":
    compositor = VideoCompositor()
    
    compositor.composite_face_and_gesture(
        face_video_path="output/face_video.mp4",
        gesture_video_path="output/gesture_video.mp4",
        background_image_path="backgrounds/hkust_campus.jpg",
        output_path="output/final_video.mp4",
        audio_path="output/audio.wav"
    )
```

---

### Step 4.5: 完整的视频生成Pipeline

创建 `backend/video_synthesis/synthesis_pipeline.py`:

```python
import asyncio
import json
import os
from .tts_engine import TTSEngine
from .face_animation import FaceAnimator
from .gesture_generator import GestureGenerator
from .video_compositor import VideoCompositor

class VideoSynthesisPipeline:
    def __init__(
        self,
        avatar_base_path,
        pose_library_dir,
        background_dir
    ):
        self.avatar_base = avatar_base_path
        self.pose_library = pose_library_dir
        self.background_dir = background_dir
        
        # 初始化各模块
        self.tts_engine = TTSEngine()
        self.face_animator = FaceAnimator()
        self.gesture_generator = GestureGenerator()
        self.compositor = VideoCompositor()
    
    async def generate_video(
        self,
        control_json_path,
        output_video_path,
        background_name="default"
    ):
        """
        从Control JSON生成完整的导游讲解视频
        
        完整流程：
        1. TTS生成音频
        2. 音频驱动面部动画
        3. 根据手势参数生成手势动画
        4. 合成所有元素
        5. 添加字幕（可选）
        """
        # 加载Control JSON
        with open(control_json_path, 'r', encoding='utf-8') as f:
            control_json = json.load(f)
        
        output_dir = os.path.dirname(output_video_path)
        os.makedirs(output_dir, exist_ok=True)
        
        # Step 1: 生成音频
        print("Step 1/5: Generating audio...")
        audio_path = os.path.join(output_dir, "temp_audio.wav")
        audio_info = await self.tts_engine.generate_audio_from_control_json(
            control_json_path,
            audio_path
        )
        
        # Step 2: 生成面部动画
        print("Step 2/5: Generating face animation...")
        face_video_path = os.path.join(output_dir, "temp_face.mp4")
        self.face_animator.generate_with_expression_control(
            self.avatar_base,
            audio_path,
            control_json,
            face_video_path
        )
        
        # Step 3: 生成手势动画
        print("Step 3/5: Generating gesture animation...")
        gesture_video_path = os.path.join(output_dir, "temp_gesture.mp4")
        
        if control_json.get('gestures'):
            self.gesture_generator.generate_gesture_from_control_json(
                control_json,
                self.pose_library,
                gesture_video_path
            )
        else:
            # 使用默认中性姿态
            gesture_video_path = os.path.join(self.pose_library, "neutral_video.mp4")
        
        # Step 4: 合成视频
        print("Step 4/5: Compositing video...")
        background_path = os.path.join(
            self.background_dir,
            f"{background_name}.jpg"
        )
        
        self.compositor.composite_face_and_gesture(
            face_video_path,
            gesture_video_path,
            background_path,
            output_video_path,
            audio_path
        )
        
        # Step 5: 添加字幕（可选）
        if control_json.get('add_subtitles', True):
            print("Step 5/5: Adding subtitles...")
            temp_output = output_video_path.replace('.mp4', '_no_sub.mp4')
            os.rename(output_video_path, temp_output)
            
            self.compositor.add_subtitles(
                temp_output,
                control_json['text'],
                output_video_path
            )
            
            os.remove(temp_output)
        
        # 清理临时文件
        self._cleanup_temp_files([
            audio_path,
            face_video_path,
            gesture_video_path if 'temp_gesture' in gesture_video_path else None
        ])
        
        print(f"Video generation complete: {output_video_path}")
        
        return {
            "success": True,
            "output_path": output_video_path,
            "duration": audio_info['duration']
        }
    
    def _cleanup_temp_files(self, file_paths):
        """清理临时文件"""
        for path in file_paths:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except:
                    pass

# 使用示例
async def main():
    pipeline = VideoSynthesisPipeline(
        avatar_base_path="models/avatar_base.png",
        pose_library_dir="models/gesture_frames",
        background_dir="assets/backgrounds"
    )
    
    result = await pipeline.generate_video(
        control_json_path="outputs/control_12345.json",
        output_video_path="outputs/final_video.mp4",
        background_name="hkust_library"
    )
    
    print(result)

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 性能优化建议

### 1. 并行处理

```python
# 使用Celery进行异步任务处理
from celery import Celery

app = Celery('aova', broker='redis://localhost:6379/0')

@app.task
def generate_video_task(control_json_path, output_path):
    """异步视频生成任务"""
    loop = asyncio.get_event_loop()
    pipeline = VideoSynthesisPipeline(...)
    result = loop.run_until_complete(
        pipeline.generate_video(control_json_path, output_path)
    )
    return result
```

### 2. 预生成缓存

```python
# 预生成常见问题的视频片段
COMMON_QUESTIONS = [
    "图书馆在哪里？",
    "如何申请宿舍？",
    "校园有什么特色？"
]

# 预生成并缓存
for question in COMMON_QUESTIONS:
    # 生成Control JSON
    # 生成视频
    # 存入Redis/CDN
    pass
```

### 3. 模型量化

```python
# 使用TensorRT加速推理
import tensorrt as trt

# 转换模型为TensorRT格式
# 可获得2-5倍速度提升
```

### 4. 分辨率优化

```python
# 根据设备自适应分辨率
RESOLUTIONS = {
    "mobile": (720, 1280),
    "tablet": (1080, 1920),
    "desktop": (1080, 1920)
}
```

---

## 测试与验证

创建 `tests/test_video_synthesis.py`:

```python
import unittest
import asyncio
from backend.video_synthesis.synthesis_pipeline import VideoSynthesisPipeline

class TestVideoSynthesis(unittest.TestCase):
    def setUp(self):
        self.pipeline = VideoSynthesisPipeline(
            avatar_base_path="test_assets/avatar.png",
            pose_library_dir="test_assets/poses",
            background_dir="test_assets/backgrounds"
        )
    
    def test_tts_generation(self):
        """测试TTS生成"""
        pass
    
    def test_face_animation(self):
        """测试面部动画生成"""
        pass
    
    def test_gesture_interpolation(self):
        """测试手势帧插值"""
        pass
    
    def test_video_composition(self):
        """测试视频合成"""
        pass
    
    def test_full_pipeline(self):
        """测试完整pipeline"""
        control_json = {
            "text": "欢迎来到香港科技大学！",
            "prosody": {
                "speed": 1.0,
                "pitch": 1.0,
                "emotion": "enthusiastic"
            },
            "expressions": [
                {"timestamp": 0.0, "type": "smile", "intensity": 0.8}
            ],
            "gestures": [
                {"timestamp": 1.0, "action": "welcome", "duration": 2.0}
            ]
        }
        
        # 保存临时Control JSON
        import json
        with open("test_control.json", 'w') as f:
            json.dump(control_json, f)
        
        # 执行生成
        result = asyncio.run(
            self.pipeline.generate_video(
                "test_control.json",
                "test_output.mp4"
            )
        )
        
        self.assertTrue(result['success'])
        self.assertTrue(os.path.exists("test_output.mp4"))

if __name__ == "__main__":
    unittest.main()
```

---

## 故障排查

### 常见问题

1. **GPU内存不足**
   - 降低batch size
   - 使用模型量化
   - 分段生成视频

2. **音频视频不同步**
   - 检查fps设置
   - 确保音频时长与视频一致
   - 使用FFmpeg的`-shortest`参数

3. **面部动画不自然**
   - 调整expression_scale
   - 尝试不同的pose_style
   - 使用EMO模型

4. **生成速度慢**
   - 启用TensorRT加速
   - 使用多GPU并行
   - 预生成常用内容

---

## 下一步

完成视频合成模块后，进入：
- **API服务开发** (见 BACKEND_API_GUIDE.md)
- **前端界面开发** (见 FRONTEND_GUIDE.md)
- **系统集成测试** (见 INTEGRATION_TEST.md)








