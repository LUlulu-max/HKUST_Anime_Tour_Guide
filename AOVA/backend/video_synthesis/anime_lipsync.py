#!/usr/bin/env python3
"""
动漫嘴型同步模块 - Anime LipSync Engine

专为动漫/卡通角色设计的嘴型驱动系统。

特点：
1. 使用预定义的动漫嘴型素材（A/I/U/E/O/闭嘴）
2. 基于音频分析生成嘴型时间轴
3. 支持表情叠加
4. 轻量级CPU运行

嘴型类型（日式动漫标准）：
- closed: 闭嘴
- a: 张大嘴（あ/A）
- i: 横向展开（い/I）  
- u: 嘟嘴（う/U）
- e: 微张嘴角上扬（え/E）
- o: 圆形张嘴（お/O）
"""

import os
import sys
import json
import subprocess
import tempfile
import shutil
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
from enum import Enum
import wave

# 尝试导入音频处理库
try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    print("⚠ librosa未安装，使用简化音频分析")


class MouthShape(Enum):
    """动漫嘴型类型"""
    CLOSED = "closed"   # 闭嘴
    A = "a"             # 张大嘴 あ
    I = "i"             # 横向展开 い
    U = "u"             # 嘟嘴 う
    E = "e"             # 微张 え
    O = "o"             # 圆形 お


@dataclass
class MouthFrame:
    """嘴型帧"""
    timestamp: float
    duration: float
    shape: MouthShape
    intensity: float = 1.0


# 中文音素到嘴型的映射（简化版）
PHONEME_TO_MOUTH = {
    # 元音
    'a': MouthShape.A,    # 啊
    'o': MouthShape.O,    # 哦
    'e': MouthShape.E,    # 额
    'i': MouthShape.I,    # 一
    'u': MouthShape.U,    # 乌
    'ü': MouthShape.U,    # 雨
    
    # 韵母
    'ai': MouthShape.A,
    'ei': MouthShape.E,
    'ao': MouthShape.A,
    'ou': MouthShape.O,
    'an': MouthShape.A,
    'en': MouthShape.E,
    'ang': MouthShape.A,
    'eng': MouthShape.E,
    'ong': MouthShape.O,
    'ing': MouthShape.I,
    
    # 辅音（闭嘴或微张）
    'b': MouthShape.CLOSED,
    'p': MouthShape.CLOSED,
    'm': MouthShape.CLOSED,
    'f': MouthShape.I,
    'd': MouthShape.E,
    't': MouthShape.E,
    'n': MouthShape.E,
    'l': MouthShape.E,
    'g': MouthShape.E,
    'k': MouthShape.E,
    'h': MouthShape.E,
    'j': MouthShape.I,
    'q': MouthShape.I,
    'x': MouthShape.I,
    'z': MouthShape.I,
    'c': MouthShape.I,
    's': MouthShape.I,
    'r': MouthShape.E,
    'y': MouthShape.I,
    'w': MouthShape.U,
    
    # 默认
    'default': MouthShape.E,
    'silence': MouthShape.CLOSED
}


class AnimeLipSync:
    """
    动漫嘴型同步引擎
    
    工作流程：
    1. 分析音频获取能量/音素
    2. 映射到动漫嘴型
    3. 生成嘴型时间轴
    4. 可选：渲染嘴型帧
    """
    
    # 动漫嘴型图层命名约定
    MOUTH_LAYER_NAMES = {
        MouthShape.CLOSED: "mouth_closed",
        MouthShape.A: "mouth_a",
        MouthShape.I: "mouth_i", 
        MouthShape.U: "mouth_u",
        MouthShape.E: "mouth_e",
        MouthShape.O: "mouth_o"
    }
    
    def __init__(
        self,
        mouth_assets_dir: Optional[str] = None,
        fps: int = 25,
        use_phoneme: bool = False
    ):
        """
        初始化动漫嘴型同步引擎
        
        Args:
            mouth_assets_dir: 嘴型素材目录（可选）
            fps: 输出帧率
            use_phoneme: 是否使用音素分析（需要额外模型）
        """
        self.mouth_assets_dir = mouth_assets_dir
        self.fps = fps
        self.use_phoneme = use_phoneme
        self.frame_duration = 1.0 / fps
        
        # 加载嘴型素材（如果有）
        self.mouth_assets = self._load_mouth_assets()
        
        print(f"✓ 动漫嘴型同步引擎初始化完成")
        print(f"  帧率: {fps} FPS")
        print(f"  嘴型素材: {len(self.mouth_assets)} 个")
    
    def _load_mouth_assets(self) -> Dict[MouthShape, str]:
        """加载嘴型素材"""
        assets = {}
        
        if not self.mouth_assets_dir or not os.path.exists(self.mouth_assets_dir):
            return assets
        
        for shape in MouthShape:
            # 尝试多种命名格式
            possible_names = [
                f"{shape.value}.png",
                f"mouth_{shape.value}.png",
                f"{self.MOUTH_LAYER_NAMES[shape]}.png"
            ]
            
            for name in possible_names:
                path = os.path.join(self.mouth_assets_dir, name)
                if os.path.exists(path):
                    assets[shape] = path
                    break
        
        return assets
    
    def analyze_audio(
        self,
        audio_path: str,
        method: str = "energy"
    ) -> List[MouthFrame]:
        """
        分析音频生成嘴型时间轴
        
        Args:
            audio_path: 音频文件路径
            method: 分析方法 ("energy" 或 "phoneme")
            
        Returns:
            嘴型帧列表
        """
        if method == "phoneme" and self.use_phoneme:
            return self._analyze_phoneme(audio_path)
        else:
            return self._analyze_energy(audio_path)
    
    def _analyze_energy(self, audio_path: str) -> List[MouthFrame]:
        """
        基于能量分析的简单嘴型检测
        
        原理：音量大→嘴张开，音量小→嘴闭合
        """
        frames = []
        
        # 获取音频时长
        duration = self._get_audio_duration(audio_path)
        
        if LIBROSA_AVAILABLE:
            # 使用librosa进行更精确的分析
            try:
                y, sr = librosa.load(audio_path, sr=22050)
                
                # 计算每帧的RMS能量
                hop_length = int(sr / self.fps)
                rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
                
                # 归一化
                rms_norm = (rms - rms.min()) / (rms.max() - rms.min() + 1e-6)
                
                # 映射到嘴型
                for i, energy in enumerate(rms_norm):
                    timestamp = i / self.fps
                    if timestamp >= duration:
                        break
                    
                    shape = self._energy_to_mouth_shape(energy)
                    frames.append(MouthFrame(
                        timestamp=timestamp,
                        duration=self.frame_duration,
                        shape=shape,
                        intensity=float(energy)
                    ))
                
                return frames
                
            except Exception as e:
                print(f"⚠ librosa分析失败: {e}")
        
        # 回退到简单方法
        return self._analyze_energy_simple(audio_path, duration)
    
    def _analyze_energy_simple(
        self,
        audio_path: str,
        duration: float
    ) -> List[MouthFrame]:
        """简单的能量分析（不依赖librosa）"""
        frames = []
        total_frames = int(duration * self.fps)
        
        # 使用ffmpeg提取音频数据
        try:
            # 将音频转换为原始PCM
            temp_pcm = tempfile.mktemp(suffix='.raw')
            cmd = [
                'ffmpeg', '-y', '-i', audio_path,
                '-f', 's16le', '-acodec', 'pcm_s16le',
                '-ar', '16000', '-ac', '1',
                temp_pcm
            ]
            subprocess.run(cmd, capture_output=True, check=True)
            
            # 读取PCM数据
            with open(temp_pcm, 'rb') as f:
                pcm_data = np.frombuffer(f.read(), dtype=np.int16)
            
            os.unlink(temp_pcm)
            
            # 计算每帧的能量
            samples_per_frame = len(pcm_data) // total_frames
            
            for i in range(total_frames):
                start_idx = i * samples_per_frame
                end_idx = min(start_idx + samples_per_frame, len(pcm_data))
                
                if start_idx >= len(pcm_data):
                    break
                
                frame_data = pcm_data[start_idx:end_idx].astype(np.float32)
                energy = np.sqrt(np.mean(frame_data ** 2)) / 32768.0
                
                timestamp = i / self.fps
                shape = self._energy_to_mouth_shape(energy)
                
                frames.append(MouthFrame(
                    timestamp=timestamp,
                    duration=self.frame_duration,
                    shape=shape,
                    intensity=float(min(1.0, energy * 5))
                ))
                
        except Exception as e:
            print(f"⚠ 简单能量分析失败: {e}")
            # 生成默认帧序列
            for i in range(total_frames):
                timestamp = i / self.fps
                # 简单的交替嘴型
                shape_idx = (i // 3) % 4
                shapes = [MouthShape.CLOSED, MouthShape.E, MouthShape.A, MouthShape.E]
                
                frames.append(MouthFrame(
                    timestamp=timestamp,
                    duration=self.frame_duration,
                    shape=shapes[shape_idx],
                    intensity=0.5
                ))
        
        return frames
    
    def _analyze_phoneme(self, audio_path: str) -> List[MouthFrame]:
        """
        基于音素的嘴型分析（需要语音识别模型）
        
        TODO: 集成Whisper或其他ASR模型进行音素级别分析
        """
        # 暂时回退到能量分析
        print("⚠ 音素分析尚未实现，使用能量分析")
        return self._analyze_energy(audio_path)
    
    def _energy_to_mouth_shape(self, energy: float) -> MouthShape:
        """
        将能量值映射到嘴型
        
        Args:
            energy: 归一化能量值 [0, 1]
            
        Returns:
            对应的嘴型
        """
        if energy < 0.1:
            return MouthShape.CLOSED
        elif energy < 0.25:
            return MouthShape.E  # 微张
        elif energy < 0.45:
            return MouthShape.I  # 小张
        elif energy < 0.65:
            return MouthShape.O  # 中等
        elif energy < 0.85:
            return MouthShape.A  # 大张
        else:
            return MouthShape.A  # 最大
    
    def _get_audio_duration(self, audio_path: str) -> float:
        """获取音频时长"""
        cmd = [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            audio_path
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            return float(result.stdout.strip())
        except:
            return 5.0
    
    def generate_mouth_timeline(
        self,
        audio_path: str,
        smooth: bool = True,
        min_duration: float = 0.08
    ) -> List[Dict]:
        """
        生成嘴型时间轴JSON
        
        Args:
            audio_path: 音频路径
            smooth: 是否平滑处理（合并连续相同嘴型）
            min_duration: 最小持续时间（秒）
            
        Returns:
            时间轴列表，格式：
            [
                {
                    "start": 0.0,
                    "end": 0.12,
                    "shape": "closed",
                    "intensity": 0.0
                },
                ...
            ]
        """
        frames = self.analyze_audio(audio_path)
        
        if smooth:
            frames = self._smooth_frames(frames, min_duration)
        
        timeline = []
        for frame in frames:
            timeline.append({
                "start": round(frame.timestamp, 3),
                "end": round(frame.timestamp + frame.duration, 3),
                "shape": frame.shape.value,
                "intensity": round(frame.intensity, 2)
            })
        
        return timeline
    
    def _smooth_frames(
        self,
        frames: List[MouthFrame],
        min_duration: float
    ) -> List[MouthFrame]:
        """
        平滑处理：合并连续相同嘴型，过滤太短的片段
        """
        if not frames:
            return frames
        
        smoothed = []
        current = frames[0]
        current_start = current.timestamp
        
        for i in range(1, len(frames)):
            next_frame = frames[i]
            
            # 如果嘴型相同，合并
            if next_frame.shape == current.shape:
                current = MouthFrame(
                    timestamp=current_start,
                    duration=next_frame.timestamp + next_frame.duration - current_start,
                    shape=current.shape,
                    intensity=max(current.intensity, next_frame.intensity)
                )
            else:
                # 检查持续时间
                if current.duration >= min_duration:
                    smoothed.append(current)
                
                current = next_frame
                current_start = next_frame.timestamp
        
        # 添加最后一个
        if current.duration >= min_duration:
            smoothed.append(current)
        
        return smoothed
    
    def render_mouth_on_face(
        self,
        face_image_path: str,
        mouth_timeline: List[Dict],
        output_dir: str,
        face_mouth_region: Optional[Tuple[int, int, int, int]] = None
    ) -> List[str]:
        """
        在人脸图像上渲染嘴型序列
        
        Args:
            face_image_path: 人脸图像路径
            mouth_timeline: 嘴型时间轴
            output_dir: 输出目录
            face_mouth_region: 嘴部区域 (x, y, width, height)，可选
            
        Returns:
            渲染后的帧图像路径列表
        """
        import cv2
        
        os.makedirs(output_dir, exist_ok=True)
        
        # 读取人脸图像
        face_img = cv2.imread(face_image_path)
        if face_img is None:
            raise ValueError(f"无法读取图像: {face_image_path}")
        
        h, w = face_img.shape[:2]
        
        # 如果没有嘴型素材，只复制原图
        if not self.mouth_assets:
            frame_paths = []
            for i, segment in enumerate(mouth_timeline):
                frame_path = os.path.join(output_dir, f"frame_{i:05d}.png")
                cv2.imwrite(frame_path, face_img)
                frame_paths.append(frame_path)
            return frame_paths
        
        # 有嘴型素材时，进行合成
        # 检测或使用提供的嘴部区域
        if face_mouth_region is None:
            # 使用默认位置（图像中下部）
            mouth_x = int(w * 0.35)
            mouth_y = int(h * 0.65)
            mouth_w = int(w * 0.3)
            mouth_h = int(h * 0.15)
        else:
            mouth_x, mouth_y, mouth_w, mouth_h = face_mouth_region
        
        frame_paths = []
        for i, segment in enumerate(mouth_timeline):
            shape = MouthShape(segment['shape'])
            
            if shape in self.mouth_assets:
                # 加载嘴型素材
                mouth_img = cv2.imread(self.mouth_assets[shape], cv2.IMREAD_UNCHANGED)
                
                # 调整大小
                mouth_img = cv2.resize(mouth_img, (mouth_w, mouth_h))
                
                # 合成
                result = face_img.copy()
                
                # 如果有alpha通道，进行透明合成
                if mouth_img.shape[2] == 4:
                    alpha = mouth_img[:, :, 3] / 255.0
                    for c in range(3):
                        result[mouth_y:mouth_y+mouth_h, mouth_x:mouth_x+mouth_w, c] = \
                            alpha * mouth_img[:, :, c] + \
                            (1 - alpha) * result[mouth_y:mouth_y+mouth_h, mouth_x:mouth_x+mouth_w, c]
                else:
                    result[mouth_y:mouth_y+mouth_h, mouth_x:mouth_x+mouth_w] = mouth_img[:, :, :3]
            else:
                result = face_img.copy()
            
            frame_path = os.path.join(output_dir, f"frame_{i:05d}.png")
            cv2.imwrite(frame_path, result)
            frame_paths.append(frame_path)
        
        return frame_paths


class SimpleMouthAnimator:
    """
    简单嘴型动画器 - 不需要嘴型素材
    
    通过简单的图像变形模拟嘴型变化（适用于已有动漫人物图像）
    """
    
    def __init__(self, fps: int = 25):
        """
        初始化简单嘴型动画器
        
        Args:
            fps: 帧率
        """
        self.fps = fps
        self.lipsync_engine = AnimeLipSync(fps=fps)
    
    def animate_static_image(
        self,
        image_path: str,
        audio_path: str,
        output_video_path: str,
        mouth_region: Optional[Tuple[int, int, int, int]] = None
    ) -> str:
        """
        为静态图像添加简单的嘴型动画
        
        原理：基于音频能量轻微缩放嘴部区域，模拟说话效果
        
        Args:
            image_path: 静态图像路径
            audio_path: 音频路径
            output_video_path: 输出视频路径
            mouth_region: 嘴部区域 (x, y, w, h)
            
        Returns:
            输出视频路径
        """
        import cv2
        
        # 分析音频
        mouth_timeline = self.lipsync_engine.generate_mouth_timeline(audio_path)
        
        # 读取图像
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        h, w = img.shape[:2]
        
        # 如果没有指定嘴部区域，使用默认位置
        if mouth_region is None:
            # 默认嘴部区域（图像中下部）
            mx = int(w * 0.4)
            my = int(h * 0.55)
            mw = int(w * 0.2)
            mh = int(h * 0.1)
        else:
            mx, my, mw, mh = mouth_region
        
        # 创建临时目录
        temp_dir = tempfile.mkdtemp()
        
        try:
            # 生成帧
            frame_idx = 0
            for segment in mouth_timeline:
                # 计算帧数
                start_frame = int(segment['start'] * self.fps)
                end_frame = int(segment['end'] * self.fps)
                
                # 根据嘴型确定缩放
                shape = segment['shape']
                intensity = segment['intensity']
                
                if shape == 'closed':
                    scale_y = 1.0
                elif shape == 'e':
                    scale_y = 1.0 + intensity * 0.05
                elif shape == 'i':
                    scale_y = 1.0 + intensity * 0.08
                elif shape == 'o':
                    scale_y = 1.0 + intensity * 0.12
                elif shape == 'a':
                    scale_y = 1.0 + intensity * 0.15
                else:
                    scale_y = 1.0 + intensity * 0.1
                
                for _ in range(start_frame, end_frame):
                    frame = img.copy()
                    
                    # 简单的嘴部区域变形（纵向拉伸）
                    if scale_y != 1.0:
                        # 提取嘴部区域
                        mouth_crop = img[my:my+mh, mx:mx+mw].copy()
                        
                        # 缩放
                        new_mh = int(mh * scale_y)
                        mouth_scaled = cv2.resize(mouth_crop, (mw, new_mh))
                        
                        # 放回（居中）
                        offset = (new_mh - mh) // 2
                        if new_mh > mh:
                            # 放大了，需要裁剪
                            frame[my:my+mh, mx:mx+mw] = mouth_scaled[offset:offset+mh, :]
                        else:
                            # 缩小了（不太可能发生）
                            frame[my:my+mh, mx:mx+mw] = mouth_scaled
                    
                    frame_path = os.path.join(temp_dir, f"frame_{frame_idx:05d}.png")
                    cv2.imwrite(frame_path, frame)
                    frame_idx += 1
            
            # 如果没有生成帧，复制原图
            if frame_idx == 0:
                duration = self.lipsync_engine._get_audio_duration(audio_path)
                for i in range(int(duration * self.fps)):
                    frame_path = os.path.join(temp_dir, f"frame_{i:05d}.png")
                    cv2.imwrite(frame_path, img)
            
            # 合成视频
            temp_video = os.path.join(temp_dir, "temp_video.mp4")
            cmd = [
                'ffmpeg', '-y',
                '-framerate', str(self.fps),
                '-i', os.path.join(temp_dir, 'frame_%05d.png'),
                '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p',
                '-preset', 'fast',
                temp_video
            ]
            subprocess.run(cmd, capture_output=True, check=True)
            
            # 添加音频
            os.makedirs(os.path.dirname(output_video_path) or '.', exist_ok=True)
            cmd = [
                'ffmpeg', '-y',
                '-i', temp_video,
                '-i', audio_path,
                '-c:v', 'copy',
                '-c:a', 'aac',
                '-shortest',
                output_video_path
            ]
            subprocess.run(cmd, capture_output=True, check=True)
            
            return output_video_path
            
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


def create_lipsync_engine(
    mode: str = "anime",
    mouth_assets_dir: Optional[str] = None,
    fps: int = 25
) -> AnimeLipSync:
    """
    创建嘴型同步引擎
    
    Args:
        mode: 模式 ("anime" 或 "simple")
        mouth_assets_dir: 嘴型素材目录
        fps: 帧率
        
    Returns:
        AnimeLipSync实例
    """
    return AnimeLipSync(
        mouth_assets_dir=mouth_assets_dir,
        fps=fps,
        use_phoneme=(mode == "phoneme")
    )


if __name__ == "__main__":
    # 测试代码
    import argparse
    
    parser = argparse.ArgumentParser(description='Anime LipSync Engine')
    parser.add_argument('--audio', type=str, required=True, help='Audio file path')
    parser.add_argument('--output', type=str, default='mouth_timeline.json', help='Output JSON path')
    
    args = parser.parse_args()
    
    engine = AnimeLipSync(fps=25)
    timeline = engine.generate_mouth_timeline(args.audio)
    
    with open(args.output, 'w') as f:
        json.dump(timeline, f, indent=2)
    
    print(f"✓ 嘴型时间轴已保存: {args.output}")
    print(f"  帧数: {len(timeline)}")
    
    # 统计嘴型分布
    shape_counts = {}
    for frame in timeline:
        shape = frame['shape']
        shape_counts[shape] = shape_counts.get(shape, 0) + 1
    
    print(f"  嘴型分布:")
    for shape, count in sorted(shape_counts.items()):
        print(f"    {shape}: {count}")






