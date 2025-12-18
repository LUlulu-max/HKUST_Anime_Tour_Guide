#!/usr/bin/env python3
"""
动漫嘴形同步 - 视频版本

专门针对动作库视频的嘴形同步：
1. 从动作库视频中提取每一帧
2. 只对嘴巴区域进行嘴形驱动
3. 将驱动后的嘴巴区域替换回原帧
4. 合成最终视频
"""

import os
import cv2
import numpy as np
import subprocess
import tempfile
import shutil
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from .anime_lipsync import AnimeLipSync, MouthShape
from .video_action_library import MouthRegionExtractor


class AnimeLipSyncVideo:
    """
    动漫视频嘴形同步引擎
    
    工作流程：
    1. 读取动作库视频
    2. 提取每一帧
    3. 分析音频生成嘴形时间轴
    4. 对每帧的嘴巴区域进行嘴形驱动
    5. 替换嘴巴区域
    6. 合成新视频
    """
    
    def __init__(
        self,
        fps: int = 25,
        mouth_region: Optional[Tuple[int, int, int, int]] = None
    ):
        """
        初始化视频嘴形同步引擎
        
        Args:
            fps: 视频帧率
            mouth_region: 嘴巴区域 (x, y, width, height)，如果为None则自动检测
        """
        self.fps = fps
        self.lipsync_engine = AnimeLipSync(fps=fps)
        self.mouth_extractor = MouthRegionExtractor(
            mouth_region=mouth_region,
            auto_detect=(mouth_region is None)
        )
        
        print(f"✓ 视频嘴形同步引擎初始化完成")
        print(f"  帧率: {fps} FPS")
    
    def sync_video_mouth(
        self,
        action_video_path: str,
        audio_path: str,
        output_path: str,
        mouth_assets_dir: Optional[str] = None
    ) -> str:
        """
        对动作库视频进行嘴形同步
        
        Args:
            action_video_path: 动作库视频路径
            audio_path: 音频路径
            output_path: 输出视频路径
            mouth_assets_dir: 嘴形素材目录（可选）
            
        Returns:
            输出视频路径
        """
        print(f"\n{'='*60}")
        print(f"🎬 开始视频嘴形同步...")
        print(f"  动作视频: {action_video_path}")
        print(f"  音频: {audio_path}")
        print(f"{'='*60}")
        
        # 步骤1: 分析音频生成嘴形时间轴
        print("\n📊 步骤1: 分析音频...")
        mouth_timeline = self.lipsync_engine.generate_mouth_timeline(audio_path)
        print(f"  嘴形片段数: {len(mouth_timeline)}")
        
        # 步骤2: 读取动作视频
        print("\n🎥 步骤2: 读取动作视频...")
        cap = cv2.VideoCapture(action_video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {action_video_path}")
        
        video_fps = int(cap.get(cv2.CAP_PROP_FPS))
        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"  分辨率: {video_width}x{video_height}")
        print(f"  帧率: {video_fps} FPS")
        print(f"  总帧数: {total_frames}")
        
        # 获取音频时长
        audio_duration = self.lipsync_engine._get_audio_duration(audio_path)
        target_frames = int(audio_duration * video_fps)
        
        # 步骤3: 提取并处理每一帧
        print("\n🎨 步骤3: 处理视频帧（只驱动嘴巴区域）...")
        temp_dir = tempfile.mkdtemp()
        
        try:
            frame_idx = 0
            processed_frames = []
            
            # 检测第一帧的嘴巴区域（用于后续所有帧）
            ret, first_frame = cap.read()
            if not ret:
                raise ValueError("无法读取视频第一帧")
            
            mouth_roi, mouth_region = self.mouth_extractor.extract_mouth_region(first_frame, 0)
            print(f"  检测到嘴巴区域: {mouth_region}")
            
            # 重置视频
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            # 处理每一帧
            while frame_idx < target_frames:
                ret, frame = cap.read()
                if not ret:
                    # 如果视频结束，循环播放
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if not ret:
                        break
                
                # 获取当前时间的嘴形
                t = frame_idx / video_fps
                mouth_shape = self._get_mouth_shape_at_time(mouth_timeline, t)
                
                # 提取嘴巴区域
                mouth_roi, _ = self.mouth_extractor.extract_mouth_region(frame, frame_idx)
                
                # 根据嘴形修改嘴巴区域（简单变形）
                modified_mouth = self._apply_mouth_shape(mouth_roi, mouth_shape)
                
                # 替换嘴巴区域
                result_frame = self.mouth_extractor.replace_mouth_region(
                    frame, modified_mouth, mouth_region
                )
                
                # 保存帧
                frame_path = os.path.join(temp_dir, f"frame_{frame_idx:05d}.png")
                cv2.imwrite(frame_path, result_frame)
                processed_frames.append(frame_path)
                
                frame_idx += 1
                
                if frame_idx % 30 == 0:
                    print(f"    已处理 {frame_idx}/{target_frames} 帧")
            
            cap.release()
            
            print(f"  完成！共处理 {len(processed_frames)} 帧")
            
            # 步骤4: 合成视频
            print("\n🎬 步骤4: 合成视频...")
            temp_video = os.path.join(temp_dir, "temp_video.mp4")
            self._frames_to_video(temp_dir, temp_video, video_fps)
            
            # 步骤5: 添加音频
            print("\n🔊 步骤5: 添加音频...")
            os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
            self._add_audio(temp_video, audio_path, output_path)
            
            print(f"\n{'='*60}")
            print(f"✓ 视频嘴形同步完成!")
            print(f"  输出: {output_path}")
            print(f"{'='*60}\n")
            
            return output_path
            
        finally:
            cap.release()
            shutil.rmtree(temp_dir, ignore_errors=True)
    
    def _get_mouth_shape_at_time(
        self,
        mouth_timeline: List[Dict],
        t: float
    ) -> str:
        """获取指定时间的嘴形"""
        for mouth in mouth_timeline:
            if mouth['start'] <= t < mouth['end']:
                return mouth.get('shape', 'closed')
        return 'closed'
    
    def _apply_mouth_shape(
        self,
        mouth_roi: np.ndarray,
        shape: str
    ) -> np.ndarray:
        """
        对嘴巴区域应用嘴形
        
        简单实现：根据嘴形进行轻微变形
        """
        h, w = mouth_roi.shape[:2]
        result = mouth_roi.copy()
        
        # 根据嘴形进行不同的变形
        if shape == 'closed':
            # 闭嘴：压缩高度
            scale_y = 0.85
            new_h = int(h * scale_y)
            result = cv2.resize(mouth_roi, (w, new_h))
            result = cv2.resize(result, (w, h))
        elif shape == 'a':
            # 张大嘴：增加高度
            scale_y = 1.15
            new_h = int(h * scale_y)
            result = cv2.resize(mouth_roi, (w, new_h))
            # 裁剪或填充回原尺寸
            if new_h > h:
                result = result[:h, :]
            else:
                pad = np.zeros((h - new_h, w, 3), dtype=result.dtype)
                result = np.vstack([result, pad])
        elif shape == 'o':
            # 圆形：同时增加高度和宽度
            scale = 1.1
            new_h = int(h * scale)
            new_w = int(w * scale)
            result = cv2.resize(mouth_roi, (new_w, new_h))
            # 裁剪回原尺寸
            if new_h > h or new_w > w:
                result = result[:h, :w]
            else:
                pad_h = (h - new_h) // 2
                pad_w = (w - new_w) // 2
                result = cv2.copyMakeBorder(
                    result, pad_h, h - new_h - pad_h,
                    pad_w, w - new_w - pad_w,
                    cv2.BORDER_REPLICATE
                )
        elif shape == 'i':
            # 横向展开：增加宽度
            scale_x = 1.1
            new_w = int(w * scale_x)
            result = cv2.resize(mouth_roi, (new_w, h))
            if new_w > w:
                result = result[:, :w]
            else:
                pad = np.zeros((h, w - new_w, 3), dtype=result.dtype)
                result = np.hstack([result, pad])
        # e 和 u 保持原样或轻微调整
        
        return result
    
    def _frames_to_video(self, frames_dir: str, output_path: str, fps: int):
        """帧序列转视频"""
        cmd = [
            'ffmpeg', '-y',
            '-framerate', str(fps),
            '-i', os.path.join(frames_dir, 'frame_%05d.png'),
            '-c:v', 'libx264',
            '-pix_fmt', 'yuv420p',
            '-preset', 'fast',
            '-crf', '23',
            output_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)
    
    def _add_audio(self, video_path: str, audio_path: str, output_path: str):
        """添加音频到视频"""
        cmd = [
            'ffmpeg', '-y',
            '-i', video_path,
            '-i', audio_path,
            '-c:v', 'copy',
            '-c:a', 'aac',
            '-b:a', '192k',
            '-shortest',
            output_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)


def create_lipsync_video_engine(
    fps: int = 25,
    mouth_region: Optional[Tuple[int, int, int, int]] = None
) -> AnimeLipSyncVideo:
    """创建视频嘴形同步引擎"""
    return AnimeLipSyncVideo(fps=fps, mouth_region=mouth_region)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='视频嘴形同步测试')
    parser.add_argument('--video', type=str, required=True, help='动作视频路径')
    parser.add_argument('--audio', type=str, required=True, help='音频路径')
    parser.add_argument('--output', type=str, required=True, help='输出路径')
    
    args = parser.parse_args()
    
    engine = AnimeLipSyncVideo(fps=25)
    engine.sync_video_mouth(args.video, args.audio, args.output)






