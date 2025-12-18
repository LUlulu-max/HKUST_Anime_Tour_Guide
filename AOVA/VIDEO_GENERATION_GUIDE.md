# 从动作帧生成3-5秒视频的建议

## 当前已有的功能

### 1. VideoComposer类 (`frame_interpolation.py`)
已有基础视频合成功能：
- `frames_to_video()` - 将帧序列转换为视频
- `create_animation_from_action_frames()` - 从动作帧创建动画
- 支持帧插值（RIFE或简单混合）

### 2. 动作帧结构
当前有6个动作帧：
- neutral（中性站立）
- wave（挥手）
- present（介绍手势）
- shake_head（摇头）
- nod（点头）
- shrug（耸肩）

## 生成3-5秒视频的方案

### 方案1：简单循环播放（推荐用于快速测试）
**时长**: 3-5秒
**帧率**: 30fps
**总帧数**: 90-150帧

**实现思路**:
1. 选择1-2个主要动作（如neutral → wave → neutral）
2. 使用帧插值在动作之间平滑过渡
3. 循环播放或单次播放

**优点**:
- 实现简单
- 渲染快速
- 适合展示基本动作

**缺点**:
- 动作较简单
- 可能显得重复

### 方案2：动作序列动画（推荐用于正式使用）
**时长**: 3-5秒
**帧率**: 30fps
**动作序列**: 多个动作平滑过渡

**实现思路**:
1. 定义动作序列：neutral → wave → present → shake_head → nod → neutral
2. 每个动作持续0.5-1秒（15-30帧）
3. 使用帧插值在动作之间创建平滑过渡（10-15帧过渡）
4. 可以添加循环或淡入淡出效果

**动作时间分配示例（4秒视频）**:
```
0.0s - 0.5s: neutral（15帧）
0.5s - 1.0s: neutral → wave 过渡（15帧）
1.0s - 1.5s: wave（15帧）
1.5s - 2.0s: wave → present 过渡（15帧）
2.0s - 2.5s: present（15帧）
2.5s - 3.0s: present → shake_head 过渡（15帧）
3.0s - 3.5s: shake_head（15帧）
3.5s - 4.0s: shake_head → neutral 过渡（15帧）
```

**优点**:
- 动作丰富
- 过渡自然
- 适合正式展示

**缺点**:
- 需要更多计算
- 渲染时间较长

### 方案3：单动作循环（适合特定场景）
**时长**: 3-5秒
**实现**: 选择一个动作，循环播放

**适用场景**:
- 欢迎动画（wave循环）
- 介绍动画（present循环）
- 等待动画（neutral循环）

## 实现建议

### 使用现有VideoComposer

```python
from frame_interpolation import VideoComposer, FrameInterpolator

# 初始化
composer = VideoComposer()
interpolator = FrameInterpolator()

# 方案1：简单循环
action_frames_dir = "path/to/03_action_frames"
output_video = "output.mp4"

# 使用现有的create_animation_from_action_frames
composer.create_animation_from_action_frames(
    action_frames_dir=action_frames_dir,
    output_path=output_video,
    fps=30,
    duration=4.0,  # 4秒
    transition_frames=15  # 每个过渡15帧
)
```

### 自定义实现（更灵活）

```python
import cv2
import numpy as np
from frame_interpolation import VideoComposer, FrameInterpolator

def create_action_video(
    action_frames_dir: str,
    output_path: str,
    duration: float = 4.0,  # 秒
    fps: int = 30,
    action_sequence: List[str] = None,
    transition_duration: float = 0.5  # 每个过渡的秒数
):
    """
    创建动作视频
    
    Args:
        action_frames_dir: 动作帧目录
        output_path: 输出视频路径
        duration: 总时长（秒）
        fps: 帧率
        action_sequence: 动作序列，如 ['neutral', 'wave', 'present', 'neutral']
        transition_duration: 每个过渡的时长（秒）
    """
    composer = VideoComposer()
    interpolator = FrameInterpolator()
    
    # 默认动作序列
    if action_sequence is None:
        action_sequence = ['neutral', 'wave', 'present', 'shake_head', 'nod', 'neutral']
    
    # 计算每个动作的帧数
    total_frames = int(duration * fps)
    num_actions = len(action_sequence)
    transition_frames = int(transition_duration * fps)
    
    # 每个动作的帧数（减去过渡帧）
    action_frames = (total_frames - (num_actions - 1) * transition_frames) // num_actions
    
    # 生成帧序列
    frames = []
    for i, action in enumerate(action_sequence):
        # 加载动作帧
        action_path = os.path.join(action_frames_dir, f'{action}.png')
        action_img = cv2.imread(action_path)
        
        if i == 0:
            # 第一个动作：直接添加
            frames.extend([action_img] * action_frames)
        else:
            # 后续动作：先过渡，再添加动作帧
            prev_action = action_sequence[i-1]
            prev_path = os.path.join(action_frames_dir, f'{prev_action}.png')
            prev_img = cv2.imread(prev_path)
            
            # 生成过渡帧
            transition_frames_list = interpolator.interpolate_frames(
                prev_img, action_img, 
                num_intermediate=transition_frames,
                easing='ease_in_out'
            )
            frames.extend(transition_frames_list)
            
            # 添加动作帧
            frames.extend([action_img] * action_frames)
    
    # 保存临时帧
    temp_dir = tempfile.mkdtemp()
    for i, frame in enumerate(frames):
        cv2.imwrite(os.path.join(temp_dir, f'frame_{i:05d}.png'), frame)
    
    # 转换为视频
    composer.frames_to_video(
        frame_dir=temp_dir,
        output_path=output_path,
        fps=fps
    )
    
    # 清理临时文件
    shutil.rmtree(temp_dir)
    
    print(f"✓ 视频已生成: {output_path} ({duration}秒, {fps}fps)")
```

## 推荐配置

### 快速预览（3秒）
- **时长**: 3秒
- **帧率**: 30fps
- **动作**: neutral → wave → neutral
- **过渡**: 10帧（0.33秒）

### 标准展示（4秒）
- **时长**: 4秒
- **帧率**: 30fps
- **动作**: neutral → wave → present → neutral
- **过渡**: 15帧（0.5秒）

### 完整展示（5秒）
- **时长**: 5秒
- **帧率**: 30fps
- **动作**: 所有6个动作
- **过渡**: 15帧（0.5秒）

## 优化建议

1. **帧插值质量**
   - 如果有GPU，使用RIFE插值（更平滑）
   - 否则使用简单混合（速度更快）

2. **动作选择**
   - 根据使用场景选择动作
   - 欢迎场景：wave
   - 介绍场景：present
   - 提醒场景：shake_head

3. **循环播放**
   - 可以设置视频循环播放
   - 在HTML中使用`<video loop>`

4. **添加音频（可选）**
   - 使用`composer.add_audio_to_video()`添加背景音乐
   - 或使用TTS生成语音同步

