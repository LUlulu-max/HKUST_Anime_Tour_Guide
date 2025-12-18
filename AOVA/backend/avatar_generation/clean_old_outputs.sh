#!/bin/bash
# 清理旧的动作帧（V2版本遗留文件）
# 只保留6个新姿态：neutral, wave, present, shake_head, nod, shrug

echo "清理Avatar Creation V2遗留文件..."
echo ""

# 要删除的旧动作名称
OLD_ACTIONS="greeting introduce reminder encouragement uncertain"

# 查找所有avatars_output目录
find ./avatars_output -type d -name "02_poses" -o -name "03_action_frames" -o -name "04_action_frames_nobg" | while read dir; do
    echo "检查目录: $dir"
    
    for action in $OLD_ACTIONS; do
        # 删除pose文件
        if [ -f "$dir/pose_${action}.png" ]; then
            echo "  删除: $dir/pose_${action}.png"
            rm -f "$dir/pose_${action}.png"
        fi
        if [ -f "$dir/pose_${action}.json" ]; then
            echo "  删除: $dir/pose_${action}.json"
            rm -f "$dir/pose_${action}.json"
        fi
        
        # 删除action frame文件
        if [ -f "$dir/${action}.png" ]; then
            echo "  删除: $dir/${action}.png"
            rm -f "$dir/${action}.png"
        fi
    done
done

echo ""
echo "✅ 清理完成！"
echo ""
echo "保留的6个姿态："
echo "  - neutral (站立，双手下垂)"
echo "  - wave (左手举起挥手)"
echo "  - present (右手做介绍手势)"
echo "  - shake_head (双手胸前交叉)"
echo "  - nod (点头)"
echo "  - shrug (耸肩)"


