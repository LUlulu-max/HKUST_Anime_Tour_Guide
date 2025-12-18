#!/usr/bin/env python3
"""
AOVA Avatar Training Script
使用LoRA技术训练个性化数字人形象

Usage:
    python train_avatar.py \
        --avatar_id <id> \
        --images_dir <path> \
        --output_dir <path>
"""

import argparse
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from diffusers.loaders import AttnProcsLayers
from diffusers.models.attention_processor import LoRAAttnProcessor
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import json
from datetime import datetime

# Import preprocessing
from avatar_generation.preprocess import ImagePreprocessor


class AvatarDataset(Dataset):
    """Dataset for avatar training images"""
    
    def __init__(self, image_paths, size=512):
        self.image_paths = image_paths
        self.size = size
        
        self.transform = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        image = self.transform(image)
        return {'pixel_values': image}


class AvatarTrainer:
    """LoRA训练器（轻量化）"""
    
    def __init__(
        self,
        base_model_path: str,
        output_dir: str,
        device: str = 'cuda'
    ):
        self.base_model_path = base_model_path
        self.output_dir = output_dir
        self.device = device
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 加载基础模型
        print("Loading base model...")
        self.pipe = StableDiffusionPipeline.from_single_file(
            base_model_path,
            torch_dtype=torch.float16,
            safety_checker=None
        ).to(device)
        
        # 优化内存
        self.pipe.enable_xformers_memory_efficient_attention()
        self.pipe.enable_vae_slicing()
        
        print("Model loaded!")
    
    def setup_lora(self, rank: int = 32):
        """设置LoRA层"""
        print(f"Setting up LoRA with rank={rank}...")
        
        # 为UNet添加LoRA层
        lora_attn_procs = {}
        for name in self.pipe.unet.attn_processors.keys():
            cross_attention_dim = None if name.endswith("attn1.processor") else self.pipe.unet.config.cross_attention_dim
            if name.startswith("mid_block"):
                hidden_size = self.pipe.unet.config.block_out_channels[-1]
            elif name.startswith("up_blocks"):
                block_id = int(name[len("up_blocks.")])
                hidden_size = list(reversed(self.pipe.unet.config.block_out_channels))[block_id]
            elif name.startswith("down_blocks"):
                block_id = int(name[len("down_blocks.")])
                hidden_size = self.pipe.unet.config.block_out_channels[block_id]
            
            lora_attn_procs[name] = LoRAAttnProcessor(
                hidden_size=hidden_size,
                cross_attention_dim=cross_attention_dim,
                rank=rank
            )
        
        self.pipe.unet.set_attn_processor(lora_attn_procs)
        
        # 获取可训练参数
        self.lora_layers = AttnProcsLayers(self.pipe.unet.attn_processors)
        
        print(f"LoRA setup complete! Trainable parameters: {sum(p.numel() for p in self.lora_layers.parameters())}")
    
    def train(
        self,
        train_dataloader: DataLoader,
        num_steps: int = 1000,
        learning_rate: float = 1e-4,
        save_every: int = 100
    ):
        """训练LoRA"""
        print(f"\nStarting training for {num_steps} steps...")
        
        # 优化器
        optimizer = torch.optim.AdamW(
            self.lora_layers.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=1e-2,
            eps=1e-8
        )
        
        # 训练循环
        self.pipe.unet.train()
        self.lora_layers.train()
        
        progress_bar = tqdm(range(num_steps), desc="Training")
        
        step = 0
        epoch = 0
        
        while step < num_steps:
            for batch in train_dataloader:
                if step >= num_steps:
                    break
                
                # 准备数据
                latents = self.pipe.vae.encode(
                    batch['pixel_values'].to(self.device, dtype=torch.float16)
                ).latent_dist.sample() * 0.18215
                
                # 添加噪声
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, self.pipe.scheduler.config.num_train_timesteps,
                    (latents.shape[0],), device=latents.device
                ).long()
                
                noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timesteps)
                
                # 前向传播
                encoder_hidden_states = self.pipe.text_encoder(
                    torch.zeros(latents.shape[0], 77, dtype=torch.long, device=self.device)
                )[0]
                
                model_pred = self.pipe.unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states
                ).sample
                
                # 计算损失
                loss = torch.nn.functional.mse_loss(model_pred, noise, reduction="mean")
                
                # 反向传播
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                
                # 更新进度
                progress_bar.update(1)
                progress_bar.set_postfix({'loss': loss.item()})
                
                step += 1
                
                # 保存检查点
                if step % save_every == 0:
                    self.save_lora(f"checkpoint-{step}")
            
            epoch += 1
        
        # 保存最终模型
        self.save_lora("final")
        print("\nTraining completed!")
    
    def save_lora(self, name: str):
        """保存LoRA权重"""
        save_path = os.path.join(self.output_dir, f"{name}.safetensors")
        self.pipe.save_lora_weights(save_path)
        print(f"Saved LoRA weights to {save_path}")
    
    def generate_base_avatar(
        self,
        prompt: str = "professional portrait, neutral expression, front facing",
        negative_prompt: str = "side view, smiling, blurry",
        seed: int = 42
    ):
        """生成基础形象"""
        print("\nGenerating base avatar image...")
        
        self.pipe.unet.eval()
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=50,
            guidance_scale=7.5,
            generator=generator,
            height=768,
            width=512
        ).images[0]
        
        # 保存
        output_path = os.path.join(self.output_dir, "base_avatar.png")
        image.save(output_path)
        print(f"Base avatar saved to {output_path}")
        
        return image, output_path


def main():
    parser = argparse.ArgumentParser(description='Train Avatar LoRA')
    parser.add_argument('--avatar_id', type=str, required=True, help='Avatar ID')
    parser.add_argument('--images_dir', type=str, required=True, help='Directory with training images')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--base_model', type=str, default='~/AOVA/models/sd15/v1-5-pruned.safetensors',
                        help='Path to base SD model')
    parser.add_argument('--steps', type=int, default=1000, help='Training steps')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--lora_rank', type=int, default=32, help='LoRA rank')
    parser.add_argument('--save_every', type=int, default=100, help='Save checkpoint every N steps')
    
    args = parser.parse_args()
    
    # 展开路径
    args.base_model = os.path.expanduser(args.base_model)
    args.images_dir = os.path.expanduser(args.images_dir)
    args.output_dir = os.path.expanduser(args.output_dir)
    
    print("="*50)
    print("AOVA Avatar Training")
    print("="*50)
    print(f"Avatar ID: {args.avatar_id}")
    print(f"Images Directory: {args.images_dir}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Training Steps: {args.steps}")
    print("="*50)
    
    # Step 1: 预处理图片
    print("\nStep 1: Preprocessing images...")
    preprocessor = ImagePreprocessor()
    
    image_files = [
        os.path.join(args.images_dir, f)
        for f in os.listdir(args.images_dir)
        if f.endswith(('.png', '.jpg', '.jpeg'))
    ]
    
    processed_dir = os.path.join(args.output_dir, 'processed')
    processed_images = preprocessor.process_images(image_files, processed_dir)
    
    if len(processed_images) == 0:
        print("No valid images found after preprocessing!")
        sys.exit(1)
    
    print(f"Processed {len(processed_images)} images")
    
    # Step 2: 创建数据集
    print("\nStep 2: Creating dataset...")
    image_paths = [img['path'] for img in processed_images]
    dataset = AvatarDataset(image_paths, size=512)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2
    )
    
    # Step 3: 初始化训练器
    print("\nStep 3: Initializing trainer...")
    trainer = AvatarTrainer(
        base_model_path=args.base_model,
        output_dir=args.output_dir,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Step 4: 设置LoRA
    trainer.setup_lora(rank=args.lora_rank)
    
    # Step 5: 训练
    print("\nStep 4: Training...")
    trainer.train(
        train_dataloader=dataloader,
        num_steps=args.steps,
        learning_rate=args.lr,
        save_every=args.save_every
    )
    
    # Step 6: 生成基础形象
    print("\nStep 5: Generating base avatar...")
    image, image_path = trainer.generate_base_avatar()
    
    # Step 7: 保存元数据
    metadata = {
        'avatar_id': args.avatar_id,
        'training_steps': args.steps,
        'lora_rank': args.lora_rank,
        'num_images': len(processed_images),
        'base_avatar_path': image_path,
        'lora_path': os.path.join(args.output_dir, 'final.safetensors'),
        'trained_at': datetime.now().isoformat(),
        'status': 'completed'
    }
    
    with open(os.path.join(args.output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\n" + "="*50)
    print("Training completed successfully!")
    print(f"LoRA weights: {os.path.join(args.output_dir, 'final.safetensors')}")
    print(f"Base avatar: {image_path}")
    print("="*50)


if __name__ == '__main__':
    main()






