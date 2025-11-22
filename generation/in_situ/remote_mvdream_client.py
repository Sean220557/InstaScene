#!/usr/bin/env python3
"""
Remote MVDream Client - 在远程服务器上运行MVDream生成
"""

import os
import json
import pickle
import torch
from pathlib import Path
from typing import Dict, List
from PIL import Image

from .mvdream_generator import MVDreamGenerator


class RemoteMVDreamClient:
    """
    远程MVDream客户端
    
    使用方式:
    1. 在本地服务器保存conditioning views到文件
    2. 将文件传输到远程服务器
    3. 在远程服务器运行生成
    4. 将生成结果传回本地
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.generator = MVDreamGenerator(device=device)
    
    def save_conditioning_data(
        self,
        conditioning_views: Dict,
        generation_view_indices: List[int],
        cameras: List,
        prompt: str,
        output_path: str
    ):
        """
        保存conditioning data到文件，用于传输到远程服务器
        """
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存配置
        config = {
            'generation_view_indices': generation_view_indices,
            'prompt': prompt,
            'num_views': len(conditioning_views)
        }
        
        with open(output_path / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
        
        # 保存conditioning views
        for vid, view_data in conditioning_views.items():
            view_dir = output_path / f'view_{vid}'
            view_dir.mkdir(exist_ok=True)
            
            # 保存图像
            if 'image' in view_data:
                img_tensor = view_data['image']
                if img_tensor.dim() == 3:
                    img_np = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
                    img_np = (img_np * 255).astype('uint8')
                    img = Image.fromarray(img_np)
                    img.save(view_dir / 'image.png')
            
            # 保存depth
            if 'depth' in view_data:
                depth_tensor = view_data['depth'].detach().cpu()
                torch.save(depth_tensor, view_dir / 'depth.pt')
            
            # 保存normal
            if 'normal' in view_data and view_data['normal'] is not None:
                normal_tensor = view_data['normal'].detach().cpu()
                torch.save(normal_tensor, view_dir / 'normal.pt')
            
            # 保存camera (pickle)
            if 'camera' in view_data:
                with open(view_dir / 'camera.pkl', 'wb') as f:
                    pickle.dump(view_data['camera'], f)
        
        # 保存generation cameras
        cameras_dir = output_path / 'generation_cameras'
        cameras_dir.mkdir(exist_ok=True)
        for i, cam in enumerate(cameras):
            with open(cameras_dir / f'camera_{i}.pkl', 'wb') as f:
                pickle.dump(cam, f)
        
        print(f"✓ Saved conditioning data to: {output_path}")
        print(f"  Transfer this directory to remote server")
    
    def load_and_generate(
        self,
        input_path: str,
        output_path: str,
        num_inference_steps: int = 20
    ):
        """
        从文件加载conditioning data并生成
        在远程服务器上运行
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 加载配置
        with open(input_path / 'config.json', 'r') as f:
            config = json.load(f)
        
        print(f"Loading conditioning data from: {input_path}")
        print(f"Prompt: {config['prompt']}")
        print(f"Generating {len(config['generation_view_indices'])} views")
        
        # 加载MVDream模型
        print("\nLoading MVDream model...")
        self.generator.load_model()
        
        # 加载conditioning views
        conditioning_views = {}
        for view_dir in sorted(input_path.glob('view_*')):
            vid = int(view_dir.name.split('_')[1])
            
            view_data = {}
            
            # 加载图像
            img_path = view_dir / 'image.png'
            if img_path.exists():
                view_data['image'] = Image.open(img_path)
            
            # 加载depth
            depth_path = view_dir / 'depth.pt'
            if depth_path.exists():
                view_data['depth'] = torch.load(depth_path).to(self.device)
            
            # 加载normal
            normal_path = view_dir / 'normal.pt'
            if normal_path.exists():
                view_data['normal'] = torch.load(normal_path).to(self.device)
            
            # 加载camera
            camera_path = view_dir / 'camera.pkl'
            if camera_path.exists():
                with open(camera_path, 'rb') as f:
                    view_data['camera'] = pickle.load(f)
            
            conditioning_views[vid] = view_data
        
        # 加载generation cameras
        cameras = []
        cameras_dir = input_path / 'generation_cameras'
        for cam_file in sorted(cameras_dir.glob('camera_*.pkl')):
            with open(cam_file, 'rb') as f:
                cameras.append(pickle.load(f))
        
        print(f"Loaded {len(conditioning_views)} conditioning views")
        print(f"Loaded {len(cameras)} generation cameras")
        
        # 准备source data
        source_cameras = [v['camera'] for v in conditioning_views.values()]
        source_depths = [v.get('depth', None) for v in conditioning_views.values()]
        source_normals = [v.get('normal', None) for v in conditioning_views.values()]
        
        # 生成
        print("\nGenerating views...")
        generated_views = self.generator.generate_completion_views(
            conditioning_views=conditioning_views,
            generation_view_indices=config['generation_view_indices'],
            cameras=cameras,
            prompt=config['prompt'],
            num_inference_steps=num_inference_steps,
            source_cameras=source_cameras,
            source_depths=source_depths,
            source_normals=source_normals
        )
        
        # 保存生成结果
        for view_id, img in generated_views.items():
            img.save(output_path / f'generated_view_{view_id}.png')
        
        print(f"\n✓ Saved {len(generated_views)} generated views to: {output_path}")
        print(f"  Transfer this directory back to local server")
        
        return generated_views


def main():
    """命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Remote MVDream Generation')
    parser.add_argument('--mode', choices=['save', 'generate'], required=True,
                       help='save: prepare data for remote | generate: run on remote')
    parser.add_argument('--input', type=str, required=True,
                       help='Input directory')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--steps', type=int, default=20,
                       help='Number of inference steps')
    
    args = parser.parse_args()
    
    client = RemoteMVDreamClient()
    
    if args.mode == 'generate':
        client.load_and_generate(
            input_path=args.input,
            output_path=args.output,
            num_inference_steps=args.steps
        )
    else:
        print("Use save_conditioning_data() in your pipeline code")


if __name__ == '__main__':
    main()
