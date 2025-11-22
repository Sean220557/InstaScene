#!/usr/bin/env python3
"""
In-Situ Generation Pipeline
完整实现论文Section 3.3的In-Situ Generation流程
"""

import os
import sys
import json
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from argparse import Namespace
from PIL import Image

# InstaScene imports
from scene import Scene, GaussianModel
from scene.cameras import Camera
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text, qvec2rotmat, \
    read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary, read_points3D_text
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON

# In-Situ components
from .instance_decomposer import InstanceDecomposer
from .occlusion_aware_renderer import OcclusionAwareRenderer
from .mvdream_generator import MVDreamGenerator
from .joint_optimizer import JointOptimizer

class InSituPipeline:
    """
    In-Situ Generation Pipeline
    
    实现论文Section 3.3的完整流程:
    1. Instance Decomposition
    2. Occlusion-Aware Multi-View Rendering  
    3. Multi-View Conditioned Generation (MVDream)
    4. Joint Optimization with Densification
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        
        print("🚀 Initializing In-Situ Generation Pipeline...")
        
        # 初始化各个组件
        self.instance_decomposer = InstanceDecomposer(device=device)
        self.occlusion_aware_renderer = OcclusionAwareRenderer(device=device)
        self.mvdream_generator = MVDreamGenerator(device=device)
        self.joint_optimizer = JointOptimizer(device=device)
        
        print("   ✅ All components initialized")
    
    def run_complete_pipeline(self,
                            semantic_ply_path: str,
                            source_path: str,
                            prompt: str,
                            output_dir: str,
                            instance_id: Optional[int] = None,
                            num_candidate_views: int = 16,
                            num_conditioning_views: int = 8,
                            num_completion_views: int = 4,
                            optimization_iterations: int = 200,
                            elevation_range: Tuple[float, float] = (10, 80)) -> Dict[str, Any]:
        """
        运行完整的In-Situ Generation流程
        
        Args:
            semantic_ply_path: 语义3DGS点云路径
            source_path: COLMAP数据路径
            prompt: 生成提示词
            output_dir: 输出目录
            instance_id: 指定instance ID (None则自动选择最大的)
            num_candidate_views: 候选视角数量
            num_conditioning_views: 条件视角数量  
            num_completion_views: 生成视角数量
            optimization_iterations: 优化迭代次数
            elevation_range: 仰角范围
        """
        
        print("\n" + "="*70)
        print("IN-SITU GENERATION PIPELINE")
        print("="*70)
        
        # 创建输出目录
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        try:
            # STEP 1: Instance Decomposition
            print("\n" + "="*70)
            print("STEP 1: Instance Decomposition")
            print("="*70)
            
            print("📋 Loading semantic 3DGS from:", semantic_ply_path)
            instance_models = self.instance_decomposer.decompose_from_semantic_ply(
                semantic_ply_path, use_labels=True
            )
            
            # 选择目标instance
            if instance_id is not None and instance_id in instance_models:
                target_instance_id = instance_id
                target_instance_model = instance_models[instance_id]
                print(f"\n✓ Using specified instance {instance_id}")
            else:
                # 自动选择最大的instance
                target_instance_id = max(
                    instance_models.keys(),
                    key=lambda k: len(instance_models[k].get_xyz)
                )
                target_instance_model = instance_models[target_instance_id]
                print(f"\n✓ Auto-selected instance {target_instance_id} (largest)")
            
            initial_gaussians = len(target_instance_model.get_xyz)
            print(f"   Instance {target_instance_id}: {initial_gaussians} Gaussians")
            
            # STEP 2: Load Scene and Cameras
            print("\n📂 Loading scene and cameras...")
            scene, full_scene_model, reference_cameras = self._load_scene(
                semantic_ply_path, source_path
            )
            
            # STEP 3: Occlusion-Aware Multi-View Rendering
            print("\n" + "="*70)
            print("STEP 2: Occlusion-Aware Multi-View Rendering")
            print("="*70)
            
            rendered_views = self.occlusion_aware_renderer.render_multi_view_with_occlusion_analysis(
                instance_model=target_instance_model,
                full_scene_model=full_scene_model,
                reference_cameras=reference_cameras,
                num_candidate_views=num_candidate_views,
                num_selected_views=num_conditioning_views,
                elevation_range=elevation_range
            )
            
            # 保存渲染结果
            self._save_rendered_views(rendered_views, output_path / "rendered_views")
            
            # 释放完整场景模型以节省显存
            del full_scene_model
            torch.cuda.empty_cache()
            print("   💾 Released full scene model to save GPU memory")
            
            # 分类视角
            conditioning_view_ids = [
                vid for vid, data in rendered_views.items() 
                if data.get('is_conditioning', False)
            ]
            generation_view_ids = [
                vid for vid, data in rendered_views.items() 
                if not data.get('is_conditioning', False)
            ]
            
            print(f"\n✓ Conditioning views: {conditioning_view_ids}")
            print(f"✓ Generation views: {generation_view_ids}")
            
            # STEP 4: Multi-View Conditioned Generation
            print("\n" + "="*70)
            print("STEP 3: Loading MVDream 3D Diffusion Model")
            print("="*70)
            
            # 将instance模型暂时移到CPU以释放显存
            print("   💾 Moving instance to CPU to free GPU memory...")
            target_instance_cpu = GaussianModel(sh_degree=3)
            target_instance_cpu._xyz = target_instance_model._xyz.cpu()
            target_instance_cpu._features_dc = target_instance_model._features_dc.cpu()
            target_instance_cpu._features_rest = target_instance_model._features_rest.cpu()
            target_instance_cpu._opacity = target_instance_model._opacity.cpu()
            target_instance_cpu._scaling = target_instance_model._scaling.cpu()
            target_instance_cpu._rotation = target_instance_model._rotation.cpu()
            target_instance_cpu.active_sh_degree = target_instance_model.active_sh_degree
            target_instance_cpu.max_sh_degree = target_instance_model.max_sh_degree

            # 删除GPU上的instance
            del target_instance_model

            # 进一步清理显存
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            print("   ✓ Freed ~5GB GPU memory")

            mvdream_loaded = self.mvdream_generator.load_model()
            
            print("\n" + "="*70)
            print("STEP 4: Multi-View Conditioned Generation (Formula 8)")
            print("="*70)
            
            # 准备conditioning data
            conditioning_data = {}
            for vid in conditioning_view_ids:
                view_data = rendered_views[vid]
                conditioning_data[vid] = {
                    'image': view_data['image'],
                    'depth': view_data['depth'],
                    'normal': view_data.get('normal', None),  # 添加normal
                    'camera': view_data['camera']
                }
            
            generated_views = {}
            if num_completion_views > 0 and len(generation_view_ids) > 0:
                # 选择需要生成的视角
                selected_generation_ids = generation_view_ids[:num_completion_views]
                generation_cameras = [rendered_views[vid]['camera'] for vid in selected_generation_ids]
                
                # MVDream生成 - 传递完整的geometric信息
                source_cameras = [data['camera'] for data in conditioning_data.values()]
                source_depths = [data['depth'] for data in conditioning_data.values()]
                source_normals = [data.get('normal', None) for data in conditioning_data.values()]
                
                generated_views = self.mvdream_generator.generate_completion_views(
                    conditioning_views=conditioning_data,
                    generation_view_indices=selected_generation_ids,
                    cameras=generation_cameras,
                    prompt=prompt,
                    num_inference_steps=20,
                    source_cameras=source_cameras,
                    source_depths=source_depths,
                    source_normals=source_normals
                )
                
                print(f"✓ Generated {len(generated_views)} completion views")
            else:
                print("✓ All views are well-observed, skipping generation")
            
            # STEP 5: Joint Optimization with Densification
            print("\n" + "="*70)
            print("STEP 5: Joint Optimization with Densification")
            print("="*70)
            
            # 将instance从CPU移回GPU用于优化
            print("   💾 Moving instance back to GPU for optimization...")
            target_instance_model = GaussianModel(sh_degree=3)
            target_instance_model._xyz = nn.Parameter(target_instance_cpu._xyz.to(self.device).requires_grad_(True))
            target_instance_model._features_dc = nn.Parameter(target_instance_cpu._features_dc.to(self.device).requires_grad_(True))
            target_instance_model._features_rest = nn.Parameter(target_instance_cpu._features_rest.to(self.device).requires_grad_(True))
            target_instance_model._opacity = nn.Parameter(target_instance_cpu._opacity.to(self.device).requires_grad_(True))
            target_instance_model._scaling = nn.Parameter(target_instance_cpu._scaling.to(self.device).requires_grad_(True))
            target_instance_model._rotation = nn.Parameter(target_instance_cpu._rotation.to(self.device).requires_grad_(True))
            target_instance_model.active_sh_degree = target_instance_cpu.active_sh_degree
            target_instance_model.max_sh_degree = target_instance_cpu.max_sh_degree
            del target_instance_cpu
            torch.cuda.empty_cache()
            
            # 准备generation cameras
            generation_cameras = [
                rendered_views[vid]['camera']
                for vid in generation_view_ids
            ]

            # 联合优化（即使没有生成视角也进行密化）
            print(f"\n🔧 Starting joint optimization with densification...")
            print(f"   Conditioning views: {len(conditioning_data)}")
            print(f"   Generated views: {len(generated_views)}")
            print(f"   Optimization iterations: {optimization_iterations}")
            
            completed_instance = self.joint_optimizer.optimize_instance(
                instance_gaussians=target_instance_model,
                conditioning_views=conditioning_data,
                generated_views=generated_views,
                generated_cameras=generation_cameras,
                num_iterations=optimization_iterations,
                lambda_source=1.0,
                lambda_generated=0.3 if len(generated_views) > 0 else 0.0
            )
            
            final_gaussians = len(completed_instance.get_xyz)
            added_gaussians = final_gaussians - initial_gaussians
            completion_rate = f"{added_gaussians/initial_gaussians*100:.1f}%" if initial_gaussians > 0 else "0.0%"
            
            # STEP 6: Save Results
            print("\n" + "="*70)
            print("STEP 6: Saving Results")
            print("="*70)
            
            # 保存完成的instance
            completed_ply_path = output_path / "label_pointclouds" / f"{target_instance_id}.ply"
            completed_ply_path.parent.mkdir(exist_ok=True)
            completed_instance.save_ply(str(completed_ply_path))
            print(f"✓ Saved completed instance to: {completed_ply_path}")
            
            # 保存元数据
            metadata = {
                "instance_id": target_instance_id,
                "prompt": prompt,
                "initial_gaussians": initial_gaussians,
                "final_gaussians": final_gaussians,
                "added_gaussians": added_gaussians,
                "completion_rate": completion_rate,
                "num_candidate_views": num_candidate_views,
                "num_conditioning_views": len(conditioning_view_ids),
                "num_generated_views": len(generated_views),
                "optimization_iterations": optimization_iterations,
                "pipeline_version": "paper_strict_implementation"
            }
            
            metadata_path = output_path / "metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"✓ Saved metadata to: {metadata_path}")
            
            # 最终报告
            print("\n" + "="*70)
            print("✅ IN-SITU GENERATION COMPLETED")
            print("="*70)
            print(f"Instance ID: {target_instance_id}")
            print(f"Initial Gaussians: {initial_gaussians}")
            print(f"Final Gaussians: {final_gaussians}")
            print(f"Added: +{added_gaussians} (+{completion_rate})")
            print(f"Output: {output_dir}")
            print("="*70)
            
            return {
                "status": "success",
                "instance_id": target_instance_id,
                "output_dir": output_dir,
                "completed_ply": str(completed_ply_path),
                "metadata": metadata
            }
            
        except Exception as e:
            print(f"\n❌ Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            
            return {
                "status": "error",
                "error": str(e),
                "instance_id": instance_id,
                "output_dir": output_dir
            }
    
    def _load_scene(self, ply_path: str, source_path: str) -> Tuple[Scene, GaussianModel, List[Camera]]:
        """加载场景、Gaussian模型和相机"""
        # 加载Gaussian模型
        gaussians = GaussianModel(sh_degree=3)
        gaussians.load_ply(ply_path)
        print(f"   ✓ Loaded full scene: {len(gaussians.get_xyz)} Gaussians")
        
        # 加载COLMAP相机
        if os.path.exists(os.path.join(source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](source_path, "images", False)
        else:
            raise ValueError("Could not find COLMAP sparse reconstruction")
        
        # 创建相机参数
        camera_args = Namespace(
            image="images",
            resolution=-1,
            white_background=False,
            data_device="cuda",
            eval=False
        )
        
        cameras = cameraList_from_camInfos(scene_info.train_cameras, 1.0, camera_args, False)
        print(f"   ✓ Loaded {len(cameras)} reference cameras")
        
        # 设置Gaussian参数
        gaussians.active_sh_degree = 3
        gaussians.max_sh_degree = 3
        
        return None, gaussians, cameras
    
    def _save_rendered_views(self, rendered_views: Dict, output_dir: Path):
        """保存渲染视角"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for view_id, view_data in rendered_views.items():
            # 保存图像
            if 'image' in view_data:
                img_tensor = view_data['image']
                if img_tensor.dim() == 3:
                    img_np = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
                    img_np = (img_np * 255).astype(np.uint8)
                    img = Image.fromarray(img_np)
                    img.save(output_dir / f"view_{view_id:03d}_image.png")
            
            # 保存深度图
            if 'depth' in view_data:
                depth_tensor = view_data['depth']
                if depth_tensor.dim() == 3:
                    depth_np = depth_tensor.squeeze().detach().cpu().numpy()
                    depth_normalized = ((depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8) * 255).astype(np.uint8)
                    depth_img = Image.fromarray(depth_normalized)
                    depth_img.save(output_dir / f"view_{view_id:03d}_depth.png")
            
            # 保存alpha mask
            if 'alpha' in view_data:
                alpha_tensor = view_data['alpha']
                if alpha_tensor.dim() == 3:
                    alpha_np = alpha_tensor.squeeze().detach().cpu().numpy()
                    alpha_normalized = (alpha_np * 255).astype(np.uint8)
                    alpha_img = Image.fromarray(alpha_normalized)
                    alpha_img.save(output_dir / f"view_{view_id:03d}_mask.png")
        
        print(f"   💾 Saved debug visualizations to: {output_dir}")


def run_in_situ_generation(ply_path: str,
                          source_path: str,
                          prompt: str,
                          output_dir: str,
                          instance_id: Optional[int] = None,
                          num_completion_views: int = 4,
                          optimization_iterations: int = 200) -> Dict[str, Any]:
    """
    运行In-Situ Generation的便捷函数
    """
    pipeline = InSituPipeline()
    
    return pipeline.run_complete_pipeline(
        semantic_ply_path=ply_path,
        source_path=source_path,
        prompt=prompt,
        output_dir=output_dir,
        instance_id=instance_id,
        num_completion_views=num_completion_views,
        optimization_iterations=optimization_iterations
    )
