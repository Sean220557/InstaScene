"""
Joint Optimizer - 联合优化与点云加密

论文依据: Section 3.3末尾 - "Joint Refinement"
论文第84行:
"Finally, we jointly refine the instance's 2DGS with both the source 
observations and the generated views. The source observation ensures 
consistency for the visible parts, while the generated views are 
responsible for supplementing the unseen parts."

核心功能:
1. 使用source observations (λ=1.0) 保证可见区域质量
2. 使用generated views (λ=0.3) 补全缺失部分
3. Densification: 在缺失区域增加新的Gaussian点
4. 输出完整的instance 3D Gaussians

关键点:
- 点云数量应该显著增加 (补全缺失几何)
- 生成视角引导densification的位置
- 最终输出complete instance reconstruction
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from PIL import Image
import numpy as np

from scene import GaussianModel
from utils.camera_utils import Camera
from gaussian_renderer import render
from utils.loss_utils import l1_loss, ssim
from utils.general_utils import build_rotation, inverse_sigmoid


class SimplePipelineParams:
    """Simple pipeline params for rendering"""
    def __init__(self):
        self.compute_cov3D_python = False
        self.convert_SHs_python = False
        self.debug = False
        self.depth_ratio = 0.0


class JointOptimizer:
    """
    联合优化器 - 使用source和generated views共同优化instance
    
    论文方法:
    - λ_source = 1.0: 原始观测 (高权重) → 保证可见区域质量
    - λ_generated = 0.3: 生成视角 (低权重) → 补全缺失部分
    - Densification: 在缺失区域增加Gaussian点
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.pipe = SimplePipelineParams()
        
        # 平衡的密化参数 - 适度补全，保持边界清晰
        self.densify_grad_threshold = 0.0002  # 梯度阈值（恢复原值）
        self.densify_interval = 100  # 每100步密化一次
        self.opacity_reset_interval = 3000
        self.densification_start_iter = 500  # 500步后开始密化
        self.densification_end_iter = 800  # 🔑 缩短到800步（关键！）
        self.percent_dense = 0.01  # 密化尺度阈值
        self.max_densify_percent = 0.20  # 🔑 每次最多增加20%的点
    
    def optimize_instance(
        self,
        instance_gaussians: GaussianModel,
        conditioning_views: Dict[int, Dict],
        generated_views: Dict[int, Image.Image],
        generated_cameras: List[Camera],
        num_iterations: int = 3000,
        lambda_source: float = 1.0,
        lambda_generated: float = 0.3
    ) -> GaussianModel:
        """
        联合优化instance Gaussians
        
        Args:
            instance_gaussians: 初始的incomplete instance
            conditioning_views: Source observations {y^k}
            generated_views: Generated completion views {x^n}
            generated_cameras: Generated views的相机
            num_iterations: 优化迭代次数
            lambda_source: Source observations的权重
            lambda_generated: Generated views的权重
            
        Returns:
            completed_gaussians: 补全后的instance
        """
        print(f"\n🔧 Joint Optimization with Densification:")
        print(f"   Initial Gaussians: {len(instance_gaussians.get_xyz)}")
        print(f"   Conditioning views: {len(conditioning_views)} (λ={lambda_source})")
        print(f"   Generated views: {len(generated_views)} (λ={lambda_generated})")
        print(f"   Iterations: {num_iterations}")
        
        initial_count = len(instance_gaussians.get_xyz)
        
        # 准备generated views数据
        generated_tensors = self._prepare_generated_views(
            generated_views, generated_cameras
        )
        
        # Setup optimizer
        learning_rates = {
            'xyz': 0.00016,
            'features_dc': 0.0025,
            'features_rest': 0.0025 / 20.0,
            'opacity': 0.05,
            'scaling': 0.005,
            'rotation': 0.001
        }
        
        optimizer = self._setup_optimizer(instance_gaussians, learning_rates)
        
        # Densification tracking
        xyz_gradient_accum = torch.zeros((len(instance_gaussians.get_xyz), 1), device=self.device)
        denom = torch.zeros((len(instance_gaussians.get_xyz), 1), device=self.device)
        max_radii2D = torch.zeros((len(instance_gaussians.get_xyz)), device=self.device)
        
        # 优化循环
        for iteration in range(1, num_iterations + 1):
            # 计算loss
            total_loss, cond_loss, gen_loss, reg_loss = self._compute_loss(
                instance_gaussians,
                conditioning_views,
                generated_tensors,
                lambda_source,
                lambda_generated,
                iteration=iteration
            )
            
            # Backward
            optimizer.zero_grad()
            total_loss.backward(retain_graph=False)
            
            # 记录梯度用于densification
            with torch.no_grad():
                if instance_gaussians._xyz.grad is not None:
                    xyz_gradient_accum += instance_gaussians._xyz.grad.norm(dim=-1, keepdim=True).clone()
                    denom += 1
            
            # Update
            optimizer.step()
            
            # Densification and pruning
            if iteration >= self.densification_start_iter and iteration <= self.densification_end_iter:
                if iteration % self.densify_interval == 0:
                    with torch.no_grad():
                        # 计算平均梯度
                        avg_grad = xyz_gradient_accum / (denom + 1e-6)
                        
                        # Densify and prune
                        old_count = len(instance_gaussians.get_xyz)
                        instance_gaussians, max_radii2D = self._densify_and_prune(
                            instance_gaussians, avg_grad, max_radii2D
                        )
                        new_count = len(instance_gaussians.get_xyz)
                        
                        # Reset optimizer
                        optimizer = self._setup_optimizer(instance_gaussians, learning_rates)
                        
                        # Reset accumulators
                        xyz_gradient_accum = torch.zeros((new_count, 1), device=self.device)
                        denom = torch.zeros((new_count, 1), device=self.device)
                        max_radii2D = torch.zeros((new_count), device=self.device)
                        
                        if new_count != old_count:
                            print(f"   [Iter {iteration}] Densification: {old_count} → {new_count} (+{new_count - old_count})")
            
            # Opacity reset
            if iteration % self.opacity_reset_interval == 0:
                with torch.no_grad():
                    instance_gaussians._opacity = nn.Parameter(
                        inverse_sigmoid(torch.ones_like(instance_gaussians._opacity) * 0.01)
                    )
                    optimizer = self._setup_optimizer(instance_gaussians, learning_rates)
            
            # Logging
            if iteration % 100 == 0 or iteration == num_iterations:
                cond_val = cond_loss.item() if hasattr(cond_loss, 'item') else cond_loss
                gen_val = gen_loss.item() if hasattr(gen_loss, 'item') else gen_loss
                reg_val = reg_loss.item() if hasattr(reg_loss, 'item') else reg_loss
                print(f"   Iter {iteration:4d}: Loss={total_loss.item():.6f}, "
                      f"Cond={cond_val:.6f}, Gen={gen_val:.6f}, "
                      f"Reg={reg_val:.6f}, Points={len(instance_gaussians.get_xyz)}")
            
            # Clear cache
            if iteration % 50 == 0:
                torch.cuda.empty_cache()
        
        final_count = len(instance_gaussians.get_xyz)
        print(f"\n   ✅ Optimization completed:")
        print(f"      Initial: {initial_count} Gaussians")
        print(f"      Final: {final_count} Gaussians")
        print(f"      Added: +{final_count - initial_count} (+{100*(final_count-initial_count)/initial_count:.1f}%)")
        
        return instance_gaussians
    
    def _prepare_generated_views(
        self,
        generated_views: Dict[int, Image.Image],
        cameras: List[Camera]
    ) -> Dict[int, Dict]:
        """将generated PIL images转换为tensors"""
        generated_tensors = {}
        
        for i, (view_idx, img_pil) in enumerate(generated_views.items()):
            if i >= len(cameras):
                continue
            
            camera = cameras[i]
            
            # Resize to camera resolution
            target_size = (camera.image_width, camera.image_height)
            img_pil_resized = img_pil.resize(target_size, Image.Resampling.LANCZOS)
            
            # Convert to tensor
            img_np = np.array(img_pil_resized).astype(np.float32) / 255.0
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).to(self.device)
            
            generated_tensors[view_idx] = {
                'image': img_tensor,
                'camera': camera
            }
        
        return generated_tensors
    
    def _setup_optimizer(
        self,
        gaussians: GaussianModel,
        learning_rates: Dict
    ) -> torch.optim.Optimizer:
        """Setup Adam optimizer"""
        param_groups = [
            {'params': [gaussians._xyz], 'lr': learning_rates['xyz'], 'name': "xyz"},
            {'params': [gaussians._features_dc], 'lr': learning_rates['features_dc'], 'name': "f_dc"},
            {'params': [gaussians._features_rest], 'lr': learning_rates['features_rest'], 'name': "f_rest"},
            {'params': [gaussians._opacity], 'lr': learning_rates['opacity'], 'name': "opacity"},
            {'params': [gaussians._scaling], 'lr': learning_rates['scaling'], 'name': "scaling"},
            {'params': [gaussians._rotation], 'lr': learning_rates['rotation'], 'name': "rotation"}
        ]
        return torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)
    
    def _compute_loss(
        self,
        gaussians: GaussianModel,
        conditioning_views: Dict,
        generated_tensors: Dict,
        lambda_source: float,
        lambda_generated: float,
        iteration: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """计算总loss"""
        total_loss = 0.0
        cond_loss_sum = 0.0
        gen_loss_sum = 0.0
        reg_loss_sum = 0.0
        
        bg_color = torch.tensor([1.0, 1.0, 1.0], device=self.device)
        
        # Loss from conditioning views (source observations)
        # 使用detach避免计算图累积
        for view_idx, view_data in conditioning_views.items():
            camera = view_data['camera']
            gt_image = view_data['image'].detach() if hasattr(view_data['image'], 'detach') else view_data['image']
            
            # Render
            with torch.enable_grad():
                render_pkg = render(camera, gaussians, self.pipe, bg_color)
                rendered_image = render_pkg["render"]
                
                # Loss
                Ll1 = l1_loss(rendered_image, gt_image)
                loss_ssim = 1.0 - ssim(rendered_image, gt_image)
                loss = (1.0 - 0.2) * Ll1 + 0.2 * loss_ssim
                
                cond_loss_sum = cond_loss_sum + loss * lambda_source
        
        # 如果没有生成视角，添加轻微的正则化（主要依赖conditioning views）
        if len(generated_tensors) == 0:
            # 使用非常小的正则化loss，主要依靠conditioning views的重建loss
            # 这样密化只会在重建误差大的区域发生（即内部缺失区域）
            pass  # 不添加额外的self-supervised loss，完全依赖conditioning views
        else:
            # Loss from generated views
            for gen_idx, gen_data in generated_tensors.items():
                camera = gen_data['camera']
                gt_image = gen_data['image']
                
                # Render
                render_pkg = render(camera, gaussians, self.pipe, bg_color)
                rendered_image = render_pkg["render"]
                
                # Loss (只用L1, 因为生成的图像可能不完美)
                Ll1 = l1_loss(rendered_image, gt_image)
                gen_loss_sum += Ll1 * lambda_generated
        
        # Regularization - 简单的L2正则化
        reg_loss_sum = 0.0
        
        total_loss = cond_loss_sum + gen_loss_sum + reg_loss_sum
        
        return total_loss, cond_loss_sum, gen_loss_sum, reg_loss_sum
    
    def _densify_and_prune(
        self,
        gaussians: GaussianModel,
        grads: torch.Tensor,
        max_radii2D: torch.Tensor
    ) -> Tuple[GaussianModel, torch.Tensor]:
        """
        Densification and pruning
        
        论文目标: 在缺失区域增加Gaussian点来补全几何
        """
        # Clone small Gaussians with high gradient
        gaussians, max_radii2D = self._densify_and_clone(gaussians, grads, max_radii2D)
        
        # Split large Gaussians with high gradient
        gaussians, max_radii2D = self._densify_and_split(gaussians, grads, max_radii2D)
        
        # Prune low-opacity Gaussians
        prune_mask = (gaussians.get_opacity < 0.005).squeeze()
        if prune_mask.sum() > 0:
            valid_points_mask = ~prune_mask
            gaussians = self._prune_points(gaussians, valid_points_mask)
            max_radii2D = max_radii2D[valid_points_mask]
        
        return gaussians, max_radii2D
    
    def _densify_and_clone(
        self,
        gaussians: GaussianModel,
        grads: torch.Tensor,
        max_radii2D: torch.Tensor
    ) -> Tuple[GaussianModel, torch.Tensor]:
        """Clone small Gaussians with high gradient"""
        selected_pts_mask = torch.where(grads.squeeze() >= self.densify_grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(gaussians.get_scaling, dim=1).values <= self.percent_dense * max_radii2D.max()
        )
        
        if selected_pts_mask.sum() > 0:
            new_xyz = gaussians._xyz[selected_pts_mask]
            new_features_dc = gaussians._features_dc[selected_pts_mask]
            new_features_rest = gaussians._features_rest[selected_pts_mask]
            new_opacities = gaussians._opacity[selected_pts_mask]
            new_scaling = gaussians._scaling[selected_pts_mask]
            new_rotation = gaussians._rotation[selected_pts_mask]
            
            gaussians = self._densification_postfix(
                gaussians, new_xyz, new_features_dc, new_features_rest,
                new_opacities, new_scaling, new_rotation
            )
            
            max_radii2D = torch.cat([max_radii2D, max_radii2D[selected_pts_mask]])
        
        return gaussians, max_radii2D
    
    def _densify_and_split(
        self,
        gaussians: GaussianModel,
        grads: torch.Tensor,
        max_radii2D: torch.Tensor
    ) -> Tuple[GaussianModel, torch.Tensor]:
        """Split large Gaussians with high gradient"""
        n_init_points = len(gaussians.get_xyz)
        padded_grad = torch.zeros((n_init_points), device=self.device)
        padded_grad[:grads.shape[0]] = grads.squeeze()
        
        selected_pts_mask = torch.where(padded_grad >= self.densify_grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(gaussians.get_scaling, dim=1).values > self.percent_dense * max_radii2D.max()
        )
        
        # 🔑 关键：只在不透明度高的区域密化（物体内部），避免在边界密化
        with torch.no_grad():
            opacity_mask = gaussians.get_opacity.squeeze() > 0.5  # 只在不透明度>0.5的地方密化（更严格）
        selected_pts_mask = torch.logical_and(selected_pts_mask, opacity_mask)
        
        # 限制每次密化的点数，避免过度密化
        num_to_densify = selected_pts_mask.sum().item()
        max_allowed = int(len(gaussians.get_xyz) * self.max_densify_percent)
        
        if num_to_densify > max_allowed:
            # 只选择梯度最大的前max_allowed个点
            grad_values = padded_grad.clone()
            grad_values[~selected_pts_mask] = 0
            _, top_indices = torch.topk(grad_values, max_allowed)
            selected_pts_mask = torch.zeros_like(selected_pts_mask)
            selected_pts_mask[top_indices] = True
            print(f"      Limiting densification: {num_to_densify} → {max_allowed} points")
        
        if selected_pts_mask.sum() > 0:
            # 处理2D scaling: 扩展到3D用于采样
            scaling_2d = gaussians.get_scaling[selected_pts_mask].repeat(2, 1)  # (2N, 2)
            # 添加第三个维度，使用最小的scaling值
            min_scale = scaling_2d.min(dim=1, keepdim=True)[0]
            scaling_3d = torch.cat([scaling_2d, min_scale], dim=1)  # (2N, 3)
            
            means = torch.zeros_like(scaling_3d)
            samples = torch.normal(mean=means, std=scaling_3d)
            rots = build_rotation(gaussians._rotation[selected_pts_mask]).repeat(2, 1, 1)
            
            new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + gaussians.get_xyz[selected_pts_mask].repeat(2, 1)
            new_scaling = gaussians.scaling_inverse_activation(gaussians.get_scaling[selected_pts_mask].repeat(2, 1) / 1.6)
            new_rotation = gaussians._rotation[selected_pts_mask].repeat(2, 1)
            new_features_dc = gaussians._features_dc[selected_pts_mask].repeat(2, 1, 1)
            new_features_rest = gaussians._features_rest[selected_pts_mask].repeat(2, 1, 1)
            new_opacity = gaussians._opacity[selected_pts_mask].repeat(2, 1)
            
            # 先记录原始点数
            original_num_points = len(gaussians.get_xyz)
            
            gaussians = self._densification_postfix(
                gaussians, new_xyz, new_features_dc, new_features_rest,
                new_opacity, new_scaling, new_rotation
            )
            
            # 现在点数增加了，需要更新max_radii2D
            num_new_points = len(gaussians.get_xyz) - original_num_points
            max_radii2D_extended = torch.zeros(len(gaussians.get_xyz), device=self.device)
            max_radii2D_extended[:original_num_points] = max_radii2D
            
            # Prune the split Gaussians (移除原始的被split的点)
            prune_filter = torch.cat([
                selected_pts_mask,
                torch.zeros(num_new_points, device=self.device, dtype=bool)
            ])
            
            valid_points_mask = ~prune_filter
            gaussians = self._prune_points(gaussians, valid_points_mask)
            max_radii2D = max_radii2D_extended[valid_points_mask]
        
        return gaussians, max_radii2D
    
    def _densification_postfix(
        self,
        gaussians: GaussianModel,
        new_xyz: torch.Tensor,
        new_features_dc: torch.Tensor,
        new_features_rest: torch.Tensor,
        new_opacities: torch.Tensor,
        new_scaling: torch.Tensor,
        new_rotation: torch.Tensor
    ) -> GaussianModel:
        """Add new Gaussians"""
        gaussians._xyz = nn.Parameter(torch.cat([gaussians._xyz, new_xyz], dim=0).requires_grad_(True))
        gaussians._features_dc = nn.Parameter(torch.cat([gaussians._features_dc, new_features_dc], dim=0).requires_grad_(True))
        gaussians._features_rest = nn.Parameter(torch.cat([gaussians._features_rest, new_features_rest], dim=0).requires_grad_(True))
        gaussians._opacity = nn.Parameter(torch.cat([gaussians._opacity, new_opacities], dim=0).requires_grad_(True))
        gaussians._scaling = nn.Parameter(torch.cat([gaussians._scaling, new_scaling], dim=0).requires_grad_(True))
        gaussians._rotation = nn.Parameter(torch.cat([gaussians._rotation, new_rotation], dim=0).requires_grad_(True))
        
        return gaussians
    
    def _prune_points(
        self,
        gaussians: GaussianModel,
        mask: torch.Tensor
    ) -> GaussianModel:
        """Prune Gaussians"""
        gaussians._xyz = nn.Parameter(gaussians._xyz[mask].requires_grad_(True))
        gaussians._features_dc = nn.Parameter(gaussians._features_dc[mask].requires_grad_(True))
        gaussians._features_rest = nn.Parameter(gaussians._features_rest[mask].requires_grad_(True))
        gaussians._opacity = nn.Parameter(gaussians._opacity[mask].requires_grad_(True))
        gaussians._scaling = nn.Parameter(gaussians._scaling[mask].requires_grad_(True))
        gaussians._rotation = nn.Parameter(gaussians._rotation[mask].requires_grad_(True))
        
        return gaussians
