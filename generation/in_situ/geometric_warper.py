"""
Geometric Warper - 几何感知的特征扭曲

论文依据: Section 3.3 - "Complement Known Features via Geometry Cues"
论文第82行:
"During each diffusion iteration, time-dependent noise is added to the 
input views' latent features, which are then projected onto visible pixels 
of target views using rendering depths. Since 2DGS yields a fused mesh, 
we use the surface normal of the viewing-ray-mesh intersection to discard 
projections indicating back-facing surface."

核心功能:
1. 在VAE latent space中操作 (不是图像空间)
2. 使用深度和表面法向量进行几何投影
3. 将已知区域的latent features warp到生成视角的可见像素
4. 不可见区域保持随机噪声,通过扩散补全

关键点:
- 在每个扩散步骤中应用
- 使用surface normal过滤back-facing surfaces
- 强制已知区域与观测一致
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple

from utils.camera_utils import Camera


class GeometricWarper:
    """
    几何感知的特征扭曲器
    
    论文方法:
    - 在latent space中进行warping
    - 使用深度进行3D->2D投影
    - 使用表面法向量过滤back-facing surfaces
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
    
    def warp_latent_features(
        self,
        source_latents: List[torch.Tensor],
        source_depths: List[torch.Tensor],
        source_normals: List[Optional[torch.Tensor]],
        source_cameras: List[Camera],
        target_camera: Camera,
        target_latent_shape: Tuple[int, int, int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        将source views的latent features warp到target view
        
        论文实现:
        1. 使用depth将source pixels投影到3D
        2. 将3D点投影到target view
        3. 使用surface normal过滤back-facing surfaces
        4. 在latent space中进行feature warping
        
        Args:
            source_latents: Source views的latent features [B, C, H/8, W/8]
            source_depths: Source views的depth maps [B, 1, H, W]
            source_normals: Source views的surface normals [B, 3, H, W] (可选)
            source_cameras: Source cameras
            target_camera: Target camera
            target_latent_shape: Target latent shape (C, H/8, W/8)
            
        Returns:
            warped_latent: Warped latent features [1, C, H/8, W/8]
            valid_mask: Valid pixel mask [1, 1, H/8, W/8]
        """
        C, H_latent, W_latent = target_latent_shape
        H_img = H_latent * 8
        W_img = W_latent * 8
        
        # 初始化target latent和mask
        warped_latent = torch.zeros(1, C, H_latent, W_latent, device=self.device)
        valid_mask = torch.zeros(1, 1, H_latent, W_latent, device=self.device)
        weight_sum = torch.zeros(1, 1, H_latent, W_latent, device=self.device)
        
        # 对每个source view进行warping
        for i, (src_latent, src_depth, src_camera) in enumerate(
            zip(source_latents, source_depths, source_cameras)
        ):
            src_normal = source_normals[i] if i < len(source_normals) else None
            
            # Warp from source to target
            warped_features, warped_mask = self._warp_single_view(
                source_latent=src_latent,
                source_depth=src_depth,
                source_normal=src_normal,
                source_camera=src_camera,
                target_camera=target_camera,
                target_shape=(H_img, W_img)
            )
            
            if warped_features is None:
                continue
            
            # Downsample to latent resolution
            warped_features_latent = F.interpolate(
                warped_features,
                size=(H_latent, W_latent),
                mode='bilinear',
                align_corners=False
            )
            
            warped_mask_latent = F.interpolate(
                warped_mask.float(),
                size=(H_latent, W_latent),
                mode='nearest'
            )
            
            # 确保通道数匹配
            if warped_features_latent.shape[1] != C:
                # 如果通道数不匹配，进行调整
                if warped_features_latent.shape[1] == 3 and C == 4:
                    # RGB -> RGBA (添加alpha通道)
                    alpha_channel = torch.ones(1, 1, H_latent, W_latent, device=self.device)
                    warped_features_latent = torch.cat([warped_features_latent, alpha_channel], dim=1)
                elif warped_features_latent.shape[1] > C:
                    # 截断多余通道
                    warped_features_latent = warped_features_latent[:, :C]
                else:
                    # 其他情况：跳过这个view
                    continue
            
            # 累积warped features (加权平均)
            warped_latent += warped_features_latent * warped_mask_latent
            weight_sum += warped_mask_latent
            valid_mask = torch.maximum(valid_mask, warped_mask_latent)
        
        # 归一化
        warped_latent = torch.where(
            weight_sum > 0,
            warped_latent / (weight_sum + 1e-6),
            warped_latent
        )
        
        return warped_latent, valid_mask
    
    def _warp_single_view(
        self,
        source_latent: torch.Tensor,
        source_depth: torch.Tensor,
        source_normal: Optional[torch.Tensor],
        source_camera: Camera,
        target_camera: Camera,
        target_shape: Tuple[int, int]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        从单个source view warp到target view
        
        步骤:
        1. 使用depth将source pixels反投影到3D
        2. 使用surface normal过滤back-facing surfaces
        3. 将3D点投影到target view
        4. 在target view中采样source latent features
        """
        H_tgt, W_tgt = target_shape
        
        # Source image尺寸
        _, _, H_src, W_src = source_depth.shape
        
        # Step 1: 反投影source pixels到3D
        points_3d, valid_depth_mask = self._unproject_depth(
            depth=source_depth,
            camera=source_camera
        )
        
        if points_3d is None:
            return None, None
        
        # Step 2: 使用surface normal过滤back-facing surfaces
        if source_normal is not None:
            # 计算viewing direction
            cam_pos = self._get_camera_position(source_camera)
            view_dirs = points_3d - cam_pos.unsqueeze(1).unsqueeze(2)
            view_dirs = F.normalize(view_dirs, dim=0)
            
            # 法向量与viewing direction的点积
            # 如果 < 0, 说明是back-facing
            # sum(dim=0)会在第0维(通道维)求和，得到[1, H, W]
            normal_dot_view = (source_normal * view_dirs).sum(dim=1, keepdim=True)  # [1, 1, H, W]
            front_facing_mask = normal_dot_view > 0
            
            valid_depth_mask = valid_depth_mask & front_facing_mask
        
        # Step 3: 投影到target view
        projected_coords, visibility_mask = self._project_to_camera(
            points_3d=points_3d,
            camera=target_camera,
            image_shape=(H_tgt, W_tgt)
        )
        
        if projected_coords is None:
            return None, None
        
        # 合并所有mask
        final_mask = valid_depth_mask & visibility_mask
        
        # Step 4: 在target view中采样source latent features
        # 需要将source latent上采样到image resolution进行采样
        source_latent_upsampled = F.interpolate(
            source_latent,
            size=(H_src, W_src),
            mode='bilinear',
            align_corners=False
        )
        
        # 使用grid_sample进行采样
        # projected_coords: [1, 2, H, W] in range [-1, 1]
        warped_features = F.grid_sample(
            source_latent_upsampled,
            projected_coords.permute(0, 2, 3, 1),  # [1, H, W, 2]
            mode='bilinear',
            padding_mode='zeros',
            align_corners=False
        )
        
        # Resize to target shape
        warped_features = F.interpolate(
            warped_features,
            size=(H_tgt, W_tgt),
            mode='bilinear',
            align_corners=False
        )
        
        final_mask_resized = F.interpolate(
            final_mask.float(),
            size=(H_tgt, W_tgt),
            mode='nearest'
        )
        
        return warped_features, final_mask_resized > 0.5
    
    def _unproject_depth(
        self,
        depth: torch.Tensor,
        camera: Camera
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        使用depth将pixels反投影到3D空间
        
        Args:
            depth: [1, 1, H, W]
            camera: Camera object
            
        Returns:
            points_3d: [3, H, W] 3D points in world space
            valid_mask: [1, 1, H, W] valid depth mask
        """
        _, _, H, W = depth.shape
        
        # 创建pixel grid
        y, x = torch.meshgrid(
            torch.arange(H, device=self.device),
            torch.arange(W, device=self.device),
            indexing='ij'
        )
        
        # 转换为normalized device coordinates [-1, 1]
        x_ndc = (x.float() / (W - 1)) * 2 - 1
        y_ndc = (y.float() / (H - 1)) * 2 - 1
        
        # 使用相机内参反投影
        # 简化实现: 使用FoV计算focal length
        fx = W / (2 * np.tan(camera.FoVx / 2))
        fy = H / (2 * np.tan(camera.FoVy / 2))
        cx = W / 2
        cy = H / 2
        
        # 反投影到相机坐标系
        x_cam = (x - cx) * depth.squeeze() / fx
        y_cam = (y - cy) * depth.squeeze() / fy
        z_cam = depth.squeeze()
        
        # 组合为3D点 [3, H, W]
        points_cam = torch.stack([x_cam, y_cam, z_cam], dim=0)
        
        # 转换到世界坐标系
        # world_view_transform: world -> camera
        # 所以 camera -> world 需要求逆
        w2c = camera.world_view_transform[:3, :3]
        t = camera.world_view_transform[:3, 3]
        
        c2w_rot = w2c.t()
        c2w_trans = -c2w_rot @ t
        
        # 应用变换
        points_cam_flat = points_cam.reshape(3, -1)
        points_world_flat = c2w_rot @ points_cam_flat + c2w_trans.unsqueeze(1)
        points_world = points_world_flat.reshape(3, H, W)
        
        # Valid depth mask
        valid_mask = (depth > 0) & (depth < 100)  # 合理的深度范围
        
        return points_world, valid_mask
    
    def _project_to_camera(
        self,
        points_3d: torch.Tensor,
        camera: Camera,
        image_shape: Tuple[int, int]
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        将3D点投影到camera的image plane
        
        Args:
            points_3d: [3, H, W] 3D points in world space
            camera: Target camera
            image_shape: (H, W)
            
        Returns:
            projected_coords: [1, 2, H, W] in range [-1, 1] for grid_sample
            visibility_mask: [1, 1, H, W]
        """
        _, H, W = points_3d.shape
        H_tgt, W_tgt = image_shape
        
        # 转换到相机坐标系
        w2c = camera.world_view_transform[:3, :3]
        t = camera.world_view_transform[:3, 3]
        
        points_flat = points_3d.reshape(3, -1)
        points_cam_flat = w2c @ points_flat + t.unsqueeze(1)
        points_cam = points_cam_flat.reshape(3, H, W)
        
        # 投影到image plane
        fx = W_tgt / (2 * np.tan(camera.FoVx / 2))
        fy = H_tgt / (2 * np.tan(camera.FoVy / 2))
        cx = W_tgt / 2
        cy = H_tgt / 2
        
        x_proj = points_cam[0] * fx / (points_cam[2] + 1e-6) + cx
        y_proj = points_cam[1] * fy / (points_cam[2] + 1e-6) + cy
        
        # 转换为normalized coordinates [-1, 1]
        x_norm = (x_proj / (W_tgt - 1)) * 2 - 1
        y_norm = (y_proj / (H_tgt - 1)) * 2 - 1
        
        projected_coords = torch.stack([x_norm, y_norm], dim=0).unsqueeze(0)  # [1, 2, H, W]
        
        # Visibility mask: 在图像范围内且深度为正
        visibility_mask = (
            (x_norm >= -1) & (x_norm <= 1) &
            (y_norm >= -1) & (y_norm <= 1) &
            (points_cam[2] > 0)
        ).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        
        return projected_coords, visibility_mask
    
    def _get_camera_position(self, camera: Camera) -> torch.Tensor:
        """获取相机在世界坐标系中的位置"""
        R = torch.from_numpy(camera.R).float().to(self.device)
        T = torch.from_numpy(camera.T).float().to(self.device)
        position = -R.t() @ T
        return position
    
    def apply_warping_to_diffusion_step(
        self,
        current_latent: torch.Tensor,
        timestep: int,
        source_latents: List[torch.Tensor],
        source_depths: List[torch.Tensor],
        source_normals: List[Optional[torch.Tensor]],
        source_cameras: List[Camera],
        target_camera: Camera,
        blend_weight: float = 0.5
    ) -> torch.Tensor:
        """
        在扩散步骤中应用几何warping
        
        论文第82行:
        "During each diffusion iteration, time-dependent noise is added to 
        the input views' latent features, which are then projected..."
        
        Args:
            current_latent: 当前扩散步骤的latent [1, C, H, W]
            timestep: 当前时间步
            source_latents: Source views的latent features
            source_depths: Source views的depth maps
            source_normals: Source views的surface normals
            source_cameras: Source cameras
            target_camera: Target camera
            blend_weight: Warped features的混合权重
            
        Returns:
            blended_latent: 混合后的latent
        """
        # Warp source latents to target view
        warped_latent, valid_mask = self.warp_latent_features(
            source_latents=source_latents,
            source_depths=source_depths,
            source_normals=source_normals,
            source_cameras=source_cameras,
            target_camera=target_camera,
            target_latent_shape=current_latent.shape[1:]
        )
        
        # 在valid区域混合warped features和current latent
        # 在invalid区域保持current latent (随机噪声)
        blended_latent = torch.where(
            valid_mask > 0.5,
            blend_weight * warped_latent + (1 - blend_weight) * current_latent,
            current_latent
        )
        
        return blended_latent
