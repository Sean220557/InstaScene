"""
Occlusion-Aware Multi-View Renderer

论文依据: Section 3.3 - "Occlusion-Aware Viewpoint Selection"
论文第84行:
"we select 16 viewpoints centered around the segmented object. 
Among these viewpoints, those with the least scene occlusion 
between the viewpoint and the object are selected as the ideal 
input conditions"

核心功能:
1. 生成16个环绕instance的候选视角 (Fibonacci sphere sampling)
2. 渲染每个视角的instance和full scene
3. 通过深度比较进行遮挡分析
4. 根据质量分数选择Top-K well-observed views
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from PIL import Image

from scene import GaussianModel
from utils.camera_utils import Camera
from gaussian_renderer import render


class SimplePipelineParams:
    """Simple pipeline params for rendering"""
    def __init__(self):
        self.compute_cov3D_python = False
        self.convert_SHs_python = False
        self.debug = False
        self.depth_ratio = 0.0


class OcclusionAwareRenderer:
    """
    遮挡感知的多视角渲染器
    
    论文方法:
    - 生成16个环绕object的候选视角
    - 计算遮挡率: 比较instance depth vs full scene depth
    - 选择遮挡最少的视角作为conditioning views
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.pipe = SimplePipelineParams()
    
    def render_multi_view_with_occlusion_analysis(
        self,
        instance_model: GaussianModel,
        full_scene_model: GaussianModel,
        reference_cameras: Optional[List[Camera]] = None,
        num_candidate_views: int = 16,
        num_selected_views: int = 8,
        elevation_range: Tuple[float, float] = (10.0, 30.0)
    ) -> Dict[int, Dict]:
        """
        渲染多视角并进行遮挡分析
        
        Args:
            instance_model: Instance的Gaussian模型 (incomplete)
            full_scene_model: 完整场景的Gaussian模型 (用于遮挡分析)
            reference_cameras: 参考相机列表 (用于确定高度和距离)
            num_candidate_views: 候选视角数量 (论文中为16)
            num_selected_views: 选择的well-observed视角数量
            elevation_range: 仰角范围 (度)
            
        Returns:
            view_id -> {
                'image': rendered image,
                'depth': depth map,
                'mask': instance mask,
                'camera': Camera object,
                'occlusion_rate': float,
                'coverage_rate': float,
                'quality_score': float,
                'is_conditioning': bool
            }
        """
        print(f"\n📸 Occlusion-Aware Multi-View Rendering:")
        print(f"   Candidate views: {num_candidate_views}")
        print(f"   Selected views: {num_selected_views}")
        
        # Step 1: 计算instance的中心和半径
        instance_center, instance_radius = self._compute_instance_bounds(instance_model)
        print(f"   Instance center: {instance_center.detach().cpu().numpy()}")
        print(f"   Instance radius: {instance_radius:.3f}")
        
        # Step 2: 确定相机距离 (基于reference cameras或instance size)
        camera_distance = self._determine_camera_distance(
            instance_radius, reference_cameras
        )
        print(f"   Camera distance: {camera_distance:.3f}")
        
        # Step 3: 从reference cameras中选择能看到instance的视角
        # 🔑 修复：不生成新视角，直接使用reference cameras
        print(f"   Selecting {num_candidate_views} views from {len(reference_cameras)} reference cameras...")
        candidate_cameras = self._select_visible_cameras(
            instance_model=instance_model,
            reference_cameras=reference_cameras,
            num_views=num_candidate_views
        )
        
        # Step 4: 渲染所有候选视角并分析遮挡
        rendered_views = {}
        
        for view_id, camera in enumerate(candidate_cameras):
            # 渲染instance (clean object)
            instance_render = self._render_instance(instance_model, camera)
            
            # 渲染full scene (用于遮挡分析)
            scene_render = self._render_scene(full_scene_model, camera)
            
            # 遮挡分析
            occlusion_metrics = self._analyze_occlusion(
                instance_depth=instance_render['depth'],
                scene_depth=scene_render['depth'],
                instance_mask=instance_render['alpha'] > 0.5
            )
            
            # 计算质量分数
            quality_score = self._compute_quality_score(
                occlusion_rate=occlusion_metrics['occlusion_rate'],
                coverage_rate=occlusion_metrics['coverage_rate']
            )
            
            rendered_views[view_id] = {
                'image': instance_render['image'],
                'depth': instance_render['depth'],
                'normal': instance_render.get('normal', None),
                'mask': instance_render['alpha'] > 0.5,
                'camera': camera,
                'camera_params': self._extract_camera_params(camera),
                'occlusion_rate': occlusion_metrics['occlusion_rate'],
                'coverage_rate': occlusion_metrics['coverage_rate'],
                'quality_score': quality_score,
                'is_conditioning': False  # 稍后标记
            }
        
        # Step 5: 根据质量分数选择Top-K views作为conditioning views
        sorted_view_ids = sorted(
            rendered_views.keys(),
            key=lambda k: rendered_views[k]['quality_score'],
            reverse=True
        )
        
        conditioning_view_ids = sorted_view_ids[:num_selected_views]
        generation_view_ids = sorted_view_ids[num_selected_views:]
        
        # 标记conditioning views
        for view_id in conditioning_view_ids:
            rendered_views[view_id]['is_conditioning'] = True
        
        print(f"\n   ✅ Rendering completed:")
        print(f"      Conditioning views (well-observed): {conditioning_view_ids}")
        print(f"      Generation views (poorly-observed): {generation_view_ids}")
        
        # 打印质量统计
        for view_id in conditioning_view_ids[:3]:
            metrics = rendered_views[view_id]
            print(f"      View {view_id}: quality={metrics['quality_score']:.3f}, "
                  f"occlusion={metrics['occlusion_rate']:.3f}, "
                  f"coverage={metrics['coverage_rate']:.3f}")
        
        return rendered_views
    
    def _compute_instance_bounds(self, instance_model: GaussianModel) -> Tuple[torch.Tensor, float]:
        """计算instance的中心和半径"""
        xyz = instance_model.get_xyz
        center = xyz.mean(dim=0)
        
        # 计算半径 (使用95百分位数避免outliers)
        distances = torch.norm(xyz - center, dim=1)
        radius = torch.quantile(distances, 0.95).item()
        
        return center, radius
    
    def _determine_camera_distance(self,
                                   instance_radius: float,
                                   reference_cameras: Optional[List[Camera]]) -> float:
        """
        确定相机距离
        
        策略:
        基于instance size确定合适的相机距离，确保instance在视野中清晰可见
        """
        # 使用instance radius的2-3倍作为相机距离
        # 这样可以确保instance占据视野的合理比例
        base_distance = max(instance_radius * 2.5, 0.5)  # 最小距离0.5
        
        print(f"   Calculated camera distance: {base_distance:.3f} (radius * 2.5)")
        return base_distance
    
    def _select_visible_cameras(
        self,
        instance_model: GaussianModel,
        reference_cameras: List[Camera],
        num_views: int
    ) -> List[Camera]:
        """
        从reference cameras中选择能看到instance的视角
        
        Returns:
            选中的相机列表
        """
        from gaussian_renderer import render
        
        bg_color = torch.tensor([0.0, 0.0, 0.0], device=self.device)
        
        # 计算每个相机的可见性
        camera_scores = []
        for i, camera in enumerate(reference_cameras):
            render_pkg = render(camera, instance_model, self.pipe, bg_color)
            alpha = render_pkg["rend_alpha"]
            
            # 可见性分数 = alpha均值
            visibility_score = alpha.mean().item()
            camera_scores.append((i, visibility_score, camera))
        
        # 按可见性排序，选择top-k
        camera_scores.sort(key=lambda x: x[1], reverse=True)
        
        # 选择可见性最高的num_views个相机
        selected_cameras = [cam for _, score, cam in camera_scores[:num_views] if score > 0.001]
        
        if len(selected_cameras) < num_views:
            print(f"   Warning: Only {len(selected_cameras)}/{num_views} cameras have good visibility")
            # 如果不够，补充一些可见性较低的
            selected_cameras.extend([cam for _, score, cam in camera_scores[len(selected_cameras):num_views]])
        
        print(f"   Selected {len(selected_cameras)} cameras with visibility scores: {[f'{score:.4f}' for _, score, _ in camera_scores[:len(selected_cameras)]]}")
        
        return selected_cameras
    
    def _generate_candidate_viewpoints(
        self,
        center: torch.Tensor,
        distance: float,
        num_views: int,
        elevation_range: Tuple[float, float],
        reference_cameras: Optional[List[Camera]]
    ) -> List[Camera]:
        """
        生成候选视角 (Fibonacci sphere sampling)
        
        论文: "we select 16 viewpoints centered around the segmented object"
        """
        cameras = []
        
        # Fibonacci sphere sampling for uniform distribution
        golden_ratio = (1 + np.sqrt(5)) / 2
        
        for i in range(num_views):
            # Fibonacci sphere
            theta = 2 * np.pi * i / golden_ratio  # azimuth
            phi_normalized = (i + 0.5) / num_views  # [0, 1]
            
            # 限制elevation在指定范围内
            elev_min, elev_max = elevation_range
            elevation = elev_min + phi_normalized * (elev_max - elev_min)
            phi = np.deg2rad(90 - elevation)  # convert to polar angle
            
            # 球面坐标转笛卡尔坐标
            x = distance * np.sin(phi) * np.cos(theta)
            y = distance * np.sin(phi) * np.sin(theta)
            z = distance * np.cos(phi)
            
            camera_position = center.detach().cpu().numpy() + np.array([x, y, z])
            
            # 创建相机
            camera = self._create_camera_looking_at(
                position=camera_position,
                target=center.detach().cpu().numpy(),
                reference_camera=reference_cameras[0] if reference_cameras else None
            )
            
            cameras.append(camera)
        
        return cameras
    
    def _create_camera_looking_at(
        self,
        position: np.ndarray,
        target: np.ndarray,
        reference_camera: Optional[Camera] = None
    ) -> Camera:
        """创建一个look-at相机"""
        # 计算相机方向
        forward = target - position
        forward = forward / np.linalg.norm(forward)
        
        # 计算right和up向量
        world_up = np.array([0, 0, 1])  # Z-up
        right = np.cross(forward, world_up)
        
        if np.linalg.norm(right) < 1e-6:
            # forward平行于world_up, 使用另一个up向量
            world_up = np.array([0, 1, 0])
            right = np.cross(forward, world_up)
        
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)
        
        # 构建旋转矩阵 (world to camera)
        R = np.stack([right, up, -forward], axis=0)  # 3x3
        
        # 构建world_view_transform (4x4)
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = -R @ position
        
        # 使用reference camera的内参,或使用默认值
        if reference_camera is not None:
            width = reference_camera.image_width
            height = reference_camera.image_height
            fovx = reference_camera.FoVx
            fovy = reference_camera.FoVy
        else:
            width = 512
            height = 512
            fovx = np.deg2rad(60)
            fovy = np.deg2rad(60)
        
        # 创建Camera对象
        from utils.graphics_utils import getWorld2View2, getProjectionMatrix
        
        world_view_transform = torch.from_numpy(w2c).float().cuda()
        projection_matrix = getProjectionMatrix(
            znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy
        ).transpose(0, 1).cuda()
        full_proj_transform = world_view_transform @ projection_matrix
        
        camera = Camera(
            colmap_id=0,
            R=R,
            T=-R @ position,
            FoVx=fovx,
            FoVy=fovy,
            image=torch.zeros(3, height, width),
            gt_alpha_mask=None,
            image_name=f"generated_view",
            uid=0,
            data_device="cuda"
        )
        
        return camera
    
    def _render_instance(self, instance_model: GaussianModel, camera: Camera) -> Dict:
        """渲染instance (clean object)"""
        bg_color = torch.tensor([0.0, 0.0, 0.0], device=self.device)  # 黑色背景
        
        render_pkg = render(camera, instance_model, self.pipe, bg_color)
        
        return {
            'image': render_pkg['render'],
            'depth': render_pkg['rend_depth'],  # 使用rend_depth
            'alpha': render_pkg['rend_alpha'],  # 使用rend_alpha
            'normal': render_pkg.get('rend_normal', None)
        }
    
    def _render_scene(self, scene_model: GaussianModel, camera: Camera) -> Dict:
        """渲染full scene (用于遮挡分析)"""
        bg_color = torch.tensor([0.0, 0.0, 0.0], device=self.device)  # 黑色背景便于调试
        
        render_pkg = render(camera, scene_model, self.pipe, bg_color)
        
        return {
            'image': render_pkg['render'],
            'depth': render_pkg['rend_depth'],  # 使用rend_depth
            'alpha': render_pkg['rend_alpha']   # 使用rend_alpha
        }
    
    def _analyze_occlusion(
        self,
        instance_depth: torch.Tensor,
        scene_depth: torch.Tensor,
        instance_mask: torch.Tensor
    ) -> Dict[str, float]:
        """
        分析遮挡情况
        
        论文方法:
        - 比较instance depth和scene depth
        - 如果scene_depth < instance_depth, 说明有遮挡
        
        Returns:
            occlusion_rate: 被遮挡的像素比例
            coverage_rate: instance在视角中的覆盖率
        """
        # 只在instance mask内计算
        valid_mask = instance_mask.squeeze()
        
        if valid_mask.sum() == 0:
            return {
                'occlusion_rate': 1.0,  # 完全遮挡
                'coverage_rate': 0.0
            }
        
        instance_depth_valid = instance_depth.squeeze()[valid_mask]
        scene_depth_valid = scene_depth.squeeze()[valid_mask]
        
        # 遮挡检测: scene depth明显小于instance depth
        depth_threshold = 0.01  # 1cm threshold
        occluded_mask = scene_depth_valid < (instance_depth_valid - depth_threshold)
        
        occlusion_rate = occluded_mask.float().mean().item()
        
        # 覆盖率: instance占图像的比例
        total_pixels = valid_mask.numel()
        coverage_rate = valid_mask.sum().item() / total_pixels
        
        return {
            'occlusion_rate': occlusion_rate,
            'coverage_rate': coverage_rate
        }
    
    def _compute_quality_score(
        self,
        occlusion_rate: float,
        coverage_rate: float,
        w_occlusion: float = 0.7,
        w_coverage: float = 0.3
    ) -> float:
        """
        计算视角质量分数
        
        论文: "those with the least scene occlusion"
        
        Quality = w1 * (1 - occlusion_rate) + w2 * coverage_rate
        """
        score = w_occlusion * (1.0 - occlusion_rate) + w_coverage * coverage_rate
        return score
    
    def _get_camera_position(self, camera: Camera) -> torch.Tensor:
        """从相机获取位置"""
        # Camera的T是-R@position, 所以position = -R^T @ T
        R = torch.from_numpy(camera.R).float().to(self.device)
        T = torch.from_numpy(camera.T).float().to(self.device)
        position = -R.t() @ T
        return position
    
    def _extract_camera_params(self, camera: Camera) -> Dict:
        """提取相机参数用于后续使用"""
        return {
            'R': camera.R,
            'T': camera.T,
            'FoVx': camera.FoVx,
            'FoVy': camera.FoVy,
            'width': camera.image_width,
            'height': camera.image_height
        }
    
    def save_debug_visualizations(self, rendered_views: Dict, output_dir: str):
        """保存调试可视化"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for view_id, view_data in rendered_views.items():
            # 保存rendered image
            img_tensor = view_data['image']
            img_np = (img_tensor.detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            Image.fromarray(img_np).save(output_path / f"view_{view_id:03d}_image.png")
            
            # 保存depth map
            depth_tensor = view_data['depth']
            depth_np = depth_tensor.detach().cpu().squeeze().numpy()
            depth_vis = (depth_np / (depth_np.max() + 1e-6) * 255).astype(np.uint8)
            Image.fromarray(depth_vis).save(output_path / f"view_{view_id:03d}_depth.png")
            
            # 保存mask
            mask_tensor = view_data['mask']
            mask_np = (mask_tensor.detach().cpu().squeeze().numpy() * 255).astype(np.uint8)
            Image.fromarray(mask_np).save(output_path / f"view_{view_id:03d}_mask.png")
        
        print(f"   💾 Saved debug visualizations to: {output_path}")
