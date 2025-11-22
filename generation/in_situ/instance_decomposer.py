"""
Instance Decomposer - 从训练好的Semantic 3DGS中提取instance

论文依据: Section 3.2 Fine-Grained Instance Decomposition
输入: 训练好的semantic 3DGS (point_cloud.ply with semantic features)
输出: 分解后的individual instance Gaussian models
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from scene import GaussianModel
from utils.camera_utils import Camera


class InstanceDecomposer:
    """
    从训练好的Semantic 3DGS中提取individual instances
    
    论文方法:
    - 使用spatial contrastive learning训练的feature field
    - 通过cosine similarity进行instance segmentation (τ_seg=0.9)
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.segmentation_threshold = 0.9  # 论文中的τ_seg
    
    def decompose_from_semantic_ply(self, 
                                    ply_path: str,
                                    use_labels: bool = True) -> Dict[int, GaussianModel]:
        """
        从semantic PLY文件中分解instances
        
        Args:
            ply_path: 训练好的semantic 3DGS PLY路径
            use_labels: 是否使用预计算的labels (如果有的话)
            
        Returns:
            instance_id -> GaussianModel 的字典
        """
        print(f"📋 Loading semantic 3DGS from: {ply_path}")
        
        # 加载完整的Gaussian模型
        full_gaussians = GaussianModel(sh_degree=3)
        full_gaussians.load_ply(ply_path)
        
        print(f"   Total Gaussians: {len(full_gaussians.get_xyz)}")
        
        # 尝试加载semantic features或labels
        instance_labels = self._extract_instance_labels(full_gaussians, ply_path)
        
        if instance_labels is None:
            print("   ⚠️ No semantic labels found, using spatial clustering")
            instance_labels = self._spatial_clustering_fallback(full_gaussians)
        
        # 根据labels分解instances
        instance_models = self._create_instance_models(full_gaussians, instance_labels)
        
        print(f"   ✅ Decomposed into {len(instance_models)} instances")
        for inst_id, model in instance_models.items():
            print(f"      Instance {inst_id}: {len(model.get_xyz)} Gaussians")
        
        return instance_models
    
    def _extract_instance_labels(self, 
                                 gaussians: GaussianModel,
                                 ply_path: str) -> Optional[torch.Tensor]:
        """
        从PLY文件或semantic features中提取instance labels
        
        论文方法 (Section 3.2):
        - 使用cosine similarity between average instance features and each Gaussian
        - Threshold τ_seg = 0.9
        """
        # 方法1: 检查是否有预计算的labels (从label_pointclouds目录)
        ply_path_obj = Path(ply_path)
        label_dir = ply_path_obj.parent / "label_pointclouds"
        
        if label_dir.exists():
            print(f"   Found label_pointclouds directory: {label_dir}")
            # 加载所有instance PLY文件
            instance_files = sorted(label_dir.glob("*.ply"))
            if len(instance_files) > 0:
                print(f"   Loading {len(instance_files)} pre-segmented instances")
                return self._load_from_label_pointclouds(gaussians, instance_files)
        
        # 方法2: 使用semantic features进行分割
        if hasattr(gaussians, '_semantic_feature') or hasattr(gaussians, '_features_semantic'):
            print("   Using semantic features for segmentation")
            return self._segment_by_semantic_features(gaussians)
        
        # 方法3: 检查PLY文件中是否有label属性
        labels = self._try_load_labels_from_ply(ply_path)
        if labels is not None:
            return labels
        
        return None
    
    def _load_from_label_pointclouds(self,
                                     full_gaussians: GaussianModel,
                                     instance_files: List[Path]) -> torch.Tensor:
        """
        从label_pointclouds目录加载预分割的instance labels
        
        关键理解:
        - label_pointclouds/只存储xyz坐标（标识哪些点属于哪个instance）
        - 我们需要通过xyz匹配，在完整的point_cloud.ply中找到对应的点
        - 这样提取出的instance会包含完整的Gaussian参数（颜色、opacity等）
        """
        xyz_full = full_gaussians.get_xyz.detach().cpu().numpy()
        labels = np.zeros(len(xyz_full), dtype=np.int32)
        
        print(f"   Loading {len(instance_files)} pre-segmented instances...")
        
        for inst_file in instance_files:
            # 从文件名提取instance ID
            # 注意: 我们将ID+1以避免0被当作background
            file_id = int(inst_file.stem)  # e.g., "46.ply" -> 46
            inst_id = file_id + 1  # 内部label从1开始
            
            # 直接从PLY文件读取xyz (这些是简化的PLY,只有xyz)
            try:
                from plyfile import PlyData
                plydata = PlyData.read(str(inst_file))
                vertex = plydata['vertex']
                
                xyz_inst = np.stack([
                    vertex['x'],
                    vertex['y'],
                    vertex['z']
                ], axis=1)
                
                # 通过最近邻匹配找到对应的点在完整点云中的索引
                from scipy.spatial import cKDTree
                tree = cKDTree(xyz_full)
                distances, indices = tree.query(xyz_inst, k=1)
                
                # 只标记距离很近的点 (避免误匹配)
                # 使用严格的阈值，因为应该是完全匹配的
                valid_mask = distances < 1e-6
                matched_count = valid_mask.sum()
                
                if matched_count > 0:
                    labels[indices[valid_mask]] = inst_id
                    print(f"      Instance {file_id}: {matched_count}/{len(xyz_inst)} points matched")
                else:
                    print(f"      Warning: Instance {inst_id}: No points matched!")
                    
            except Exception as e:
                print(f"      Warning: Failed to load instance {inst_id} from {inst_file}: {e}")
                continue
        
        unique_labels = np.unique(labels)
        print(f"   ✓ Found {len(unique_labels[unique_labels > 0])} instances with labels")
        
        return torch.from_numpy(labels).to(self.device)
    
    def _segment_by_semantic_features(self, gaussians: GaussianModel) -> torch.Tensor:
        """
        使用semantic features进行instance segmentation
        
        论文方法 (Section 3.2末尾):
        "we perform instance segmentation by calculating cosine similarity 
        between the average of coarse 3D instance features and each Gaussian feature,
        applying τ_seg=0.9 as the segmentation threshold"
        """
        # 获取semantic features
        if hasattr(gaussians, '_semantic_feature'):
            features = gaussians._semantic_feature
        elif hasattr(gaussians, '_features_semantic'):
            features = gaussians._features_semantic
        else:
            return None
        
        # 归一化features用于cosine similarity
        features_norm = torch.nn.functional.normalize(features, dim=-1)
        
        # 使用DBSCAN或聚类获取初始的粗略instance centers
        # 这里简化实现: 使用K-means聚类
        from sklearn.cluster import DBSCAN
        
        features_np = features_norm.cpu().numpy()
        clustering = DBSCAN(eps=0.3, min_samples=10).fit(features_np)
        labels = clustering.labels_
        
        # 过滤噪声点 (label=-1)
        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels >= 0]
        
        print(f"   DBSCAN found {len(unique_labels)} clusters")
        
        # 计算每个cluster的平均feature
        final_labels = torch.zeros(len(features), dtype=torch.long, device=self.device)
        
        for label_id in unique_labels:
            mask = labels == label_id
            cluster_features = features_norm[torch.from_numpy(mask).to(self.device)]
            mean_feature = cluster_features.mean(dim=0, keepdim=True)
            
            # 计算cosine similarity
            similarities = torch.mm(features_norm, mean_feature.t()).squeeze()
            
            # 应用阈值τ_seg=0.9
            instance_mask = similarities > self.segmentation_threshold
            final_labels[instance_mask] = label_id + 1  # +1 to avoid 0 (background)
        
        return final_labels
    
    def _try_load_labels_from_ply(self, ply_path: str) -> Optional[torch.Tensor]:
        """尝试从PLY文件中直接读取label属性"""
        try:
            from plyfile import PlyData
            plydata = PlyData.read(ply_path)
            vertex = plydata['vertex']
            
            # 检查是否有label相关的属性
            if 'label' in vertex.data.dtype.names:
                labels = torch.from_numpy(vertex['label']).to(self.device)
                print(f"   Loaded labels from PLY: {len(torch.unique(labels))} unique labels")
                return labels
            elif 'instance_id' in vertex.data.dtype.names:
                labels = torch.from_numpy(vertex['instance_id']).to(self.device)
                print(f"   Loaded instance_id from PLY: {len(torch.unique(labels))} unique labels")
                return labels
        except Exception as e:
            print(f"   Could not load labels from PLY: {e}")
        
        return None
    
    def _spatial_clustering_fallback(self, gaussians: GaussianModel) -> torch.Tensor:
        """
        Fallback: 使用空间聚类分解instances
        (当没有semantic features时使用)
        """
        print("   Using spatial clustering (DBSCAN) as fallback")
        
        xyz = gaussians.get_xyz.cpu().numpy()
        opacity = gaussians.get_opacity.cpu().numpy()
        
        # 只对高opacity的点进行聚类
        opacity_sigmoid = 1.0 / (1.0 + np.exp(-opacity.squeeze()))
        visible_mask = opacity_sigmoid > 0.5
        
        from sklearn.cluster import DBSCAN
        
        # 对可见点进行DBSCAN聚类
        clustering = DBSCAN(eps=0.1, min_samples=50).fit(xyz[visible_mask])
        
        labels = np.zeros(len(xyz), dtype=np.int32)
        labels[visible_mask] = clustering.labels_ + 1  # +1 to make background=0
        
        # 过滤掉噪声点 (label=0)
        labels[labels < 0] = 0
        
        return torch.from_numpy(labels).to(self.device)
    
    def _create_instance_models(self,
                               full_gaussians: GaussianModel,
                               instance_labels: torch.Tensor) -> Dict[int, GaussianModel]:
        """
        根据instance labels创建独立的GaussianModel
        
        Returns:
            instance_id -> GaussianModel
        """
        instance_models = {}
        
        unique_labels = torch.unique(instance_labels)
        # 跳过background (label=0)
        unique_labels = unique_labels[unique_labels > 0]
        
        for inst_id in unique_labels:
            inst_id_int = int(inst_id.item())
            mask = instance_labels == inst_id
            
            # 过滤太小的instances (降低阈值以保留更多instance)
            if mask.sum() < 50:
                print(f"   Skipping instance {inst_id_int}: too few points ({mask.sum()})")
                continue
            
            # 创建instance model
            instance_model = self._extract_instance_gaussians(full_gaussians, mask)
            # 将内部label (inst_id) 映射回原始文件ID (inst_id - 1)
            original_id = inst_id_int - 1
            instance_models[original_id] = instance_model
        
        return instance_models
    
    def _extract_instance_gaussians(self,
                                   gaussians: GaussianModel,
                                   mask: torch.Tensor) -> GaussianModel:
        """提取instance的Gaussians"""
        instance_gaussians = GaussianModel(gaussians.max_sh_degree)
        
        with torch.no_grad():
            instance_gaussians._xyz = nn.Parameter(
                gaussians._xyz[mask].clone().contiguous().requires_grad_(True)
            )
            instance_gaussians._features_dc = nn.Parameter(
                gaussians._features_dc[mask].clone().contiguous().requires_grad_(True)
            )
            instance_gaussians._features_rest = nn.Parameter(
                gaussians._features_rest[mask].clone().contiguous().requires_grad_(True)
            )
            instance_gaussians._scaling = nn.Parameter(
                gaussians._scaling[mask].clone().contiguous().requires_grad_(True)
            )
            instance_gaussians._rotation = nn.Parameter(
                gaussians._rotation[mask].clone().contiguous().requires_grad_(True)
            )
            instance_gaussians._opacity = nn.Parameter(
                gaussians._opacity[mask].clone().contiguous().requires_grad_(True)
            )
        
        instance_gaussians.active_sh_degree = gaussians.active_sh_degree
        instance_gaussians.max_sh_degree = gaussians.max_sh_degree
        
        return instance_gaussians
