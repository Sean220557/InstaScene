"""
In-Situ Generation for Complete 3D Instance Reconstruction

论文实现: InstaScene Section 3.3
目标: 从incomplete instance reconstruction生成complete instances
"""

from .pipeline import InSituPipeline, run_in_situ_generation

__all__ = ['InSituPipeline', 'run_in_situ_generation']
