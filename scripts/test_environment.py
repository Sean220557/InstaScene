#!/usr/bin/env python3
"""
测试InstaScene环境配置
"""

import sys
import torch

def test_pytorch():
    """测试PyTorch"""
    print("\n" + "="*50)
    print("测试 PyTorch")
    print("="*50)
    
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        print(f"当前GPU: {torch.cuda.current_device()}")
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        
        # 测试GPU内存
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU总显存: {total_memory:.2f} GB")
        
        # 简单计算测试
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print("✓ GPU计算测试通过")
    else:
        print("❌ CUDA不可用")
        return False
    
    return True

def test_3dgs_modules():
    """测试3DGS模块"""
    print("\n" + "="*50)
    print("测试 3D Gaussian Splatting 模块")
    print("="*50)
    
    try:
        from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
        print("✓ diff-surfel-rasterization")
    except ImportError as e:
        print(f"❌ diff-surfel-rasterization: {e}")
        return False
    
    try:
        from simple_knn._C import distCUDA2
        print("✓ simple-knn")
    except ImportError as e:
        print(f"❌ simple-knn: {e}")
        return False
    
    return True

def test_scene_modules():
    """测试场景模块"""
    print("\n" + "="*50)
    print("测试 Scene 模块")
    print("="*50)
    
    try:
        from scene import Scene, GaussianModel
        print("✓ scene")
    except ImportError as e:
        print(f"❌ scene: {e}")
        return False
    
    try:
        from scene.cameras import Camera
        print("✓ cameras")
    except ImportError as e:
        print(f"❌ cameras: {e}")
        return False
    
    try:
        from gaussian_renderer import render
        print("✓ gaussian_renderer")
    except ImportError as e:
        print(f"❌ gaussian_renderer: {e}")
        return False
    
    return True

def test_in_situ_modules():
    """测试In-Situ Generation模块"""
    print("\n" + "="*50)
    print("测试 In-Situ Generation 模块")
    print("="*50)
    
    try:
        from generation.in_situ.pipeline import InSituPipeline
        print("✓ pipeline")
    except ImportError as e:
        print(f"❌ pipeline: {e}")
        return False
    
    try:
        from generation.in_situ.instance_decomposer import InstanceDecomposer
        print("✓ instance_decomposer")
    except ImportError as e:
        print(f"❌ instance_decomposer: {e}")
        return False
    
    try:
        from generation.in_situ.occlusion_aware_renderer import OcclusionAwareRenderer
        print("✓ occlusion_aware_renderer")
    except ImportError as e:
        print(f"❌ occlusion_aware_renderer: {e}")
        return False
    
    try:
        from generation.in_situ.geometric_warper import GeometricWarper
        print("✓ geometric_warper")
    except ImportError as e:
        print(f"❌ geometric_warper: {e}")
        return False
    
    try:
        from generation.in_situ.joint_optimizer import JointOptimizer
        print("✓ joint_optimizer")
    except ImportError as e:
        print(f"❌ joint_optimizer: {e}")
        return False
    
    return True

def test_mvdream():
    """测试MVDream"""
    print("\n" + "="*50)
    print("测试 MVDream")
    print("="*50)
    
    try:
        import mvdream
        print("✓ mvdream包已安装")
    except ImportError as e:
        print(f"❌ mvdream: {e}")
        return False
    
    try:
        from generation.in_situ.mvdream_generator import MVDreamGenerator
        print("✓ mvdream_generator")
        
        # 测试加载（不实际加载模型，只测试代码）
        generator = MVDreamGenerator(device="cuda")
        print("✓ MVDreamGenerator初始化成功")
        print("  注意: 首次运行会下载模型（约4GB）")
    except Exception as e:
        print(f"❌ MVDreamGenerator: {e}")
        return False
    
    return True

def main():
    """主测试函数"""
    print("\n" + "="*70)
    print("InstaScene 环境测试")
    print("="*70)
    
    results = []
    
    # 测试PyTorch
    results.append(("PyTorch", test_pytorch()))
    
    # 测试3DGS模块
    results.append(("3DGS模块", test_3dgs_modules()))
    
    # 测试Scene模块
    results.append(("Scene模块", test_scene_modules()))
    
    # 测试In-Situ模块
    results.append(("In-Situ模块", test_in_situ_modules()))
    
    # 测试MVDream
    results.append(("MVDream", test_mvdream()))
    
    # 总结
    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    
    all_passed = True
    for name, passed in results:
        status = "✓ 通过" if passed else "❌ 失败"
        print(f"{name:20s}: {status}")
        if not passed:
            all_passed = False
    
    print("="*70)
    
    if all_passed:
        print("\n✅ 所有测试通过！环境配置成功！")
        print("\n可以开始运行InstaScene pipeline:")
        print("  python scripts/run_in_situ_generation.py --help")
        return 0
    else:
        print("\n❌ 部分测试失败，请检查环境配置")
        return 1

if __name__ == "__main__":
    sys.exit(main())
