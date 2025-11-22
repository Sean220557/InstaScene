#!/usr/bin/env python3
"""
In-Situ Generation CLI - 论文严格实现

InstaScene Section 3.3: In-Situ Generation
从incomplete instance reconstruction生成complete instances

使用方法:
python run_in_situ.py \
    --semantic_ply /path/to/train_semanticgs/point_cloud/iteration_10000/point_cloud.ply \
    --source_path /path/to/dataset \
    --prompt "complete the occluded object" \
    --output_dir output/in_situ_results \
    --instance_id 1
"""

import argparse
import sys
from pathlib import Path

from generation.in_situ import run_in_situ_generation


def main():
    parser = argparse.ArgumentParser(
        description="Run In-Situ Generation for complete 3D instance reconstruction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python run_in_situ.py \\
      --semantic_ply output/lerf/figurines/train_semanticgs/point_cloud/iteration_10000/point_cloud.ply \\
      --source_path data/lerf/figurines \\
      --prompt "complete the occluded figurine" \\
      --output_dir output/in_situ_results/figurines \\
      --instance_id 1

Pipeline Steps (论文Section 3.3):
  1. Instance Decomposition: 从semantic 3DGS中提取instance
  2. Occlusion-Aware Rendering: 生成16候选视角+遮挡分析
  3. Multi-View Generation: 使用MVDream生成补全视角 (公式8)
  4. Geometric Warping: 在扩散过程中应用几何约束
  5. Joint Optimization: 联合优化+densification得到完整instance
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--semantic_ply",
        required=True,
        help="Path to trained semantic 3DGS PLY file (with instance labels)"
    )
    parser.add_argument(
        "--source_path",
        required=True,
        help="Path to source dataset directory (for loading cameras)"
    )
    parser.add_argument(
        "--prompt",
        required=True,
        help="Text prompt for guiding completion generation"
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Output directory for results"
    )
    
    # Optional arguments
    parser.add_argument(
        "--instance_id",
        type=int,
        default=None,
        help="Specific instance ID to complete (default: auto-select largest)"
    )
    parser.add_argument(
        "--num_candidate_views",
        type=int,
        default=16,
        help="Number of candidate viewpoints (default: 16, as in paper)"
    )
    parser.add_argument(
        "--num_conditioning_views",
        type=int,
        default=8,
        help="Number of well-observed conditioning views (default: 8)"
    )
    parser.add_argument(
        "--num_completion_views",
        type=int,
        default=4,
        help="Number of completion views to generate (default: 4)"
    )
    parser.add_argument(
        "--optimization_iterations",
        type=int,
        default=3000,
        help="Number of joint optimization iterations (default: 3000)"
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Device to use (cuda/cpu)"
    )
    
    args = parser.parse_args()
    
    # 验证输入文件
    if not Path(args.semantic_ply).exists():
        print(f"❌ Error: Semantic PLY file not found: {args.semantic_ply}")
        return 1
    
    if not Path(args.source_path).exists():
        print(f"❌ Error: Source path not found: {args.source_path}")
        return 1
    
    # 打印配置
    print("\n" + "="*70)
    print("IN-SITU GENERATION - Configuration")
    print("="*70)
    print(f"Semantic PLY: {args.semantic_ply}")
    print(f"Source Path: {args.source_path}")
    print(f"Prompt: '{args.prompt}'")
    print(f"Output Dir: {args.output_dir}")
    print(f"Instance ID: {args.instance_id if args.instance_id else 'auto-select'}")
    print(f"Candidate Views: {args.num_candidate_views}")
    print(f"Conditioning Views: {args.num_conditioning_views}")
    print(f"Completion Views: {args.num_completion_views}")
    print(f"Optimization Iterations: {args.optimization_iterations}")
    print("="*70 + "\n")
    
    # 运行In-Situ Generation
    try:
        results = run_in_situ_generation(
            semantic_ply_path=args.semantic_ply,
            source_path=args.source_path,
            prompt=args.prompt,
            output_dir=args.output_dir,
            instance_id=args.instance_id,
            num_candidate_views=args.num_candidate_views,
            num_conditioning_views=args.num_conditioning_views,
            num_completion_views=args.num_completion_views,
            optimization_iterations=args.optimization_iterations
        )
        
        # 打印结果
        if "error" in results:
            print(f"\n❌ Error: {results['error']}")
            return 1
        else:
            print(f"\n✅ Success!")
            print(f"   Instance ID: {results['instance_id']}")
            print(f"   Output: {results['output_dir']}")
            print(f"   Completed PLY: {results['completed_ply']}")
            
            if 'metadata' in results:
                meta = results['metadata']
                print(f"\n📊 Statistics:")
                print(f"   Initial Gaussians: {meta['initial_gaussians']}")
                print(f"   Final Gaussians: {meta['final_gaussians']}")
                print(f"   Added: +{meta['added_gaussians']} ({meta['completion_rate']})")
                print(f"   Conditioning Views: {meta['num_conditioning_views']}")
                print(f"   Generated Views: {meta['num_generated_views']}")
            
            return 0
    
    except Exception as e:
        print(f"\n❌ Exception occurred: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
