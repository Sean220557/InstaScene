#!/usr/bin/env python3
"""
Instance 1平衡密化测试 - 适度补全，保持边界清晰
目标：增长率30-80%，边界清晰可见
"""

import sys
import torch
from generation.in_situ import InSituPipeline

# 配置
semantic_ply = "output/lerf/figurines/train_semanticgs/point_cloud/iteration_10000/point_cloud.ply"
source_path = "data/preprocessed_datasets/instascene_preprocessed_data/lerf/figurines"
output_dir = "output/in_situ_results/instance1_balanced"
prompt = "complete the green chair"

print("="*70)
print("Instance 1 平衡密化测试 - 适度补全，保持边界清晰")
print(f"Prompt: {prompt}")
print("="*70)

print("\n📋 平衡密化策略:")
print("✓ 梯度阈值: 0.0002 (标准)")
print("✓ 不透明度过滤: >0.5 (严格，只在物体核心区域)")
print("✓ 每次最多增加20%的点 (避免爆炸式增长)")
print("✓ 密化范围: 500-800步 (缩短，关键！)")
print("✓ 目标增长率: 30-80%")

try:
    pipeline = InSituPipeline()

    # 运行pipeline，使用平衡的密化策略
    results = pipeline.run_complete_pipeline(
        semantic_ply_path=semantic_ply,
        source_path=source_path,
        prompt=prompt,
        output_dir=output_dir,
        instance_id=1,  # Instance 1 (绿色椅子)
        num_candidate_views=16,
        num_conditioning_views=8,
        num_completion_views=0,   # 跳过MVDream生成
        optimization_iterations=800  # 800步优化（缩短）
    )

    print("\n✅ 平衡密化测试完成!")
    
    # 打印补全统计
    if results.get("status") == "success":
        metadata = results.get("metadata", {})
        print(f"\n" + "="*70)
        print("📊 Instance 1 (绿色椅子) 平衡密化结果")
        print("="*70)
        print(f"补全前点云数: {metadata.get('initial_gaussians', 'N/A')}")
        print(f"补全后点云数: {metadata.get('final_gaussians', 'N/A')}")
        print(f"新增点云数: {metadata.get('added_gaussians', 'N/A')}")
        
        if metadata.get('initial_gaussians') and metadata.get('final_gaussians'):
            initial = metadata['initial_gaussians']
            final = metadata['final_gaussians']
            added = final - initial
            rate = (added / initial) * 100 if initial > 0 else 0
            print(f"增长率: {rate:.2f}%")
            
            # 评估结果
            if 30 <= rate <= 80:
                print(f"\n✅ 增长率在目标范围内 (30-80%)！")
            elif rate < 30:
                print(f"\n⚠️ 增长率偏低，可能需要降低梯度阈值或不透明度阈值")
            else:
                print(f"\n⚠️ 增长率偏高，可能需要提高梯度阈值或降低max_densify_percent")
        
        print(f"\n📁 输出文件:")
        print(f"完整PLY: {results.get('completed_ply', 'N/A')}")
        print(f"输出目录: {results.get('output_dir', 'N/A')}")
        
        print(f"\n💡 查看结果:")
        print(f"meshlab {output_dir}/label_pointclouds/1_color.ply")
        print(f"\n检查要点:")
        print("- 椅子的轮廓是否清晰")
        print("- 是否有适度的内部填充")
        print("- 边界是否保持锐利，没有变成云状")
    else:
        print(f"\n❌ 密化失败: {results.get('error', 'Unknown error')}")

except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
