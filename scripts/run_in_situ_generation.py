#!/usr/bin/env python3
"""
Run In-Situ Generation Pipeline
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from generation.in_situ.pipeline import run_in_situ_generation


def main():
    parser = argparse.ArgumentParser(description='Run In-Situ Generation')
    
    parser.add_argument('--ply_path', type=str, required=True,
                       help='Path to semantic 3DGS point cloud')
    parser.add_argument('--source_path', type=str, required=True,
                       help='Path to COLMAP data')
    parser.add_argument('--prompt', type=str, required=True,
                       help='Text prompt for generation')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory')
    parser.add_argument('--instance_id', type=int, default=None,
                       help='Instance ID to process (default: auto-select largest)')
    parser.add_argument('--num_completion_views', type=int, default=4,
                       help='Number of completion views to generate')
    parser.add_argument('--optimization_iterations', type=int, default=200,
                       help='Number of optimization iterations')
    
    args = parser.parse_args()
    
    result = run_in_situ_generation(
        ply_path=args.ply_path,
        source_path=args.source_path,
        prompt=args.prompt,
        output_dir=args.output_dir,
        instance_id=args.instance_id,
        num_completion_views=args.num_completion_views,
        optimization_iterations=args.optimization_iterations
    )
    
    if result['status'] == 'success':
        print("\n✅ Pipeline completed successfully!")
        sys.exit(0)
    else:
        print(f"\n❌ Pipeline failed: {result.get('error', 'Unknown error')}")
        sys.exit(1)


if __name__ == '__main__':
    main()
