#!/bin/bash
# InstaScene环境配置脚本 - 在nmaseetacloud上运行

set -e

echo "========================================"
echo "InstaScene 环境配置"
echo "========================================"

# 检查CUDA
echo ""
echo "检查CUDA环境..."
nvidia-smi
echo ""

# 检查Python
echo "检查Python版本..."
python3 --version
echo ""

# Step 1: 安装PyTorch
echo "========================================"
echo "Step 1: 安装PyTorch (CUDA 11.8)"
echo "========================================"
pip3 install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# Step 2: 安装基础依赖
echo ""
echo "========================================"
echo "Step 2: 安装基础依赖"
echo "========================================"
pip3 install numpy pillow tqdm opencv-python matplotlib scipy

# Step 3: 安装3DGS相关依赖
echo ""
echo "========================================"
echo "Step 3: 安装3D Gaussian Splatting依赖"
echo "========================================"

# 安装diff-gaussian-rasterization
echo "  安装diff-gaussian-rasterization..."
cd /root/InstaScene/submodules/diff-surfel-rasterization
pip3 install -e .

# 安装simple-knn
echo "  安装simple-knn..."
cd /root/InstaScene/submodules/simple-knn
pip3 install -e .

# Step 4: 安装MVDream
echo ""
echo "========================================"
echo "Step 4: 安装MVDream"
echo "========================================"
pip3 install diffusers transformers accelerate
pip3 install git+https://github.com/bytedance/MVDream.git

# Step 5: 安装其他依赖
echo ""
echo "========================================"
echo "Step 5: 安装其他依赖"
echo "========================================"
pip3 install plyfile einops omegaconf

# Step 6: 设置环境变量
echo ""
echo "========================================"
echo "Step 6: 配置环境变量"
echo "========================================"

# 创建.env文件
cat > /root/InstaScene/.env << 'EOF'
# InstaScene环境变量
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/root/InstaScene:$PYTHONPATH
export HF_HOME=/root/.cache/huggingface
export TORCH_HOME=/root/.cache/torch
EOF

echo "  ✓ 环境变量配置完成"
echo "  配置文件: /root/InstaScene/.env"

# Step 7: 验证安装
echo ""
echo "========================================"
echo "Step 7: 验证安装"
echo "========================================"

cd /root/InstaScene

echo "  验证PyTorch..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}')"

echo ""
echo "  验证3DGS模块..."
python3 -c "from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer; print('✓ diff-surfel-rasterization')"
python3 -c "from simple_knn._C import distCUDA2; print('✓ simple-knn')"

echo ""
echo "  验证MVDream..."
python3 -c "import mvdream; print('✓ MVDream installed')" || echo "⚠️ MVDream需要首次运行时下载模型"

echo ""
echo "========================================"
echo "✓ 环境配置完成！"
echo "========================================"
echo ""
echo "使用方法:"
echo "  1. 加载环境变量: source /root/InstaScene/.env"
echo "  2. 运行测试: python scripts/test_environment.py"
echo "  3. 运行pipeline: python scripts/run_in_situ_generation.py --help"
echo ""
