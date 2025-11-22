#!/bin/bash
# 跨服务器运行MVDream生成的脚本

set -e

# 配置
LOCAL_DATA_DIR="/home/meta2/InstaScene/output/remote_mvdream_data"
REMOTE_SERVER="nmaseetacloud"
REMOTE_DIR="/root/mvdream_generation"
REMOTE_PROJECT_DIR="/root/InstaScene"

echo "========================================"
echo "Remote MVDream Generation Pipeline"
echo "========================================"

# Step 1: 在本地运行pipeline直到MVDream生成之前
echo ""
echo "Step 1: Running local pipeline (until MVDream)..."
echo "  (This should be done in your Python code)"
echo "  Use RemoteMVDreamClient.save_conditioning_data()"

# Step 2: 传输数据到远程服务器
echo ""
echo "Step 2: Transferring data to remote server..."
if [ ! -d "$LOCAL_DATA_DIR" ]; then
    echo "Error: $LOCAL_DATA_DIR does not exist"
    echo "Please run the pipeline first to generate conditioning data"
    exit 1
fi

echo "  Compressing data..."
cd $(dirname "$LOCAL_DATA_DIR")
tar -czf mvdream_data.tar.gz $(basename "$LOCAL_DATA_DIR")

echo "  Uploading to $REMOTE_SERVER..."
scp mvdream_data.tar.gz $REMOTE_SERVER:$REMOTE_DIR/

echo "  Cleaning up local archive..."
rm mvdream_data.tar.gz

# Step 3: 在远程服务器上运行生成
echo ""
echo "Step 3: Running generation on remote server..."
ssh $REMOTE_SERVER << 'ENDSSH'
set -e

cd /root/mvdream_generation
echo "  Extracting data..."
tar -xzf mvdream_data.tar.gz

echo "  Running MVDream generation..."
cd /root/InstaScene
python -m generation.in_situ.remote_mvdream_client \
    --mode generate \
    --input /root/mvdream_generation/remote_mvdream_data \
    --output /root/mvdream_generation/generated_views \
    --steps 20

echo "  Compressing results..."
cd /root/mvdream_generation
tar -czf generated_views.tar.gz generated_views/

echo "✓ Generation completed on remote server"
ENDSSH

# Step 4: 下载生成结果
echo ""
echo "Step 4: Downloading generated views..."
scp $REMOTE_SERVER:$REMOTE_DIR/generated_views.tar.gz .

echo "  Extracting results..."
tar -xzf generated_views.tar.gz -C "$LOCAL_DATA_DIR/../"
rm generated_views.tar.gz

echo ""
echo "========================================"
echo "✓ Remote generation completed!"
echo "========================================"
echo "Generated views saved to: $LOCAL_DATA_DIR/../generated_views"
echo ""
echo "Next: Continue with joint optimization on local server"
