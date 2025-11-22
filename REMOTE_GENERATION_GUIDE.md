# 跨服务器运行MVDream生成指南

## 方案概述

由于本地服务器显存不足，将MVDream生成部分迁移到nmaseetacloud服务器运行。

## 🚀 快速开始

### 方案A: 完整迁移（推荐）

将整个项目迁移到nmaseetacloud，一次性运行：

```bash
# 1. 在当前服务器打包
cd /home/meta2
tar -czf instascene.tar.gz InstaScene/ --exclude='InstaScene/output/*'

# 2. 传输到远程
scp instascene.tar.gz nmaseetacloud:/root/

# 3. 在远程解压并运行
ssh nmaseetacloud
cd /root
tar -xzf instascene.tar.gz
cd InstaScene

# 4. 运行完整pipeline
python scripts/run_in_situ_generation.py \
    --ply_path output/lerf/figurines/train_semanticgs/point_cloud/iteration_10000/point_cloud.ply \
    --source_path data/preprocessed_datasets/instascene_preprocessed_data/lerf/figurines \
    --prompt "a toy figurine" \
    --output_dir output/in_situ_results/figurines_remote \
    --instance_id 1
```

### 方案B: 分步运行（复杂但节省传输）

只传输必要的数据，分步执行：

#### Step 1: 本地运行到MVDream之前

修改pipeline代码，在MVDream生成前保存数据：

```python
from generation.in_situ.remote_mvdream_client import RemoteMVDreamClient

# 在pipeline.py的MVDream生成之前添加：
remote_client = RemoteMVDreamClient()
remote_client.save_conditioning_data(
    conditioning_views=conditioning_data,
    generation_view_indices=selected_generation_ids,
    cameras=generation_cameras,
    prompt=prompt,
    output_path="/home/meta2/InstaScene/output/remote_mvdream_data"
)

# 然后暂停pipeline，不执行MVDream生成
```

#### Step 2: 传输数据到远程服务器

```bash
# 自动化脚本
./scripts/run_remote_generation.sh
```

或手动执行：

```bash
# 打包数据
cd /home/meta2/InstaScene/output
tar -czf mvdream_data.tar.gz remote_mvdream_data/

# 传输到远程
scp mvdream_data.tar.gz nmaseetacloud:/root/

# 在远程解压
ssh nmaseetacloud
cd /root
tar -xzf mvdream_data.tar.gz
```

#### Step 3: 在远程服务器运行生成

```bash
ssh nmaseetacloud

# 确保项目已部署
cd /root/InstaScene

# 运行生成
python -m generation.in_situ.remote_mvdream_client \
    --mode generate \
    --input /root/remote_mvdream_data \
    --output /root/generated_views \
    --steps 20
```

#### Step 4: 下载生成结果

```bash
# 在远程打包
ssh nmaseetacloud
cd /root
tar -czf generated_views.tar.gz generated_views/

# 下载到本地
scp nmaseetacloud:/root/generated_views.tar.gz /home/meta2/InstaScene/output/

# 解压
cd /home/meta2/InstaScene/output
tar -xzf generated_views.tar.gz
```

#### Step 5: 继续本地优化

修改pipeline代码，加载生成的views并继续：

```python
# 加载远程生成的views
generated_views = {}
for img_path in Path("/home/meta2/InstaScene/output/generated_views").glob("generated_view_*.png"):
    view_id = int(img_path.stem.split('_')[-1])
    generated_views[view_id] = Image.open(img_path)

# 继续joint optimization
completed_instance = self.joint_optimizer.optimize_instance(...)
```

## 📋 环境准备

### 在nmaseetacloud上安装依赖

```bash
ssh nmaseetacloud

# 安装基础依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install numpy pillow

# 安装MVDream
pip install git+https://github.com/bytedance/MVDream.git

# 克隆项目（如果还没有）
cd /root
git clone <your-repo-url> InstaScene
cd InstaScene
pip install -r requirements.txt
```

## ⚠️ 注意事项

1. **数据大小**
   - Conditioning data约100-500MB
   - 传输时间取决于网络速度

2. **路径问题**
   - 确保远程服务器上的路径正确
   - Camera对象中的路径可能需要调整

3. **显存需求**
   - MVDream需要约8-12GB显存
   - 确认nmaseetacloud有足够显存

4. **模型缓存**
   - 首次运行会下载MVDream模型（约4GB）
   - 后续运行会使用缓存

## 🔍 故障排查

### 问题1: SSH连接失败
```bash
# 测试连接
ssh nmaseetacloud "echo 'Connection OK'"

# 检查SSH配置
cat ~/.ssh/config | grep -A 3 nmaseetacloud
```

### 问题2: 远程路径不存在
```bash
# 创建必要目录
ssh nmaseetacloud "mkdir -p /root/mvdream_generation /root/InstaScene"
```

### 问题3: 显存不足
```bash
# 在远程服务器检查显存
ssh nmaseetacloud "nvidia-smi"

# 减少inference steps
python -m generation.in_situ.remote_mvdream_client \
    --mode generate \
    --input /root/remote_mvdream_data \
    --output /root/generated_views \
    --steps 10  # 减少到10步
```

## 💡 推荐方案

**强烈推荐使用方案A（完整迁移）**，因为：
- ✅ 简单直接，一次运行完成
- ✅ 不需要数据传输
- ✅ 不需要修改代码
- ✅ 不会出现路径问题

只有在以下情况使用方案B：
- 数据集非常大（>10GB）
- 需要频繁测试MVDream参数
- 本地服务器有其他任务在运行
