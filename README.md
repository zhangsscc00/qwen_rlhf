# Qwen2.5-Coder-3B-Instruct 代码编辑 SFT / GRPO 工程

第一版目标：

- 底座：`Qwen2.5-Coder-3B-Instruct`
- 场景：**单文件 Python 代码编辑**
- 主训练任务：**SEARCH / REPLACE diff-hunk**
- 数据：`CommitPackFT` 半合成 + 可选 `InstructCoder` 补料
- 评测：离线 patch 解析 / 应用 / exact / syntax / minimality
- RL：先放 `GRPO` 骨架，训练前再对齐硬件与 reward 细节

## 当前目录约定

- `models/`：模型权重
- `data/raw/`：原始缓存
- `data/processed/`：训练与验证集
- `artifacts/`：LoRA / 训练输出
- `scripts/`：可直接运行的脚本
- `src/qwen_edit/`：核心逻辑

## 建议先跑

### 1) 下载模型

优先用 ModelScope：

```powershell
.\.venv\Scripts\python scripts\download_model.py `
  --model-id Qwen/Qwen2.5-Coder-3B-Instruct `
  --target-dir models/Qwen2.5-Coder-3B-Instruct-ms `
  --source auto
```

如果网络慢，可以分块续传：

```powershell
.\.venv\Scripts\python scripts\download_model.py `
  --model-id Qwen/Qwen2.5-Coder-3B-Instruct `
  --target-dir models/Qwen2.5-Coder-3B-Instruct-ms `
  --source modelscope `
  --chunk-mb 64
```

检查是否下完整：

```powershell
.\.venv\Scripts\python scripts\check_model_ready.py `
  --model-dir models/Qwen2.5-Coder-3B-Instruct-ms
```

### 2) 先造一小份 pilot 数据

```powershell
.\.venv\Scripts\python scripts\build_semisynth_dataset.py `
  --config configs/dataset_semisynth.yaml `
  --max-examples 200
```

### 3) 看训练前的数据质量

```powershell
Get-Content data\processed\semisynth_train.jsonl -TotalCount 3
```

### 4) 真正开训前

先确认：

- 模型权重是否完整
- GPU / CUDA / 量化方案是否可用
- pilot 数据质量是否过关
- 是否先只训 Python

## 注意

当前环境里 PyTorch 是 **CPU 版**。代码骨架已经按 LoRA / 4bit 训练写好，但真正开训前，需要再确认：

- 是否切到 Linux / WSL
- 是否安装可用的 CUDA PyTorch
- Windows 下是否能用 `bitsandbytes`

第一版先把 **模型下载、数据管线、SFT/评测/GRPO代码骨架** 落好。
