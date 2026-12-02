# π0.5 10k checkpoint：RL-Token Stage 1 交接包

## 从 GitHub 下载后运行

仓库：`gaolin0621/pi05-rlt-stage1`（私有，接收人需获仓库访问权限）。数据在同仓库 `dataset-v1` Release 的附件，模型从固定的 Hugging Face revision 下载。

适用条件：Linux x86_64、Python 3.12、支持 CUDA 12.6 的 NVIDIA 驱动；已在 L40 46 GB 验证。全新环境建议预留至少 50 GB 磁盘（包括环境、9.4 GB 基座、数据和检查点峰值）。8 GB 显卡不适用默认配置。

```bash
# 先安装 GitHub CLI，并登录有该私有仓库权限的账号
gh auth login
gh repo clone gaolin0621/pi05-rlt-stage1
cd pi05-rlt-stage1

# 新机器：安装依赖、自动获取模型和数据、校验；不启动训练
bash bootstrap.sh --data-home "$HOME/rlt-data"

# GPU 空闲后做真实反向测试，再启动后台训练
bash train.sh --smoke
bash start.sh
tail -f "$(cat runs/latest_log.txt)"
```

首次准备需要 PaliGemma tokenizer 的 HF 访问权限或离线缓存。若提示 gated/401，请先在 Hugging Face 的 google/paligemma-3b-pt-224 页面申请并接受条款，用 `.venv/bin/hf auth login` 登录后重试。不要把令牌放进仓库。已有同一台 GPUFree 的环境和资产时，只需 `bash bootstrap.sh --existing-env`。

如果希望单条命令完成准备、smoke 和前台正式训练，可运行 `bash run.sh --data-home "$HOME/rlt-data"`；已有 GPUFree 环境可运行 `bash run.sh --existing-env`。正式训练约需数天，终端需保持运行；后台建议用上面的 start.sh。

若不安装 gh，可手动下载代码与 Release 数据附件，在 bootstrap 参数中加 `--dataset-archive /path/to/uma_dual_piper_merged_stage1.tar`。

## 训练范围

这是从现有工程提取的独立训练包，参考 Zhengsw03/RL-Token-Pi05-open 的 Token 重建训练。全参指 RLTokenEncoder + RLTokenDecoder 全部 407,070,720 个参数参与训练，不使用 LoRA；π0.5 基座冻结。若需要连 π0.5 一起更新，这个包不实现该目标。

Stage 1 学习把冻结 π0.5 的图像前缀特征压缩为 Token 并重建，不是成功/失败奖励驱动的真机强化。它为后续 Actor/Critic 阶段准备表示，本包不包含第二阶段的运行入口，也不控制机械臂。

## 交给另一个人需要哪些文件

1. 本代码压缩包（含上游 Token 源码、实际 LeRobot 运行时源码快照、依赖锁和校验脚本）。
2. 完整模型目录 `/root/gpufree-data/models/pi0.5_v1_10k_step/pretrained_model`，包含权重、config、前后处理配置和统计 safetensors，不能只给 model.safetensors。
3. 完整数据目录 `/root/gpufree-data/datasets/uma_dual_piper_20261128_merged_lerobot`，保留 meta/data/videos 的目录结构。
4. tokenizer 离线缓存，或由对方使用自己的 Hugging Face 账号下载 `google/paligemma-3b-pt-224` 的 tokenizer。现有缓存目录为 `/root/gpufree-data/hf_cache/hub/models--google--paligemma-3b-pt-224`，复制整个模型缓存目录并保留 blobs/refs/snapshots 的相对软链接。不要复制 HF 登录令牌。

代码适合放 GitHub；模型放 Hugging Face Model 仓库，数据放 Dataset 仓库。也可直接私下传压缩包。代码包不含大模型、数据或 tokenizer，不含账号密码。需要公开发布时应保留 LICENSE/NOTICE，并遵循各自上游条款。

## 已有 GPUFree：运行步骤

代码已放在 `/root/gpufree-data/pi05-10k-rlt-stage1-handoff`。先停止同一 GPU 上的推理/其他训练，再做 GPU smoke；本次交接没有自动启动训练或停止你的推理。

```bash
cd /root/gpufree-data/pi05-10k-rlt-stage1-handoff
bash check.sh
bash train.sh --smoke
```

`check.sh` 校验环境、模型、数据和 CPU 单元测试。`--smoke` 使用真实数据执行一次完整梯度累积和优化器更新，确认所有 Token 参数收到梯度、基座无梯度；不保存模型。正常结束后再正式训练：

```bash
bash start.sh
tail -f "$(cat runs/latest_log.txt)"
```

启动信息仅代表进程已创建；应继续看到 `tensor_contract` 和 loss 才能确认训练实际运行。前台运行可用 `bash train.sh`。同一包的训练与 smoke 有互斥锁。

**空间要求：首次训练脚本要求输出盘约 14.13 GiB 空闲用于原子保存，建议至少 20 GiB。交接检查时仅剩约 14.06 GiB，尚未满足要求；请先扩容或自行清理确认不再需要的文件。**

## 新机器

推荐 Python 3.12、CUDA 12.6 对应的 PyTorch 2.7.1 环境。提供可选环境安装脚本：

```bash
bash setup_new_environment.sh
export RLT_PYTHON="$PWD/.venv/bin/python"
```

安装脚本末尾会运行 check，因此应先放好模型/数据/tokenizer。该全新环境安装流程尚未在另一台机器实际验证；已验证的是 GPUFree 的 `/opt/pi05-relative/bin/python`。

修改 `config.json` 中的 pi05_path、dataset_root、stage1_dir 为实际路径；默认路径相同则不用改。设置 `HF_HOME` 为包含 hub 子目录的缓存根目录。训练脚本默认离线，避免训练中隐式下载。LeRobot 源码会自动解压到 runtime/source，仅影响本包 PYTHONPATH，不替换部署环境。

若使用自己的 HF 账号重新下载 tokenizer，可先在安装好依赖的环境运行（需具备该模型访问权限）：

```bash
export HF_HOME=/root/gpufree-data/hf_cache
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('google/paligemma-3b-pt-224',
    revision='35e4f46485b4d07967e7e9935bc3786aad50687c',
    allow_patterns=['tokenizer*', 'special_tokens_map.json', 'added_tokens.json'])
PY
```

上面的 python 必须是刚安装依赖的 Python。然后运行 `bash check.sh` 和 GPU smoke；检查失败时不要绕过。

## 默认训练配置

- 30,000 次优化器更新；微批次 4，累积 16，有效 batch 64。这里的 30k 是更新步数，不是遍历数据的轮数。
- Token 维度 2048，Encoder/Decoder 各 4 层；FP32 参数，BF16 autocast。
- AdamW，学习率 1e-4、weight decay 1e-5、warmup 200，随后余弦衰减，梯度裁剪 1。
- 在线提取冻结 VLA 特征，不需要上百 GiB 特征缓存。
- 数据 201 回合、38,482 帧；180 回合/34,314 帧训练，21 回合/4,168 帧留出。
- 按回合划分，避免相邻帧跨训练/验证；验证固定每回合最多 16 帧，共 336 帧。
- 第 1 步及每 1,000 步验证保存；最后一步也保存。配置中的 stage2、Actor/Critic、transport 字段仅保留兼容配置，不代表本包执行第二阶段。
- 数据曾发现 96 回合存在超过两个采样周期的间隔。本阶段按单帧特征重建，不作等间隔动作序列假设，但这不等于原始数据质量无需复查。

## 输出与续训

默认输出 `/root/gpufree-data/pi05-10k-rlt-training/stage1`：

- `last.pt`：滚动保存 Token 权重、优化器、随机状态和模型身份，可续训。
- `best.pt`：验证损失最优的 Token 权重及元信息，无优化器，不作续训入口。
- `split.json`：验证回合和帧列表。

不会每 1,000 步永久保留一份大 checkpoint，仅保留 last 和 best，原子保存期间会临时占用额外磁盘。

```bash
bash start.sh --resume /root/gpufree-data/pi05-10k-rlt-training/stage1/last.pt
```

续训要求相同基座、配置、总步数与有效 batch。随机状态恢复，但 DataLoader 遍历位置不恢复，不保证逐位复现。checkpoint 为本项目 `schema=2` 格式，含 encoder/decoder 字段，不能直接当成上游 `best_checkpoint.pt` 或完整 π0.5 模型；接第二阶段时需适配读取方式并核对 base_identity。

## 来源与验证边界

- 上游仓库：https://github.com/Zhengsw03/RL-Token-Pi05-open
- Token 源码快照 commit：e3c1f4517108fdff66d93b68bae3a16fc1cd5dd3，见 UPSTREAM_SNAPSHOT.json。
- 基座：https://huggingface.co/Shumin001/pi0.5_v1_10k_step
- 基座 revision：9987e8b7a04bc2c6cdccecd791bffd7346a09043。
- model.safetensors SHA256：a11e1f2602534cc0ba54087976dc5d276e234cf42df196dfa0edf51addad1ff4。
- 实际运行时版本和源码哈希见 runtime/environment.json；运行时含兼容性改动，不能只换成任意 pip lerobot 版本。
- 已在现有 GPUFree 验证：模型合同与哈希、25 个数据文件哈希、三路视频抽样解码、回合划分和 3 项 CPU 测试。检查日志随包附带。
- 新 10k 基座已通过真实 GPU smoke：micro batch 4 × accumulate 16；所有 407,070,720 个 Token 参数收到梯度，基座无梯度；特征 [4,768,2048]，Token [4,2048]；一次更新 8.93 秒、loss 1.6193，详见 GPU_SMOKE.log。该次验证不保存权重；完整 30k 训练尚未执行。验证可运行不等于承诺收敛或真机插入成功率。
