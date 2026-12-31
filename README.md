# verl-SpeCo 同步 GRPO 复现

**直接执行 `python run.py` 会启动训练。** 默认使用 Qwen3-4B、单机 8 张昇腾 NPU，依次运行 `ar`、`frozen`、`online` 三组，每组跑完一轮去重后的 DAPO，结果写入 `runs/compare_4b`。只看配置请执行 `python run.py --action plan`。

每轮覆盖 17,398 道不同题目。为补齐最后一批，重复使用其中 2 道题。每步取 8 题，每题生成 2 条回答，每组共 2,175 个 RL 训练步。用 `python run.py --steps 24` 可限制每组只跑 24 步。要对照 [SpeCo 表 1](https://arxiv.org/html/2612.23918v1#S5)，请使用下文的 8B 实验配置。

## 从 GitHub 获取代码和两份完整数据

默认 4B 训练使用普通 Git 管理的去重文件，已经克隆仓库的用户无需另行下载大文件。以下命令适用于装有 Git LFS 并需要下载和校验两份原始文件的训练机。

```bash
git clone --recurse-submodules https://github.com/TYS5537/speculative_decoding_with_RL.git
cd speculative_decoding_with_RL
git lfs pull
python prepare.py verify
python run.py --action plan
```

已克隆但未拉取子模块时，运行 `git submodule update --init --recursive`。两份[完整数据](data/README.md)随仓库提供，无需再执行 `python prepare.py data`。模型权重需单独准备。下文的 ZIP 操作只适用于本地压缩包。

## 1. 在 Linux 训练机上启动

使用已配置驱动、PyTorch、Ray、verl 0.9 依赖和原生 DSpark MRV2 的环境。昇腾还需要匹配的 CANN、torch_npu 和 vLLM-Ascend。复现包包含两个项目的 Python 源码、官方示例、许可证、模型配置和小样本。加速器运行时和模型权重需要单独准备。启动器按本地源码设置 Python 搜索路径，两个项目无需重复安装。压缩包里的源码仅供运行，开发请用完整仓库。

| 压缩包 | 内容 | 用法 |
|---|---|---|
| `speco-repro-with-data.zip` | 代码、去重训练集、小样本和两份原始数据 | 解压一次即可，跳过 `python prepare.py data` |
| `speco-repro.zip` | 代码、去重训练集和小样本 | 可运行默认 4B 对照和短流程 |
| `speco-datasets.zip` | 两份完整数据 | 已有小包时，在 `speco-repro` 的上级目录解压补充包 |

默认 `full4b` 使用 `data/dapo-math-17k.epoch.parquet` 和 30 题的 AIME 验证集，默认关闭定期验证。`--profile smoke` 使用 64 题的训练小样本，默认 24 步。`--profile paper8b` 使用原始训练集 `data/dapo-math-17k.parquet` 和验证集 `data/aime-2024.parquet`。若设置了 `TRAIN_FILE` 或 `TEST_FILE`，会优先使用指定文件。

```bash
unzip speco-repro-with-data.zip
cd speco-repro
python run.py --action plan
```

`--action plan` 只解析配置，需要 Python 3.10+、Hydra 1.3 和 PyArrow。省略 `--action` 会启动训练。如果没有权重，执行 `python prepare.py weights` 下载约 8.3 GB 的 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) 和 [DSpark](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7)。下载需安装 huggingface_hub。服务器已有权重时，跳过下载，设置以下两个目录。

```bash
export MODEL_PATH=/models/Qwen3-4B
export DRAFTER_PATH=/models/dspark_qwen3_4b_block7
```

### 使用自己训练的 DSpark

也可以直接传模型目录，命令行路径优先于环境变量和 `run.py` 中的默认值。Draft 目录应包含 `config.json` 和 `model.safetensors` 或其分片索引。先检查一个已完成的 checkpoint。

```bash
python run.py --backend npu --devices 8 --mode all --action check \
    --model-path /models/Qwen3-4B --drafter-path /models/my_dspark/checkpoints/4
```

在线训练的块长和 Rollout 的投机长度默认都读取 Draft 目录下 `config.json` 的 `block_size`。BS5、BS7、BS15 默认分别验证 5、7、15 个 token。启动日志中的 `block_size` 和 `spec_verify_tokens` 会显示这两个值。这里的 BS 指 DSpark 块长，与 GRPO 的 batch size 无关。

需要单独调整投机长度时，用 `--verify-tokens` 指定 1 至 `block_size` 的整数。例如 BS15 权重配合 `--verify-tokens 7` 时，在线训练仍使用 15，vLLM 每轮最多验证 7 个候选 token。此参数不会修改原始 checkpoint。

支持原生 `Qwen3DSparkModel` 和全词表的 Speculators Qwen3 DSpark 导出。后者须使用 `sample_from_anchor=true`、5 层 Draft、5 个辅助隐藏层、vanilla Markov rank 256。检查会比对权重名称和形状，全词表导出可以省略与 Target 共享的词嵌入和输出头。训练时，程序在各投机组输出目录的 `drafter_mrv2/` 写入独立配置，用符号链接引用原始权重。请保持源目录可读。依据 [vLLM 的 DSpark 转换规则](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/transformers_utils/configs/speculators/algos.py#L157-L218)，Speculators 的 `aux_hidden_state_layer_ids` 是隐藏状态序号，转成解码器层号时每项减 1。原生配置的 `target_layer_ids` 保持不变。

### 启动训练

**昇腾 8 卡**。先跑在线组，确认日志后再做对照。以下命令不会改写设备可见性，请在调度器分配的单机环境使用。

```bash
python run.py --backend npu --devices 8 --profile smoke --mode online --steps 3 --action check
python run.py --backend npu --devices 8 --profile smoke --mode online --steps 3 --action train --out runs/first
python report.py runs/first
```

**NVIDIA 双卡**。官方 4B 示例使用这条路线。

```bash
python run.py --backend cuda --devices 2 --profile smoke --mode online --steps 3 --action check
python run.py --backend cuda --devices 2 --profile smoke --mode online --steps 3 --action train --out runs/first-cuda
```

**三组顺序对照**。昇腾示例如下。CUDA 请加 `--backend cuda --devices 2`。每组从同一初始权重重新启动。重复运行可加 `--out runs/compare_4b_2` 指定新目录，已有结果不会被覆盖。

```bash
python run.py
python report.py runs/compare_4b --warmup 4
```

默认 4B 训练每题最多使用 2,048 个提示 token 和 1,024 个回答 token。完整一轮的步数从训练文件行数和批量大小计算。自定义训练文件必须满足每批 8 题且行数整除 8，超长题会报错。数据处理详见[数据说明](data/README.md)。

| 模式 | 生成 | Draft 更新 | 应看到的证据 |
|---|---|---|---|
| ar | 原生自回归 | 关闭 | 原生 verl 生成和整步耗时 |
| frozen | 固定 DSpark | 关闭 | 生成步数、投机统计 |
| online | DSpark | 每 2 步触发一次，每次优化 2 步 | 至少一次真实优化和一次权重发布 |

短流程每步 8 题，每题采样 2 条，回答上限 1,024，温度 1，TP=2，Target 使用 GRPO 与 KL 损失。第 2 步计划训练并发布 Draft，第 3 步可供更新后生成。使用旧策略概率前向采集特征，最低采集行数下调到 32，避免短回答导致收集不到样本。3 步只验证流程，尤其不能用它估计长期策略漂移或任务准确率。

## 2. 如何看结果

`--action plan` 只读数据、模型配置和 Hydra 配置。`--action check` 还检查 Linux、可用设备数、运行时导入、verl API 及 safetensors 分片头。NPU 环境下还会在当前进程导入 vLLM rollout 副本类。它不会初始化训练集群或验证显存够用。只有 `--action train` 执行官方训练入口。默认关闭 checkpoint 写入，若需要保留权重，启动时加 `--save-freq 20` 等正数，注意额外磁盘需求和计时影响。

### 昇腾多卡绑卡检查与 FusedMoE 兼容

在已分配的单机上运行 `python run.py --action check-binding`。它新建临时本地 Ray 实例，每张卡申请一个独立 actor，无需权重和数据。每个 actor 只看到一张卡，因此都使用进程内的 `npu:0`。判断是否挤卡要看每一行的 Ray 分配值 `ids[0]`、可见卡号 `visible` 和 ACL 查询得到的 `logic` 是否相同，以及各行卡号是否互不重复。仅看 `count=1` 无法排除挤卡。

所有映射通过后才在各卡执行小张量测试。若 ACL 缺少映射查询接口，检查会报告无法验证。此命令检查 Ray 单卡隔离，验证训练与推理协同还需短跑。请保留调度器分配的可见卡列表，避免手动添加全局 `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES`。

旧版 AR 的全局 `worker_process_setup_hook` 可能在 Ray 分卡前导入 `torch_npu`，导致多个进程的 ACL 逻辑卡都为 0。新版已移除这个全局钩子。NPU 的 AR 训练和导入检查会创建临时的 verl 0.9.0 源码副本，将旧版 `FusedMoE` 读取改为可选，保留旋转位置编码补丁。退出后清理副本，原始子模块保持不变。投机训练组沿用 SpeCo 自带的兼容处理。

先确认输出包含 `Ray NPU binding and tensor checks passed: 8/8` 和 `NPU rollout import OK`。再用新目录跑 1 步 AR，确认实际卡占用正常后启动完整对照。

```bash
python run.py --action check-binding
python run.py --mode ar --action check
python run.py --mode ar --steps 1 --out runs/ar_binding_test
python run.py --out runs/compare_4b_binding
python report.py runs/compare_4b_binding --warmup 4
```

### 对照报告

每组在输出目录下保存 `run.json`、`config.yaml` 和 `metrics.jsonl`。投机组另有 `result.json`。报告调用 SpeCo 自带的验收函数，对在线组检查 `completed`、`errors`、`optimizer_steps`、`publications`。如果优化或发布次数为零，应先检查模型格式、样本长度及采集日志。即使通过验收，也建议检查第 3 步的接受长度和发布日志，确认引擎实际使用了更新后的模型。

按相同步数比较 `timing_s/gen` 与 `timing_s/step`。整步加速比等于 AR 平均整步耗时除以该组平均整步耗时。先看 frozen 相对 ar 的基础收益，再看 online 相对 frozen 是否回本。同步记录回答长度，查看验证集准确率是否异常。缺失的接受长度显示为 `-`，需要在引擎日志里确认投机是否实际生效。

## 3. 对照论文的 8B 实验

此配置面向单机 16 张昇腾 NPU。它会顺序提交四组各 200 步训练，先用 `plan`、`check` 检查。若此前设置了 4B 权重路径，切换到 8B 前取消这些变量。已有 8B 权重和两份完整 Parquet 时，可以直接指定 `MODEL_PATH`、`DRAFTER_PATH`、`TRAIN_FILE`、`TEST_FILE`，跳过下载。

```bash
unset MODEL_PATH DRAFTER_PATH TRAIN_FILE TEST_FILE
# 仅在缺少完整数据时运行 python prepare.py data
python prepare.py weights8b
python run.py --profile paper8b --mode all --action check
python run.py --profile paper8b --mode all --action train --out runs/paper8b
python report.py runs/paper8b
```

每步 64 题、每题 5 条，回答上限 8,192，每 5 步验证一次。在线组每 5 步安排 20 次 Draft 优化。第四组 `adaptive` 开启冻结与恢复，并在预算 80 条内优先从接受长度最低的 10% 请求中抽取 40% 的训练样本。实际是否触发冻结，要查日志。复现实验使用当前仓库的冻结判据和固定 7 token 验证，未重建论文发表时的全部运行时与硬件条件。

| 论文同步 NPU 对照值 | 生成秒/步 | 整步秒/步 | 整步加速 |
|---|---:|---:|---:|
| ar | 189.6 | 294.0 | 1.00× |
| frozen | 116.1 | 220.8 | 1.33× |
| online | 109.7 | 222.1 | 1.32× |
| adaptive | 106.4 | 213.8 | 1.38× |

以上均为[论文结果](https://arxiv.org/html/2612.23918v1#S5)，本项目尚未获得设备实测值。

## 4. 复现依据与环境

- 固定 [verl 0.9.0](https://github.com/verl-project/verl/tree/91c297dc8d9991b79c90cad5b50683a5d6d8c02b) 与 [verl-SpeCo](https://github.com/verl-project/verl-SpeCo/tree/bec84a55550b9842cd588bdce54104e7694a4c4b)。未改上游源文件。若从脚本重新建目录，运行 `python prepare.py sources`，再运行 `python prepare.py data`。已有完整工作区或解压包可跳过。
- [官方 4B 双卡脚本](https://github.com/verl-project/verl-SpeCo/blob/bec84a55550b9842cd588bdce54104e7694a4c4b/examples/dspark_mrv2/run_qwen3-4b_drafter_dspark_vllm.sh) 配合 [8B 昇腾脚本](https://github.com/verl-project/verl-SpeCo/blob/bec84a55550b9842cd588bdce54104e7694a4c4b/examples/dspark_mrv2/run_qwen3-8b_drafter_dspark_vllm_npu.sh) 整理。4B 昇腾为适配配置，卡数是起点，未验证最低显存需求。
- [官方兼容说明](https://github.com/verl-project/verl-SpeCo/blob/bec84a55550b9842cd588bdce54104e7694a4c4b/docs/usage.md#runtime-compatibility) 给出固定验证的昇腾组合 [vLLM 58d3918](https://github.com/vllm-project/vllm/tree/58d3918e3ea0a544ffedadad2ba84559e9c51d8f) 与 [vLLM-Ascend 27a9476](https://github.com/vllm-project/vllm-ascend/tree/27a94764b5ead50ed3e42ab52a257c2173032750)。GPU 也需要原生支持 DSpark 的 vLLM。适配器设置 V1 引擎和 MRV2，使用同步旧版训练器，关闭自适应验证。无需另装 speculators。
- 训练数据来自 [DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k)，验证数据来自 [AIME-2024](https://huggingface.co/datasets/BytedTsinghua-SIA/AIME-2024)。两份原始文件均含重复行。短流程按源文件顺序去重，用 4B 分词器筛选 64/30 道题，保留原始提示与奖励字段。完整文件的版本和 SHA-256 在 `prepare.py` 中。

## 5. 本机验证

```powershell
.\.venv\Scripts\python.exe cpu_smoke.py
.\.venv\Scripts\python.exe -m unittest -v test_plan test_report
.\.venv\Scripts\python.exe run.py --action plan
```

CPU 测试用小型随机 DSpark 和合成特征做一次真实反向传播，未加载 4B 权重。配置测试通过官方入口的 `--cfg job` 读取 YAML，使用文件搜索路径，避免在 Windows 上导入 Ray。报告测试用模拟日志检查缺步、重复、无效计时和发布失败。当前电脑只有 Intel 核显，应用控制策略阻止 Ray 加载。请勿将 Windows 的 .venv 复制到训练机。
