# SpeCo 实验数据

| 文件 | 用途 | 来源 | 原始文件大小 |
|---|---|---|---:|
| `dapo-math-17k.parquet` | GRPO 训练，Git LFS | [BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/tree/65877096c24ffa7abc4e4fa5edb95cf3413a5674) | 299,363,855 字节 |
| `aime-2024.parquet` | 能力验证 | [BytedTsinghua-SIA/AIME-2024](https://huggingface.co/datasets/BytedTsinghua-SIA/AIME-2024/tree/aa49075e24ad594b79fdf0bdcefa735c2181be67) | 29,619 字节 |

两个完整文件均保留上游内容，数据卡标注 [Apache 2.0](LICENSE)。原始文件中有重复题目，物理行数分别为 1,791,700 和 960。请勿将验证题混入训练集。

默认 4B 对照读取 `dapo-math-17k.epoch.parquet`。此文件由原始 DAPO 按用户消息全文去重，保留首次出现的记录。共有 17,398 道不同的题目，其中 7 道存在不同的参考答案，这里沿用首条记录的答案，未人工裁定。原始数据保留全部答案。为避免 verl 的 `drop_last=True` 丢掉尾批，末尾补入开头 2 道题，合计 17,400 行。每批 8 题，每轮 2,175 步。

该文件随普通 Git 和两种复现压缩包分发。若要重新生成，准备原始 DAPO 后运行 `python prepare.py epoch`。脚本先核对源文件的 SHA-256，生成文件的 Parquet 元数据 `dapo_epoch` 记录了去重、参考答案冲突和补齐的统计。

带 `.smoke` 的文件为本项目生成的小样本。使用 `prepare.py` 按提示去重、过滤超过 512 个 token 的提示、选取 64 道训练题及 30 道验证题并重新写为 Parquet。小样本校验值见 [smoke.json](smoke.json)。

在仓库根目录执行以下命令校验完整文件。若 DAPO 文件只有一百多字节，请先安装 Git LFS 并执行 `git lfs pull`。

```bash
python prepare.py verify
```
