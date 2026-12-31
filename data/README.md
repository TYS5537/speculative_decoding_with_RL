# SpeCo 实验数据

| 文件 | 用途 | 来源 | 原始文件大小 |
|---|---|---|---:|
| `dapo-math-17k.parquet` | GRPO 训练，Git LFS | [BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/tree/65877096c24ffa7abc4e4fa5edb95cf3413a5674) | 299,363,855 字节 |
| `aime-2024.parquet` | 能力验证 | [BytedTsinghua-SIA/AIME-2024](https://huggingface.co/datasets/BytedTsinghua-SIA/AIME-2024/tree/aa49075e24ad594b79fdf0bdcefa735c2181be67) | 29,619 字节 |

两个完整文件均保留上游内容，数据卡标注 [Apache 2.0](LICENSE)。原始文件中有重复题目，物理行数分别为 1,791,700 和 960。请勿将验证题混入训练集。

带 `.smoke` 的文件为本项目生成的小样本。使用 `prepare.py` 按提示去重、过滤超过 512 个 token 的提示、选取 64 道训练题及 30 道验证题并重新写为 Parquet。小样本校验值见 [smoke.json](smoke.json)。

在仓库根目录执行以下命令校验完整文件。若 DAPO 文件只有一百多字节，请先安装 Git LFS 并执行 `git lfs pull`。

```bash
python prepare.py verify
```
