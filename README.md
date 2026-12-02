# 🎵 GenMusic:风格化音乐生成 (Style-Conditioned Music Generation)

一个独立、端到端的音乐生成项目:训练条件 LSTM,
根据**风格标签**(jig / reel / waltz / hornpipe / polka / slip jig …)
生成对应风格的爱尔兰民间音乐 (ABC 记谱法)。

项目覆盖 **数据准备 → 模型训练 → 风格化采样生成 → 音频合成 → 自动评估** 的完整流水线,
训练产物可脱离 notebook 环境独立推理与发布。

## 🖼️ 项目总览

![项目整体架构](./figs/overview_GenMusic.png)

## 📦 项目结构

```
.
├── src/
│   ├── Style_Music_Generation_Project.ipynb  # 主 notebook:数据准备 + 训练 + 生成 + 评估
│   ├── PT_Music_Generation_Completed.ipynb   # 参考 notebook(基础字符级 LSTM 版本)
│   ├── generate.py                           # 训练后用于推理的独立 CLI 脚本
│   └── utils.py                              # ABC 工具:数据下载/解析、ABC→WAV、评估
├── figs/
│   └── overview_GenMusic.png                 # 项目整体架构图
├── report/
│   └── GenMusic_report.pdf                   # 项目报告
├── LICENSE
└── README.md                                 # 本文件
```

训练完成后会额外产生:
```
├── style_music_model.pt        # 最终模型 + 词表 + 风格表(可单独发布)
├── style_ckpts/epoch_*.pt      # 每个 epoch 的中间 checkpoint
└── generated/*.wav             # 各风格的生成音频
```

---

## 🚀 快速开始

### Step 1 — 在 Colab / Jupyter 中运行 `src/Style_Music_Generation_Project.ipynb`

按顺序执行每一个 cell:

1. 安装依赖 (`mitdeeplearning`、`abcmidi`、`timidity`)
2. 加载数据集并**从 ABC 的 `R:` 字段自动抽取风格标签**
3. 过滤掉样本太少的风格,构建 `style2idx` 词表
4. 训练 `StyleConditionedLSTM` (≈15 epoch,GPU 上约 10 分钟)
5. 对每个保留下来的风格各生成一段音乐并播放
6. 保存 `style_music_model.pt`

### Step 2 — 训练完成后用 `generate.py` 独立推理

```bash
# 列出可用风格
python generate.py --ckpt style_music_model.pt --list_styles

# 生成一首 jig
python generate.py --ckpt style_music_model.pt --style jig \
    --length 1500 --temperature 0.85 --top_k 8 \
    --out my_jig.abc --wav my_jig.wav

# 同一个 checkpoint 切换风格
python generate.py --ckpt style_music_model.pt --style reel  --out reel.abc
python generate.py --ckpt style_music_model.pt --style waltz --out waltz.abc
```

---

## 🧠 模型架构

```
┌─────────────────┐
│  char_idx (B,L) │──→ Char Embed (256-d) ──┐
└─────────────────┘                         │
                                            ├── concat ──→ LSTM x2 (1024) ──→ Linear ──→ logits
┌─────────────────┐                         │
│  style_idx (B,) │──→ Style Embed (64-d) ──┘ (沿时间轴广播)
└─────────────────┘
```

**关键设计**:
- 风格嵌入在**每个时间步**都参与计算,信号持续存在,而不是只影响初始隐状态。
- 训练时一个 batch 的样本来自不同歌曲,每条样本带有自己的标签 → 模型必须学会"风格-字符模式"的关联。
- 推理时用 **temperature + top-k 采样**,避免重复循环又控制随机性。

---

## ✨ 核心特性

| 特性      | 说明 |
|----------|------|
| 风格条件输入 | 字符序列 + 风格标签,标签自动从 ABC `R:` 字段抽取 |
| 模型      | 2 层 LSTM + dropout + 梯度裁剪 |
| 采样      | temperature + top-k,兼顾多样性与结构稳定性 |
| 风格控制   | 用户可指定生成何种风格,同一 checkpoint 可随时切换 |
| 评估      | 听感 + **R: 字段一致性 + 拍号检查** |
| 持久化     | 保存 state_dict **+ 词表 + 风格表**,可独立加载发布 |
| 推理      | 独立 CLI 脚本 `generate.py`,无需 notebook 环境 |

---

## 🔧 可调超参数

在 notebook 的"训练超参数" cell 中:

| 参数 | 默认值 | 作用 |
|---|---|---|
| `SEQ_LENGTH` | 100 | 训练样本片段长度 |
| `BATCH_SIZE` | 32 | batch size |
| `EPOCHS` | 15 | 训练 epoch 数 |
| `LEARNING_RATE` | 3e-3 | 学习率 (用 CosineAnnealingLR 衰减) |
| `SAMPLES_PER_EPOCH` | 4000 | 每 epoch 采样多少序列片段 |
| `MIN_SAMPLES_PER_STYLE` | 30 | 风格保留阈值,数据少的风格学不好 |

在 `generate_styled()` / `generate.py` 中:

| 参数 | 默认值 | 作用 |
|---|---|---|
| `temperature` | 0.85–0.9 | <1 更保守、重复;>1 更随机、可能跑飞 |
| `top_k` | 8 | 每步只在前 k 个概率最大的字符中采样 |
| `length` | 1200 | 生成字符数(通常足够 2–3 首曲子) |
| `start_string` | `"X:1\n"` | 种子前缀,ABC 必以 `X:` 开头 |

---

## 🧪 如何评估生成质量

notebook 第 11 节有 `quick_eval()`,自动检查:

1. **`mdl.lab1.extract_song_snippet`** 能否切出完整曲子 → 结构合法性
2. 生成内容里出现的 `R:` 字段,是否归一化后等于用户请求的风格 → 风格一致性
3. `M:` 拍号字段是否与该风格的常见拍号匹配

更严格的评估可加:
- 用一个判别器 (小型分类器) 在真实数据上训练,然后给生成样本打分。
- 计算生成片段与训练集的 n-gram 重叠度,看模型是不是单纯背书。

---

## 🚧 已知局限

- 字符级 LSTM 难以学习长距离结构(整首曲子的乐句对称、AABB 结构等)。
  Transformer 通常更好。
- 一些罕见风格 (slip jig、march) 样本太少,生成质量会差一截。
- 风格抽取依赖 `R:` 字段,数据集里没填写的歌只能用拍号粗略推断。

## 🛣️ 下一步

- 用 FiLM 调制层代替单纯拼接
- 把 LSTM 换成 Transformer decoder + style 作 prefix token
- Classifier-Free Guidance 增强风格强度
- 支持多标签条件(风格 + 调式 + 速度)
- 风格嵌入插值,实现"50% reel + 50% jig"等混合风格
