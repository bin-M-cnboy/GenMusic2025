"""
generate.py — 独立的风格化音乐生成脚本

用法:
    python generate.py --ckpt style_music_model.pt --style jig --out my_song.abc
    python generate.py --ckpt style_music_model.pt --style reel --length 2000 --temperature 0.9 --top_k 8

加载训练好的 checkpoint(由 Style_Music_Generation_Project.ipynb 保存),
按指定风格生成 ABC 格式的音乐文本。

如果系统装有 abcmidi + timidity,会同时把第一首生成的曲子转成 .wav 音频。
"""

import argparse
import os
import re
import subprocess
import sys
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


# =====================================================================
# 模型定义 — 必须与训练时一致
# =====================================================================
class StyleConditionedLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_styles: int,
        embedding_dim: int = 256,
        style_embedding_dim: int = 64,
        hidden_size: int = 1024,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_styles = num_styles

        self.char_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.style_embedding = nn.Embedding(num_styles, style_embedding_dim)

        self.lstm = nn.LSTM(
            input_size=embedding_dim + style_embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def init_hidden(self, batch_size, device):
        h = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        return (h, c)

    def forward(self, x, style, state=None, return_state=False):
        B, L = x.shape
        char_emb = self.char_embedding(x)
        style_emb = self.style_embedding(style).unsqueeze(1).expand(B, L, -1)
        combined = torch.cat([char_emb, style_emb], dim=-1)

        if state is None:
            state = self.init_hidden(B, x.device)
        out, state = self.lstm(combined, state)
        out = self.dropout(out)
        logits = self.fc(out)
        return logits if not return_state else (logits, state)


# =====================================================================
# 加载与生成
# =====================================================================
def load_model(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = StyleConditionedLSTM(
        vocab_size=cfg["vocab_size"],
        num_styles=cfg["num_styles"],
        embedding_dim=cfg["embedding_dim"],
        style_embedding_dim=cfg["style_embedding_dim"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return (
        model,
        ckpt["char2idx"],
        np.array(ckpt["idx2char"]),
        ckpt["style2idx"],
        ckpt["idx2style"],
    )


@torch.no_grad()
def generate(
    model,
    char2idx,
    idx2char,
    style2idx,
    style: str,
    start_string: str = "X:1\n",
    length: int = 1200,
    temperature: float = 0.9,
    top_k: int = 8,
    device=None,
):
    device = device or next(model.parameters()).device
    if style not in style2idx:
        raise ValueError(
            f"Unknown style '{style}'. Available: {list(style2idx)}"
        )

    style_idx = torch.tensor([style2idx[style]], dtype=torch.long, device=device)
    input_idx = torch.tensor(
        [[char2idx[c] for c in start_string]], dtype=torch.long, device=device
    )
    state = model.init_hidden(1, device)
    logits, state = model(input_idx, style_idx, state=state, return_state=True)
    last = logits[0, -1, :]

    out = list(start_string)
    for _ in range(length):
        scaled = last / max(temperature, 1e-8)
        if top_k and top_k > 0:
            v, _ = torch.topk(scaled, top_k)
            scaled[scaled < v[-1]] = -float("inf")
        probs = torch.softmax(scaled, dim=-1)
        nxt = torch.multinomial(probs, 1)
        out.append(idx2char[nxt.item()])
        logits, state = model(nxt.view(1, 1), style_idx, state=state, return_state=True)
        last = logits[0, -1, :]
    return "".join(out)


def extract_first_song(abc_text: str) -> Optional[str]:
    """提取生成文本里第一首完整的歌(由两个 X: 之间的内容判定)。"""
    matches = re.split(r"(?=^X:\s*\d+)", abc_text, flags=re.MULTILINE)
    for block in matches:
        block = block.strip()
        if block.startswith("X:") and "K:" in block and "|" in block:
            return block
    return None


def abc_to_wav(abc_text: str, out_wav: str) -> bool:
    """如果系统有 abc2midi + timidity,把 ABC 转成 WAV。返回是否成功。"""
    tmp_abc = out_wav + ".abc"
    tmp_midi = out_wav + ".mid"
    try:
        with open(tmp_abc, "w") as f:
            f.write(abc_text)
        r = subprocess.run(
            ["abc2midi", tmp_abc, "-o", tmp_midi],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or not os.path.exists(tmp_midi):
            print("abc2midi failed:", r.stderr[:200])
            return False
        r = subprocess.run(
            ["timidity", tmp_midi, "-Ow", "-o", out_wav],
            capture_output=True, text=True,
        )
        return r.returncode == 0 and os.path.exists(out_wav)
    except FileNotFoundError as e:
        print(f"  (跳过音频转换: 系统未安装 {e.filename})")
        return False
    finally:
        for f in [tmp_abc, tmp_midi]:
            if os.path.exists(f):
                os.remove(f)


# =====================================================================
# CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Style-conditioned ABC music generator")
    parser.add_argument("--ckpt", required=True, help="checkpoint 文件路径 (.pt)")
    parser.add_argument("--style", default=None, help="风格标签,如 jig/reel/waltz")
    parser.add_argument("--list_styles", action="store_true", help="列出可用风格然后退出")
    parser.add_argument("--start", default="X:1\n", help="生成的种子前缀")
    parser.add_argument("--length", type=int, default=1200, help="生成字符数")
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--out", default="generated.abc", help="输出 ABC 文件路径")
    parser.add_argument("--wav", default=None, help="可选: 输出 WAV 文件路径")
    parser.add_argument("--seed", type=int, default=None, help="随机种子,保证可复现")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {args.ckpt} (device: {device}) ...")
    model, c2i, i2c, s2i, i2s = load_model(args.ckpt, device)
    print(f"Loaded. Available styles: {list(s2i.keys())}")

    if args.list_styles:
        return

    if args.style is None:
        print("ERROR: 需要 --style,可用风格见上方")
        sys.exit(1)

    print(f"Generating in style: {args.style} ...")
    text = generate(
        model, c2i, i2c, s2i,
        style=args.style,
        start_string=args.start,
        length=args.length,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )

    with open(args.out, "w") as f:
        f.write(text)
    print(f"ABC saved to {args.out} ({len(text)} chars)")

    if args.wav:
        first = extract_first_song(text)
        if first is None:
            print("没能从生成结果中切出一首完整的曲子,跳过 WAV 转换")
        else:
            ok = abc_to_wav(first, args.wav)
            if ok:
                print(f"WAV saved to {args.wav}")
            else:
                print("WAV 转换失败,请确认已安装 abcmidi + timidity")


if __name__ == "__main__":
    main()
