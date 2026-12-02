"""
utils.py — 独立的 ABC 音乐工具模块

替代 mitdeeplearning 在本项目里用到的部分:
- load_training_data(): 下载并解析 Irish ABC 数据集
- play_song(abc_text): ABC → MIDI → WAV → IPython Audio
- extract_song_snippet(text): 从生成文本中切出完整曲子
- PeriodicPlotter: 训练时定期画 loss 曲线

依赖:
    pip install requests numpy matplotlib scipy ipython
    apt-get install abcmidi timidity   (用于 play_song,可选)
"""

import os
import re
import time
import shutil
import subprocess
import tempfile
from typing import List, Optional

import numpy as np


# ============================================================
# 数据集下载与解析
# ============================================================
# Irish ABC 数据集的几个备选下载地址,从 MIT introtodeeplearning 仓库镜像
_DATA_URLS = [
    "https://raw.githubusercontent.com/MITDeepLearning/introtodeeplearning/master/mitdeeplearning/data/irish.abc",
    "https://github.com/MITDeepLearning/introtodeeplearning/raw/master/mitdeeplearning/data/irish.abc",
]
_DATA_CACHE = os.path.join(os.path.expanduser("~"), ".cache", "music_utils", "irish.abc")


def _download_dataset(dest: str) -> None:
    """优先 requests,失败回退到 urllib。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    last_err = None
    for url in _DATA_URLS:
        try:
            try:
                import requests
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                with open(dest, "wb") as f:
                    f.write(r.content)
            except ImportError:
                from urllib.request import urlretrieve
                urlretrieve(url, dest)
            if os.path.getsize(dest) > 1024:    # 至少 1KB 才算成功
                return
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(
        f"无法从任何镜像下载 Irish ABC 数据集。最后一个错误: {last_err}\n"
        f"你可以手动下载 {_DATA_URLS[0]} 并放到 {dest}"
    )


def _parse_abc_dataset(text: str) -> List[str]:
    """
    把 irish.abc 这种"多首歌拼接成一个文件"的格式拆成单首歌列表。
    每首歌都以 X: 开头。
    """
    # 用 X: 作为分隔(保留 X: 在每首歌开头)
    parts = re.split(r"(?=^X:\s*\d+)", text, flags=re.MULTILINE)
    songs = []
    for p in parts:
        p = p.strip()
        if p.startswith("X:") and "K:" in p:    # 至少要有 X: 和 K: 才算合法
            songs.append(p)
    return songs


def load_training_data(cache_path: str = _DATA_CACHE) -> List[str]:
    """
    下载并加载 Irish ABC 数据集,返回字符串列表,每个元素是一首歌。
    第一次运行会下载并缓存到 ~/.cache/music_utils/irish.abc。
    """
    if not os.path.exists(cache_path):
        print(f"Downloading Irish ABC dataset to {cache_path} ...")
        _download_dataset(cache_path)
        print("Download complete.")

    with open(cache_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    songs = _parse_abc_dataset(text)
    if not songs:
        raise RuntimeError(
            f"从 {cache_path} 解析出 0 首歌,文件可能损坏。删除缓存重试。"
        )
    return songs


# ============================================================
# 从生成文本中提取完整曲子
# ============================================================
def extract_song_snippet(text: str) -> List[str]:
    """
    从模型生成的长文本里,切出所有完整的 ABC 曲子。
    判定标准:必须有 X: 开头、K: 字段、至少一条小节线 |。
    """
    parts = re.split(r"(?=^X:\s*\d+)", text, flags=re.MULTILINE)
    out = []
    for p in parts:
        p = p.strip()
        if p.startswith("X:") and "K:" in p and "|" in p:
            # 截到下一个空行(很多 ABC 用空行分曲)
            chunks = re.split(r"\n\s*\n", p, maxsplit=1)
            out.append(chunks[0].strip())
    return out


# ============================================================
# ABC → 音频
# ============================================================
def _which(cmd: str) -> Optional[str]:
    return shutil.which(cmd)


def abc_to_wav(abc_text: str, out_wav: str) -> bool:
    """
    用 abc2midi + timidity 把 ABC 文本转 WAV。
    需要系统装了这两个工具:apt-get install abcmidi timidity
    返回是否成功。
    """
    if not _which("abc2midi"):
        print("⚠️  abc2midi 未安装,跳过音频转换。"
              "Ubuntu/Debian: sudo apt-get install abcmidi timidity")
        return False
    if not _which("timidity"):
        print("⚠️  timidity 未安装,跳过音频转换。"
              "Ubuntu/Debian: sudo apt-get install timidity")
        return False

    with tempfile.TemporaryDirectory() as tmp:
        abc_path = os.path.join(tmp, "song.abc")
        mid_path = os.path.join(tmp, "song.mid")
        with open(abc_path, "w") as f:
            f.write(abc_text)

        r = subprocess.run(
            ["abc2midi", abc_path, "-o", mid_path],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or not os.path.exists(mid_path):
            print(f"abc2midi 失败: {r.stderr[:300]}")
            return False

        r = subprocess.run(
            ["timidity", mid_path, "-Ow", "-o", out_wav],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or not os.path.exists(out_wav):
            print(f"timidity 失败: {r.stderr[:300]}")
            return False

    return True


def play_song(abc_text: str):
    """
    把一首 ABC 歌转成可在 Jupyter 中播放的 IPython.display.Audio 对象。
    若工具链缺失或转换失败,返回 None。
    """
    try:
        from IPython.display import Audio
    except ImportError:
        print("非 IPython 环境,无法返回播放器。")
        return None

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    try:
        ok = abc_to_wav(abc_text, wav_path)
        if not ok:
            return None
        return Audio(filename=wav_path, autoplay=False)
    finally:
        # 注意:不要立刻删除 wav,因为 Audio 可能还要读它
        # 由 OS 临时文件机制最终清理
        pass


# ============================================================
# 周期性绘图器
# ============================================================
class PeriodicPlotter:
    """
    每隔 sec 秒重画一次 loss 曲线。用法:
        plotter = PeriodicPlotter(sec=2, xlabel='Iter', ylabel='Loss')
        for i in range(N):
            ...
            history.append(loss)
            plotter.plot(history)
    """

    def __init__(self, sec: float = 2.0, xlabel: str = "Iterations",
                 ylabel: str = "Loss", scale: Optional[str] = None):
        self.sec = sec
        self.xlabel = xlabel
        self.ylabel = ylabel
        self.scale = scale
        self.tic = time.time()

    def plot(self, data):
        if time.time() - self.tic < self.sec:
            return
        try:
            import matplotlib.pyplot as plt
            from IPython import display as ipythondisplay
        except ImportError:
            return
        plt.figure(figsize=(8, 3))
        plt.plot(data)
        plt.xlabel(self.xlabel)
        plt.ylabel(self.ylabel)
        if self.scale == "semilogy":
            plt.yscale("log")
        plt.grid(True, alpha=0.3)
        ipythondisplay.clear_output(wait=True)
        ipythondisplay.display(plt.gcf())
        plt.close()
        self.tic = time.time()


# ============================================================
# 让外部代码用 mdl.lab1.xxx / mdl.util.xxx 的接口
# ============================================================
class _Lab1:
    load_training_data = staticmethod(load_training_data)
    play_song = staticmethod(play_song)
    extract_song_snippet = staticmethod(extract_song_snippet)


class _Util:
    PeriodicPlotter = PeriodicPlotter


lab1 = _Lab1()
util = _Util()