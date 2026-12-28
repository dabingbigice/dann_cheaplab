# -*- coding: utf-8 -*-
"""电影感短剧开场生成器 v4（精确 3 秒刷刷刷全片快剪 → 抛出英文问题 → 正片）。

严格对应用户最新要求：
1. 前 3 秒「刷刷刷」展示整部短片的画面：0.000~3.000s 共 72 帧，从本课正片每一个镜头的片段里取材，
   24 张代表剧照 × 3 帧（0.125s/张，8 张/秒）跨镜跳切刷完全片；统一缓慢微推镜 + 剧照亮度对齐，
   干净直切、无白闪、无黑帧、无叠化重影、不闪眼；底部固定一句英文短句钩子（静音也能看懂）。
2. 3.0 秒整干净直切到纯英文课文问题卡：文字首帧即清晰呈现（不做文字叠化糊字），
   edge-tts 英式男声（en-GB-RyanNeural）在 0.20s 后开始朗读问题，问题卡时长贴合朗读时长。
3. 音轨全程连续无空洞：120BPM 低频脉冲鼓点 + 左右交替轻盈气声「刷刷」+ 温暖持续 Pad 从第 0.03s 铺满 0~3s，
   上升音推到 3.0s 落点重拍，问题卡低频氛围持续托底并在人声处闪避，尾端留给混音引擎做无缝声桥。

纯本地渲染，无版权音效依赖；edge-tts 强制直连并带本地磁盘缓存与离线兜底。
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import math
import os
import random
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FPS = 24
SR = 44100
W, H = 1280, 720
SW, SH = 1600, 900

FONT_EN_BOLD = r"C:\Windows\Fonts\arialbd.ttf"
FONT_IMPACT = r"C:\Windows\Fonts\impact.ttf"
TTS_VOICE = "en-GB-RyanNeural"

CACHE_DIR_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state", "native_work", "trailer_cache")


def _font(path, size):
    for p in (path, FONT_EN_BOLD, r"C:\Windows\Fonts\arial.ttf"):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


def _text_size(d, text, f):
    b = d.textbbox((0, 0), text, font=f)
    return b[2] - b[0], b[3] - b[1]


def _wrap_lines(d, text, font_path, max_size, min_size, max_w, max_lines=3):
    text = " ".join((text or "").strip().split())
    if not text:
        return [], _font(font_path, max_size)
    for size in range(max_size, min_size - 1, -2):
        f = _font(font_path, size)
        if _text_size(d, text, f)[0] <= max_w:
            return [text], f
        words = text.split()
        best = None
        for n_lines in range(2, max_lines + 1):
            if len(words) < n_lines:
                continue
            best_split = None
            if n_lines == 2:
                for i in range(1, len(words)):
                    ls = [" ".join(words[:i]), " ".join(words[i:])]
                    ws = [_text_size(d, s, f)[0] for s in ls]
                    score = max(ws) + 0.25 * abs(ws[0] - ws[1])
                    if best_split is None or score < best_split[0]:
                        best_split = (score, ls, max(ws))
            else:
                for i in range(1, len(words) - 1):
                    for j in range(i + 1, len(words)):
                        ls = [" ".join(words[:i]), " ".join(words[i:j]), " ".join(words[j:])]
                        ws = [_text_size(d, s, f)[0] for s in ls]
                        score = max(ws) + 0.25 * (max(ws) - min(ws))
                        if best_split is None or score < best_split[0]:
                            best_split = (score, ls, max(ws))
            if best_split and best_split[2] <= max_w:
                return best_split[1], f
            if best_split and (best is None or best_split[0] < best[0]):
                best = best_split
        if best and size <= min_size + 4:
            return best[1], f
    f = _font(font_path, min_size)
    words = text.split()
    mid = max(1, len(words) // 2)
    return [" ".join(words[:mid]), " ".join(words[mid:])], f


# ------------------------------------------------------------------ 剧照抽取与调色

def _vignette_rgba(w, h, strength=0.30):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w / 2.0) / (w / 2.0)
    ny = (yy - h / 2.0) / (h / 2.0)
    r2 = (nx * nx * 0.78 + ny * ny * 0.85)
    dark = np.clip(1.0 - strength * np.clip(r2 - 0.18, 0, 2.0) ** 1.15, 0.35, 1.0)
    alpha = ((1.0 - dark) * 255).astype(np.uint8)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, 3] = alpha
    return Image.fromarray(out, "RGBA")


_VIGNETTE_CACHE = {}


def _grade_still(im, book=1):
    """明亮清透调色：提亮/提对比/提饱和/轻锐化、极轻暗角；返回 1600x900 RGB。"""
    im = im.convert("RGB").resize((SW, SH), Image.LANCZOS)
    im = im.filter(ImageFilter.UnsharpMask(radius=1.5, percent=70, threshold=2))
    im = ImageEnhance.Contrast(im).enhance(1.10)
    im = ImageEnhance.Color(im).enhance(1.18 if int(book) == 1 else 1.20)
    im = ImageEnhance.Brightness(im).enhance(1.20)
    key = (SW, SH)
    if key not in _VIGNETTE_CACHE:
        _VIGNETTE_CACHE[key] = _vignette_rgba(SW, SH, 0.08)
    im_rgba = im.convert("RGBA")
    im_rgba.alpha_composite(_VIGNETTE_CACHE[key])
    return im_rgba.convert("RGB")


def _thumb_sig(im):
    g = im.convert("L").resize((24, 14), Image.BILINEAR)
    return np.asarray(g, dtype=np.float32)


def _probe_dur(path):
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=20, creationflags=NO_WIN,
        )
        return max(0.5, float((pr.stdout or "5").strip() or 5.0))
    except Exception:  # noqa: BLE001
        return 5.04


def _mean_luma(im):
    a = np.asarray(im.convert("L").resize((80, 45), Image.BILINEAR), dtype=np.float32)
    return float(a.mean()) or 100.0


def extract_episode_stills(clips, workdir, book=1):
    """从正片每一个镜头（clip）中抽取代表画面，保证「整个电影的图片」都能进入前 3 秒快剪。

    返回 (stills, owners)：stills 为调色后的 PIL 图列表，owners 为每张图对应的 clip 下标。
    策略：每个非纯空镜优先在动作/说话中段（0.48 附近）抽主代表帧，每个镜头再备 1~2 张候选，
    避免旧版去重把同一房间里的不同人物镜头误删光。
    """
    raw_dir = os.path.join(workdir, "raw_stills_v4")
    os.makedirs(raw_dir, exist_ok=True)
    stills, owners = [], []
    for ci, c in enumerate(clips):
        p = c["path"]
        orig = _probe_dur(p)
        is_br = bool(c.get("is_bridge")) or not (c.get("subs") or [])
        fracs = [0.50, 0.36, 0.66] if not is_br else [0.46]
        got = 0
        for fi, frac in enumerate(fracs):
            t = round(max(0.06, min(max(0.06, orig - 0.12), frac * orig)), 2)
            out_png = os.path.join(raw_dir, "c%02d_f%02d.png" % (ci, fi))
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", "%.2f" % t, "-i", p, "-frames:v", "1",
                "-vf", "scale=%d:%d:force_original_aspect_ratio=increase:flags=lanczos,crop=%d:%d,setsar=1" % (SW, SH, SW, SH),
                out_png,
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True, timeout=60, creationflags=NO_WIN)
                im = Image.open(out_png).convert("RGB")
            except Exception:  # noqa: BLE001
                continue
            st = _grade_still(im, book)
            sg = _thumb_sig(st)
            # 同一镜头内部去掉完全静止的重复帧（跨镜头即使相似也保留，因为属于整部短片不同镜头）
            dup_in_clip = False
            for prev_st, prev_ci in zip(stills[-4:], owners[-4:]):
                if prev_ci == ci and float(np.mean(np.abs(sg - _thumb_sig(prev_st)))) < 1.2:
                    dup_in_clip = True
                    break
            if dup_in_clip:
                continue
            stills.append(st)
            owners.append(ci)
            got += 1
            if is_br and got >= 1:
                break
    return stills, owners


# ------------------------------------------------------------------ 文字层绘制

def _render_montage_caption(text, book=1):
    """前 3 秒蒙太奇底部固定短句钩子（不闪字，全 3 秒清晰可读）。"""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    txt = (text or "").strip()
    if not txt:
        return im
    lines, f = _wrap_lines(d, txt, FONT_EN_BOLD, 52, 32, W - 200, max_lines=1)
    ln = lines[0]
    w_, h_ = _text_size(d, ln, f)
    y = int(H * 0.80)
    # 柔和底部暗条提升亮场景可读性（很轻，不影响画面通透）
    sd = ImageDraw.Draw(im)
    for yy in range(max(0, y - 28), H):
        a = int(52 * min(1.0, (yy - (y - 28)) / max(1.0, (H - y + 28))))
        sd.line([(0, yy), (W, yy)], fill=(0, 0, 0, a))
    d.text(((W - w_) // 2, y), ln, font=f, fill=(255, 255, 255, 255), stroke_width=4, stroke_fill=(0, 0, 0, 235))
    return im


def _question_overlay(question, lesson_label="", book=1):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    accent_col = (236, 186, 92, 255) if int(book) == 1 else (214, 150, 255, 255)
    cx = W // 2
    bar_y = int(H * 0.27)
    d.rounded_rectangle([cx - 52, bar_y, cx + 52, bar_y + 6], radius=3, fill=accent_col)
    qy = int(H * 0.35)
    lines, f = _wrap_lines(d, question, FONT_EN_BOLD, 64, 36, W - 170, max_lines=3)
    lh = int(f.size * 1.32)
    total_h = len(lines) * lh
    y0 = qy + (int(H * 0.32) - total_h) // 2
    # 柔和文字光晕提高亮底可读性
    gl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(gl)
    for i, ln in enumerate(lines):
        w_, _ = _text_size(gd, ln, f)
        gd.text(((W - w_) // 2, y0 + i * lh), ln, font=f, fill=(0, 0, 0, 150))
    im.alpha_composite(gl.filter(ImageFilter.GaussianBlur(10)))
    d = ImageDraw.Draw(im)
    for i, ln in enumerate(lines):
        w_, _ = _text_size(d, ln, f)
        d.text(((W - w_) // 2, y0 + i * lh), ln, font=f, fill=(255, 255, 255, 255),
               stroke_width=3, stroke_fill=(0, 0, 0, 225))
    end_y = y0 + total_h + 28
    d.rounded_rectangle([cx - 52, end_y, cx + 52, end_y + 5], radius=3, fill=accent_col)
    return im


# ------------------------------------------------------------------ 电影音效合成（numpy）

class _SoundFX:
    def __init__(self):
        self.rng = np.random.default_rng(20261224)
        t = np.arange(int(SR * 2.0)) / SR
        env = np.exp(-t * (6.91 / 1.35))
        irL = self.rng.standard_normal(len(t)).astype(np.float32) * env.astype(np.float32)
        irR = self.rng.standard_normal(len(t)).astype(np.float32) * env.astype(np.float32)
        kern = np.ones(14, dtype=np.float32) / 14.0
        self.irL = np.convolve(irL, kern, mode="same").astype(np.float32)
        self.irR = np.convolve(irR, kern, mode="same").astype(np.float32)
        self.irL /= (np.sqrt(np.sum(self.irL ** 2)) + 1e-6)
        self.irR /= (np.sqrt(np.sum(self.irR ** 2)) + 1e-6)

    def _add(self, mixL, mixR, sig, t0, gain=1.0, pan=0.0, reverb=0.0):
        if sig.ndim == 2:
            st = sig
        else:
            ang = (max(-1.0, min(1.0, pan)) + 1.0) * math.pi / 4.0
            st = np.stack([sig * math.cos(ang), sig * math.sin(ang)], axis=1)
        if reverb > 0:
            n_fft = 1 << int(math.ceil(math.log2(len(st) + len(self.irL) + 1)))
            rl = np.fft.irfft(np.fft.rfft(st[:, 0], n_fft) * np.fft.rfft(self.irL, n_fft), n_fft)[:len(st)]
            rr = np.fft.irfft(np.fft.rfft(st[:, 1], n_fft) * np.fft.rfft(self.irR, n_fft), n_fft)[:len(st)]
            st = st + reverb * np.stack([rl, rr], axis=1) * 2.2
        i0 = int(round(t0 * SR))
        i1 = min(len(mixL), max(0, i0) + len(st))
        s0 = max(0, -i0)
        dst0 = max(0, i0)
        if i1 <= dst0:
            return
        mixL[dst0:i1] += st[s0:s0 + (i1 - dst0), 0] * gain
        mixR[dst0:i1] += st[s0:s0 + (i1 - dst0), 1] * gain

    def braam(self, dur=2.2, f0=36.71):
        t = np.arange(int(dur * SR), dtype=np.float32) / SR
        sig = np.zeros_like(t)
        phases = self.rng.uniform(0, 6.28, 22)
        for k in range(1, 23):
            if k * f0 > 900:
                break
            amp = (1.0 / (k ** 0.82)) * (1.25 if k % 2 == 1 else 0.7)
            detune = 1.0 + (0.0018 if k % 2 else -0.0015)
            sig += amp * np.sin(2 * np.pi * f0 * k * detune * t + phases[k - 1])
        sig += 0.45 * np.sin(2 * np.pi * f0 * 1.5 * t)
        sig = np.tanh(sig * 1.25)
        env = np.minimum(1.0, t / 0.035) * np.exp(-t * 2.0)
        return (sig * env).astype(np.float32)

    def kick(self):
        n = int(0.24 * SR)
        t = np.arange(n, dtype=np.float32) / SR
        freq = 44.0 + 56.0 * np.exp(-t * 36.0)
        ph = 2 * np.pi * np.cumsum(freq) / SR
        env = np.minimum(1.0, t / 0.004) * np.exp(-t * 17.0)
        return (np.sin(ph) * env).astype(np.float32)

    def whoosh(self, dur=0.09, center_hz=1500.0):
        n = max(64, int(dur * SR))
        t = np.arange(n, dtype=np.float32) / SR
        noise = self.rng.standard_normal(n).astype(np.float32)
        freqs = np.fft.rfftfreq(n, 1.0 / SR)
        mask = np.exp(-0.5 * ((freqs - center_hz) / (center_hz * 0.6 + 120.0)) ** 2) + 0.2 * np.exp(-0.5 * ((freqs - 3800) / 1800.0) ** 2)
        sig = np.fft.irfft(np.fft.rfft(noise) * mask, n=n)
        sig /= (np.max(np.abs(sig)) + 1e-6)
        env = np.sin(np.pi * t / max(dur, 1e-4)) ** 1.6
        return (sig * env).astype(np.float32)

    def riser(self, dur, f0=90.0, f1=720.0):
        n = int(dur * SR)
        t = np.arange(n, dtype=np.float32) / SR
        frac = t / max(dur, 1e-4)
        freq = f0 * ((f1 / f0) ** frac)
        ph = 2 * np.pi * np.cumsum(freq) / SR
        tone = sum(np.sin(k * ph) / k for k in range(1, 5))
        noise = self.rng.standard_normal(n).astype(np.float32)
        mf = np.fft.rfftfreq(n, 1.0 / SR)
        mask = (mf / (mf + 600.0)) * np.exp(-mf / 6500.0)
        air = np.fft.irfft(np.fft.rfft(noise) * mask, n=n)
        air /= (np.max(np.abs(air)) + 1e-6)
        # 推到末端但保留 12ms 收边防爆音，全程能量持续上升无中途空洞
        env = (0.18 + 0.82 * (frac ** 1.8)) * np.minimum(1.0, (1.0 - frac) * 85.0)
        return ((tone * 0.42 + air * 1.0) * env).astype(np.float32)


# ------------------------------------------------------------------ edge-tts 问题配音

def _tts_question_mp3(text, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    clean_text = " ".join((text or "").strip().split())
    clean_text = clean_text.replace("Rober's", "Robert's")
    key = hashlib.sha1(("%s|%s|%s|%s" % (clean_text, TTS_VOICE, "-10%", "-6Hz")).encode("utf-8")).hexdigest()[:16]
    mp3 = os.path.join(cache_dir, "q_%s.mp3" % key)
    if os.path.isfile(mp3) and os.path.getsize(mp3) > 2000:
        return mp3
    try:
        import edge_tts  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return None

    async def _gen():
        comm = edge_tts.Communicate(clean_text, voice=TTS_VOICE, rate="-10%", pitch="-6Hz", proxy=None)
        tmp = mp3 + ".tmp.mp3"
        await asyncio.wait_for(comm.save(tmp), timeout=40)
        os.replace(tmp, mp3)

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(_gen())
    except Exception:  # noqa: BLE001
        try:
            old_px = {k: os.environ.pop(k, None) for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")}
            loop2 = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop2)
                loop2.run_until_complete(_gen())
            finally:
                loop2.close()
                for k, v in old_px.items():
                    if v is not None:
                        os.environ[k] = v
        except Exception:  # noqa: BLE001
            return None
    finally:
        try:
            loop.close()
        except Exception:  # noqa: BLE001
            pass
    return mp3 if os.path.isfile(mp3) and os.path.getsize(mp3) > 2000 else None


def _mp3_to_pcm(mp3_path):
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", mp3_path, "-f", "s16le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True, timeout=60, creationflags=NO_WIN,
    )
    if p.returncode != 0 or not p.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


# ------------------------------------------------------------------ 主入口：构建 3 秒快剪 + 提问开场

def _make_photo_card(st):
    """把一张剧照做成带白边、圆角、柔和投影的实体照片卡 RGBA（拍立得质感，不透明无叠影）。"""
    cw, ch = 700, 394
    pad_side, pad_bot = 10, 18
    card_w, card_h = cw + pad_side * 2, ch + pad_side * 2 + pad_bot
    mask = Image.new("L", (card_w, card_h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, card_w - 1, card_h - 1], radius=14, fill=255)
    body = Image.new("RGBA", (card_w, card_h), (254, 252, 248, 255))
    photo = st.convert("RGB").resize((cw, ch), Image.LANCZOS).convert("RGBA")
    pmask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(pmask).rounded_rectangle([0, 0, cw - 1, ch - 1], radius=6, fill=255)
    body.paste(photo, (pad_side, pad_side), pmask)
    base = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    base.paste(body, (0, 0), mask)
    sh = Image.new("RGBA", (card_w + 100, card_h + 100), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([50, 62, 50 + card_w, 62 + card_h], radius=16, fill=(0, 0, 0, 120))
    sh = sh.filter(ImageFilter.GaussianBlur(11))
    sh.alpha_composite(base, (50, 44))
    return sh


def _hook_pill(text):
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    txt = (text or "").strip()
    if not txt:
        return im
    fnt = _font(FONT_EN_BOLD, 38)
    tw = _text_size(d, txt, fnt)[0]
    if tw > W - 140:
        fnt = _font(FONT_EN_BOLD, 30)
        tw = _text_size(d, txt, fnt)[0]
    px0, px1 = (W - tw) // 2 - 28, (W + tw) // 2 + 28
    py0, py1 = H - 76, H - 22
    d.rounded_rectangle([px0, py0, px1, py1], radius=26, fill=(18, 24, 36, 186))
    d.text(((W - tw) // 2, py0 + 7), txt, font=fnt, fill=(255, 255, 255, 255))
    return im


def build_trailer(clips, question, layout=None, workdir=None, width=1280, height=720, book=1, lesson_no=1, title_en=""):
    """渲染开场 MP4，返回 (trailer_mp4_path, exact_seconds)。

    时间轴严格为：
      [0.000, 3.000)s —— 全屏图片从右往左直接滑过：每张从右边滑入把上一张往左顶出，3 秒刷完全片代表画面（72 帧）；
      [3.000, T_end)  —— 滑完后干净直切纯英文课文问题卡 + 英式提问配音（首帧字即清晰，无叠化糊字、无黑屏）。
    """
    import json as _json

    book = int(book or 1)
    workdir = workdir or tempfile.mkdtemp(prefix="k6_trailer_")
    os.makedirs(workdir, exist_ok=True)
    tts_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state", "native_work", "tts_cache")

    stills, owners = extract_episode_stills(clips, os.path.join(workdir, "stills_src"), book=book)
    if not stills:
        stills = [Image.new("RGB", (SW, SH), (40, 58, 84))]
        owners = [0]

    # 选一句最有钩子的短英文原句，全 3 秒固定胶囊展示
    pool = []
    for c in clips:
        for s in c.get("subs") or []:
            en = " ".join((s.get("en") or "").strip().split()).strip("\"“”")
            if en and en.lower() not in [x.lower() for x in pool]:
                pool.append(en)
    short_sorted = sorted(pool, key=lambda x: (0 if 2 <= len(x.split()) <= 5 else 1, abs(len(x) - 22)))
    hook_line = short_sorted[0] if short_sorted else (title_en or "What happens next?")
    hook_lay = _hook_pill(hook_line)

    # 剧照亮度对齐（相邻滑动的图亮度接近，不闪眼）
    lumas = [_mean_luma(im) for im in stills]
    med_luma = float(np.median(lumas)) if lumas else 130.0
    norm_stills = []
    for im, lv in zip(stills, lumas):
        ratio = float(np.clip(med_luma / max(20.0, lv), 0.92, 1.08))
        norm_stills.append(ImageEnhance.Brightness(im).enhance(ratio) if abs(ratio - 1.0) > 0.01 else im)

    # 12 张全屏图 × 6 帧节奏（0.25s 一张）滑满 3.0 秒；优先保证每个正片镜头入选，再跨片打散顺序
    rng = random.Random(int(lesson_no or 1) * 977 + 41)
    n_cards = 12
    n_frames_montage = int(round(3.0 * FPS))  # 精确 72 帧 = 3.000s
    slot_frames = n_frames_montage // n_cards  # 6 帧/张
    n_clips = max(1, len(clips))
    owner_to_idxs = {}
    for si, ci in enumerate(owners):
        owner_to_idxs.setdefault(ci, []).append(si)

    selected_idxs = []
    clip_order = list(range(n_clips))
    rng.shuffle(clip_order)
    for ci in clip_order:
        if len(selected_idxs) >= n_cards:
            break
        cand = owner_to_idxs.get(ci) or []
        if cand:
            selected_idxs.append(cand[0])
    extra_pool = [i for i in range(len(norm_stills)) if i not in selected_idxs]
    rng.shuffle(extra_pool)
    pi = 0
    while len(selected_idxs) < n_cards:
        pool_ = extra_pool if extra_pool else list(range(len(norm_stills)))
        si = pool_[pi % len(pool_)]
        if not selected_idxs or si != selected_idxs[-1]:
            selected_idxs.append(si)
        pi += 1
    # 跨片跳序但不与第 1 张相同；保留最后一张为视觉干净的收尾帧
    rng.shuffle(selected_idxs)
    if len(selected_idxs) > 1 and selected_idxs[0] == selected_idxs[1]:
        selected_idxs[0], selected_idxs[1] = selected_idxs[1], selected_idxs[0]

    # 预生成 13 张全屏 1280x720 图（最后补第 0 张作末尾衔接备用），纯位移滑屏无半透明叠化
    slide_imgs = [norm_stills[si].resize((W, H), Image.LANCZOS).convert("RGBA") for si in selected_idxs]
    slide_imgs.append(slide_imgs[0].copy())

    montage_jpegs = []
    for f in range(n_frames_montage):
        u = f / float(slot_frames)
        i = min(n_cards - 1, int(math.floor(u)))
        frac = min(1.0, u - i) if i < n_cards - 1 else 1.0
        # 每个槽位前 75% 时间做平滑右→左推滑，后 25% 时间停稳让画面清晰可读
        t_in = min(1.0, frac / 0.75)
        s = t_in * t_in * (3.0 - 2.0 * t_in)

        canvas = Image.new("RGBA", (W, H), (0, 0, 0, 255))
        if i >= n_cards - 1:
            canvas.alpha_composite(slide_imgs[n_cards - 1], (0, 0))
        else:
            dx_old = -int(round(s * W))
            dx_new = W + dx_old
            if dx_old > -W:
                canvas.alpha_composite(slide_imgs[i], (dx_old, 0))
            if dx_new < W:
                canvas.alpha_composite(slide_imgs[i + 1], (dx_new, 0))
        canvas.alpha_composite(hook_lay)

        bio = io.BytesIO()
        canvas.convert("RGB").save(bio, format="JPEG", quality=94, subsampling=0)
        montage_jpegs.append(bio.getvalue())

    # 问题卡：3.000s 干净直切进入，文字从第一帧就 100% 清晰
    q_clean = " ".join((question or "").strip().split()) or "What happens in this lesson?"
    mp3 = _tts_question_mp3(q_clean, tts_cache)
    vo_pcm = _mp3_to_pcm(mp3) if mp3 else np.zeros(0, dtype=np.float32)
    vo_dur = len(vo_pcm) / float(SR) if len(vo_pcm) else 0.0

    q_bg_still = norm_stills[selected_idxs[-1]].copy().filter(ImageFilter.GaussianBlur(10))
    # 问题卡亮度与蒙太奇末段接近（约 125 luma），切过去不黑不闪
    q_bg_still = ImageEnhance.Brightness(q_bg_still).enhance(1.05)
    q_bg_rgba = q_bg_still.convert("RGBA")
    tint_col = (24, 44, 72, 22) if book == 1 else (44, 20, 72, 24)
    q_bg_rgba.alpha_composite(Image.new("RGBA", (SW, SH), tint_col))
    q_bg_big = q_bg_rgba.convert("RGB")
    q_lay = _question_overlay(q_clean, lesson_label="", book=book)

    q_card_total_sec = min(6.5, max(2.6, 0.22 + (vo_dur if vo_dur > 0.3 else 1.8) + 0.42))
    q_hold_frames = int(round(q_card_total_sec * FPS))
    card_t0 = n_frames_montage / float(FPS)  # 精确 3.0
    total_frames = n_frames_montage + q_hold_frames
    total_sec = total_frames / float(FPS)

    def _qcard_frame(f):
        # 背景极轻微推进，文字层固定不动不叠化
        z = 1.0 + 0.028 * (f / max(1, q_hold_frames - 1))
        cw, ch = SW / z, SH / z
        l = (SW - cw) / 2.0
        tp = (SH - ch) / 2.0
        fr = q_bg_big.crop((int(round(l)), int(round(tp)), int(round(l + cw)), int(round(tp + ch)))).resize((W, H), Image.BILINEAR).convert("RGBA")
        fr.alpha_composite(q_lay)
        return fr.convert("RGB")

    # ---------------- 连续音轨（无任何中途空洞） ----------------
    n_samples = int(round(total_sec * SR))
    mixL = np.zeros(n_samples, dtype=np.float32)
    mixR = np.zeros(n_samples, dtype=np.float32)
    sfx = _SoundFX()

    # A. 0~3s：温暖持续 Pad（和弦根音五度铺底不断）+ 120BPM 柔和鼓点 + 每 0.25s 左右交替「刷刷」气声
    m_end = min(n_samples, n_frames_montage * SR // FPS + int(0.08 * SR))
    tm = np.arange(m_end, dtype=np.float32) / SR
    pad_env = np.minimum(1.0, tm / 0.05)  # 第 0.05s 即满电平，第一拍就有声音
    warm = (
        0.50 * np.sin(2 * np.pi * 130.81 * tm)
        + 0.35 * np.sin(2 * np.pi * 196.00 * tm)
        + 0.25 * np.sin(2 * np.pi * 220.00 * tm)
        + 0.20 * np.sin(2 * np.pi * 329.63 * tm)
    ).astype(np.float32) * pad_env
    mixL[:m_end] += warm * 0.042
    mixR[:m_end] += warm * 0.044

    kick = sfx.kick()
    for bt in np.arange(0.0, 3.0, 0.5):
        sfx._add(mixL, mixR, kick, float(bt) + 0.01, gain=0.26, reverb=0.12)
    # 图片从右往左滑动的「唰唰」声：贴合每次横向滑动的起始时刻，声像右→左轻扫
    swish_times = [0.03] + [k * (slot_frames / float(FPS)) for k in range(1, n_cards)]
    for si_sw, st in enumerate(swish_times):
        wsh = sfx.whoosh(dur=0.13, center_hz=1350.0 + (si_sw % 3) * 120.0)
        n_w = len(wsh)
        p_arr = np.linspace(0.38, -0.38, n_w)  # 跟随卡片从右上方滑向左下方
        ang = (np.clip(p_arr, -1, 1) + 1.0) * math.pi / 4.0
        st_sig = np.stack([wsh * np.cos(ang), wsh * np.sin(ang)], axis=1)
        i0 = int(round(st * SR))
        i1 = min(n_samples, i0 + n_w)
        if i1 > i0:
            mixL[i0:i1] += st_sig[:i1 - i0, 0] * 0.065
            mixR[i0:i1] += st_sig[:i1 - i0, 1] * 0.065

    # 1.1s → 3.0s 上升张力推到问题卡落点（不在中段掉能量）
    riser_t0 = 1.1
    sfx._add(mixL, mixR, sfx.riser(max(0.5, 3.0 - riser_t0), f0=100.0, f1=640.0), riser_t0, gain=0.11)

    # B. 3.0s 问题卡落点：暖铜管低鸣（柔和）+ 持续低频/和弦底音直到末尾，TTS 期间自动闪避
    sfx._add(mixL, mixR, sfx.braam(dur=2.8, f0=43.65), card_t0 - 0.01, gain=0.22, reverb=0.25)
    q_start_s = int(round(card_t0 * SR))
    n_q = max(1, n_samples - q_start_s)
    tq = np.arange(n_q, dtype=np.float32) / SR
    drone = (
        0.50 * np.sin(2 * np.pi * 65.41 * tq)
        + 0.30 * np.sin(2 * np.pi * 98.00 * tq)
        + 0.22 * np.sin(2 * np.pi * 164.81 * tq)
    ).astype(np.float32) * 0.048
    # 从 2.9s 就淡入 drone，与 3s 的 riser 重叠交棒，保证交界无能量凹陷；尾端 0.28s 收到 0.15 不断崖（混音器再接声桥）
    drone_in = int(0.10 * SR)
    drone[:drone_in] *= np.linspace(0.0, 1.0, drone_in)
    tail_n = min(drone_in, int(0.28 * SR))
    drone[-tail_n:] *= np.linspace(1.0, 0.20, tail_n)
    mixL[q_start_s:] += drone
    mixR[q_start_s:] += drone

    vo_t0 = card_t0 + 0.20
    if len(vo_pcm):
        rms_vo = float(np.sqrt(np.mean(vo_pcm ** 2))) or 0.05
        peak_vo = float(np.max(np.abs(vo_pcm))) or 0.5
        vg = min(0.135 / rms_vo, 0.90 / peak_vo)
        vo = vo_pcm * vg
        sfx._add(mixL, mixR, vo, vo_t0, gain=1.0, reverb=0.06)
        # TTS 前后包络压低底音，听完清楚
        duck_a = max(q_start_s, int(round((vo_t0 - 0.10) * SR)))
        duck_b = min(n_samples, int(round((vo_t0 + vo_dur + 0.20) * SR)))
        if duck_b > duck_a:
            rn = min(int(0.10 * SR), (duck_b - duck_a) // 2)
            gc = np.full(duck_b - duck_a, 0.42, dtype=np.float32)
            if rn > 2:
                gc[:rn] = np.linspace(1.0, 0.42, rn)
                gc[-rn:] = np.linspace(0.42, 1.0, rn)
            mixL[duck_a:duck_b] *= gc
            mixR[duck_a:duck_b] *= gc

    # 总线软饱和与峰值保护，首端 20ms 防爆音（绝不搞 0.45s 空白淡入）
    mixL = np.tanh(mixL * 1.05)
    mixR = np.tanh(mixR * 1.05)
    peak = max(float(np.max(np.abs(mixL))), float(np.max(np.abs(mixR))), 1e-4)
    mg = 0.88 / peak
    mixL *= mg
    mixR *= mg
    fi_n = min(n_samples // 8, int(0.02 * SR))
    mixL[:fi_n] *= np.linspace(0, 1, fi_n)
    mixR[:fi_n] *= np.linspace(0, 1, fi_n)

    wav_path = os.path.join(workdir, "trailer_sound.wav")
    pcm = np.empty((n_samples, 2), dtype=np.int16)
    pcm[:, 0] = np.clip(mixL * 32767.0, -32768, 32767).astype(np.int16)
    pcm[:, 1] = np.clip(mixR * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    out_mp4 = os.path.join(workdir, "trailer_intro.mp4")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-profile:v", "high", "-level:v", "4.0", "-r", str(FPS), "-video_track_timescale", "24000",
        "-c:a", "aac", "-b:a", "192k", "-ar", str(SR), "-ac", "2",
        "-t", f"{total_sec:.4f}", "-movflags", "+faststart", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WIN)
    try:
        for jpg_b in montage_jpegs:
            fr = Image.open(io.BytesIO(jpg_b)).convert("RGB")
            proc.stdin.write(np.asarray(fr, dtype=np.uint8).tobytes())
        for f in range(q_hold_frames):
            fr = _qcard_frame(f)
            proc.stdin.write(np.asarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
        err_b = proc.stderr.read()
        proc.wait(timeout=300)
    except Exception:
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        raise
    if proc.returncode != 0 or not os.path.isfile(out_mp4) or os.path.getsize(out_mp4) < 20000:
        raise RuntimeError("开场视频编码失败：" + (err_b or b"").decode("utf-8", "replace")[-400:])

    try:
        meta = {
            "version": "hook3s_rtl_swipe_v6_20261224", "montage_sec": 3.0, "montage_frames": n_frames_montage,
            "card_t0": card_t0, "vo_t0": vo_t0, "vo_dur": round(vo_dur, 3),
            "total_frames": total_frames, "total_sec": round(total_sec, 4), "hook_line": hook_line, "question": q_clean,
            "used_stills": len(selected_idxs), "source_clips": len(clips),
        }
        with open(os.path.join(workdir, "trailer_meta.json"), "w", encoding="utf-8") as _f:
            _json.dump(meta, _f, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass
    return out_mp4, round(total_frames / float(FPS), 4)
