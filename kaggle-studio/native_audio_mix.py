# -*- coding: utf-8 -*-
"""原生音画短片的「连续音轨」混合引擎（纯 numpy 采样级混音 + 人声活动检测）。

解决多段独立生成的音画模型片段拼接后的「音频不连续」根因：
1. 每个模型片段只在部分时间说话，其余 1~3 秒底噪接近数字静音（-60dB），句子之间像突然没声；
2. 模型每镜各自生成不同的背景配乐/环境声，一切镜音乐就换一首或断掉；
3. 旧版按整段 4 秒 RMS 归一化音量（含大量空白），安静镜底噪被放大数倍、有声镜被峰值限制压住，镜间响度悬殊；
4. 每段首尾 12ms/25ms 淡出到 0 再硬切，接缝处全是小断崖与爆音边沿。

本模块做法（不改动任何人声的时间位置，唇形同步 100% 保留）：
- 人声活动检测（VAD）找到真实说话区间，按「说话时的 RMS」统一增益，绝不放大静音底噪；
- 非说话区间用平滑余弦包络把单镜自带随机配乐压低约 15dB（只保留淡淡现场质感），避免 syllable 被切；
- 全片铺设一条从不间断的柔和房间底噪 + 一条极轻暖色持续底乐（说话自动闪避 ~9dB，句间抬起），彻底消除死寂坑；
- 预告片尾音向正片前 0.6 秒做 L-cut 声桥延伸，接缝零断崖；最后只做一次 AAC 编码，不做分段重复音频转码。
"""
from __future__ import annotations

import math
import subprocess
import wave

import numpy as np

NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SR = 44100
FPS = 24


# ------------------------------------------------------------------ 基础解码与测量

def decode_stereo(path, sr=SR):
    """用 ffmpeg 解码音轨为 float32 立体声 (N, 2)。无音轨或失败返回空数组。"""
    p = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
         "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True, timeout=120, creationflags=NO_WIN,
    )
    raw = p.stdout or b""
    if len(raw) < 16:
        return np.zeros((0, 2), dtype=np.float32)
    arr = np.frombuffer(raw[: len(raw) // 8 * 8], dtype=np.float32).reshape(-1, 2).copy()
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def video_nb_frames(path, fallback_sec=None):
    import json as _json
    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=nb_frames,duration", "-of", "json", path],
        capture_output=True, text=True, timeout=30, creationflags=NO_WIN,
    )
    nb = 0
    dur = 0.0
    try:
        st = (_json.loads(pr.stdout or "{}").get("streams") or [{}])[0]
        nb = int(st.get("nb_frames") or 0)
        dur = float(st.get("duration") or 0.0)
    except Exception:  # noqa: BLE001
        nb, dur = 0, 0.0
    if nb <= 0:
        d = dur or float(fallback_sec or 4.04)
        nb = int(round(d * FPS))
    return max(1, int(nb))


def _bandpass_voice(mono, sr=SR, f_lo=300.0, f_hi=3400.0):
    n = len(mono)
    if n < 256:
        return mono
    spec = np.fft.rfft(mono)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = np.zeros_like(freqs)
    mask[(freqs >= f_lo) & (freqs <= f_hi)] = 1.0
    # 柔和过渡沿，避免硬截频振铃
    lo_edge = (freqs >= f_lo * 0.7) & (freqs < f_lo)
    hi_edge = (freqs > f_hi) & (freqs <= f_hi * 1.15)
    mask[lo_edge] = (freqs[lo_edge] - f_lo * 0.7) / (f_lo * 0.3)
    mask[hi_edge] = 1.0 - (freqs[hi_edge] - f_hi) / (f_hi * 0.15)
    return np.fft.irfft(spec * mask, n=n).astype(np.float32)


def _frame_rms(mono, win=1764, hop=882):
    """40ms 窗、20ms 步进的 RMS（向量化 stride tricks，快速且无大内存拷贝）。"""
    n = len(mono)
    if n < win:
        return np.zeros(0, dtype=np.float32)
    shape = ((n - win) // hop + 1, win)
    strides = (mono.strides[0] * hop, mono.strides[0])
    seg = np.lib.stride_tricks.as_strided(mono, shape=shape, strides=strides)
    return np.sqrt(np.mean(seg * seg, axis=1) + 1e-12)


def _merge_intervals(ivs, max_gap=0.0):
    out = []
    for s, e in sorted(ivs):
        if out and s <= out[-1][1] + max_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def analyze_speech(path, is_bridge=False):
    """分析片段人声区间。

    返回 dict:
      dur: 音频秒数
      core: [(s,e)] 收紧后的核心人声区间（用于字幕时间与闪避）
      spans: [(s,e)] 外扩保护后的说话区间（左右各留呼吸/余韵，用于原声增益曲线）
      active_rms: 核心人声区 RMS（用于响度归一）
      peak: 核心人声区峰值
      sr: SR
    """
    pcm = decode_stereo(path, SR)
    dur = len(pcm) / float(SR)
    if len(pcm) == 0:
        return {"dur": dur, "core": [], "spans": [], "active_rms": 0.05, "peak": 0.5, "sr": SR}
    mono = pcm.mean(axis=1)
    vb = _bandpass_voice(mono)
    rms = _frame_rms(vb)
    peak = float(np.max(np.abs(mono))) if len(mono) else 0.0
    if is_bridge or len(rms) < 5 or peak < 1e-4:
        return {"dur": dur, "core": [], "spans": [], "active_rms": max(0.02, float(np.mean(rms)) if len(rms) else 0.02), "peak": max(peak, 0.1), "sr": SR}

    p90 = float(np.percentile(rms, 90))
    thr = max(0.0024, min(p90 * 0.20, 0.018))
    raw = []
    for i, v in enumerate(rms):
        if v >= thr:
            s = i * 0.02
            e = min(dur, s + 0.042)
            raw.append((s, e))
    core = _merge_intervals(raw, max_gap=0.20)
    # 去掉脚步声/杯子轻响等碎响（<0.15s），真实单词/短句（Yes? / Pardon?）均 >=0.3s
    core = [(s, e) for (s, e) in core if (e - s) >= 0.15]
    if not core and p90 > 0.0025:
        cut = float(np.percentile(rms, 85))
        raw2 = [(i * 0.02, min(dur, i * 0.02 + 0.042)) for i, v in enumerate(rms) if v >= cut]
        core = _merge_intervals(raw2, max_gap=0.25)
        core = [(s, e) for (s, e) in core if (e - s) >= 0.12]

    # 只取核心区间内的高能音节帧算人声 RMS（不被区间内的停顿或低噪稀释，保证各镜说话一样响）
    hi_frames = [float(v) for i, v in enumerate(rms) if v >= thr and any(s - 0.02 <= i * 0.02 <= e for (s, e) in core)]
    if hi_frames:
        hi_cut = float(np.percentile(hi_frames, 35))
        strong = [v for v in hi_frames if v >= hi_cut]
        act_rms = float(np.sqrt(np.mean(np.square(strong)))) or float(np.mean(hi_frames))
    else:
        act_rms = float(np.sqrt(np.mean(vb ** 2))) or 0.01
    # 说话段峰值取原信号在核心人声区的真实峰值
    mask = np.zeros(len(mono), dtype=bool)
    for s, e in core:
        mask[int(s * SR): int(e * SR)] = True
    act_peak = float(np.max(np.abs(mono[mask]))) if np.any(mask) else peak
    act_peak = max(0.02, act_peak)

    spans = _merge_intervals([(max(0.0, s - 0.15), min(dur, e + 0.28)) for (s, e) in core], max_gap=0.05)
    return {
        "dur": dur, "core": [(round(s, 3), round(e, 3)) for (s, e) in core],
        "spans": [(round(s, 3), round(e, 3)) for (s, e) in spans],
        "active_rms": max(0.004, act_rms), "peak": max(0.02, act_peak), "sr": SR,
    }


# ------------------------------------------------------------------ 平滑曲线工具

def _smoothstep01(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gauss_smooth(curve, sigma_steps):
    if sigma_steps <= 0.5:
        return curve
    r = int(math.ceil(sigma_steps * 3.0))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma_steps) ** 2)
    k /= np.sum(k)
    pad = np.pad(curve, (r, r), mode="edge")
    return np.convolve(pad, k, mode="valid").astype(np.float32)


def _voice_and_env_curve(n_samples, info, target_speech_rms=0.095, bg_keep=0.13):
    """生成片段原声的逐样本增益曲线与全局人声包络（5ms 控制点插值）。"""
    dur = n_samples / float(SR)
    step = 0.005
    n_c = int(math.ceil(dur / step)) + 2
    t = np.arange(n_c, dtype=np.float32) * step
    g_in = float(np.clip(target_speech_rms / max(1e-4, info["active_rms"]), 0.55, 8.5))
    g_in = min(g_in, 0.82 / max(0.05, info["peak"]))
    g_out = min(g_in, 2.2) * float(bg_keep)

    gain_c = np.full(n_c, g_out, dtype=np.float32)
    duck_c = np.ones(n_c, dtype=np.float32)  # 1.0=纯配乐全量（非人声），0=说话时压低配乐
    # 用外部传入的核心区间写 duck 包络，spans 写原声增益包络
    for s, e in info.get("spans", []):
        gain_c[(t >= s) & (t <= e)] = g_in
    gain_c = _gauss_smooth(gain_c, sigma_steps=10)  # ~0.35s 平滑过渡

    for s, e in info.get("core", []):
        duck_c[(t >= max(0.0, s - 0.08)) & (t <= min(dur, e + 0.20))] = 0.0
    # attack ~0.12s release ~0.35s 的平滑非对称包络
    duck_c = _gauss_smooth(duck_c, sigma_steps=14)
    duck_c = 1.0 - duck_c  # 1=人声进行中（配乐闪避），0=非人声

    idx = np.minimum(n_c - 1, (np.arange(n_samples, dtype=np.float64) / (step * SR)).astype(np.int64))
    return gain_c[idx], duck_c[idx], g_in


# ------------------------------------------------------------------ 全片连续底噪与底乐合成

def make_room_tone(n_samples, seed=12345, place=""):
    """连续柔和的房间底噪/空气声床（循环相关短，无重复感，零跳变）。输出 RMS≈1.0 的立体声。"""
    rng = np.random.default_rng(seed)
    n = n_samples
    out = np.zeros((n, 2), dtype=np.float32)
    pl = (place or "").lower()
    outdoor = any(k in pl for k in ("street", "park", "garden", "river", "bridge", "road", "beach", "wood", "bus stop"))
    f_lo, f_hi = (180.0, 4200.0) if outdoor else (110.0, 5200.0)
    for ch in range(2):
        # 分块 FFT 生成带限 1/f^0.6 噪声（块间交叉淡化避免边界跳变，块长 8s）
        blk = SR * 8
        pos = 0
        prev_tail = np.zeros(0, dtype=np.float32)
        ov = SR // 2
        ch_sig = np.zeros(n + blk, dtype=np.float32)
        rng_local = np.random.default_rng(seed + ch * 997)
        while pos < n:
            m = min(blk, len(ch_sig) - pos)
            white = rng_local.standard_normal(m).astype(np.float32)
            freqs = np.fft.rfftfreq(m, 1.0 / SR)
            spec = np.fft.rfft(white)
            shape = 1.0 / np.power(np.maximum(freqs, 20.0), 0.58)
            shape[(freqs < f_lo) | (freqs > f_hi)] = 0.0
            y = np.fft.irfft(spec * shape, n=m).astype(np.float32)
            y /= (float(np.sqrt(np.mean(y * y))) or 1.0)
            # 叠加极轻慢速起伏（像真实空气流动，不是白噪声嘶声）
            tt = (np.arange(m, dtype=np.float32) / SR) + pos / float(SR)
            lfo = 1.0 + 0.14 * np.sin(2 * np.pi * 0.13 * tt + ch * 1.3) + 0.08 * np.sin(2 * np.pi * 0.31 * tt)
            y = y * lfo.astype(np.float32)
            ch_sig[pos:pos + m] += y
            pos += m - ov
        out[:, ch] = ch_sig[:n]
    out /= (float(np.sqrt(np.mean(out ** 2))) or 1.0)
    return out


def _midi_hz(m):
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def make_warm_pad(n_samples, seed=777, place=""):
    """极轻、温暖、连续交叉融合的钢琴感铺底 Pad（无打击点、无节奏重拍，和弦间 2 秒淡融）。

    输出整体 RMS≈1.0，由外层按闪避曲线控制实际电平。
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float32) / SR
    dur = n_samples / float(SR)
    # 明亮温暖的进行：Fmaj9 -> Cadd9/E? 采用 Cadd9 -> Am7 -> Fmaj9 -> G6（清新正向、适合课文故事）
    chords = [
        [48, 55, 62, 64, 67],  # C3 G3 D4 E4 G4  (Cadd9)
        [45, 52, 55, 60, 64],  # A2 E3 G3 C4 E4  (Am7)
        [41, 48, 57, 60, 64],  # F2 C3 A3 C4 E4  (Fmaj7)
        [43, 50, 55, 59, 64],  # G2 D3 G3 B3 E4  (G6)
    ]
    chord_dur = 5.6
    xf = 1.8
    mix = np.zeros((n_samples, 2), dtype=np.float32)
    n_ch = int(math.ceil(dur / chord_dur)) + 2
    for ci in range(n_ch):
        notes = chords[ci % len(chords)]
        t0 = ci * chord_dur - xf * 0.5
        t1 = t0 + chord_dur + xf
        i0 = max(0, int(t0 * SR))
        i1 = min(n_samples, int(t1 * SR))
        if i1 <= i0:
            continue
        tl = np.arange(i0, i1, dtype=np.float32) / SR - t0
        L = t1 - t0
        # raised cosine 淡入淡出（前后重叠区自然等功率交叠）
        fade = np.minimum(1.0, np.minimum(tl, L - tl) / max(0.2, xf * 0.5))
        fade = np.clip(fade, 0.0, 1.0) ** 1.5
        chord_sig = np.zeros((len(tl), 2), dtype=np.float32)
        for ni, m in enumerate(notes):
            f = _midi_hz(m)
            det = 1.0 + (0.0012 if ni % 2 else -0.0012)
            ph = rng.uniform(0, 6.28)
            tone = (
                np.sin(2 * np.pi * f * tl + ph)
                + 0.5 * np.sin(2 * np.pi * f * det * tl + ph * 0.7)
                + 0.16 * np.sin(2 * np.pi * 2 * f * tl + ph)
                + 0.04 * np.sin(2 * np.pi * 3 * f * tl)
            )
            trem = (0.92 + 0.08 * np.sin(2 * np.pi * (0.11 + 0.02 * ni) * tl + ni)).astype(np.float32)
            tone = tone.astype(np.float32) * trem * fade.astype(np.float32)
            pan = -0.45 + 0.9 * (ni / max(1, len(notes) - 1))
            ang = (pan + 1.0) * math.pi / 4.0
            chord_sig[:, 0] += tone * math.cos(ang)
            chord_sig[:, 1] += tone * math.sin(ang)
        mix[i0:i1] += chord_sig / len(notes)
    rms = float(np.sqrt(np.mean(mix ** 2))) or 1.0
    return (mix / rms).astype(np.float32)


# ------------------------------------------------------------------ 写入 WAV 与主混音入口

def write_wav(path, pcm, sr=SR):
    data = np.clip(pcm, -0.999, 0.999)
    pcm16 = (data * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2 if pcm16.ndim == 2 else 1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def _fit_len(pcm, n):
    out = np.zeros((n, 2), dtype=np.float32)
    m = min(n, len(pcm))
    if m > 0:
        out[:m] = pcm[:m]
    return out


def mix_body_and_trailer(clips, infos, clip_seg_frames, trailer_wav_path, trailer_frames, place="", book=1, lesson_no=1, seed_extra=0):
    """生成整片（含预告片）一条连续的母带 WAV。

    参数：
      clips: 正片片段列表（顺序与 clip_seg_frames 对应）
      infos: 每个正片片段的 analyze_speech 结果（与正片顺序一致）
      clip_seg_frames: 每个正片片段最终保留的视频帧数（精确帧对齐）
      trailer_wav_path: 预告片无损 WAV 路径（若不存在则自动从预告片无声兜底）
      trailer_frames: 预告片视频帧数
      返回: (master_wav_path, body_dur_sec, total_dur_sec, per_clip_sub_windows)
        per_clip_sub_windows: 每个正片片段内部使用的字幕建议窗口列表 [(st,en),...]（按每个 sub 权重/分组）
    """
    n_tr = int(round(trailer_frames * SR / FPS))
    seg_samp_ends = []
    acc_f = 0
    for nf in clip_seg_frames:
        acc_f += int(nf)
        seg_samp_ends.append(int(round(acc_f * SR / FPS)))
    body_samp = seg_samp_ends[-1] if seg_samp_ends else 0
    n_total = n_tr + body_samp
    full = np.zeros((n_total, 2), dtype=np.float32)

    # 1) 预告片原声（保留音效与提问人声，最后 0.32s 不做死寂截断，稍后在接缝与正片交叠）
    tr_pcm = decode_stereo(trailer_wav_path, SR) if trailer_wav_path else np.zeros((0, 2), dtype=np.float32)
    tr_fit = _fit_len(tr_pcm, n_tr)
    # 预告片尾端 0.28s 平缓交给贯穿全片的连续声床，避免预告片停止瞬间产生断崖
    tail_f = min(n_tr, int(0.28 * SR))
    if tail_f > 0:
        tr_fit[-tail_f:] *= np.linspace(1.0, 0.0, tail_f, dtype=np.float32)[:, None]
    full[:n_tr] += tr_fit

    # 2) 正片各镜原声：按人声包络归一增益 + 非人声段压低单镜随机配乐
    body_duck = np.zeros(body_samp, dtype=np.float32)  # 1=正在说话，0=非人声
    sub_windows_all = []
    prev_samp = 0
    for i, info in enumerate(infos):
        ns = seg_samp_ends[i] - prev_samp
        prev_samp = seg_samp_ends[i]
        src = _fit_len(decode_stereo(clips[i]["path"], SR), ns)
        gain, duck, _ = _voice_and_env_curve(ns, info, target_speech_rms=0.095, bg_keep=0.13)
        # 首尾 5ms 防爆音（极短，不可闻，且被连续底噪盖住）
        edge = min(ns // 4, int(0.005 * SR))
        if edge > 0:
            gain[:edge] *= np.linspace(0.2, 1.0, edge)
            gain[-edge:] *= np.linspace(1.0, 0.2, edge)
        b0 = seg_samp_ends[i] - ns
        st0 = n_tr + b0
        full[st0:st0 + ns] += src * gain[:, None]
        # 人声闪避包络叠加到全片（body_duck 下标相对正片起点，不含片头 n_tr）
        body_duck[b0:b0 + ns] = np.maximum(body_duck[b0:b0 + ns], duck)

        # 字幕时间窗口：依据真实说话核心区间对齐
        subs = list(clips[i].get("subs") or [])
        seg_dur = ns / float(SR)
        core = [tuple(x) for x in (info.get("core") or [])]
        wins = compute_subtitle_windows(subs, core, seg_dur)
        sub_windows_all.append(wins)

    # 3) 全片从不间断的连续房间底噪 + 暖色底乐（预告片下垫低量，正片按人声闪避）
    place_seed = int(book) * 1009 + int(lesson_no or 1) * 37 + int(seed_extra or 0)
    room = make_room_tone(n_total, seed=5200 + place_seed, place=place)
    pad = make_warm_pad(n_total, seed=9100 + place_seed, place=place)

    t_all = np.arange(n_total, dtype=np.float32) / SR
    # 预告片内底噪与底乐较低（预告片自带音效/鼓点），接近片尾 0.5s 平滑抬起接到正片声床
    nt_sec = n_tr / float(SR)
    pre = t_all < nt_sec
    full_duck = np.zeros(n_total, dtype=np.float32)
    full_duck[n_tr:] = body_duck[:max(0, n_total - n_tr)]
    bed_scale = np.where(pre, 0.55, 1.0).astype(np.float32)
    # 房间底噪电平：RMS ≈ 0.0028（约 -51dBFS，只在句间留一丝空气感，绝不再盖过模型原生环境声）
    room_gain = 0.0028 * bed_scale * (1.0 - 0.18 * full_duck)
    # 底乐：非说话段 RMS ≈ 0.0055，说话时闪避到 ~0.0015（约 -56dB，只留极淡暖底，不抢模型原声）
    pad_level = (0.0015 + (0.0055 - 0.0015) * (1.0 - full_duck)) * bed_scale
    # 在预告片 TTS 提问期间也轻度压低底乐，保证问题听得最清（预告片后段 3.0s 起）
    # 全片首尾安全淡入淡出：首端 25ms（第一帧就有声，绝不搞 0.45s 空白淡入），尾端与画面同步 0.85s 渐黑收束
    body_duck = np.clip(body_duck, 0.0, 1.0)

    mix = full + room * room_gain[:, None] + pad * pad_level[:, None]

    # 接缝 L-cut 声桥：预告片尾音（提问后的暖 Pad/低频氛围）向正片前 0.6s 自然衰减延伸
    if n_tr > int(1.0 * SR) and len(tr_pcm) > int(0.5 * SR):
        ov = int(0.60 * SR)
        tail = tr_pcm[max(0, len(tr_pcm) - ov):]
        tail = _fit_len(tail, ov)
        ramp = (np.cos(np.linspace(0, math.pi / 2, ov)) ** 2).astype(np.float32)
        # 尾音桥接取预告片非 TTS 低频/氛围尾（限幅避免盖住正片第一句）
        bridge = tail * ramp[:, None] * 0.35
        mix[n_tr:n_tr + ov] += bridge

    # 首端 25ms 平滑升起、尾端 0.85s 余弦渐弱
    fi = min(n_total, int(0.025 * SR))
    mix[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
    fo = min(n_total // 4, int(0.85 * SR))
    mix[-fo:] *= (np.cos(np.linspace(0, math.pi / 2, fo, dtype=np.float32)) ** 2)[:, None]

    # 整片固定线性增益（不做动态 pumping），把综合电平推到干净通透区间
    body_mix_rms = float(np.sqrt(np.mean(mix[n_tr:] ** 2))) if body_samp > 0 else 0.08
    g_master = float(np.clip(0.105 / max(1e-4, body_mix_rms), 0.6, 2.2))
    peak_after = float(np.max(np.abs(mix)) or 0.1)
    # 留足 2dB 余量：AAC 解码后峰值会回弹，之前 0.9 上限实测成片峰值 1.18 已削波
    g_master = min(g_master, 0.78 / peak_after)
    mix *= g_master

    # 柔和限幅（峰值锁定 0.80，AAC 编码/解码后仍低于 0dBFS 不削波）
    over = np.abs(mix) > 0.74
    if np.any(over):
        a = np.abs(mix)
        sign = np.sign(mix)
        mix = np.where(over, sign * (0.74 + 0.06 * np.tanh((a - 0.74) / 0.06)), mix).astype(np.float32)

    out_wav = trailer_wav_path or ""
    master_wav = out_wav.replace("trailer_sound.wav", "master_mix.wav") if out_wav.endswith("trailer_sound.wav") else (out_wav + ".master.wav")
    if not master_wav:
        import tempfile
        master_wav = tempfile.mktemp(prefix="native_master_", suffix=".wav")
    write_wav(master_wav, mix, SR)
    return master_wav, body_samp / float(SR), n_total / float(SR), sub_windows_all


def compute_subtitle_windows(subs, core, seg_dur):
    """根据真实人声 core 区间给每句字幕返回 (st, en)（片段内相对秒数）。"""
    n = len(subs or [])
    if n == 0 or seg_dur <= 0.2:
        return []
    if not core:
        # 无人声检测时兜底均分
        st0, en0 = 0.15, max(0.5, seg_dur - 0.35)
        out = []
        weights = [max(1.0, len((s.get("en") or "").split())) for s in subs]
        tot = sum(weights)
        cur = st0
        for i, w in enumerate(weights):
            nxt = en0 if i == n - 1 else cur + (en0 - st0) * w / tot
            out.append((round(max(0.03, cur), 3), round(min(seg_dur - 0.03, max(cur + 0.3, nxt)), 3)))
            cur = nxt
        return out

    first_s = core[0][0]
    last_e = core[-1][1]
    if n == 1:
        st = max(0.03, first_s - 0.08)
        en = min(seg_dur - 0.03, max(st + 0.55, last_e + 0.25))
        return [(round(st, 3), round(en, 3))]

    # 把同一句内部的短换气合并成「语义句组」（间隔 >1.25s 视为两句独立台词之间的大停顿）
    groups = _merge_intervals(core, max_gap=1.25)
    # 若语义句组数恰好等于字幕条数（典型：两句合并镜中间有明显停顿），一一对应最准
    if len(groups) == n:
        return [
            (round(max(0.03, groups[j][0] - 0.08), 3),
             round(min(seg_dur - 0.03, max(groups[j][1] + 0.24, groups[j][0] + 0.25)), 3))
            for j in range(n)
        ]

    weights = [max(1.0, float(s.get("w") or len((s.get("en") or "").split()))) for s in subs]
    tot = sum(weights) or 1.0
    span_s = max(0.03, first_s - 0.06)
    span_e = min(seg_dur - 0.03, max(span_s + 0.5, last_e + 0.22))
    acc = span_s
    out = []
    for j, w in enumerate(weights):
        seg = (span_e - span_s) * (w / tot)
        nxt = span_e if j == n - 1 else acc + seg
        st = acc
        en = max(st + 0.25, min(span_e, nxt + 0.12))
        out.append((round(st, 3), round(min(seg_dur - 0.03, en), 3)))
        acc = nxt
    return out
