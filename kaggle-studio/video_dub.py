# -*- coding: utf-8 -*-
"""中文短剧配音（edge-tts 多角色）+ 离线合成情绪氛围 BGM 混轨。

设计原则：
1. 失败绝不影响出片——TTS 无网/超时自动回退为「无声或仅 BGM + 字幕」，BGM 失败回退为人声。
2. 只在本地合成阶段调用，不碰云端。
3. 支持按任务/按角色覆盖音色与语速；也保留环境变量兜底：
   VIDEO_TTS / VIDEO_TTS_VOICE / VIDEO_TTS_RATE / VIDEO_TTS_PROXY / VIDEO_BGM_MOOD。

对外接口：
  voice_catalog() -> 可选音色列表
  bgm_catalog()   -> 可选 BGM 情绪列表
  synth_line(text, path, voice, rate, proxy) -> 单句 mp3
  build_bgm(total_sec, mood, out_wav) -> 离线合成 BGM wav（无版权风险、零外网依赖）
  build_track(subs, total_sec, out_wav, voice, rate, bgm_mood, tts_enabled, bgm_enabled, log) -> wav
"""
import asyncio
import os
import shutil
import subprocess
import tempfile
import urllib.request

VOICE_CN = os.environ.get("VIDEO_TTS_VOICE") or "zh-CN-XiaoxiaoNeural"
RATE_CN = os.environ.get("VIDEO_TTS_RATE") or "-2%"
LINE_TIMEOUT = 25          # 单句合成超时（秒）
SAMPLE_RATE = 44100
NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

VOICES = [
    {"id": "zh-CN-XiaoxiaoNeural", "name": "晓晓（女主 · 自然干练）", "gender": "female"},
    {"id": "zh-CN-XiaoyiNeural", "name": "晓伊（女主 · 清冷/年轻）", "gender": "female"},
    {"id": "zh-CN-liaoning-XiaobeiNeural", "name": "晓北（女 · 爽快生活感）", "gender": "female"},
    {"id": "zh-CN-YunxiNeural", "name": "云希（男主 · 沉稳现代）", "gender": "male"},
    {"id": "zh-CN-YunjianNeural", "name": "云健（男 · 低沉悬疑/反派）", "gender": "male"},
    {"id": "zh-CN-YunyangNeural", "name": "云扬（男 · 旁白/播音）", "gender": "male"},
]

BGM_RECIPES = {
    "tension": {
        "name": "都市紧绷悬疑",
        "expr": "0.09*sin(2*PI*55*t)*(0.75+0.25*sin(2*PI*0.35*t))+0.05*sin(2*PI*82.4*t)+0.03*sin(2*PI*116.5*t)*(0.5+0.5*sin(2*PI*1.2*t))",
        "filter": "lowpass=f=420,aecho=0.8:0.7:180|360:0.25|0.18",
        "gain": 0.42,
    },
    "revenge": {
        "name": "暗黑复仇低频",
        "expr": "0.11*sin(2*PI*49*t)*(0.7+0.3*sin(2*PI*1.6*t))+0.055*sin(2*PI*73.4*t)+0.035*sin(2*PI*146.8*t)*(0.4+0.6*abs(sin(2*PI*0.8*t)))",
        "filter": "lowpass=f=360,aecho=0.8:0.6:220:0.30",
        "gain": 0.44,
    },
    "noir": {
        "name": "冷峻推理氛围",
        "expr": "0.08*sin(2*PI*61.7*t)*(0.65+0.35*sin(2*PI*0.2*t))+0.045*sin(2*PI*92.5*t)+0.028*sin(2*PI*185*t)*(0.5+0.5*sin(2*PI*0.45*t))",
        "filter": "lowpass=f=520,aecho=0.8:0.8:260|520:0.30|0.22",
        "gain": 0.38,
    },
    "warm": {
        "name": "情感暖弦钢琴",
        "expr": "0.065*sin(2*PI*130.8*t)*(0.6+0.4*sin(2*PI*0.25*t))+0.045*sin(2*PI*196*t)+0.035*sin(2*PI*246.9*t)*(0.5+0.5*sin(2*PI*0.33*t))",
        "filter": "lowpass=f=760,aecho=0.8:0.85:320|640:0.30|0.20",
        "gain": 0.34,
    },
    "epic": {
        "name": "大气权谋史诗",
        "expr": "0.10*sin(2*PI*55*t)+0.06*sin(2*PI*110*t)*(0.6+0.4*sin(2*PI*0.3*t))+0.04*sin(2*PI*164.8*t)*(0.5+0.5*sin(2*PI*0.5*t))",
        "filter": "lowpass=f=600,aecho=0.8:0.8:300|600:0.32|0.24",
        "gain": 0.42,
    },
}


def voice_catalog():
    return list(VOICES)


def bgm_catalog():
    return [{"id": "none", "name": "无 BGM"}] + [
        {"id": k, "name": v["name"]} for k, v in BGM_RECIPES.items()
    ]


def enabled():
    """VIDEO_TTS=0 可整体关闭配音（例如离线环境或不想占用网络时）。"""
    return str(os.environ.get("VIDEO_TTS", "1")).strip().lower() not in ("0", "false", "no", "off")


def _proxy():
    """edge-tts 需要出网；优先环境变量，其次系统代理。"""
    env = os.environ.get("VIDEO_TTS_PROXY")
    if env is not None:
        return env
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        if os.environ.get(k):
            return os.environ[k]
    try:
        px = urllib.request.getproxies()
        return px.get("https") or px.get("http") or ""
    except Exception:  # noqa: BLE001
        return ""


def _run(coro, timeout=LINE_TIMEOUT):
    return asyncio.run(asyncio.wait_for(coro, timeout=timeout))


async def _save(text, path, voice, rate, proxy):
    import edge_tts  # noqa: PLC0415
    kw = {"voice": voice, "rate": rate}
    if proxy:
        kw["proxy"] = proxy
    await edge_tts.Communicate(text, **kw).save(path)


def synth_line(text, path, voice=VOICE_CN, rate=RATE_CN, proxy=None):
    """合成一句台词到 path；失败抛异常，由 build_track 统一兜底。"""
    _run(_save(str(text), path, voice or VOICE_CN, rate or RATE_CN, _proxy() if proxy is None else proxy))
    return path


def _dur(path):
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, timeout=30, creationflags=NO_WIN)
        return float((out.stdout or "0").strip() or 0)
    except Exception:  # noqa: BLE001
        return 0.0


def _fit(src, dst, max_sec):
    """把单句音频塞进分镜时长：超长就加速（最多 1.5×），并转成 44.1k 立体声。"""
    d = _dur(src)
    tempo = 1.0
    if d > max_sec > 0:
        tempo = min(1.5, max(1.0, d / max_sec))
    af = ("atempo=%.3f," % tempo if tempo > 1.001 else "") + (
        "aresample=%d,loudnorm=I=-16:TP=-1.5:LRA=11" % SAMPLE_RATE
    )
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", af,
           "-ac", "2", "-ar", str(SAMPLE_RATE), dst]
    try:
        subprocess.run(cmd, capture_output=True, timeout=60, check=True, creationflags=NO_WIN)
    except Exception:
        # loudnorm 在极短音频上可能报错，回退简单重采样
        af2 = ("atempo=%.3f," % tempo if tempo > 1.001 else "") + ("aresample=%d" % SAMPLE_RATE)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", af2,
                        "-ac", "2", "-ar", str(SAMPLE_RATE), dst],
                       capture_output=True, timeout=60, check=True, creationflags=NO_WIN)
    return dst


def build_bgm(total_sec, mood="tension", out_wav="", gain=None):
    """用 ffmpeg aevalsrc 合成无版权氛围铺底音乐（离线可用、自动淡入淡出）。"""
    mood = str(mood or "").strip().lower()
    if mood in ("", "none", "off", "0"):
        return None
    recipe = BGM_RECIPES.get(mood) or BGM_RECIPES["tension"]
    dur = max(1.0, float(total_sec or 0))
    if not out_wav:
        return None
    fade_out_st = max(0.2, dur - min(1.4, dur * 0.2))
    vol = float(gain if gain is not None else recipe["gain"])
    af = "%s,afade=t=in:st=0:d=0.6,afade=t=out:st=%.3f:d=%.3f,volume=%.3f,aformat=sample_rates=%d:channel_layouts=stereo" % (
        recipe["filter"], fade_out_st, min(1.4, dur * 0.2), vol, SAMPLE_RATE,
    )
    src = "aevalsrc='%s':s=%d:d=%.3f" % (recipe["expr"], SAMPLE_RATE, dur)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", src,
           "-af", af, "-t", "%.3f" % dur, "-c:a", "pcm_s16le", out_wav]
    try:
        subprocess.run(cmd, capture_output=True, timeout=120, check=True, creationflags=NO_WIN)
        return out_wav if os.path.isfile(out_wav) and os.path.getsize(out_wav) > 2048 else None
    except Exception:  # noqa: BLE001
        return None


def build_track(subs, total_sec, out_wav, voice=None, rate=None, bgm_mood=None,
                tts_enabled=None, bgm_enabled=True, log=None):
    """按字幕时间轴合成多角色配音 + 氛围 BGM 铺底；全部失败返回 None。"""
    if not total_sec or float(total_sec) <= 0:
        return None
    total_sec = float(total_sec)
    default_voice = (voice or VOICE_CN).strip()
    default_rate = (rate or RATE_CN).strip()
    use_tts = enabled() if tts_enabled is None else (bool(tts_enabled) and enabled())
    mood = str(bgm_mood if bgm_mood is not None else os.environ.get("VIDEO_BGM_MOOD") or "tension").strip().lower()
    use_bgm = bool(bgm_enabled) and mood not in ("", "none", "off", "0")

    tmp = tempfile.mkdtemp(prefix="dub-")
    try:
        lines = []
        cn_subs = [s for s in (subs or []) if str(s.get("cn") or "").strip()]
        if use_tts and cn_subs:
            for i, s in enumerate(cn_subs):
                start = max(0.0, float(s.get("start") or 0))
                slot = max(0.6, float(s.get("end") or 0) - start)
                line_voice = str(s.get("voice") or default_voice).strip() or default_voice
                raw = os.path.join(tmp, "l%02d.mp3" % i)
                try:
                    synth_line(s["cn"], raw, voice=line_voice, rate=default_rate)
                    if _dur(raw) <= 0.05:
                        raise RuntimeError("合成音频为空")
                    lines.append((_fit(raw, os.path.join(tmp, "f%02d.wav" % i), slot), start))
                    if log:
                        log("配音 %d/%d [%s]：%s" % (i + 1, len(cn_subs), line_voice.split("-")[-1], str(s["cn"])[:18]))
                except Exception as e:  # noqa: BLE001
                    if log:
                        log("第 %d 句配音失败（跳过）：%s" % (i + 1, str(e)[:100]))
                    continue

        bgm_wav = None
        if use_bgm:
            # 有人声时压低 BGM（类似侧链避让效果）
            bgm_gain = 0.24 if lines else 0.42
            bgm_wav = build_bgm(total_sec, mood=mood, out_wav=os.path.join(tmp, "bgm.wav"), gain=bgm_gain)
            if bgm_wav and log:
                log("BGM 合成完成：%s" % ((BGM_RECIPES.get(mood) or {}).get("name") or mood))

        if not lines and not bgm_wav:
            return None

        inputs = ["-f", "lavfi", "-t", "%.3f" % total_sec, "-i",
                  "anullsrc=r=%d:cl=stereo" % SAMPLE_RATE]
        parts, mix_in = [], "[0:a]"
        idx = 1
        for path, start in lines:
            inputs += ["-i", path]
            ms = int(round(start * 1000))
            parts.append("[%d:a]adelay=%d|%d,volume=1.05[a%d]" % (idx, ms, ms, idx))
            mix_in += "[a%d]" % idx
            idx += 1
        if bgm_wav:
            inputs += ["-i", bgm_wav]
            parts.append("[%d:a]volume=1.0[abgm]" % idx)
            mix_in += "[abgm]"
            idx += 1

        fc = ";".join(parts) + ";%samix=inputs=%d:normalize=0:duration=first,alimiter=limit=0.95[aout]" % (
            mix_in, idx)
        cmd = ["ffmpeg", "-y", "-loglevel", "error"] + inputs + [
            "-filter_complex", fc, "-map", "[aout]",
            "-t", "%.3f" % total_sec,
            "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), out_wav,
        ]
        try:
            subprocess.run(cmd, capture_output=True, timeout=180, check=True, creationflags=NO_WIN)
        except Exception as e:  # noqa: BLE001
            if log:
                log("音频混轨失败：%s" % str(e)[:120])
            return None
        return out_wav if os.path.isfile(out_wav) and os.path.getsize(out_wav) > 2048 else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
