# -*- coding: utf-8 -*-
"""原生音画短片的字幕与片头包装合成器（PIL 绘制 PNG 叠加层 + ffmpeg overlay/concat）。

特点：
- 完全避开 ffmpeg drawtext / fontconfig（Windows 环境 drawtext 会崩溃）
- 保留每段视频自带的原生音轨（不再混入本地课文朗读 MP3）
- 支持第一册蚂蚱园上下黑边包装、第二册 Emily 魔法紫粉发光双语包装
"""
from __future__ import annotations

import math
import os
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFilter, ImageFont

# 顶层预加载，避免后台 _loop 线程懒加载触发模块导入锁等待
import native_trailer as NT  # noqa: E402
import native_audio_mix as NA  # noqa: E402

NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# 预告片包装版本号：用于断点/重合成时识别是否需要升级旧成片
TRAILER_VERSION = "trailer_v1"

FONT_EN = r"C:\Windows\Fonts\arialbd.ttf"
FONT_CN = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_CN_REG = r"C:\Windows\Fonts\msyh.ttc"


def _font(path, size):
    if os.path.exists(path):
        return ImageFont.truetype(path, size)
    fallback = FONT_CN_REG if os.path.exists(FONT_CN_REG) else None
    return ImageFont.truetype(fallback, size) if fallback else ImageFont.load_default()


def _text_size(draw, text, font):
    b = draw.textbbox((0, 0), text, font=font)
    return b[2] - b[0], b[3] - b[1]


def _fit_font(draw, text, font_path, max_size, min_size, max_w):
    size = max_size
    while size > min_size:
        f = _font(font_path, size)
        w, _ = _text_size(draw, text, f)
        if w <= max_w:
            return f
        size -= 2
    return _font(font_path, min_size)


def _wrap_en(draw, text, font_path, max_size, min_size, max_w):
    """英文长句自适应字号并均衡两行换行。"""
    text = (text or "").strip()
    if not text:
        return [""]
    f0 = _font(font_path, max_size)
    if _text_size(draw, text, f0)[0] <= max_w:
        return [text]
    words = text.split()
    if len(words) < 2:
        return [text]
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        score = abs(len(a) - len(b))
        if best is None or score < best[0]:
            best = (score, a, b)
    return [best[1], best[2]]


def _wrap_cn(draw, text, font, max_w):
    text = (text or "").strip()
    if not text:
        return [""]
    if _text_size(draw, text, font)[0] <= max_w:
        return [text]
    lines, cur = [], ""
    for ch in text:
        if _text_size(draw, cur + ch, font)[0] > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines[:3]


def render_frame_overlay(layout, out_png):
    """常驻框架层。用户要求：删掉左上/右上角内容、屏幕铺满——默认完全透明（无黑边无角标）。"""
    w, h = layout.get("canvas") or [1280, 720]
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if layout.get("clean_fullscreen", True):
        im.save(out_png)
        return out_png
    d = ImageDraw.Draw(im)
    mode = layout.get("mode")
    if mode == "drama_blackbar":
        th = int(layout.get("top_bar_h") or 0)
        bh = int(layout.get("bottom_bar_h") or 0)
        if th:
            d.rectangle([0, 0, w, th], fill=(0, 0, 0, 255))
        if bh:
            d.rectangle([0, h - bh, w, h], fill=(0, 0, 0, 255))
        if layout.get("top_left"):
            d.text((22, 8), layout["top_left"], font=_font(FONT_CN, 26), fill=(255, 255, 255, 255))
        if layout.get("top_right"):
            rt = layout["top_right"]
            f_r = _font(FONT_CN, 23)
            rw, _ = _text_size(d, rt, f_r)
            d.text((w - rw - 24, 19), rt, font=f_r, fill=(245, 245, 245, 255))
    im.save(out_png)
    return out_png


def render_title_overlay(layout, out_png):
    w, h = layout.get("canvas") or [1280, 720]
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow_layer)
    f_main = _fit_font(dg, layout.get("title_main") or "", FONT_CN, 66, 40, w - 160)
    f_sub = _fit_font(dg, layout.get("title_sub") or "", FONT_EN, 46, 28, w - 160)
    t1 = layout.get("title_main") or ""
    t2 = layout.get("title_sub") or ""
    w1, _ = _text_size(dg, t1, f_main)
    w2, _ = _text_size(dg, t2, f_sub)
    y1 = int(h * 0.36)
    y2 = y1 + 86
    for off in range(10, 0, -2):
        dg.text(((w - w1) // 2, y1), t1, font=f_main, fill=(215, 90, 255, 170), stroke_width=off, stroke_fill=(180, 60, 255, 120))
        dg.text(((w - w2) // 2, y2), t2, font=f_sub, fill=(215, 90, 255, 170), stroke_width=max(2, off - 2), stroke_fill=(180, 60, 255, 120))
    im.alpha_composite(glow_layer.filter(ImageFilter.GaussianBlur(10)))
    d = ImageDraw.Draw(im)
    d.text(((w - w1) // 2, y1), t1, font=f_main, fill=(255, 228, 252, 255), stroke_width=2, stroke_fill=(190, 70, 245, 255))
    d.text(((w - w2) // 2, y2), t2, font=f_sub, fill=(255, 235, 250, 255), stroke_width=2, stroke_fill=(190, 70, 245, 255))
    im.save(out_png)
    return out_png


def render_sub_overlay(sub, layout, out_png):
    w, h = layout.get("canvas") or [1280, 720]
    mode = layout.get("mode")
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    en = (sub.get("en") or "").strip()
    # 用户明确要求：不要有中文字幕（所有正片字幕只显示英文原句）

    if mode == "drama_blackbar":
        # 全屏画面底部直接叠白色粗体英文（黑描边 + 柔和底影保证亮场景也清晰），无中文字幕
        lines = _wrap_en(d, en, FONT_EN, 46, 26, w - 110)[:2]
        f_en = _fit_font(d, max(lines, key=len), FONT_EN, 46, 26, w - 110)
        lh = 52
        block_h = len(lines) * lh
        y0 = h - block_h - 30
        # 底部轻微暗角渐变提升可读性
        shade = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(shade)
        for yy in range(max(0, y0 - 10), h):
            a = int(58 * min(1.0, (yy - (y0 - 10)) / max(1.0, (h - y0 + 10))))
            sd.line([(0, yy), (w, yy)], fill=(0, 0, 0, a))
        im.alpha_composite(shade)
        d = ImageDraw.Draw(im)
        for i, ln in enumerate(lines):
            ew, eh = _text_size(d, ln, f_en)
            ey = y0 + i * lh
            d.text(((w - ew) // 2, ey), ln, font=f_en, fill=(255, 255, 255, 255),
                   stroke_width=3, stroke_fill=(0, 0, 0, 235))
    else:
        # 紫粉发光描边纯英文（全屏画面底部，无中文行）
        glow_c = (201, 70, 255, 235)
        glow_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_img)
        lines = _wrap_en(d, en, FONT_EN, 44, 26, w - 140)[:2]
        f_en = _fit_font(d, max(lines, key=len), FONT_EN, 44, 26, w - 140)
        lh = 50
        y_en = h - len(lines) * lh - 32
        for i, ln in enumerate(lines):
            ew, _ = _text_size(d, ln, f_en)
            ex = (w - ew) // 2
            yy = y_en + i * lh
            for ox in range(-3, 4):
                for oy in range(-3, 4):
                    if ox or oy:
                        gd.text((ex + ox, yy + oy), ln, font=f_en, fill=glow_c)
        im.alpha_composite(glow_img.filter(ImageFilter.GaussianBlur(5)))
        d = ImageDraw.Draw(im)
        for i, ln in enumerate(lines):
            ew, _ = _text_size(d, ln, f_en)
            d.text(((w - ew) // 2, y_en + i * lh), ln, font=f_en, fill=(255, 238, 255, 255),
                   stroke_width=2, stroke_fill=(190, 65, 245, 255))
    im.save(out_png)
    return out_png


def _orig_duration(path):
    pr = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True, timeout=30, creationflags=NO_WIN,
    )
    try:
        return float((pr.stdout or "5").strip() or 5.0)
    except ValueError:
        return 5.0


def _last_active_sec(path):
    """用 16kHz 单声道 PCM 的短时 RMS 能量包络找最后一段明显人声/响声的结束点（用于安全剪掉片尾空白）。"""
    import array
    try:
        p = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
            capture_output=True, timeout=60, creationflags=NO_WIN,
        )
        raw = p.stdout or b""
        if len(raw) < 3200:
            return 0.0
        arr = array.array("h")
        arr.frombytes(raw[:len(raw) // 2 * 2])
        win = 640  # 40ms
        vals = []
        for i in range(0, len(arr) - win + 1, win):
            seg = arr[i:i + win]
            rms = (sum(v * v for v in seg) / win) ** 0.5
            vals.append(rms)
        if not vals:
            return 0.0
        svals = sorted(vals)
        noise = svals[max(0, int(len(svals) * 0.15))]
        peak = svals[int(len(svals) * 0.97)]
        thr = max(noise * 2.2, peak * 0.12, 80.0)
        # 找最后一个连续（允许中间短停顿 <0.25s）高能量段的末端
        last_hi = -1
        for idx, v in enumerate(vals):
            if v > thr:
                last_hi = idx
            elif last_hi >= 0 and idx - last_hi > 6 and idx - last_hi < 25:
                continue
        # 若最后 0.3 秒仍有高能量，则认为一直没停，返回原长（调用方不额外多裁）
        last_sec = (last_hi + 1) * win / 16000.0
        return last_sec
    except Exception:  # noqa: BLE001
        return 0.0


def _auto_audio_gain(path, target_rms):
    """测量片段 16kHz 单声道 PCM 的实际 RMS 与峰值，返回把它提升到目标响度且不削波的线性增益。"""
    import array
    try:
        p = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
            capture_output=True, timeout=60, creationflags=NO_WIN,
        )
        raw = p.stdout or b""
        if len(raw) < 3200:
            return 1.0
        arr = array.array("f")
        arr.frombytes(raw[:len(raw) // 4 * 4])
        n = len(arr)
        rms = ((sum(v * v for v in arr) / float(n)) ** 0.5) or 0.0
        peak = max((abs(v) for v in arr), default=0.0)
        if rms < 1e-5:
            return 1.0
        gain = float(target_rms) / rms
        if peak > 1e-4:
            gain = min(gain, 0.85 / peak)
        return max(0.2, min(gain, 8.0))
    except Exception:  # noqa: BLE001
        return 1.0


def _plan_clip_dur(c):
    path = c["path"]
    orig = _orig_duration(path)
    # 精确配音模式：时长严格按真实人声排布计算，绝不自动裁掉任何台词
    if c.get("dub_items"):
        return round(max(1.6, float(c.get("dur") or 4.0)), 3)
    if c.get("keep_full"):
        return orig
    target = float(c.get("dur") or min(orig, 4.0))
    if c.get("auto_trim"):
        last_act = _last_active_sec(path)
        # 能量检测找到结尾点：在语音结束后再留 0.38s 余韵；若检测不可靠则退回 target
        if last_act > 0.8:
            safe = min(orig, last_act + 0.38)
            # 只有在原目标时长之后确实安静时才裁短；若到 target 处还在说话，延长到 last_act+0.38（不截断台词！）
            floor = min(2.4, orig)
            if safe < target:
                target = max(floor, safe)
            elif last_act + 0.3 > target and last_act < orig - 0.12:
                target = min(orig, last_act + 0.38)
    return round(min(orig, max(1.2, target)), 3)


def _assemble_preview_legacy(clips, lesson_meta, out_mp4, workdir=None, width=1280, height=720, with_trailer_title=True, trailer=None, with_transitions=True):
    """把若干原生片段按目标 dur 硬切拼接并烧录 PIL 字幕叠加层，保留原生音轨。

    默认每个成片都带「电影预告片式开场」：快速照片墙刷刷刷 → 提出课文听前问题（英式配音） → 硬切正片。
    可通过 trailer=False 显式关闭（内部调试片段用）。

    clips: [{"path": mp4路径, "dur": 目标秒数(<=5), "subs": [{"en","cn",...}], "est_speech": float}]
    lesson_meta: {"layout": {...}, "no": int, "book": int, "question": str}
    """
    layout = dict(lesson_meta.get("layout") or {})
    layout["canvas"] = [int(width), int(height)]
    mode = layout.get("mode") or "drama_blackbar"
    clean_fs = bool(layout.get("clean_fullscreen", True)) or layout.get("top_bar_h") == 0
    if clean_fs:
        # 屏幕铺满 + 敞亮清透调色：Lanczos 放大、轻度去颗粒、锐化、提亮去黄偏色（实测更明亮清晰且肤色自然）
        scale_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},setsar=1,"
            "hqdn3d=1.4:1.4:2.8:2.8,unsharp=5:5:0.60:5:5:0.0,"
            "eq=brightness=0.09:contrast=1.13:saturation=1.28:gamma=1.21,"
            "colorbalance=rs=-0.025:gs=0.005:bs=0.04:rm=-0.02:gm=0.0:bm=0.03:rh=-0.01:gh=0.0:bh=0.015"
            if not lesson_meta.get("no_grade") else
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},setsar=1"
        )
        layout["clean_fullscreen"] = True
    else:
        th = int(layout.get("top_bar_h") or 0)
        bh = int(layout.get("bottom_bar_h") or 0)
        av_h = height - th - bh
        scale_filter = f"scale={width}:{av_h}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:{th}:color=black,setsar=1"

    clean_tmp = workdir or tempfile.mkdtemp(prefix="k6_pkg_")
    os.makedirs(clean_tmp, exist_ok=True)

    # 0) 构建预告片开场（照片墙用未烧字幕的原片抽取剧照，干净不串字）
    trailer_dur = 0.0
    trailer_cp = None
    use_trailer = True if trailer is None else bool(trailer)
    if use_trailer and clips:
        try:
            import native_trailer as NT  # noqa: PLC0415
            book = int(lesson_meta.get("book") or 1)
            no = int(lesson_meta.get("no") or 1)
            q_text = (lesson_meta.get("question") or "").strip()
            if not q_text:
                try:
                    import prompt_lib as P  # noqa: PLC0415
                    q_text = (P.body_bundle(book, no).get("question") or {}).get("text") or ""
                except Exception:  # noqa: BLE001
                    q_text = ""
            t_path, t_dur = NT.build_trailer(
                clips, q_text, layout=layout, workdir=os.path.join(clean_tmp, "trailer_build"),
                width=width, height=height, book=book, lesson_no=no,
                title_en=lesson_meta.get("titleEn") or "",
            )
            trailer_cp = t_path
            trailer_dur = float(t_dur)
        except Exception as e:  # noqa: BLE001
            print("[native_subtitles] 预告片构建失败，降级为纯正片（不阻塞交付）: %s" % str(e)[:200], flush=True)
            trailer_cp = None
            trailer_dur = 0.0

    local_clips = []
    eff_durs = []
    if trailer_cp:
        local_clips.append(trailer_cp)
        eff_durs.append(trailer_dur)
    body_start_idx = len(local_clips)
    for i, c in enumerate(clips):
        cp = os.path.join(clean_tmp, f"clip_{i:02d}.mp4")
        dur = _plan_clip_dur(c)
        eff_durs.append(dur)
        dur_arg = ["-t", f"{dur:.3f}"]
        if c.get("dub_items"):
            # 清晰 TTS 配音 + 低音量现场环境音闪避混音；超长人声用轻微慢放画面适配而不裁台词
            import native_dub as ND  # noqa: PLC0415
            orig_v = _orig_duration(c["path"])
            factor = (dur / orig_v) if (dur > orig_v + 0.02 and orig_v > 0.5) else 1.0
            mix_wav = os.path.join(clean_tmp, f"mix_{i:02d}.wav")
            ND.mix_clip_audio(c["path"], dur, c["dub_items"], mix_wav,
                              native_gain=float(c.get("dub_native_gain") or 0.20))
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", c["path"], "-i", mix_wav,
            ] + dur_arg + [
                "-filter_complex",
                f"[0:v]{scale_filter},setpts={factor:.6f}*PTS,fps=24,format=yuv420p,setsar=1[v]",
                "-map", "[v]", "-map", "1:a",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-video_track_timescale", "24000",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                cp,
            ]
        else:
            # 统一帧率、分辨率并保留原生音轨；按实测 RMS 自动归一化音量（模型原生人声默认电平偏低）并加防削波限制
            vol_chain = ""
            if not lesson_meta.get("no_auto_loudness"):
                tgt_rms = float(c.get("target_rms") or (0.035 if c.get("is_bridge") else 0.075))
                gain = _auto_audio_gain(c["path"], tgt_rms)
                vol_chain = f",volume={gain:.3f},alimiter=limit=0.92:level=false"
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", c["path"],
            ] + dur_arg + [
                "-filter_complex",
                f"[0:v]{scale_filter},fps=24,format=yuv420p,setsar=1[v];"
                f"[0:a]aresample=44100,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS{vol_chain}[a]",
                "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-video_track_timescale", "24000",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                cp,
            ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=300, creationflags=NO_WIN)
        local_clips.append(cp)

    # 片段没有音轨时补静音轨，避免 amap/concat 失败（原生模型默认有音轨，这里做兜底）
    for i, cp in enumerate(list(local_clips)):
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", cp],
                            capture_output=True, text=True, timeout=20, creationflags=NO_WIN)
        if not (pr.stdout or "").strip():
            cp_s = cp + ".sil.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", cp,
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-c:v", "copy", "-c:a", "aac", "-shortest", cp_s,
            ], check=True, capture_output=True, timeout=120, creationflags=NO_WIN)
            os.replace(cp_s, cp)

    # ---- 影视级干净直切合成（默认）：对白镜头之间用干净的直切（硬切），不做交叉叠化 ----
    # 原因：交叉叠化会把两张不同机位/不同人脸叠成重影鬼影、把两帧颗粒噪点叠加成雪花点，字幕也会重影，观感不自然；
    # 标准影视剪辑语法中正反打对白用直切最自然。保留：每镜独立烧录纯英文字幕、全屏提亮调色、音量归一化、
    # 片尾最后一镜 0.85s 音画渐黑收尾；镜头边界仅加 12ms/25ms 微淡入淡出防爆音。可用 lesson_meta["transition_style"]="dissolve" 显式切回叠化。
    if with_transitions and len(local_clips) >= 2:
        try:
            def _vid_dur(path):
                pr = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration", "-of", "csv=p=0", path],
                    capture_output=True, text=True, timeout=30, creationflags=NO_WIN,
                )
                try:
                    return float((pr.stdout or "0").strip().splitlines()[0] or _orig_duration(path))
                except Exception:  # noqa: BLE001
                    return _orig_duration(path)

            prepared = []
            seg_durs = []
            if trailer_cp:
                prepared.append(trailer_cp)
                seg_durs.append(_vid_dur(trailer_cp))
            for i, c in enumerate(clips):
                src = local_clips[i + body_start_idx]
                seg_d = _vid_dur(src)
                subs = list(c.get("subs") or [])
                weights = [max(1.0, float(s.get("w") or max(2, len((s.get("en") or "").split())))) for s in subs]
                tot_w = sum(weights) or 1.0
                win_s = 0.16
                win_e = max(win_s + 0.35, min(seg_d - 0.08, 0.18 + float(c.get("est_speech") or seg_d - 0.5)))
                acc = win_s
                seg_ov = []
                for j, s in enumerate(subs):
                    seg = (win_e - win_s) * (weights[j] / tot_w)
                    nxt = win_e if j + 1 == len(subs) else acc + seg
                    st = float(s["start"]) if s.get("start") is not None else acc
                    en = float(s["end"]) if s.get("end") is not None else nxt
                    st = max(0.05, st)
                    en = min(seg_d - 0.04, max(st + 0.25, en))
                    png = os.path.join(clean_tmp, f"t_sub_{i:02d}_{j:02d}.png")
                    render_sub_overlay(s, layout, png)
                    seg_ov.append((png, round(st, 3), round(en, 3)))
                    acc = nxt

                sp_out = os.path.join(clean_tmp, f"seg_ready_{i:02d}.mp4")
                cmd_s = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", src]
                for png, _, _ in seg_ov:
                    cmd_s += ["-i", png]
                vchain = []
                prev_lbl = "0:v"
                for k, (_, st, en) in enumerate(seg_ov):
                    lbl = f"ov{k}"
                    vchain.append(f"[{prev_lbl}][{k + 1}:v]overlay=0:0:format=auto:enable='between(t,{st:.3f},{en:.3f})'[{lbl}]")
                    prev_lbl = lbl
                is_last = (i == len(clips) - 1)
                fade_d = min(0.85, max(0.2, seg_d * 0.25))
                fade_st = max(0.0, seg_d - fade_d)
                v_final = prev_lbl
                if is_last:
                    vchain.append(f"[{prev_lbl}]fade=t=out:st={fade_st:.3f}:d={fade_d:.3f}[vfinal]")
                    v_final = "vfinal"
                afc = "[0:a]afade=t=in:st=0:d=0.012"
                if is_last:
                    afc += f",afade=t=out:st={fade_st:.3f}:d={fade_d:.3f}"
                else:
                    afc += f",afade=t=out:st={max(0.0, seg_d - 0.025):.3f}:d=0.025"
                afc += "[afinal]"
                fc = (";".join(vchain) + ";" if vchain else "") + afc
                cmd_s += ["-filter_complex", fc]
                cmd_s += ["-map", f"[{v_final}]" if ":" not in v_final else v_final, "-map", "[afinal]"]
                cmd_s += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2", sp_out]
                subprocess.run(cmd_s, check=True, capture_output=True, timeout=300, creationflags=NO_WIN)
                prepared.append(sp_out)
                seg_durs.append(_vid_dur(sp_out))

            n_in = len(prepared)
            if lesson_meta.get("transition_style") == "dissolve" and n_in >= 2:
                # （可选）纯 dissolve 交叉叠化模式
                trans = [("dissolve", 0.85)]
                for i in range(1, len(clips)):
                    prev_c = clips[i - 1]
                    cur_c = clips[i]
                    trans.append(("dissolve", 0.75 if (prev_c.get("is_bridge") or cur_c.get("is_bridge")) else 0.65))
                cmd_x = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
                for p in prepared:
                    cmd_x += ["-i", p]
                fc_parts = []
                for k in range(n_in):
                    fc_parts.append(f"[{k}:v]fps=24,format=yuv420p,setsar=1,settb=AVTB,setpts=PTS-STARTPTS[v{k}]")
                    fc_parts.append(f"[{k}:a]aresample=44100,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS[a{k}]")
                cur_v, cur_a, cur_d = "v0", "a0", seg_durs[0]
                for k in range(1, n_in):
                    name, t_dur = trans[k - 1]
                    t_dur = min(t_dur, cur_d * 0.3, seg_durs[k] * 0.3)
                    off = max(0.0, cur_d - t_dur)
                    nv, na = f"vx{k}", f"ax{k}"
                    fc_parts.append(f"[{cur_v}][v{k}]xfade=transition={name}:duration={t_dur:.3f}:offset={off:.3f}[{nv}]")
                    fc_parts.append(f"[{cur_a}][a{k}]acrossfade=d={t_dur:.3f}:c1=tri:c2=tri[{na}]")
                    cur_v, cur_a = nv, na
                    cur_d = cur_d + seg_durs[k] - t_dur
                cmd_x += ["-filter_complex", ";".join(fc_parts), "-map", f"[{cur_v}]", "-map", f"[{cur_a}]",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-movflags", "+faststart", out_mp4]
                os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
                subprocess.run(cmd_x, check=True, capture_output=True, timeout=900, creationflags=NO_WIN)
                return out_mp4

            # 默认：干净直切拼接（concat filter 重新编码，A/V 帧精确对齐，无重影无噪点放大无字幕重影）
            cmd_c = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
            for p in prepared:
                cmd_c += ["-i", p]
            fc_c = []
            for k in range(n_in):
                fc_c.append(f"[{k}:v]fps=24,format=yuv420p,setsar=1,settb=AVTB,setpts=PTS-STARTPTS[v{k}]")
                fc_c.append(f"[{k}:a]aresample=44100,aformat=channel_layouts=stereo,asetpts=PTS-STARTPTS[a{k}]")
            cat_in = "".join(f"[v{k}][a{k}]" for k in range(n_in))
            fc_c.append(f"{cat_in}concat=n={n_in}:v=1:a=1[vout][aout]")
            cmd_c += ["-filter_complex", ";".join(fc_c), "-map", "[vout]", "-map", "[aout]",
                      "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                      "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-movflags", "+faststart", out_mp4]
            os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
            subprocess.run(cmd_c, check=True, capture_output=True, timeout=900, creationflags=NO_WIN)
            return out_mp4
        except Exception as e:  # noqa: BLE001
            print("[native_subtitles] 直切合成异常，回退旧版拼接: %s" % str(e)[:200], flush=True)

    # 用 concat filter 重新编码拼接，彻底规避不同编码源/时间基 demuxer concat 产生的音画错位
    joined = os.path.join(clean_tmp, "joined.mp4")
    n_in = len(local_clips)
    cmd_cat = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for cp in local_clips:
        cmd_cat += ["-i", cp]
    cat_parts = "".join(f"[{k}:v][{k}:a]" for k in range(n_in))
    cmd_cat += ["-filter_complex", f"{cat_parts}concat=n={n_in}:v=1:a=1[v][a]",
                "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                "-pix_fmt", "yuv420p", "-r", "24", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", joined]
    subprocess.run(cmd_cat, check=True, capture_output=True, timeout=600, creationflags=NO_WIN)

    # 构建透明 PNG 叠加序列（全屏模式跳过常驻框架层）
    overlays = []
    if not layout.get("clean_fullscreen", True):
        frame_png = os.path.join(clean_tmp, "frame_overlay.png")
        render_frame_overlay(layout, frame_png)
        overlays.append((frame_png, None, None))

    if mode == "magic_glow_bilingual" and with_trailer_title and layout.get("title_overlay_sec"):
        t_png = os.path.join(clean_tmp, "title_overlay.png")
        render_title_overlay(layout, t_png)
        overlays.append((t_png, trailer_dur, trailer_dur + float(layout.get("title_overlay_sec") or 3.0)))

    cur_t = trailer_dur
    for i, c in enumerate(clips):
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", local_clips[i + body_start_idx]],
            capture_output=True, text=True, check=True, timeout=30, creationflags=NO_WIN,
        )
        seg_d = float((probe.stdout or "0").strip() or c.get("dur") or 3.0)
        subs = list(c.get("subs") or [])
        weights = [max(1.0, float(s.get("w") or max(2, len((s.get("en") or "").split())))) for s in subs]
        tot_w = sum(weights) or 1.0
        win_s = cur_t + 0.18
        win_e = max(win_s + 0.4, cur_t + min(seg_d - 0.05, 0.2 + float(c.get("est_speech") or seg_d - 0.5)))
        acc = win_s
        for j, s in enumerate(subs):
            seg = (win_e - win_s) * (weights[j] / tot_w)
            nxt = win_e if j + 1 == len(subs) else acc + seg
            st = cur_t + float(s["start"]) if s.get("start") is not None else acc
            en = cur_t + float(s["end"]) if s.get("end") is not None else nxt
            png = os.path.join(clean_tmp, f"sub_{i:02d}_{j:02d}.png")
            render_sub_overlay(s, layout, png)
            overlays.append((png, round(st, 3), round(en, 3)))
            acc = nxt
        cur_t += seg_d

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", joined]
    for png, _, _ in overlays:
        cmd += ["-i", png]
    parts = []
    prev = "0:v"
    for k, (_, st, en) in enumerate(overlays):
        lbl = f"ov{k}"
        if st is None:
            parts.append(f"[{prev}][{k + 1}:v]overlay=0:0:format=auto[{lbl}]")
        else:
            parts.append(f"[{prev}][{k + 1}:v]overlay=0:0:format=auto:enable='between(t,{st:.3f},{en:.3f})'[{lbl}]")
        prev = lbl
    if overlays:
        fc = ";".join(parts)
        cmd += [
            "-filter_complex", fc, "-map", f"[{prev}]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out_mp4,
        ]
    else:
        cmd += ["-map", "0:v", "-map", "0:a?", "-c", "copy", "-movflags", "+faststart", out_mp4]
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    subprocess.run(cmd, check=True, capture_output=True, timeout=600, creationflags=NO_WIN)
    return out_mp4


# ================================================================== v5 连续声床 + 3 秒快剪合成

def assemble_preview(clips, lesson_meta, out_mp4, workdir=None, width=1280, height=720, with_trailer_title=True, trailer=None, with_transitions=True):
    """v5 原生音画成片合成：
    - 片头：精确 3.0s 全片剧照刷刷刷 → 英文问题卡（native_trailer v4）
    - 音轨：native_audio_mix 母带混音（真实人声区间归一 + 非人声随机配乐压低 + 全片不间断底噪/暖色底乐闪避 + L-cut 声桥）
    - 画面：保留正片每镜完整帧数干净直切（不截断台词尾音），字幕按真实说话区间显示，唇形同步零偏移；
      视频 concat 拼接 + 母带 WAV 一次 AAC 编码（避免每镜反复转码音频与 AAC 帧对齐漂移）。
    带 dub_items 的旧版精确配音任务回退 _assemble_preview_legacy。
    """
    clips = list(clips or [])
    if any(c.get("dub_items") for c in clips):
        return _assemble_preview_legacy(clips, lesson_meta, out_mp4, workdir, width, height, with_trailer_title, trailer, with_transitions)
    if not clips and not trailer:
        return _assemble_preview_legacy(clips, lesson_meta, out_mp4, workdir, width, height, with_trailer_title, trailer, with_transitions)

    layout = dict(lesson_meta.get("layout") or {})
    layout["canvas"] = [int(width), int(height)]
    layout["clean_fullscreen"] = True
    clean_tmp = workdir or tempfile.mkdtemp(prefix="k6_pkg_v5_")
    os.makedirs(clean_tmp, exist_ok=True)

    if lesson_meta.get("no_grade"):
        scale_filter = f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},setsar=1"
    else:
        scale_filter = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},setsar=1,"
            "hqdn3d=1.4:1.4:2.8:2.8,unsharp=5:5:0.60:5:5:0.0,"
            "eq=brightness=0.09:contrast=1.13:saturation=1.28:gamma=1.21,"
            "colorbalance=rs=-0.025:gs=0.005:bs=0.04:rm=-0.02:gm=0.0:bm=0.03:rh=-0.01:gh=0.0:bh=0.015"
        )

    # 0) 片头 3s 快剪 + 提问
    trailer_cp, trailer_dur, trailer_frames = None, 0.0, 0
    trailer_work = os.path.join(clean_tmp, "trailer_build")
    use_trailer = True if trailer is None else bool(trailer)
    if use_trailer and clips:
        book = int(lesson_meta.get("book") or 1)
        no = int(lesson_meta.get("no") or 1)
        q_text = (lesson_meta.get("question") or "").strip()
        if not q_text:
            try:
                import prompt_lib as P  # noqa: PLC0415
                q_text = (P.body_bundle(book, no).get("question") or {}).get("text") or ""
            except Exception:  # noqa: BLE001
                q_text = ""
        trailer_cp, trailer_dur = NT.build_trailer(
            clips, q_text, layout=layout, workdir=trailer_work, width=width, height=height,
            book=book, lesson_no=no, title_en=lesson_meta.get("titleEn") or "",
        )
        trailer_frames = NA.video_nb_frames(trailer_cp, trailer_dur)

    # 1) 逐镜人声分析与成片保留帧数（保留完整视频帧，绝不截断台词尾音）
    infos, seg_frames_list = [], []
    for c in clips:
        br = bool(c.get("is_bridge")) and not (c.get("subs") or [])
        info = NA.analyze_speech(c["path"], is_bridge=br)
        orig_nf = NA.video_nb_frames(c["path"], c.get("dur") or 4.04)
        nf = orig_nf
        if c.get("auto_trim") and (c.get("subs") or []):
            target = float(c.get("dur") or (orig_nf / 24.0))
            last_e = max((e for (_, e) in info.get("core") or []), default=target)
            keep_s = min(orig_nf / 24.0, max(min(2.2, orig_nf / 24.0), min(target, last_e + 0.35)))
            nf = max(24, min(orig_nf, int(round(keep_s * 24))))
        infos.append(info)
        seg_frames_list.append(int(nf))

    # 2) 母带音轨混音（返回每镜字幕的精准时间窗口）
    trailer_wav = os.path.join(trailer_work, "trailer_sound.wav") if trailer_cp else ""
    place = lesson_meta.get("setting") or lesson_meta.get("place") or ""
    master_wav, body_dur, total_sec_est, sub_wins_all = NA.mix_body_and_trailer(
        clips, infos, seg_frames_list, trailer_wav, trailer_frames,
        place=place, book=int(lesson_meta.get("book") or 1), lesson_no=int(lesson_meta.get("no") or 1),
    )

    # 3) 渲染每镜画面（只编码视频流，不编码音频），字幕按真实说话区间烧录
    seg_paths = []
    if trailer_cp:
        seg_paths.append(trailer_cp)
    for i, (c, nf) in enumerate(zip(clips, seg_frames_list)):
        seg_d = nf / 24.0
        subs = list(c.get("subs") or [])
        wins = list(sub_wins_all[i] or [])[:len(subs)]
        while len(wins) < len(subs):
            wins.append((0.1 + len(wins) * 0.8, min(seg_d - 0.05, 0.9 + len(wins) * 0.8)))

        pngs = []
        for j, s in enumerate(subs):
            png = os.path.join(clean_tmp, f"sub_{i:02d}_{j:02d}.png")
            render_sub_overlay(s, layout, png)
            pngs.append(png)

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", c["path"]]
        for p in pngs:
            cmd += ["-i", p]
        vchain = []
        prev_lbl = "0:v"
        for k in range(len(pngs)):
            st, en = wins[k]
            st = max(0.03, min(seg_d - 0.3, float(st)))
            en = max(st + 0.2, min(seg_d - 0.02, float(en)))
            lbl = f"ov{k}"
            vchain.append(f"[{prev_lbl}][{k + 1}:v]overlay=0:0:format=auto:enable='between(t,{st:.3f},{en:.3f})'[{lbl}]")
            prev_lbl = lbl
        is_last = (i == len(clips) - 1)
        if is_last:
            fade_d = min(0.85, seg_d * 0.3)
            fade_st = max(0.0, seg_d - fade_d)
            vchain.append(f"[{prev_lbl}]fade=t=out:st={fade_st:.3f}:d={fade_d:.3f}[vfinal]")
            v_out = "vfinal"
        else:
            v_out = prev_lbl

        pre_fc = f"[0:v]{scale_filter},fps=24,trim=end_frame={int(nf)},setpts=PTS-STARTPTS,format=yuv420p,setsar=1"
        # 把 0:v 预处理接到第一段链路（或直接输出 v_out）
        if vchain:
            first = vchain[0]
            # 将第一个 overlay 的输入从 0:v 换成处理后的 [vbase]
            first = first.replace("[0:v]", "[vbase]", 1)
            vchain[0] = first
            fc = pre_fc + "[vbase];" + ";".join(vchain)
        else:
            fc = pre_fc + f"[{v_out}]" if v_out != "0:v" else pre_fc + "[vfinal]"
            if not vchain and not is_last:
                fc = pre_fc + "[vfinal]"
                v_out = "vfinal"

        sp_out = os.path.join(clean_tmp, f"seg_v_{i:02d}.mp4")
        cmd += [
            "-filter_complex", fc, "-map", f"[{v_out}]", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-level:v", "4.0", "-r", "24", "-video_track_timescale", "24000",
            "-frames:v", str(int(nf)), sp_out,
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=300, creationflags=NO_WIN)
        seg_paths.append(sp_out)

    # 4) 无损拼接视频流 + 母带 WAV 编码一次 AAC
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    exp_frames = sum(seg_frames_list) + trailer_frames
    exp_sec = exp_frames / 24.0

    list_txt = os.path.join(clean_tmp, "concat_v_list.txt")
    with open(list_txt, "w", encoding="utf-8") as f:
        for p in seg_paths:
            rel = os.path.relpath(os.path.abspath(p), os.path.abspath(clean_tmp)).replace("\\", "/")
            f.write("file '%s'\n" % rel.replace("'", "'\\''"))

    ok_copy = False
    try:
        cmd_cat = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", os.path.basename(list_txt),
            "-i", os.path.basename(master_wav) if os.path.dirname(os.path.abspath(master_wav)) == os.path.abspath(clean_tmp) else master_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-t", f"{exp_sec:.4f}", "-movflags", "+faststart", os.path.abspath(out_mp4),
        ]
        subprocess.run(cmd_cat, check=True, capture_output=True, timeout=600, creationflags=NO_WIN, cwd=clean_tmp)
        got_nf = NA.video_nb_frames(out_mp4)
        got_dur = _orig_duration(out_mp4)
        ok_copy = (abs(got_nf - exp_frames) <= 2 and abs(got_dur - exp_sec) < 0.18)
    except Exception:  # noqa: BLE001
        ok_copy = False

    if not ok_copy:
        # 兜底：concat filter 视频再编码一次，确保任意源时间基下帧精确
        n_in = len(seg_paths)
        cmd_c = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        for p in seg_paths:
            cmd_c += ["-i", p]
        cmd_c += ["-i", master_wav]
        fc_c = []
        for k in range(n_in):
            fc_c.append(f"[{k}:v]fps=24,format=yuv420p,setsar=1,settb=AVTB,setpts=PTS-STARTPTS[v{k}]")
        fc_c.append("".join(f"[v{k}]" for k in range(n_in)) + f"concat=n={n_in}:v=1:a=0[vout]")
        cmd_c += ["-filter_complex", ";".join(fc_c), "-map", "[vout]", "-map", f"{n_in}:a:0",
                  "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                  "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                  "-t", f"{exp_sec:.4f}", "-movflags", "+faststart", out_mp4]
        subprocess.run(cmd_c, check=True, capture_output=True, timeout=900, creationflags=NO_WIN)
    return out_mp4
