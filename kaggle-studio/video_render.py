# -*- coding: utf-8 -*-
"""本地渲染层：把分镜（图片或 AI 片段）+ 课文音频 + 英文字幕 合成电影感 / 短剧成片。

只用 ffmpeg（本机已装，含 libass / libx264）：
  1) 每个分镜 → 目标尺寸（16:9 1280×720 或 9:16 720×1280）/ 25fps 的 .ts
     - AI 片段：等比放大裁切满屏（无两侧细黑边）+ 温和慢动作延展/乒乓循环 + 电影级调色暗角 + 柔边淡入淡出
     - 图片：Ken Burns 推拉 + 电影级调色暗角
  2) concat demuxer 无损拼接
  3) 叠加课文音频（标题卡后延迟入轨）+ 烧录电影感英文字幕（自由剧本无音频亦可成片）
"""
import os
import re
import subprocess

import prompt_lib as P

W, H, FPS = 1280, 720, 25
FONT = "Microsoft YaHei"
FONT_FILE = "C:/Windows/Fonts/msyh.ttc"
NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def target_size(aspect="16:9"):
    return (720, 1280) if str(aspect or "16:9").strip() == "9:16" else (W, H)


def _run(args, timeout=1800):
    proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                          creationflags=NO_WIN, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg 失败：%s" % (proc.stderr or proc.stdout or "")[-500:])
    return proc


def probe_duration(path):
    if not path or not os.path.exists(path):
        return 0.0
    proc = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                           "-of", "csv=p=0", path], capture_output=True, text=True,
                          timeout=60, creationflags=NO_WIN)
    try:
        return float((proc.stdout or "0").strip())
    except ValueError:
        return 0.0


def _ass_time(t):
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return "%d:%02d:%05.2f" % (h, m, s)


def _ass_escape(text):
    return (str(text).replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
            .replace("\r", " ").replace("\n", "\\N"))


def _wrap_text(text, max_chars=58, max_lines=None):
    """均衡断行，防止长英文句子在 libass 中左右截断（绝不丢失末尾单词）。"""
    words = str(text or "").split()
    if not words:
        return ""
    if len(" ".join(words)) <= max_chars:
        return _ass_escape(" ".join(words))
    lines, cur = [], []
    for w in words:
        if cur and len(" ".join(cur + [w])) > max_chars:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [" ".join(lines[max_lines - 1:])]
    # 两行时重新按中点切分，避免出现“第一行超长、第二行只剩一个词”
    if len(lines) == 2:
        full = " ".join(words)
        mid = len(full) // 2
        best, best_diff = len(words) // 2, 9999
        acc = 0
        for i, w in enumerate(words[:-1], 1):
            acc += len(w) + (1 if i > 1 else 0)
            diff = abs(acc - mid)
            if diff < best_diff:
                best_diff, best = diff, i
        lines = [" ".join(words[:best]), " ".join(words[best:])]
    return "\\N".join(_ass_escape(x) for x in lines)


def _wrap_question(text, max_chars=38):
    """把电影预告片结尾抛出的英文听力问题优雅断成 1–3 行居中显示。"""
    return _wrap_text(text, max_chars=max_chars, max_lines=3)


def _wrap_cn(text, max_chars=24, max_lines=2):
    """中文按字断行（中文没有空格，不能复用英文的按词断行）。"""
    s = re.sub(r"\s+", "", str(text or ""))
    if not s:
        return ""
    lines = [s[i:i + max_chars] for i in range(0, len(s), max_chars)]
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        lines[-1] = lines[-1][:max(1, max_chars - 1)] + "…"
    return "\\N".join(_ass_escape(x) for x in lines)


def _hex_to_ass_bgr(hex_color, fallback="&H00FFFFFF"):
    s = str(hex_color or "").strip().lstrip("#")
    if len(s) == 6 and all(ch in "0123456789abcdefABCDEF" for ch in s):
        r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
        return "&H00%02X%02X%02X" % (b, g, r)
    return fallback


def build_ass(lesson_no, lines, path, offset=0.0, play_res=(W, H), book_code="NCE1",
              duration=None, letterbox=False, style="short_drama", show_tag=False, trailer=None,
              subtitle_policy=None):
    """生成电影感 ASS 字幕：
    - 若提供 trailer={text, q_start, q_end, total_dur}，在预告片末尾居中淡入抛出英文听力问题（附半透明暗幕衬底）
    - 正文阶段支持中文字幕（ln.cn）与英文字幕（ln.en）；两者都有时中文在上、英文在下
    - subtitle_policy 可由全局生产策略注入：font_name / font_size_delta / cn_size / en_size /
      primary_color(#RRGGBB) / outline_color(#RRGGBB) / outline / margin_v_delta / margin_v / bold
    """
    sp = subtitle_policy if isinstance(subtitle_policy, dict) else {}
    pw, ph = play_res
    vertical = ph > pw
    font_name = str(sp.get("font_name") or FONT).strip() or FONT
    size_delta = int(round(float(sp.get("font_size_delta") or 0)))
    en_base = 32 if vertical else (26 if letterbox else 28)
    en_size = max(14, min(72, int(sp["en_size"]) if sp.get("en_size") else (en_base + size_delta)))
    cn_base = 34 if vertical else 30
    cn_size = max(16, min(80, int(sp["cn_size"]) if sp.get("cn_size") else (cn_base + size_delta)))
    q_size = 44 if vertical else 48
    tag_size = 20 if vertical else 19
    margin_lr = 48 if vertical else 80
    q_margin_lr = 56 if vertical else 120
    if vertical:
        base_mv = 190
    elif letterbox:
        base_mv = 14
    else:
        base_mv = 48
    mv_delta = int(round(float(sp.get("margin_v_delta") or 0)))
    margin_v = max(8, min(int(ph * 0.45), int(sp["margin_v"]) if sp.get("margin_v") is not None else (base_mv + mv_delta)))
    prim_ass = _hex_to_ass_bgr(sp.get("primary_color"), "&H00FFFFFF")
    out_ass = _hex_to_ass_bgr(sp.get("outline_color"), "&H0010141A")
    outline_w = max(0.5, min(6.0, float(sp["outline"]) if sp.get("outline") is not None else 2.4))
    bold_flag = 1 if sp.get("bold", True) else 0
    acc_r, acc_g, acc_b = P.get_style(style)["accent_rgb"]
    acc_bgr = "&H00%02X%02X%02X" % (acc_b, acc_g, acc_r)
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: %d
PlayResY: %d
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: EN,%s,%d,%s,&H000000FF,%s,&H90000000,0,0,0,0,100,100,0.3,0,1,%.1f,1.4,2,%d,%d,%d,1
Style: TRAILQ,%s,%d,&H00FFFFFF,&H000000FF,&H000A0C12,&H90000000,1,0,0,0,100,100,1.2,0,1,3.0,2.2,5,%d,%d,20,1
Style: TRAILBAR,%s,26,%s,&H000000FF,&H00000000,&H00000000,1,0,0,0,100,100,4,0,1,0,0,5,%d,%d,20,1
Style: TAG,%s,%d,%s,&H000000FF,&H0010141A,&H80000000,1,0,0,0,100,100,2.0,0,1,1.8,0.8,7,36,36,28,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""" % (pw, ph, font_name, en_size, prim_ass, out_ass, max(0.5, outline_w - 0.4), margin_lr, margin_lr, margin_v,
       font_name, q_size, q_margin_lr, q_margin_lr,
       font_name, acc_bgr, q_margin_lr, q_margin_lr,
       font_name, tag_size, acc_bgr)
    cn_styles = (
        "Style: CN,%s,%d,%s,&H000000FF,%s,&H90000000,%d,0,0,0,100,100,0.6,0,1,%.1f,1.6,2,%d,%d,%d,1\n"
        "Style: CN_HI,%s,%d,%s,&H000000FF,%s,&H90000000,%d,0,0,0,100,100,0.6,0,1,%.1f,1.6,2,%d,%d,%d,1\n"
        % (font_name, cn_size, prim_ass, out_ass, bold_flag, outline_w, margin_lr, margin_lr, margin_v,
           font_name, cn_size, prim_ass, out_ass, bold_flag, outline_w, margin_lr, margin_lr, margin_v + en_size + 12)
    )
    head = head.replace("[Events]", cn_styles + "\n[Events]", 1)
    ev = []
    if trailer and trailer.get("text"):
        qs = max(0.0, float(trailer.get("lead_sec") or 1.6))
        qe = max(qs + 1.0, float(trailer.get("total_dur") or (qs + 4.0)) - 0.12)
        wrapped = _wrap_question(trailer["text"], max_chars=24 if vertical else 38)
        # 居中细色线 + 电影预告片大号英文问句，平滑淡入淡出
        ev.append(
            "Dialogue: 2,%s,%s,TRAILQ,,0,0,0,,{\\fad(380,460)}%s"
            % (_ass_time(qs), _ass_time(qe), wrapped)
        )
        bar_y = int(ph * 0.5) - (112 if vertical else 92)
        ev.append(
            "Dialogue: 2,%s,%s,TRAILBAR,,0,0,0,,{\\pos(%d,%d)\\fad(380,460)\\p1}m 0 0 l 92 0 92 3 0 3{\\p0}"
            % (_ass_time(qs), _ass_time(qe), pw // 2, bar_y)
        )
    if show_tag:
        tag_text = ("%s · Lesson %02d" % (book_code, int(lesson_no))) if int(lesson_no or 0) > 0 else book_code
        tag_end = offset + float(duration) if duration and duration > 0 else offset + 3600
        ev.append("Dialogue: 0,%s,%s,TAG,,0,0,0,,%s" % (_ass_time(offset), _ass_time(tag_end), _ass_escape(tag_text)))
    for ln in lines:
        a, b = offset + ln["start"], offset + ln["end"]
        if b - a < 0.25:
            continue
        en = str(ln.get("en") or "").strip()
        cn = str(ln.get("cn") or "").strip()
        if not en and not cn:
            continue
        if en:
            sub_wrapped = _wrap_text(en, max_chars=30 if vertical else 62, max_lines=None)
            ev.append("Dialogue: 0,%s,%s,EN,,0,0,0,,%s" % (_ass_time(a), _ass_time(b), sub_wrapped))
        if cn:
            # 中英双语时中文上移一行，避免与英文重叠
            cn_wrapped = _wrap_cn(cn, max_chars=16 if vertical else 24)
            ev.append("Dialogue: 0,%s,%s,%s,,0,0,0,,%s"
                      % (_ass_time(a), _ass_time(b), "CN_HI" if en else "CN", cn_wrapped))
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(ev) + "\n")
    return path


def _grade_chain(style="short_drama", letterbox=False, size=(W, H)):
    """电影级调色滤镜链（含可选 2.39:1 宽银幕黑边）。"""
    preset = P.get_style(style)
    g = preset.get("grade") or {}
    parts = []
    if g.get("eq"):
        parts.append("eq=%s" % g["eq"])
    if g.get("colorbalance"):
        parts.append("colorbalance=%s" % g["colorbalance"])
    if g.get("vignette"):
        parts.append("vignette=%s" % g["vignette"])
    if letterbox and size[0] > size[1]:
        # 2.39:1 宽银幕比例黑边
        active_h = int(round(size[0] / 2.39 / 2.0)) * 2
        bar_h = max(0, (size[1] - active_h) // 2)
        if bar_h > 4:
            parts.append("drawbox=x=0:y=0:w=iw:h=%d:color=black@1:t=fill" % bar_h)
            parts.append("drawbox=x=0:y=ih-%d:w=iw:h=%d:color=black@1:t=fill" % (bar_h, bar_h))
    return ",".join(parts)


# ------------------------------------------------------------------ 卡片

def frame_at(video, at, out_jpg):
    """从成片/片段里取一帧当背景（片头卡用真实画面，避免首帧纯黑）。"""
    try:
        _run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "%.2f" % max(0.0, float(at)),
              "-i", video, "-frames:v", "1", "-q:v", "2", out_jpg])
        return out_jpg
    except Exception:  # noqa: BLE001
        return None


def title_card(lesson, out_png, kind="title", size=(W, H), style="short_drama", bg=None):
    """用 PIL 画电影海报感片头卡 / 片尾卡（适配 16:9 与 9:16、全部册别与自由剧本）。"""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    cw, ch = size
    vertical = ch > cw
    preset = P.get_style(style)
    acc = tuple(preset["accent_rgb"])

    img = None
    if bg and os.path.exists(str(bg)):
        try:
            from PIL import ImageEnhance, ImageFilter  # noqa: PLC0415
            base = Image.open(bg).convert("RGB")
            k = max(cw / base.width, ch / base.height)
            base = base.resize((max(1, int(base.width * k)), max(1, int(base.height * k))), Image.LANCZOS)
            left = max(0, (base.width - cw) // 2)
            top = max(0, (base.height - ch) // 2)
            base = base.crop((left, top, left + cw, top + ch))
            base = base.filter(ImageFilter.GaussianBlur(4))
            img = ImageEnhance.Brightness(base).enhance(0.46)
        except Exception:  # noqa: BLE001
            img = None
    if img is None:
        img = Image.new("RGB", (cw, ch), (8, 10, 16))
    d = ImageDraw.Draw(img, "RGBA")
    if bg and os.path.exists(str(bg)):
        d.rectangle([0, int(ch * 0.42), cw, ch], fill=(0, 0, 0, 120))
    for y in range(ch if img.getpixel((0, 0)) == (8, 10, 16) else 0):
        k = y / max(1, ch - 1)
        # 深邃影院暗蓝黑 → 暖灰暗底
        r = int(8 + 14 * k + (acc[0] - 120) * 0.04 * (1 - abs(k - 0.5) * 2))
        g = int(10 + 18 * k + (acc[1] - 120) * 0.03 * (1 - abs(k - 0.5) * 2))
        b = int(16 + 26 * k)
        d.line([(0, y), (cw, y)], fill=(max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))))

    # 电影感上下细线与侧边强调条
    pad_x = 64 if vertical else 108
    cy = ch // 2
    bar_top = cy - (180 if vertical else 118)
    bar_bot = cy + (180 if vertical else 124)
    d.rectangle([pad_x, bar_top, pad_x + 7, bar_bot], fill=acc)
    d.line([(pad_x, 56), (cw - pad_x, 56)], fill=(45, 58, 78), width=1)
    d.line([(pad_x, ch - 56), (cw - pad_x, ch - 56)], fill=(45, 58, 78), width=1)

    def font(size_px, bold=False):
        try:
            return ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc" if bold else FONT_FILE, size_px)
        except Exception:  # noqa: BLE001
            return ImageFont.load_default()

    def put(xy, text, size_px, fill, bold=False):
        d.text(xy, str(text or ""), font=font(size_px, bold), fill=fill)

    tx = pad_x + 30
    book_name = lesson.get("book") or "新概念英语"
    book_code = lesson.get("book_code") or "NCE"
    book_sub = lesson.get("sub") or preset["name"]
    no = int(lesson.get("no") or 0)
    title_en = str(lesson.get("titleEn") or "").strip()
    title_cn = str(lesson.get("titleCn") or "").strip()

    if kind == "title":
        eyebrow = ("%s · %s" % (book_name, preset["name"])) if no > 0 else ("AI SHORT DRAMA · %s" % preset["name"])
        headline = ("LESSON %02d" % no) if no > 0 else (title_en or "CINEMATIC SHORT")
        put((tx, bar_top + 4), eyebrow, 22 if vertical else 24, (158, 178, 206))
        put((tx, bar_top + (42 if vertical else 44)), headline, 56 if vertical else 66, (250, 252, 255), True)
        if no > 0:
            put((tx, bar_top + (116 if vertical else 128)), title_en[:46], 30 if vertical else 34, (226, 234, 245))
            if title_cn:
                put((tx, bar_top + (164 if vertical else 178)), title_cn[:28], 26 if vertical else 29, acc)
            put((tx, bar_bot - 20), book_sub, 18 if vertical else 19, (112, 130, 158))
        else:
            if title_cn:
                put((tx, bar_top + (120 if vertical else 132)), title_cn[:28], 28 if vertical else 32, acc)
            put((tx, bar_bot - 20), book_sub, 18 if vertical else 19, (112, 130, 158))
    else:
        head_end = ("%s · Lesson %02d" % (book_code, no)) if no > 0 else (title_en or "THE END")
        put((tx, bar_top + 16), head_end, 44 if vertical else 48, (250, 252, 255), True)
        if no > 0 and title_en:
            put((tx, bar_top + 86), title_en[:46], 26 if vertical else 28, (206, 218, 234))
        put((tx, bar_top + (132 if vertical else 136)),
            "学习完成 · 建议跟读复述一遍" if no > 0 else "FIN · AI 电影短剧工坊",
            22 if vertical else 24, acc)
        put((tx, bar_bot - 20), "8799 · Kaggle AI 视频工坊 · %s" % preset["name"], 17, (100, 118, 145))

    img.save(out_png, quality=95)
    return out_png


# ------------------------------------------------------------------ 片段

def _trailer_dim_filter(dim_start, total_dur):
    """预告片末尾抛出听力问题时，轻度压暗画面并收黑切入正文（保留电影预告画面细节）。"""
    if dim_start is None or total_dur <= 0.5:
        return ""
    ds = max(0.0, float(dim_start))
    fade_out_st = max(0.2, float(total_dur) - 0.50)
    # 提问瞬间轻度压暗（约 -0.10），既突出居中大号问句又保留预告片画面质感，末尾 0.5s 柔和落黑
    return (
        "eq=brightness='-0.10*clip((t-%.2f)/0.45,0,1)':eval=frame,"
        "fade=t=in:st=0:d=0.40,fade=t=out:st=%.3f:d=0.50"
        % (ds, fade_out_st)
    )


def image_segment(img, dur, out_ts, direction="in", size=(W, H), fps=FPS, crop=0.0,
                  style="short_drama", letterbox=False, grade=True, dim_at=None):
    """图片 → 电影感推拉镜头片段。direction: in / out / left / right。dim_at 非空时为预告片压暗模式。"""
    frames = max(2, int(round(dur * fps)))
    sw, sh = size
    big_w, big_h = sw * 2, sh * 2
    if direction == "in":
        z = "min(1.0+0.0011*on,1.14)"
        x, y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    elif direction == "out":
        z = "max(1.14-0.0011*on,1.0)"
        x, y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    elif direction == "left":
        z = "1.10"
        x, y = "(iw-iw/zoom)*(on/%d)" % max(1, frames - 1), "ih/2-(ih/zoom/2)"
    else:  # right
        z = "1.10"
        x, y = "(iw-iw/zoom)*(1-on/%d)" % max(1, frames - 1), "ih/2-(ih/zoom/2)"
    parts = []
    if crop and crop > 0:
        parts.append("crop=iw:ih*%.4f:0:0" % (1.0 - float(crop)))
    parts.append("scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d" % (big_w, big_h, big_w, big_h))
    parts.append("zoompan=z='%s':x='%s':y='%s':d=%d:s=%dx%d:fps=%d" % (z, x, y, frames, sw, sh, fps))
    if grade:
        gc = _grade_chain(style=style, letterbox=letterbox, size=size)
        if gc:
            parts.append(gc)
        if dim_at is not None:
            parts.append(_trailer_dim_filter(dim_at, dur))
        elif dur >= 1.2:
            parts.append("fade=t=in:st=0:d=0.18,fade=t=out:st=%.3f:d=0.18" % max(0.2, dur - 0.18))
    parts.append("setsar=1,format=yuv420p")
    _run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", img, "-t", "%.3f" % dur,
          "-vf", ",".join(parts), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
          "-pix_fmt", "yuv420p", "-r", str(fps), out_ts])
    return out_ts


def _probe_clip_stats(clip, dur=0.0):
    """快速测量原始云端片段平均亮度与 RGB 均值（用于自适应提亮与去青绿偏色）。"""
    try:
        t = min(max(0.2, float(dur or 1.0) * 0.45), max(0.2, float(dur or 1.0) - 0.1)) if dur > 0 else 0.5
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", "%.2f" % t, "-i", clip,
             "-frames:v", "1", "-vf", "scale=64:-1,format=rgb24",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, timeout=30, creationflags=NO_WIN,
        )
        if proc.returncode == 0 and proc.stdout and len(proc.stdout) >= 3:
            raw = proc.stdout
            n = len(raw) // 3
            r = sum(raw[0::3]) / float(n)
            g = sum(raw[1::3]) / float(n)
            b = sum(raw[2::3]) / float(n)
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            return {"luma": luma, "r": r, "g": g, "b": b, "green_cast": g - 0.5 * (r + b)}
    except Exception:  # noqa: BLE001
        pass
    return None


def _auto_exposure_filter(stats):
    """对偏暗或偏绿青的原始 AI 片段做温和自适应校正（不爆高光、亮片不动）。"""
    if not stats:
        return ""
    mean_luma = stats.get("luma")
    gc = float(stats.get("green_cast") or 0.0)
    parts = []
    if mean_luma is not None and 4.0 <= mean_luma < 72.0:
        if mean_luma < 26.0:
            parts.append("eq=gamma=1.38:brightness=0.055:contrast=1.05")
        elif mean_luma < 44.0:
            parts.append("eq=gamma=1.28:brightness=0.035:contrast=1.04")
        else:
            parts.append("eq=gamma=1.15:brightness=0.02")
    # 针对 Wan2.2 T4 fp16 常见的青绿偏色（Ep2 +10.3 / Ep4 +14.1）做温和白平衡拉回
    if gc >= 5.0:
        strength = min(0.14, (gc - 3.0) * 0.01)
        parts.append("colorbalance=gm=%.3f:gs=%.3f:gh=%.3f:rm=%.3f:bm=%.3f"
                     % (-strength, -strength * 0.8, -strength * 0.7, strength * 0.45, -strength * 0.35))
    return ",".join(parts)


def clip_segment(clip, dur, out_ts, size=(W, H), fps=FPS, style="short_drama",
                 letterbox=False, grade=True, dim_at=None, fade_in=True, fade_out=True,
                 present_dur=None):
    """AI 片段 → 等比满屏裁切 + 慢动作延展 + 调色暗角。

    present_dur 指定时：叙事部分最多慢放 1.62x，多出的转场重叠尾巴用末帧定格补足，绝不乒乓倒放。
    fade_in / fade_out 控制首尾黑场：开启 xfade 转场衔接时中间片段关闭边缘黑场，避免频闪。
    """
    sw, sh = size
    d = probe_duration(clip)
    base = clip
    slow_factor = 1.0
    tpad_sec = 0.0
    if present_dur is not None:
        target = float(present_dur)
        if d > 0:
            if target >= d:
                slow_factor = min(1.62, target / d)
            else:
                slow_factor = 1.0
            after = d * slow_factor
            if dur > after + 0.01:
                tpad_sec = dur - after
        elif dur > 0:
            tpad_sec = 0.0
    else:
        max_slow = 1.85 if dim_at is not None else 1.65
        if d > 0 and dur > d:
            ratio = dur / d
            if ratio <= max_slow:
                slow_factor = ratio
            else:
                slow_factor = 1.0
                base = out_ts + ".base.mp4"
                _run(["ffmpeg", "-y", "-loglevel", "error", "-i", clip, "-filter_complex",
                      "[0:v]split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0[v]",
                      "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "veryfast",
                      "-crf", "18", "-pix_fmt", "yuv420p", base])
    parts = []
    if slow_factor > 1.01:
        parts.append("setpts=%.4f*PTS" % slow_factor)
    if tpad_sec > 0.01:
        parts.append("tpad=stop_mode=clone:stop_duration=%.3f" % tpad_sec)
    parts.append("scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d" % (sw, sh, sw, sh))
    parts.append("setsar=1,fps=%d" % fps)
    if grade:
        auto_eq = _auto_exposure_filter(_probe_clip_stats(base, d))
        if auto_eq:
            parts.append(auto_eq)
        gc = _grade_chain(style=style, letterbox=letterbox, size=size)
        if gc:
            parts.append(gc)
        if dim_at is not None:
            parts.append(_trailer_dim_filter(dim_at, dur))
        else:
            if fade_in and dur >= 1.2:
                parts.append("fade=t=in:st=0:d=0.18")
            if fade_out and dur >= 1.2:
                parts.append("fade=t=out:st=%.3f:d=0.20" % max(0.2, dur - 0.20))
    parts.append("format=yuv420p")
    _run(["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "-1", "-i", base,
          "-t", "%.3f" % dur, "-vf", ",".join(parts), "-an", "-c:v", "libx264",
          "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(fps), out_ts])
    if base != clip and os.path.exists(base):
        try:
            os.remove(base)
        except OSError:
            pass
    return out_ts


def concat(segments, out_ts):
    lst = out_ts + ".txt"
    with open(lst, "w", encoding="utf-8") as f:
        for s in segments:
            f.write("file '%s'\n" % os.path.abspath(s).replace("\\", "/"))
    _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
          "-c", "copy", out_ts])
    return out_ts


_XFADE_NAMES = {
    "fade", "dissolve", "fadeblack", "fadewhite", "wipeleft", "wiperight",
    "slideleft", "smoothleft", "circleopen",
}


def concat_transitions(segments, out_mp4, present_durs=None, trans_specs=None, size=(W, H), fps=FPS):
    """带过渡动画（叠化/过黑/闪白/推入等）无缝拼接片段，保证成片总时长 == sum(present_durs)。

    约定：第 k 段输入素材长度 = D_k + t_k（t_k 为与下一段重叠的转场时长，末段 t=0）；
    第 k 次 xfade 的 offset = sum(D_0..D_k)，duration = t_k。
    这样过渡重叠只消耗每段多渲染的尾巴，不吞掉叙事内容，音频与字幕零漂移。
    trans_specs: 长度与 segments 相同，第 k 项为 (transition_name, dur) 或 None。
    """
    n = len(segments)
    if n <= 1 or not trans_specs or not present_durs:
        return concat(segments, out_mp4)
    has_any = any(ts and float(ts[1]) > 0.05 for ts in trans_specs[:-1])
    if not has_any:
        return concat(segments, out_mp4)

    args = ["ffmpeg", "-y", "-loglevel", "error"]
    for s in segments:
        args += ["-i", s]
    chains = []
    for k in range(n):
        chains.append("[%d:v]settb=AVTB,fps=%d,format=yuv420p[v%d]" % (k, fps, k))

    # 逐次 xfade：连接前 k+1 段累计输出与第 k+1 段输入
    prev_label = "v0"
    acc_present = float(present_durs[0])
    for k in range(n - 1):
        spec = trans_specs[k]
        tname, tdur = ("fade", 0.4) if not spec else spec
        tname = tname if tname in _XFADE_NAMES else "fade"
        tdur = max(0.05, min(float(tdur or 0.4), float(present_durs[k + 1]) * 0.5))
        if tdur <= 0.05:
            # 极短直接过 0.05s fade 避免 xfade duration 过小
            tdur = 0.05
        offset = max(0.05, acc_present)
        out_label = "vout" if k == n - 2 else "vx%d" % k
        chains.append(
            "[%s][v%d]xfade=transition=%s:duration=%.3f:offset=%.3f[%s]"
            % (prev_label, k + 1, tname, tdur, offset, out_label)
        )
        prev_label = out_label
        acc_present += float(present_durs[k + 1])

    args += ["-filter_complex", ";".join(chains), "-map", "[vout]", "-an",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
             "-pix_fmt", "yuv420p", "-r", str(fps), out_mp4]
    _run(args, timeout=3600)
    return out_mp4


def mux(video_ts, audio, ass_path, out_mp4, audio_delay=0.0, audio_start=0.0,
        total=None, crf=19, trailer=None):
    """合成音视频与字幕。

    trailer={q_start, q_end, lead_sec, total_dur} 时：
      1) 预告片阶段只播听前听力问题原声（严禁混入 Lesson X、标题或引导语），并叠加柔和低频电影氛围铺底
      2) 预告片结束后无缝接入纯正文音频（atrim=start=audio_start）
    """
    args = ["ffmpeg", "-y", "-loglevel", "error", "-i", video_ts]
    has_ass = bool(ass_path and os.path.exists(ass_path))
    vf = ("ass='%s'" % os.path.abspath(ass_path).replace("\\", "/").replace(":", "\\:")) if has_ass else None
    if audio and os.path.exists(audio):
        if trailer and float(trailer.get("total_dur") or 0) > 0 and float(trailer.get("q_end") or 0) > float(trailer.get("q_start") or 0):
            qs = float(trailer["q_start"])
            qe = float(trailer["q_end"])
            qd = max(0.5, qe - qs)
            lead = max(0.0, float(trailer.get("lead_sec") or 1.6))
            lead_ms = int(round(lead * 1000))
            td = float(trailer["total_dur"])
            q_fade_out = max(0.05, qd - 0.16)
            swell_dur = min(td, lead + 1.8)
            swell_out = max(0.2, swell_dur - 0.9)
            fc = (
                "[1:a]asplit=2[aq_src][ab_src];"
                "[aq_src]atrim=start=%.3f:end=%.3f,asetpts=PTS-STARTPTS,"
                "afade=t=in:st=0:d=0.10,afade=t=out:st=%.3f:d=0.16,"
                "adelay=%d|%d,apad=whole_dur=%.3f,atrim=0:%.3f,asetpts=PTS-STARTPTS,"
                "aformat=sample_rates=44100:channel_layouts=stereo[aq];"
                "aevalsrc=0.055*sin(2*PI*55*t)+0.032*sin(2*PI*82.4*t):s=44100:d=%.3f,"
                "lowpass=f=180,afade=t=in:st=0:d=0.75,afade=t=out:st=%.3f:d=0.90,"
                "apad=whole_dur=%.3f,atrim=0:%.3f,asetpts=PTS-STARTPTS,"
                "aformat=sample_rates=44100:channel_layouts=stereo[drone];"
                "[aq][drone]amix=inputs=2:duration=first:normalize=0:dropout_transition=0,"
                "atrim=0:%.3f,asetpts=PTS-STARTPTS[atrail];"
                "[ab_src]atrim=start=%.3f,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.12,"
                "aformat=sample_rates=44100:channel_layouts=stereo,apad[abody];"
                "[atrail][abody]concat=n=2:v=0:a=1[a]"
                % (qs, qe, q_fade_out, lead_ms, lead_ms, td, td,
                   swell_dur, swell_out, td, td, td,
                   max(0.0, float(audio_start or 0.0)))
            )
            args += ["-i", audio, "-filter_complex", fc,
                     "-map", "0:v", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
        else:
            chain = []
            if audio_start and float(audio_start) > 0.01:
                chain.append("atrim=start=%.3f,asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.10" % float(audio_start))
            if audio_delay and float(audio_delay) > 0.01:
                ms = int(float(audio_delay) * 1000)
                chain.append("adelay=%d|%d" % (ms, ms))
            chain.append("apad")
            args += ["-i", audio, "-filter_complex", "[1:a]%s[a]" % ",".join(chain),
                     "-map", "0:v", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
        if vf:
            args += ["-vf", vf + ",format=yuv420p"]
        else:
            args += ["-vf", "format=yuv420p"]
    else:
        if vf:
            args += ["-vf", vf]
        args += ["-an"]
    if total:
        args += ["-t", "%.3f" % total]
    args += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
             "-profile:v", "high", "-level", "4.0",
             "-movflags", "+faststart", out_mp4]
    _run(args)
    return out_mp4


def poster(mp4, out_jpg, at=6.0):
    dur = probe_duration(mp4)
    if dur > 0:
        at = min(max(0.5, at), max(0.5, dur - 0.5))
    _run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "%.2f" % at, "-i", mp4,
          "-frames:v", "1", "-q:v", "3", out_jpg])
    return out_jpg
