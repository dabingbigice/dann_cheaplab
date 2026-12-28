# -*- coding: utf-8 -*-
"""短剧成片自动质检与提示词反馈闭环（每集出片后自动运行）。

职责：
1. 检查音视频流完整性（分辨率、帧率、时长误差、H.264/AAC、响度与削波）。
2. 逐镜抽帧计算客观画质指标（跳过 2.39:1 上下黑边避免误判）：
   - 亮度均值 (luma_mean)、p10/p90、暗部死黑占比 (crush_pct: luma < 20)、高光溢出占比 (clip_pct: luma > 240)
   - 色偏检测 (green_cast = G - (R+B)/2)、边缘黑屏比例 (edge_dark_pct)
   - 清晰度梯度能量 (sharpness)、帧间动态差异 (motion_diff, t 与 t+0.4s)
3. 生成质检拼图 `state/qa/<job_id>_strip.jpg` 与 JSON 报告 `state/qa/<job_id>.json`。
4. 根据连续质检结果自动更新 `state/prompt_tuning.json`，驱动下一集提示词与负向词调整：
   - BLACK_SHOT / TOO_DARK / SHADOW_CRUSH -> 开启 exposure_lift + anti_crop + 追加防黑负向词
   - GREEN_CAST -> 开启 anti_color_cast（校正肤色/白平衡）
   - STATIC_SHOT -> 提示增强动作连续描述
   - CLIPPED_HIGHLIGHTS -> 自动收敛/关闭 exposure_lift
   - 连续 2 集亮度达标后自动解除过度提亮，保持画面自然。

命令行：
  python drama_qa.py --audit-all       # 审计 video_jobs.json 中所有已完成剧集
  python drama_qa.py --job <job_id>    # 审计单集
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATE_DIR = os.path.join(HERE, "state")
QA_DIR = os.path.join(STATE_DIR, "qa")
VIDEO_DIR = os.path.join(ROOT, "video")
JOBS_FILE = os.path.join(STATE_DIR, "video_jobs.json")
NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

DEFAULT_TUNING = {
    "version": 1,
    "exposure_lift": False,
    "exposure_level": 0,       # 0=正常, 1=柔和提亮, 2=强力亮光保面部
    "anti_crop": True,
    "calm_camera": True,
    "anti_color_cast": False,
    "extra_negative": [],
    "reasons": [],
    "history": [],             # 最近 12 集 QA 摘要
    "updated_at": "",
}


def tuning_path():
    return os.environ.get("VIDEO_STUDIO_TUNING_FILE") or os.path.join(STATE_DIR, "prompt_tuning.json")


def load_tuning():
    p = tuning_path()
    try:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict):
                out = dict(DEFAULT_TUNING)
                out.update(d)
                out["extra_negative"] = list(out.get("extra_negative") or [])
                out["reasons"] = list(out.get("reasons") or [])
                out["history"] = list(out.get("history") or [])
                return out
    except (OSError, ValueError):
        pass
    return dict(DEFAULT_TUNING)


def _save_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), prefix=".qa-", suffix=".tmp", delete=False) as f:
            tmp = f.name
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _probe_media(path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,channels,sample_rate",
        "-of", "json", path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, creationflags=NO_WIN,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or "")[-200:]}
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), {})
    fmt = data.get("format") or {}
    return {
        "ok": bool(v),
        "duration": float(fmt.get("duration") or 0.0),
        "size": int(fmt.get("size") or 0),
        "v_codec": v.get("codec_name") or "",
        "width": int(v.get("width") or 0),
        "height": int(v.get("height") or 0),
        "fps": v.get("r_frame_rate") or "",
        "has_audio": bool(a),
        "a_codec": a.get("codec_name") or "",
        "sample_rate": int(a.get("sample_rate") or 0),
        "channels": int(a.get("channels") or 0),
    }


def _probe_volume(path):
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", path, "-af", "volumedetect", "-f", "null", "NUL" if os.name == "nt" else "/dev/null"],
        capture_output=True, text=True, timeout=120, creationflags=NO_WIN,
        encoding="utf-8", errors="replace",
    )
    txt = (proc.stderr or "") + (proc.stdout or "")
    m_mean = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", txt)
    m_max = re.search(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", txt)
    return {
        "mean_db": float(m_mean.group(1)) if m_mean else None,
        "max_db": float(m_max.group(1)) if m_max else None,
    }


def _extract_frame(path, t):
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", "%.2f" % max(0.0, t), "-i", path,
         "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, timeout=60, creationflags=NO_WIN,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        return Image.open(io.BytesIO(proc.stdout)).convert("RGB")
    except Exception:  # noqa: BLE001
        return None


def _crop_active(arr, letterbox=False):
    h, w = arr.shape[:2]
    if letterbox and w > h:
        active_h = int(round(w / 2.39 / 2.0)) * 2
        bar = max(0, (h - active_h) // 2) + 4
        if bar * 2 < h - 32:
            arr = arr[bar:-bar, :, :]
    # 裁掉底部字幕区（约 18%）避免白字幕虚高亮度/清晰度指标
    cut_bot = max(16, int(arr.shape[0] * 0.80))
    return arr[:cut_bot, :, :]


def _analyze_shot(path, sc, letterbox=False, total_dur=0.0):
    s0 = float(sc.get("start") or 0.0)
    s1 = float(sc.get("end") or (s0 + float(sc.get("dur") or 3.0)))
    dur = max(0.4, s1 - s0)
    t_mid = min(max(0.1, (s0 + s1) / 2.0), max(0.1, total_dur - 0.15)) if total_dur > 0 else (s0 + s1) / 2.0
    t_b = min(max(0.1, t_mid + min(0.45, dur * 0.2)), max(0.1, total_dur - 0.08)) if total_dur > 0 else t_mid + 0.4
    img_a = _extract_frame(path, t_mid)
    if img_a is None:
        return None, None
    arr_a = _crop_active(np.asarray(img_a, dtype=np.float32), letterbox=letterbox)
    luma = 0.2126 * arr_a[:, :, 0] + 0.7152 * arr_a[:, :, 1] + 0.0722 * arr_a[:, :, 2]
    luma_mean = float(luma.mean())
    p10 = float(np.percentile(luma, 10))
    p90 = float(np.percentile(luma, 90))
    crush_pct = float((luma < 20.0).mean() * 100.0)
    clip_pct = float((luma > 240.0).mean() * 100.0)
    r_m, g_m, b_m = float(arr_a[:, :, 0].mean()), float(arr_a[:, :, 1].mean()), float(arr_a[:, :, 2].mean())
    # 区分「真青绿偏色」（G 压过 R 或明显超过 R/B）与正常暖黄钨丝灯光（R > G > B）
    raw_g_excess = g_m - 0.5 * (r_m + b_m)
    is_warm_amber = (r_m > g_m + 6.0) and (g_m > b_m + 6.0)
    green_cast = 0.0 if (is_warm_amber and g_m < r_m) else raw_g_excess
    cool_cast = b_m - r_m
    # 简明梯度清晰度
    gx = np.abs(np.diff(luma, axis=1)).mean()
    gy = np.abs(np.diff(luma, axis=0)).mean()
    sharp = float(gx + gy)
    # 边缘暗区比例（检查主体偏移/半屏纯黑）
    cw = arr_a.shape[1]
    side_w = max(8, cw // 5)
    left_dark = float((luma[:, :side_w] < 18.0).mean() * 100.0)
    right_dark = float((luma[:, -side_w:] < 18.0).mean() * 100.0)
    # 帧间运动量
    motion_diff = 0.0
    if abs(t_b - t_mid) >= 0.15:
        img_b = _extract_frame(path, t_b)
        if img_b is not None:
            arr_b = _crop_active(np.asarray(img_b, dtype=np.float32), letterbox=letterbox)
            if arr_b.shape == arr_a.shape:
                motion_diff = float(np.abs(arr_b - arr_a).mean())
    metrics = {
        "i": int(sc.get("i", 0)),
        "shot": str(sc.get("shot") or ""),
        "t_mid": round(t_mid, 2),
        "luma_mean": round(luma_mean, 1),
        "p10": round(p10, 1),
        "p90": round(p90, 1),
        "crush_pct": round(crush_pct, 1),
        "clip_pct": round(clip_pct, 1),
        "sharpness": round(sharp, 2),
        "motion_diff": round(motion_diff, 2),
        "rgb_mean": [round(r_m, 1), round(g_m, 1), round(b_m, 1)],
        "green_cast": round(green_cast, 1),
        "cool_cast": round(cool_cast, 1),
        "left_dark_pct": round(left_dark, 1),
        "right_dark_pct": round(right_dark, 1),
    }
    return metrics, img_a


def _save_strip(images, out_jpg):
    if not images:
        return ""
    max_h = 360
    resized = []
    for im in images:
        k = max_h / float(max(1, im.height))
        resized.append(im.resize((max(1, int(im.width * k)), max_h), Image.LANCZOS))
    pad = 6
    total_w = sum(im.width for im in resized) + pad * (len(resized) - 1)
    canvas = Image.new("RGB", (total_w, max_h), (12, 14, 18))
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.width + pad
    os.makedirs(os.path.dirname(out_jpg), exist_ok=True)
    canvas.save(out_jpg, quality=88)
    return out_jpg


def _update_tuning_from_report(report):
    t = load_tuning()
    hist = [h for h in t.get("history") or [] if h.get("job_id") != report["job_id"]]
    hist.append({
        "job_id": report["job_id"],
        "at": report["at"],
        "score": report["score"],
        "avg_luma": report["summary"]["avg_luma"],
        "avg_crush_pct": report["summary"]["avg_crush_pct"],
        "avg_green_cast": report["summary"]["avg_green_cast"],
        "codes": sorted({d["code"] for d in report["defects"]}),
    })
    hist = hist[-12:]
    t["history"] = hist

    codes = {d["code"] for d in report["defects"]}
    reasons = []
    extra_neg = set(t.get("extra_negative") or [])
    level = int(t.get("exposure_level") or 0)

    if "BLACK_SHOT" in codes or "TOO_DARK" in codes:
        level = min(2, max(level, 1) + (1 if report["summary"]["avg_luma"] < 36 else 0))
        t["exposure_lift"] = True
        t["anti_crop"] = True
        t["calm_camera"] = True
        extra_neg.update([
            "pitch black", "underexposed", "crushed shadows", "dark silhouette",
            "obscured face", "black screen", "unreadable dark frame",
        ])
        reasons.append("检测到画面过暗/黑镜（均值 %.1f，死黑 %.1f%%）：已升级亮光保面部与防黑负向词（level=%d）"
                       % (report["summary"]["avg_luma"], report["summary"]["avg_crush_pct"], level))
    elif "SHADOW_CRUSH" in codes:
        level = max(level, 1)
        t["exposure_lift"] = True
        extra_neg.update(["crushed shadows", "muddy black shadows", "underexposed face"])
        reasons.append("检测到暗部死黑偏多（%.1f%%）：保持柔和补光（level=%d）" % (report["summary"]["avg_crush_pct"], level))
    elif "CLIPPED_HIGHLIGHTS" in codes:
        level = max(0, level - 1)
        t["exposure_lift"] = level > 0
        reasons.append("检测到高光过曝：下调曝光补偿至 level=%d" % level)
    elif len(hist) >= 2 and all(h.get("avg_luma", 0) >= 82 and h.get("avg_crush_pct", 100) <= 18 for h in hist[-2:]):
        if level > 0:
            level = max(0, level - 1)
            t["exposure_lift"] = level > 0
            reasons.append("连续 2 集亮度健康（≥82），自动回落曝光补偿至 level=%d" % level)

    if "GREEN_CAST" in codes:
        t["anti_color_cast"] = True
        extra_neg.update(["green tint", "sickly green lighting", "muddy cyan cast"])
        reasons.append("检测到偏绿青色偏（+%.1f）：启用中性肤色与白平衡校正" % report["summary"]["avg_green_cast"])
    elif len(hist) >= 2 and all(abs(h.get("avg_green_cast", 0)) <= 4.0 for h in hist[-2:]):
        t["anti_color_cast"] = False

    if "BLACK_SHOT" in codes or "EDGE_VOID" in codes:
        t["anti_crop"] = True
        extra_neg.update(["cropped head", "cut off face", "face out of frame", "half face at edge", "back of head only"])
        reasons.append("检测到边缘切脸/暗角空屏：强化中心构图与完整头部约束")

    if "STATIC_SHOT" in codes:
        reasons.append("检测到疑似静帧镜头：建议后续增强具体动作动词与背景动态")

    t["exposure_level"] = level
    t["extra_negative"] = sorted(extra_neg)[:20]
    t["reasons"] = reasons[:8]
    t["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_json_atomic(tuning_path(), t)
    return t


def inspect_episode(job, video_path=None, out_dir=None, update_tuning=True):
    """质检单集真实成片并输出 JSON 报告 + 拼图 +（可选）更新 prompt_tuning.json。"""
    jid = str(job.get("id") or "unknown")
    fn = str(job.get("file") or "")
    vp = video_path or (os.path.join(VIDEO_DIR, fn) if fn else "")
    qdir = out_dir or QA_DIR
    os.makedirs(qdir, exist_ok=True)
    if not vp or not os.path.exists(vp):
        return {"ok": False, "job_id": jid, "error": "成片文件不存在: %s" % vp, "score": 0, "defects": []}

    media = _probe_media(vp)
    vol = _probe_volume(vp) if media.get("has_audio") else {"mean_db": None, "max_db": None}
    scenes = (job.get("detail") or {}).get("scenes") or []
    if not scenes:
        dur = media.get("duration") or float(job.get("duration") or 12.0)
        n = max(1, int(job.get("scenes") or 4))
        sd = dur / n
        scenes = [{"i": i, "shot": "shot", "start": i * sd, "end": (i + 1) * sd, "dur": sd} for i in range(n)]

    letterbox = bool(job.get("letterbox", False))
    shot_metrics, strip_imgs = [], []
    for sc in scenes:
        m, im = _analyze_shot(vp, sc, letterbox=letterbox, total_dur=media.get("duration") or 0.0)
        if m is not None:
            shot_metrics.append(m)
            strip_imgs.append(im)

    strip_path = _save_strip(strip_imgs, os.path.join(qdir, jid + "_strip.jpg"))

    defects = []
    # 流媒体与音频检查
    if not media.get("ok") or media.get("width", 0) <= 0:
        defects.append({"level": "error", "code": "BAD_VIDEO", "shot_idx": -1, "msg": "视频流异常或不可读"})
    expected_dur = float(job.get("duration") or 0.0)
    if expected_dur > 0 and abs(media.get("duration", 0.0) - expected_dur) > 0.6:
        defects.append({"level": "warn", "code": "DURATION_MISMATCH", "shot_idx": -1,
                        "msg": "实际时长 %.2fs 与计划 %.2fs 偏差过大" % (media.get("duration", 0.0), expected_dur)})
    if job.get("tts_enabled", True) or job.get("bgm_enabled", True):
        if not media.get("has_audio"):
            defects.append({"level": "warn", "code": "MISSING_AUDIO", "shot_idx": -1, "msg": "成片缺少音轨"})
        elif vol["mean_db"] is not None:
            if vol["mean_db"] < -42.0:
                defects.append({"level": "warn", "code": "SILENT_AUDIO", "shot_idx": -1,
                                "msg": "音轨响度过低（mean=%.1f dB）" % vol["mean_db"]})
            if vol["max_db"] is not None and vol["max_db"] > -0.1:
                defects.append({"level": "warn", "code": "AUDIO_CLIP", "shot_idx": -1,
                                "msg": "音轨接近削波（max=%.1f dB）" % vol["max_db"]})

    # 逐镜画质检查
    for m in shot_metrics:
        si = m["i"]
        if m["luma_mean"] < 14.0 or m["p90"] < 28.0:
            defects.append({"level": "error", "code": "BLACK_SHOT", "shot_idx": si,
                            "msg": "第 %d 镜近似黑屏（luma=%.1f, p90=%.1f, 死黑=%.1f%%）" % (si + 1, m["luma_mean"], m["p90"], m["crush_pct"])})
        elif m["luma_mean"] < 42.0:
            defects.append({"level": "warn", "code": "TOO_DARK", "shot_idx": si,
                            "msg": "第 %d 镜偏暗（luma=%.1f, 死黑=%.1f%%）" % (si + 1, m["luma_mean"], m["crush_pct"])})
        if m["crush_pct"] >= 55.0 and m["luma_mean"] >= 14.0:
            defects.append({"level": "warn", "code": "SHADOW_CRUSH", "shot_idx": si,
                            "msg": "第 %d 镜暗部死黑过多（%.1f%%）" % (si + 1, m["crush_pct"])})
        if m["clip_pct"] >= 20.0:
            defects.append({"level": "warn", "code": "CLIPPED_HIGHLIGHTS", "shot_idx": si,
                            "msg": "第 %d 镜高光过曝（%.1f%%）" % (si + 1, m["clip_pct"])})
        if m["green_cast"] >= 6.0:
            defects.append({"level": "warn", "code": "GREEN_CAST", "shot_idx": si,
                            "msg": "第 %d 镜偏绿/青色偏（+%.1f）" % (si + 1, m["green_cast"])})
        if (m["left_dark_pct"] >= 85.0 or m["right_dark_pct"] >= 85.0) and m["luma_mean"] >= 14.0:
            defects.append({"level": "warn", "code": "EDGE_VOID", "shot_idx": si,
                            "msg": "第 %d 镜单侧大片纯黑，主体可能偏边或裁切" % (si + 1)})
        if m["motion_diff"] > 0 and m["motion_diff"] < 1.2:
            defects.append({"level": "warn", "code": "STATIC_SHOT", "shot_idx": si,
                            "msg": "第 %d 镜几乎静止（帧差 %.2f）" % (si + 1, m["motion_diff"])})

    avg_luma = round(float(np.mean([m["luma_mean"] for m in shot_metrics])), 1) if shot_metrics else 0.0
    avg_crush = round(float(np.mean([m["crush_pct"] for m in shot_metrics])), 1) if shot_metrics else 0.0
    avg_green = round(float(np.mean([m["green_cast"] for m in shot_metrics])), 1) if shot_metrics else 0.0
    avg_motion = round(float(np.mean([m["motion_diff"] for m in shot_metrics])), 2) if shot_metrics else 0.0

    # 评分：仅扣关键缺陷，同类型缺陷封顶以免一镜多报扣成 0
    errors = sum(1 for d in defects if d["level"] == "error")
    warns = sum(1 for d in defects if d["level"] == "warn")
    penalty = min(60, errors * 22) + min(40, warns * 6)
    score = max(0, 100 - penalty)

    report = {
        "ok": errors == 0,
        "job_id": jid,
        "title": str(job.get("custom_title") or ""),
        "style": str(job.get("style") or ""),
        "aspect": str(job.get("aspect") or ""),
        "file": fn,
        "strip": strip_path,
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "score": score,
        "errors": errors,
        "warnings": warns,
        "media": media,
        "audio": vol,
        "summary": {
            "shots": len(shot_metrics),
            "avg_luma": avg_luma,
            "avg_crush_pct": avg_crush,
            "avg_green_cast": avg_green,
            "avg_motion": avg_motion,
        },
        "shots": shot_metrics,
        "defects": defects,
    }
    _save_json_atomic(os.path.join(qdir, jid + ".json"), report)
    if update_tuning:
        report["tuning_after"] = _update_tuning_from_report(report)
    return report


def main():
    ap = argparse.ArgumentParser(description="短剧成片自动质检与提示词调优")
    ap.add_argument("--audit-all", action="store_true", help="质检 video_jobs.json 中所有已完成剧集")
    ap.add_argument("--job", default="", help="只质检指定 job_id")
    ap.add_argument("--no-tune", action="store_true", help="仅出具报告，不更新 prompt_tuning.json")
    args = ap.parse_args()

    if not os.path.exists(JOBS_FILE):
        print("找不到 video_jobs.json")
        return 1
    with open(JOBS_FILE, encoding="utf-8") as f:
        jobs = json.load(f)
    targets = []
    if args.job:
        targets = [j for j in jobs if j.get("id") == args.job]
    elif args.audit_all:
        targets = [j for j in reversed(jobs) if j.get("status") == "succeeded" and j.get("file")]
    else:
        targets = [j for j in jobs if j.get("status") == "succeeded" and j.get("file")][:1]

    if not targets:
        print("没有可质检的成片")
        return 0

    for j in targets:
        rep = inspect_episode(j, update_tuning=not args.no_tune)
        if not rep.get("summary"):
            print("SKIP %s: %s" % (j.get("id"), rep.get("error")))
            continue
        s = rep["summary"]
        codes = ",".join(sorted({d["code"] for d in rep["defects"]})) or "NONE"
        print("[QA] %s | %s | score=%d/100 | luma=%.1f crush=%.1f%% green=%+.1f motion=%.2f | audio=%.1f/%.1fdB | defects=%s"
              % (rep["job_id"], rep["aspect"], rep["score"], s["avg_luma"], s["avg_crush_pct"],
                 s["avg_green_cast"], s["avg_motion"],
                 rep["audio"]["mean_db"] if rep["audio"]["mean_db"] is not None else -99,
                 rep["audio"]["max_db"] if rep["audio"]["max_db"] is not None else -99,
                 codes))
    if not args.no_tune:
        t = load_tuning()
        print("[TUNING] exposure_lift=%s level=%d anti_crop=%s calm_camera=%s anti_color_cast=%s extra_neg=%d"
              % (t["exposure_lift"], t["exposure_level"], t["anti_crop"], t["calm_camera"],
                 t["anti_color_cast"], len(t["extra_negative"])))
        for r in t["reasons"]:
            print("  ->", r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
