# -*- coding: utf-8 -*-
"""H3 任务编排进程（脱离 Web 服务独立运行，避免页面/线程被回收时中断）。

用法：python -u h3_worker.py <job_id>

流程：读 h3_jobs.json → 按课文分镜拆镜头 → Kaggle 两段式生成 → 实时下载 →
      本机 ffmpeg 统一画幅/帧率 → 拼接（保留 H3 原生音轨）→ 烧英文字幕 → 出片 → 更新任务。
"""
import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h3_bridge as HB  # noqa: E402
import h3_engine as H  # noqa: E402
import video_bridge as VB  # noqa: E402

OUT_SIZE = (1280, 720)


def _ff(args, timeout=1800):
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg 失败: %s\n%s" % (" ".join(args)[:200], (p.stderr or "")[-600:]))
    return p


def _dur(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    try:
        return float((p.stdout or "0").strip() or 0)
    except ValueError:
        return 0.0


def _probe_wh(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path],
                       capture_output=True, text=True)
    try:
        w, h = (p.stdout or "").strip().split("x")[:2]
        return int(w), int(h)
    except Exception:  # noqa: BLE001
        return 0, 0


def _out_size(aspect="16:9", clips=None):
    is_vert = str(aspect or "16:9").strip() == "9:16"
    # 若输入片段已由 SeedVR2 超分至 1080p，严格保持原生 1080x1920 / 1920x1080，绝不回缩至 720p！
    for src in (clips or {}).values():
        if src and os.path.isfile(str(src)):
            sw, sh = _probe_wh(str(src))
            if min(sw, sh) >= 1000:
                return (1080, 1920) if is_vert else (1920, 1080)
    return (720, 1280) if is_vert else (1280, 720)


def _norm_clip(src, dst, target_sec=None, out_size=OUT_SIZE):
    """统一到目标画幅（1080p 或 720p）/ 24fps，并按分镜时长轻微变速。"""
    w, h = out_size
    vf = ("scale=%d:%d:force_original_aspect_ratio=decrease,"
          "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24" % (w, h, w, h))
    af = None
    src_dur = _dur(src)
    if target_sec and src_dur > 0.3:
        ratio = float(target_sec) / src_dur
        if 0.5 <= ratio <= 2.0 and abs(ratio - 1.0) > 0.02:
            vf += ",setpts=PTS*%.6f" % ratio
            af = "atempo=%.6f" % (1.0 / ratio)
    args = ["ffmpeg", "-y", "-v", "error", "-i", src, "-vf", vf]
    if af:
        args += ["-af", af]
    args += ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", dst]
    _ff(args)


def _srt(plan, clips, path):
    """按实际片段顺序生成英文字幕（H3 原生语音，时间轴按片段累加）。"""
    lines, t0 = [], 0.0
    def fmt(t):
        hh = int(t // 3600); mm = int(t % 3600 // 60); ss = t % 60
        return "%02d:%02d:%06.3f" % (hh, mm, ss)
    idx = 1
    for sc in plan.get("scenes") or []:
        if sc["i"] not in clips:
            continue
        dur = float(sc.get("dur") or 4.0)
        text = (sc.get("text") or "").strip()
        if text:
            lines.append("%d\n%s --> %s\n%s\n" % (idx, fmt(t0 + 0.15), fmt(t0 + max(1.2, dur - 0.15)), text))
            idx += 1
        t0 += dur
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return t0


def _lesson_mp3(plan):
    """课文朗读 mp3（视频音轨可替换成它，避免与 H3 自生成语音叠音）。"""
    book, no = int(plan.get("book") or 1), int(plan.get("lesson") or 1)
    meta = VB.BOOKS.get(book) or {}
    mp3 = os.path.join(VB.ROOT, meta.get("audio") or "audio", "%03d.mp3" % no)
    return mp3 if os.path.exists(mp3) else ""



def _last_frame(src, out_png):
    _ff(["ffmpeg", "-y", "-v", "error", "-sseof", "-0.2", "-i", src, "-vframes", "1", out_png])


def _question_card(plan, src_frame, out_png, dur=3.0, out_size=OUT_SIZE):
    """问题卡/下集预告钩子卡：压暗虚化的末帧 + 标题文字。"""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
    w, h = out_size
    try:
        base = Image.open(src_frame).convert("RGB").resize((w, h)).filter(ImageFilter.GaussianBlur(14))
    except Exception:  # noqa: BLE001
        base = Image.new("RGB", (w, h), (10, 12, 16))
    base = Image.blend(base, Image.new("RGB", (w, h), (8, 10, 14)), 0.74)
    d = ImageDraw.Draw(base)
    txt = str(plan.get("question") or "")
    cn = str(plan.get("questionCn") or "")
    is_cn = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
    try:
        font_sz = int(round(min(w, h) * (0.056 if w < h else 0.054)))
        f_main = ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc" if is_cn else "C:/Windows/Fonts/arialbd.ttf", font_sz)
        f_cn = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", max(20, int(round(font_sz * 0.62))))
    except Exception:  # noqa: BLE001
        f_main = f_cn = ImageFont.load_default()
        font_sz = 36
    # 自动按画幅安全宽度换行，避免长悬念钩子左右裁切
    max_w = int(w * 0.84)
    lines = []
    cur = ""
    for ch in txt:
        cand = cur + ch
        bw = d.textbbox((0, 0), cand, font=f_main)[2]
        if cur and bw > max_w:
            lines.append(cur)
            cur = ch
        else:
            cur = cand
    if cur:
        lines.append(cur)
    line_h = int(font_sz * 1.38)
    y0 = h // 2 - (len(lines) * line_h) // 2
    for li, ln in enumerate(lines[:3]):
        d.text((w // 2, y0 + li * line_h), ln, font=f_main, fill=(248, 250, 252), anchor="mm",
               stroke_width=2, stroke_fill=(18, 21, 28))
    bar_y = y0 + min(3, len(lines)) * line_h - int(font_sz * 0.28)
    if cn and cn != txt:
        d.text((w // 2, bar_y + 34), cn, font=f_cn, fill=(242, 138, 92), anchor="mm")
    d.rectangle([w // 2 - 60, bar_y, w // 2 + 60, bar_y + 4], fill=(242, 138, 92))
    base.save(out_png)
    return out_png


def _card_clip(png, dur, out_mp4):
    _ff(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-t", "%.3f" % dur, "-i", png,
         "-f", "lavfi", "-t", "%.3f" % dur, "-i",
         "anullsrc=channel_layout=stereo:sample_rate=44100",
         "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-r", "24", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-ar", "44100", "-ac", "2", "-shortest", out_mp4])
    return out_mp4


def _append_question_card(plan, joined, work_dir, out_size=OUT_SIZE):
    q = str(plan.get("question") or "").strip()
    if not q:
        return joined
    png = os.path.join(work_dir, "question.png")
    try:
        _last_frame(joined, os.path.join(work_dir, "last.jpg"))
        _question_card(plan, os.path.join(work_dir, "last.jpg"), png, 3.0, out_size=out_size)
    except Exception:  # noqa: BLE001
        _question_card(plan, "", png, 3.0, out_size=out_size)
    card = _card_clip(png, 3.0, os.path.join(work_dir, "question.mp4"))
    lst = os.path.join(work_dir, "concat_q.txt")
    nl = chr(10)
    with open(lst, "w", encoding="utf-8") as f:
        f.write("file '%s'%sfile '%s'%s" % (joined.replace(chr(92), "/"), nl,
                                              card.replace(chr(92), "/"), nl))
    out = os.path.join(work_dir, "joined_q.mp4")
    _ff(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out])
    return out


def assemble(jid, plan, clips):
    import video_render as VR  # noqa: PLC0415
    d = VB._work_dir(jid)
    aspect = str(plan.get("aspect") or "16:9")
    out_size = _out_size(aspect, clips=clips)
    style = str(plan.get("style") or "cn_drama")
    letterbox = bool(plan.get("letterbox", False)) and aspect == "16:9"
    segs = []
    used_subs = []
    t_acc = 0.0
    for sc in plan["scenes"]:
        src = clips.get(sc["i"])
        if not src:
            continue
        dst = os.path.join(d, "seg%02d.mp4" % sc["i"])
        dur = float(sc.get("dur") or 3.5)
        _norm_clip_safe(src, dst, dur or None, out_size=out_size)
        segs.append(dst)
        txt = ""
        if sc.get("speech"):
            txt = str(sc["speech"][0] or "").strip()
        elif plan.get("source") != "drama":
            txt = (sc.get("text") or "").strip()
        if txt:
            has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
            used_subs.append({
                "start": round(t_acc + 0.12, 2),
                "end": round(t_acc + max(1.0, dur - 0.12), 2),
                "cn": txt if has_cjk else "",
                "en": "" if has_cjk else txt,
            })
        t_acc += dur
    if not segs:
        raise RuntimeError("没有可用片段")
    lst = os.path.join(d, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for s in segs:
            f.write("file '%s'\n" % s.replace("\\", "/"))
    joined = os.path.join(d, "joined.mp4")
    _ff(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined])
    joined = _append_question_card(plan, joined, d, out_size=out_size)
    out_mp4 = os.path.join(VB.OUT, "%s_%s.mp4" % (jid, "drama" if plan.get("source") == "drama" else "ai"))
    os.makedirs(VB.OUT, exist_ok=True)
    no_subs = bool(plan.get("no_subtitles"))
    if not no_subs:
        try:
            import video_engine as VE  # noqa: PLC0415
            no_subs = bool(VE.config().get("no_subtitles", False))
        except Exception:  # noqa: BLE001
            no_subs = False
    vf_parts = []
    if letterbox and out_size[0] > out_size[1]:
        active_h = int(round(out_size[0] / 2.39 / 2.0)) * 2
        bar_h = max(0, (out_size[1] - active_h) // 2)
        if bar_h > 4:
            vf_parts.append("drawbox=x=0:y=0:w=iw:h=%d:color=black@1:t=fill,drawbox=x=0:y=ih-%d:w=iw:h=%d:color=black@1:t=fill" % (bar_h, bar_h, bar_h))
    if not no_subs and used_subs:
        ass = os.path.join(d, "subs.ass")
        VR.build_ass(0, used_subs, ass, offset=0.0, play_res=out_size, book_code="AI DRAMA",
                     duration=t_acc, letterbox=letterbox, style=style, show_tag=False, trailer=None)
        esc = os.path.abspath(ass).replace("\\", "/").replace(":", "\\:")
        vf_parts.append("ass='%s'" % esc)
    if vf_parts:
        _ff(["ffmpeg", "-y", "-v", "error", "-i", joined, "-vf", ",".join(vf_parts),
             "-c:v", "libx264", "-crf", "19", "-preset", "veryfast", "-pix_fmt", "yuv420p",
             "-c:a", "copy", "-movflags", "+faststart", out_mp4])
    else:
        _ff(["ffmpeg", "-y", "-v", "error", "-i", joined,
             "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart", out_mp4])
    return out_mp4


def _norm_clip_safe(src, dst, target_sec=None, out_size=OUT_SIZE):
    try:
        _norm_clip(src, dst, target_sec, out_size=out_size)
    except Exception:  # noqa: BLE001
        # 片段没有音轨时补一条静音，保证 concat 参数一致
        w, h = out_size
        vf = ("scale=%d:%d:force_original_aspect_ratio=decrease,"
              "pad=%d:%d:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24" % (w, h, w, h))
        _ff(["ffmpeg", "-y", "-v", "error", "-i", src, "-f", "lavfi", "-i",
             "anullsrc=channel_layout=stereo:sample_rate=44100", "-shortest", "-vf", vf,
             "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
             "-c:a", "aac", "-ar", "44100", "-ac", "2", dst])


def main(jid):
    job = next((j for j in HB._jobs() if j.get("id") == jid), None)
    if not job:
        print("job not found", jid)
        return
    if job.get("project_id") and job.get("episode_id"):
        import drama_store as DS  # noqa: PLC0415
        plan = DS.compile_plan(job["project_id"], job["episode_id"], engine="minimax_h3")
        plan["aspect"] = job.get("aspect") or plan.get("aspect") or "16:9"
        if "letterbox" in job:
            plan["letterbox"] = bool(job["letterbox"])
    else:
        plan = VB._plan_from_prompts(int(job["book"]), int(job["lesson"]),
                                    style=job.get("style"), aspect=job.get("aspect"))
    scenes = plan["scenes"]
    items = []
    for sc in scenes:
        sec = float(sc.get("dur") or 4.0)
        items.append({
            "id": "s%02d" % sc["i"], "prompt": sc["prompt"],
            "width": job["width"], "height": job["height"],
            "length": int(sc.get("frames") or min(int(job["frames"]),
                                                  H._frames_for(min(5.0, max(2.0, sec))))),
            "steps": job["steps"], "seed": (int(job["seed"]) if int(job["seed"]) >= 0 else 42 + sc["i"]),
            "turbo": bool(job.get("turbo")),
        })
    HB._log(jid, "提交 %d 镜头 · %dx%d · %d 帧 · %d 步" % (len(items), job["width"], job["height"],
                                                    items[0]["length"], job["steps"]))
    res = None
    for _try in range(4):
        try:
            res = H.run_batch(items, batch=jid)
            break
        except Exception as _e:  # noqa: BLE001
            HB._log(jid, "提交重试 %d/4：%s" % (_try + 1, str(_e)[:120]))
            time.sleep(20)
    if not res:
        raise RuntimeError("提交 Kaggle 批次失败（Jupyter 通道超时）")
    batch = res["batch"]
    HB._patch(jid, batch=batch, stage="Kaggle 生成中（编码 → 采样）", progress=12)
    last = ""
    while True:
        st = H.batch_status(batch)
        rows = st.get("items") or {}
        done = sum(1 for v in rows.values() if v.get("state") == "done")
        err = sum(1 for v in rows.values() if v.get("state") == "error")
        total = max(1, len(rows) or len(items))
        HB._patch(jid, clips_done=done, progress=12 + int(62 * done / total),
                  stage="生成中 %d/%d（失败 %d）" % (done, total, err))
        tail = (st.get("log_tail") or "").strip()
        if tail and tail != last:
            for ln in tail.splitlines()[-2:]:
                if ln.strip():
                    HB._log(jid, ln.strip())
            last = tail
        if st.get("state") in ("done", "partial", "error"):
            break
        time.sleep(20)
    HB._patch(jid, stage="下载镜头", progress=76)
    clips_dir = os.path.join(VB._work_dir(jid), "clips")
    os.makedirs(clips_dir, exist_ok=True)
    got = H.download_batch(batch, clips_dir)
    clips = {}
    for sc in scenes:
        sid = "s%02d" % sc["i"]
        if sid in got:
            clips[sc["i"]] = got[sid]
    if not clips:
        raise RuntimeError("没有下载到镜头，检查 Kaggle 端日志")
    HB._log(jid, "下载 %d/%d 镜头，开始合成" % (len(clips), len(scenes)))
    HB._patch(jid, stage="统一画幅 / 拼接 / 字幕", progress=84)
    mp4 = assemble(jid, plan, clips)
    HB._patch(jid, state="done", stage="完成", progress=100, mp4=mp4, clips_done=len(clips))
    if job.get("project_id") and job.get("episode_id"):
        try:
            import drama_store as DS  # noqa: PLC0415
            DS.mark_episode_job(job["project_id"], job["episode_id"], "done", job_id=jid, mp4=os.path.basename(mp4))
        except Exception:  # noqa: BLE001
            pass
    HB._log(jid, "成片：%s" % mp4)
    try:
        VB._mail_async(jid, [mp4])
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        if len(sys.argv) > 1:
            HB._patch(sys.argv[1], state="error", stage="失败", error=str(e)[:400])
            HB._log(sys.argv[1], "失败：%s" % str(e)[:300])
        raise
