# -*- coding: utf-8 -*-
"""视频工坊 · MiniMax-H3（ComfyUI on Kaggle）接入层。

- 部署/保活/状态：转发给 h3_engine（Jupyter Proxy 直连，网页版 Notebook）
- 生成：按课文分镜（prompt_lib 的镜头提示词）拆成 H3 批次，两段式执行
- 成片：下载镜头后用 video_bridge._assemble 走既有的调色 / 拼接 / 课文音频 / 英文字幕
"""
import os
import threading
import time
import traceback

import h3_engine as H
import prompt_lib as P
import video_bridge as VB

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "state")
JOBS_PATH = os.path.join(STATE, "h3_jobs.json")
_LOCK = threading.RLock()


def _jload(path, default):
    try:
        import json
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def _jsave(path, obj):
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _jobs():
    return _jload(JOBS_PATH, [])


def _patch(jid, **kw):
    with _LOCK:
        items = _jobs()
        job = next((j for j in items if j.get("id") == jid), None)
        if job:
            job.update(kw)
        _jsave(JOBS_PATH, items[-60:])


def _log(jid, msg):
    with _LOCK:
        items = _jobs()
        job = next((j for j in items if j.get("id") == jid), None)
        if not job:
            return
        job["logs"] = (job.get("logs") or [])[-80:] + ["[%s] %s" % (time.strftime("%H:%M:%S"), msg)]
        _jsave(JOBS_PATH, items[-60:])


def status():
    cfg = H.config()
    st = H.J.status()
    ka = H.keepalive_status()
    ready = {"ok": False, "detail": ""}
    if st.get("online"):
        try:
            ready = H.server_ready(timeout=20)
        except Exception as e:  # noqa: BLE001
            ready = {"ok": False, "detail": str(e)[:120]}
    # 同步检查无头 Kaggle API 通道的 minimax_h3_comfy 任务（不依赖 Jupyter URL）
    hl_jobs = []
    try:
        for j in VB.jobs():
            if j.get("strategy") in ("minimax_h3_comfy", "minimax_h3_medium"):
                hl_jobs.append({
                    "id": j.get("id") or "",
                    "title": j.get("custom_title") or j.get("id") or "",
                    "status": j.get("status") or "",
                    "stage": j.get("stage") or "",
                    "progress": int(j.get("progress") or 0),
                    "account": j.get("account_username") or j.get("account_id") or "",
                    "slug": j.get("video_slug") or "",
                    "created_at": j.get("created_at") or "",
                    "remote_sync_at": j.get("remote_sync_at") or "",
                    "duration": j.get("duration") or 0,
                    "file": j.get("file") or "",
                })
    except Exception:  # noqa: BLE001
        hl_jobs = []
    hl_active = next((x for x in hl_jobs if x["status"] in ("queued", "running")), None)
    return {
        "checked_at": time.strftime("%H:%M:%S"),
        "jupyter": {k: v for k, v in st.items() if k != "masked_url"},
        "comfy": ready,
        "keepalive": ka,
        "config": cfg,
        "headless": {
            "active": hl_active,
            "recent": hl_jobs[:6],
        },
        "jobs": _jobs()[-8:],
    }


def deploy():
    """一键引导：装 ComfyUI + 下 GGUF 权重 + 起服务；完成后自动开始保活。"""
    res = H.bootstrap()
    H.keepalive_start()
    return res


def restart():
    H.push_scripts()
    res = H.restart_server()
    if res.get("ok"):
        H.keepalive_start()
    return res


def keepalive(on=True):
    return H.keepalive_start() if on else H.keepalive_stop()


def boot_status():
    return H.boot_status()


def set_config(patch):
    return H.set_config(patch or {})


def submit_drama(project_id, episode_id, style=None, aspect=None, width=None, height=None,
                 frames=None, steps=None, seed=-1, turbo=False, letterbox=None):
    """提交通用短剧分集到 MiniMax-H3（ComfyUI on Kaggle T4×2）。"""
    import drama_store as DS  # noqa: PLC0415
    st = H.J.status(timeout=6)
    if not st.get("online"):
        return {"ok": False, "err": "Kaggle 会话未在线，无法提交 H3 短剧：%s（请先在「⚡ Jupyter 直连通道」粘贴 Proxy URL 并连接）"
                                    % (st.get("err") or "无法连接 Jupyter")}
    cfg = H.config()
    plan = DS.compile_plan(project_id, episode_id, engine="minimax_h3")
    scenes = plan.get("scenes") or []
    if not scenes:
        return {"ok": False, "err": "该分集没有分镜，请先添加镜头"}
    eff_aspect = "9:16" if str(aspect or plan.get("aspect") or "16:9") == "9:16" else "16:9"
    eff_w = int(width or (384 if eff_aspect == "9:16" else cfg["width"]))
    eff_h = int(height or (640 if eff_aspect == "9:16" else cfg["height"]))
    jid = "h3_%s_%s" % (time.strftime("%m%d_%H%M%S"), plan.get("episode_code") or "DRAMA")
    job = {
        "id": jid, "book": 0, "lesson": int(plan.get("lesson") or 1),
        "project_id": project_id, "episode_id": episode_id, "episode_code": plan.get("episode_code") or "",
        "title": plan.get("titleCn") or plan.get("titleEn") or "AI 短剧",
        "style": style or plan.get("style") or cfg.get("style"),
        "engine": "minimax_h3", "source": "drama",
        "aspect": eff_aspect, "state": "running", "stage": "提交 Kaggle H3 短剧批次", "progress": 5,
        "clips_total": len(scenes), "clips_done": 0, "mp4": "", "batch": "",
        "width": eff_w, "height": eff_h,
        "frames": int(frames or H._frames_for(cfg["clip_sec"])), "steps": int(steps or cfg["steps"]),
        "keep_audio": True,
        "seed": int(seed), "turbo": bool(turbo),
        "letterbox": bool(plan.get("letterbox") if letterbox is None else letterbox),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "logs": [],
    }
    with _LOCK:
        items = _jobs()
        items.append(job)
        _jsave(JOBS_PATH, items[-60:])
    DS.mark_episode_job(project_id, episode_id, "running", job_id=jid)
    _spawn_worker(jid)
    return {"ok": True, "job": jid}


def submit_lesson(book=1, no=1, style=None, aspect="16:9", width=None, height=None,
                  frames=None, steps=None, seed=-1, turbo=False, letterbox=False):
    # 先确认 Kaggle 会话在线：否则会创建一个永远卡在 running 的僵尸任务（以前就是这样）
    st = H.J.status(timeout=6)
    if not st.get("online"):
        return {"ok": False, "err": "Kaggle 会话未在线，无法提交：%s（请先在「⚡ Jupyter 直连通道」粘贴 Proxy URL 并连接）"
                                    % (st.get("err") or "无法连接 Jupyter")}
    cfg = H.config()
    plan = VB._plan_from_prompts(int(book), int(no), style=style, aspect=aspect)
    scenes = plan.get("scenes") or []
    if not scenes:
        raise RuntimeError("第 %d 册第 %d 课没有分镜提示词" % (book, no))
    jid = "h3_%s_b%d_l%02d" % (time.strftime("%m%d_%H%M%S"), int(book), int(no))
    job = {
        "id": jid, "book": int(book), "lesson": int(no), "style": style or cfg.get("style"),
        "engine": plan.get("source") or "generic",
        "aspect": aspect, "state": "running", "stage": "提交 Kaggle H3 批次", "progress": 5,
        "clips_total": len(scenes), "clips_done": 0, "mp4": "", "batch": "",
        "width": width or cfg["width"], "height": height or cfg["height"],
        "frames": frames or H._frames_for(cfg["clip_sec"]), "steps": steps or cfg["steps"],
        "keep_audio": plan.get("audio") is None,
        "seed": seed, "turbo": bool(turbo), "letterbox": bool(letterbox),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "logs": [],
    }
    with _LOCK:
        items = _jobs()
        items.append(job)
        _jsave(JOBS_PATH, items[-60:])
    _spawn_worker(jid)
    return {"ok": True, "job": jid}


def _spawn_worker(jid):
    """以独立进程跑编排，页面关闭/服务重启都不会中断生成。"""
    import subprocess
    import sys
    log_dir = os.path.join(STATE, "h3_logs")
    os.makedirs(log_dir, exist_ok=True)
    log = open(os.path.join(log_dir, "%s.log" % jid), "a", encoding="utf-8")
    flags = 0x00000008 if os.name == "nt" else 0  # DETACHED_PROCESS
    subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "h3_worker.py"), jid],
                     cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                     creationflags=flags, close_fds=True)
    return True


def _run(jid, plan, job):
    try:
        scenes = plan["scenes"]
        items = []
        for sc in scenes:
            sec = float(sc.get("dur") or 5.0)
            items.append({
                "id": "s%02d" % sc["i"], "prompt": sc["prompt"],
                "width": job["width"], "height": job["height"],
                # 时长上限取 job 指定的帧数（T4 上 2s/镜头 ≈ 13 分钟，4s 翻倍）
                "length": min(int(job["frames"]), H._frames_for(min(5.0, max(2.0, sec)))),
                "steps": job["steps"], "seed": (job["seed"] if int(job["seed"]) >= 0 else 42 + sc["i"]),
                "turbo": job["turbo"],
            })
        _log(jid, "提交 %d 个镜头（%dx%d, %d 帧, %d 步）" % (len(items), job["width"], job["height"],
                                                     items[0]["length"], job["steps"]))
        res = H.run_batch(items, batch=jid)
        batch = res["batch"]
        _patch(jid, batch=batch, stage="Kaggle 生成中（编码 → 采样）", progress=12)
        last = ""
        while True:
            st = H.batch_status(batch)
            rows = st.get("items") or {}
            done = sum(1 for v in rows.values() if v.get("state") == "done")
            err = sum(1 for v in rows.values() if v.get("state") == "error")
            total = max(1, len(rows) or len(items))
            _patch(jid, clips_done=done, progress=12 + int(60 * done / total),
                   stage="生成中 %d/%d（失败 %d）" % (done, total, err))
            tail = (st.get("log_tail") or "").strip()
            if tail and tail != last:
                for ln in tail.splitlines()[-2:]:
                    if ln.strip():
                        _log(jid, ln.strip())
                last = tail
            if st.get("state") in ("done", "partial", "error"):
                break
            time.sleep(20)
        _patch(jid, stage="下载镜头", progress=74)
        work = VB._work_dir(jid)
        clips_dir = os.path.join(work, "clips")
        os.makedirs(clips_dir, exist_ok=True)
        got = H.download_batch(batch, clips_dir)
        clips = {}
        for sc in scenes:
            sid = "s%02d" % sc["i"]
            if sid in got:
                clips[sc["i"]] = got[sid]
        if not clips:
            raise RuntimeError("没有下载到任何镜头，检查 Kaggle 端日志")
        _log(jid, "下载 %d/%d 个镜头，开始调色合成" % (len(clips), len(scenes)))
        _patch(jid, stage="电影调色 / 拼接 / 字幕", progress=80)
        mp4 = VB._assemble(jid, plan, clips, style=job["style"], aspect=job["aspect"],
                           letterbox=job["letterbox"], strict_video=True)
        _patch(jid, state="done", stage="完成", progress=100, mp4=mp4, clips_done=len(clips))
        _log(jid, "成片：%s" % mp4)
        try:
            VB._mail_async(jid, [mp4])
        except Exception:  # noqa: BLE001
            pass
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        _patch(jid, state="error", stage="失败", error=str(e)[:400])
        _log(jid, "失败：%s" % str(e)[:300])


def cancel(jid):
    with _LOCK:
        items = _jobs()
        job = next((j for j in items if j.get("id") == jid), None)
        if not job:
            return {"ok": False, "err": "任务不存在"}
        batch = job.get("batch") or jid
    try:
        H.J.exec_code(
            "import os,signal\n"
            "p='/kaggle/working/h3/jobs/%s.pid'\n"
            "pid=int(open(p).read()) if os.path.exists(p) else 0\n"
            "os.killpg(os.getpgid(pid), signal.SIGTERM) if pid else None\n"
            "print('STOPPED')\n" % batch, timeout=30)
    except Exception:  # noqa: BLE001
        pass
    _patch(jid, state="cancelled", stage="已取消")
    return {"ok": True}
