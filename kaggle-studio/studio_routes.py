# -*- coding: utf-8 -*-
"""AI 短剧工坊 + Kaggle 账号管理路由挂载模块。"""
import json
import os
import re
import threading

import account_manager as ACC
import drama_prompts as DP
import drama_store as DS
import prompt_lib as P
import video_bridge as VB
import video_dub as DUB
import h3_bridge as HB
import mailer as MAIL
import video_engine as VE
import native_batch as NB
import kaggle_session_oneclick as SO
import kaggle_session_watchdog as WD
import kaggle_login_import as LI
import train_routes as TR

HERE = os.path.dirname(os.path.abspath(__file__))
_RTX_DIR = os.path.join(os.path.dirname(HERE), "rtx3090-studio")
if os.path.isdir(_RTX_DIR) and _RTX_DIR not in __import__("sys").path:
    __import__("sys").path.append(_RTX_DIR)
os.environ["RTX3090_UNIFIED_MODE"] = "1"
try:
    import rtx_routes as RTX_ROUTES  # noqa: E402
except Exception:  # noqa: BLE001
    RTX_ROUTES = None
CTYPE = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".png": "image/png", ".srt": "text/plain; charset=utf-8",
         ".js": "application/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}


def _json(handler, value):
    handler._json(value)


def _int(qs, key, default=0):
    """查询参数取整数：非法值给出可读提示，而不是把 Python 异常文本抛给前端。"""
    raw = (qs.get(key) or [str(default)])[0]
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise ValueError("参数 %s 必须是整数（收到 %r）" % (key, str(raw)[:20]))


def _file(handler, path):
    """视频支持 Range；不是源码请求，路径必须先经 VB.media_path 校验。"""
    size = os.path.getsize(path)
    kind = CTYPE.get(os.path.splitext(path)[1].lower(), "application/octet-stream")
    range_hdr = (handler.headers.get("Range") or "").strip()
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_hdr)
    if match and (match.group(1) or match.group(2)):
        if match.group(1):
            start = int(match.group(1))
            end = min(size - 1, int(match.group(2))) if match.group(2) else size - 1
        else:
            last = int(match.group(2))
            start, end = max(0, size - last), size - 1
        if start >= size or start > end:
            handler.send_response(416)
            handler.send_header("Content-Range", "bytes */%d" % size)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        code = 206
    else:
        start, end, code = 0, size - 1, 200
    handler.send_response(code)
    handler.send_header("Content-Type", kind)
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Content-Length", str(end - start + 1))
    if code == 206:
        handler.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
    handler.end_headers()
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining:
            chunk = f.read(min(1 << 20, remaining))
            if not chunk:
                break
            try:
                handler.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                break
            remaining -= len(chunk)


def get(handler, path, qs):
    if RTX_ROUTES and (path in ("/3090", "/3090/", "/rtx-clip", "/ref-media") or path.startswith("/api/rtx3090/")):
        return RTX_ROUTES.get(handler, path, qs)
    if TR.get(handler, path, qs):
        return True
    try:
        if path in ("/", "/video", "/video/"):
            handler._send(200, open(os.path.join(HERE, "video.html"), "rb").read(), "text/html; charset=utf-8")
        elif path == "/static/account_bar.js":
            handler._send(200, open(os.path.join(HERE, "account_bar.js"), "rb").read(), "application/javascript; charset=utf-8")
        elif path == "/api/studio/accounts":
            _json(handler, ACC.view())
        elif path == "/api/studio/accounts/detect":
            _json(handler, ACC.detect_local_creds())
        elif path == "/api/studio/account/login-status":
            _json(handler, LI.status((qs.get("session_id") or [""])[0]))
        elif path == "/api/drama/meta":
            meta = DP.meta_catalog()
            meta["voices"] = DUB.voice_catalog()
            meta["bgm_moods"] = DUB.bgm_catalog()
            _json(handler, {"ok": True, **meta})
        elif path == "/api/drama/projects":
            _json(handler, {"ok": True, "projects": DS.list_projects()})
        elif path == "/api/drama/project":
            pid = (qs.get("id") or [""])[0].strip()
            proj = DS.get_project(pid)
            if proj:
                _json(handler, {"ok": True, "project": proj})
            else:
                _json(handler, {"ok": False, "err": "项目不存在"})
        elif path == "/api/drama/episode/qc":
            pid = (qs.get("project_id") or [""])[0].strip()
            eid = (qs.get("episode_id") or [""])[0].strip()
            eng = (qs.get("engine") or [None])[0]
            _json(handler, {"ok": True, "qc": DS.qc(pid, eid, engine=eng)})
        elif path == "/api/video/lan":
            _json(handler, VB.lan_url(int(os.environ.get("VIDEO_STUDIO_PORT") or 8801)))
        elif path == "/api/video/mail/status":
            _json(handler, MAIL.status())
        elif path == "/api/video/styles":
            _json(handler, {"ok": True, "styles": P.styles_catalog(), "default": P.DEFAULT_STYLE})
        elif path == "/api/video/lessons":
            book = _int(qs, "book", 1)
            _json(handler, {"book": book, "lessons": VB.lessons(book)})
        elif path == "/api/video/plan":
            book = _int(qs, "book", 1)
            no = _int(qs, "lesson", 1)
            cfg = VE.config()
            style = (qs.get("style") or [cfg.get("style") or P.DEFAULT_STYLE])[0]
            aspect = (qs.get("aspect") or [cfg.get("aspect") or "16:9"])[0]
            mode = (qs.get("mode") or ["ai"])[0]
            raw_th = (qs.get("trailer_hook") or [None])[0]
            if raw_th is None:
                trailer_hook = bool(cfg.get("trailer_hook", True))
            else:
                trailer_hook = str(raw_th).strip().lower() not in ("0", "false", "no", "off")
            p = VB.plan_video(book, no, style=style, aspect=aspect, mode=mode, trailer_hook=trailer_hook)
            _json(handler, {
                "ok": True,
                "plan": {
                    "book": p.get("book", book),
                    "lesson": p["lesson"],
                    "titleEn": p["titleEn"],
                    "titleCn": p["titleCn"],
                    "audio_dur": p["audio_dur"],
                    "audio_start": p.get("audio_start", 0.0),
                    "raw_audio_dur": p.get("raw_audio_dur", p["audio_dur"]),
                    "trailer": p.get("trailer"),
                    "source": p.get("source", "images"),
                    "style": p.get("style", style),
                    "aspect": p.get("aspect", aspect),
                    "scenes": [
                        {
                            "i": s["i"],
                            "shot": s.get("shot", ""),
                            "is_trailer": bool(s.get("is_trailer")),
                            "start": s["start"],
                            "end": s["end"],
                            "dur": s["dur"],
                            "text": s["text"],
                            "prompt": s.get("prompt", ""),
                            "designed": bool(s.get("designed")),
                            "has_img": bool(s.get("img") and os.path.exists(s.get("img") or "")),
                        }
                        for s in p["scenes"]
                    ],
                    "subs": p["subs"][:400],
                },
            })
        elif path == "/api/video/jobs":
            _json(handler, {"jobs": VB.jobs()})
        elif path == "/api/video/checkpoints":
            import checkpoint_store as CS  # noqa: PLC0415
            _json(handler, {"ok": True, "checkpoints": CS.list_partial()})
        elif path == "/api/video/sr-log":
            jid = (qs.get("job_id") or [""])[0].strip()
            _json(handler, VB.get_sr_log(jid))
        elif path == "/api/video/gallery":
            lim = _int(qs, "limit", 120)
            _json(handler, {"videos": VB.gallery(limit=lim)})
        elif path == "/api/video/native/status":
            _json(handler, NB.status_view())
        elif path == "/api/video/session/oneclick/status":
            _json(handler, SO.status())
        elif path == "/api/video/session/oneclick/probe":
            _json(handler, SO.probe())
        elif path == "/api/video/session/watchdog/status":
            _json(handler, WD.status())
        elif path == "/api/video/session/quota":
            _json(handler, SO.quota_status())
        elif path == "/api/video/session/quota/refresh":
            _json(handler, {"ok": False, "err": "请用 POST 触发额度刷新"})
        elif path == "/api/video/progress":
            book = _int(qs, "book", 1)
            _json(handler, VB.progress_summary(book))
        elif path == "/api/video/status":
            _json(handler, VB.status())
        elif path == "/api/video/h3/status":
            _json(handler, HB.status())
        elif path == "/api/video/h3/boot":
            _json(handler, HB.boot_status())
        elif path == "/api/video/h3/jobs":
            _json(handler, {"jobs": HB._jobs()[-12:]})
        elif path == "/video-media":
            target = VB.media_path((qs.get("name") or [""])[0])
            if target:
                _file(handler, target)
            else:
                handler._send(404, "not found")
        else:
            return False
    except ValueError as exc:  # 参数问题直接回显可读原因
        _json(handler, {"ok": False, "err": str(exc)[:220]})
    except Exception as exc:  # noqa: BLE001
        _json(handler, {"ok": False, "err": "接口执行出错：%s" % str(exc)[:220]})
    return True


def post(handler, path, raw):
    if RTX_ROUTES and path.startswith("/api/rtx3090/"):
        return RTX_ROUTES.post(handler, path, raw)
    if TR.post(handler, path, raw):
        return True
    known = {
        "/api/studio/account/add", "/api/studio/account/update", "/api/studio/account/switch",
        "/api/studio/account/logout", "/api/studio/account/remove", "/api/studio/account/verify",
        "/api/studio/account/sync", "/api/studio/account/import",
        "/api/studio/account/login-start", "/api/studio/account/login-code", "/api/studio/account/login-cancel",
        "/api/studio/jobs/reconcile",
        "/api/video/submit", "/api/video/submit-batch", "/api/video/submit-pack",
        "/api/video/batch/cancel",
        "/api/video/checkpoint/resume", "/api/video/checkpoint/reset",
        "/api/video/config", "/api/video/prompt-enhance", "/api/video/reconcile",
        "/api/video/gallery/delete",
        "/api/video/mail/config", "/api/video/mail/test", "/api/video/mail/send",
        "/api/video/open",
        "/api/video/native/start", "/api/video/native/pause", "/api/video/native/resume",
        "/api/video/session/oneclick",
        "/api/video/session/watchdog",
        "/api/video/session/quota/refresh",
        "/api/video/h3/deploy", "/api/video/h3/restart", "/api/video/h3/keepalive",
        "/api/video/h3/config", "/api/video/h3/submit", "/api/video/h3/cancel",
        "/api/drama/project/create", "/api/drama/project/update", "/api/drama/project/delete",
        "/api/drama/asset/save", "/api/drama/asset/delete",
        "/api/drama/episode/create", "/api/drama/episode/save",
        "/api/drama/episode/compile", "/api/drama/episode/submit",
    }
    if path not in known:
        return False
    try:
        p = json.loads(raw or "{}")
        if not isinstance(p, dict):
            raise ValueError("参数必须是对象")
        if path == "/api/studio/account/add":
            result = ACC.add(p)
        elif path == "/api/studio/account/update":
            result = ACC.update(p)
        elif path == "/api/studio/account/switch":
            result = ACC.switch(str(p.get("id") or ""))
        elif path == "/api/studio/account/logout":
            result = ACC.logout()
        elif path == "/api/studio/account/remove":
            result = ACC.remove(str(p.get("id") or ""))
        elif path == "/api/studio/account/verify":
            result = ACC.verify(str(p.get("id") or ""))
        elif path == "/api/studio/account/sync":
            result = ACC.sync_active(force=bool(p.get("force")))
        elif path == "/api/studio/account/import":
            result = ACC.import_credentials(p)
        elif path == "/api/studio/account/login-start":
            result = LI.start(p.get("email"), p.get("password"), p.get("label") or "")
        elif path == "/api/studio/account/login-code":
            result = LI.submit_code(str(p.get("session_id") or ""), p.get("code"))
        elif path == "/api/studio/account/login-cancel":
            result = LI.cancel()
        elif path == "/api/studio/jobs/reconcile":
            result = {"ok": True, "video_resumed": VB.reconcile_and_resume()}
        elif path == "/api/video/open":
            result = VB.open_folder()
        elif path == "/api/video/mail/config":
            result = MAIL.save(p)
        elif path == "/api/video/mail/test":
            result = MAIL.test()
        elif path == "/api/video/mail/send":
            names = p.get("files") or []
            files = [VB.media_path(str(n)) for n in names]
            files = [f for f in files if f and os.path.exists(f)]
            job_meta = dict(p.get("job") or {})
            if not files:
                top = VB.gallery(limit=1)
                if top:
                    f0 = VB.media_path(top[0]["name"])
                    if f0:
                        files = [f0]
                        job_meta = {"id": "manual", "book": top[0].get("book") or "", "lesson": top[0].get("lesson") or "",
                                    "titleEn": top[0].get("title") or "", "titleCn": "", "mode": top[0].get("mode") or "ai",
                                    "duration": top[0].get("duration") or ""}
            result = MAIL.send_video(files, job_meta)
            if result.get("ok") and files:
                try:
                    VB._mail_mark(files[0])
                except Exception:  # noqa: BLE001
                    pass
        elif path == "/api/video/reconcile":
            result = {"ok": True, "video_resumed": VB.reconcile_and_resume()}
        elif path == "/api/video/native/start":
            result = NB.start(p)
        elif path == "/api/video/native/pause":
            result = NB.pause()
        elif path == "/api/video/native/resume":
            result = NB.resume()
        elif path == "/api/video/session/oneclick":
            result = SO.run_async(p)
        elif path == "/api/video/session/watchdog":
            result = WD.control(p)
        elif path == "/api/video/session/quota/refresh":
            result = SO.refresh_quota_async(source=str(p.get("source") or "manual"))
        elif path == "/api/video/prompt-enhance":
            cfg = VE.config()
            style = str(p.get("style") or cfg.get("style") or P.DEFAULT_STYLE)
            aspect = str(p.get("aspect") or cfg.get("aspect") or "16:9")
            raw_list = p.get("prompts") if isinstance(p.get("prompts"), list) else [str(p.get("text") or "")]
            cleaned = [str(x or "").strip() for x in raw_list if str(x or "").strip()][:12]
            total = len(cleaned)
            kinds = ["hook", "two", "ots", "close", "payoff"]
            enhanced = []
            for idx, txt in enumerate(cleaned):
                conv = P.cn_to_en(txt) if P.has_cjk(txt) else None
                enhanced.append({
                    "i": idx,
                    "shot": kinds[idx] if idx < len(kinds) else ("payoff" if idx == total - 1 else "two"),
                    # 中文自动转英文；coverage 让前端能提示「这一镜中文没识别全，建议补英文」
                    "cn_coverage": conv["coverage"] if conv else 1.0,
                    "cn_unknown": conv["unknown"] if conv else [],
                    "prompt": P.enhance_prompt(
                        txt,
                        shot_kind=(kinds[idx] if idx < len(kinds) else "two"),
                        style=style,
                        aspect=aspect,
                        index=idx,
                        total=total,
                    ),
                })
            result = {"ok": True, "style": style, "aspect": aspect, "scenes": enhanced}
        elif path == "/api/video/h3/deploy":
            result = HB.deploy()
        elif path == "/api/video/h3/restart":
            result = HB.restart()
        elif path == "/api/video/h3/keepalive":
            result = HB.keepalive(bool(p.get("on", True)))
        elif path == "/api/video/h3/config":
            result = {"ok": True, "config": HB.set_config(p)}
        elif path == "/api/drama/project/create":
            result = {"ok": True, "project": DS.create_project(p)}
        elif path == "/api/drama/project/update":
            result = {"ok": True, "project": DS.update_project(str(p.get("id") or ""), p)}
        elif path == "/api/drama/project/delete":
            result = DS.delete_project(str(p.get("id") or ""))
        elif path == "/api/drama/asset/save":
            rec = DS.save_asset(str(p.get("project_id") or ""), str(p.get("kind") or ""), p.get("item") or {})
            result = {"ok": True, "asset": rec}
        elif path == "/api/drama/asset/delete":
            result = DS.delete_asset(str(p.get("project_id") or ""), str(p.get("kind") or ""), str(p.get("asset_id") or ""))
        elif path == "/api/drama/episode/create":
            result = {"ok": True, "episode": DS.create_episode(str(p.get("project_id") or ""), p)}
        elif path == "/api/drama/episode/save":
            result = {"ok": True, "episode": DS.save_episode(str(p.get("project_id") or ""), str(p.get("episode_id") or ""), p)}
        elif path == "/api/drama/episode/compile":
            pid = str(p.get("project_id") or "")
            eid = str(p.get("episode_id") or "")
            eng = p.get("engine") or None
            plan = DS.compile_plan(pid, eid, engine=eng)
            qc = DS.qc(pid, eid, engine=eng)
            result = {"ok": True, "plan": plan, "qc": qc}
        elif path == "/api/drama/episode/submit":
            pid = str(p.get("project_id") or "")
            eid = str(p.get("episode_id") or "")
            eng = str(p.get("engine") or "").strip().lower()
            proj, ep = DS.get_episode(pid, eid)
            if not proj or not ep:
                result = {"ok": False, "err": "剧集或分集不存在"}
            else:
                eng = eng or str(proj.get("engine") or "wan22").lower()
                if eng == "kandinsky6":
                    result = NB.start({"mode": "drama", "project_id": pid, "episode_id": eid})
                else:
                    eff_strat = p.get("strategy") or (
                        "minimax_h3_medium" if eng == "minimax_h3_medium"
                        else ("minimax_h3_comfy" if eng == "minimax_h3" else None)
                    )
                    eff_backend = "kaggle_api" if eff_strat in ("minimax_h3_comfy", "minimax_h3_medium") else (p.get("backend") or "auto")
                    result = VB.submit({
                        "mode": "drama", "project_id": pid, "episode_id": eid,
                        "style": p.get("style") or proj.get("style"),
                        "aspect": p.get("aspect") or proj.get("aspect"),
                        "strategy": eff_strat,
                        "backend": eff_backend,
                        "seed": p.get("seed"),
                        "tts_enabled": p.get("tts_enabled", proj.get("tts_enabled", True)),
                        "tts_voice": p.get("tts_voice") or proj.get("tts_voice"),
                        "tts_rate": p.get("tts_rate") or proj.get("tts_rate"),
                        "bgm_enabled": p.get("bgm_enabled", proj.get("bgm_enabled", True)),
                        "bgm_mood": p.get("bgm_mood") or proj.get("bgm_mood"),
                    })
        elif path == "/api/video/h3/submit":
            if p.get("project_id") and p.get("episode_id"):
                result = HB.submit_drama(
                    str(p.get("project_id")), str(p.get("episode_id")),
                    style=p.get("style"), aspect=p.get("aspect"),
                    width=(int(p["width"]) if p.get("width") else None),
                    height=(int(p["height"]) if p.get("height") else None),
                    frames=(int(p["frames"]) if p.get("frames") else None),
                    steps=(int(p["steps"]) if p.get("steps") else None),
                    seed=int(p.get("seed") if p.get("seed") is not None else -1),
                    turbo=bool(p.get("turbo", False)),
                    letterbox=p.get("letterbox"),
                )
            else:
                result = HB.submit_lesson(
                    book=int(p.get("book") or 1), no=int(p.get("lesson") or p.get("no") or 1),
                    style=p.get("style"), aspect=p.get("aspect") or "16:9",
                    width=int(p.get("width") or 640), height=int(p.get("height") or 384),
                    frames=int(p.get("frames") or 49), steps=int(p.get("steps") or 8),
                    seed=int(p.get("seed") if p.get("seed") is not None else -1),
                    turbo=bool(p.get("turbo")), letterbox=bool(p.get("letterbox")))
        elif path == "/api/video/h3/cancel":
            result = HB.cancel(str(p.get("job") or ""))
        elif path == "/api/video/submit":
            result = VB.submit(p)
        elif path == "/api/video/submit-batch":
            result = VB.submit_batch(p)
        elif path == "/api/video/submit-pack":
            result = VB.submit_pack(p)
        elif path == "/api/video/batch/cancel":
            result = VB.cancel_batch(str(p.get("batch_id") or ""))
        elif path == "/api/video/checkpoint/resume":
            result = VB.resume_checkpoint(str(p.get("key") or ""))
        elif path == "/api/video/checkpoint/reset":
            import checkpoint_store as CS  # noqa: PLC0415
            result = CS.reset(str(p.get("key") or ""))
        elif path == "/api/video/gallery/delete":
            result = VB.delete_media(str(p.get("name") or ""))
        else:
            keep = ("strategy", "style", "aspect", "letterbox", "trailer_hook", "seed", "width", "height",
                    "frames", "fps", "steps", "gguf_q", "poll_interval_sec", "job_timeout_sec",
                    "machine_shape", "no_subtitles", "upscale_1080p")
            result = {"ok": True, "config": VE.set_config(**{k: p[k] for k in keep if k in p})}
        _json(handler, result)
    except ValueError as exc:
        _json(handler, {"ok": False, "err": str(exc)})
    except Exception as exc:  # noqa: BLE001
        _json(handler, {"ok": False, "err": "操作失败：%s" % str(exc)[:220]})
    return True
