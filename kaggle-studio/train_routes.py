# -*- coding: utf-8 -*-
"""DANN CheapLab 云端训练控制台路由（/train 页面 + /api/train/* 接口）。"""
import json
import mimetypes
import os
import re

import jupyter_engine as JE
import train_bridge as TB

HERE = os.path.dirname(os.path.abspath(__file__))
CTYPE = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif",
         ".txt": "text/plain; charset=utf-8", ".json": "application/json; charset=utf-8",
         ".log": "text/plain; charset=utf-8", ".pth": "application/octet-stream"}


def _serve_file(handler, path):
    """支持 Range 的本地文件服务（预览图片 / 下载权重）。"""
    size = os.path.getsize(path)
    kind = CTYPE.get(os.path.splitext(path)[1].lower()) or mimetypes.guess_type(path)[0] or "application/octet-stream"
    range_hdr = (handler.headers.get("Range") or "").strip()
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", range_hdr)
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            start = int(m.group(1))
            end = min(size - 1, int(m.group(2))) if m.group(2) else size - 1
        else:
            last = int(m.group(2))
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
    if not (path == "/train" or path == "/train/" or path.startswith("/api/train/")):
        return False
    try:
        if path in ("/train", "/train/"):
            handler._send(200, open(os.path.join(HERE, "train.html"), "rb").read(), "text/html; charset=utf-8")
        elif path == "/api/train/status":
            handler._json(TB.status())
        elif path == "/api/train/job":
            jid = (qs.get("id") or [""])[0].strip()
            handler._json(TB.job_detail(jid))
        elif path == "/api/train/log":
            jid = (qs.get("id") or [""])[0].strip()
            n = int((qs.get("n") or ["200"])[0])
            job = TB.get_job(jid)
            if not job:
                raise ValueError("任务不存在：%s" % jid)
            handler._json({"ok": True, "log": (job.get("log") or [])[-max(1, min(n, 1000)):]})
        elif path == "/api/train/file":
            jid = (qs.get("id") or [""])[0].strip()
            rel = (qs.get("path") or [""])[0].strip()
            target = TB.file_path(jid, rel)
            if target:
                _serve_file(handler, target)
            else:
                handler._send(404, "not found")
        elif path == "/api/train/dataset":
            handler._json({"ok": True, "dataset": TB.dataset_state()})
        else:
            return False
    except ValueError as exc:
        handler._json({"ok": False, "err": str(exc)[:220]})
    except Exception as exc:  # noqa: BLE001
        handler._json({"ok": False, "err": "接口执行出错：%s" % str(exc)[:220]})
    return True


def post(handler, path, raw):
    if not path.startswith("/api/train/"):
        return False
    try:
        p = json.loads(raw or "{}")
        if not isinstance(p, dict):
            raise ValueError("参数必须是对象")
        if path == "/api/train/config":
            handler._json({"ok": True, "config": TB.set_config(p)})
        elif path == "/api/train/submit":
            handler._json(TB.submit(p))
        elif path == "/api/train/sync":
            handler._json(TB.sync_now(str(p.get("id") or "")))
        elif path == "/api/train/cancel":
            handler._json(TB.cancel(str(p.get("id") or "")))
        elif path == "/api/train/stop-cloud":
            handler._json(TB.stop_cloud(str(p.get("id") or "")))
        elif path == "/api/train/dataset/prepare":
            handler._json(TB.prepare_dataset_async(force=bool(p.get("force"))))
        elif path == "/api/train/jupyter":
            if p.get("clear"):
                handler._json(JE.clear_url())
            else:
                handler._json(JE.set_url(str(p.get("url") or "")))
        elif path == "/api/train/open":
            handler._json(TB.open_folder(str(p.get("id") or "")))
        else:
            return False
    except ValueError as exc:
        handler._json({"ok": False, "err": str(exc)[:220]})
    except Exception as exc:  # noqa: BLE001
        handler._json({"ok": False, "err": "操作失败：%s" % str(exc)[:220]})
    return True
