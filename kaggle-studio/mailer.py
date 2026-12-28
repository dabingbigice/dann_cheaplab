# -*- coding: utf-8 -*-
"""成片邮件同步：QQ 邮箱 SMTP 自发自收，附件为 mp4。

凭证只存在用户目录（不在仓库里）：优先 VIDEO_MAIL_CONFIG 环境变量，
默认读取 ~/.nce-video-mail.json（兼容旧配置，无需重复填写）。
QQ 邮箱需要「授权码」（设置 → 账户 → 开启 SMTP 服务），不是登录密码。
"""
import json
import os
import mimetypes
import smtplib
import ssl
import time
from email.message import EmailMessage
from pathlib import Path

CFG = Path(os.environ.get("VIDEO_MAIL_CONFIG") or (Path.home() / ".nce-video-mail.json"))
STATUS_FILE = Path(__file__).resolve().parent / "state" / "mail_status.json"
DEFAULT = {"host": "smtp.qq.com", "port": 465, "user": "", "auth_code": "",
           "to": "", "enabled": True, "max_mb": 45}


def last_status():
    try:
        import json as _j
        return _j.loads(STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _record(ok, detail, files=None):
    try:
        import json as _j
        STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        obj = {"ok": bool(ok), "detail": str(detail), "files": list(files or []),
               "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = STATUS_FILE.with_suffix(".json.tmp")
        tmp.write_text(_j.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(STATUS_FILE))
    except Exception:  # noqa: BLE001
        pass


def _load():
    try:
        d = json.loads(CFG.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        d = {}
    cfg = dict(DEFAULT)
    cfg.update(d if isinstance(d, dict) else {})
    return cfg


def save(payload):
    cfg = _load()
    for k in ("host", "port", "user", "auth_code", "to", "max_mb"):
        if k in payload and str(payload[k]).strip() != "":
            cfg[k] = payload[k]
    if "enabled" in payload:
        cfg["enabled"] = bool(payload["enabled"])
    if not cfg.get("to"):
        cfg["to"] = cfg.get("user", "")
    cfg["port"] = int(cfg.get("port") or 465)
    cfg["max_mb"] = int(cfg.get("max_mb") or 45)
    CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        os.chmod(CFG, 0o600)
    except OSError:
        pass
    return status()


def status():
    cfg = _load()
    return {"configured": bool(cfg.get("user") and cfg.get("auth_code")),
            "enabled": bool(cfg.get("enabled")),
            "user": cfg.get("user", ""),
            "to": cfg.get("to") or cfg.get("user", ""),
            "host": cfg.get("host"), "port": cfg.get("port"),
            "max_mb": cfg.get("max_mb"),
            "file": str(CFG),
            "last": last_status()}


def configured(force=False):
    """force=True 时忽略 enabled 开关（看门狗用：服务端关掉发送后仍逐支发）。"""
    cfg = _load()
    return bool((force or cfg.get("enabled")) and cfg.get("user") and cfg.get("auth_code"))


def _send(msg):
    cfg = _load()
    ctx = ssl.create_default_context()
    last = None
    for attempt in range(2):
        try:
            with smtplib.SMTP_SSL(cfg["host"], int(cfg["port"]), context=ctx, timeout=90) as s:
                s.login(cfg["user"], cfg["auth_code"])
                s.send_message(msg)
            return
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 + attempt * 3)
    raise last


SHARE_MB = 38  # 保留 1080p 原片直发（QQ 邮箱附件支持 ~45MB），仅超 38MB 才转分享版


def _share_version(src):
    """生成 540p / 低码率分享版：手机端邮件内预览更稳，原片仍保留在 video/。"""
    import subprocess
    out = os.path.join(os.path.dirname(src), "_share",
                       os.path.splitext(os.path.basename(src))[0] + "_share.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(src):
        return out
    import shutil as _shutil
    _ffw = _shutil.which("ffmpeg") or "ffmpeg"
    try:
        _ffw = os.path.realpath(_ffw)
    except Exception:
        pass
    cmd = [_ffw, "-y", "-loglevel", "error", "-i", src,
           "-vf", "scale=-2:540,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "27", "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709",
           "-profile:v", "main", "-level", "3.1", "-c:a", "aac", "-b:a", "96k",
           "-movflags", "+faststart", out]
    subprocess.run(cmd, check=True, timeout=900,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return out


def send_video(files, job=None):
    """把成片与封面作为附件发给自己。返回 {ok, detail}。"""
    cfg = _load()
    if not (cfg.get("user") and cfg.get("auth_code")):
        return {"ok": False, "detail": "未配置邮箱"}
    files = [f for f in (files or []) if f and os.path.exists(f)]
    # 硬规则：一封邮件只发一部视频，不合并、不带封面
    vids = [f for f in files if f.lower().endswith(".mp4")]
    if vids:
        files = vids[:1]
    if not files:
        return {"ok": False, "detail": "没有可发送的文件"}
    limit = int(cfg.get("max_mb") or 45) * 1024 * 1024
    picked, skipped, notes = [], [], []
    for f in files:
        size = os.path.getsize(f)
        if f.lower().endswith(".mp4") and size > SHARE_MB * 1024 * 1024:
            try:
                sf = _share_version(f)
                picked.append(sf)
                notes.append("附分享版（540p，原片 %s 保留在 video/）" % os.path.basename(f))
                continue
            except Exception as e:  # noqa: BLE001
                notes.append("分享版生成失败：%s" % str(e)[:80])
        if size <= limit:
            picked.append(f)
        else:
            skipped.append(os.path.basename(f))
    if not picked:
        return {"ok": False, "detail": "文件超过 %dMB，未发送：%s" % (cfg["max_mb"], ", ".join(skipped))}

    job = job or {}
    title = job.get("title") or job.get("titleCn") or job.get("titleEn") or job.get("custom_title") or ""
    mode = str(job.get("mode") or "")
    subject = "AI短剧成片 %s %s" % (job.get("id", ""), ("· " + str(title)) if title else "")
    meta_lines = [
        "短剧成片已生成（自动同步）",
        "任务：%s" % job.get("id", ""),
    ]
    if title:
        meta_lines.append("标题：%s" % title)
    if job.get("engine"):
        meta_lines.append("引擎：%s" % job.get("engine"))
    if job.get("style"):
        meta_lines.append("风格：%s  画幅：%s" % (job.get("style"), job.get("aspect", "")))
    if job.get("summary"):
        meta_lines.append("说明：%s" % job.get("summary"))
    meta_lines += [
        "模式：%s  时长：%ss" % (mode, job.get("duration", "")),
        "时间：%s" % time.strftime("%Y-%m-%d %H:%M:%S"),
        "",
        "附件：%d 个%s%s" % (len(picked), ("；跳过（过大）：" + ", ".join(skipped)) if skipped else "",
                             ("；" + "；".join(notes)) if notes else ""),
    ]
    body = "\n".join(meta_lines)
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["user"]
    msg["To"] = cfg.get("to") or cfg["user"]
    msg.set_content(body)
    for f in picked:
        name = os.path.basename(f)
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        main, sub = mime.split("/", 1)
        with open(f, "rb") as fh:
            msg.add_attachment(fh.read(), maintype=main, subtype=sub, filename=name)
    names = [os.path.basename(f) for f in picked]
    try:
        _send(msg)
        detail = "已发送到 %s（%s）" % (mask_addr(msg["To"]), ", ".join(names))
        _record(True, detail, names)
        return {"ok": True, "detail": detail, "files": names}
    except Exception as e:  # noqa: BLE001
        detail = "发送失败（%s）：%s" % (", ".join(names), str(e)[:180])
        _record(False, detail, names)
        return {"ok": False, "detail": detail}


def mask_addr(addr):
    """邮箱地址脱敏：界面/日志只显示 83***24@qq.com，不回显完整地址。"""
    a = str(addr or "").strip()
    if "@" not in a:
        return a
    local, _, domain = a.partition("@")
    if len(local) <= 2:
        masked = local[0] + "*" * max(1, len(local) - 1)
    else:
        masked = local[:2] + "*" * max(2, len(local) - 4) + local[-2:]
    return masked + "@" + domain


def test():
    cfg = _load()
    if not (cfg.get("user") and cfg.get("auth_code")):
        return {"ok": False, "detail": "请先填写 QQ 邮箱与授权码"}
    msg = EmailMessage()
    msg["Subject"] = "AI短剧工坊 · 邮件通道测试"
    msg["From"] = cfg["user"]
    msg["To"] = cfg.get("to") or cfg["user"]
    msg.set_content("这是一封测试邮件：短剧成片生成完成后会自动把 mp4 发到这里。\n时间：%s"
                    % time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        _send(msg)
        return {"ok": True, "detail": "测试邮件已发送到 %s" % mask_addr(msg["To"])}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "detail": "发送失败：%s" % str(e)[:200]}
