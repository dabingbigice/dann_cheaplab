# -*- coding: utf-8 -*-
"""成片邮件看门狗：独立进程扫描 video/，每出现一支新成片就发一封（含 540p 分享版）。

为什么独立于 Web 服务：Web 服务进程重启前一直持有旧模块，邮件逻辑不会更新；
本脚本每次扫描都重新 import mailer / 读 mail_sent.json，改了规则立刻生效。

启动：
  python -u mail_watcher.py            # 常驻
  python -u mail_watcher.py --once     # 只扫一遍（补发）
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mailer  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "video")
SENT = os.path.join(HERE, "state", "mail_sent.json")
SKIP = ("_share", "_orig", "_fix", "_tmp")
_SKIP_DIRS = {"_share", "__pycache__"}
_MARK_LOCK = __import__("threading").Lock()
_DAEMON = None


def _sent():
    try:
        return json.load(open(SENT, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _mark(name, size):
    with _MARK_LOCK:
        d = _sent()
        d[name] = {"size": size, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        tmp = SENT + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
        os.replace(tmp, SENT)


def iter_videos():
    """递归扫描 video/（含 native_preview 等子目录），跳过分享版/临时文件。产出 (相对路径key, 绝对路径, 文件名)。"""
    if not os.path.isdir(OUT):
        return
    for dp, dns, fns in os.walk(OUT):
        dns[:] = [d for d in dns if d not in _SKIP_DIRS and not d.startswith(".")]
        for fn in sorted(fns):
            if not fn.lower().endswith(".mp4") or any(k in fn for k in SKIP):
                continue
            fp = os.path.join(dp, fn)
            rel = os.path.relpath(fp, OUT).replace("\\", "/")
            yield rel, fp, fn


def scan(only_new_after=None):
    sent = _sent()
    n = 0
    for rel, fp, fn in iter_videos():
        try:
            st = os.stat(fp)
        except OSError:
            continue
        if st.st_size < 200 * 1024:          # 空片/坏片不发
            continue
        if only_new_after and st.st_mtime < only_new_after:
            continue
        # 兼容历史 basename 键；预写入过且大小一致的旧文件不重复轰炸，新文件立即发
        rec = sent.get(rel) or sent.get(fn) or {}
        if rec.get("size") == st.st_size:
            continue
        if not mailer.configured():
            continue
        r = mailer.send_video([fp], {"id": fn[:-4], "mode": "auto", "duration": ""})
        if r.get("ok"):
            _mark(rel, st.st_size)
            n += 1
            print("[mail] %s -> %s" % (rel, r.get("detail")), flush=True)
        else:
            print("[mail] FAIL %s -> %s" % (rel, r.get("detail")), flush=True)
    return n


def start_daemon(interval=25):
    """在 Web 服务进程内启动常驻看门狗（与独立进程脚本幂等，不会重复发信）。"""
    global _DAEMON
    import threading
    if _DAEMON and _DAEMON.is_alive():
        return True

    def _loop():
        while True:
            try:
                scan()
            except Exception as e:  # noqa: BLE001
                print("[mail] daemon scan err:", str(e)[:160], flush=True)
            time.sleep(max(10, int(interval or 25)))

    _DAEMON = threading.Thread(target=_loop, daemon=True, name="mail-watcher")
    _DAEMON.start()
    return True


if __name__ == "__main__":
    only_new_after = None
    if "--once" in sys.argv:
        only_new_after = 0.0
    elif "--since" in sys.argv:
        only_new_after = time.time() - 3600
    print("[mail] watcher start, dir=%s" % OUT, flush=True)
    while True:
        try:
            scan(only_new_after)
        except Exception as e:  # noqa: BLE001
            print("[mail] scan error: %s" % str(e)[:200], flush=True)
        if "--once" in sys.argv:
            break
        time.sleep(20)
