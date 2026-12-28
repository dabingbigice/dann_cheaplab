# -*- coding: utf-8 -*-
"""AI 短剧工坊 + Kaggle 账号管理统一本地服务。

仅挂载：
  - / , /video            AI 短剧工坊界面
  - /static/account_bar.js Kaggle 账号管理栏
  - /video-media          成片与海报流式播放（支持 Range）
  - /api/ping             健康检查
  - /api/drama/*          短剧项目/角色资产/分集编译/QC/提交
  - /api/video/*          视频任务/成片库/邮件/Jupyter/H3/一键切号/自动守护
  - /api/studio/account*  Kaggle 单账号独占管理与凭证切换
"""
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# pythonw.exe 无窗口启动时 sys.stdout/sys.stderr 为 None，重定向至日志文件避免 print 异常
if sys.stdout is None or sys.stderr is None:
    _log_dir = os.path.join(HERE, "state")
    os.makedirs(_log_dir, exist_ok=True)
    _log_port = os.environ.get("VIDEO_STUDIO_PORT") or "8801"
    _log_fh = open(os.path.join(_log_dir, "server_%s.log" % _log_port), "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_fh
    if sys.stderr is None:
        sys.stderr = _log_fh

import account_manager as ACC  # noqa: E402
import studio_routes as ROUTES  # noqa: E402
import video_bridge as VB  # noqa: E402

PORT = int(os.environ.get("VIDEO_STUDIO_PORT") or 8801)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send(self, code, body, ctype="text/plain; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        if path == "/api/ping":
            body = json.dumps({"ok": True, "port": PORT, "service": "ai-short-drama"}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return
        if ROUTES.get(self, path, qs):
            return
        self._send(404, "not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        length = int(self.headers.get("Content-Length") or 0)
        if length > 20 * 1024 * 1024:
            self._json({"ok": False, "err": "请求体超过 20MB"}, code=413)
            return
        raw = self.rfile.read(length).decode("utf-8", "replace") if length > 0 else "{}"
        if ROUTES.post(self, path, raw):
            return
        self._json({"ok": False, "err": "not found"}, code=404)


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return
        traceback.print_exc()


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    try:
        sync_res = ACC.sync_active()
    except Exception as exc:  # noqa: BLE001
        sync_res = {"ok": False, "err": "账号同步异常：%s" % str(exc)[:160]}
    try:
        v_resumed = VB.reconcile_and_resume()
    except Exception as exc:  # noqa: BLE001
        v_resumed = 0
        print("[%d] 视频任务续跑检查失败：%s" % (PORT, str(exc)[:160]), flush=True)
    train_resumed = 0
    try:
        import train_bridge as TB  # noqa: PLC0415
        train_resumed = TB.reconcile_and_resume()
    except Exception as exc:  # noqa: BLE001
        print("[%d] DANN 训练任务续跑检查失败：%s" % (PORT, str(exc)[:160]), flush=True)
    try:
        import kaggle_session_oneclick as SO  # noqa: PLC0415
        SO.start_cred_renewer()
    except Exception as exc:  # noqa: BLE001
        print("[%d] 凭证续约守护启动失败：%s" % (PORT, str(exc)[:160]), flush=True)
    rtx_resumed = 0
    try:
        import rtx_pipeline as RP  # noqa: PLC0415
        rtx_resumed = RP.reconcile_and_resume()
    except Exception as exc:  # noqa: BLE001
        print("[%d] RTX 3090 任务续跑检查失败：%s" % (PORT, str(exc)[:160]), flush=True)
    print("[%d] AI 短剧统一服务启动：Kaggle http://127.0.0.1:%d/video | DANN 训练 http://127.0.0.1:%d/train | RTX 3090 http://127.0.0.1:%d/3090" % (PORT, PORT, PORT, PORT), flush=True)
    try:
        import rtx_log_sync as LOGSYNC  # noqa: PLC0415
        LOGSYNC.start_passive_thread(interval=20)
    except Exception as exc:  # noqa: BLE001
        print("[%d] 远端日志镜像同步线程启动异常：%s" % (PORT, str(exc)[:120]), flush=True)
    print("[%d] 账号同步：%s | 续接 Kaggle：%d | 续接 DANN 训练：%d | 续接 3090：%d" % (
        PORT, sync_res.get("msg") or sync_res.get("err"), v_resumed, train_resumed, rtx_resumed), flush=True)
    import threading as _threading
    def _boot_corpus_sync():
        import time as _t
        _t.sleep(8)
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(HERE), "rtx3090-studio"))
            import corpus_manager as CM  # noqa: PLC0415
            r = CM.ensure_boot_sync()
            print("[%d] 圣经库开机同步：%s" % (PORT, str(r)[:200]), flush=True)
        except Exception as _e:  # noqa: BLE001
            print("[%d] 圣经库开机同步异常：%s" % (PORT, str(_e)[:160]), flush=True)
    _threading.Thread(target=_boot_corpus_sync, daemon=True, name="corpus-boot-sync").start()
    try:
        srv = QuietServer(("127.0.0.1", PORT), Handler)
    except OSError as exc:  # noqa: BLE001
        print("[%d] 端口绑定失败：%s；可用 VIDEO_STUDIO_PORT 指定其他端口" % (PORT, exc), flush=True)
        sys.exit(2)
    srv.serve_forever()


if __name__ == "__main__":
    main()
