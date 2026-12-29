# -*- coding: utf-8 -*-
"""通过用户提供的 Kaggle Jupyter Proxy URL 直接提交任务、同步实时日志并实时下载产物。

安全约束：
- 完整 URL（含 JWE Token）保存在 git 工作区外：
  ~/.workbuddy/skills/colab-llm/state/kaggle/jupyter_session.json
- 所有对外返回值、日志与界面仅输出脱敏 URL（mask_url），严禁打印明文 Token。
- 仅连接用户显式配置的地址；支持标准的 Jupyter Server REST + WebSocket API。
"""
import asyncio
import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

# Jupyter 会话配置默认与旧系统共用同一个文件（同一账号、同一会话）。
# 要并行跑两条产线时，把 VIDEO_STUDIO_KAGGLE_STATE 指向独立目录，
# 否则两个系统会争抢同一个 Kaggle kernel（GPU 互相排队）。
CFG_DIR = os.environ.get("VIDEO_STUDIO_KAGGLE_STATE") or os.path.join(
    os.path.expanduser("~"), ".workbuddy", "skills", "colab-llm", "state", "kaggle")
CFG_PATH = os.path.join(CFG_DIR, "jupyter_session.json")
_OPENER_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OPENER_PROXY = urllib.request.build_opener()
_LOCK = threading.RLock()


def _has_sys_proxy():
    try:
        px = urllib.request.getproxies()
        return bool(px.get("https") or px.get("http") or px.get("all"))
    except Exception:  # noqa: BLE001
        return False


def _is_local_url(url):
    """本机/内网地址一律不走代理（否则代理会替客户端去连 127.0.0.1，必然超时）。"""
    try:
        host = (urllib.parse.urlsplit(str(url or "")).hostname or "").lower()
    except Exception:  # noqa: BLE001
        return False
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return True
    if host.startswith(("10.", "192.168.", "169.254.")):
        return True
    if host.startswith("172."):
        try:
            return 16 <= int(host.split(".")[1]) <= 31
        except (IndexError, ValueError):
            return False
    return False


def _openers(url=""):
    # Kaggle jupyter-proxy 走本机代理容易 502 / WebSocket 握手超时，直连优先、代理兜底
    if _is_local_url(url):
        return [_OPENER_DIRECT]
    return [_OPENER_DIRECT, _OPENER_PROXY] if _has_sys_proxy() else [_OPENER_DIRECT]


def mask_url(url):
    s = str(url or "").strip()
    if not s:
        return ""
    m = re.match(r"^(https?://[^/]+/k/[^/]+)/[^/]+(/proxy/?)?$", s)
    if m:
        return m.group(1) + "/***" + (m.group(2) or "")
    if len(s) > 48:
        return s[:32] + "***" + s[-8:]
    return s[:12] + "***"


def normalize_url(url):
    s = str(url or "").strip().rstrip("/")
    if not s:
        return ""
    if not (s.startswith("https://") or s.startswith("http://")):
        raise ValueError("Jupyter URL 必须以 https:// 或 http:// 开头")
    parsed = urllib.parse.urlparse(s)
    if not parsed.netloc:
        raise ValueError("无效的 Jupyter URL")
    return s


def _load():
    try:
        with open(CFG_PATH, encoding="utf-8") as f:
            d = json.load(f)
            return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _save(obj):
    os.makedirs(CFG_DIR, exist_ok=True)
    tmp = CFG_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CFG_PATH)


def get_url():
    with _LOCK:
        return str(_load().get("url") or "").strip().rstrip("/")


def set_url(raw_url):
    u = normalize_url(raw_url)
    with _LOCK:
        data = _load()
        data["url"] = u
        data["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save(data)
    return {"ok": True, "configured": bool(u), "masked_url": mask_url(u)}


def clear_url():
    with _LOCK:
        if os.path.exists(CFG_PATH):
            try:
                os.remove(CFG_PATH)
            except OSError:
                pass
    return {"ok": True, "configured": False, "masked_url": ""}


def _req(method, path, body=None, timeout=25, base_url=None, retries=2):
    base = (base_url or get_url()).rstrip("/")
    if not base:
        raise RuntimeError("尚未配置 Jupyter URL")
    url = base + path
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    last_err = None
    # Kaggle jupyter-proxy 域名走本机代理必返 502；只走直连并增加直连重试次数，避免代理 502 掩盖真实错误
    is_kjp = "jupyter-proxy" in url
    attempts = max(4, int(retries) + 1) if is_kjp else max(1, int(retries) + 1)
    openers = [_OPENER_DIRECT] if is_kjp else _openers(url)
    for att in range(attempts):
        for op in openers:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with op.open(req, timeout=timeout) as r:
                    raw = r.read().decode("utf-8", "replace")
                    return r.status, (json.loads(raw) if raw.strip() else {})
            except urllib.error.HTTPError as e:
                if e.code in (502, 503, 504) and att + 1 < attempts:
                    last_err = e
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                # 端口明确拒绝是确定性结论：重试和换代理都不会变成功，立即返回
                if isinstance(getattr(e, "reason", e), ConnectionRefusedError):
                    raise
                last_err = e
                continue
        if att + 1 < attempts:
            time.sleep(min(8.0, 1.2 * (att + 1)))
    raise last_err if last_err else RuntimeError("Jupyter 请求失败")


def status(base_url=None, timeout=12):
    base = (base_url or get_url()).rstrip("/")
    if not base:
        return {"configured": False, "online": False, "masked_url": "", "err": "未配置 Jupyter URL"}
    try:
        code, data = _req("GET", "/api/status", timeout=timeout, base_url=base)
        return {
            "configured": True,
            "online": code == 200,
            "masked_url": mask_url(base),
            "connections": data.get("connections", 0),
            "kernels": data.get("kernels", 0),
            "started": data.get("started", ""),
            "last_activity": data.get("last_activity", ""),
        }
    except urllib.error.HTTPError as e:
        return {"configured": True, "online": False, "masked_url": mask_url(base),
                "http": e.code, "err": "HTTP %d（会话可能已过期或关闭）" % e.code}
    except Exception as e:  # noqa: BLE001
        # /api/status 偶发网络/代理 502 时回退探测 /api/kernels（Contents/kernels 直连通常稳定）
        try:
            code2, items = _req("GET", "/api/kernels", timeout=timeout, base_url=base, retries=1)
            if code2 == 200:
                return {
                    "configured": True, "online": True, "masked_url": mask_url(base),
                    "connections": 0, "kernels": len(items) if isinstance(items, list) else 1,
                    "started": "", "last_activity": "",
                }
        except Exception as e2:  # noqa: BLE001
            e = e2
        return {"configured": True, "online": False, "masked_url": mask_url(base),
                "err": str(e)[:120]}


def _ensure_kernel_id(base_url=None):
    code, items = _req("GET", "/api/kernels", timeout=15, base_url=base_url)
    if code == 200 and isinstance(items, list) and items:
        return str(items[0]["id"])
    code, created = _req("POST", "/api/kernels", {"name": "python3"}, timeout=20, base_url=base_url)
    if code in (200, 201) and isinstance(created, dict) and created.get("id"):
        return str(created["id"])
    raise RuntimeError("无法获取或创建 Jupyter Python kernel")


def _encode_rel(rel_path):
    p = str(rel_path or "").lstrip("/")
    return "/".join(urllib.parse.quote(seg, safe="") for seg in p.split("/") if seg)


def list_dir(rel_path="", timeout=20, base_url=None):
    ep = "/api/contents" + (("/" + _encode_rel(rel_path)) if rel_path else "")
    code, data = _req("GET", ep, timeout=timeout, base_url=base_url)
    if code != 200:
        return []
    return data.get("content") or []


def upload_text(rel_path, content, timeout=120, base_url=None):
    ep = "/api/contents/" + _encode_rel(rel_path)
    body = {"type": "file", "format": "text", "content": content}
    code, data = _req("PUT", ep, body=body, timeout=timeout, base_url=base_url)
    if code not in (200, 201):
        raise RuntimeError("上传 %s 失败：HTTP %d" % (rel_path, code))
    return data


def read_text(rel_path, timeout=60, base_url=None):
    ep = "/api/contents/" + _encode_rel(rel_path) + "?content=1&type=file&format=text"
    try:
        code, data = _req("GET", ep, timeout=timeout, base_url=base_url)
        if code == 200 and isinstance(data, dict):
            return str(data.get("content") or "")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return ""
        raise
    return ""


def download_file(rel_path, local_path, timeout=180, base_url=None):
    ep = "/api/contents/" + _encode_rel(rel_path) + "?content=1&type=file&format=base64"
    base = (base_url or get_url()).rstrip("/")
    url = base + ep
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    tmp = local_path + ".part"
    # 只用 requests 流式下载：urllib 直连 kkb jupyter-proxy 域名实测仅 ~0.04MB/s（128MB 权重会卡 50 分钟），
    # 而 requests 约 5MB/s；失败重试 3 次，不再回退 urllib。
    last = None
    for att in range(3):
        try:
            import requests  # noqa: PLC0415
            r = requests.get(url, timeout=(20, max(30, int(timeout))), stream=True)
            if r.status_code != 200:
                raise RuntimeError("HTTP %d" % r.status_code)
            buf = bytearray()
            for chunk in r.iter_content(1024 * 256):
                buf.extend(chunk)
            raw = base64.b64decode(json.loads(bytes(buf).decode("utf-8")).get("content") or "")
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, local_path)
            return len(raw)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 + att * 3)
    raise RuntimeError("下载 %s 失败：%s" % (rel_path, str(last)[:160]))


def _ws_exec(base, kernel_id, code, timeout=60):
    import site, sys
    try:
        import websockets  # noqa: PLC0415
    except ImportError:
        us = site.getusersitepackages()
        if us and os.path.isdir(us) and us not in sys.path:
            sys.path.append(us)
        import websockets  # noqa: PLC0415

    ws_base = "wss://" + base[8:] if base.startswith("https://") else "ws://" + base[7:]
    sid = uuid.uuid4().hex
    msg_id = uuid.uuid4().hex
    ws_url = "%s/api/kernels/%s/channels?session_id=%s" % (ws_base, urllib.parse.quote(kernel_id), sid)
    req_msg = {
        "header": {
            "msg_id": msg_id, "username": "nce-studio", "session": sid,
            "msg_type": "execute_request", "version": "5.3",
        },
        "parent_header": {},
        "metadata": {},
        "content": {
            "code": code, "silent": False, "store_history": False,
            "user_expressions": {}, "allow_stdin": False, "stop_on_error": True,
        },
        "channel": "shell",
    }

    async def _run(proxy_arg):
        stdout_buf, stderr_buf = [], []
        err_obj = None
        done = False
        async with websockets.connect(ws_url, open_timeout=30, max_size=8 * 1024 * 1024, proxy=proxy_arg) as ws:
            await ws.send(json.dumps(req_msg))
            deadline = time.time() + timeout
            while time.time() < deadline:
                rem = max(0.5, deadline - time.time())
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                except asyncio.TimeoutError:
                    break
                msg = json.loads(raw)
                parent = (msg.get("parent_header") or {}).get("msg_id")
                if parent != msg_id:
                    continue
                mtype = msg.get("msg_type") or (msg.get("header") or {}).get("msg_type")
                content = msg.get("content") or {}
                if mtype == "stream":
                    if content.get("name") == "stderr":
                        stderr_buf.append(content.get("text") or "")
                    else:
                        stdout_buf.append(content.get("text") or "")
                elif mtype == "error":
                    err_obj = {"ename": content.get("ename"), "evalue": content.get("evalue"),
                               "traceback": "\n".join(content.get("traceback") or [])[-800:]}
                elif mtype == "execute_reply":
                    done = True
                    if content.get("status") == "error" and not err_obj:
                        err_obj = {"ename": content.get("ename"), "evalue": content.get("evalue")}
                    break
        return {
            "ok": done and err_obj is None,
            "stdout": "".join(stdout_buf),
            "stderr": "".join(stderr_buf),
            "error": err_obj,
        }

    is_kjp = "jupyter-proxy" in ws_url
    proxy_modes = [None] if is_kjp else ([None, True] if _has_sys_proxy() else [None])
    last_err = None
    n_att = 4 if is_kjp else 2
    for att in range(n_att):
        for pm in proxy_modes:
            try:
                res = asyncio.run(_run(pm))
                # 连接已建立但超时未收到 execute_reply 时，若为短命令幂等查询也不盲重试，交由上层处理
                return res
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if att + 1 < n_att:
            time.sleep(1.5 * (att + 1))
    raise last_err if last_err else RuntimeError("Jupyter WebSocket 执行失败")


def exec_code(code, timeout=60, base_url=None):
    base = (base_url or get_url()).rstrip("/")
    if not base:
        raise RuntimeError("尚未配置 Jupyter URL")
    kid = _ensure_kernel_id(base_url=base)
    return _ws_exec(base, kid, code, timeout=timeout)


def probe(base_url=None):
    st = status(base_url=base_url)
    if not st.get("online"):
        return st
    snippet = r"""
import os, shutil, subprocess, json
gpus = []
try:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True)
    gpus = [x.strip() for x in out.splitlines() if x.strip()]
except Exception as e:
    gpus = ["ERR:" + str(e)[:80]]
free_w = round(shutil.disk_usage("/kaggle/working").free / 1e9, 1) if os.path.exists("/kaggle/working") else 0
free_t = round(shutil.disk_usage("/tmp").free / 1e9, 1)
mem_gb = 0
try:
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemTotal:"):
                mem_gb = round(int(ln.split()[1]) / 1048576, 1)
except Exception:
    pass
print("PROBE_JSON:" + json.dumps({"cwd": os.getcwd(), "gpus": gpus, "ram_gb": mem_gb, "disk_working_gb": free_w, "disk_tmp_gb": free_t}))
"""
    try:
        res = exec_code(snippet, timeout=30, base_url=base_url)
        for ln in (res.get("stdout") or "").splitlines():
            if ln.startswith("PROBE_JSON:"):
                st.update(json.loads(ln[11:]))
        st["exec_ok"] = bool(res.get("ok"))
    except Exception as e:  # noqa: BLE001
        st["exec_ok"] = False
        st["exec_err"] = str(e)[:140]
    return st


def start_background(remote_script, log_rel="pack_live.log", pid_rel="pack.pid", base_url=None, args=None):
    """在远端启动脱离 WebSocket 的后台 Python 进程，立即返回 PID。"""
    launcher = (
        "import os, subprocess, sys, json\n"
        "cwd = '/kaggle/working'\n"
        "os.makedirs(cwd, exist_ok=True)\n"
        "script = os.path.join(cwd, %r)\n"
        "logp = os.path.join(cwd, %r)\n"
        "pidp = os.path.join(cwd, %r)\n"
        "os.makedirs(os.path.dirname(logp) or '.', exist_ok=True)\n"
        "os.makedirs(os.path.dirname(pidp) or '.', exist_ok=True)\n"
        "env = dict(os.environ)\n"
        "env['PYTHONUNBUFFERED'] = '1'\n"
        "env.pop('PYTORCH_CUDA_ALLOC_CONF', None)\n"
        "lf = open(logp, 'w', encoding='utf-8')\n"
        "p = subprocess.Popen([sys.executable, '-u', script] + %r, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "open(pidp, 'w').write(str(p.pid))\n"
        "print('STARTED_PID:' + str(p.pid))\n"
    ) % (remote_script, log_rel, pid_rel, [str(a) for a in (args or [])])
    res = exec_code(launcher, timeout=120, base_url=base_url)
    pid = 0
    for ln in (res.get("stdout") or "").splitlines():
        if ln.startswith("STARTED_PID:"):
            pid = int(ln.split(":", 1)[1].strip() or "0")
    if not pid:
        err = res.get("error") or res.get("stderr") or res.get("stdout")
        if isinstance(err, dict):
            err = "%s: %s" % (err.get("ename") or "", err.get("evalue") or "")
        raise RuntimeError("启动后台任务失败：%s" % str(err)[:240])
    return pid


def is_pid_alive(pid, base_url=None):
    if not pid:
        return False
    code = (
        "import os\n"
        "try:\n"
        "  os.kill(%d, 0)\n"
        "  st = open('/proc/%d/stat').read().split()[2]\n"
        "  print('ALIVE:' + ('0' if st == 'Z' else '1'))\n"
        "except Exception:\n"
        "  print('ALIVE:0')\n"
    ) % (int(pid), int(pid))
    res = exec_code(code, timeout=20, base_url=base_url)
    return "ALIVE:1" in (res.get("stdout") or "")


def stop_pid(pid, base_url=None):
    if not pid:
        return False
    code = (
        "import os, signal\n"
        "try:\n"
        "  os.killpg(os.getpgid(%d), signal.SIGTERM)\n"
        "  print('STOPPED:1')\n"
        "except Exception:\n"
        "  try:\n"
        "    os.kill(%d, signal.SIGTERM); print('STOPPED:1')\n"
        "  except Exception:\n"
        "    print('STOPPED:0')\n"
    ) % (int(pid), int(pid))
    res = exec_code(code, timeout=20, base_url=base_url)
    return "STOPPED:1" in (res.get("stdout") or "")
