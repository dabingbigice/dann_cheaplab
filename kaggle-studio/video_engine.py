# -*- coding: utf-8 -*-
"""Kaggle 视频生成执行引擎（纯 REST，无 CLI 依赖）。

与 kaggle-gen（生图）共用同一份 API Token，但独立 kernel 与独立配置：
  - kernel:   state/video_config.json 里的 kernel_slug（默认 liaobing273/nce-video-gen）
  - 机器:     NvidiaTeslaT4（Kaggle 的 T4 实例为 2×T4 + 29GB RAM，两卡同机）
  - 产物:     /kaggle/working/outputs/*.mp4 → 下载到调用方指定目录

为什么默认走 REST、CLI 作补充：REST 无额外依赖即可跑完 push + status + output；
但运行期间 REST `/kernels/output` 常返回空日志，因此本机已安装 Kaggle CLI 时，
`logs()` 会自动回退到 `kaggle kernels logs <slug> -f` 抓取实时流式日志。

对外接口：
  credentials() / config() / set_config(**kw)
  push_notebook(code, slug=None, gpu=True, machine=None, title=None)
  status(slug=None) / logs(slug=None, n=80) / download(dest, exts=(".mp4",))
"""
import base64
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "state")
CONFIG_PATH = os.path.join(STATE, "video_config.json")
API_BASE = "https://www.kaggle.com/api/v1"
_OPENER_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_OPENER_PROXY = urllib.request.build_opener()
# 兼容旧代码里引用 _OPENER 的地方
_OPENER = _OPENER_PROXY

# 当前视频工坊激活账号的凭证覆盖（避免误用 ~/.kaggle 下其他账号的 token 去查状态/日志）
_CRED_OVERRIDE = {}


def set_active_credentials(token="", username="", key=""):
    _CRED_OVERRIDE["token"] = token or ""
    _CRED_OVERRIDE["username"] = username or ""
    _CRED_OVERRIDE["key"] = key or ""


def _proxy_url():
    """探测本机可用 HTTP(S) 代理（优先环境变量，其次系统代理）。"""
    for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        v = os.environ.get(k)
        if v:
            return v
    try:
        px = urllib.request.getproxies()
        return px.get("https") or px.get("http") or ""
    except Exception:  # noqa: BLE001
        return ""


def _opener_list():
    px = _proxy_url()
    if px:
        return [_OPENER_PROXY, _OPENER_DIRECT]
    return [_OPENER_DIRECT]


def _open_url(req, timeout=60):
    last = None
    for op in _opener_list():
        try:
            return op.open(req, timeout=timeout)
        except urllib.error.HTTPError:
            raise
        except Exception as e:  # noqa: BLE001
            last = e
            continue
    raise last if last else RuntimeError("网络请求失败")

DEFAULTS = {
    "owner": "",                      # 由 account_manager 当前激活账号动态提供
    "kernel_slug": os.environ.get("VIDEO_STUDIO_KERNEL_NAME") or "dann-cheaplab-gen",
    "title": "AI Short Drama Gen",
    "machine_shape": "NvidiaTeslaT4",
    "strategy": "i2v_keyframe",       # i2v_keyframe（FLUX.2 锁脸关键帧 + Wan2.2-5B-Turbo 4步 I2V）| parallel | pipeline | quality_a14b
    "style": "cn_drama",
    "aspect": "9:16",
    "letterbox": False,
    "trailer_hook": False,
    "seed": -1,
    "width": 480, "height": 832,
    "frames": 81, "fps": 24, "steps": 4,
    "poll_interval_sec": 35,
    "job_timeout_sec": 36000,
    "auto_switch_quota": True,        # 额度不足或耗尽时自动切换下一有额度账号并续跑未完成任务
    "quota_handoff_min_left": 2,      # 运行中剩余免费额度 <= 该分钟数时触发安全切号（防止误烧 Pay-to-Scale）
    "quota_min_target": 20,           # 选号/提交前要求的最低剩余免费额度（分钟）
    "quota_max_handoffs": 3,          # 单集自动接力切号上限
    "no_subtitles": True,             # 默认不烧录/不生产任何字幕（保持纯净无字幕画面）
    "upscale_1080p": True,            # 默认使用 ByteDance SeedVR2-7B-Sharp 将 480p 超分至 1080p
    "mail_sr_shots": False,           # 默认不发单镜 1080p 邮件，只邮件发送最终合并 1080p 成片
    "keep_sr_shots": False,           # 默认合成校验后清理单镜 1080p 片段，仅保留最终 1080p 成片
}

_CACHE_LOCK = threading.RLock()
_STATUS_CACHE = {}   # slug -> (ts, dict)
_LOGS_CACHE = {}     # (slug, n) -> (ts, list)
STATUS_TTL = 15.0
LOGS_TTL = 5.0

os.makedirs(STATE, exist_ok=True)


def invalidate_cache(slug=None):
    """清空状态与日志短缓存（切换账号 / 推送新版本后调用）。"""
    with _CACHE_LOCK:
        if slug:
            _STATUS_CACHE.pop(slug, None)
            for k in [k for k in _LOGS_CACHE if k[0] == slug]:
                _LOGS_CACHE.pop(k, None)
        else:
            _STATUS_CACHE.clear()
            _LOGS_CACHE.clear()


# ------------------------------------------------------------------ 基础

def jload(p, default):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def jsave(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def config():
    cfg = dict(DEFAULTS)
    cfg.update(jload(CONFIG_PATH, {}) or {})
    return cfg


def set_config(**kw):
    cfg = config()
    cfg.update({k: v for k, v in kw.items() if v is not None})
    jsave(CONFIG_PATH, cfg)
    return cfg


def _cred_dir():
    return os.environ.get("VIDEO_STUDIO_KAGGLE_CRED_DIR") or os.environ.get("KAGGLE_CONFIG_DIR") or os.path.join(
        os.path.expanduser("~"), ".kaggle")


def _token():
    tok = _CRED_OVERRIDE.get("token") or ""
    if tok.startswith("KGAT_"):
        return tok
    tok = os.environ.get("KAGGLE_API_TOKEN")
    if tok and tok.startswith("KGAT_"):
        return tok
    tp = os.path.join(_cred_dir(), "access_token")
    if os.path.exists(tp):
        raw = open(tp, encoding="utf-8").read().strip()
        if raw.startswith("KGAT_"):
            return raw
    return ""


def _basic_auth():
    u = _CRED_OVERRIDE.get("username") or os.environ.get("KAGGLE_USERNAME")
    k = _CRED_OVERRIDE.get("key") or os.environ.get("KAGGLE_KEY")
    if not (u and k):
        jp = os.path.join(_cred_dir(), "kaggle.json")
        d = jload(jp, {})
        u, k = d.get("username"), d.get("key")
    if u and k:
        return base64.b64encode(("%s:%s" % (u, k)).encode()).decode()
    return ""


def _auth_header():
    tok = _token()
    if tok:
        return {"Authorization": "Bearer " + tok}
    b = _basic_auth()
    if b:
        return {"Authorization": "Basic " + b}
    raise RuntimeError("缺少 Kaggle 凭证：~/.kaggle/access_token 或 kaggle.json")


def credentials():
    tok = _token()
    return {
        "configured": bool(tok or _basic_auth()),
        "auth": "api-token" if tok else ("key" if _basic_auth() else "none"),
        "help": ("凭证已就绪（API Token）" if tok else
                 ("凭证已就绪（kaggle.json）" if _basic_auth() else
                  "未配置：Kaggle → Account → Create API Token，放到 ~/.kaggle/access_token")),
    }


def api(method, path, body=None, timeout=60, retries=3):
    """Kaggle REST 调用。网络抖动/超时自动重试，429 由调用方决定是否继续等。"""
    url = API_BASE + path
    headers = _auth_header()
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with _open_url(req, timeout=timeout) as r:
                raw = r.read().decode("utf-8", "replace")
                return r.status, (json.loads(raw) if raw.strip() else {})
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            try:
                return e.code, json.loads(raw)
            except Exception:  # noqa: BLE001
                return e.code, {"error": raw[:300]}
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 + attempt * 3)
    raise RuntimeError("Kaggle API 请求失败：%s" % last) from last


# ------------------------------------------------------------------ kernel

def _slug_pair(slug=None):
    cfg = config()
    if slug and "/" in slug:
        owner, name = slug.split("/", 1)
        return owner, name
    owner = str(cfg.get("owner") or "").strip()
    name = cfg.get("kernel_slug") or DEFAULTS["kernel_slug"]
    if not owner:
        # owner 默认是空串：不补全就会拿 userName= 去查，Kaggle 直接 403
        # （Permission 'kernels.get' was denied），状态/日志/下载全部失效。
        # 与提交路径保持一致：按当前激活账号的视频 kernel 解析。
        try:
            import account_manager as ACC  # noqa: PLC0415
            acc = ACC.active_account()
            resolved = ACC.video_kernel_slug(acc) if acc else ""
            if "/" in resolved:
                owner, name = resolved.split("/", 1)
        except Exception:  # noqa: BLE001
            pass
    return owner, name


def _notebook(text, title):
    nb = {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {},
                   "outputs": [], "source": text.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    return nb


def push_notebook(code, slug=None, gpu=True, machine=None, title=None, internet=True):
    """把一段 Python 源码作为 notebook 推到 Kaggle 并触发运行。"""
    cfg = config()
    owner, name = _slug_pair(slug)
    base_title = title or cfg.get("title") or DEFAULTS["title"]
    eff_title = base_title if owner == "labkust" else ("%s %s" % (base_title, owner))
    body = {
        "slug": "%s/%s" % (owner, name),
        "newTitle": eff_title,
        "text": json.dumps(_notebook(code, eff_title), ensure_ascii=False),
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": bool(gpu),
        "enableInternet": bool(internet),
        "machineShape": machine or cfg.get("machine_shape") or "NvidiaTeslaT4",
        "datasetSources": [], "competitionSources": [], "kernelSources": [], "modelSources": [],
    }
    status, data = api("POST", "/kernels/push", body, timeout=120)
    if (status != 200 or data.get("hasError")) and "already in use" in str(data.get("error") or data.get("message") or "").lower():
        alt_title = "%s %s %s" % (base_title, owner, time.strftime("%m%d%H%M"))
        body["newTitle"] = alt_title
        body["text"] = json.dumps(_notebook(code, alt_title), ensure_ascii=False)
        status, data = api("POST", "/kernels/push", body, timeout=120)
    if status != 200 or data.get("hasError"):
        raise RuntimeError("推送失败：%s" % (data.get("error") or data.get("message") or data)[:400])
    ref = (data.get("ref") or "").lstrip("/").replace("code/", "", 1)
    if "/" in ref:
        real_owner = ref.split("/", 1)[0]
        if not slug and real_owner and real_owner != cfg.get("owner"):
            set_config(owner=real_owner)  # 仅未显式指定 slug 时回写默认 owner
    invalidate_cache("%s/%s" % (owner, name))
    return {"ok": True, "ref": ref, "version": data.get("versionNumber"), "url": data.get("url")}


def status(slug=None, retries=2, use_cache=False):
    """查询 kernel 状态。Kaggle 对状态接口限流（429），命中后指数退避重试。"""
    owner, name = _slug_pair(slug)
    key = "%s/%s" % (owner, name)
    if use_cache:
        with _CACHE_LOCK:
            hit = _STATUS_CACHE.get(key)
            if hit and time.time() - hit[0] < STATUS_TTL:
                return dict(hit[1])
    q = urllib.parse.urlencode({"userName": owner, "kernelSlug": name})
    code, data = 0, {}
    for attempt in range(retries):
        try:
            code, data = api("GET", "/kernels/status?" + q, timeout=15 if use_cache else 35, retries=1 if use_cache else 2)
        except Exception as e:  # noqa: BLE001
            return {"status": "unknown", "transient": True, "error": str(e)[:160]}
        if code == 200:
            break
        if code == 429:
            if use_cache:
                break
            time.sleep(3 + attempt * 4)
            continue
        break
    if code == 404:
        res = {"status": "not_created", "failure": "", "isComplete": False, "transient": False}
    elif code == 429:
        # 命中 Kaggle 限流后写入 90s 冷却缓存，避免前端/轮询叠加把限流窗口越顶越长
        res = {"status": "unknown", "transient": True, "http": 429, "error": "Kaggle API 429 限流冷却中（90s）"}
        with _CACHE_LOCK:
            _STATUS_CACHE[key] = (time.time() + (90.0 - STATUS_TTL), dict(res))
        return res
    elif code != 200:
        # 5xx 属于暂时性错误：不能当成 kernel 失败，调用方应继续等
        res = {"status": "unknown", "transient": True, "http": code,
               "error": str(data)[:200]}
    else:
        res = {
            "status": (data.get("status") or "unknown").lower(),
            "failure": data.get("failureMessage") or "",
            "isComplete": (data.get("status") or "").lower() in ("complete", "error", "cancelled", "cancelacknowledged"),
        }
    with _CACHE_LOCK:
        _STATUS_CACHE[key] = (time.time(), dict(res))
    return res


def _output_payload(slug=None, timeout=90):
    owner, name = _slug_pair(slug)
    q = urllib.parse.urlencode({"userName": owner, "kernelSlug": name})
    code, data = api("GET", "/kernels/output?" + q, timeout=timeout, retries=1 if timeout <= 20 else 3)
    return code, (data if isinstance(data, dict) else {})


def _parse_log(raw):
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except Exception:  # noqa: BLE001
            parsed = None
        if isinstance(parsed, list):
            raw = parsed
        else:
            raw = []
    out = []
    for item in raw or []:
        if isinstance(item, dict):
            d = str(item.get("data", "")).rstrip()
            if d:
                out.append(d)
        elif item:
            out.append(str(item).rstrip())
    return out


def find_cli():
    """查找本机可用的 kaggle.exe（优先与当前 Python 同环境的 Scripts 目录）。"""
    cands = [
        os.path.join(os.path.dirname(os.sys.executable), "Scripts", "kaggle.exe"),
        os.path.join(os.path.expanduser("~"), ".local", "bin", "kaggle"),
        shutil.which("kaggle") or "",
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    return ""


def _fix_mojibake(s):
    if "â–" in s or "Ã" in s:
        for enc in ("cp1252", "latin-1"):
            try:
                return s.encode(enc).decode("utf-8")
            except Exception:  # noqa: BLE001
                pass
    return s


def _cli_stream_logs(slug, n=80, timeout=25):
    """运行期 REST /kernels/output 常返回空日志；使用 kaggle CLI logs -f 抓取实时日志（保留代理与当前账号凭证）。"""
    cli = find_cli()
    if not cli or not slug:
        return []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # 关键修复：本机直连 www.kaggle.com 会超时，不能删除代理！把可用代理显式传给 CLI。
    px = _proxy_url()
    if px:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env[k] = px
    tok = _token()
    if tok:
        env["KAGGLE_API_TOKEN"] = tok
    elif _basic_auth():
        u = _CRED_OVERRIDE.get("username") or env.get("KAGGLE_USERNAME") or ""
        k = _CRED_OVERRIDE.get("key") or env.get("KAGGLE_KEY") or ""
        if u and k:
            env["KAGGLE_USERNAME"], env["KAGGLE_KEY"] = u, k
    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out = ""
    timed_out = False
    try:
        p = subprocess.run([cli, "kernels", "logs", slug, "-f"], capture_output=True, text=True,
                           env=env, timeout=timeout, encoding="utf-8", errors="replace",
                           creationflags=no_win)
        out = (p.stdout or "") + "\n" + (p.stderr or "")
    except subprocess.TimeoutExpired as te:
        timed_out = True
        for v in (te.stdout, te.stderr):
            if v:
                out += (v.decode("utf-8", "replace") if isinstance(v, bytes) else v) + "\n"
    except Exception as e:  # noqa: BLE001
        return ["[Kaggle 日志通道异常] 无法启动 CLI：%s" % str(e)[:120]]

    # CLI 自身报错（缺依赖/401/403/网络超时）绝不能当成“云端训练日志”刷屏返回
    if "Traceback (most recent call last)" in out or "ModuleNotFoundError" in out:
        err_lines = [ln.strip() for ln in out.splitlines() if "Error" in ln or "Module" in ln]
        return ["[Kaggle CLI 异常] " + (err_lines[-1] if err_lines else "CLI 内部报错，请检查 python-dotenv 与登录凭证")[:160]]
    if ("WinError 10060" in out or "ConnectTimeout" in out or "Connection timed out" in out) and not timed_out:
        return ["[Kaggle 日志通道] 连接 Kaggle 超时（代理 %s 未生效或网络波动），稍后自动重试…" % (px or "未设置")]
    if ("401" in out and ("Unauthorized" in out or "Client Error" in out)) or "403 Client Error" in out:
        return ["[Kaggle 日志权限不足] 当前激活账号无权读取 kernel %s（它可能属于另一个 Kaggle 用户名）。" % slug]

    lines = []
    skip_prefixes = (
        "Warning: Looks like you're using",
        "Loading weights:",
        "Fetching ",
        "Disabling torchao",
        "/usr/local/lib/python",
        "warnings.warn(",
        "0.00s - ",
        "The config attributes",
        "Warning: You are sending unauthenticated",
    )
    for raw_ln in out.replace("\r", "\n").splitlines():
        s = _fix_mojibake(raw_ln.strip())
        if not s or s.startswith(skip_prefixes) or s.startswith("File \""):
            continue
        lines.append(s)
    return lines[-n:] if lines else []


def logs(slug=None, n=80, use_cache=False):
    owner, name = _slug_pair(slug)
    full_slug = "%s/%s" % (owner, name)
    ckey = (full_slug, int(n))
    if use_cache:
        with _CACHE_LOCK:
            hit = _LOGS_CACHE.get(ckey)
            if hit and time.time() - hit[0] < LOGS_TTL:
                return list(hit[1])
    lines = []
    try:
        code, data = _output_payload(slug, timeout=18 if use_cache else 60)
        if code == 200:
            lines = _parse_log(data.get("log") or data.get("logNullable") or [])
        elif code == 429:
            msg = ["[限流保护] Kaggle 日志接口 429 冷却中，将在约 90s 后自动重试…"]
            with _CACHE_LOCK:
                _LOGS_CACHE[ckey] = (time.time() + (90.0 - LOGS_TTL), list(msg))
            return msg
    except Exception:  # noqa: BLE001
        lines = []
    # 运行期间 REST /kernels/output 常为空，自动回退到 kaggle CLI 流式抓取实时日志
    if not lines:
        lines = _cli_stream_logs(full_slug, n=n, timeout=25 if use_cache else 40)
    if lines and any("429 Client Error" in ln or "rate limited" in ln.lower() for ln in lines):
        msg = ["[限流保护] Kaggle 日志接口 429 冷却中，将在约 90s 后自动重试…"]
        with _CACHE_LOCK:
            _LOGS_CACHE[ckey] = (time.time() + (90.0 - LOGS_TTL), list(msg))
        return msg
    res = lines[-n:] if lines else []
    with _CACHE_LOCK:
        _LOGS_CACHE[ckey] = (time.time(), list(res))
    return res


def files(slug=None):
    """列出云端产物：[(name, url, size)]。"""
    code, data = _output_payload(slug)
    if code != 200:
        return []
    out = []
    for f in data.get("files") or []:
        if not isinstance(f, dict):
            continue
        name = os.path.basename(f.get("name") or f.get("fileName") or "")
        url = f.get("url") or f.get("signedUrl") or ""
        if name:
            out.append((name, url, f.get("totalBytes") or f.get("size") or 0))
    return out


def download(dest, exts=(".mp4", ".json", ".jpg", ".png"), slug=None, only=None):
    """下载云端产物到 dest。only 可指定文件名集合（精确匹配）。"""
    os.makedirs(dest, exist_ok=True)
    got = []
    for name, url, _size in files(slug):
        if not name.lower().endswith(tuple(exts)):
            continue
        if only and name not in only:
            continue
        dst = os.path.join(dest, name)
        if url:
            ok_dl = False
            for op in _opener_list():
                try:
                    with op.open(url, timeout=600) as r, open(dst + ".part", "wb") as f:
                        while True:
                            chunk = r.read(1 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
                    os.replace(dst + ".part", dst)
                    got.append(dst)
                    ok_dl = True
                    break
                except Exception:  # noqa: BLE001
                    continue
            if not ok_dl and os.path.exists(dst + ".part"):
                try:
                    os.remove(dst + ".part")
                except OSError:
                    pass
    return got


def wait(slug=None, timeout=None, poll=None, on_tick=None):
    """轮询直到完成；on_tick(dict) 用于把状态写回任务。"""
    cfg = config()
    timeout = timeout or int(cfg.get("job_timeout_sec") or 5400)
    poll = poll or int(cfg.get("poll_interval_sec") or 20)
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = status(slug)
        if on_tick:
            on_tick(st)
        if st.get("status") in ("complete", "error", "cancelled") and not st.get("transient"):
            return st
        time.sleep(poll)
    return {"status": "timeout", "isComplete": False}
