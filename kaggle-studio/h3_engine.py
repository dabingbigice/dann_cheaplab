# -*- coding: utf-8 -*-
"""MiniMax-H3（ComfyUI on Kaggle）本地引擎。

职责：
- 把 remote/h3_boot.py、remote/h3_run.py 上传到 Kaggle 会话的 /kaggle/working/h3/
- 一键引导：装 ComfyUI + ComfyUI-GGUF + 下载 GGUF 权重 + 启动服务（后台进程，不占 WebSocket）
- 心跳保活：定时执行极小代码单元，避免网页版 Notebook 因闲置断开
- 提交镜头批次、轮询状态、把成片实时下载回本机

所有 Kaggle 交互都走 jupyter_engine（Jupyter Proxy 直连），不打印明文 Token。
"""
import hashlib
import json
import os
import threading
import time

import jupyter_engine as J

HERE = os.path.dirname(os.path.abspath(__file__))
REMOTE = os.path.join(HERE, "remote")
STATE_DIR = os.path.join(HERE, "state")
CFG_PATH = os.path.join(STATE_DIR, "h3_config.json")
WORK = "h3"

DEFAULTS = {
    "unet": "minimax_h3_fl2va_pruned-Q5_0.gguf",
    "clip": "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
    "video_vae": "minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
    "lora": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
    "turbo": False,
    "lora_strength": 1.0,
    "steps": 20,
    "width": 864,
    "height": 480,
    "fps": 24,
    "clip_sec": 3.04,
    "keepalive_sec": 240,
}

_LOCK = threading.RLock()
_KA = {"running": False, "last_ok": "", "last_err": "", "pings": 0}
_KA_THREAD = None
_KA_STOP = threading.Event()


def _jload(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def _jsave(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def config():
    cfg = dict(DEFAULTS)
    cfg.update(_jload(CFG_PATH, {}) or {})
    return cfg


def set_config(patch):
    cfg = config()
    for k, v in (patch or {}).items():
        if k in DEFAULTS:
            cfg[k] = v
    _jsave(CFG_PATH, cfg)
    return cfg


def _frames_for(sec):
    """H3 时长按 17k+5 网格对齐（24fps）。"""
    n = max(5, int(round(float(sec) * 24)))
    return n + (5 - (n % 17)) % 17


# ---------------------------------------------------------------- 远端准备

def _sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def push_scripts(force=False):
    """上传 worker 脚本；内容变化才重传。"""
    out = {}
    for name in ("h3_boot.py", "h3_run.py", "patch_gguf.py", "h3_cond_nodes.py"):
        path = os.path.join(REMOTE, name)
        with open(path, encoding="utf-8") as f:
            src = f.read()
        rel = "%s/%s" % (WORK, name)
        cur = J.read_text(rel)
        if force or cur.strip() != src.strip():
            J.upload_text(rel, src)
            out[name] = "uploaded"
        else:
            out[name] = "unchanged"
    return out


def ensure_dirs():
    J.exec_code("import os;os.makedirs('/kaggle/working/h3/jobs',exist_ok=True);"
                "os.makedirs('/kaggle/working/h3/out',exist_ok=True);print('OK')", timeout=120)


def bootstrap():
    ensure_dirs()
    push_scripts()
    pid = J.start_background("%s/h3_boot.py" % WORK, log_rel="%s/boot_console.log" % WORK,
                             pid_rel="%s/boot.pid" % WORK)
    return {"ok": True, "pid": pid, "status": boot_status()}


def boot_status():
    raw = J.read_text("%s/boot_status.json" % WORK)
    try:
        st = json.loads(raw) if raw.strip() else {}
    except Exception:  # noqa: BLE001
        st = {}
    if not st:
        st = {"stage": "none", "pct": 0, "msg": "尚未开始引导", "done": False}
    tail = J.read_text("%s/boot_console.log" % WORK)
    st["log_tail"] = "\n".join([ln for ln in tail.splitlines() if ln.strip()][-6:])[-800:]
    return st


def server_ready(timeout=15):
    code = (
        "import json,urllib.request\n"
        "try:\n"
        "  d=json.loads(urllib.request.urlopen('http://127.0.0.1:8188/system_stats',timeout=8).read())\n"
        "  print('READY:'+json.dumps({'vram_total':[x.get('vram_total') for x in d.get('devices',[])]}))\n"
        "except Exception as e:\n"
        "  print('NOTREADY:'+str(e)[:80])\n"
    )
    res = J.exec_code(code, timeout=timeout)
    out = res.get("stdout") or ""
    ok = "READY:" in out
    return {"ok": ok, "detail": out.strip()[:300]}


def restart_server():
    """重启 ComfyUI（改启动参数或打完补丁后调用），并等待就绪。"""
    code = """import os, sys, signal, time, subprocess
try:
    pid = int(open('/kaggle/working/h3/comfy.pid').read().strip() or 0)
    os.killpg(os.getpgid(pid), signal.SIGTERM)
    print('KILLED')
except Exception:
    print('KILL_SKIP')
time.sleep(5)
print(subprocess.run([sys.executable, '/kaggle/working/h3/patch_gguf.py'], capture_output=True, text=True).stdout.strip())
r = subprocess.run([sys.executable, '-u', '/kaggle/working/h3/h3_boot.py', '--server-only'], capture_output=True, text=True, timeout=420)
print(r.stdout[-800:]); print(r.stderr[-800:])
"""
    res = J.exec_code(code, timeout=460)
    out = (res.get("stdout") or "")
    return {"ok": "COMFY_READY" in out, "out": out[-400:],
            "error": (res.get("error") or {}).get("evalue") if res.get("error") else ""}



def fetch_lora(lora_name=None):
    """补下 turbo LoRA（引导脚本不含，体积小、可后补）。"""
    cfg = config()
    name = lora_name or cfg["lora"]
    code = (
        "import os, shutil\n"
        "from huggingface_hub import hf_hub_download\n"
        "d = '/root/h3models/loras'\n"
        "os.makedirs(d, exist_ok=True)\n"
        "p = hf_hub_download(repo_id='Comfy-Org/MiniMax-H3', filename='loras/' + %r, local_dir='/root/h3models/_dl')\n"
        "shutil.move(p, os.path.join(d, %r))\n"
        "print('LORA_OK:' + os.path.join(d, %r))\n"
    ) % (name, name, name)
    res = J.exec_code(code, timeout=1800)
    return {"ok": "LORA_OK:" in (res.get("stdout") or ""), "out": (res.get("stdout") or "").strip()[-200:],
            "error": (res.get("error") or {}).get("evalue") if res.get("error") else ""}


# ---------------------------------------------------------------- 心跳保活

def keepalive_once():
    st = J.status()
    ok = bool(st.get("online"))
    if ok:
        res = J.exec_code("print('KA')", timeout=25)
        ok = "KA" in (res.get("stdout") or "")
        if not ok:
            _KA["last_err"] = str(res.get("error") or res.get("stderr") or "")[:200]
    else:
        _KA["last_err"] = str(st.get("err") or "会话离线")[:200]
    with _LOCK:
        _KA["last_ok"] = time.strftime("%Y-%m-%d %H:%M:%S") if ok else _KA.get("last_ok", "")
        _KA["pings"] = int(_KA.get("pings") or 0) + 1
    return ok


def _ka_loop(interval):
    while not _KA_STOP.wait(interval):
        try:
            keepalive_once()
        except Exception as e:  # noqa: BLE001
            _KA["last_err"] = str(e)[:200]


def keepalive_start(interval=None):
    global _KA_THREAD
    with _LOCK:
        if _KA_THREAD and _KA_THREAD.is_alive():
            return {"ok": True, "running": True, "note": "已在运行"}
        _KA_STOP.clear()
        sec = int(interval or config().get("keepalive_sec") or 240)
        _KA_THREAD = threading.Thread(target=_ka_loop, args=(max(60, sec),), daemon=True,
                                      name="h3-keepalive")
        _KA_THREAD.start()
        _KA["running"] = True
    return {"ok": True, "running": True, "interval": sec}


def keepalive_stop():
    global _KA_THREAD
    with _LOCK:
        _KA_STOP.set()
        _KA["running"] = False
    return {"ok": True, "running": False}


def keepalive_status():
    with _LOCK:
        alive = bool(_KA_THREAD and _KA_THREAD.is_alive())
        return {"running": alive, "last_ok": _KA.get("last_ok", ""),
                "last_err": _KA.get("last_err", ""), "pings": _KA.get("pings", 0)}


# ---------------------------------------------------------------- 任务

def run_batch(items, batch=None, prefix=None):
    """items: [{id, prompt, width, height, length|clip_sec, steps, seed, turbo, lora}]"""
    cfg = config()
    batch = batch or ("h3_" + time.strftime("%m%d_%H%M%S"))
    norm = []
    for it in items:
        row = dict(it)
        row.setdefault("width", cfg["width"])
        row.setdefault("height", cfg["height"])
        row.setdefault("steps", cfg["steps"])
        row.setdefault("turbo", cfg["turbo"])
        row.setdefault("lora", cfg["lora"])
        row.setdefault("lora_strength", cfg["lora_strength"])
        row.setdefault("fps", cfg["fps"])
        row.setdefault("unet", cfg["unet"])
        row.setdefault("clip", cfg["clip"])
        row.setdefault("video_vae", cfg["video_vae"])
        row.setdefault("audio_vae", cfg["audio_vae"])
        if not row.get("length"):
            row["length"] = _frames_for(float(row.get("clip_sec") or cfg["clip_sec"]))
        norm.append(row)
    spec = {"batch": batch, "items": norm, "prefix": prefix or ("h3/" + batch),
            "out_dir": "/kaggle/working/h3/out"}
    ensure_dirs()
    push_scripts()
    J.upload_text("%s/jobs/%s.spec.json" % (WORK, batch), json.dumps(spec, ensure_ascii=False))
    pid = J.start_background("%s/h3_run.py" % WORK, log_rel="%s/jobs/%s.log" % (WORK, batch),
                             pid_rel="%s/jobs/%s.pid" % (WORK, batch),
                             args=["%s/jobs/%s.spec.json" % (WORK, batch)])
    return {"ok": True, "batch": batch, "pid": pid, "items": len(norm)}


def batch_status(batch):
    raw = J.read_text("%s/jobs/%s.status.json" % (WORK, batch))
    try:
        st = json.loads(raw) if raw.strip() else {}
    except Exception:  # noqa: BLE001
        st = {}
    if not st:
        log = J.read_text("%s/jobs/%s.log" % (WORK, batch))
        return {"batch": batch, "state": "starting", "items": {},
                "log_tail": "\n".join(log.splitlines()[-8:])[-900:]}
    log = J.read_text("%s/jobs/%s.log" % (WORK, batch))
    st["log_tail"] = "\n".join(log.splitlines()[-8:])[-900:]
    return st


def download_batch(batch, dest_dir):
    """把已完成镜头下载回本机，返回 {id: 本地路径}。"""
    st = batch_status(batch)
    got = {}
    for iid, info in (st.get("items") or {}).items():
        if info.get("state") != "done":
            continue
        local = os.path.join(dest_dir, "%s.mp4" % iid)
        if os.path.exists(local) and os.path.getsize(local) > 1024:
            got[iid] = local
            continue
        try:
            J.download_file("%s/out/%s.mp4" % (WORK, iid), local, timeout=600)
            got[iid] = local
        except Exception:  # noqa: BLE001
            continue
    return got
