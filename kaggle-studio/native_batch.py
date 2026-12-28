# -*- coding: utf-8 -*-
"""本地第一册/第二册原生音画批量控制器（Kandinsky 6 + Kaggle 双 T4 交互会话）——断点续跑与自动归档。

断点层级：
1) 单镜级：远端 clips/<uid>.mp4 + .ok.json(prompt_hash)；采样后未解码崩溃还有 /tmp/k6_lat/<uid>.pt。
2) 本地级：下载到 state/native_work/clips/<uid>.mp4 + 同名 .json(sidecar 记录 prompt_hash)。
   即使 Kaggle 会话重建、磁盘 /tmp 清空，重新启动时把 local_done.json（uid:ph）传给远端即可零重跑跳过。
3) 课文级：成片 video/B1Lxxx_native.mp4 已存在且镜头齐全时不重建；课内缺几镜只补几镜。
4) 监督器自愈：worker 崩溃自动重启；交互会话掉线后本地循环转 waiting_session，一旦检测到新 Jupyter URL 在线
   且状态仍为 running 会自动把 tasks/local_done 推送到新会话继续跑。

所有产出保留模型原生音轨（不混本地课文朗读 MP3），全屏铺满、无角标、底部纯英文字幕。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import threading
import time

import jupyter_engine as JE
import native_subtitles as NS
import prompt_lib as P

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "video")
STATE_DIR = os.path.join(HERE, "state")
WORK_DIR = os.path.join(STATE_DIR, "native_work")
LOCAL_CLIPS = os.path.join(WORK_DIR, "clips")
STATE_PATH = os.path.join(STATE_DIR, "native_batch.json")
QUALITY_PATH = os.path.join(STATE_DIR, "native_quality.json")
REMOTE_BASE = "nce_native"
NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

for _d in (STATE_DIR, WORK_DIR, LOCAL_CLIPS, OUT):
    os.makedirs(_d, exist_ok=True)

_LOCK = threading.RLock()
_DEPLOY_LOCK = threading.Lock()
_ASSEMBLE_LOCK = threading.Lock()
_THREAD = None
_LOCAL_LOGS = []
_LAST_LAUNCH_TS = 0.0
_LAST_KA_TS = 0.0
_LAST_KA_LOG_TS = 0.0


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _jload(p, default):
    # 并发原子替换窗口下若瞬时读到权限/占用错误，短暂重试几次再回退，避免误把状态读成默认 idle
    for attempt in range(6):
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return default
        except Exception:  # noqa: BLE001
            if attempt < 5:
                time.sleep(0.06)
    return default


_SAVE_SEQ = [0]


def _jsave(p, obj):
    """原子 JSON 写入：临时文件名带 pid+线程+序号，避免多进程/多线程互相覆盖同一 tmp。"""
    _SAVE_SEQ[0] += 1
    tmp = "%s.tmp.%d.%d.%d" % (p, os.getpid(), threading.get_ident(), _SAVE_SEQ[0])
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
    last_err = None
    for _ in range(12):
        try:
            os.replace(tmp, p)
            return
        except OSError as e:
            last_err = e
            time.sleep(0.08)
    raise last_err or OSError("atomic replace failed: %s" % p)


def _norm_remote_line(line, started_epoch=0.0):
    """远端日志时间戳为 UTC，本地为 UTC+8；统一转本地时间并剔除本轮启动前残留及无时间戳权重进度条。"""
    line = (line or "").strip()
    m = re.match(r"^\[(\d{2}):(\d{2}):(\d{2})\]\s*(.*)$", line)
    if not m:
        return None
    hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
    now = time.time()
    lt = time.localtime(now)
    local_sec = (hh * 3600 + mm * 60 + ss + 8 * 3600) % 86400
    midnight_local = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, 0, 0, 0, lt.tm_wday, lt.tm_yday, lt.tm_isdst))
    ts = midnight_local + local_sec
    while ts > now + 300:
        ts -= 86400
    while ts < now - 82800:
        ts += 86400
    if started_epoch and ts < float(started_epoch) - 90:
        return None
    return "[%s] %s" % (time.strftime("%H:%M:%S", time.localtime(ts)), m.group(4))


def _plog(msg):
    line = "[%s] [本地] %s" % (time.strftime("%H:%M:%S"), str(msg))
    with _LOCK:
        _LOCAL_LOGS.append(line)
        if len(_LOCAL_LOGS) > 200:
            del _LOCAL_LOGS[:-200]
    print(line, flush=True)


def _load_state():
    d = _jload(STATE_PATH, {})
    return d if isinstance(d, dict) and d else {
        "mode": "", "book": 1, "status": "idle", "stage": "尚未启动原生批量生成",
        "tasks": [], "lessons_built": {}, "l1dc_file": "", "live_logs": [],
        "created_at": "", "updated_at": "",
    }


def _save_state(st):
    st["updated_at"] = _now()
    with _LOCK:
        try:
            _jsave(STATE_PATH, st)
        except Exception as e:  # noqa: BLE001
            print("[native_batch] 保存状态失败（继续运行）：%s" % str(e)[:120], flush=True)


def _ph(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _quality():
    """原生生成画质配置（state/native_quality.json）：分辨率与采样步数；缺省 1280x704 / 24 步。"""
    q = _jload(QUALITY_PATH, {}) if os.path.exists(QUALITY_PATH) else {}
    if not isinstance(q, dict):
        q = {}
    try:
        w = int(q.get("width") or 1280)
        h = int(q.get("height") or 704)
        st = int(q.get("steps") or 24)
    except Exception:  # noqa: BLE001
        w, h, st = 1280, 704, 24
    return {"width": max(64, w // 32 * 32), "height": max(64, h // 32 * 32), "steps": max(1, st)}


_RECOVER_CACHE = {"at": 0.0, "val": {}}


def _recover_local_clips():
    """从 sidecar JSON 恢复已下载到本地的镜头文件（带 5s 缓存，避免千级镜头每 8s 全量读盘）。"""
    if time.time() - _RECOVER_CACHE["at"] < 5.0 and _RECOVER_CACHE["val"]:
        return dict(_RECOVER_CACHE["val"])
    found = {}
    for fn in os.listdir(LOCAL_CLIPS):
        if not fn.endswith(".json") or fn.endswith(".tmp"):
            continue
        rec = _jload(os.path.join(LOCAL_CLIPS, fn), {})
        uid = rec.get("uid")
        mp4 = os.path.join(LOCAL_CLIPS, uid + ".mp4") if uid else ""
        if uid and os.path.isfile(mp4) and os.path.getsize(mp4) > 60000 and rec.get("prompt_hash"):
            found[uid] = {"path": mp4, "prompt_hash": rec["prompt_hash"], "size": rec.get("size") or os.path.getsize(mp4)}
    _RECOVER_CACHE["at"] = time.time()
    _RECOVER_CACHE["val"] = found
    return dict(found)


def _verified_local_map(tasks):
    """返回当前任务列表里已在本机完成且 prompt_hash 一致的 {uid: 本地MP4路径}。"""
    sidecars = _recover_local_clips()
    out = {}
    for t in tasks:
        uid = t["uid"]
        ph = t["prompt_hash"]
        # 1) sidecar 精确命中
        if uid in sidecars and sidecars[uid]["prompt_hash"] == ph:
            out[uid] = sidecars[uid]["path"]
            continue
        # 1b) 提示词升级复用：本地已验证下载过的镜头允许跨 prompt_hash 复用（v5 提示词只作用于未生成镜头，
        #     避免升级提示词后把已烧 GPU 跑完的镜头全部推倒重跑；需要整课重画时传 fresh_prompts=True）
        if t.get("reuse_existing_local") and uid in sidecars:
            sp = sidecars[uid]["path"]
            if sp and os.path.isfile(sp) and os.path.getsize(sp) > 60000:
                out[uid] = sp
                continue
        # 2) 预置的外部已完成文件（如试跑已产出且确认要复用的镜头，带 source_local + source_hash）
        sp = t.get("source_local")
        if sp and os.path.isfile(sp) and os.path.getsize(sp) > 60000:
            if t.get("reuse_prompt_hash", ph) == t.get("reuse_prompt_hash", ph):
                out[uid] = sp
    return out


# ------------------------------------------------------------------ 任务构建

def _pilot_tasks():
    """解析试跑 PROMPTS 元数据。用 AST 字面量解析，避免本机无 torch 时 import 失败。"""
    import ast
    p = os.path.join(ROOT, ".kg_tmp", "k6", "k6_pilot_run.py")
    tree = ast.parse(open(p, encoding="utf-8").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PROMPTS" for t in node.targets):
            return {x["id"]: x for x in ast.literal_eval(node.value)}
    raise RuntimeError("k6_pilot_run.py 中未找到 PROMPTS 列表")


def build_l1dc_plan():
    """第一册强冲突完整弧线导演剪辑版：复用已出的 s1_shot1 / s1_shot2，新做泼酒、求饶收尾、开场钩子与冲突插镜。"""
    pt = _pilot_tasks()
    l1 = P.lesson(1, 1)
    hook_sh = next(s for s in l1["shots"] if s["shot"] == "hook_insert")
    ins_sh = next(s for s in l1["shots"] if s["shot"] == "insert")

    pilot_out = os.path.join(ROOT, ".kg_tmp", "k6", "pilot_out")
    # GPU0 试跑 worker 正在产 s1_shot3（泼红酒高潮）与 s1_shot4（湿身求饶收尾），直接复用不重跑；
    # 空闲 GPU1 只需补 2 个 61 帧的强冲突插镜（冷开场钩子 + 中段肢体冲突升级），6 段拼成完整冲突弧线。
    tasks = [
        {
            "uid": "b01_l001_dc_hook", "book": 1, "lesson": 1, "idx": 0, "kind": "hook_insert",
            "prompt": hook_sh["prompt"], "seed": 105,
            "height": 480, "width": 864, "frames": 61, "steps": 10,
            "dur": 2.5, "auto_trim": False, "speech": [], "subs": [],
            "edit_pos": 0,
        },
        {
            "uid": "b01_l001_dc_clash", "book": 1, "lesson": 1, "idx": 1, "kind": "insert",
            "prompt": ins_sh["prompt"], "seed": 106,
            "height": 480, "width": 864, "frames": 61, "steps": 10,
            "dur": 2.5, "auto_trim": False, "speech": [], "subs": [],
            "edit_pos": 3,
        },
    ]
    for t in tasks:
        t["prompt_hash"] = _ph(t["prompt"])
    # 试跑镜头复用（本地已有直接命中，远端新出的等 results_gpu0.json 标 ok 后自动拉回）
    reuse = [
        {
            "uid": "pilot_s1_shot1", "path": os.path.join(pilot_out, "s1_shot1.mp4"), "remote_path": "k6_pilot/s1_shot1.mp4",
            "dur": 3.95, "auto_trim": False, "keep_full": False, "edit_pos": 1,
            "subs": [{"en": "Excuse me!", "start": 0.40, "end": 1.80}, {"en": "Yes?", "start": 2.90, "end": 3.85}],
            "est_speech": 3.6,
        },
        {
            "uid": "pilot_s1_shot2", "path": os.path.join(pilot_out, "s1_shot2.mp4"), "remote_path": "k6_pilot/s1_shot2.mp4",
            "dur": 4.8, "auto_trim": False, "edit_pos": 2,
            "subs": [{"en": "Is this your handbag?"}, {"en": "Pardon?"}],
            "est_speech": 3.8,
        },
        {
            "uid": "pilot_s1_shot3", "path": os.path.join(pilot_out, "s1_shot3.mp4"), "remote_path": "k6_pilot/s1_shot3.mp4",
            "dur": 4.7, "auto_trim": True, "edit_pos": 4,
            "subs": [{"en": "Is this your handbag?"}],
            "est_speech": 3.4,
        },
        {
            "uid": "pilot_s1_shot4", "path": os.path.join(pilot_out, "s1_shot4.mp4"), "remote_path": "k6_pilot/s1_shot4.mp4",
            "dur": 5.0, "auto_trim": True, "edit_pos": 5,
            "subs": [{"en": "Yes, it is."}, {"en": "Thank you very much."}],
            "est_speech": 4.3,
        },
    ]
    return tasks, reuse


def build_book_plan(book=1, lessons=None, include_transitions=True, reuse_existing_local=True):
    book = int(book or 1)
    nos = list(lessons) if lessons else ([n for n in range(1, 144, 2)] if book == 1 else list(range(1, 97)))
    # 预先扫描本地已有镜头文件，用于跨版本提示词复用已生成镜头
    existing_uids = set()
    if reuse_existing_local and os.path.isdir(LOCAL_CLIPS):
        for fn in os.listdir(LOCAL_CLIPS):
            if fn.endswith(".json") and not fn.endswith(".tmp"):
                mp4 = os.path.join(LOCAL_CLIPS, fn[:-5] + ".mp4")
                if os.path.isfile(mp4) and os.path.getsize(mp4) > 60000:
                    existing_uids.add(fn[:-5])
    tasks = []
    for no in nos:
        it = P.lesson(book, int(no))
        if not it:
            continue
        for s in it.get("shots") or []:
            if s.get("is_transition") and not include_transitions:
                continue
            idx = int(s.get("i", len(tasks)))
            uid = "b%d_l%03d_s%03d" % (book, int(no), idx)
            # native_dub：字幕带精确人声 start/end，绝不在提取时丢弃
            subs = []
            for x in (s.get("subs") or []):
                if not x.get("en") or s.get("is_transition"):
                    continue
                row = {"en": x.get("en")}
                if x.get("start") is not None and x.get("end") is not None:
                    row["start"] = float(x["start"])
                    row["end"] = float(x["end"])
                subs.append(row)
            dur = float(s.get("dur") or 4.5)
            t_item = {
                "uid": uid, "book": book, "lesson": int(no), "idx": idx,
                "kind": s.get("shot") or "two",
                "is_bridge": bool(s.get("is_bridge")),
                "prompt": s["prompt"], "seed": int(s.get("seed") or (81000 + int(no) * 37 + idx if it.get("native_dub") else 70000 + int(no) * 100 + idx)),
                "height": _quality()["height"], "width": _quality()["width"],
                "frames": int(s.get("frames") or 121), "steps": _quality()["steps"],
                "dur": dur, "auto_trim": bool(s.get("auto_trim") and not s.get("is_transition")) and not bool(it.get("native_dub")),
                "speech": list(s.get("speech") or []) if not s.get("is_transition") else [],
                "subs": subs, "edit_pos": idx,
                "est_speech": float(s.get("est_speech") or max(2.0, dur - 0.6)),
                "prompt_hash": _ph(s["prompt"]),
            }
            if uid in existing_uids:
                t_item["reuse_existing_local"] = True
            if it.get("native_dub"):
                t_item["dub_items"] = list(s.get("dub_items") or [])
                t_item["dub_native_gain"] = float(s.get("dub_native_gain") or 0.20)
                t_item["stretch_video"] = bool(s.get("stretch_video"))
                # prompt_hash 同时纳入配音版本标识（画面 prompt 已含无 <S> 新风格，天然区分旧缓存）
            tasks.append(t_item)
    return tasks


# ------------------------------------------------------------------ 远端交互工具

def _remote_rm(rel):
    ep = "/api/contents/" + JE._encode_rel(rel)
    try:
        JE._req("DELETE", ep, timeout=15, retries=0)
        return True
    except Exception:  # noqa: BLE001
        try:
            JE.exec_code("import os\np='/kaggle/working/%s'\nif os.path.exists(p): os.remove(p)" % rel.replace("'", ""), timeout=25)
            return True
        except Exception:  # noqa: BLE001
            return False


def _remote_exec_py(code, timeout=45):
    r = JE.exec_code(code, timeout=timeout)
    if not r.get("ok") and r.get("error"):
        raise RuntimeError(str(r.get("error"))[:200])
    return r.get("stdout") or ""


def _pids_matching(pattern):
    code = (
        "import subprocess, json\n"
        "out = subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True).stdout\n"
        "res = []\n"
        "for ln in out.splitlines()[1:]:\n"
        "    p = ln.strip().split(None, 1)\n"
        "    if len(p) == 2 and (%s) in p[1] and 'ps -eo' not in p[1]:\n"
        "        res.append(int(p[0]))\n"
        "print('PIDS:' + json.dumps(res))\n"
    ) % (pattern)
    txt = _remote_exec_py(code, timeout=35)
    for ln in txt.splitlines():
        if ln.startswith("PIDS:"):
            try:
                return json.loads(ln[5:].strip())
            except Exception:  # noqa: BLE001
                pass
    return []


def _kill_pids(pids, sig="SIGTERM"):
    if not pids:
        return
    pstr = ",".join(str(int(p)) for p in pids)
    sig_code = "signal.SIGKILL" if sig == "SIGKILL" else "signal.SIGTERM"
    _remote_exec_py(
        "import os, signal\n"
        "for p in [%s]:\n"
        "  try: os.kill(p, %s)\n"
        "  except Exception: pass\n" % (pstr, sig_code),
        timeout=30,
    )


def _native_sup_running():
    pids = _pids_matching("'native_remote.py' in a and '--worker' not in a and '--encode' not in a") if False else []
    # 直接在远端 python 内判断（避免本地字符串复杂转义）
    txt = _remote_exec_py(
        "import subprocess, json\n"
        "ps = subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True).stdout.splitlines()[1:]\n"
        "r = []\n"
        "for ln in ps:\n"
        "    a = ln.strip().split(None, 1)\n"
        "    if len(a) == 2 and 'native_remote.py' in a[1] and '--worker' not in a[1] and '--encode' not in a[1]:\n"
        "        try: r.append(int(a[0]))\n"
        "        except Exception: pass\n"
        "print('SUPS:' + json.dumps(r))\n",
        timeout=35,
    )
    for ln in txt.splitlines():
        if ln.startswith("SUPS:"):
            try:
                arr = json.loads(ln[5:].strip())
                return bool(arr), arr
            except Exception:  # noqa: BLE001
                pass
    return False, []


def _launch_remote_supervisor():
    code = (
        "import os, subprocess, sys\n"
        "base = '/kaggle/working/nce_native'\n"
        "os.makedirs(base, exist_ok=True)\n"
        "stop_p = os.path.join(base, 'STOP')\n"
        "if os.path.exists(stop_p): os.remove(stop_p)\n"
        "env = dict(os.environ, PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')\n"
        "llp = os.path.join(base, 'native_live.log')\n"
        "if os.path.exists(llp): os.replace(llp, os.path.join(base, 'native_live.prev.log'))\n"
        "lf = open(llp, 'a', buffering=1)\n"
        "p = subprocess.Popen([sys.executable, '-u', '/kaggle/working/native_remote.py'], cwd='/kaggle/working', env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print('LAUNCHED_SUP:' + str(p.pid))\n"
    )
    global _LAST_LAUNCH_TS
    txt = _remote_exec_py(code, timeout=40)
    _LAST_LAUNCH_TS = time.time()
    for ln in txt.splitlines():
        if ln.startswith("LAUNCHED_SUP:"):
            pid = int(ln.split(":", 1)[1].strip())
            _plog("远端原生监督器已启动 PID=%d（双 T4 断点续跑模式）" % pid)
            return pid
    raise RuntimeError("远端监督器启动失败：" + txt[-200:])


def _deploy_to_remote(tasks, local_map, max_this_run=0, chunk_shots=12, gpu_ids=None, enc_gpu=None):
    """把执行器脚本、任务表、本机已完成断点、配置上传到当前 JE 会话并启动 supervisor。"""
    # Jupyter Contents API 在父目录不存在时 PUT 文件会报 500 not found —— 必须先建目录
    _remote_exec_py(
        "import os\n"
        "for _d in ('/kaggle/working/nce_native', '/kaggle/working/nce_native/clips', '/tmp/k6_emb', '/tmp/k6_lat'):\n"
        "    os.makedirs(_d, exist_ok=True)\n"
        "print('MKDIR_OK')\n",
        timeout=25,
    )
    remote_py = open(os.path.join(HERE, "native_remote.py"), encoding="utf-8").read()
    JE.upload_text("native_remote.py", remote_py, timeout=60)
    local_done = ["%s:%s" % (uid, next((t["prompt_hash"] for t in tasks if t["uid"] == uid), "")) for uid in local_map]
    # 只保留属于当前 tasks 的已完成 uid 给 local_done（外部复用镜头不放 local_done，直接放 tasks 的 source_local 逻辑本地处理）
    task_uids = {t["uid"] for t in tasks}
    local_done = [x for x in local_done if x.split(":", 1)[0] in task_uids]
    # 远端只需要生成必要字段；配音 WAV 路径属于本地合成信息，减小上传体积
    remote_keys = ("uid", "book", "lesson", "idx", "prompt", "seed", "height", "width", "frames", "steps", "dur", "prompt_hash")
    slim_tasks = [{k: t[k] for k in remote_keys if k in t} for t in tasks]
    # 按课次顺序推进（每课内长镜头优先）：让每一课尽快凑齐全部镜头，自动合成、入库并发邮件；
    # 不能全局按长镜头排序，否则所有课的 121 帧长镜先跑完，没有任何一课能提前成片。
    slim_tasks.sort(key=lambda x: (int(x.get("lesson") or 0), -int(x.get("frames") or 121), int(x.get("idx") or 0)))
    JE.upload_text(REMOTE_BASE + "/tasks.json", json.dumps(slim_tasks, ensure_ascii=False), timeout=120)
    JE.upload_text(REMOTE_BASE + "/local_done.json", json.dumps(local_done, ensure_ascii=False), timeout=45)
    gids = [str(g) for g in (gpu_ids or ["0", "1"])]
    cfg_obj = {
        "chunk_shots": int(chunk_shots), "max_shots_this_run": int(max_this_run or 0),
        "gpu_ids": gids, "enc_gpu": str(enc_gpu or gids[0]),
    }
    JE.upload_text(REMOTE_BASE + "/config.json", json.dumps(cfg_obj), timeout=30)
    # 清掉上一轮残留的 active_uids 与 STOP；必须立刻覆盖旧 status.json（否则旧 completed 会在 torch import 的十几秒内误导本地暂停）
    _remote_rm(REMOTE_BASE + "/STOP")
    fresh_status = {
        "state": "running", "phase": "starting", "updated_at": time.time(),
        "done_shots": 0, "total_shots": len(tasks), "done_uids": [], "active": [],
        "tail": ["[%s] [本地] 新任务已下发，远端监督器正在加载执行器..." % time.strftime("%H:%M:%S")],
    }
    JE.upload_text(REMOTE_BASE + "/status.json", json.dumps(fresh_status, ensure_ascii=False), timeout=20)
    JE.upload_text(REMOTE_BASE + "/phase.txt", "starting", timeout=20)
    return _launch_remote_supervisor()


# ------------------------------------------------------------------ 对外 API

def status_view():
    with _LOCK:
        st = _load_state()
    tasks = st.get("tasks") or []
    total = len(tasks)
    rmap = st.get("local_files") or {}
    # 本地实际完成数（含本地复用镜头与已下载 sidecar）
    vm = _verified_local_map(tasks)
    rmap.update(vm)
    done_n = len([t for t in tasks if t["uid"] in rmap])
    return {
        "ok": True,
        "batch_id": st.get("batch_id", ""),
        "mode": st.get("mode", ""),
        "book": st.get("book", 1),
        "status": st.get("status", "idle"),
        "stage": st.get("stage", ""),
        "error": st.get("error", ""),
        "done_shots": done_n,
        "total_shots": total,
        "done_lessons": len(st.get("lessons_built") or {}),
        "lessons_built": st.get("lessons_built") or {},
        "l1dc_file": st.get("l1dc_file") or "",
        "remote_phase": (st.get("remote_status") or {}).get("phase", ""),
        "remote_state": (st.get("remote_status") or {}).get("state", ""),
        "active": (st.get("remote_status") or {}).get("active") or [],
        "live_logs": (st.get("live_logs") or [])[-80:],
        "logs_at": st.get("logs_at", ""),
        "updated_at": st.get("updated_at", ""),
    }


def build_drama_plan(project_id, episode_id):
    """通用短剧分集 -> Kandinsky 6 原生音画断点续跑任务表（零新概念耦合）。"""
    import drama_store as DS  # noqa: PLC0415
    plan = DS.compile_plan(project_id, episode_id, engine="kandinsky6")
    q = _quality()
    aspect = str(plan.get("aspect") or "9:16")
    w = min(q["width"], q["height"]) if aspect == "9:16" else max(q["width"], q["height"])
    h = max(q["width"], q["height"]) if aspect == "9:16" else min(q["width"], q["height"])
    tasks = []
    ep_code = plan.get("episode_code") or "DRAMA"
    for sc in plan.get("scenes") or []:
        idx = int(sc["i"])
        uid = "%s_s%03d" % (ep_code.lower(), idx)
        dur = float(sc.get("dur") or 3.5)
        subs = []
        txt = (sc.get("speech") or [""])[0] if sc.get("speech") else ""
        if txt:
            subs.append({"en": "" if P.has_cjk(txt) else txt, "cn": txt if P.has_cjk(txt) else ""})
        tasks.append({
            "uid": uid, "book": 0, "lesson": int(plan.get("lesson") or 1), "idx": idx,
            "project_id": project_id, "episode_id": episode_id,
            "kind": sc.get("shot") or "two", "is_bridge": False,
            "prompt": sc["prompt"], "seed": 91000 + idx * 131,
            "height": max(64, h // 32 * 32), "width": max(64, w // 32 * 32),
            "frames": int(sc.get("frames") or 85), "steps": q["steps"],
            "dur": dur, "auto_trim": False,
            "speech": list(sc.get("speech") or []), "subs": subs, "edit_pos": idx,
            "est_speech": max(1.8, dur - 0.4), "prompt_hash": _ph(sc["prompt"]),
        })
    return tasks


def start(payload=None):
    payload = payload or {}
    _kick_watchdog()
    mode = str(payload.get("mode") or "drama").strip().lower()
    if mode in ("directors_cut", "l1_cut"):
        mode = "l1dc"
    if mode not in ("drama", "l1dc", "book"):
        return {"ok": False, "err": "mode 只能是 drama（通用短剧分集）或 l1dc / book（兼容旧模式）"}

    st_jup = JE.status()
    if not st_jup.get("online"):
        return {"ok": False, "err": "Kaggle Jupyter 会话不在线：请先在上方粘贴有效的 Jupyter Proxy URL 并连接（已有断点不会丢失）"}

    if not _DEPLOY_LOCK.acquire(blocking=False):
        return {"ok": False, "err": "正在部署远端任务，请稍候"}
    try:
        # 停掉本机旧远端监督器/worker（优雅先 TERM）
        try:
            alive, pids = _native_sup_running()
            all_np = _pids_matching("'native_remote.py'")
            if all_np:
                _kill_pids(all_np, "SIGTERM")
                time.sleep(2)
        except Exception as e:  # noqa: BLE001
            _plog("停止旧远端进程时提示（可忽略）：%s" % str(e)[:120])

        if mode == "drama":
            project_id = str(payload.get("project_id") or "").strip()
            episode_id = str(payload.get("episode_id") or "").strip()
            if not project_id or not episode_id:
                return {"ok": False, "err": "drama 模式缺少 project_id / episode_id"}
            tasks = build_drama_plan(project_id, episode_id)
            if not tasks:
                return {"ok": False, "err": "该分集没有分镜"}
            local_map = _verified_local_map(tasks)
            gpu_ids = [str(g) for g in (payload.get("gpu_ids") or ["0", "1"])]
            enc_gpu = str(payload.get("enc_gpu") or gpu_ids[0])
            _deploy_to_remote(tasks, local_map, max_this_run=0, chunk_shots=max(4, len(tasks)),
                              gpu_ids=gpu_ids, enc_gpu=enc_gpu)
            st = _load_state()
            st.update({
                "batch_id": "nb_drama_" + time.strftime("%Y%m%d_%H%M%S"),
                "mode": "drama", "book": 0, "project_id": project_id, "episode_id": episode_id,
                "status": "running",
                "stage": "Kandinsky 6 原生音画短剧运行中（共 %d 镜，已完成 %d 镜自动跳过）" % (len(tasks), len(local_map)),
                "tasks": tasks, "error": "", "gpu_ids": gpu_ids, "enc_gpu": enc_gpu,
                "created_at": _now(), "stop_requested": False, "started_epoch": time.time(),
            })
            _save_state(st)
            _plog("启动通用短剧 Kandinsky 6 原生音画生成：%d 镜（断点已有 %d 镜）" % (len(tasks), len(local_map)))
        elif mode == "l1dc":
            tasks, reuse = build_l1dc_plan()
            local_map = _verified_local_map(tasks)
            # 导演剪辑模式只跑未完成的这 4 个新镜头
            pending_tasks = [t for t in tasks if t["uid"] not in local_map]
            upload_tasks = pending_tasks if pending_tasks else tasks
            max_run = len(pending_tasks) if pending_tasks else 1
            # 只把未完成的上传给远端（已完成的在 local_done 或本地已有），全部放进 tasks 但 max_run 限本次新增
            upload_tasks = tasks
            max_run = len(tasks) - len(local_map)
            if max_run <= 0:
                # 4 个新镜头本地已齐，直接本地合成
                st = _load_state()
                st.update({"mode": "l1dc", "book": 1, "status": "running", "stage": "新插镜已在本地完成，直接合成导演剪辑版",
                           "tasks": tasks, "reuse_l1dc": reuse,
                           "auto_chain_book": bool(payload.get("auto_chain_book")),
                           "next_gpu_ids": payload.get("next_gpu_ids"),
                           "batch_id": st.get("batch_id") or ("nb_" + time.strftime("%Y%m%d_%H%M%S"))})
                _save_state(st)
                _ensure_thread()
                return {"ok": True, "msg": "镜头已齐，立即本地合成"}
            chunk_shots = len(tasks)
            gpu_ids = [str(g) for g in (payload.get("gpu_ids") or ["0", "1"])]
            enc_gpu = str(payload.get("enc_gpu") or gpu_ids[0])
            _deploy_to_remote(upload_tasks, local_map, max_this_run=max_run, chunk_shots=chunk_shots,
                              gpu_ids=gpu_ids, enc_gpu=enc_gpu)
            st = _load_state()
            st.update({
                "batch_id": st.get("batch_id") or ("nb_" + time.strftime("%Y%m%d_%H%M%S")),
                "mode": "l1dc", "book": 1, "status": "running",
                "stage": "正在编码 %d 个第一册新镜头提示词，随后采样（自动断点续跑）" % max_run,
                "tasks": tasks, "reuse_l1dc": reuse, "error": "", "gpu_ids": gpu_ids, "enc_gpu": enc_gpu,
                "auto_chain_book": bool(payload.get("auto_chain_book")),
                "next_gpu_ids": payload.get("next_gpu_ids") or ["0", "1"],
                "created_at": st.get("created_at") or _now(), "stop_requested": False,
            })
            _save_state(st)
            _plog("启动第一册强冲突导演剪辑版（新增 %d 镜 + 复用 2 镜，成片约 20-24 秒，全屏纯英文）" % max_run)
        else:
            book = int(payload.get("book") or 1)
            lessons = payload.get("lessons")
            if lessons is not None and not isinstance(lessons, list):
                return {"ok": False, "err": "lessons 需为数组"}
            tasks = build_book_plan(
                book=book, lessons=lessons, include_transitions=True,
                reuse_existing_local=not bool(payload.get("fresh_prompts")),
            )
            local_map = _verified_local_map(tasks)
            # 指定课次重跑时清除这些课旧的已合成标记，保证生成最新风格版本
            lb_new = dict(_load_state().get("lessons_built") or {})
            target_nos = [int(x) for x in lessons] if lessons else sorted(set(int(t["lesson"]) for t in tasks))
            if lessons:
                for no_ in target_nos:
                    lb_new.pop(str(no_), None)
            max_shots = int(payload.get("max_shots") or 0)
            gpu_ids = [str(g) for g in (payload.get("gpu_ids") or ["0", "1"])]
            enc_gpu = str(payload.get("enc_gpu") or gpu_ids[0])
            _deploy_to_remote(tasks, local_map, max_this_run=max_shots, chunk_shots=int(payload.get("chunk_shots") or 12),
                              gpu_ids=gpu_ids, enc_gpu=enc_gpu)
            st = _load_state()
            st.update({
                "batch_id": "nb_" + time.strftime("%Y%m%d_%H%M%S"),
                "mode": "book", "book": book, "status": "running",
                "stage": "整册原生音画断点续跑中（已完成镜头自动跳过，成片自动带电影预告片式开场）",
                "tasks": tasks, "lessons_built": lb_new, "error": "", "l1dc_file": "",
                "gpu_ids": gpu_ids, "enc_gpu": enc_gpu, "lessons_included_only": payload.get("lessons"),
                "created_at": _now(), "stop_requested": False, "max_shots": max_shots, "started_epoch": time.time(),
            })
            _save_state(st)
            _plog("启动第 %d 册原生音画批量断点续跑：共 %d 镜，本地已完成 %d 镜将直接跳过" % (book, len(tasks), len(local_map)))

        _ensure_thread()
        return {"ok": True, "status": status_view()}
    except Exception as e:  # noqa: BLE001
        st = _load_state()
        st.update({"status": "error", "stage": "启动失败", "error": str(e)[:300]})
        _save_state(st)
        _plog("启动失败：%s" % str(e)[:200])
        return {"ok": False, "err": str(e)[:300]}
    finally:
        _DEPLOY_LOCK.release()


def pause():
    """优雅暂停：远端当前镜头完成采样+解码并落盘后才停，进度完整保留。"""
    st = _load_state()
    st.update({"status": "pausing", "stage": "已发送优雅暂停：当前正在跑的这一镜完成后自动停下，已完成进度全部保留"})
    _save_state(st)
    try:
        JE.upload_text(REMOTE_BASE + "/STOP", "1", timeout=20)
        _plog("已写入远端 STOP 标记（镜头级安全边界暂停）")
    except Exception as e:  # noqa: BLE001
        st["status"] = "error"
        st["error"] = "写入远端暂停标记失败：%s" % str(e)[:160]
        _save_state(st)
        return {"ok": False, "err": st["error"]}
    _ensure_thread()
    return {"ok": True, "status": status_view()}


def resume():
    """从断点继续：按最新提示词刷新任务并部署；新会话/监督器不在跑时全量上传断点台账重新拉起。"""
    _kick_watchdog()
    st = _load_state()
    tasks = st.get("tasks") or []
    if st.get("mode") != "l1dc" and st.get("mode") == "book":
        try:
            lessons_only = st.get("lessons_included_only")
            if lessons_only is not None and not isinstance(lessons_only, list):
                lessons_only = None
            tasks = build_book_plan(book=int(st.get("book") or 1), lessons=lessons_only, include_transitions=True, reuse_existing_local=True)
            st["tasks"] = tasks
            _save_state(st)
        except Exception as e:  # noqa: BLE001
            _plog("刷新最新提示词任务表失败（沿用旧表）：%s" % str(e)[:120])
    if not tasks:
        return start({"mode": "l1dc"})
    if not JE.status().get("online"):
        return {"ok": False, "err": "Kaggle Jupyter 会话离线，请先粘贴新的 Jupyter URL 连接后再点继续"}
    if not _DEPLOY_LOCK.acquire(blocking=False):
        return {"ok": False, "err": "正在恢复中，请稍候"}
    try:
        local_map = _verified_local_map(tasks)
        alive, _ = _native_sup_running()
        gids = [str(g) for g in (st.get("gpu_ids") or ["0", "1"])]
        enc_gpu = str(st.get("enc_gpu") or gids[0])
        if not alive:
            # 全新会话或监督器已退出：全量部署（脚本/任务/断点/配置）
            max_run = int(st.get("max_shots") or 0) if st.get("lessons_included_only") else 0
            _deploy_to_remote(tasks, local_map, max_this_run=max_run, chunk_shots=12, gpu_ids=gids, enc_gpu=enc_gpu)
            st["batch_id"] = "nb_" + time.strftime("%Y%m%d_%H%M%S")
        else:
            _remote_rm(REMOTE_BASE + "/STOP")
            JE.upload_text(REMOTE_BASE + "/config.json", json.dumps({
                "chunk_shots": 12, "max_shots_this_run": 0, "gpu_ids": gids, "enc_gpu": enc_gpu,
            }), timeout=30)
            local_done = ["%s:%s" % (t["uid"], t["prompt_hash"]) for t in tasks if t["uid"] in local_map]
            JE.upload_text(REMOTE_BASE + "/local_done.json", json.dumps(local_done, ensure_ascii=False), timeout=30)
            _plog("远端监督器仍在运行，已清除暂停标记继续领任务")
        st.update({"status": "running", "stage": "已从断点恢复生成（跳过已完成镜头）", "error": "", "stop_requested": False, "started_epoch": time.time()})
        _save_state(st)
        _plog("断点继续：已完成 %d/%d 镜已跳过" % (len(local_map), len(tasks)))
        _ensure_thread()
        return {"ok": True, "status": status_view()}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": str(e)[:240]}
    finally:
        _DEPLOY_LOCK.release()


# ------------------------------------------------------------------ 本地归档与发信

_PILOT_RES_CACHE = {"at": 0.0, "ok_ids": set()}


def _pilot_ok_ids():
    if time.time() - _PILOT_RES_CACHE["at"] < 20:
        return _PILOT_RES_CACHE["ok_ids"]
    ids = set(_PILOT_RES_CACHE["ok_ids"])
    try:
        txt = JE.read_text("k6_pilot/results_gpu0.json", timeout=15)
        if txt.strip():
            for r in json.loads(txt):
                if r.get("ok") and r.get("id"):
                    ids.add(r["id"])
    except Exception:  # noqa: BLE001
        pass
    _PILOT_RES_CACHE["at"] = time.time()
    _PILOT_RES_CACHE["ok_ids"] = ids
    return ids


def _valid_mp4(path, min_dur=1.4):
    if not os.path.isfile(path) or os.path.getsize(path) < 60000:
        return False
    return NS._orig_duration(path) >= min_dur


def _download_pilot_if_needed(item):
    path = item["path"]
    if _valid_mp4(path):
        return True
    # 远端试跑脚本边写边落盘，必须等 results_gpu0.json 标记 ok 才下载，防止拉到半文件
    tag = os.path.splitext(os.path.basename(item.get("remote_path") or ""))[0]
    if tag and tag not in _pilot_ok_ids():
        return False
    try:
        JE.download_file(item["remote_path"], path, timeout=240)
        ok = _valid_mp4(path)
        if ok:
            _plog("试跑镜头 %s 已从远端拉回本地" % tag)
        return ok
    except Exception as e:  # noqa: BLE001
        _plog("下载试跑复用镜头 %s 暂未成功：%s" % (item["uid"], str(e)[:100]))
        return False


def _poster_of(mp4):
    poster = os.path.splitext(mp4)[0] + ".jpg"
    try:
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "2.2", "-i", mp4,
                        "-frames:v", "1", poster], check=True, timeout=60, capture_output=True, creationflags=NO_WIN)
        return poster
    except Exception:  # noqa: BLE001
        return ""


def _register_and_mail(out_mp4, book, lesson, title_en="", title_cn="", extra_tag=""):
    import video_bridge as VB  # noqa: PLC0415
    import mailer as MAIL  # noqa: PLC0415

    dur = round(NS._orig_duration(out_mp4), 2)
    poster = _poster_of(out_mp4)
    safe_stem = os.path.splitext(os.path.basename(out_mp4))[0]
    jid = "native_" + safe_stem
    job = {
        "id": jid, "book": int(book), "lesson": int(lesson or 0), "mode": "native",
        "status": "succeeded", "stage": "完成（原生音画）", "progress": 100,
        "file": os.path.relpath(out_mp4, VB.OUT).replace("\\", "/"),
        "poster": os.path.basename(poster) if poster else "",
        "duration": dur, "created_at": _now(), "started_at": _now(), "finished_at": _now(),
        "scenes": 0, "style": "short_drama" if book == 1 else "cinema_drama", "aspect": "16:9",
        "letterbox": False, "detail": {"titleEn": title_en, "titleCn": title_cn, "mode_label": extra_tag},
        "logs": ["[%s] 原生音画成片合成完成" % _now()],
    }
    try:
        VB._upsert(job)
    except Exception as e:  # noqa: BLE001
        _plog("写入任务列表提示：%s" % str(e)[:100])

    # 邮件直接发送并记入 mail_sent.json（防止看门狗重发）
    already = False
    try:
        sent = _jload(VB.MAIL_SENT, {})
        fn = os.path.basename(out_mp4)
        rec = sent.get(fn) or {}
        if rec.get("size") == os.path.getsize(out_mp4):
            already = True
    except Exception:  # noqa: BLE001
        pass
    if not already and MAIL.configured():
        r = MAIL.send_video([out_mp4], {"id": jid, "book": book, "lesson": lesson, "titleEn": title_en, "titleCn": title_cn, "mode": "native", "duration": dur})
        _plog("邮件通知：%s → %s" % (os.path.basename(out_mp4), r.get("detail")))
        if r.get("ok"):
            try:
                VB._mail_mark(out_mp4)
            except Exception:  # noqa: BLE001
                pass
        st = _load_state()
        logs = list(st.get("live_logs") or [])
        logs.append("[%s] [邮件] %s" % (time.strftime("%H:%M:%S"), r.get("detail")))
        st["live_logs"] = logs[-80:]
        _save_state(st)
    return out_mp4


def _assemble_l1dc(reuse_items):
    with _ASSEMBLE_LOCK:
        st = _load_state()
        # 预告片版本标记：老版本无预告片成片不拦截新版合成
        if (st.get("l1dc_file") and st.get("l1dc_trailer_v") == NS.TRAILER_VERSION
                and os.path.isfile(os.path.join(OUT, st["l1dc_file"]))):
            return True
        tasks = st.get("tasks") or []
        local_map = _verified_local_map(tasks)
        if len(local_map) < len(tasks):
            return False
        for it in reuse_items:
            if not _download_pilot_if_needed(it):
                return False

        st["stage"] = "新插镜与 4 个冲突高潮镜头已齐，正在合成带电影预告片开场的 L1 完整冲突版"
        _save_state(st)
        _plog("开始合成第一册导演剪辑版（照片墙刷刷刷→听前问题配音→6段冲突正片，全屏纯英文）")

        subs_override = st.get("sub_overrides") or {}
        clips_map = {}
        for it in reuse_items:
            c = dict(it)
            ov = subs_override.get(it["uid"])
            if ov:
                c["subs"] = ov
            clips_map[it["edit_pos"]] = c
        for t in tasks:
            lp = local_map[t["uid"]]
            c = {
                "path": lp, "dur": float(t.get("dur") or 4.8), "auto_trim": bool(t.get("auto_trim")),
                "subs": list(t.get("subs") or []), "est_speech": float(t.get("est_speech") or 3.2),
            }
            ov = subs_override.get(t["uid"])
            if ov:
                c["subs"] = ov
            clips_map[int(t["edit_pos"])] = c
        ordered = [clips_map[k] for k in sorted(clips_map.keys())]
        l1 = P.lesson(1, 1)
        q = (P.body_bundle(1, 1).get("question") or {}).get("text") or "Whose handbag is it?"
        out_mp4 = os.path.join(OUT, "B1L001_drama_cut.mp4")
        NS.assemble_preview(
            ordered,
            {"layout": l1["layout"], "no": 1, "book": 1, "question": q},
            out_mp4, with_trailer_title=False,
        )
        _plog("第一册导演剪辑版合成完成 → %s（%.1f MB）" % (os.path.basename(out_mp4), os.path.getsize(out_mp4) / 1048576.0))
        _register_and_mail(out_mp4, 1, 1, title_en=l1.get("titleEn") or "", title_cn=l1.get("titleCn") or "", extra_tag="预告片开场+强冲突导演剪辑")
        st = _load_state()
        st.update({"l1dc_file": os.path.basename(out_mp4), "l1dc_trailer_v": NS.TRAILER_VERSION,
                   "status": "succeeded",
                   "stage": "第一册预告片+完整冲突弧线样片已完成！已同步作品库；可继续整册断点生成"})
        _save_state(st)
        # 若用户/启动参数要求完成后自动衔接整册断点续跑，则自动切换到 book 模式继续后台生成
        if st.get("auto_chain_book") and not st.get("stop_requested"):
            time.sleep(2)
            try:
                gids = [str(g) for g in (st.get("next_gpu_ids") or st.get("gpu_ids") or ["1"])]
                r = start({"mode": "book", "book": 1, "gpu_ids": gids, "enc_gpu": gids[0]})
                _plog("L1 样片完成，自动衔接第一册整册断点续跑：%s" % ("成功" if r.get("ok") else r.get("err")))
            except Exception as e:  # noqa: BLE001
                _plog("自动衔接整册续跑异常（可手动点击继续生成）：%s" % str(e)[:140])
        return True


def _lesson_shots_ready(no, tasks, local_map):
    sts = [t for t in tasks if int(t["lesson"]) == int(no)]
    if not sts:
        return None
    for t in sts:
        if t["uid"] not in local_map:
            return None
    return sorted(sts, key=lambda x: int(x["edit_pos"]))


def _assemble_lesson(book, no, ordered_tasks, local_map):
    out_mp4 = os.path.join(OUT, "B%dL%03d_native.mp4" % (int(book), int(no)))
    l = P.lesson(book, no) or {}
    clips = []
    for t in ordered_tasks:
        c = {
            "path": local_map[t["uid"]], "dur": float(t.get("dur") or 4.5),
            "auto_trim": bool(t.get("auto_trim")) and not t.get("is_transition", False) and bool(t.get("subs")),
            "subs": list(t.get("subs") or []) if t.get("subs") else [],
            "est_speech": float(t.get("est_speech") or max(2.0, float(t.get("dur") or 4.5) - 0.6)),
        }
        if t.get("is_bridge"):
            c["is_bridge"] = True
            c["auto_trim"] = False
            c["subs"] = []
        if t.get("dub_items"):
            c["dub_items"] = list(t["dub_items"])
            c["dub_native_gain"] = float(t.get("dub_native_gain") or 0.20)
            c["auto_trim"] = False
        clips.append(c)
    # is_transition 信息保存在任务里更准
    for c, t in zip(clips, ordered_tasks):
        if t.get("kind") in ("insert", "hook_insert", "transition"):
            c["auto_trim"] = False
            c["subs"] = []
    q = (P.body_bundle(int(book), int(no)).get("question") or {}).get("text") or ""
    NS.assemble_preview(
        clips,
        {
            "layout": l.get("layout") or {}, "no": no, "book": int(book), "question": q,
            "titleEn": l.get("titleEn") or "", "setting": l.get("setting") or "",
        },
        out_mp4, with_trailer_title=False,
    )
    _register_and_mail(out_mp4, book, no, title_en=l.get("titleEn") or "", title_cn=l.get("titleCn") or "", extra_tag="原生音画")
    st = _load_state()
    lb = st.get("lessons_built") or {}
    lb[str(no)] = os.path.basename(out_mp4)
    st["lessons_built"] = lb
    _save_state(st)
    _plog("第 %d 册 L%s 整课成片已归档到作品库并触发邮件：%s" % (book, no, os.path.basename(out_mp4)))
    return True


# ------------------------------------------------------------------ 后台同步主循环

def _ensure_thread():
    global _THREAD
    with _LOCK:
        if _THREAD and _THREAD.is_alive():
            return
        _THREAD = threading.Thread(target=_loop, daemon=True, name="native-batch-sync")
        _THREAD.start()


def _kick_watchdog():
    """确保会话守护线程一直在跑（8799 存活期间常驻，默认开启）。"""
    try:
        import kaggle_session_watchdog as _WD  # noqa: PLC0415
        _WD.ensure_started()
    except Exception:  # noqa: BLE001
        pass


def on_service_start():
    """8799 启动或 reconcile 时调用：若本地台账显示任务仍在跑，恢复后台同步与自动续跑。"""
    _kick_watchdog()
    st = _load_state()
    if st.get("status") in ("running", "pausing", "waiting_session"):
        _ensure_thread()
        return 1
    return 0


def _loop():
    global _LAST_KA_TS, _LAST_KA_LOG_TS, _LAST_LAUNCH_TS
    offline_noted = False
    offline_streak = 0
    while True:
        try:
            st = _load_state()
            s = st.get("status")
            if s not in ("running", "pausing", "waiting_session"):
                time.sleep(15)
                continue

            jup = JE.status(timeout=8)
            if not jup.get("online"):
                # 网络抖动容错：连续 3 次（约 30~45s）探测不到会话才判定离线，避免单次超时误切入等待状态
                offline_streak += 1
                if s == "running" and offline_streak >= 3:
                    st["status"] = "waiting_session"
                    st["stage"] = "Kaggle Jupyter 会话已离线/关闭。本地已下载镜头全部保留，粘贴新会话 URL 后将自动从断点继续，无需重跑！"
                    _save_state(st)
                    _plog("Jupyter 会话离线：进入断点守护状态，等待新会话 URL（已完成镜头不会重跑）")
                time.sleep(12)
                continue
            offline_streak = 0
            offline_noted = False

            # 内核保活：每 60s 在 Jupyter kernel 里执行一条极短指令，保持会话活跃，防止 Kaggle 判定空闲而回收交互会话
            if s == "running" and (time.time() - _LAST_KA_TS) > 60 and (time.time() - float(st.get("started_epoch") or 0)) > 25:
                try:
                    ka = JE.exec_code("import time as _t; print('ka', int(_t.time()))", timeout=15)
                    if ka.get("ok"):
                        _LAST_KA_TS = time.time()
                        if (time.time() - _LAST_KA_LOG_TS) > 300:
                            _LAST_KA_LOG_TS = time.time()
                            _plog("会话保活心跳正常（每 60s 轻触一次内核，防止 Kaggle 空闲回收会话）")
                except Exception:  # noqa: BLE001
                    pass

            # 读取轻量远端状态（纯 REST，不走 WebSocket）
            rstatus = None
            try:
                txt = JE.read_text(REMOTE_BASE + "/status.json", timeout=12)
                if txt.strip():
                    rstatus = json.loads(txt)
            except Exception as e:  # noqa: BLE001
                if str(e)[:80] not in (""):
                    pass

            # 误判自愈：之前因网络抖动被切到 waiting_session，但会话已在线且远端监督器仍在跑 → 自动切回 running
            if s == "waiting_session" and isinstance(rstatus, dict) and str(rstatus.get("state") or "") in ("running", "starting"):
                st["status"] = "running"
                st["stage"] = "整册原生音画断点续跑中（已完成镜头自动跳过，成片自动带电影预告片式开场）"
                _save_state(st)
                s = "running"
                _plog("会话在线且远端仍在采样：已自动从等待状态切回运行")

            # 远端没有 status.json（刚贴入全新 Kaggle 会话/新容器）且本地要求运行或等待会话：
            # 用最新提示词重建整册任务表并全量部署（含脚本/任务/断点/配置），自动在全新双卡环境续跑
            if (rstatus is None and s in ("running", "waiting_session")
                    and (time.time() - _LAST_LAUNCH_TS) > 30 and _DEPLOY_LOCK.acquire(blocking=False)):
                try:
                    alive, _ = _native_sup_running()
                    if not alive:
                        _plog("检测到新 Kaggle 会话，正在用最新提示词重建整册台账并自动断点续跑…")
                        if st.get("mode") == "l1dc":
                            tasks = st.get("tasks") or []
                            local_map = _verified_local_map(tasks)
                            pend = [t for t in tasks if t["uid"] not in local_map]
                            _deploy_to_remote(tasks, local_map, max_this_run=len(pend) if pend else 1, chunk_shots=max(4, len(tasks)))
                        else:
                            book = int(st.get("book") or 1)
                            lessons_only = st.get("lessons_included_only")
                            if lessons_only is not None and not isinstance(lessons_only, list):
                                lessons_only = None
                            tasks = build_book_plan(book=book, lessons=lessons_only, include_transitions=True, reuse_existing_local=True)
                            local_map = _verified_local_map(tasks)
                            gids = [str(g) for g in (st.get("gpu_ids") or ["0", "1"])]
                            enc_gpu = str(st.get("enc_gpu") or gids[0])
                            max_run = int(st.get("max_shots") or 0) if st.get("lessons_included_only") else 0
                            _deploy_to_remote(tasks, local_map, max_this_run=max_run, chunk_shots=12,
                                              gpu_ids=gids, enc_gpu=enc_gpu)
                            st["tasks"] = tasks
                        st["status"] = "running"
                        st["stage"] = "整册原生音画断点续跑中（已完成镜头自动跳过，成片自动带 3 秒右左滑屏片头 + 连续声床）"
                        st["error"] = ""
                        st["started_epoch"] = time.time()
                        st["batch_id"] = "nb_" + time.strftime("%Y%m%d_%H%M%S")
                        _save_state(st)
                        _plog("新会话自动续跑已下发：本地已完成 %d 镜自动跳过" % len(local_map))
                except Exception as e:  # noqa: BLE001
                    try:
                        _plog("自动续跑探测异常：%s" % str(e)[:120])
                    except Exception:  # noqa: BLE001
                        pass
                finally:
                    _DEPLOY_LOCK.release()
                    _LAST_LAUNCH_TS = time.time()

            st = _load_state()
            tasks = st.get("tasks") or []
            local_map = _verified_local_map(tasks)
            prev_stored = st.get("local_files") or {}

            # 合并远端 done_uids 并下载未在本地的 MP4
            if rstatus:
                st["remote_status"] = rstatus
                done_uids = list(rstatus.get("done_uids") or [])
                tmap = {t["uid"]: t for t in tasks}
                new_downloads = 0
                for uid in done_uids:
                    t = tmap.get(uid)
                    if not t or uid in local_map:
                        continue
                    dst = os.path.join(LOCAL_CLIPS, uid + ".mp4")
                    try:
                        JE.download_file(REMOTE_BASE + "/clips/" + uid + ".mp4", dst, timeout=90)
                        if os.path.isfile(dst) and os.path.getsize(dst) > 60000:
                            _jsave(os.path.join(LOCAL_CLIPS, uid + ".json"), {
                                "uid": uid, "prompt_hash": t["prompt_hash"], "size": os.path.getsize(dst), "at": _now(),
                            })
                            local_map[uid] = dst
                            new_downloads += 1
                            _plog("断点落盘：%s 已下载到本地（L%s 镜%d）" % (uid, t["lesson"], int(t["idx"]) + 1))
                    except Exception as e:  # noqa: BLE001
                        _plog("下载 %s 失败（下轮自动重试）：%s" % (uid, str(e)[:120]))
                if new_downloads == 0 and len(done_uids) != st.get("_last_remote_done_uids"):
                    st["_last_remote_done_uids"] = len(done_uids)

                # 合成实时日志（远端 UTC 时间戳转北京时间并过滤本轮启动前旧行 + 本地心跳日志，统一时钟排序）
                started_ep = float(st.get("started_epoch") or 0)
                remote_tail = []
                for x in (rstatus.get("tail") or []):
                    if not isinstance(x, str):
                        continue
                    nx = _norm_remote_line(x, started_ep)
                    if nx and nx not in remote_tail[-4:]:
                        remote_tail.append(nx)
                for b_ln in (rstatus.get("bars") or [])[-2:]:
                    if isinstance(b_ln, str) and not re.match(r"^\[\d\d:\d\d:\d\d\]", b_ln) and ("it/s" in b_ln or "%|" in b_ln):
                        remote_tail.append("[%s] [采样步] %s" % (time.strftime("%H:%M:%S"), b_ln[-110:]))
                # 每 30 秒写一条本地进度心跳到持久日志列表（_LOCAL_LOGS 跨轮保留，日志区自然往下滚）
                if (st.get("status") in ("running", "pausing")) and (time.time() - float(st.get("_last_hb_ts") or 0) > 30):
                    st["_last_hb_ts"] = time.time()
                    acts = []
                    for a in (rstatus.get("active") or [])[:4]:
                        stg = "采样" if a.get("stage") == "sampling" else "解码"
                        acts.append("GPU%s %s %s(%ds)" % (a.get("gpu"), stg, str(a.get("uid", ""))[-8:], int(a.get("elapsed_sec") or 0)))
                    _plog("进度播报：本地已下载 %d/%d 镜 | %s" % (len(local_map), len(tasks), "；".join(acts) if acts else ("远端阶段 " + str(rstatus.get("phase") or ""))))
                with _LOCK:
                    loc = list(_LOCAL_LOGS[-40:])
                merged = remote_tail[-25:] + loc

                def _keyf(x):
                    m = re.match(r"^\[(\d\d:\d\d:\d\d)\]", x)
                    return m.group(1) if m else "99:99:99"
                merged.sort(key=_keyf)
                st["live_logs"] = merged[-70:]
                st["logs_at"] = time.strftime("%H:%M:%S")

            st["local_files"] = {uid: p for uid, p in local_map.items()}
            _save_state(st)

            # 组装完成的课文/导演剪辑版
            mode = st.get("mode")
            if mode == "l1dc":
                reuse = st.get("reuse_l1dc") or build_l1dc_plan()[1]
                # 每轮先把远端已就绪的试跑高潮镜头拉回本地（不依赖新插镜是否跑完，拿到即落盘）
                for it in reuse:
                    try:
                        _download_pilot_if_needed(it)
                    except Exception:  # noqa: BLE001
                        pass
                all_ready = bool(tasks) and len(local_map) == len(tasks) and all(_valid_mp4(it["path"]) for it in reuse)
                if all_ready:
                    _assemble_l1dc(reuse)
            elif mode == "book":
                book = int(st.get("book") or 1)
                nos = sorted(set(int(t["lesson"]) for t in tasks))
                built = st.get("lessons_built") or {}
                built_something = False
                for no in nos:
                    fn = built.get(str(no))
                    if fn and os.path.isfile(os.path.join(OUT, fn)):
                        continue
                    ordered = _lesson_shots_ready(no, tasks, local_map)
                    if ordered:
                        _assemble_lesson(book, no, ordered, local_map)
                        built_something = True
                        break  # 每次循环最多合成一课，避免阻塞状态刷新

                # 远端完成/限量完成检查（校验 updated_at 属于本轮启动之后，杜绝读到上一轮旧 completed 误停）
                rst = st.get("remote_status") or {}
                fresh_enough = float(rst.get("updated_at") or 0) >= float(st.get("started_epoch") or 0) - 20
                all_done_remote = (rst.get("done_shots") or 0) >= max(1, len(tasks))
                if (fresh_enough or all_done_remote) and (rst.get("state") == "completed" or rst.get("phase") == "completed"):
                    # 再扫一遍是否还有可合成的课
                    st = _load_state()
                    if st.get("mode") == "book" and st.get("status") == "running":
                        max_s = int(st.get("max_shots") or 0)
                        done_local = len(_verified_local_map(st.get("tasks") or []))
                        st["status"] = "paused"
                        st["stage"] = ("本次指定批量（%d 镜）已跑完并全部保存断点，点击「继续生成」即可接着往后跑" % max_s) if max_s > 0 else (
                            "远端任务已完成（本地完成 %d 镜）" % done_local)
                        _save_state(st)
                        _plog(st["stage"])

            # 暂停状态收敛：远端已进入 paused 且当前无活跃 worker
            st = _load_state()
            if st.get("status") == "pausing":
                rst = st.get("remote_status") or {}
                if rst.get("state") == "paused" or (rst.get("phase") == "paused"):
                    st["status"] = "paused"
                    st["stage"] = "已安全暂停（所有已完成镜头与 latent 均已落盘），随时点击「继续生成」从断点接着跑"
                    _save_state(st)
                    _plog("已进入安全暂停，断点完整保留")

            time.sleep(15)
        except Exception as e:  # noqa: BLE001
            try:
                _plog("后台同步异常（将继续重试）：%s" % str(e)[:150])
            except Exception:  # noqa: BLE001
                time.sleep(2)
            time.sleep(20)
