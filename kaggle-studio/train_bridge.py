# -*- coding: utf-8 -*-
"""DANN CheapLab 云端训练本地调度 + 实时拉取。

职责：
  - 任务管理（提交 / 取消 / 续接 / 详情），状态落盘 state/train/train_jobs.json
  - 训练数据集打包（dann_data.tar）与上传 Kaggle Dataset（按内容指纹去重）
  - 生成训练 Notebook 并推送到 Kaggle GPU（train_notebook + train_engine）
  - 实时同步：优先 Jupyter 直连（/api/contents）轮询 train_progress.json、cloud_train.log
    与 logs 目录，增量下载 .pth 权重 / loss 曲线 / 可视化 jpg / epoch_*.txt 到本地
    logs/cloud/<job_id>/；kernel 结束后再用 Kaggle output 接口补齐剩余产物
"""
import base64
import hashlib
import json
import os
import re
import tarfile
import threading
import time

import account_manager as ACC
import jupyter_engine as JE
import train_engine as TE
import train_notebook as TN
import video_engine as VE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # dann_cheaplab 项目根目录
STATE = os.path.join(HERE, "state", "train")
JOBS_PATH = os.path.join(STATE, "train_jobs.json")
CFG_PATH = os.path.join(STATE, "config.json")
DS_MARKER = os.path.join(STATE, "dataset_upload.json")
TAR_DIR = os.path.join(STATE, "tar")
TAR_PATH = os.path.join(TAR_DIR, "dann_data.tar")
LOCAL_LOGS_ROOT = os.path.join(ROOT, "logs", "cloud")
DATA_DIRS = ("VOCdevkit_1-2仁", "banli")
REMOTE_BASE = "dann_cheaplab"
REMOTE_LOGS = REMOTE_BASE + "/logs"
REMOTE_PROGRESS = "train_progress.json"
REMOTE_LOG = REMOTE_LOGS + "/cloud_train.log"
ACTIVE_STATES = ("queued", "preparing", "running")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".webp")

DEFAULTS = {
    "dataset_slug": "dann-cheaplab-data",
    "kernel_slug": "dann-cheaplab-train",
    "title": "DANN CheapLab Train",
    "machine_shape": "NvidiaTeslaT4",
    "epochs": 300,
    "batch_size": 4,
    "lr": 5e-4,
    "save_period": 1,
    "eval_period": 10,
    "num_workers": 2,
    "visual_num": 8,
    "lambda_domain": 0.5,
    "poll_sec": 20,
    "job_timeout_sec": 43200,
    "max_file_mb": 256,
    # 数据源：upload=打包上传本地数据 | kaggle_datasets=挂载 Kaggle 上已有的公开数据集
    "data_source": "upload",
    "source_dataset": "labkust/1-2wk-4055-dann",
    "target_dataset": "lab273273/nuts-banli",
    # 运行方式：session=交互会话+Jupyter直连（运行中实时下载） | push=后台推送运行（结束后回传）
    "run_mode": "session",
    # 目标域伪标签自训练（v2 改进）
    "use_target_pl": True,
    "pl_start_epoch": 2,
    "pl_weight": 1.0,
    "pl_thresh_bg": 0.95,
    "pl_thresh_fg": 0.80,
    "pl_fg_weight": 3.0,
    # 目标域带标注验证集（VOC 格式小数据集，用于量化板栗分割 mIoU）；空=不评估
    "target_val_dataset": "labkust/banli-val25",
    "target_val_tta": True,
    # 评估前 BN 重校准（训练时目标域前向会污染 BN running stats，导致 eval 态失配）
    "bn_recal_steps": 50,
    # GRL alpha 斜坡总 epoch 数（短训不要压到 epochs，否则对抗压力过早过强）
    "alpha_ramp_epochs": 300,
}

_LOCK = threading.RLock()
_THREADS = {}
_CANCELLED = set()
_DS_LOCK = threading.Lock()
_DS = {"stage": "idle", "progress": 0, "message": "", "error": "", "ref": ""}


# ------------------------------------------------------------------ 基础

def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _jload(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
            return d if isinstance(d, (dict, list)) else default
    except Exception:  # noqa: BLE001
        return default


def _jsave(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _num(v, cast, lo=None, hi=None, name=""):
    try:
        x = cast(v)
    except (TypeError, ValueError):
        raise ValueError("参数 %s 格式不正确：%r" % (name, v))
    if lo is not None and x < lo:
        raise ValueError("参数 %s 不能小于 %s" % (name, lo))
    if hi is not None and x > hi:
        raise ValueError("参数 %s 不能大于 %s" % (name, hi))
    return x


def config():
    cfg = dict(DEFAULTS)
    cfg.update(_jload(CFG_PATH, {}) or {})
    return cfg


def set_config(payload):
    cfg = config()
    p = payload or {}
    if "dataset_slug" in p:
        s = str(p["dataset_slug"] or "").strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{4,48}", s):
            raise ValueError("dataset_slug 需为 6~49 位小写字母/数字/连字符")
        cfg["dataset_slug"] = s
    if "kernel_slug" in p:
        s = str(p["kernel_slug"] or "").strip().lower().split("/")[-1]
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,48}", s):
            raise ValueError("kernel_slug 需为 3~49 位小写字母/数字/连字符")
        cfg["kernel_slug"] = s
    if "title" in p and str(p["title"] or "").strip():
        cfg["title"] = str(p["title"]).strip()[:50]
    if "machine_shape" in p and str(p["machine_shape"] or "").strip():
        cfg["machine_shape"] = str(p["machine_shape"]).strip()
    for k, lo, hi in (("epochs", 1, 2000), ("batch_size", 1, 64), ("save_period", 1, 100),
                      ("eval_period", 1, 200), ("num_workers", 0, 16), ("visual_num", 0, 100),
                      ("poll_sec", 5, 300), ("job_timeout_sec", 600, 604800), ("max_file_mb", 4, 4096)):
        if k in p and p[k] not in (None, ""):
            cfg[k] = _num(p[k], int, lo, hi, k)
    for k, lo, hi in (("lr", 1e-8, 1.0), ("lambda_domain", 0.0, 10.0)):
        if k in p and p[k] not in (None, ""):
            cfg[k] = _num(p[k], float, lo, hi, k)
    if "data_source" in p and p["data_source"] not in (None, ""):
        s = str(p["data_source"]).strip().lower()
        if s not in ("upload", "kaggle_datasets"):
            raise ValueError("data_source 只能是 upload 或 kaggle_datasets")
        cfg["data_source"] = s
    if "run_mode" in p and p["run_mode"] not in (None, ""):
        s = str(p["run_mode"]).strip().lower()
        if s not in ("session", "push"):
            raise ValueError("run_mode 只能是 session 或 push")
        cfg["run_mode"] = s
    for k in ("source_dataset", "target_dataset", "target_val_dataset"):
        if k in p and p[k] not in (None, ""):
            s = str(p[k]).strip().strip("/")
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*", s):
                raise ValueError("%s 需为 owner/slug 形式：%r" % (k, p[k]))
            cfg[k] = s
    if "target_val_dataset" in p and p["target_val_dataset"] in (None, ""):
        cfg["target_val_dataset"] = ""
    for k in ("use_target_pl", "target_val_tta"):
        if k in p and p[k] not in (None, ""):
            v = p[k]
            cfg[k] = bool(v) if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "on")
    if "pl_start_epoch" in p and p["pl_start_epoch"] not in (None, ""):
        cfg["pl_start_epoch"] = _num(p["pl_start_epoch"], int, 0, 100, "pl_start_epoch")
    if "bn_recal_steps" in p and p["bn_recal_steps"] not in (None, ""):
        cfg["bn_recal_steps"] = _num(p["bn_recal_steps"], int, 0, 500, "bn_recal_steps")
    if "alpha_ramp_epochs" in p and p["alpha_ramp_epochs"] not in (None, ""):
        cfg["alpha_ramp_epochs"] = _num(p["alpha_ramp_epochs"], int, 1, 2000, "alpha_ramp_epochs")
    for k, lo, hi in (("pl_weight", 0.0, 10.0), ("pl_thresh_bg", 0.5, 0.999),
                      ("pl_thresh_fg", 0.5, 0.999), ("pl_fg_weight", 0.1, 20.0)):
        if k in p and p[k] not in (None, ""):
            cfg[k] = _num(p[k], float, lo, hi, k)
    _jsave(CFG_PATH, cfg)
    return cfg


def jobs():
    return _jload(JOBS_PATH, []) or []


def _save_jobs(items):
    items = list(items)[:40]
    _jsave(JOBS_PATH, items)


def get_job(jid):
    for j in jobs():
        if j.get("id") == jid:
            return j
    return None


def _patch(jid, **kw):
    with _LOCK:
        items = jobs()
        job = next((j for j in items if j.get("id") == jid), None)
        if not job:
            return None
        job.update(kw)
        job["updated_at"] = _now()
        _save_jobs(items)
        return dict(job)


def _add_log(job, lines):
    if not lines:
        return
    job["log"] = (list(job.get("log") or []) + list(lines))[-300:]


# ------------------------------------------------------------------ 数据集

def _data_fingerprint():
    h = hashlib.sha1()
    total = 0
    n = 0
    for d in DATA_DIRS:
        base = os.path.join(ROOT, d)
        if not os.path.isdir(base):
            raise RuntimeError("缺少数据目录：%s" % base)
        for dp, dns, fns in os.walk(base):
            dns.sort()
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                rel = os.path.relpath(p, ROOT).replace("\\", "/")
                h.update(("%s|%d|%d\n" % (rel, st.st_size, int(st.st_mtime))).encode("utf-8"))
                total += st.st_size
                n += 1
    return {"fingerprint": h.hexdigest(), "files": n, "bytes": total}


def _build_tar(progress_cb=None):
    """把源域/目标域数据打成 dann_data.tar（不压缩，速度优先）。"""
    os.makedirs(TAR_DIR, exist_ok=True)
    tmp = TAR_PATH + ".tmp"
    meta = _data_fingerprint()
    done = 0
    total = max(1, meta["bytes"])
    t0 = time.time()
    with tarfile.open(tmp, "w") as tf:
        for d in DATA_DIRS:
            base = os.path.join(ROOT, d)
            for dp, dns, fns in os.walk(base):
                dns.sort()
                for fn in sorted(fns):
                    p = os.path.join(dp, fn)
                    if not os.path.isfile(p):
                        continue
                    arc = os.path.relpath(p, ROOT).replace("\\", "/")
                    tf.add(p, arcname=arc, recursive=False)
                    done += os.path.getsize(p)
                    if progress_cb and (time.time() - t0 > 0.5):
                        t0 = time.time()
                        try:
                            progress_cb(done, total)
                        except Exception:  # noqa: BLE001
                            pass
    os.replace(tmp, TAR_PATH)
    sha = _file_sha256(TAR_PATH)
    info = dict(meta)
    info.update({"sha256": sha, "tar_size": os.path.getsize(TAR_PATH), "built_at": _now()})
    _jsave(TAR_PATH + ".meta.json", info)
    return info


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dataset_state():
    """本地数据集/上传状态（给前端展示）。"""
    meta = _jload(TAR_PATH + ".meta.json", {}) or {}
    marker = _jload(DS_MARKER, {}) or {}
    with _DS_LOCK:
        live = dict(_DS)
    tar_ok = os.path.isfile(TAR_PATH)
    return {
        "tar_exists": tar_ok,
        "tar_size": os.path.getsize(TAR_PATH) if tar_ok else 0,
        "tar_ready": tar_ok and meta.get("sha256") == (marker.get("sha256") or "") and bool(marker.get("ref")),
        "meta": meta,
        "uploaded": marker,
        "live": live,
        "data_dirs": list(DATA_DIRS),
    }


def _set_ds(**kw):
    with _DS_LOCK:
        _DS.update(kw)


def prepare_dataset(owner, slug, job_id="", force=False):
    """确保数据集已打包并上传到 Kaggle（按 tar sha256 去重）。返回 {ok, ref, uploaded, sha256, version}。"""
    with _DS_LOCK:
        if _DS.get("stage") in ("building", "uploading", "waiting"):
            raise RuntimeError("数据集正在处理中：%s" % _DS.get("message"))
        _DS.update({"stage": "building", "progress": 0, "message": "检查本地数据集指纹", "error": "", "ref": ""})
    try:
        fp = _data_fingerprint()
        meta = _jload(TAR_PATH + ".meta.json", {}) or {}
        need_build = force or (not os.path.isfile(TAR_PATH)) or meta.get("fingerprint") != fp["fingerprint"]
        if need_build:
            _set_ds(stage="building", progress=0, message="打包数据集 tar（%d 个文件，%.2f GB）" % (fp["files"], fp["bytes"] / 1e9))
            meta = _build_tar(progress_cb=lambda d, t: _set_ds(progress=int(d * 100 / max(1, t))))
        sha = meta.get("sha256") or _file_sha256(TAR_PATH)
        marker = _jload(DS_MARKER, {}) or {}
        exists, ready, st, ver = TE.dataset_ready_state(owner, slug)
        if (not force) and exists and ready and marker.get("sha256") == sha and marker.get("owner") == owner \
                and marker.get("slug") == slug and str(marker.get("ref") or "").startswith(owner + "/"):
            _set_ds(stage="ready", progress=100, message="数据集已是最新（%s v%s）" % (marker.get("ref"), marker.get("version") or ver),
                    ref=marker.get("ref") or "%s/%s" % (owner, slug))
            return {"ok": True, "ref": "%s/%s" % (owner, slug), "uploaded": False, "sha256": sha,
                    "version": marker.get("version") or ver}
        size = os.path.getsize(TAR_PATH)
        _set_ds(stage="uploading", progress=0, message="上传数据集到 Kaggle（%.2f GB）" % (size / 1e9))
        ok, ref, vnum, err = TE.upload_dataset_file(
            owner, slug, TAR_PATH,
            title="DANN CheapLab Data",
            subtitle="DANN CheapLab 源域核桃仁 + 目标域板栗仁 分割训练数据",
            description="dann_cheaplab：VOCdevkit_1-2仁（源域有标注）+ banli（目标域无标注）打包为 dann_data.tar",
            version_notes="更新 dann_data.tar（sha256=%s）" % sha[:16],
            progress_cb=lambda d, t: _set_ds(progress=int(d * 100 / max(1, t)), message="上传数据集 %d%%" % int(d * 100 / max(1, t))),
        )
        if not ok:
            raise RuntimeError(err or "上传数据集失败")
        _set_ds(stage="waiting", progress=100, message="等待 Kaggle 处理数据集…")
        ready_ok, st2, ver2 = TE.wait_dataset_ready(owner, slug, timeout=1800, poll=15, on_tick=lambda s: None)
        if not ready_ok:
            raise RuntimeError("Kaggle 数据集未就绪：%s" % st2)
        marker = {"owner": owner, "slug": slug, "ref": ref, "sha256": sha, "version": vnum or ver2,
                  "uploaded_at": _now()}
        _jsave(DS_MARKER, marker)
        _set_ds(stage="ready", progress=100, message="数据集就绪：%s" % ref, ref=ref)
        return {"ok": True, "ref": ref, "uploaded": True, "sha256": sha, "version": marker["version"]}
    except Exception as exc:
        _set_ds(stage="error", error=str(exc)[:300], message="数据集处理失败")
        raise


def prepare_dataset_async(force=False):
    """后台打包并上传数据集（前端轮询 /api/train/status 的 dataset.live 查看进度）。"""
    with _DS_LOCK:
        if _DS.get("stage") in ("building", "uploading", "waiting"):
            return {"ok": True, "started": False, "message": "数据集正在处理中：%s" % _DS.get("message")}
    account = ACC.ensure_active(purpose="video", require_api=True)
    owner = str(account.get("api_owner") or account.get("username") or "").strip()
    if not owner:
        raise ValueError("无法确定当前账号的 Kaggle 用户名")
    slug = config()["dataset_slug"]

    def _work():
        try:
            prepare_dataset(owner, slug, "", force=bool(force))
        except Exception:  # noqa: BLE001
            pass

    threading.Thread(target=_work, daemon=True, name="train-dataset-prep").start()
    return {"ok": True, "started": True, "owner": owner, "slug": slug}


# ------------------------------------------------------------------ 实时同步

def _walk_remote(rel, depth=0):
    """递归列出 Jupyter 远端目录（返回 [{rel, path, size, mtime}]）。"""
    out = []
    if depth > 5:
        return out
    try:
        entries = JE.list_dir(rel, timeout=20)
    except Exception:  # noqa: BLE001
        return out
    for ent in entries or []:
        if not isinstance(ent, dict):
            continue
        name = str(ent.get("name") or "")
        typ = str(ent.get("type") or "")
        if not name:
            continue
        p = rel + "/" + name
        if typ == "directory":
            out.extend(_walk_remote(p, depth + 1))
        elif typ == "file":
            out.append({"rel": p[len(REMOTE_LOGS) + 1:], "path": p,
                        "size": int(ent.get("size") or 0),
                        "mtime": str(ent.get("last_modified") or "")})
    return out


def _parse_progress(text):
    try:
        d = json.loads(text or "{}")
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _apply_progress(job, prog):
    if not isinstance(prog, dict) or not prog:
        return
    for k in ("epoch", "total_epochs", "loss", "val_loss", "miou", "stage", "status", "elapsed_sec", "returncode"):
        if k in prog and prog[k] is not None:
            job[k] = prog[k]
    job["cloud_updated_at"] = str(prog.get("updated_at") or "")


def _remote_jupyter_sync(job, cfg):
    """Jupyter 直连实时拉取：进度 JSON、云端日志、logs/ 下新增/变化文件。返回是否在线。"""
    try:
        st = JE.status(timeout=5)
    except Exception:  # noqa: BLE001
        return False
    if not st.get("online"):
        return False
    local_dir = job["local_dir"]
    os.makedirs(local_dir, exist_ok=True)
    # 1) 进度 JSON
    try:
        raw = JE.read_text(REMOTE_PROGRESS, timeout=15)
        if raw:
            prog = _parse_progress(raw)
            _apply_progress(job, prog)
            with open(os.path.join(local_dir, "train_progress.json"), "w", encoding="utf-8") as f:
                f.write(raw)
    except Exception:  # noqa: BLE001
        pass
    # 2) 云端训练日志
    try:
        raw = JE.read_text(REMOTE_LOG, timeout=20)
        if raw:
            lines = raw.splitlines()
            job["log"] = lines[-300:]
            with open(os.path.join(local_dir, "cloud_train.log"), "w", encoding="utf-8", errors="replace") as f:
                f.write(raw)
    except Exception:  # noqa: BLE001
        pass
    # 3) logs/ 目录增量下载
    files_map = job.setdefault("files", {})
    max_bytes = int(cfg.get("max_file_mb") or 256) * 1024 * 1024
    synced_now = 0
    for ent in _walk_remote(REMOTE_LOGS):
        rel = ent["rel"]
        size = int(ent.get("size") or 0)
        if size > max_bytes:
            continue
        prev = files_map.get(rel)
        if prev and int(prev.get("size") or 0) == size and str(prev.get("mtime") or "") == ent["mtime"]:
            continue
        dst = os.path.join(local_dir, rel.replace("/", os.sep))
        try:
            JE.download_file(ent["path"], dst, timeout=300)
        except Exception:  # noqa: BLE001
            continue
        files_map[rel] = {"size": size, "mtime": ent["mtime"], "synced_at": _now()}
        synced_now += 1
    job["synced_files"] = len(files_map)
    job["synced_bytes"] = sum(int(v.get("size") or 0) for v in files_map.values())
    return True


def _final_output_sync(job, cfg):
    """kernel 结束后通过 Kaggle output 接口补齐 logs/ 与 train_progress.json。"""
    slug = job.get("kernel_slug")
    if not slug:
        return
    local_dir = job["local_dir"]
    os.makedirs(local_dir, exist_ok=True)
    files_map = job.setdefault("files", {})
    max_bytes = int(cfg.get("max_file_mb") or 256) * 1024 * 1024
    for f in TE.output_files(slug):
        path = str(f.get("path") or "")
        if not path:
            continue
        if path == REMOTE_PROGRESS:
            rel = REMOTE_PROGRESS
        elif path.startswith(REMOTE_BASE + "/"):
            rel = path[len(REMOTE_BASE) + 1:]
        else:
            continue
        if not (rel == REMOTE_PROGRESS or rel.startswith("logs/")):
            continue
        size = int(f.get("size") or 0)
        if size > max_bytes:
            continue
        prev = files_map.get(rel)
        if prev and int(prev.get("size") or 0) == size and os.path.isfile(os.path.join(local_dir, rel.replace("/", os.sep))):
            continue
        url = f.get("url") or ""
        if not url:
            continue
        dst = os.path.join(local_dir, rel.replace("/", os.sep))
        try:
            TE.download_url(url, dst, timeout=900)
        except Exception:  # noqa: BLE001
            continue
        if rel == REMOTE_PROGRESS:
            try:
                _apply_progress(job, _parse_progress(open(dst, encoding="utf-8").read()))
            except Exception:  # noqa: BLE001
                pass
        files_map[rel] = {"size": size, "mtime": "", "synced_at": _now()}
    job["synced_files"] = len(files_map)
    job["synced_bytes"] = sum(int(v.get("size") or 0) for v in files_map.values())


def _metrics_from_local(job, cfg):
    """从本地同步的 logs/loss_*/ 解析 loss/val_loss/mIoU 曲线与权重列表。"""
    local_dir = job.get("local_dir") or ""
    metrics, ckpts = [], []
    loss_dir = ""
    try:
        for name in sorted(os.listdir(local_dir), reverse=True):
            if name.startswith("loss_") and os.path.isdir(os.path.join(local_dir, name)):
                loss_dir = os.path.join(local_dir, name)
                break
    except OSError:
        pass
    losses, vals, mious = [], [], []
    if loss_dir:
        try:
            losses = [float(x) for x in open(os.path.join(loss_dir, "epoch_loss.txt"), encoding="utf-8").read().split()]
        except Exception:  # noqa: BLE001
            losses = []
        try:
            vals = [float(x) for x in open(os.path.join(loss_dir, "epoch_val_loss.txt"), encoding="utf-8").read().split()]
        except Exception:  # noqa: BLE001
            vals = []
        try:
            mious = [float(x) for x in open(os.path.join(loss_dir, "epoch_miou.txt"), encoding="utf-8").read().split()]
        except Exception:  # noqa: BLE001
            mious = []
    period = int(cfg.get("eval_period") or 10)
    miou_map = {}
    for idx, mv in enumerate(mious[1:], start=1):
        miou_map[idx * period] = mv
    n = max(len(losses), len(vals))
    for i in range(n):
        metrics.append({"epoch": i + 1,
                        "loss": losses[i] if i < len(losses) else None,
                        "val_loss": vals[i] if i < len(vals) else None,
                        "miou": miou_map.get(i + 1)})
    pth_dir = os.path.join(local_dir, "pth")
    try:
        for fn in sorted(os.listdir(pth_dir)):
            if fn.lower().endswith(".pth"):
                st = os.stat(os.path.join(pth_dir, fn))
                ckpts.append({"name": fn, "size": st.st_size, "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))})
    except OSError:
        pass
    job["metrics"] = metrics
    job["checkpoints"] = ckpts
    return metrics


def _sync_once(jid):
    """执行一次同步（Jupyter 直连优先，离线时退回 Kaggle REST 日志），返回更新后的 job。"""
    with _LOCK:
        job = get_job(jid)
        if not job:
            return None
        cfg = job.get("config") or config()
        job = dict(job)
    online = False
    try:
        online = _remote_jupyter_sync(job, cfg)
    except Exception:  # noqa: BLE001
        online = False
    slug = job.get("kernel_slug") or ""
    if (not online) and slug:
        try:
            lines = [ln for ln in TE.kernel_logs(slug, n=80) if ln and not ln.startswith("[")]
            if lines:
                job["log"] = lines[-300:]
                for ln in lines:
                    m = re.match(r"^Epoch:\s*(\d+)\s*/\s*(\d+)", ln.strip())
                    if m:
                        job["epoch"] = int(m.group(1))
                        job["total_epochs"] = int(m.group(2))
        except Exception:  # noqa: BLE001
            pass
    _metrics_from_local(job, cfg)
    epoch = int(job.get("epoch") or 0)
    total = max(1, int(job.get("total_epochs") or cfg.get("epochs") or 1))
    if job.get("status") not in ("complete",):
        job["progress"] = max(int(job.get("progress") or 0), min(95, int(10 + 85 * epoch / total)))
    job["sync_mode"] = "jupyter" if online else "kaggle_api"
    with _LOCK:
        items = jobs()
        for i, j in enumerate(items):
            if j.get("id") == jid:
                items[i] = job
                break
        _save_jobs(items)
    return job


# ------------------------------------------------------------------ 提交 / 轮询

def _resume_b64(job_cfg, jid):
    """断点续训：把选定的本地 .pth 读成 base64 嵌入 Notebook。"""
    rel = str(job_cfg.get("resume_file") or "").strip()
    if not rel:
        return "", ""
    path = None
    if job_cfg.get("resume_job"):
        base = os.path.join(LOCAL_LOGS_ROOT, str(job_cfg["resume_job"]))
        cand = os.path.join(base, rel.replace("/", os.sep))
        if os.path.isfile(cand):
            path = cand
    if path is None and os.path.isfile(rel):
        path = rel
    if path is None:
        raise ValueError("续训权重文件不存在：%s" % rel)
    if os.path.getsize(path) > 64 * 1024 * 1024:
        raise ValueError("续训权重超过 64MB，暂不支持内嵌上传")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii"), os.path.basename(path)


def submit(payload):
    p = payload or {}
    cfg = config()
    # 允许本次提交覆盖部分训练参数
    for k in ("epochs", "batch_size", "save_period", "eval_period", "num_workers", "visual_num",
              "lr", "lambda_domain", "machine_shape", "title", "dataset_slug", "kernel_slug",
              "data_source", "source_dataset", "target_dataset", "run_mode",
              "use_target_pl", "pl_start_epoch", "pl_weight", "pl_thresh_bg", "pl_thresh_fg",
              "pl_fg_weight", "target_val_dataset", "target_val_tta", "bn_recal_steps", "alpha_ramp_epochs"):
        if k in p and p[k] not in (None, ""):
            cfg = set_config({k: p[k]})
    jid = "tr_" + time.strftime("%Y%m%d-%H%M%S")
    with _LOCK:
        items = jobs()
        if any(j.get("status") in ACTIVE_STATES for j in items):
            raise ValueError("已有训练任务在进行中，请等待完成或先取消")
        job = {
            "id": jid,
            "created_at": _now(),
            "updated_at": _now(),
            "status": "queued",
            "stage": "排队中",
            "progress": 0,
            "epoch": 0,
            "total_epochs": int(cfg["epochs"]),
            "loss": None,
            "val_loss": None,
            "miou": None,
            "dataset_ref": "",
            "kernel_slug": "",
            "kernel_url": "",
            "error": "",
            "log": [],
            "files": {},
            "synced_files": 0,
            "synced_bytes": 0,
            "metrics": [],
            "checkpoints": [],
            "local_dir": os.path.join(LOCAL_LOGS_ROOT, jid),
            "config": {k: cfg[k] for k in ("epochs", "batch_size", "lr", "save_period", "eval_period",
                                            "num_workers", "visual_num", "lambda_domain", "machine_shape",
                                            "title", "dataset_slug", "kernel_slug",
                                            "data_source", "source_dataset", "target_dataset", "run_mode",
                                            "use_target_pl", "pl_start_epoch", "pl_weight", "pl_thresh_bg",
                                            "pl_thresh_fg", "pl_fg_weight", "target_val_dataset", "target_val_tta",
                                            "bn_recal_steps", "alpha_ramp_epochs")},
            "run_mode": cfg.get("run_mode") or "session",
            "resume_job": str(p.get("resume_job") or ""),
            "resume_file": str(p.get("resume_file") or ""),
            "backend": "kaggle_api",
        }
        job["config"].update({"resume_job": job["resume_job"], "resume_file": job["resume_file"]})
        items.insert(0, job)
        _save_jobs(items)
    t = threading.Thread(target=_run_job, args=(jid,), daemon=True, name="train-" + jid)
    _THREADS[jid] = t
    t.start()
    return {"ok": True, "job": job}


def _start_session(account, slug, wait_sec=600):
    """交互会话模式：打开 notebook 编辑页 → Run → Start session → 轮询 Kaggle Jupyter Server 面板拿到直连 URL → 校验 GPU → JE.set_url。"""
    import kaggle_session_oneclick as KO  # noqa: PLC0415
    from playwright.sync_api import sync_playwright  # noqa: PLC0415
    aid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(account.get("id") or account.get("username") or "acct"))
    profile = KO.PROFILE_ROOT / aid
    nb_edit = "https://www.kaggle.com/code/" + str(slug).lstrip("/") + "/edit"  # 编辑器页才有 Run 菜单
    jurl = ""
    with sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(
            user_data_dir=str(profile), channel="msedge", headless=True,
            args=KO.BROWSER_ARGS + ["--start-maximized"], viewport={"width": 1440, "height": 900},
            locale="en-US", ignore_https_errors=True, permissions=["clipboard-read", "clipboard-write"])
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        try:
            page.goto(nb_edit, wait_until="domcontentloaded", timeout=90000)
            page.wait_for_timeout(9000)
            if "/account/login" in page.url:
                raise RuntimeError("Kaggle 登录态失效，请先在网页登录一次该账号")
            # 1) 菜单里有 Start session 就点一次（没有说明会话已在跑/正在启动）
            if KO._open_run_menu(page):
                page.wait_for_timeout(800)
                KO._click_menu_item(page, r"Start session")
            page.wait_for_timeout(2000)
            if KO._page_has_text(page, ["Accelerator Quota Exceeded", "exceeded the number of hours allowed to use GPU"]):
                raise RuntimeError("该账号 GPU 周配额已用完")
            # 2) 轮询：Run → Kaggle Jupyter Server → 读取 VSCode 兼容 URL（会话分配 GPU 需要时间）
            t0 = time.time()
            while time.time() - t0 < wait_sec:
                if KO._open_run_menu(page):
                    if KO._click_menu_item(page, r"Kaggle Jupyter Server"):
                        page.wait_for_timeout(2500)
                        u = KO._extract_vscode_url(page)
                        if u:
                            jurl = u
                            break
                        page.keyboard.press("Escape")
                        page.wait_for_timeout(500)
                page.wait_for_timeout(7000)
            if not jurl:
                raise RuntimeError("等待 %ds 仍未读取到 Jupyter 直连 URL（会话可能仍在分配 GPU）" % int(wait_sec))
            ginfo = KO._session_gpu_check(jurl)
            if not ginfo.get("has_gpu"):
                raise RuntimeError("交互会话不是 GPU 会话：%s" % (ginfo.get("detail") or ""))
        finally:
            try:
                ctx.close()
            except Exception:  # noqa: BLE001
                pass
    JE.set_url(jurl)
    try:
        JE.probe()
    except Exception:  # noqa: BLE001
        pass
    return jurl


def _stop_session_quiet(account, slug):
    """训练结束后尽力停掉该账号的交互会话（释放 GPU 额度），失败不影响任务结果。
    判据是 Jupyter 直连是否离线：网页自动化报 closed_all 但直连仍在线时，
    删除 kernel 让 Kaggle 回收会话，并轮询直连确认。"""
    res = {"ok": False}
    try:
        import kaggle_session_oneclick as KO  # noqa: PLC0415
        nb_url = "https://www.kaggle.com/code/" + str(slug).lstrip("/")
        res = KO.close_all_sessions_for(account, nb_url) or res
    except Exception:  # noqa: BLE001
        pass

    def _online():
        try:
            return bool(JE.status(timeout=8).get("online"))
        except Exception:  # noqa: BLE001
            return False

    online = _online()
    if online:
        try:
            _code, ks = JE._req("GET", "/api/kernels", timeout=12)
            for k in (ks or []):
                kid = k.get("id")
                if kid:
                    JE._req("DELETE", "/api/kernels/" + kid, timeout=15)
        except Exception:  # noqa: BLE001
            pass
        for _ in range(24):
            time.sleep(5)
            online = _online()
            if not online:
                break
    res = dict(res or {})
    res["verified_offline"] = not online
    return res


def _run_job(jid):
    lbl = "DANN 云端训练"
    reserved = False
    try:
        job = get_job(jid)
        if not job:
            return
        _patch(jid, status="preparing", stage="校验 Kaggle 账号与凭证")
        account = ACC.ensure_active(purpose="video", require_api=True)
        owner = str(account.get("api_owner") or account.get("username") or "").strip()
        if not owner:
            raise RuntimeError("无法确定当前账号的 Kaggle 用户名")
        VE.set_active_credentials(token=account.get("token", ""), username=account.get("username", ""), key=account.get("key", ""))
        ACC.reserve_job(lbl)
        reserved = True
        cfg = job.get("config") or config()
        use_mount = str(cfg.get("data_source") or "upload") == "kaggle_datasets"
        src_ds = cfg.get("source_dataset") or DEFAULTS["source_dataset"]
        tgt_ds = cfg.get("target_dataset") or DEFAULTS["target_dataset"]
        # 1) 数据集：上传本地数据 或 直接挂载 Kaggle 已有数据集
        tval_ds = str(cfg.get("target_val_dataset") or "")
        if use_mount:
            dataset_sources = [src_ds, tgt_ds] + ([tval_ds] if tval_ds else [])
            ds_ref = "%s + %s" % (src_ds, tgt_ds) + (" + %s(目标域验证)" % tval_ds if tval_ds else "")
            _patch(jid, dataset_ref=ds_ref, stage="挂载已有 Kaggle 数据集：%s" % ds_ref, progress=5)
        else:
            _patch(jid, stage="准备训练数据集（打包/上传/去重）", progress=2)
            ds = prepare_dataset(owner, cfg["dataset_slug"], jid)
            dataset_sources = [ds["ref"]]
            _patch(jid, dataset_ref=ds["ref"], stage="数据集就绪：%s" % ds["ref"], progress=5)
        if jid in _CANCELLED:
            _patch(jid, status="cancelled", stage="已取消", finished_at=_now())
            return
        # 2) 续训权重 + Notebook
        _patch(jid, stage="生成云端训练 Notebook", progress=6)
        resume_b64, _rn = _resume_b64(job, jid)
        nb_cfg = {
            "job_id": jid,
            "dataset_slug": cfg["dataset_slug"],
            "data_tar_name": os.path.basename(TAR_PATH),
            "source_dir": DATA_DIRS[0],
            "target_dir": DATA_DIRS[1],
            "use_kaggle_datasets": use_mount,
            "source_mount_dir": ("/kaggle/input/" + src_ds.split("/")[-1]) if use_mount else "",
            "target_mount_dir": ("/kaggle/input/" + tgt_ds.split("/")[-1]) if use_mount else "",
            "epochs": int(cfg["epochs"]),
            "batch_size": int(cfg["batch_size"]),
            "lr": float(cfg["lr"]),
            "save_period": int(cfg["save_period"]),
            "eval_period": int(cfg["eval_period"]),
            "num_workers": int(cfg["num_workers"]),
            "visual_num": int(cfg["visual_num"]),
            "lambda_domain": float(cfg["lambda_domain"]),
            "use_target_pl": bool(cfg.get("use_target_pl", DEFAULTS["use_target_pl"])),
            "pl_start_epoch": int(cfg.get("pl_start_epoch", DEFAULTS["pl_start_epoch"])),
            "pl_weight": float(cfg.get("pl_weight", DEFAULTS["pl_weight"])),
            "pl_thresh_bg": float(cfg.get("pl_thresh_bg", DEFAULTS["pl_thresh_bg"])),
            "pl_thresh_fg": float(cfg.get("pl_thresh_fg", DEFAULTS["pl_thresh_fg"])),
            "pl_fg_weight": float(cfg.get("pl_fg_weight", DEFAULTS["pl_fg_weight"])),
            "target_val_dir": ("/kaggle/input/" + tval_ds.split("/")[-1]) if tval_ds else "",
            "target_val_tta": bool(cfg.get("target_val_tta", DEFAULTS["target_val_tta"])),
            "bn_recal_steps": int(cfg.get("bn_recal_steps", DEFAULTS["bn_recal_steps"])),
            "alpha_ramp_epochs": int(cfg.get("alpha_ramp_epochs", DEFAULTS["alpha_ramp_epochs"])),
            "resume_b64": resume_b64,
        }
        code = TN.build(nb_cfg)
        # 3) 推送 kernel（session 模式用 Quick Save：只保存版本/挂载，不触发后台运行）
        slug = "%s/%s" % (owner, cfg["kernel_slug"])
        run_mode = str(cfg.get("run_mode") or job.get("run_mode") or "session")
        _patch(jid, stage="推送训练 Notebook 到 Kaggle（%s）" % slug, progress=8)
        if run_mode == "session":
            res = TE.push_kernel(code, slug, title=cfg.get("title") or DEFAULTS["title"],
                                 dataset_sources=dataset_sources, machine=cfg.get("machine_shape") or "NvidiaTeslaT4",
                                 gpu=True, internet=True, no_run=True)
            ref = res.get("ref") or slug
            _patch(jid, kernel_slug=ref, kernel_url=res.get("url") or "",
                   stage="启动交互会话（GPU）", progress=9)
            jurl = _start_session(account, ref)
            _patch(jid, stage="上传训练脚本到会话并后台启动", progress=10,
                   jupyter_url=JE.mask_url(jurl))
            JE.upload_text("dann_cheaplab_run.py", code)
            pid = JE.start_background("dann_cheaplab_run.py", log_rel="dann_cheaplab/run_boot.log",
                                      pid_rel="dann_cheaplab/run.pid")
            _patch(jid, status="running", stage="云端训练中（Jupyter 直连实时同步）", progress=10,
                   session_pid=pid, sync_mode="jupyter")
            _poll_loop(jid)
        else:
            res = TE.push_kernel(code, slug, title=cfg.get("title") or DEFAULTS["title"],
                                 dataset_sources=dataset_sources, machine=cfg.get("machine_shape") or "NvidiaTeslaT4",
                                 gpu=True, internet=True)
            _patch(jid, kernel_slug=res.get("ref") or slug, kernel_url=res.get("url") or "",
                   status="running", stage="云端排队/启动中", progress=10)
            _poll_loop(jid)
    except Exception as exc:  # noqa: BLE001
        _patch(jid, status="error", stage="失败", error=str(exc)[:500], finished_at=_now())
    finally:
        if reserved:
            try:
                ACC.release_job(lbl)
            except Exception:  # noqa: BLE001
                pass


def _poll_loop(jid):
    cfg = config()
    poll = max(5, int(cfg.get("poll_sec") or 20))
    timeout = int(cfg.get("job_timeout_sec") or 43200)
    t0 = time.time()
    offline_hits = 0
    last_keepalive = time.time()
    while True:
        job = get_job(jid)
        if not job:
            return
        if jid in _CANCELLED:
            _patch(jid, status="cancelled", stage="已取消（云端 kernel 可能仍在运行）", finished_at=_now())
            return
        if time.time() - t0 > timeout:
            _patch(jid, status="timeout", stage="轮询超时", error="超过 %ds 未完成" % timeout, finished_at=_now())
            return
        try:
            job = _sync_once(jid) or job
        except Exception:  # noqa: BLE001
            pass
        if str(job.get("run_mode") or "") == "session":
            # ---- 交互会话 + Jupyter 直连：进度/文件由 _remote_jupyter_sync 实时拉取 ----
            st = str(job.get("status") or "").lower()
            if st in ("complete", "error"):
                try:
                    _sync_once(jid)  # 收尾再同步一次，确保最后的曲线/可视化/pth 落盘
                    job = dict(get_job(jid) or job)
                    _metrics_from_local(job, job.get("config") or cfg)
                    with _LOCK:
                        items = jobs()
                        for i, j in enumerate(items):
                            if j.get("id") == jid:
                                items[i] = job
                                break
                        _save_jobs(items)
                except Exception:  # noqa: BLE001
                    pass
                ok = st == "complete"
                _patch(jid, status="complete" if ok else "error",
                       stage="训练完成，产物已实时同步到本地" if ok else "云端训练失败",
                       progress=100 if ok else (job.get("progress") or 10),
                       finished_at=_now(), sync_mode="jupyter",
                       error="" if ok else ("训练进程退出码 %s" % job.get("returncode")))
                try:
                    _stop_session_quiet(ACC.active_account() or {}, job.get("kernel_slug") or "")
                except Exception:  # noqa: BLE001
                    pass
                return
            try:
                online = bool(JE.status(timeout=5).get("online"))
            except Exception:  # noqa: BLE001
                online = False
            if online:
                offline_hits = 0
                # 保活：交互会话空闲会被 Kaggle 回收，定期在 kernel 里执行一句以重置活跃时间
                if time.time() - last_keepalive >= 240:
                    last_keepalive = time.time()
                    try:
                        JE.exec_code("print('keepalive')", timeout=20)
                    except Exception:  # noqa: BLE001
                        pass
            else:
                offline_hits += 1
                if offline_hits >= 8:
                    _patch(jid, status="error", stage="云端训练失败",
                           error="Jupyter 直连失联（交互会话可能被 Kaggle 停止）", finished_at=_now())
                    return
            if "云端训练中" not in str(job.get("stage") or ""):
                _patch(jid, stage="云端训练中（Jupyter 直连实时同步）")
            time.sleep(poll)
            continue
        slug = job.get("kernel_slug") or ""
        if not slug:
            _patch(jid, status="error", stage="失败", error="缺少 kernel_slug", finished_at=_now())
            return
        st = TE.kernel_status(slug)
        s = str(st.get("status") or "").lower()
        if s in ("complete",):
            try:
                job = dict(get_job(jid) or job)
                _final_output_sync(job, job.get("config") or cfg)
                _metrics_from_local(job, job.get("config") or cfg)
                with _LOCK:
                    items = jobs()
                    for i, j in enumerate(items):
                        if j.get("id") == jid:
                            items[i] = job
                            break
                    _save_jobs(items)
            except Exception:  # noqa: BLE001
                pass
            prog = job.get("progress") or 0
            _patch(jid, status="complete", stage="训练完成，产物已同步到本地", progress=100,
                   finished_at=_now(), sync_mode="kaggle_api")
            return
        if s in ("error", "failed", "cancelled", "cancelacknowledged") and not st.get("transient"):
            try:
                job = dict(get_job(jid) or job)
                _final_output_sync(job, job.get("config") or cfg)
                with _LOCK:
                    items = jobs()
                    for i, j in enumerate(items):
                        if j.get("id") == jid:
                            items[i] = job
                            break
                    _save_jobs(items)
            except Exception:  # noqa: BLE001
                pass
            _patch(jid, status="error", stage="云端训练失败",
                   error=str(st.get("failure") or st.get("error") or s)[:500], finished_at=_now())
            return
        if s in ("queued", "pending"):
            _patch(jid, stage="云端排队/启动中")
        elif s == "running":
            if (job.get("stage") or "").startswith("云端排队"):
                _patch(jid, stage="云端训练中")
        time.sleep(poll)


def stop_cloud(jid=""):
    """用本机 Edge 登录态（Kaggle 网页）停掉该账号云端 notebook 的排队/运行会话。
    Kaggle 公开 REST API 没有停止接口（内部 RPC 对 API Token 返回 403），因此走网页自动化；
    确认 closed_all=True 后把任务标记为 cancelled。"""
    job = get_job(jid) if jid else None
    cfg = (job or {}).get("config") or config()
    acc = ACC.active_account() or {}
    slug = (job or {}).get("kernel_slug") or ("%s/%s" % (acc.get("username") or "",
                                                         cfg.get("kernel_slug") or DEFAULTS["kernel_slug"]))
    slug = slug.lstrip("/")
    url = "https://www.kaggle.com/code/" + slug
    import kaggle_session_oneclick as KO  # noqa: PLC0415
    res = KO.close_all_sessions_for(acc, url)
    if job and res.get("ok") and res.get("closed_all"):
        job = _patch(jid, status="cancelled", stage="已停止云端会话", finished_at=_now(),
                     cloud_stop={"code": res.get("code"), "stopped": res.get("stopped") or [], "at": _now()}) or job
    return {"ok": bool(res.get("ok")), "closed_all": bool(res.get("closed_all")),
            "code": res.get("code"), "detail": res.get("detail", ""),
            "stopped": res.get("stopped") or [], "remaining": res.get("remaining") or [],
            "kernel_url": url, "job": job}


def sync_now(jid):
    if not get_job(jid):
        raise ValueError("任务不存在：%s" % jid)
    job = _sync_once(jid)
    return {"ok": True, "job": job}


def cancel(jid):
    job = get_job(jid)
    if not job:
        raise ValueError("任务不存在：%s" % jid)
    _CANCELLED.add(jid)
    if job.get("status") in ACTIVE_STATES:
        _patch(jid, status="cancelled", stage="已取消（云端 kernel 可能仍在运行）", finished_at=_now())
    return {"ok": True, "job": get_job(jid)}


def reconcile_and_resume():
    """服务启动：续接仍在运行的任务（继续实时拉取），清理中断在提交阶段的任务。"""
    resumed = 0
    for job in jobs():
        jid = job.get("id") or ""
        if not jid or jid in _THREADS and _THREADS[jid].is_alive():
            continue
        if job.get("status") not in ACTIVE_STATES:
            # 已完成但收尾字段缺失（如进程在收尾补丁前退出）：补齐 stage/progress/finished_at
            if job.get("status") in ("complete", "error") and not job.get("finished_at"):
                ok = job.get("status") == "complete"
                _patch(jid, stage="训练完成，产物已实时同步到本地" if ok else "云端训练失败",
                       progress=100 if ok else job.get("progress"),
                       finished_at=_now(), sync_mode=job.get("sync_mode") or "jupyter")
            continue
        if not job.get("kernel_slug"):
            _patch(jid, status="error", stage="服务重启中断", error="任务在推送前中断，请重新提交", finished_at=_now())
            continue
        _patch(jid, status="running", stage="服务重启，续接云端训练监控")
        t = threading.Thread(target=_poll_loop, args=(jid,), daemon=True, name="train-resume-" + jid)
        _THREADS[jid] = t
        t.start()
        resumed += 1
    return resumed


# ------------------------------------------------------------------ 视图

def _public_job(job):
    out = dict(job or {})
    out.pop("files", None)
    out.pop("log", None)
    return out


def status():
    try:
        acc = ACC.active_account() or {}
        cred = {"configured": bool(acc.get("token") or acc.get("key")),
                "username": str(acc.get("username") or ""),
                "api_owner": str(ACC.api_owner(acc) or "") if acc else "",
                "auth": "token" if acc.get("token") else ("key" if acc.get("key") else "none")}
    except Exception as exc:  # noqa: BLE001
        cred = {"configured": False, "err": str(exc)[:160]}
    try:
        jup = JE.status(timeout=5)
    except Exception as exc:  # noqa: BLE001
        jup = {"configured": False, "online": False, "err": str(exc)[:120]}
    return {
        "ok": True,
        "credentials": cred,
        "jupyter": jup,
        "config": config(),
        "jobs": [_public_job(j) for j in jobs()[:20]],
        "dataset": dataset_state(),
        "local_root": LOCAL_LOGS_ROOT,
        "resume_candidates": resume_candidates(),
        "project_root": ROOT,
    }


def resume_candidates():
    out = []
    for job in jobs():
        jid = job.get("id") or ""
        for ck in job.get("checkpoints") or []:
            out.append({"job_id": jid, "file": "pth/" + ck["name"], "name": ck["name"],
                        "size": ck.get("size"), "mtime": ck.get("mtime"),
                        "label": "%s · %s" % (jid, ck["name"])})
    return out[:30]


def job_detail(jid):
    job = get_job(jid)
    if not job:
        raise ValueError("任务不存在：%s" % jid)
    files = []
    for rel, meta in sorted((job.get("files") or {}).items()):
        low = rel.lower()
        files.append({"rel": rel, "size": int(meta.get("size") or 0), "mtime": meta.get("mtime") or "",
                      "synced_at": meta.get("synced_at") or "",
                      "is_image": low.endswith(IMAGE_EXTS),
                      "is_pth": low.endswith(".pth")})
    return {"ok": True, "job": _public_job(job), "files": files,
            "metrics": job.get("metrics") or [], "log": (job.get("log") or [])[-200:],
            "checkpoints": job.get("checkpoints") or []}


def file_path(jid, rel):
    job = get_job(jid)
    if not job:
        return None
    base = os.path.abspath(job.get("local_dir") or "")
    target = os.path.abspath(os.path.join(base, str(rel or "").replace("/", os.sep)))
    if not base or not target.startswith(base + os.sep):
        return None
    return target if os.path.isfile(target) else None


def open_folder(jid=""):
    path = os.path.join(LOCAL_LOGS_ROOT, jid) if jid else LOCAL_LOGS_ROOT
    os.makedirs(path, exist_ok=True)
    try:
        os.startfile(path)  # noqa: S606
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("无法打开目录：%s" % str(exc)[:120])
    return {"ok": True, "dir": path}
