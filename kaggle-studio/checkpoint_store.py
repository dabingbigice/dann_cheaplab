# -*- coding: utf-8 -*-
"""跨账号分镜级断点续跑存储（atomically persisted under state/checkpoints/）。

每个剧集/自由剧本对应一个稳定 checkpoint key：
  state/checkpoints/<key>.json   — 元数据、resolved_seed、已完成镜头、关键帧清单、接力历史
  state/checkpoints/<key>/       — 持久保存的 scene_XXX.mp4、char_XX.png、kf_XXX.png
"""
import base64
import hashlib
import io
import json
import os
import re
import shutil
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, "state")
CKPT_ROOT = os.path.join(STATE, "checkpoints")
_LOCK = threading.RLock()


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _safe_key(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(s or "ep"))[:80]


def episode_key(job):
    strat = _safe_key(job.get("strategy") or "default")
    mode = str(job.get("mode") or "drama")
    if mode == "drama" and job.get("project_id") and job.get("episode_id"):
        return _safe_key("drama_%s_%s_%s" % (job["project_id"], job["episode_id"], strat))
    if mode == "custom":
        title = str(job.get("custom_title") or "")
        h = hashlib.md5(title.encode("utf-8")).hexdigest()[:8]
        return _safe_key("custom_%s_%s" % (h, strat))
    return _safe_key("b%sl%s_%s" % (job.get("book") or 0, job.get("lesson") or 0, strat))


def _meta_path(key):
    return os.path.join(CKPT_ROOT, _safe_key(key) + ".json")


def _dir_path(key):
    return os.path.join(CKPT_ROOT, _safe_key(key))


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load(key):
    p = _meta_path(key)
    with _LOCK:
        if not os.path.isfile(p):
            return None
        try:
            data = json.load(open(p, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        # 过滤掉磁盘上已丢失的文件引用
        done = {}
        for k, v in (data.get("done_clips") or {}).items():
            if v and os.path.isfile(str(v)) and os.path.getsize(str(v)) > 10000:
                done[str(k)] = str(v)
        data["done_clips"] = done
        kfs = {}
        for k, v in (data.get("kf_files") or {}).items():
            if v and os.path.isfile(str(v)) and os.path.getsize(str(v)) > 1000:
                kfs[str(k)] = str(v)
        data["kf_files"] = kfs
        return data


def save_clips(key, job, total_scenes=0, clip_map=None, kf_paths=None, resolved_seed=None, status="partial"):
    """把已验证的 scene_*.mp4 与 char_*.png / kf_*.png 拷贝进持久化断点目录并更新清单。"""
    key = _safe_key(key)
    cdir = _dir_path(key)
    os.makedirs(cdir, exist_ok=True)
    with _LOCK:
        cur = load(key) or {
            "key": key,
            "mode": job.get("mode") or "drama",
            "project_id": job.get("project_id") or "",
            "episode_id": job.get("episode_id") or "",
            "title": job.get("custom_title") or job.get("id") or key,
            "strategy": job.get("strategy") or "",
            "style": job.get("style") or "cn_drama",
            "aspect": job.get("aspect") or "9:16",
            "letterbox": bool(job.get("letterbox", False)),
            "tts_enabled": job.get("tts_enabled"),
            "tts_voice": job.get("tts_voice") or "",
            "tts_rate": job.get("tts_rate") or "",
            "bgm_enabled": job.get("bgm_enabled"),
            "bgm_mood": job.get("bgm_mood") or "",
            "custom_prompts": job.get("custom_prompts") or [],
            "custom_dialogues": job.get("custom_dialogues") or [],
            "clip_sec": job.get("clip_sec") or 3.0,
            "overrides": job.get("overrides") or {},
            "total_scenes": int(total_scenes or job.get("scenes") or 0),
            "resolved_seed": int(resolved_seed) if resolved_seed is not None and int(resolved_seed) >= 0 else -1,
            "done_clips": {},
            "kf_files": {},
            "handoff_count": int(job.get("quota_handoff_count") or 0),
            "tried_accounts": list(job.get("quota_tried_accounts") or []),
            "history": [],
            "created_at": _now(),
        }
        if total_scenes and int(total_scenes) > 0:
            cur["total_scenes"] = max(int(cur.get("total_scenes") or 0), int(total_scenes))
        if resolved_seed is not None and int(resolved_seed) >= 0 and int(cur.get("resolved_seed", -1)) < 0:
            cur["resolved_seed"] = int(resolved_seed)
        if job.get("quota_handoff_count") is not None:
            cur["handoff_count"] = max(int(cur.get("handoff_count") or 0), int(job.get("quota_handoff_count") or 0))
        acc_id = str(job.get("account_id") or "")
        tried = list(cur.get("tried_accounts") or [])
        for x in list(job.get("quota_tried_accounts") or []) + ([acc_id] if acc_id else []):
            if x and x not in tried:
                tried.append(x)
        cur["tried_accounts"] = tried

        for k, src in (clip_map or {}).items():
            if not src or not os.path.isfile(str(src)) or os.path.getsize(str(src)) <= 10000:
                continue
            si = int(k)
            dst = os.path.join(cdir, "scene_%03d.mp4" % si)
            if os.path.abspath(str(src)) != os.path.abspath(dst):
                shutil.copy2(str(src), dst)
            cur["done_clips"][str(si)] = dst

        for src in (kf_paths or []):
            if not src or not os.path.isfile(str(src)) or os.path.getsize(str(src)) <= 1000:
                continue
            bn = os.path.basename(str(src))
            if not ((bn.startswith(("char_", "kf_")) and bn.endswith(".png")) or bn == "kf_manifest.json"):
                continue
            dst = os.path.join(cdir, bn)
            if os.path.abspath(str(src)) != os.path.abspath(dst):
                shutil.copy2(str(src), dst)
            cur["kf_files"][bn] = dst

        tot = int(cur.get("total_scenes") or 0)
        done_ints = {int(x) for x in cur["done_clips"].keys()}
        cur["missing_shots"] = [i for i in range(tot) if i not in done_ints] if tot > 0 else []
        cur["status"] = status
        cur["last_job_id"] = job.get("id") or ""
        cur["updated_at"] = _now()
        cur["history"] = (cur.get("history") or [])[-12:] + [{
            "job_id": job.get("id") or "",
            "account": acc_id,
            "done": len(cur["done_clips"]),
            "total": tot,
            "status": status,
            "at": _now(),
        }]
        _write_json(_meta_path(key), cur)
        return cur


def mark_done(key, mp4=""):
    key = _safe_key(key)
    with _LOCK:
        cur = load(key)
        if not cur:
            return
        cur["status"] = "done"
        cur["mp4"] = str(mp4 or "")
        cur["updated_at"] = _now()
        _write_json(_meta_path(key), cur)


def reset(key):
    key = _safe_key(key)
    with _LOCK:
        p = _meta_path(key)
        d = _dir_path(key)
        if os.path.isfile(p):
            os.remove(p)
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
    return {"ok": True}


def list_partial():
    out = []
    with _LOCK:
        if not os.path.isdir(CKPT_ROOT):
            return out
        for fn in sorted(os.listdir(CKPT_ROOT)):
            if not fn.endswith(".json"):
                continue
            data = load(fn[:-5])
            if not data or data.get("status") == "done":
                continue
            if not data.get("done_clips") and not data.get("kf_files"):
                continue
            out.append({
                "key": data["key"],
                "title": data.get("title") or data["key"],
                "strategy": data.get("strategy") or "",
                "project_id": data.get("project_id") or "",
                "episode_id": data.get("episode_id") or "",
                "done_count": len(data.get("done_clips") or {}),
                "total_scenes": int(data.get("total_scenes") or 0),
                "kf_count": len([k for k in (data.get("kf_files") or {}) if k.endswith(".png")]),
                "missing_shots": data.get("missing_shots") or [],
                "handoff_count": int(data.get("handoff_count") or 0),
                "updated_at": data.get("updated_at") or "",
            })
    out.sort(key=lambda x: x.get("updated_at") or "", reverse=True)
    return out


def encode_kf_b64(kf_files, max_side=864, quality=86, max_total_bytes=750000, priority_shots=None):
    """把 char_*.png / kf_*.png 压成紧凑 JPEG base64 字典，供接力账号像素级复用锁脸关键帧。
    优先保留人物定妆图（char_*.png）与待续跑缺失镜头的关键帧（priority_shots）。"""
    if not kf_files:
        return {}
    out = {}
    used = 0
    try:
        from PIL import Image  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return {}
    prio_names = {"kf_%03d.png" % int(i) for i in (priority_shots or [])}
    def _rank(bn):
        if bn.startswith("char_"):
            return (0, bn)
        if bn in prio_names:
            return (1, bn)
        return (2, bn)
    for bn in sorted(kf_files.keys(), key=_rank):
        if not (bn.startswith(("char_", "kf_")) and bn.endswith(".png")):
            continue
        fp = kf_files[bn]
        if not fp or not os.path.isfile(fp):
            continue
        try:
            im = Image.open(fp).convert("RGB")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            if used + len(b64) > max_total_bytes:
                continue
            out[bn] = b64
            used += len(b64)
        except Exception:  # noqa: BLE001
            continue
    return out
