# -*- coding: utf-8 -*-
"""8799 统一生图/视频系统的唯一 Kaggle 账号状态管理模块。

核心约束：
  1) 单账号独占：同一时刻最多一个 active 账号，凭证仅保存在工作区外账号库 accounts.json。
  2) 任务锁定：任意 Kaggle 任务（三册断点生图 / 自由生图 / AI 视频 / NCE2 重画）运行期间，
     禁止切换账号、退出登录、删除账号或修改当前账号的凭证与 Kernel。
  3) 全局同步：切换 / 退出 / 编辑当前账号 / 启动时，原子同步 ~/.kaggle/、相关 config.json
     以及本进程 os.environ，并通知已注册的监听器清理缓存（如状态/日志缓存）。
  4) 凭证隔离：绝不向前端或日志返回明文 token/key，也不返回 Kaggle 服务端错误正文。
"""
import base64
import datetime
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HOME = Path.home()
STATE_DIR = Path(os.environ.get("VIDEO_STUDIO_KAGGLE_STATE") or (HOME / ".workbuddy/skills/colab-llm/state/kaggle"))
ACCOUNTS_FILE = STATE_DIR / "accounts.json"
CRED_DIR = Path(os.environ.get("VIDEO_STUDIO_KAGGLE_CRED_DIR") or os.environ.get("KAGGLE_CONFIG_DIR") or (HOME / ".kaggle"))
TOKEN_FILE = CRED_DIR / "access_token"
JSON_FILE = CRED_DIR / "kaggle.json"
SKILL_CFG = (Path(os.environ.get("KG_SKILL_DIR")) / "config.json") if os.environ.get("KG_SKILL_DIR") else (
    (STATE_DIR / "skill_config.json") if os.environ.get("VIDEO_STUDIO_KAGGLE_STATE") else (HOME / ".workbuddy/skills/kaggle-gen/config.json")
)
LEGACY_CFG = STATE_DIR / "config.json"
STUDIO_CFG = HERE / "state/config.json"
VIDEO_CFG = HERE / "state/video_config.json"
LEGACY_JOBS = STATE_DIR / "jobs.json"
STUDIO_JOBS = HERE / "state/jobs.json"
VIDEO_JOBS = HERE / "state/video_jobs.json"
H3_JOBS = HERE / "state/h3_jobs.json"
NATIVE_STATE = HERE / "state/native_batch.json"

LOCK = threading.RLock()
_BUSY_PROBES = []
_CHANGE_LISTENERS = []
_USERNAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}/[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
_ACTIVE_STATES = {"queued", "running", "pending"}
_RUNTIME_PENDING = 0
_RUNTIME_LABELS = []


def _now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _now_short():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


def _read_json(path, fallback):
    p = Path(path)
    if not p.exists():
        return fallback
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _atomic(path, data, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        kwargs = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8"}
        with tempfile.NamedTemporaryFile(dir=str(path.parent), prefix=".account-", delete=False, **kwargs) as f:
            name = f.name
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(name, 0o600)
        except OSError:
            pass
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            try:
                os.unlink(name)
            except OSError:
                pass


def _read():
    try:
        data = _read_json(ACCOUNTS_FILE, {"active": "", "accounts": []})
    except (ValueError, OSError) as exc:
        raise ValueError("账号库无法读取，请先修复，不会覆盖现有凭证") from exc
    if not isinstance(data, dict) or not isinstance(data.get("accounts"), list):
        raise ValueError("账号库格式不正确，不会覆盖现有凭证")
    return data


def _save(data):
    data["revision"] = int(data.get("revision") or 0) + 1
    data["updated_at"] = _now()
    _atomic(ACCOUNTS_FILE, json.dumps(data, ensure_ascii=False, indent=2))


def mask_secret(val, head=9, tail=4):
    s = str(val or "").strip()
    if not s:
        return ""
    if len(s) <= head + tail + 1:
        return s[:4] + "…"
    return s[:head] + "…" + s[-tail:]


def normalize_owner(raw):
    """Kaggle API 会规范化掉用户名中的下划线和连字符（lab_kust -> labkust, liaobing-273 -> liaobing273）。"""
    return re.sub(r"[-_]+", "", str(raw or "").strip().lower())


def api_owner(account):
    if not isinstance(account, dict):
        return ""
    for k in ("kernel_slug", "video_kernel_slug"):
        slug = str(account.get(k) or "").strip()
        if "/" in slug:
            owner = slug.split("/", 1)[0].strip()
            if owner:
                return owner
    uname = str(account.get("username") or account.get("id") or "").strip()
    return normalize_owner(uname)


def owner_matches(slug_owner, account):
    target = normalize_owner(slug_owner)
    if not target or not isinstance(account, dict):
        return False
    cands = [account.get("username"), account.get("id")]
    for k in ("kernel_slug", "video_kernel_slug"):
        s = str(account.get(k) or "").strip()
        if "/" in s:
            cands.append(s.split("/", 1)[0])
    return any(normalize_owner(c) == target for c in cands if c)


def default_video_name():
    env_name = str(os.environ.get("VIDEO_STUDIO_KERNEL_NAME") or "").strip().split("/")[-1]
    if env_name:
        return env_name
    try:
        cfg = _read_json(VIDEO_CFG, {}) or {}
        name = str(cfg.get("kernel_slug") or "short-drama-gen").strip().split("/")[-1]
        if name:
            return name
    except (ValueError, OSError):
        pass
    return "short-drama-gen"


def image_kernel_slug(account):
    return str((account or {}).get("kernel_slug") or "").strip()


def video_kernel_slug(account):
    explicit = str((account or {}).get("video_kernel_slug") or "").strip()
    if _SLUG.fullmatch(explicit):
        return explicit
    owner = api_owner(account)
    if owner:
        cand = owner + "/" + default_video_name()
        if _SLUG.fullmatch(cand):
            return cand
    return ""


def has_kernel_collision(account):
    img = image_kernel_slug(account)
    vid = video_kernel_slug(account)
    return bool(img and vid and img.lower() == vid.lower())


def register_busy_probe(fn):
    if fn not in _BUSY_PROBES:
        _BUSY_PROBES.append(fn)


def register_change_listener(fn):
    if fn not in _CHANGE_LISTENERS:
        _CHANGE_LISTENERS.append(fn)


def _notify_change(event="changed", account_id=""):
    for fn in list(_CHANGE_LISTENERS):
        try:
            fn(event, account_id)
        except Exception:  # noqa: BLE001
            pass


def reserve_job(label="Kaggle 任务提交中"):
    """提交/启动之间占住切换锁：新任务创建后不可换账号。"""
    global _RUNTIME_PENDING
    with LOCK:
        _RUNTIME_PENDING += 1
        _RUNTIME_LABELS.append(str(label or "Kaggle 任务提交中"))


def release_job(label=None):
    global _RUNTIME_PENDING
    with LOCK:
        _RUNTIME_PENDING = max(0, _RUNTIME_PENDING - 1)
        if label and label in _RUNTIME_LABELS:
            _RUNTIME_LABELS.remove(label)
        elif _RUNTIME_LABELS:
            _RUNTIME_LABELS.pop()


def busy_jobs():
    """仅返回会占用 Kaggle 账号的活动任务明细（不含本地图文成片、Colab、百炼）。"""
    items = []
    if _RUNTIME_PENDING:
        lbl = _RUNTIME_LABELS[-1] if _RUNTIME_LABELS else "Kaggle 任务提交中"
        items.append({"source": "runtime", "id": "", "status": "pending",
                      "stage": lbl, "account_id": "", "reason": lbl})
    checks = (
        ("8799 生图", LEGACY_JOBS, lambda j: True),
        ("自由生图", STUDIO_JOBS, lambda j: j.get("backend", "kaggle") == "kaggle"),
        ("AI 视频", VIDEO_JOBS, lambda j: j.get("mode") in ("ai", "custom", "pack", "drama")),
    )
    for name, path, predicate in checks:
        try:
            jobs = _read_json(path, [])
            if not isinstance(jobs, list):
                raise ValueError("jobs not list")
            for j in jobs:
                if isinstance(j, dict) and j.get("status") in _ACTIVE_STATES and predicate(j):
                    items.append({
                        "source": name,
                        "id": str(j.get("id") or ""),
                        "status": str(j.get("status") or ""),
                        "stage": str(j.get("stage") or ""),
                        "account_id": str(j.get("account_id") or ""),
                        "kernel_slug": str(j.get("video_slug") or j.get("kernel_slug") or ""),
                        "reason": name + "任务尚未结束",
                    })
        except (ValueError, OSError, TypeError):
            items.append({"source": name, "id": "", "status": "unknown",
                          "stage": "状态文件不可读", "account_id": "",
                          "reason": name + "任务状态无法确认"})
    try:
        h3_jobs = _read_json(H3_JOBS, [])
        if isinstance(h3_jobs, list):
            for j in h3_jobs:
                if isinstance(j, dict) and j.get("state") in _ACTIVE_STATES:
                    items.append({
                        "source": "MiniMax-H3",
                        "id": str(j.get("id") or ""),
                        "status": str(j.get("state") or ""),
                        "stage": str(j.get("stage") or ""),
                        "account_id": str(j.get("account_id") or ""),
                        "kernel_slug": "jupyter-h3",
                        "reason": "MiniMax-H3 视频任务尚未结束",
                    })
    except (ValueError, OSError, TypeError):
        pass
    try:
        nb = _read_json(NATIVE_STATE, {})
        if isinstance(nb, dict) and nb.get("status") in ("running", "pausing", "waiting_session"):
            items.append({
                "source": "Kandinsky 原生短剧",
                "id": str(nb.get("batch_id") or ""),
                "status": str(nb.get("status") or ""),
                "stage": str(nb.get("stage") or ""),
                "account_id": "",
                "kernel_slug": "jupyter-native",
                "reason": "Kandinsky 原生短剧任务尚未结束",
            })
    except (ValueError, OSError, TypeError):
        pass
    for probe in list(_BUSY_PROBES):
        try:
            for r in (probe() or []):
                if r:
                    items.append({"source": "worker", "id": "", "status": "running",
                                  "stage": str(r), "account_id": "", "reason": str(r)})
        except Exception:  # noqa: BLE001
            items.append({"source": "worker", "id": "", "status": "unknown",
                          "stage": "状态探测异常", "account_id": "",
                          "reason": "批量任务状态无法确认"})
    return items


def busy_reasons():
    return list(dict.fromkeys(x["reason"] for x in busy_jobs() if x.get("reason")))


def _check_drift(account):
    """检查磁盘凭证/配置/进程环境变量是否与 active 账号一致（只读，不写磁盘）。"""
    if account is None:
        tok_exists = TOKEN_FILE.exists()
        env_tok = bool(os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY"))
        if tok_exists or env_tok:
            return False, "当前未激活账号，但本机仍残留凭证"
        return True, ""
    token = str(account.get("token") or "").strip()
    key = str(account.get("key") or "").strip()
    owner = api_owner(account)
    img_slug = image_kernel_slug(account)
    issues = []
    try:
        if token:
            disk_tok = TOKEN_FILE.read_text(encoding="utf-8").strip() if TOKEN_FILE.exists() else ""
            if disk_tok != token:
                issues.append("access_token 不一致")
            if os.environ.get("KAGGLE_API_TOKEN") != token or os.environ.get("KAGGLE_KEY"):
                issues.append("环境变量未同步")
        elif key:
            if TOKEN_FILE.exists():
                issues.append("残留旧 access_token")
            disk_json = _read_json(JSON_FILE, {}) if JSON_FILE.exists() else {}
            if disk_json.get("key") != key:
                issues.append("kaggle.json Key 不一致")
            if os.environ.get("KAGGLE_KEY") != key or os.environ.get("KAGGLE_API_TOKEN"):
                issues.append("环境变量未同步")
        if owner and (os.environ.get("KAGGLE_USERNAME") or "") != owner:
            issues.append("KAGGLE_USERNAME 未同步")
        disk_json = _read_json(JSON_FILE, {}) if JSON_FILE.exists() else {}
        if owner and (disk_json.get("username") or "") != owner:
            issues.append("kaggle.json 用户名不一致")
        for p in (SKILL_CFG, LEGACY_CFG, STUDIO_CFG):
            if p.exists():
                cfg = _read_json(p, {})
                if isinstance(cfg, dict) and str(cfg.get("kernel_slug") or "") != img_slug:
                    issues.append(p.name + " Kernel 未同步")
                    break
    except (OSError, ValueError):
        issues.append("凭证或配置无法读取")
    return (len(issues) == 0), ("、".join(issues))


def _summary(account, active):
    tok = str(account.get("token") or "").strip()
    key = str(account.get("key") or "").strip()
    owner = api_owner(account)
    img_slug = image_kernel_slug(account)
    vid_slug = video_kernel_slug(account)
    collision = has_kernel_collision(account)
    has_web = bool(account.get("video_notebook_url") or account.get("notebook_url"))
    return {
        "id": str(account.get("id") or ""),
        "username": str(account.get("username") or ""),
        "api_owner": owner,
        "label": str(account.get("label") or account.get("username") or ""),
        "kernel_slug": img_slug,
        "video_kernel_slug": str(account.get("video_kernel_slug") or ""),
        "video_kernel_resolved": vid_slug,
        "kernel_collision": collision,
        "has_token": bool(tok),
        "has_key": bool(key),
        "has_web_session": has_web,
        "auth_type": "token" if tok else ("key" if key else ("web" if has_web else "none")),
        "token_mask": mask_secret(tok, 9, 4),
        "key_mask": mask_secret(key, 4, 4),
        "quota_remaining_min": account.get("quota_remaining_min"),
        "quota_remaining_label": account.get("quota_remaining_label") or "",
        "quota_exhausted_at": account.get("quota_exhausted_at") or "",
        "last_session_id": account.get("last_session_id") or "",
        "last_session_at": account.get("last_session_at") or "",
        "created": account.get("created") or "",
        "updated_at": account.get("updated_at") or "",
        "last_used_at": account.get("last_used_at") or "",
        "last_verified_at": account.get("last_verified_at") or "",
        "last_verify_ok": account.get("last_verify_ok"),
        "last_verify_msg": str(account.get("last_verify_msg") or ""),
        "last_verify_kernel_msg": str(account.get("last_verify_kernel_msg") or ""),
        "active": account.get("id") == active,
    }


def view():
    with LOCK:
        data = _read()
        ids = {a.get("id") for a in data["accounts"] if isinstance(a, dict)}
        raw_active = data.get("active") if data.get("active") in ids else ""
        accounts = [_summary(a, raw_active) for a in data["accounts"] if isinstance(a, dict)]
        active_raw = next((a for a in data["accounts"] if isinstance(a, dict) and a.get("id") == raw_active), None)
        active_sum = next((a for a in accounts if a["active"]), None)
        jobs = busy_jobs()
        reasons = list(dict.fromkeys(x["reason"] for x in jobs if x.get("reason")))
        synced, drift_note = _check_drift(active_raw)
        return {
            "ok": True,
            "active": raw_active,
            "active_account": active_sum,
            "accounts": accounts,
            "busy": bool(reasons),
            "busy_reasons": reasons,
            "busy_jobs": jobs,
            "cred_synced": synced,
            "drift_note": drift_note,
            "revision": int(data.get("revision") or 0),
            "updated_at": data.get("updated_at") or "",
            "cred_dir": str(CRED_DIR),
            "store": str(ACCOUNTS_FILE),
            "port": int(os.environ.get("VIDEO_STUDIO_PORT") or 8801),
        }


def active_account():
    with LOCK:
        data = _read()
        aid = data.get("active") or ""
        return next((dict(a) for a in data["accounts"] if isinstance(a, dict) and a.get("id") == aid), None)


def _validate_creds_input(token, key, require_one=True):
    if require_one and not token and not key:
        return "需填写 API Token 或旧版 API Key"
    if token and not token.startswith("KGAT_"):
        return "新版 API Token 应以 KGAT_ 开头；旧版 32 位 Key 请填到「旧版 API Key」栏"
    return ""


def _validate_slugs(username, slug, video_slug):
    if slug and not _SLUG.fullmatch(slug):
        return "生图 Kernel 格式应为 用户名/kernel名（仅字母数字、下划线、连字符）"
    if video_slug and not _SLUG.fullmatch(video_slug):
        return "视频 Kernel 格式应为 用户名/kernel名（仅字母数字、下划线、连字符）"
    temp = {"username": username, "id": username}
    for label, s in (("生图 Kernel", slug), ("视频 Kernel", video_slug)):
        if s and not owner_matches(s.split("/", 1)[0], temp):
            return "%s 的 owner (%s) 与用户名 (%s) 不一致" % (label, s.split("/", 1)[0], username)
    return ""


def _hydrate_env(account):
    owner = api_owner(account)
    token = str(account.get("token") or "").strip()
    key = str(account.get("key") or "").strip()
    if owner:
        os.environ["KAGGLE_USERNAME"] = owner
    else:
        os.environ.pop("KAGGLE_USERNAME", None)
    if token:
        os.environ["KAGGLE_API_TOKEN"] = token
        os.environ.pop("KAGGLE_KEY", None)
    elif key:
        os.environ.pop("KAGGLE_API_TOKEN", None)
        os.environ["KAGGLE_KEY"] = key
    else:
        os.environ.pop("KAGGLE_API_TOKEN", None)
        os.environ.pop("KAGGLE_KEY", None)


def _materialize(account):
    """将当前账号凭证原子同步到 Kaggle 客户端与本进程环境变量；失败时还原旧文件。"""
    files = [TOKEN_FILE, JSON_FILE, SKILL_CFG, LEGACY_CFG, STUDIO_CFG, VIDEO_CFG]
    try:
        originals = {p: p.read_bytes() if p.exists() else None for p in files}
        configs = {p: _read_json(p, {}) for p in (SKILL_CFG, LEGACY_CFG, STUDIO_CFG)}
        vcfg = _read_json(VIDEO_CFG, {})
        if any(not isinstance(v, dict) for v in configs.values()) or not isinstance(vcfg, dict):
            raise ValueError("配置格式不正确，不会切换账号")
    except (OSError, ValueError) as exc:
        raise RuntimeError("无法读取原凭证或配置文件；未切换账号") from exc

    token = str(account.get("token") or "").strip()
    key = str(account.get("key") or "").strip()
    img_slug = image_kernel_slug(account)
    owner = api_owner(account)
    try:
        if owner or key:
            _atomic(JSON_FILE, json.dumps({"username": owner, "key": "" if token else key},
                                          ensure_ascii=False, indent=2))
        elif JSON_FILE.exists():
            JSON_FILE.unlink()
        if token:
            _atomic(TOKEN_FILE, token)
        elif TOKEN_FILE.exists():
            TOKEN_FILE.unlink()
        for p, cfg in configs.items():
            cfg["kernel_slug"] = img_slug
            _atomic(p, json.dumps(cfg, ensure_ascii=False, indent=2))
        if VIDEO_CFG.exists() or owner:
            vcfg["owner"] = owner
            _atomic(VIDEO_CFG, json.dumps(vcfg, ensure_ascii=False, indent=2))
    except Exception as exc:  # noqa: BLE001
        restored = True
        for p, content in originals.items():
            try:
                if content is None:
                    p.unlink(missing_ok=True)
                else:
                    _atomic(p, content, binary=True)
            except OSError:
                restored = False
        raise RuntimeError("同步账号凭证失败；" + ("原凭证已还原" if restored else "部分文件还原失败，请人工核对")) from exc

    _hydrate_env(account)


def _clear_materialized():
    """退出当前账号：清空磁盘活跃凭证与环境变量（账号库内记录保留）。"""
    try:
        if TOKEN_FILE.exists():
            TOKEN_FILE.unlink()
        if JSON_FILE.exists():
            JSON_FILE.unlink()
        for p in (SKILL_CFG, LEGACY_CFG, STUDIO_CFG):
            if p.exists():
                cfg = _read_json(p, {})
                if isinstance(cfg, dict):
                    cfg["kernel_slug"] = ""
                    _atomic(p, json.dumps(cfg, ensure_ascii=False, indent=2))
        if VIDEO_CFG.exists():
            vcfg = _read_json(VIDEO_CFG, {})
            if isinstance(vcfg, dict):
                vcfg["owner"] = ""
                _atomic(VIDEO_CFG, json.dumps(vcfg, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        raise RuntimeError("清空本机活跃凭证失败") from exc
    for k in ("KAGGLE_USERNAME", "KAGGLE_API_TOKEN", "KAGGLE_KEY"):
        os.environ.pop(k, None)


def add(payload):
    if not isinstance(payload, dict):
        return {"ok": False, "err": "无效账号参数"}
    username = str(payload.get("username") or "").strip()
    label = str(payload.get("label") or username).strip()[:60]
    token = str(payload.get("token") or "").strip()
    key = str(payload.get("key") or "").strip()
    slug = str(payload.get("kernel_slug") or "").strip()
    video_slug = str(payload.get("video_kernel_slug") or "").strip()
    activate = bool(payload.get("activate"))

    if not _USERNAME.fullmatch(username):
        return {"ok": False, "err": "用户名格式不正确（仅字母数字、下划线、连字符）"}
    cerr = _validate_creds_input(token, key, require_one=True)
    if cerr:
        return {"ok": False, "err": cerr}
    serr = _validate_slugs(username, slug, video_slug)
    if serr:
        return {"ok": False, "err": serr}

    with LOCK:
        data = _read()
        if any(isinstance(a, dict) and (a.get("id") == username or normalize_owner(a.get("id")) == normalize_owner(username))
               for a in data["accounts"]):
            return {"ok": False, "err": "该账号已存在（请点击「编辑」更新凭证或 Kernel）"}
        entry = {
            "id": username,
            "username": username,
            "label": label or username,
            "token": token,
            "key": key,
            "kernel_slug": slug,
            "video_kernel_slug": video_slug,
            "created": _now_short(),
            "updated_at": _now(),
        }
        data["accounts"].append(entry)
        _save(data)
        count = len(data["accounts"])

    if activate:
        sw = switch(username)
        if sw.get("ok"):
            return {"ok": True, "id": username, "count": count, "activated": True,
                    "warning": sw.get("warning", ""), "msg": "已添加并切换为当前账号 @" + username}
        return {"ok": True, "id": username, "count": count, "activated": False,
                "msg": "账号已保存（但未自动激活：" + str(sw.get("err") or "") + "）"}

    warn = "；未填生图 Kernel（视频工坊可直接使用，生图前请点击编辑补充）" if not slug else ""
    return {"ok": True, "id": username, "count": count,
            "msg": "账号已保存（生图与视频共用），点击「切换使用」后所有新任务都会使用此账号" + warn}


def update(payload):
    if not isinstance(payload, dict):
        return {"ok": False, "err": "无效参数"}
    account_id = str(payload.get("id") or "").strip()
    if not account_id:
        return {"ok": False, "err": "缺少账号 id"}

    with LOCK:
        data = _read()
        entry = next((a for a in data["accounts"] if isinstance(a, dict) and a.get("id") == account_id), None)
        if entry is None:
            return {"ok": False, "err": "账号不存在"}
        is_active = data.get("active") == account_id

        new_label = str(payload.get("label")).strip()[:60] if "label" in payload and payload.get("label") is not None else entry.get("label", "")
        new_user = str(payload.get("username")).strip() if payload.get("username") else str(entry.get("username") or account_id)
        if not _USERNAME.fullmatch(new_user):
            return {"ok": False, "err": "用户名格式不正确"}

        new_token = str(entry.get("token") or "").strip()
        if payload.get("clear_token"):
            new_token = ""
        elif str(payload.get("token") or "").strip():
            new_token = str(payload.get("token")).strip()

        new_key = str(entry.get("key") or "").strip()
        if payload.get("clear_key"):
            new_key = ""
        elif str(payload.get("key") or "").strip():
            new_key = str(payload.get("key")).strip()

        cerr = _validate_creds_input(new_token, new_key, require_one=True)
        if cerr and (payload.get("token") or payload.get("key") or payload.get("clear_token") or payload.get("clear_key")):
            return {"ok": False, "err": cerr}

        new_slug = str(payload.get("kernel_slug") or "").strip() if "kernel_slug" in payload else str(entry.get("kernel_slug") or "").strip()
        new_vslug = str(payload.get("video_kernel_slug") or "").strip() if "video_kernel_slug" in payload else str(entry.get("video_kernel_slug") or "").strip()
        serr = _validate_slugs(new_user, new_slug, new_vslug)
        if serr:
            return {"ok": False, "err": serr}

        cred_changed = (
            new_user != str(entry.get("username") or "")
            or new_token != str(entry.get("token") or "")
            or new_key != str(entry.get("key") or "")
            or new_slug != str(entry.get("kernel_slug") or "")
            or new_vslug != str(entry.get("video_kernel_slug") or "")
        )
        if is_active and cred_changed:
            busy = busy_reasons()
            if busy:
                return {"ok": False, "err": "当前账号有任务运行中，暂不能修改凭证或 Kernel：" + "、".join(busy)}

        prev = dict(entry)
        entry["label"] = new_label or new_user
        entry["username"] = new_user
        entry["token"] = new_token
        entry["key"] = new_key
        entry["kernel_slug"] = new_slug
        entry["video_kernel_slug"] = new_vslug
        entry["updated_at"] = _now()
        if new_token != prev.get("token") or new_key != prev.get("key"):
            entry.pop("last_verified_at", None)
            entry.pop("last_verify_ok", None)
            entry.pop("last_verify_msg", None)
            entry.pop("last_verify_kernel_msg", None)

        try:
            if is_active and cred_changed:
                _materialize(entry)
            _save(data)
        except (ValueError, RuntimeError, OSError) as exc:
            entry.clear()
            entry.update(prev)
            return {"ok": False, "err": str(exc)[:200]}

    if is_active and cred_changed:
        _notify_change("updated", account_id)

    warn = ""
    if has_kernel_collision(entry):
        warn = "注意：生图 Kernel 与视频 Kernel 同名，建议分开配置以避免互相覆盖"
    return {"ok": True, "id": account_id, "warning": warn,
            "msg": "已更新账号 @" + new_user + ("（并同步为当前凭证）" if (is_active and cred_changed) else "")}


def remove(account_id):
    with LOCK:
        data = _read()
        if data.get("active") == account_id:
            return {"ok": False, "err": "当前正在使用的账号不能删除，请先切换或退出登录"}
        busy = busy_reasons()
        if busy:
            return {"ok": False, "err": "有任务运行中，暂不能删除账号：" + "、".join(busy)}
        before = len(data["accounts"])
        data["accounts"] = [a for a in data["accounts"] if a.get("id") != account_id]
        if len(data["accounts"]) == before:
            return {"ok": False, "err": "账号不存在"}
        _save(data)
        return {"ok": True, "msg": "账号已删除"}


def switch(account_id):
    with LOCK:
        data = _read()
        account = next((a for a in data["accounts"] if isinstance(a, dict) and a.get("id") == account_id), None)
        if account is None:
            return {"ok": False, "err": "账号不存在"}
        token = str(account.get("token") or "").strip()
        key = str(account.get("key") or "").strip()
        if not token and not key:
            # 网页直连账号（仅有 Edge profile / Notebook URL，无 API Token）
            if account.get("video_notebook_url") or account.get("notebook_url"):
                return switch_web(account_id)
            return {"ok": False, "err": "该账号缺少 API Token、旧版 Key 或 Notebook 地址，请先点击「编辑」补充"}

        same = data.get("active") == account_id
        synced, drift = _check_drift(account) if same else (False, "")
        if same and synced:
            return {"ok": True, "active": account_id, "msg": "该账号已经是当前账号且凭证已同步",
                    "warning": _kernel_warning(account)}

        busy = busy_reasons()
        if busy:
            return {"ok": False, "err": "有任务运行中，请等待结束再切换：" + "、".join(busy)}
        try:
            _materialize(account)
            account["last_used_at"] = _now()
            data["active"] = account_id
            _save(data)
        except (ValueError, RuntimeError, OSError) as exc:
            return {"ok": False, "err": str(exc)[:200]}

    _notify_change("switch", account_id)
    msg = ("已重新同步当前账号 @" if same else "已切换为当前账号 @") + str(account.get("username") or account_id)
    if same and drift:
        msg += "（修复：" + drift + "）"
    return {"ok": True, "active": account_id, "msg": msg, "warning": _kernel_warning(account)}


def logout():
    with LOCK:
        data = _read()
        busy = busy_reasons()
        if busy:
            return {"ok": False, "err": "有任务运行中，不能退出当前账号：" + "、".join(busy)}
        prev = data.get("active") or ""
        try:
            _clear_materialized()
            data["active"] = ""
            _save(data)
        except (RuntimeError, OSError) as exc:
            return {"ok": False, "err": str(exc)[:200]}
    _notify_change("logout", prev)
    return {"ok": True, "active": "", "msg": "已退出当前账号并清理本机活跃凭证（账号仍保存在列表中）"}


def sync_active(force=False):
    """启动或手动触发：将 active 账号重新物化到 ~/.kaggle、config 与 os.environ。"""
    with LOCK:
        data = _read()
        ids = {a.get("id") for a in data["accounts"] if isinstance(a, dict)}
        aid = data.get("active") or ""
        if not aid or aid not in ids:
            if aid:
                data["active"] = ""
                _save(data)
            return {"ok": True, "active": "", "msg": "当前未激活账号"}
        account = next(a for a in data["accounts"] if isinstance(a, dict) and a.get("id") == aid)
        synced, drift = _check_drift(account)
        if synced and not force:
            return {"ok": True, "active": aid, "msg": "当前账号凭证已同步"}
        if not force and busy_reasons():
            # 启动场景下仅当磁盘凭证与 active 完全一致（仅进程环境变量未载入）时补齐 env
            drift_parts = {x for x in drift.split("、") if x}
            if drift_parts and drift_parts <= {"环境变量未同步", "KAGGLE_USERNAME 未同步"}:
                _hydrate_env(account)
                return {"ok": True, "active": aid, "msg": "检测到运行中任务，已保留磁盘凭证并补齐进程环境"}
            return {"ok": False, "err": "有任务运行中，暂不改写凭证（发现差异：" + drift + "）"}
        if force and busy_reasons():
            return {"ok": False, "err": "有任务运行中，暂不能强制同步凭证"}
        try:
            _materialize(account)
        except (ValueError, RuntimeError, OSError) as exc:
            return {"ok": False, "err": str(exc)[:200]}
    _notify_change("sync", aid)
    return {"ok": True, "active": aid, "msg": "已同步 @" + str(account.get("username") or aid) + " 的凭证与配置"}


def _kernel_warning(account):
    parts = []
    if not image_kernel_slug(account):
        parts.append("未配置生图 Kernel（视频工坊可直接使用，生图前请在「编辑」中填写）")
    elif has_kernel_collision(account):
        parts.append("生图 Kernel 与视频 Kernel 同名，建议分开配置防止互相覆盖")
    return "；".join(parts)


def switch_web(account_id):
    """切换到仅网页直连（Jupyter Proxy）的账号：清空旧 API 活跃凭证防止误撞其他账号，并更新 active。"""
    with LOCK:
        data = _read()
        account = next((a for a in data["accounts"] if isinstance(a, dict) and a.get("id") == account_id), None)
        if account is None:
            return {"ok": False, "err": "账号不存在"}
        busy = busy_reasons()
        if busy:
            return {"ok": False, "err": "有任务运行中，请等待结束再切换：" + "、".join(busy)}
        try:
            _clear_materialized()
            account["last_used_at"] = _now()
            data["active"] = account_id
            _save(data)
        except (ValueError, RuntimeError, OSError) as exc:
            return {"ok": False, "err": str(exc)[:200]}
    _notify_change("switch", account_id)
    return {"ok": True, "active": account_id, "auth_type": "web",
            "msg": "已切换为网页直连账号 @" + str(account.get("username") or account_id) + "（仅 Jupyter 通道可用，已清理旧 API 凭证避免串号）",
            "warning": "该账号未配置 API Token/Key，请使用 Jupyter 直连通道"}


def update_account_meta(account_id, patch, remove_keys=()):
    """线程安全地更新账号运行时元数据（额度、session_id、cookie 校验时间等），供 oneclick/watchdog 调用。"""
    if not account_id:
        return False
    with LOCK:
        try:
            data = _read()
            entry = next((a for a in data["accounts"] if isinstance(a, dict) and a.get("id") == account_id), None)
            if entry is None:
                return False
            for k, v in (patch or {}).items():
                entry[k] = v
            for rk in (remove_keys or ()):
                entry.pop(rk, None)
            _save(data)
            return True
        except (ValueError, OSError):
            return False


def ensure_active(purpose="image", require_api=True):
    """任务提交前强制校验并锁定当前 active 账号；Jupyter 直连可传 require_api=False 兼容纯网页账号。"""
    with LOCK:
        account = active_account()
        if account is None:
            raise ValueError("请先在 Kaggle 账号管理中切换激活一个账号")
        has_api = bool(str(account.get("token") or "").strip() or str(account.get("key") or "").strip())
        if require_api and not has_api:
            raise ValueError("当前账号缺少 API Token 或旧版 Key（若使用纯网页账号请开启 Jupyter 直连通道）")
        owner = api_owner(account)
        img_slug = image_kernel_slug(account)
        vid_slug = video_kernel_slug(account)
        if purpose == "image":
            if not _SLUG.fullmatch(img_slug):
                raise ValueError("请先给当前账号配置生图 Kernel（格式：用户名/kernel名）")
        elif purpose == "video" and require_api:
            if not _SLUG.fullmatch(vid_slug):
                raise ValueError("无法确定当前账号的视频 Kernel，请在编辑中配置")
        if has_api:
            synced, _ = _check_drift(account)
            if not synced:
                _materialize(account)
        # 记录最近使用时间
        data = _read()
        entry = next((a for a in data["accounts"] if isinstance(a, dict) and a.get("id") == account["id"]), None)
        if entry is not None:
            entry["last_used_at"] = _now()
            _save(data)
        out = dict(account)
        out["api_owner"] = owner
        out["kernel_slug"] = img_slug
        out["video_kernel_resolved"] = vid_slug
        return out


def set_active_kernel(slug, kind="image"):
    """通过统一更新逻辑修改当前账号的生图或视频 Kernel。"""
    with LOCK:
        account = active_account()
        if account is None:
            return {"ok": False, "err": "请先激活一个 Kaggle 账号"}
        field = "video_kernel_slug" if kind == "video" else "kernel_slug"
        return update({"id": account["id"], field: str(slug or "").strip()})


def _probe_kernel(opener, headers, slug):
    if not slug or not _SLUG.fullmatch(slug):
        return ""
    owner, name = slug.split("/", 1)
    q = urllib.parse.urlencode({"userName": owner, "kernelSlug": name})
    req = urllib.request.Request("https://www.kaggle.com/api/v1/kernels/status?" + q, headers=headers)
    try:
        with opener.open(req, timeout=15) as r:
            body = json.loads(r.read().decode("utf-8", "replace") or "{}")
            st = str(body.get("status") or "ok").split(".")[-1].lower()
            return "%s: %s" % (slug, st)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return "%s: 不存在(404，首次推送会自动创建)" % slug
        if exc.code == 403:
            return "%s: 无权限(403)" % slug
        return "%s: HTTP %d" % (slug, exc.code)
    except Exception:  # noqa: BLE001
        return "%s: 探测超时" % slug


def verify(account_id):
    """用指定账号验证 Kaggle API（不切换当前账号），并持久化最近验证结果。"""
    with LOCK:
        data = _read()
        account = next((a for a in data["accounts"] if isinstance(a, dict) and a.get("id") == account_id), None)
        if account is None:
            return {"ok": False, "err": "账号不存在"}
        token = str(account.get("token") or "").strip()
        key = str(account.get("key") or "").strip()
        owner = api_owner(account) or str(account.get("username") or "").strip()
        img_slug = image_kernel_slug(account)
        vid_slug = video_kernel_slug(account)

    if not token and not key:
        return {"ok": False, "err": "账号缺少凭证"}

    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    else:
        headers["Authorization"] = "Basic " + base64.b64encode((owner + ":" + key).encode("utf-8")).decode("ascii")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request("https://www.kaggle.com/api/v1/kernels/list?search=__probe__&pageSize=1",
                                 headers=headers)
    ok, msg, kmsg = False, "", ""
    try:
        with opener.open(req, timeout=20) as response:
            ok = response.status == 200
            msg = ("凭证有效（HTTP %d）" % response.status) if ok else ("验证未通过（HTTP %d）" % response.status)
    except urllib.error.HTTPError as exc:
        msg = "验证未通过（HTTP %d%s）" % (exc.code, "：Token/Key 无效或已过期" if exc.code in (401, 403) else "")
    except Exception:  # noqa: BLE001
        msg = "验证网络不可用，请稍后重试"

    if ok:
        parts = []
        if img_slug:
            parts.append(_probe_kernel(opener, headers, img_slug))
        if vid_slug and vid_slug.lower() != img_slug.lower():
            parts.append(_probe_kernel(opener, headers, vid_slug))
        kmsg = " | ".join(p for p in parts if p)

    now = _now()
    with LOCK:
        try:
            data = _read()
            entry = next((a for a in data["accounts"] if isinstance(a, dict) and a.get("id") == account_id), None)
            if entry is not None:
                entry["last_verified_at"] = now
                entry["last_verify_ok"] = ok
                entry["last_verify_msg"] = msg
                entry["last_verify_kernel_msg"] = kmsg
                _save(data)
        except (ValueError, OSError):
            pass

    if ok:
        return {"ok": True, "msg": msg, "kernel_msg": kmsg, "verified_at": now}
    return {"ok": False, "err": msg, "verified_at": now}


def _candidate_cred_paths():
    dirs = [CRED_DIR]
    for env in ("USERPROFILE", "HOME"):
        base = os.environ.get(env)
        if base:
            dirs.append(Path(base) / "Downloads")
            dirs.append(Path(base) / "Desktop")
    dirs.append(HOME / "Downloads")
    dirs.append(HOME / "Desktop")
    one = os.environ.get("OneDrive")
    if one:
        dirs.append(Path(one) / "Desktop")
    seen = set()
    files = []
    for d in dirs:
        try:
            d = d.resolve()
        except OSError:
            continue
        if d in seen or not d.is_dir():
            continue
        seen.add(d)
        try:
            for p in d.iterdir():
                if not p.is_file():
                    continue
                low = p.name.lower()
                if (low == "access_token" and d == CRED_DIR.resolve()) or ("kaggle" in low and low.endswith(".json")):
                    files.append(p)
        except OSError:
            continue
    files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    return files


def detect_local_creds():
    """扫描常见本机位置，只返回脱敏元数据，不向前端下发任何明文密钥。"""
    items = []
    seen = set()
    for p in _candidate_cred_paths():
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        try:
            mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))
            if p.name.lower() == "access_token":
                tok = p.read_text(encoding="utf-8", errors="replace").strip()
                if not tok.startswith("KGAT_"):
                    continue
                items.append({"path": rp, "name": p.name, "username": "", "has_token": True, "has_key": False,
                              "token_mask": mask_secret(tok, 9, 4), "key_mask": "", "mtime": mtime})
            else:
                d = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if not isinstance(d, dict) or not (d.get("username") and d.get("key")):
                    continue
                items.append({"path": rp, "name": p.name, "username": str(d["username"]).strip(),
                              "has_token": False, "has_key": True, "token_mask": "",
                              "key_mask": mask_secret(d["key"], 4, 4), "mtime": mtime})
        except Exception:  # noqa: BLE001
            continue
    return {"ok": True, "candidates": items}


def import_credentials(payload):
    """从受控本机文件或粘贴文本（kaggle.json / KGAT_ token）导入账号。"""
    if not isinstance(payload, dict):
        return {"ok": False, "err": "无效导入参数"}
    label = str(payload.get("label") or "").strip()[:60]
    slug = str(payload.get("kernel_slug") or "").strip()
    video_slug = str(payload.get("video_kernel_slug") or "").strip()
    activate = bool(payload.get("activate"))
    overwrite = bool(payload.get("overwrite"))
    username = str(payload.get("username") or "").strip()
    token = ""
    key = ""

    src_path = str(payload.get("path") or "").strip()
    raw_text = str(payload.get("raw_text") or "").strip()

    if src_path:
        allowed = {str(p.resolve()) for p in _candidate_cred_paths()}
        try:
            resolved = str(Path(src_path).resolve())
        except OSError:
            return {"ok": False, "err": "文件路径无效"}
        if resolved not in allowed:
            return {"ok": False, "err": "仅允许从扫描到的本机凭证位置导入"}
        try:
            raw = Path(resolved).read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return {"ok": False, "err": "无法读取所选凭证文件"}
        if Path(resolved).name.lower() == "access_token":
            token = raw
        else:
            raw_text = raw

    if raw_text and not token and not key:
        if raw_text.startswith("{"):
            try:
                d = json.loads(raw_text)
            except ValueError:
                return {"ok": False, "err": "JSON 格式不正确，请粘贴完整的 kaggle.json 内容"}
            if not isinstance(d, dict):
                return {"ok": False, "err": "JSON 内容必须是对象"}
            if d.get("username") and not username:
                username = str(d["username"]).strip()
            if d.get("token"):
                token = str(d["token"]).strip()
            if d.get("key"):
                key = str(d["key"]).strip()
        elif raw_text.startswith("KGAT_"):
            token = raw_text
        else:
            return {"ok": False, "err": "无法识别的凭证格式：请粘贴 kaggle.json 或以 KGAT_ 开头的 API Token"}

    if not username:
        return {"ok": False, "err": "请填写 Kaggle 用户名"}
    if not token and not key:
        return {"ok": False, "err": "未提取到有效 API Token 或 Key"}

    with LOCK:
        data = _read()
        existing = next((a for a in data["accounts"] if isinstance(a, dict) and
                         (a.get("id") == username or normalize_owner(a.get("id")) == normalize_owner(username))), None)
    if existing and overwrite:
        upd = {"id": existing["id"], "label": label or existing.get("label") or username,
               "username": username}
        if token:
            upd["token"] = token
        if key:
            upd["key"] = key
        if slug:
            upd["kernel_slug"] = slug
        if video_slug:
            upd["video_kernel_slug"] = video_slug
        res = update(upd)
        if res.get("ok") and activate:
            sw = switch(existing["id"])
            res["activated"] = bool(sw.get("ok"))
            if sw.get("ok"):
                res["msg"] = "已更新并切换为当前账号 @" + username
        return res
    return add({"username": username, "label": label or username, "token": token, "key": key,
                "kernel_slug": slug, "video_kernel_slug": video_slug, "activate": activate})


def upsert_login_account(username, label="", token="", email="", password="", video_kernel_slug=""):
    """供账号密码自动登录导入器调用：线程安全地录入/更新账号并保存保活登录字段，不改变当前激活账号。"""
    username = str(username or "").strip()
    if not _USERNAME.fullmatch(username):
        return {"ok": False, "err": "识别到的用户名格式无效：" + username[:32]}
    with LOCK:
        data = _read()
        existing = next((a for a in data["accounts"] if isinstance(a, dict) and
                         (a.get("id") == username or normalize_owner(a.get("id")) == normalize_owner(username))), None)
        now_s = _now()
        if existing is not None:
            if label:
                existing["label"] = str(label).strip()[:60]
            if token:
                existing["token"] = str(token).strip()
            if email:
                existing["login_email"] = str(email).strip()
            if password:
                existing["login_password"] = str(password)
            if video_kernel_slug and not existing.get("video_kernel_slug"):
                existing["video_kernel_slug"] = str(video_kernel_slug).strip()
            existing["web_profile_bound"] = True
            existing["web_profile_bound_at"] = now_s
            existing["login_updated_at"] = now_s
            existing["updated_at"] = now_s
            aid = existing["id"]
        else:
            entry = {
                "id": username,
                "username": username,
                "label": str(label or username).strip()[:60],
                "token": str(token or "").strip(),
                "key": "",
                "kernel_slug": "",
                "video_kernel_slug": str(video_kernel_slug or (username + "/" + default_video_name())).strip(),
                "login_email": str(email or "").strip(),
                "login_password": str(password or ""),
                "web_profile_bound": True,
                "web_profile_bound_at": now_s,
                "login_updated_at": now_s,
                "created": _now_short(),
                "updated_at": now_s,
            }
            data["accounts"].append(entry)
            aid = username
        _save(data)
    return {"ok": True, "id": aid}
