# -*- coding: utf-8 -*-
"""Kaggle 会话后台自动守护：检测当前会话是否可用 → 原地重开 notebook 一次 → 自动切换账号 → 全部失败休眠 1h 再循环。

运行在 8799 服务进程内的守护线程（随 on_service_start / 接口访问自动拉起）：
1. 仅当本地原生任务状态为 running / waiting_session 时工作；用户暂停（paused / pausing）或任务结束时待命，绝不碰会话。
2. 每 CHECK_INTERVAL 秒做一次只读巡检：JE /api/status 在线 + 内核存在 + 远端 status.json 新鲜或监督器进程在跑。
3. 连续 FAIL_THRESHOLD 次异常才判定不可用，避免网络抖动误触发：
   - 第一级：仅对当前账号执行一次一键流水线（打开 notebook → 必要点 Start session → 读 Run → Kaggle Jupyter Server 的 VSCode URL），
     成功后校验任务链是否恢复；校验通过则本次恢复完成；
   - 第二级：原地重开失败/仍不可用（含 GPU 配额不足）→ 用一键流水线自动遍历其余账号（排除本轮已失败的），
     配额耗尽的账号写入 quota_exhausted_at 并降权；成功取得可用会话后回填 URL 并自动 resume 续跑；
   - 第三级：所有账号都失败 → 休眠 SLEEP_SEC（默认 1 小时，落盘 sleep_until，重启 8799 也接着等），到点重新从第一个账号开始。
4. 浏览器流程复用 kaggle_session_oneclick.run_async（其内部用干净环境子进程运行 Playwright，避免 8799 沙箱环境注入导致 rc=5）。
5. 与手动「⚡ 一键开 Notebook 续跑」共用一把运行锁：手动流水线运行期间守护让路并在结束后再巡检。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import jupyter_engine as JE
import kaggle_session_oneclick as SO
import native_batch as NB

STATE_PATH = Path(SO.STATE_DIR) / "watchdog_state.json"

CHECK_INTERVAL = 30      # 健康巡检间隔（秒）
FAIL_THRESHOLD = 2       # 连续异常次数达到该值才触发修复
SLEEP_SEC = 3600         # 所有账号都不可用时的休眠时长（1 小时）
RATE_LIMIT_SLEEP = 600   # Kaggle 限流时等待 10 分钟
INFRA_SLEEP = 300        # 一键流水线自身异常（非账号问题）时等待 5 分钟
VERIFY_TRIES = 3         # 恢复后校验任务链可用性的探测次数
VERIFY_GAP = 10          # 校验间隔（秒）
ONECLICK_TIMEOUT = 540   # 等待一次一键流水线完成的最长时间（秒）

_LOCK = threading.RLock()
_THREAD = None
_THREAD_LOCK = threading.Lock()

_DEFAULTS = {
    "enabled": True,
    "phase": "idle",              # idle | monitoring | repairing | switching | verifying | manual_busy | sleeping | disabled
    "stage": "自动守护已初始化，等待首个巡检周期",
    "last_check_at": "",
    "last_ok_at": "",
    "last_fail_at": "",
    "fail_streak": 0,
    "next_check_ts": 0.0,
    "sleep_until": 0.0,
    "sleep_until_str": "",
    "current_account": "",
    "session_id": "",
    "cycle": {},
    "last_action": "",
    "last_error": "",
    "recovered_count": 0,
    "switched_count": 0,
    "started_at": "",
    "updated_at": "",
    "logs": [],
}


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _safe(msg):
    """脱敏：日志里绝不出现含 JWE Token 的完整代理 URL。"""
    s = str(msg or "")
    s = s.replace("https://kkb-production.jupyter-proxy.kaggle.net/k/", "kkb-proxy:/k/")
    try:
        import re
        s = re.sub(r"/k/(\d+)/[^/\s]+/proxy", r"/k/\1/***/proxy", s)
    except Exception:  # noqa: BLE001
        pass
    return s


def _load():
    try:
        with open(STATE_PATH, encoding="utf-8") as f:
            d = json.load(f)
            if isinstance(d, dict):
                out = dict(_DEFAULTS)
                out.update(d)
                return out
    except Exception:  # noqa: BLE001
        pass
    return dict(_DEFAULTS)


def _save(**kw):
    with _LOCK:
        st = _load()
        st.update(kw)
        st["updated_at"] = _now()
        try:
            os.makedirs(str(STATE_PATH.parent), exist_ok=True)
            tmp = str(STATE_PATH) + ".tmp.%d" % os.getpid()
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(st, f, ensure_ascii=False, indent=2)
            os.replace(tmp, str(STATE_PATH))
        except Exception:  # noqa: BLE001
            pass
        return st


def _log(msg, **kw):
    """写一条守护日志（同时滚入原生面板主日志）。"""
    line = "[%s] [自动守护] %s" % (time.strftime("%H:%M:%S"), _safe(msg)[:260])
    with _LOCK:
        st = _load()
        logs = list(st.get("logs") or [])
        logs.append(line)
        logs = logs[-60:]
        st.update(kw)
        st["logs"] = logs
        st["updated_at"] = _now()
        try:
            os.makedirs(str(STATE_PATH.parent), exist_ok=True)
            tmp = str(STATE_PATH) + ".tmp.%d" % os.getpid()
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(st, f, ensure_ascii=False, indent=2)
            os.replace(tmp, str(STATE_PATH))
        except Exception:  # noqa: BLE001
            pass
    try:
        NB._plog("[自动守护] " + _safe(msg)[:220])
    except Exception:  # noqa: BLE001
        pass
    try:
        print(line, flush=True)
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ 健康探测

def _sid():
    try:
        import re
        m = re.search(r"/k/(\d+)/[^/\s]+/proxy", JE.get_url() or "")
        return m.group(1) if m else ""
    except Exception:  # noqa: BLE001
        return ""


def _ts_local(s):
    try:
        return time.mktime(time.strptime(str(s)[:19], "%Y-%m-%d %H:%M:%S"))
    except Exception:  # noqa: BLE001
        return 0.0


def _sup_alive():
    try:
        alive, _ = NB._native_sup_running()
        return bool(alive)
    except Exception:  # noqa: BLE001
        return False


def _probe():
    """只读巡检当前会话与远端任务链是否可用；绝不修改远端或本地配置。"""
    try:
        j = JE.status(timeout=10)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "code": "status_error", "detail": str(e)[:120]}
    if not j.get("configured"):
        return {"ok": False, "code": "unconfigured", "detail": "尚未配置 Jupyter URL"}
    if not j.get("online"):
        return {"ok": False, "code": "offline", "detail": str(j.get("err") or "会话离线/URL 已过期")[:120]}
    if int(j.get("kernels") or 0) <= 0:
        return {"ok": False, "code": "no_kernel", "detail": "会话在线但内核不存在", "session_id": _sid()}

    sid = _sid()
    rstatus = None
    try:
        txt = JE.read_text(NB.REMOTE_BASE + "/status.json", timeout=12)
        if txt and txt.strip().startswith("{"):
            rstatus = json.loads(txt)
    except Exception:  # noqa: BLE001
        rstatus = None
    now = time.time()

    if isinstance(rstatus, dict):
        state = str(rstatus.get("state") or "")
        phase = str(rstatus.get("phase") or "")
        try:
            age = max(0.0, now - float(rstatus.get("updated_at") or 0))
        except Exception:  # noqa: BLE001
            age = 1e9
        if state == "completed" or (state == "paused" and phase in ("paused", "completed", "error")):
            return {"ok": True, "idle": True, "code": "finished",
                    "detail": "远端任务已%s" % ("完成" if state == "completed" else "暂停"),
                    "session_id": sid}
        if state == "running" and age <= 120:
            return {"ok": True, "idle": False, "code": "running",
                    "detail": "远端监督器运行中（%s，已落盘 %d 镜）" % (phase or "running", int(rstatus.get("done_shots") or 0)),
                    "session_id": sid}
        if _sup_alive():
            return {"ok": True, "idle": False, "code": "running_stale_status",
                    "detail": "远端监督器进程在运行（状态 %s）" % (state or "?"), "session_id": sid}
        return {"ok": False, "code": "supervisor_dead",
                "detail": "远端状态停在 %s 已 %d 秒，且监督器进程不在" % (state or "?", int(age)),
                "session_id": sid}

    # 没有 status.json：可能是刚下发/新容器正在部署，或监督器已经没了
    if _sup_alive():
        return {"ok": True, "idle": False, "code": "running_no_status",
                "detail": "远端监督器运行中（状态文件生成中）", "session_id": sid}
    nb = NB._load_state()
    recent = max(_ts_local(nb.get("updated_at")), float(nb.get("started_epoch") or 0))
    if recent and (now - recent) < 150:
        return {"ok": True, "idle": False, "code": "deploying",
                "detail": "任务正在下发部署（宽限期）", "session_id": sid}
    return {"ok": False, "code": "no_supervisor",
            "detail": "会话在线但远端既没有监督器进程也没有状态文件", "session_id": sid}


# ------------------------------------------------------------------ 复用一键流水线

def _is_done(res):
    return bool(res) and bool(res.get("ok")) and str(res.get("stage") or "") == "done"


def _err_info(res):
    res = res or {}
    le = res.get("last_error")
    if isinstance(le, dict):
        return str(le.get("code") or res.get("stage") or "failed"), str(le.get("detail") or "")
    if le:
        return str(res.get("stage") or "failed"), str(le)
    return str(res.get("stage") or "failed"), ""


def _run_oneclick(payload, timeout=ONECLICK_TIMEOUT):
    """调用复用的一键流水线并等待其结束，返回 SO.status() 快照（含 ok/stage/last_error/account/session_id）。"""
    payload = dict(payload or {})
    payload.setdefault("auto_resume", True)
    payload.setdefault("unattended", True)
    try:
        r = SO.run_async(payload)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "stage": "failed", "last_error": {"code": "exception", "detail": str(e)[:160]}}
    if not (r or {}).get("ok") and not (r or {}).get("running"):
        return {"ok": False, "stage": "failed",
                "last_error": {"code": "busy", "detail": str((r or {}).get("err") or "无法启动一键流水线")[:140]}}
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            s = SO.status()
        except Exception:  # noqa: BLE001
            s = {}
        if not s.get("active"):
            return s
        time.sleep(3)
    return {"ok": False, "stage": "failed", "last_error": {"code": "timeout", "detail": "等待一键流水线结束超时（%ds）" % timeout}}


def _verify_health():
    """恢复后校验任务链是否真的可用（连续探测，给部署留一点缓冲）。"""
    h = {}
    for i in range(VERIFY_TRIES):
        if i:
            time.sleep(VERIFY_GAP)
        h = _probe()
        if h.get("ok") and not h.get("idle"):
            return True, h
    return False, h


def _recovered(msg, action="recovered", switched=False, account=""):
    st = _load()
    acct = account or str(SO.current_account_id() or st.get("current_account") or "")
    sid = _sid()
    now = time.time()
    kw = dict(
        phase="monitoring",
        stage="监测中：会话在线 · " + ("已自动切换账号 %s 并恢复任务" % acct if switched else "已自动恢复，任务继续运行"),
        fail_streak=0, cycle={}, sleep_until=0.0, sleep_until_str="", last_action=action,
        last_ok_at=_now(), last_check_at=_now(), last_error="", next_check_ts=now + CHECK_INTERVAL,
        current_account=acct, session_id=sid,
        recovered_count=int(st.get("recovered_count") or 0) + 1,
        switched_count=int(st.get("switched_count") or 0) + (1 if switched else 0),
    )
    _log(msg, **kw)


def _sleep_until(sec, msg, clear_cycle=True):
    until = time.time() + float(sec)
    until_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(until))
    kw = dict(phase="sleeping", sleep_until=until, sleep_until_str=until_str, fail_streak=0,
              next_check_ts=0.0, last_action="sleep",
              stage="%s（下次自动重试：%s）" % (msg, until_str))
    if clear_cycle:
        kw["cycle"] = {}
    _log("%s（下次自动重试：%s）" % (msg, until_str), **kw)


# ------------------------------------------------------------------ 状态机

def _handle_unhealthy(h):
    """会话不可用：①原地重开 notebook 一次 → ②自动切换其他账号 → ③全部失败休眠 1h。"""
    st = _load()
    cycle = dict(st.get("cycle") or {})
    cycle.setdefault("started_at", _now())
    cycle.setdefault("failed_accounts", [])
    cycle.setdefault("reopen_done", False)
    acct = str(SO.current_account_id() or st.get("current_account") or "")

    # ① 原地重开 notebook 一次（只对当前账号）
    if not cycle.get("reopen_done"):
        cycle["reopen_done"] = True
        if acct:
            _log("检测到会话不可用（%s），先原地重新打开 notebook 一次并重新获取 URL（账号 %s）…" % (h.get("code") or "unhealthy", acct),
                 phase="repairing", stage="会话异常 → 正在原地重新打开 notebook（账号 %s）…" % acct, current_account=acct)
            res = _run_oneclick({"account_id": acct})
            if _is_done(res):
                _log("原地重开 notebook 成功（会话 %s），正在验证任务链是否恢复…" % res.get("session_id"), phase="verifying")
                ok, h2 = _verify_health()
                if ok:
                    _recovered("原地重开 notebook 成功：会话 %s 已恢复，剩余任务继续运行" % res.get("session_id"), action="reopen_ok")
                    return 3
                _log("原地重开后会话仍不可用（%s：%s），自动切换其他账号…" % (h2.get("code"), (h2.get("detail") or "")[:80]), phase="switching")
            else:
                code, detail = _err_info(res)
                if code == "too_many_requests":
                    _log("原地重开 notebook 失败：Kaggle 限流（%s），稍后自动重试" % detail[:90], phase="sleeping")
                    _sleep_until(RATE_LIMIT_SLEEP, "Kaggle 限流（CreateKernelSession 请求过多），%d 分钟后自动重试" % (RATE_LIMIT_SLEEP // 60))
                    return 10
                if code in ("worker_exit", "worker_exception", "exception", "timeout", "busy"):
                    _log("原地重开 notebook 遇到流水线执行异常（%s：%s），稍后自动重试" % (code, detail[:90]), phase="sleeping")
                    _save(cycle=cycle)
                    _sleep_until(INFRA_SLEEP, "一键流水线执行异常（%s），%d 分钟后自动重试（不拉黑账号）" % (code, INFRA_SLEEP // 60))
                    return 10
                _log("原地重开 notebook 失败（%s：%s），自动切换其他账号…" % (code, detail[:90]), phase="switching")
            if acct not in cycle["failed_accounts"]:
                cycle["failed_accounts"].append(acct)
            _save(cycle=cycle)
        else:
            _log("未能识别当前账号，直接进入自动切换账号…", phase="switching")

    # ①.5 硬性门禁：切到下一个账号之前，必须先确认当前账号的所有 notebook 会话已全部关闭（GPU+CPU 全停，活跃=0）
    all_now = SO._accounts_list()[1]
    cur_obj = next((a for a in all_now if str(a.get("id")) == acct), None) if acct else None
    if acct and cur_obj is None:
        _log("账号库中找不到当前账号 %s，无法确认其会话是否全部关闭；为避免浪费额度，本轮不切换账号" % acct,
             phase="closing_sessions", stage="无法确认当前账号会话已关闭，暂停切号", fail_streak=0,
             next_check_ts=time.time() + 30, cycle=cycle)
        return 20
    if cur_obj is not None:
        _log("切号前门禁：检查并关闭当前账号 %s 的所有 notebook 会话（GPU 与 CPU 都停，确认归零才允许切换）…" % acct,
             phase="closing_sessions", stage="正在关闭当前账号全部 notebook 会话（确认归零后才切号）…", current_account=acct)
        try:
            cinfo = SO.close_all_sessions_for(cur_obj)
        except Exception as e:  # noqa: BLE001
            cinfo = {"closed_all": False, "remaining": [], "stopped": [], "code": "exception", "detail": str(e)[:140]}
        stopped = cinfo.get("stopped") or []
        rem = cinfo.get("remaining") or []
        if not cinfo.get("closed_all"):
            why = "%s%s" % (cinfo.get("code") or "sessions_remaining",
                            ("：" + str(cinfo.get("detail") or "")[:80]) if cinfo.get("detail") else "")
            _log("当前账号 %s 会话关闭门禁未通过（%s，剩余活跃 %d 个）；为免浪费 GPU 额度，本轮绝不切换账号，稍后重试关闭…" % (
                acct, why, len(rem)),
                 phase="closing_sessions", stage="当前账号会话未确认全部关闭（%s），暂停切号并稍后重试…" % why[:80],
                 fail_streak=0, next_check_ts=time.time() + 30, cycle=cycle)
            return 20
        _log("切号门禁通过：账号 %s 所有 notebook 会话已全部关闭（本次停止 %d 个：GPU %d / CPU %d，当前活跃 0）→ 允许切换下一个账号" % (
            acct, len(stopped), sum(1 for x in stopped if x.get("gpu")), sum(1 for x in stopped if not x.get("gpu"))),
             phase="switching")

    # ② 自动切换其他账号（排除本轮已失败的；一键流水线内部会按序逐个尝试并处理配额不足）
    all_accts = SO._pick_accounts(None)
    failed = {str(x) for x in cycle["failed_accounts"]}
    cands = [a for a in all_accts if str(a.get("id")) not in failed]
    if cands:
        names = ",".join(str(a.get("id")) for a in cands)
        _log("开始自动切换账号：依次尝试 %s" % names, phase="switching", stage="正在自动切换账号：%s" % names,
             fail_streak=0, next_check_ts=time.time() + CHECK_INTERVAL, cycle=cycle)
        res = _run_oneclick({"exclude": list(cycle["failed_accounts"])})
        if _is_done(res):
            used = str(res.get("account") or "")
            _log("账号 %s 成功取得会话 %s，正在验证可用性…" % (used, res.get("session_id")), phase="verifying", current_account=used)
            ok, h2 = _verify_health()
            if ok:
                _recovered("已自动切换账号 %s：新会话 %s 接管，剩余任务继续运行" % (used, res.get("session_id")),
                           action="switch_ok", switched=True, account=used)
                return 3
            _log("账号 %s 取得会话但验证仍不可用（%s：%s），下次巡检继续切换其余账号" % (used, h2.get("code"), (h2.get("detail") or "")[:80]))
            if used and used not in cycle["failed_accounts"]:
                cycle["failed_accounts"].append(used)
            _save(cycle=cycle, phase="monitoring", fail_streak=0, next_check_ts=time.time() + 20,
                  stage="账号 %s 仍不可用，稍后继续尝试其余账号" % used)
            return 12
        code, detail = _err_info(res)
        _log("自动切换账号未成功（%s：%s）" % (code, detail[:100]))
        if code == "too_many_requests":
            _sleep_until(RATE_LIMIT_SLEEP, "Kaggle 限流（CreateKernelSession 请求过多），%d 分钟后自动重试" % (RATE_LIMIT_SLEEP // 60))
            return 10
        if code in ("worker_exit", "worker_exception", "exception", "timeout", "busy"):
            _save(cycle=cycle)
            _sleep_until(INFRA_SLEEP, "一键流水线执行异常（%s），%d 分钟后自动重试（不拉黑账号）" % (code, INFRA_SLEEP // 60), clear_cycle=False)
            return 10
        # 账号级失败（配额不足/打不开/需验证码等）：本轮候选全部记为已失败
        for a in cands:
            aid = str(a.get("id") or "")
            if aid and aid not in cycle["failed_accounts"]:
                cycle["failed_accounts"].append(aid)
        _save(cycle=cycle)
    else:
        _log("本轮所有账号均已尝试且不可用", phase="switching")

    # ③ 全部账号都不可用 → 休眠 1 小时后再来（timer 落盘，重启服务也接着等）
    total = max(1, len(all_accts))
    failed_n = len(cycle.get("failed_accounts") or [])
    _sleep_until(SLEEP_SEC, "全部 %d 个账号均无法打开可用会话（本轮已尝试 %d 个），休眠 1 小时后自动重新巡检" % (total, failed_n))
    return 10


QUOTA_REFRESH_SEC = 600  # 后台自动刷新账号 GPU 额度的间隔（秒）


def _maybe_refresh_quota(now=None):
    """账号额度后台巡检：额度数据超过 QUOTA_REFRESH_SEC 未刷新时，异步让一键脚本的额度子进程扫描各账号（只读页面）。"""
    now = time.time() if now is None else now
    try:
        q = SO.quota_status()
    except Exception:  # noqa: BLE001
        return
    if q.get("active"):
        return
    # 以最近一次整轮额度巡检（quota_state.json 的 updated_epoch）为节拍；单独账号的新旧不影响整轮刷新
    try:
        last = float((SO._quota_state_load() or {}).get("updated_epoch") or 0)
    except Exception:  # noqa: BLE001
        last = 0.0
    if now - last >= QUOTA_REFRESH_SEC:
        try:
            SO.refresh_quota_async(source="watchdog")
        except Exception:  # noqa: BLE001
            pass


def _tick_once():
    """守护主逻辑的一次推进；返回建议的睡眠秒数。"""
    now = time.time()
    st = _load()
    if not st.get("enabled", True):
        if st.get("phase") != "disabled":
            _save(phase="disabled", stage="自动守护已关闭（可点击「开启守护」重新启用）", fail_streak=0)
        return 10

    # 额度后台巡检：每个账号的 GPU 周额度定期写入账号库（不与一键流水线争用 profile）
    _maybe_refresh_quota(now)

    nb = NB._load_state()
    nbs = nb.get("status")
    tasks = nb.get("tasks") or []
    h3_active = False
    try:
        h3_path = Path(__file__).resolve().parent / "state" / "h3_jobs.json"
        if h3_path.exists():
            h3_jobs = json.loads(h3_path.read_text(encoding="utf-8"))
            h3_active = any(isinstance(j, dict) and j.get("state") in ("running", "queued") for j in h3_jobs)
    except Exception:  # noqa: BLE001
        h3_active = False
    if (nbs not in ("running", "waiting_session") or not tasks) and not h3_active:
        if st.get("phase") != "idle":
            _save(phase="idle", stage="守护待命：当前没有运行中的原生短剧或 H3 任务", fail_streak=0, next_check_ts=0.0, cycle={})
        return 15

    # 休眠期：不联网，只看时钟
    if float(st.get("sleep_until") or 0) > now + 1:
        if st.get("phase") != "sleeping":
            _save(phase="sleeping", stage="全部账号暂不可用，%s 自动重新巡检" % (st.get("sleep_until_str") or "稍后"))
        return 8
    if st.get("phase") == "sleeping":
        _log("休眠结束，开始新一轮全账号巡检…", phase="monitoring", stage="监测中：休眠结束，重新检测会话",
             sleep_until=0.0, sleep_until_str="", fail_streak=0, cycle={}, next_check_ts=0.0, last_action="wake_up")
        st = _load()
        now = time.time()

    # 手动一键流水线运行中：让路
    try:
        so_active = bool(SO.status().get("active"))
    except Exception:  # noqa: BLE001
        so_active = False
    if so_active:
        if st.get("phase") != "manual_busy":
            _save(phase="manual_busy", stage="手动一键流水线正在运行，守护等待其结束后继续巡检")
        return 6

    if now < float(st.get("next_check_ts") or 0):
        return min(15.0, max(2.0, float(st.get("next_check_ts")) - now))

    h = _probe()
    now = time.time()
    check_at = _now()
    if h.get("ok") and not h.get("idle"):
        prev_phase = st.get("phase")
        was_bad = int(st.get("fail_streak") or 0) > 0 or bool(st.get("cycle")) or prev_phase not in ("monitoring", "manual_busy")
        acct = SO.current_account_id() or st.get("current_account") or ""
        kw = dict(phase="monitoring", stage="监测中：会话在线 · %s" % (h.get("detail") or ""),
                  fail_streak=0, cycle={}, last_check_at=check_at, last_ok_at=check_at, last_error="",
                  next_check_ts=now + CHECK_INTERVAL, current_account=acct, session_id=h.get("session_id") or "")
        _save(**kw)
        if was_bad:
            _log("会话巡检恢复正常：%s" % (h.get("detail") or "在线"), **kw)
        return 0
    if h.get("ok") and h.get("idle"):
        _save(phase="idle", stage="守护待命：%s" % (h.get("detail") or "远端任务已结束/暂停"), fail_streak=0, cycle={},
              last_check_at=check_at, last_ok_at=check_at, next_check_ts=now + CHECK_INTERVAL)
        return 10

    fs = int(st.get("fail_streak") or 0) + 1
    err_txt = "%s：%s" % (h.get("code") or "unhealthy", (h.get("detail") or "")[:140])
    _save(fail_streak=fs, last_check_at=check_at, last_fail_at=check_at, last_error=err_txt,
          current_account=SO.current_account_id() or st.get("current_account") or "")
    if fs < FAIL_THRESHOLD:
        _save(phase="monitoring", stage="检测到会话异常(%d/%d)：%s，继续确认…" % (fs, FAIL_THRESHOLD, err_txt),
              next_check_ts=now + 12)
        return 8
    _save(fail_streak=0)
    return _handle_unhealthy(h)


def _loop():
    global _THREAD
    _log("自动守护线程已启动（巡检间隔 %ds，连续异常 %d 次触发修复，全部账号失败休眠 %ds）"
         % (CHECK_INTERVAL, FAIL_THRESHOLD, SLEEP_SEC), started_at=_now())
    while True:
        try:
            wait = _tick_once()
        except Exception as e:  # noqa: BLE001
            try:
                _log("守护线程异常（将继续循环）：%s" % str(e)[:160])
            except Exception:  # noqa: BLE001
                pass
            wait = 10
        time.sleep(max(2.0, min(float(wait or 10), 15.0)))


def ensure_started():
    """幂等启动守护线程（8799 启动 / reconcile / 接口访问时调用）。"""
    global _THREAD
    with _THREAD_LOCK:
        if _THREAD is not None and _THREAD.is_alive():
            return _THREAD
        _THREAD = threading.Thread(target=_loop, name="kaggle-session-watchdog", daemon=True)
        _THREAD.start()
        return _THREAD


# ------------------------------------------------------------------ 对外接口

def status():
    try:
        ensure_started()
    except Exception:  # noqa: BLE001
        pass
    st = _load()
    t = _THREAD
    now = time.time()
    out = {k: st.get(k) for k in (
        "enabled", "phase", "stage", "last_check_at", "last_ok_at", "last_fail_at", "fail_streak",
        "sleep_until", "sleep_until_str", "current_account", "session_id", "cycle", "last_action",
        "last_error", "recovered_count", "switched_count", "started_at", "updated_at",
    )}
    out["logs"] = list(st.get("logs") or [])[-40:]
    out["active"] = bool(t is not None and t.is_alive())
    out["next_check_in"] = max(0, int(float(st.get("next_check_ts") or 0) - now)) if out["phase"] != "sleeping" else 0
    out["sleep_left_sec"] = max(0, int(float(st.get("sleep_until") or 0) - now)) if float(st.get("sleep_until") or 0) > now else 0
    out["config"] = {"check_interval": CHECK_INTERVAL, "fail_threshold": FAIL_THRESHOLD, "sleep_sec": SLEEP_SEC}
    safe_cycle = dict(out.get("cycle") or {})
    out["cycle"] = safe_cycle
    try:
        q = SO.quota_status()
        out["quota"] = q.get("accounts") or []
        out["quota_active"] = bool(q.get("active"))
        out["quota_updated_at"] = q.get("updated_at") or ""
    except Exception:  # noqa: BLE001
        out["quota"] = []
        out["quota_active"] = False
        out["quota_updated_at"] = ""
    return out


def control(payload=None):
    p = dict(payload or {})
    act = str(p.get("action") or "").strip().lower()
    try:
        ensure_started()
    except Exception:  # noqa: BLE001
        pass
    if act in ("enable", "on", "start"):
        _log("用户开启自动守护：后台开始巡检会话，异常时自动重开 notebook / 切换账号 / 休眠重试",
             enabled=True, phase="monitoring", stage="自动守护已开启，等待巡检…", fail_streak=0,
             sleep_until=0.0, sleep_until_str="", next_check_ts=0.0, cycle={})
        return {"ok": True, **status()}
    if act in ("disable", "off", "stop"):
        _log("用户关闭自动守护：不再自动修复会话", enabled=False, phase="disabled",
             stage="自动守护已关闭（可点击「开启守护」重新启用）", fail_streak=0, next_check_ts=0.0)
        return {"ok": True, **status()}
    if act in ("retry", "now"):
        if not _load().get("enabled", True):
            return {"ok": False, "err": "自动守护已关闭，请先点击「开启守护」", **status()}
        _log("用户手动触发：立即重新巡检（清除休眠计时与本轮失败记录）",
             phase="monitoring", stage="监测中：已收到手动重试，立即巡检…", fail_streak=0,
             sleep_until=0.0, sleep_until_str="", next_check_ts=0.0, cycle={}, last_action="manual_retry")
        return {"ok": True, **status()}
    return {"ok": False, "err": "未知操作：%s（支持 enable / disable / retry）" % act, **status()}
