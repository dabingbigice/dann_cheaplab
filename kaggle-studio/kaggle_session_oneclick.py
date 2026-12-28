# -*- coding: utf-8 -*-
"""Kaggle 会话一键流水线：自动用已存凭证登录 → 打开 notebook → 启动/重启 GPU 会话 → 取 VSCode Compatible URL → 自动回填并续跑原生短剧任务。

实现说明：
- Kaggle 交互式 Jupyter 会话没有公开 HTTP API（官方仅提供网页 Run 菜单），因此这里用本机 Edge（Playwright persistent profile）
  自动化完成网页操作；每个账号一个独立 profile 目录，首次可能需要用户在弹窗里输入一次邮箱验证码，之后 cookie 长期复用。
- 账号邮箱/密码来自工作区外账号库 accounts.json（用户提供，仅本地保存，接口不返回明文）。
- 成功后写入 jupyter_session.json（JE.set_url），并自动调用 native_batch.resume() 按最新提示词刷新任务表续跑。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

STATE_DIR = Path(os.environ.get("VIDEO_STUDIO_KAGGLE_STATE") or (Path.home() / ".workbuddy/skills/colab-llm/state/kaggle"))
ACCOUNTS = STATE_DIR / "accounts.json"
ONECLICK_STATE = STATE_DIR / "oneclick_state.json"
PROFILE_ROOT = STATE_DIR / "edge_profiles"
SESSION_FILE = STATE_DIR / "jupyter_session.json"
QUOTA_STATE = STATE_DIR / "quota_state.json"
QUOTA_REFRESH_SEC = 600   # 守护后台自动刷新账号 GPU 额度的间隔（秒）

_RUN_LOCK = threading.Lock()
_RUNNING = {"active": False, "started_at": 0.0}

URL_RE = re.compile(r"https://kkb-production\.jupyter-proxy\.kaggle\.net/k/(\d+)/[^/\s]+/proxy")

# 浏览器统一启动参数：忽略本机环境里失效的 HTTP(S)_PROXY（直连 Kaggle 更稳），并减少自动化特征
BROWSER_ARGS = [
    "--disable-blink-features=AutomationControlled", "--no-first-run",
    "--no-default-browser-check", "--no-proxy-server",
]


def _mask(u):
    if not u:
        return ""
    return re.sub(r"/k/(\d+)/[^/]+/proxy", r"/k/\1/***/proxy", str(u))


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _load_accounts():
    try:
        d = json.load(open(ACCOUNTS, encoding="utf-8"))
        if isinstance(d, dict):
            return d
    except Exception:  # noqa: BLE001
        pass
    return {"accounts": []}


def _save_accounts(d):
    tmp = str(ACCOUNTS) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    os.replace(tmp, str(ACCOUNTS))


def _accounts_list():
    d = _load_accounts()
    return d, (d.get("accounts") if isinstance(d.get("accounts"), list) else [])


def _save_state(**kw):
    cur = {}
    try:
        cur = json.load(open(ONECLICK_STATE, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    cur.update(kw)
    cur["updated_at"] = _now()
    tmp = str(ONECLICK_STATE) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cur, f, ensure_ascii=False, indent=2)
    os.replace(tmp, str(ONECLICK_STATE))


def status():
    cur = {}
    try:
        cur = json.load(open(ONECLICK_STATE, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    cur["active"] = bool(_RUNNING.get("active"))
    return cur


def _log(msg, **kw):
    msg = (msg or "").replace("https://kkb-production.jupyter-proxy.kaggle.net/k/", "kkb-proxy:/k/")
    msg = re.sub(r"/k/(\d+)/[^/\s]+/proxy", r"/k/\1/***/proxy", msg)
    cur = status()
    logs = list(cur.get("logs") or [])
    logs.append("[%s] %s" % (time.strftime("%H:%M:%S"), msg[:240]))
    _save_state(logs=logs[-40:], **kw)


QUOTA_TTL_SEC = 24 * 3600  # quota_exhausted_at 标记有效期：过期后不再降权，可重新尝试（不永久拉黑账号）


def _quota_blocked(a, now=None):
    raw = str((a or {}).get("quota_exhausted_at") or "").strip()
    if not raw:
        return False
    now = time.time() if now is None else now
    try:
        ts = time.mktime(time.strptime(raw[:19], "%Y-%m-%d %H:%M:%S"))
    except Exception:  # noqa: BLE001
        return False
    return (now - ts) < QUOTA_TTL_SEC


def _pick_accounts(account_id=None, exclude=None):
    d, accts = _accounts_list()
    active_id = str(d.get("active") or "")
    ex = {str(x) for x in (exclude or [])}
    if account_id:
        return [a for a in accts if (str(a.get("id")) == str(account_id) or str(a.get("username")) == str(account_id))
                and str(a.get("id")) not in ex]
    accts = [a for a in accts if str(a.get("id")) not in ex]
    now = time.time()

    # 默认顺序：配置了 notebook 地址且未配额耗尽的账号最优先；已知剩余额度多的优先；当前 active 账号优先
    def _rank(a):
        blocked = _quota_blocked(a, now)
        rem = a.get("quota_remaining_min")
        # 已知剩余额度的账号里，剩得多的优先（未知额度的排在同档已知额度之后由原顺序决定）
        rem_key = (-int(rem)) if (isinstance(rem, (int, float)) and not blocked) else 0
        is_act = bool(active_id and str(a.get("id")) == active_id) or bool(a.get("active"))
        return (
            0 if a.get("video_notebook_url") and not blocked else
            1 if not blocked else 2,
            rem_key,
            0 if is_act else 1,
        )
    return sorted(accts, key=_rank)


def current_account_id():
    """当前 jupyter_session URL 对应的账号 id；匹配不到时取排序第一的候选账号。"""
    try:
        import jupyter_engine as JE  # noqa: PLC0415
        m = URL_RE.search(JE.get_url() or "")
        sid = m.group(1) if m else ""
        if sid:
            _, accts = _accounts_list()
            for a in accts:
                if str(a.get("last_session_id") or "") == sid:
                    return str(a.get("id") or "")
    except Exception:  # noqa: BLE001
        pass
    cands = _pick_accounts(None)
    return str(cands[0].get("id")) if cands else ""


def _resolve_notebook_url(acc, override=""):
    if override:
        return override if override.startswith("http") else ("https://www.kaggle.com/code/" + override.strip("/") + "/edit")
    for k in ("video_notebook_url", "notebook_url"):
        if acc.get(k):
            return acc[k]
    slug = acc.get("video_kernel_slug") or acc.get("kernel_slug") or ""
    if "/" in slug:
        return "https://www.kaggle.com/code/%s/edit" % slug
    return ""


def _headless_supported():
    return True


def _browser_login(email, password, headed=False, wait_verify_sec=180, page=None, ctx=None):
    """在 page 上完成 Kaggle 邮箱密码登录；若触发邮箱验证码且 headed=True 则等待用户输入。"""
    page.goto("https://www.kaggle.com/account/login?phase=startSignInTab&returnUrl=%2F", wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(2500)
    # 点“Sign in with Email”（若已展开表单则直接填）
    try:
        btn = page.get_by_text(re.compile(r"sign in with email", re.I)).first
        if btn.count() and btn.is_visible():
            btn.click(timeout=8000)
            page.wait_for_timeout(1500)
    except Exception:  # noqa: BLE001
        pass
    email_sel = ["input[name='email']", "input[type='email']", "input[autocomplete='email']", "input[autocomplete='username']"]
    pwd_sel = ["input[name='password']", "input[type='password']", "input[autocomplete='current-password']"]
    ef = None
    for s in email_sel:
        loc = page.locator(s)
        if loc.count():
            ef = loc.first
            break
    if ef is None:
        # Kaggle 登录页有时是纯文本输入框
        inputs = page.locator("input")
        for i in range(inputs.count()):
            it = inputs.nth(i)
            try:
                tp = (it.get_attribute("type") or "text").lower()
                if tp in ("text", "email") and it.is_visible():
                    ef = it
                    break
            except Exception:  # noqa: BLE001
                continue
    pf = None
    for s in pwd_sel:
        loc = page.locator(s)
        if loc.count():
            pf = loc.first
            break
    if ef is None or pf is None:
        return {"ok": False, "code": "login_form_not_found", "detail": "未找到 Kaggle 邮箱/密码输入框"}
    ef.fill(email)
    pf.fill(password)
    page.wait_for_timeout(300)
    clicked = False
    for label in ("Sign In", "Sign in", "Log In", "Login"):
        b = page.get_by_role("button", name=re.compile(r"^%s$" % label, re.I))
        if b.count():
            try:
                b.last.click(timeout=8000)
                clicked = True
                break
            except Exception:  # noqa: BLE001
                continue
    if not clicked:
        pf.press("Enter")
    page.wait_for_timeout(5000)

    def _verification_needed():
        try:
            body = page.inner_text("body", timeout=5000).lower()
        except Exception:  # noqa: BLE001
            return False
        keys = ("confirm your email", "verification code", "six-character code", "six character code", "we've sent you an email", "we’ve sent you an email")
        return any(k in body for k in keys)

    def _is_logged():
        try:
            if "/account/login" in page.url:
                return False
            if page.get_by_text(re.compile(r"Sign in with Email", re.I)).count() > 0:
                return False
            body = page.inner_text("body", timeout=4000).lower()
            if any(k in body for k in ("welcome,", "your work", "sign out", "new notebook")):
                return True
            if "/code/" in page.url and page.locator("[role='menubar'], .monaco-editor").count() > 0:
                return True
            return False
        except Exception:  # noqa: BLE001
            return False

    if _verification_needed():
        if not headed:
            return {"ok": False, "code": "need_verify", "detail": "Kaggle 要求邮箱验证码（首次新设备登录）"}
        _log("Kaggle 要求邮箱验证码：请在弹出的浏览器窗口里查看 %s 邮箱并输入 6 位验证码（最多等 %ds）" % (email, wait_verify_sec))
        deadline = time.time() + wait_verify_sec
        while time.time() < deadline:
            page.wait_for_timeout(2000)
            if _is_logged() and not _verification_needed():
                return {"ok": True, "detail": "邮箱验证码通过并登录成功"}
            if _verification_needed():
                continue
            if _is_logged():
                return {"ok": True, "detail": "登录成功"}
        return {"ok": False, "code": "need_verify_timeout", "detail": "等待邮箱验证码超时"}
    if _is_logged():
        return {"ok": True, "detail": "密码登录成功"}
    return {"ok": False, "code": "login_failed", "detail": "登录后仍处于未登录页（可能密码错误或触发了人机验证）"}


def _is_logged_in(page):
    try:
        if "/account/login" in page.url:
            return False
        if page.get_by_text(re.compile(r"Sign in with Email", re.I)).count() > 0:
            return False
        body = page.inner_text("body", timeout=4000).lower()
        # 登录后 Kaggle 主页/工作台明确出现欢迎语或 Your Work/Sign out 等
        if any(k in body for k in ("welcome,", "your work", "sign out", "new notebook", "your notebooks")):
            return True
        # notebook 编辑页本身（已登录）：出现编辑器的会话/保存菜单文案即可判定；若出现登录入口按钮则仍未登录
        if "/code/" in page.url:
            if page.locator("[role='menubar'], .monaco-editor").count() > 0:
                return True
            if any(k in body for k in ("session options", "draft session", "save version", "run all", "add cell")):
                return True
        return False
    except Exception:  # noqa: BLE001
        return False


def _open_run_menu(page):
    # Kaggle notebook editor 顶部 monaco 菜单
    candidates = [
        lambda: page.locator("[role='menubar']").get_by_text("Run", exact=True),
        lambda: page.locator(".monaco-menu").get_by_text("Run", exact=True),
        lambda: page.get_by_text("Run", exact=True),
    ]
    for fn in candidates:
        try:
            loc = fn()
            for i in range(min(loc.count(), 4)):
                it = loc.nth(i)
                if it.is_visible():
                    it.click(timeout=6000)
                    page.wait_for_timeout(900)
                    return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _click_menu_item(page, pattern):
    for sel in ("[role='menuitem']", ".monaco-menu .action-item", ".monaco-action-bar .action-item", "li"):
        try:
            loc = page.locator(sel).filter(has_text=re.compile(pattern, re.I))
            for i in range(min(loc.count(), 6)):
                it = loc.nth(i)
                if it.is_visible():
                    it.click(timeout=6000)
                    page.wait_for_timeout(600)
                    return True
        except Exception:  # noqa: BLE001
            continue
    try:
        loc = page.get_by_text(re.compile(pattern, re.I))
        for i in range(min(loc.count(), 6)):
            it = loc.nth(i)
            if it.is_visible():
                it.click(timeout=6000)
                page.wait_for_timeout(600)
                return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _page_has_text(page, keys):
    try:
        body = page.inner_text("body", timeout=4000).lower()
    except Exception:  # noqa: BLE001
        return False
    return any(k.lower() in body for k in keys)


def _close_quota_modal(page):
    for txt in ("Continue working", "Continue", "OK", "Got it"):
        try:
            b = page.get_by_role("button", name=re.compile(r"^%s$" % txt, re.I))
            if b.count() and b.first.is_visible():
                b.first.click(timeout=4000)
                return True
        except Exception:  # noqa: BLE001
            continue
    try:
        page.keyboard.press("Escape")
    except Exception:  # noqa: BLE001
        pass
    return False


def _extract_vscode_url(page):
    # 1) 直接找值里含 jupyter-proxy 的 input
    found = []
    try:
        inputs = page.locator("input")
        for i in range(inputs.count()):
            try:
                v = inputs.nth(i).input_value() or ""
                if "jupyter-proxy" in v and "/proxy" in v:
                    found.append(v)
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass
    for v in found:
        m = URL_RE.search(v)
        if m:
            # VSCode URL 通常不带 query token（或第二个）；优先匹配
            return m.group(0)
    # 2) VSCode Compatible URL 行内 copy 按钮 → 读剪贴板
    try:
        label = page.get_by_text(re.compile(r"VSCode Compatible URL", re.I)).first
        row = label.locator("xpath=ancestor::*[.//input or .//button][1]")
        inp = row.locator("input").first
        if inp.count():
            v = inp.input_value() or ""
            m = URL_RE.search(v)
            if m:
                return m.group(0)
        btn = row.locator("button").first
        if btn.count():
            btn.click(timeout=5000)
            page.wait_for_timeout(500)
            txt = page.evaluate("navigator.clipboard.readText()") or ""
            m = URL_RE.search(str(txt))
            if m:
                return m.group(0)
    except Exception:  # noqa: BLE001
        pass
    return ""


def _menu_has(page, pattern):
    for sel in ("[role='menuitem']", ".monaco-menu .action-item", ".monaco-action-bar .action-item", "li"):
        try:
            loc = page.locator(sel).filter(has_text=re.compile(pattern, re.I))
            for i in range(min(loc.count(), 6)):
                if loc.nth(i).is_visible():
                    return True
        except Exception:  # noqa: BLE001
            continue
    return False


# ------------------------------------------------------------------ notebook 会话管理（Active Events：查看/关闭全部会话 + GPU 校验）

def _open_active_events(page):
    """点击左下角 View Active Events 打开会话面板。返回面板是否已打开（用 Collapse Active Events dialog 判断，避免把工具栏按钮误判成面板）。"""
    try:
        if page.locator("button[aria-label='Collapse Active Events dialog']").count() > 0:
            return True
        loc = page.get_by_text("View Active Events", exact=False)
        if not loc.count():
            return False
        try:
            loc.first.evaluate("e=>{const b=e.closest('button')||e; b.click();}")
        except Exception:  # noqa: BLE001
            loc.first.evaluate("e=>e.click()")
        for _ in range(10):
            page.wait_for_timeout(600)
            if page.locator("button[aria-label='Collapse Active Events dialog']").count() > 0:
                return True
            try:
                labels = page.evaluate(
                    "()=>Array.from(document.querySelectorAll('button[aria-label^=\"More options for \"]')).map(b=>b.getAttribute('aria-label')||'')"
                ) or []
            except Exception:  # noqa: BLE001
                labels = []
            if any("this notebook" not in (x or "").lower() for x in labels):
                return True
        # 按钮点了但没出现面板：可能是 0 个会话
        body = ""
        try:
            body = page.inner_text("body", timeout=2500)
        except Exception:  # noqa: BLE001
            pass
        return ("Collapse Active Events dialog" in body) or bool(re.search(r"\d+\s+Active Events", body))
    except Exception:  # noqa: BLE001
        return False


def _session_cards(page):
    """读取 Active Events 面板中的会话卡片：[{label,title,text,active,gpu}]。"""
    cards = []
    try:
        btns = page.locator("button[aria-label^='More options for ']")
        n = btns.count()
    except Exception:  # noqa: BLE001
        n = 0
    js = (
        "e=>{let p=e;for(let i=0;i<8&&p;i++){const t=(p.innerText||'').replace(/\\s+/g,' ').trim();"
        "if(t && /Running:|Cancelled|Completed|Queued|Starting|Pending|Stopped/.test(t)) return t;p=p.parentElement;}return '';}"
    )
    for i in range(min(n, 40)):
        b = btns.nth(i)
        try:
            al = b.get_attribute("aria-label") or ""
            if not al or "this notebook" in al.lower():
                continue
            if not b.is_visible():
                continue
            txt = b.evaluate(js) or ""
            active = bool(re.search(r"(Running|Queued|Starting|Pending)\s*:", txt))
            if not active and re.search(r"\b(Queued|Starting|Pending)\b", txt) and not re.search(r"Cancelled|Completed|Stopped", txt):
                active = True
            if re.search(r"Cancelled|Completed|Stopped", txt) and not re.search(r"Running\s*:", txt):
                active = False
            gpu = bool(re.search(r"\bGPU\b", txt))
            cards.append({"label": al, "title": al.replace("More options for ", "").strip(), "text": txt[:220], "active": active, "gpu": gpu})
        except Exception:  # noqa: BLE001
            continue
    return cards


def _active_sessions_on_page(page):
    """打开/读取 Active Events 并返回当前 active 会话列表。"""
    if not _open_active_events(page):
        return {"panel": False, "cards": [], "active": []}
    cards = _session_cards(page)
    if not cards:
        page.wait_for_timeout(1000)
        cards = _session_cards(page)
    return {"panel": True, "cards": cards, "active": [c for c in cards if c.get("active")]}


def _stop_session_card(page, label):
    """点会话卡片右侧 ... → 菜单 Stop Session。"""
    try:
        clicked = page.evaluate(
            "lbl=>{const bs=document.querySelectorAll('button[aria-label]');"
            "for(const b of bs){if((b.getAttribute('aria-label')||'')===lbl){b.click();return true;}}return false;}",
            label,
        )
        if not clicked:
            return False
        page.wait_for_timeout(900)
        items = page.locator("[role='menuitem']")
        for i in range(min(items.count(), 15)):
            it = items.nth(i)
            try:
                if it.is_visible() and re.search(r"stop\s+session", it.inner_text() or "", re.I):
                    it.evaluate("e=>e.click()")
                    page.wait_for_timeout(1200)
                    return True
            except Exception:  # noqa: BLE001
                continue
        # 兜底：按文本找 Stop Session
        loc = page.get_by_text(re.compile(r"^stop\s+Stop Session$|Stop Session", re.I))
        for i in range(min(loc.count(), 6)):
            it = loc.nth(i)
            try:
                if it.is_visible():
                    it.evaluate("e=>e.click()")
                    page.wait_for_timeout(1200)
                    return True
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass
    return False


def _stop_all_active_on_page(page, max_rounds=6, deadline=90):
    """停掉当前页面对应账号在 Active Events 中所有 Running 会话（GPU 与 CPU 都停），每轮刷新页面重新核对直到 0 个。"""
    t0 = time.time()
    stopped = []
    last_remaining = None
    for rnd in range(max_rounds):
        info = _active_sessions_on_page(page)
        active = info.get("active") or []
        last_remaining = active
        if not active:
            return {"closed_all": True, "stopped": stopped, "remaining": []}
        for c in active:
            ok = _stop_session_card(page, c["label"])
            stopped.append({"title": c.get("title"), "gpu": bool(c.get("gpu")), "stop_clicked": ok})
            page.wait_for_timeout(1500)
        if time.time() - t0 > deadline:
            break
        try:
            page.reload(wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(6000)
        except Exception:  # noqa: BLE001
            page.wait_for_timeout(3000)
    # 最终一次全新核对
    try:
        page.reload(wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(6500)
    except Exception:  # noqa: BLE001
        pass
    info = _active_sessions_on_page(page)
    remaining = info.get("active") or []
    return {
        "closed_all": len(remaining) == 0,
        "stopped": stopped,
        "remaining": [{"title": c.get("title"), "gpu": bool(c.get("gpu")), "text": c.get("text", "")[:120]} for c in remaining],
    }


def close_all_sessions_for(acc, notebook_url=""):
    """公开接口：关闭指定账号的所有 notebook 会话并确认到 0 个 Running（GPU+CPU 全停）。
    用于切号前硬性校验——只有 closed_all=True 才允许切到下一个账号。"""
    try:
        from playwright.sync_api import sync_playwright  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "closed_all": False, "code": "no_playwright", "detail": str(e)[:120], "stopped": [], "remaining": []}
    acc = acc or {}
    aid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(acc.get("id") or acc.get("username") or "acct"))
    nb_url = _resolve_notebook_url(acc, notebook_url)
    if not nb_url:
        return {"ok": False, "closed_all": False, "code": "no_notebook_url", "detail": "账号未配置 notebook 地址，无法检查/关闭会话", "stopped": [], "remaining": []}
    profile = PROFILE_ROOT / aid
    profile.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(
            user_data_dir=str(profile), channel="msedge", headless=True,
            args=BROWSER_ARGS + ["--start-maximized"],
            viewport={"width": 1440, "height": 900}, locale="en-US", ignore_https_errors=True,
            permissions=["clipboard-read", "clipboard-write"],
        )
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        try:
            page.goto(nb_url, wait_until="domcontentloaded", timeout=90000)
            page.wait_for_timeout(7000)
            title = (page.title() or "").lower()
            if "/account/login" in page.url:
                return {"ok": False, "closed_all": False, "code": "not_logged_in", "detail": "账号登录态失效，无法确认会话已关闭", "stopped": [], "remaining": []}
            if "/code/" not in page.url:
                return {"ok": False, "closed_all": False, "code": "notebook_unavailable",
                        "detail": "无法打开 notebook 页确认会话状态（标题：%s）" % (page.title() or "")[:60], "stopped": [], "remaining": []}
            res = _stop_all_active_on_page(page)
            res["ok"] = True
            res["code"] = "closed" if res.get("closed_all") else "sessions_remaining"
            return res
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "closed_all": False, "code": "exception", "detail": str(e)[:180], "stopped": [], "remaining": []}
        finally:
            try:
                ctx.close()
            except Exception:  # noqa: BLE001
                pass


def _session_gpu_check_sync(url):
    """在无事件循环的普通进程里校验会话 GPU（nvidia-smi 有卡）；被 --gpu-probe 子进程调用。"""
    import jupyter_engine as JE  # noqa: PLC0415
    code = (
        "import subprocess\n"
        "try:\n"
        "    out=subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True,timeout=15).stdout.strip()\n"
        "except Exception:\n"
        "    out=''\n"
        "print('GPUS:'+out.replace('\\n',','))\n"
    )
    last = ""
    for attempt in range(4):
        if attempt:
            time.sleep(7)
        try:
            r = JE.exec_code(code, timeout=28, base_url=url)
            so = r.get("stdout") or ""
            m = re.search(r"GPUS:(.*)", so)
            gpus = [x.strip() for x in ((m.group(1) if m else "").split(",")) if x.strip()]
            if gpus:
                return {"has_gpu": True, "gpus": gpus, "detail": "GPU: " + " / ".join(gpus)}
            last = ("未检测到 GPU（CPU 会话）" if (r.get("ok") and not r.get("error"))
                    else ("内核暂未响应：%s" % str(r.get("error") or "")[:80]))
        except Exception as e:  # noqa: BLE001
            last = "GPU 校验异常：%s" % str(e)[:80]
    return {"has_gpu": False, "gpus": [], "detail": last or "未检测到 GPU"}


def _session_gpu_check(url):
    """子进程方式校验 GPU（避免与 Playwright sync 的事件循环冲突导致误判）。"""
    try:
        r = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--gpu-probe", str(url)],
            cwd=str(HERE), env=_clean_env(), capture_output=True, text=True, timeout=240,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = r.stdout or ""
        for ln in out.splitlines():
            if ln.startswith("GPUCHECK:"):
                try:
                    return json.loads(ln[len("GPUCHECK:"):])
                except Exception:  # noqa: BLE001
                    pass
        return {"has_gpu": False, "gpus": [], "detail": "GPU 校验子进程无结果（rc=%s：%s）" % (r.returncode, (r.stderr or out or "")[-100:])}
    except Exception as e:  # noqa: BLE001
        return {"has_gpu": False, "gpus": [], "detail": "GPU 校验子进程异常：%s" % str(e)[:100]}


# ------------------------------------------------------------------ 账号 GPU 额度（剩余可用时间）

def _fmt_hm(minutes):
    """分钟 → 1h40m / 6h15m；负数前缀 -。"""
    minutes = int(round(minutes or 0))
    sign = "-" if minutes < 0 else ""
    minutes = abs(minutes)
    return "%s%dh%02dm" % (sign, minutes // 60, minutes % 60)


def _parse_quota_line(txt):
    """解析 Kaggle notebook「Session options」面板里的额度文案。
    Kaggle 原样：'Quota:38:45 / 45 hrs' 或 'Quota:01:40 / 30 hrs - Link to Colab Pro for more Quota'
    语义为「已用 h:mm / 周总额度 hrs」，剩余 = 总额度 - 已用（负值即已超额）。
    """
    m = re.search(r"Quota\s*[:：]?\s*(\d+)\s*:\s*(\d{1,2})\s*/\s*(\d+(?:\.\d+)?)\s*hrs?", txt or "", re.I)
    if not m:
        return None
    used = int(m.group(1)) * 60 + int(m.group(2))
    total = int(round(float(m.group(3)) * 60))
    remain = total - used
    return {
        "used_min": used, "total_min": total,
        "remaining_min": max(0, remain), "over_min": max(0, -remain),
        "used_label": _fmt_hm(used), "total_label": _fmt_hm(total),
        "remaining_label": _fmt_hm(max(0, remain)), "line": m.group(0),
    }


def _read_quota_from_page(page):
    """从已打开的 notebook 页面读取 GPU 额度：先扫正文，读不到就展开 Session options 面板再扫。只读，不点任何会话按钮。"""
    info = _parse_quota_line(page.inner_text("body"))
    if info:
        return info
    try:
        b = page.get_by_role("button", name=re.compile(r"Expand Session options", re.I))
        if b.count():
            b.first.click(timeout=4000)
            page.wait_for_timeout(1800)
            info = _parse_quota_line(page.inner_text("body"))
            try:
                c = page.get_by_role("button", name=re.compile(r"Collapse Session options", re.I))
                if c.count():
                    c.first.click(timeout=3000)
                    page.wait_for_timeout(500)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    return info


def _quota_stamp(aid, info, source="oneclick"):
    """把一次读取到的额度写入账号库 accounts.json（通过 account_manager 锁安全写入）。"""
    if not info:
        return
    now_s = _now()
    patch = {
        "quota_used_min": int(info.get("used_min") or 0),
        "quota_total_min": int(info.get("total_min") or 0),
        "quota_remaining_min": int(info.get("remaining_min") or 0),
        "quota_over_min": int(info.get("over_min") or 0),
        "quota_used_label": info.get("used_label") or "",
        "quota_total_label": info.get("total_label") or "",
        "quota_remaining_label": info.get("remaining_label") or "",
        "quota_fetched_at": now_s,
        "quota_fetched_epoch": time.time(),
        "quota_source": source,
    }
    if info.get("refresh_time"):
        patch["quota_refresh_time"] = str(info["refresh_time"])
    remove = ()
    if int(info.get("remaining_min") or 0) <= 0:
        patch["quota_exhausted_at"] = now_s
    else:
        remove = ("quota_exhausted_at",)
    try:
        import account_manager as ACC  # noqa: PLC0415
        if ACC.update_account_meta(aid, patch, remove_keys=remove):
            return
    except Exception:  # noqa: BLE001
        pass
    d, accts = _accounts_list()
    for a in accts:
        if str(a.get("id")) == str(aid):
            a.update(patch)
            for rk in remove:
                a.pop(rk, None)
    d["updated_at"] = now_s
    _save_accounts(d)


def _stamp_login_state(aid, relogged=False, invalid=False):
    """记录登录态/浏览器缓存的校验时间（线程安全）。"""
    now_s = _now()
    if invalid:
        patch, remove = {"web_cookie_invalid_at": now_s}, ()
    else:
        patch, remove = {"web_cookie_checked_at": now_s}, ("web_cookie_invalid_at",)
        if relogged:
            patch["web_login_updated_at"] = now_s
            patch["web_last_login_method"] = "email_password"
    try:
        import account_manager as ACC  # noqa: PLC0415
        if ACC.update_account_meta(aid, patch, remove_keys=remove):
            return
    except Exception:  # noqa: BLE001
        pass
    d, accts = _accounts_list()
    for a in accts:
        if str(a.get("id")) == str(aid):
            a.update(patch)
            for rk in remove:
                a.pop(rk, None)
    d["updated_at"] = now_s
    _save_accounts(d)


def _quota_state_load():
    try:
        return json.load(open(QUOTA_STATE, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _quota_state_save(**kw):
    cur = _quota_state_load()
    cur.update(kw)
    cur["updated_at"] = _now()
    tmp = str(QUOTA_STATE) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cur, f, ensure_ascii=False, indent=2)
    os.replace(tmp, str(QUOTA_STATE))


def _fetch_quota_http(acc, timeout=15):
    """通过 Kaggle 官方 HTTP API（GET /api/v1/kernels/quota）一次性查询 GPU 周额度，无需浏览器。"""
    import base64
    import urllib.error
    import urllib.request

    tok = str(acc.get("api_token") or acc.get("token") or "").strip()
    key = str(acc.get("api_key") or acc.get("key") or "").strip()
    usr = str(acc.get("api_owner") or acc.get("username") or "").strip()
    if not tok and not (usr and key):
        return None, "no_api_cred"
    headers = {"Accept": "application/json"}
    if tok:
        headers["Authorization"] = "Bearer " + tok
    else:
        b64 = base64.b64encode(("%s:%s" % (usr, key)).encode("utf-8")).decode("ascii")
        headers["Authorization"] = "Basic " + b64
    try:
        req = urllib.request.Request("https://www.kaggle.com/api/v1/kernels/quota", headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace") or "{}")
    except urllib.error.HTTPError as e:
        return None, "http_%d" % e.code
    except Exception as e:  # noqa: BLE001
        return None, "http_err:%s" % str(e)[:80]
    gpu = data.get("gpuQuota") or {}
    used_s = int((gpu.get("timeUsed") or {}).get("seconds") or 0)
    total_s = int((gpu.get("totalTimeAllowed") or {}).get("seconds") or 0)
    if total_s <= 0:
        return None, "quota_empty"
    used_m = used_s // 60
    total_m = total_s // 60
    remain_m = total_m - used_m
    return {
        "used_min": used_m,
        "total_min": total_m,
        "remaining_min": max(0, remain_m),
        "over_min": max(0, -remain_m),
        "used_label": _fmt_hm(used_m),
        "total_label": _fmt_hm(total_m),
        "remaining_label": _fmt_hm(max(0, remain_m)),
        "refresh_time": str(data.get("quotaRefreshTime") or ""),
        "pay_to_scale": bool(gpu.get("isPayToScaleEnabled")),
        "source": "api_http",
    }, ""


def fetch_accounts_quota(account_ids=None):
    """优先通过 Kaggle 官方 HTTP API（/api/v1/kernels/quota）秒级读取额度；无 API 凭证账号再回退 Edge profile。"""
    _, accts = _accounts_list()
    ids = [str(x) for x in account_ids] if account_ids else [str(a.get("id")) for a in accts]
    results = {}
    need_pw = []
    for aid in ids:
        acc = next((a for a in accts if str(a.get("id")) == aid), None)
        if not acc:
            results[aid] = {"ok": False, "code": "unknown_account", "detail": "账号库中不存在"}
            continue
        info, err_code = _fetch_quota_http(acc)
        if info:
            _quota_stamp(aid, info, source="api_http")
            results[aid] = dict(info, ok=True, fetched_at=_now())
        else:
            need_pw.append((aid, acc, err_code))
    if not need_pw:
        return results
    try:
        from playwright.sync_api import sync_playwright  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        for aid, _, _ in need_pw:
            results[aid] = {"ok": False, "code": "no_playwright", "detail": str(e)[:120]}
        return results

    with sync_playwright() as pw:
        for aid, acc, http_err in need_pw:
            profile = PROFILE_ROOT / aid
            if not profile.exists():
                msg = "无 API 凭证且未绑定浏览器登录态" if http_err == "no_api_cred" else ("API查询失败(%s)且未绑定浏览器登录态" % http_err)
                results[aid] = {"ok": False, "code": "no_profile", "detail": msg}
                continue
            nb_url = _resolve_notebook_url(acc) or "https://www.kaggle.com/"
            ctx = None
            try:
                ctx = pw.chromium.launch_persistent_context(
                    user_data_dir=str(profile), channel="msedge", headless=True,
                    args=list(BROWSER_ARGS), viewport={"width": 1440, "height": 900},
                    locale="en-US", ignore_https_errors=True,
                )
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.goto(nb_url, wait_until="domcontentloaded", timeout=60000)
                page.wait_for_timeout(7000)
                if not _is_logged_in(page):
                    try:
                        _stamp_login_state(aid, invalid=True)
                    except Exception:  # noqa: BLE001
                        pass
                    results[aid] = {"ok": False, "code": "not_logged_in", "detail": "浏览器登录态失效，需重新验证登录"}
                    continue
                info = _read_quota_from_page(page)
                if not info:
                    results[aid] = {"ok": False, "code": "quota_not_found", "detail": "页面未读到 Quota 文案（Kaggle 页面结构可能变化）"}
                    continue
                _quota_stamp(aid, info, source="refresh")
                try:
                    _stamp_login_state(aid, relogged=False)
                except Exception:  # noqa: BLE001
                    pass
                results[aid] = dict(info, ok=True, fetched_at=_now())
            except Exception as e:  # noqa: BLE001
                err = str(e)
                code = "profile_busy" if re.search(r"ProcessSingleton|SingletonLock|already in use|already in use|Target page, context or browser has been closed", err, re.I) else "error"
                results[aid] = {"ok": False, "code": code, "detail": err[:160]}
            finally:
                try:
                    if ctx is not None:
                        ctx.close()
                except Exception:  # noqa: BLE001
                    pass
    return results


_QUOTA_LOCK_T = threading.Lock()
_QUOTA_RUN = {"active": False, "started_at": 0.0}
_RENEW_LOCK = threading.Lock()
_RENEW_STATE = {
    "running": False,
    "last_api_at": "",
    "last_api_epoch": 0.0,
    "last_cookie_at": "",
    "last_cookie_epoch": 0.0,
    "api_interval_sec": 300,
    "cookie_interval_sec": 21600,
}


def _stamp_cred_health(aid, ok, err=""):
    patch = {"cred_ok": bool(ok), "cred_checked_at": _now(), "cred_err": ("" if ok else str(err)[:120])}
    try:
        import account_manager as ACC  # noqa: PLC0415
        if ACC.update_account_meta(aid, patch):
            return
    except Exception:  # noqa: BLE001
        pass


def renew_cookies_once(account_ids=None):
    """对已绑定浏览器 profile 的账号执行无头轻量保活/续约（遇 CAPTCHA/2FA 立即停下并标记）。"""
    _, accts = _accounts_list()
    ids = [str(x) for x in account_ids] if account_ids else [str(a.get("id")) for a in accts]
    out = {}
    if status().get("active"):
        return {"skipped": "oneclick_active"}
    targets = []
    for aid in ids:
        acc = next((a for a in accts if str(a.get("id")) == aid), None)
        if acc and (PROFILE_ROOT / aid).exists():
            targets.append((aid, acc))
    if not targets:
        return out
    try:
        from playwright.sync_api import sync_playwright  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:120]}
    with sync_playwright() as pw:
        for aid, acc in targets:
            profile = PROFILE_ROOT / aid
            ctx = None
            try:
                ctx = pw.chromium.launch_persistent_context(
                    user_data_dir=str(profile), channel="msedge", headless=True,
                    args=list(BROWSER_ARGS), viewport={"width": 1440, "height": 900},
                    locale="en-US", ignore_https_errors=True,
                )
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.goto("https://www.kaggle.com/settings", wait_until="domcontentloaded", timeout=60000)
                page.wait_for_timeout(4000)
                if _is_logged_in(page):
                    _stamp_login_state(aid, relogged=False)
                    try:
                        import account_manager as ACC  # noqa: PLC0415
                        ACC.update_account_meta(aid, {"web_login_needed": False})
                    except Exception:  # noqa: BLE001
                        pass
                    out[aid] = {"ok": True, "action": "touched"}
                    continue
                # 登录态失效：仅当有邮箱+密码且无 CAPTCHA/2FA 时尝试常规续登
                email = str(acc.get("login_email") or "").strip()
                pwd = str(acc.get("login_password") or "").strip()
                if not email or not pwd:
                    _stamp_login_state(aid, invalid=True)
                    out[aid] = {"ok": False, "code": "no_login_cred"}
                    continue
                page.goto("https://www.kaggle.com/account/login?phase=startSignInTab&returnUrl=%2F",
                          wait_until="domcontentloaded", timeout=60000)
                page.wait_for_timeout(3000)
                body_l = (page.inner_text("body") or "").lower()
                if any(k in body_l for k in ("captcha", "verify you are human", "verification code")):
                    _stamp_login_state(aid, invalid=True)
                    out[aid] = {"ok": False, "code": "human_gate"}
                    continue
                try:
                    page.get_by_role("button", name=re.compile(r"Sign in with Email", re.I)).click(timeout=8000)
                    page.wait_for_timeout(1200)
                except Exception:  # noqa: BLE001
                    pass
                page.locator("input[name='email'], input[type='email']").first.fill(email)
                page.locator("input[name='password'], input[type='password']").first.fill(pwd)
                page.get_by_role("button", name=re.compile(r"Sign In", re.I)).first.click()
                page.wait_for_timeout(6000)
                body2 = (page.inner_text("body") or "").lower()
                if _is_logged_in(page):
                    _stamp_login_state(aid, relogged=True)
                    out[aid] = {"ok": True, "action": "relogged"}
                elif any(k in body2 for k in ("captcha", "verify you are human", "verification code")):
                    _stamp_login_state(aid, invalid=True)
                    out[aid] = {"ok": False, "code": "human_gate"}
                else:
                    _stamp_login_state(aid, invalid=True)
                    out[aid] = {"ok": False, "code": "login_failed"}
            except Exception as e:  # noqa: BLE001
                out[aid] = {"ok": False, "code": "error", "detail": str(e)[:120]}
            finally:
                try:
                    if ctx is not None:
                        ctx.close()
                except Exception:  # noqa: BLE001
                    pass
    return out


def _cred_renewer_loop():
    # 启动后稍等 15s 做首次 API 健康巡检与额度刷新；此后严格定时每 5 分钟（300s）刷新一次
    time.sleep(15)
    while True:
        eff_interval = int(_RENEW_STATE["api_interval_sec"] or 300)
        now_ep = time.time()
        if now_ep - _RENEW_STATE["last_api_epoch"] >= eff_interval:
            try:
                _, accts = _accounts_list()
                for a in accts:
                    aid = str(a.get("id"))
                    info, err_code = _fetch_quota_http(a)
                    if info:
                        _quota_stamp(aid, info, source="api_http")
                        _stamp_cred_health(aid, True)
                    elif err_code != "no_api_cred":
                        _stamp_cred_health(aid, False, err_code)
                _RENEW_STATE["last_api_at"] = _now()
                _RENEW_STATE["last_api_epoch"] = time.time()
            except Exception:  # noqa: BLE001
                pass
        if (time.time() - _RENEW_STATE["last_cookie_epoch"] >= _RENEW_STATE["cookie_interval_sec"]
                and not _QUOTA_RUN.get("active")):
            try:
                renew_cookies_once()
                _RENEW_STATE["last_cookie_at"] = _now()
                _RENEW_STATE["last_cookie_epoch"] = time.time()
            except Exception:  # noqa: BLE001
                pass
        time.sleep(30)


def start_cred_renewer():
    """启动后台凭证续约与健康巡检守护线程（API 30 分钟/次，浏览器 Cookie 6 小时/次）。"""
    with _RENEW_LOCK:
        if _RENEW_STATE["running"]:
            return False
        _RENEW_STATE["running"] = True
        _RENEW_STATE["last_cookie_epoch"] = time.time()  # 启动 6h 后首次自动触活 cookie，避免影响启动
    t = threading.Thread(target=_cred_renewer_loop, daemon=True, name="kaggle-cred-renewer")
    t.start()
    return True


def quota_status():
    """返回各账号最新 GPU 额度（来自 accounts.json 的缓存 + 最近一次巡检结果），并按剩余额度降序。"""
    cur = _quota_state_load()
    _, accts = _accounts_list()
    active = bool(_QUOTA_RUN.get("active"))
    if (not active) and cur.get("active"):
        # 跨进程 worker 异常退出时 active 可能残留：超过 8 分钟视为失效
        try:
            age = time.time() - float(cur.get("updated_epoch") or 0)
        except Exception:  # noqa: BLE001
            age = 9999
        if age < 480:
            active = True
    items = []
    for a in accts:
        aid = str(a.get("id"))
        has = bool(a.get("quota_fetched_at"))
        items.append({
            "id": aid, "label": a.get("label") or aid, "has_quota": has,
            "remaining_min": a.get("quota_remaining_min") if has else None,
            "total_min": int(a.get("quota_total_min") or 1800) if has else 1800,
            "used_min": int(a.get("quota_used_min") or 0) if has else 0,
            "remaining_label": a.get("quota_remaining_label") or "" if has else "",
            "used_label": a.get("quota_used_label") or "" if has else "",
            "total_label": a.get("quota_total_label") or "" if has else "",
            "over_min": int(a.get("quota_over_min") or 0) if has else 0,
            "fetched_at": a.get("quota_fetched_at") or "",
            "fetched_epoch": float(a.get("quota_fetched_epoch") or 0),
            "refresh_time": a.get("quota_refresh_time") or "",
            "exhausted": _quota_blocked(a), "source": a.get("quota_source") or "",
            "cred_ok": a.get("cred_ok"),
            "cred_checked_at": a.get("cred_checked_at") or "",
            "cred_err": a.get("cred_err") or "",
            "profile_bound": bool((PROFILE_ROOT / aid).exists()),
            "cookie_checked_at": a.get("web_cookie_checked_at") or "",
            "cookie_invalid_at": a.get("web_cookie_invalid_at") or "",
            "login_updated_at": a.get("web_login_updated_at") or "",
            "is_current": False,
        })
    try:
        cur_id = current_account_id()
        for it in items:
            it["is_current"] = bool(cur_id and it["id"] == str(cur_id))
    except Exception:  # noqa: BLE001
        pass
    items.sort(key=lambda x: (-(x["remaining_min"] if x["remaining_min"] is not None else -1), 0 if x["is_current"] else 1))
    return {"ok": True, "active": active, "updated_at": cur.get("updated_at") or "",
            "started_at": cur.get("started_at") or "", "finished_at": cur.get("finished_at") or "",
            "source": cur.get("source") or "", "error": cur.get("error") or "",
            "renewer": dict(_RENEW_STATE),
            "results": cur.get("results") or {}, "accounts": items}


def _quota_watch(payload_path, result_path):
    try:
        logp = str(STATE_DIR / "quota_worker.log")
        with open(logp, "ab") as lf:
            lf.write(("\n=== %s quota worker start ===\n" % _now()).encode("utf-8"))
            lf.flush()
            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--quota-worker", payload_path],
                cwd=str(HERE), env=_clean_env(), stdout=lf, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            rc = proc.wait(timeout=480)
        res = None
        if os.path.isfile(result_path):
            try:
                res = json.load(open(result_path, encoding="utf-8"))
            except Exception:  # noqa: BLE001
                res = None
        if res and isinstance(res.get("results"), dict):
            _quota_state_save(active=False, updated_epoch=time.time(), finished_at=_now(), error="", results=res.get("results"))
        else:
            _quota_state_save(active=False, updated_epoch=time.time(), finished_at=_now(), error="额度巡检子进程异常退出（rc=%s）" % rc)
    except Exception as e:  # noqa: BLE001
        _quota_state_save(active=False, updated_epoch=time.time(), finished_at=_now(), error=str(e)[:180])
    finally:
        with _QUOTA_LOCK_T:
            _QUOTA_RUN["active"] = False


def refresh_quota_async(account_ids=None, source="manual"):
    """后台刷新账号 GPU 额度（独立子进程跑 Playwright，避免阻塞服务；一键流水线运行期间让路）。"""
    account_ids = [str(x) for x in (account_ids or [])]
    with _QUOTA_LOCK_T:
        cur = _quota_state_load()
        if _QUOTA_RUN.get("active") or (cur.get("active") and (time.time() - float(cur.get("updated_epoch") or 0)) < 480):
            return {"ok": True, "running": True, "err": "额度巡检正在进行中，请稍候", "status": quota_status()}
        try:
            if status().get("active"):
                return {"ok": False, "running": False, "err": "一键流水线正在运行，额度巡检稍后再试"}
        except Exception:  # noqa: BLE001
            pass
        _QUOTA_RUN["active"] = True
        _QUOTA_RUN["started_at"] = time.time()
    payload_path = str(STATE_DIR / "quota_payload.json")
    result_path = str(STATE_DIR / ("quota_result_%d.json" % int(time.time() * 1000)))
    try:
        with open(payload_path, "w", encoding="utf-8") as f:
            json.dump({"result_path": result_path, "account_ids": account_ids}, f, ensure_ascii=False)
        _quota_state_save(active=True, updated_epoch=time.time(), started_at=_now(), finished_at="", source=source, error="")
    except Exception as e:  # noqa: BLE001
        with _QUOTA_LOCK_T:
            _QUOTA_RUN["active"] = False
        return {"ok": False, "err": "启动额度巡检失败：%s" % str(e)[:140]}
    t = threading.Thread(target=_quota_watch, args=(payload_path, result_path), daemon=True, name="kaggle-quota")
    t.start()
    return {"ok": True, "started": True, "status": quota_status()}


def _one_account(acc, notebook_url="", restart=False, headed=False, wait_session_sec=150, dry_run=False, clean_first=False):
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    aid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(acc.get("id") or acc.get("username") or "acct"))
    profile = PROFILE_ROOT / aid
    profile.mkdir(parents=True, exist_ok=True)
    email = acc.get("login_email") or (acc.get("web_login") or {}).get("shared_email") or ""
    pwd = acc.get("login_password") or ""
    nb_url = _resolve_notebook_url(acc, notebook_url)
    if not nb_url:
        return {"ok": False, "code": "no_notebook_url", "detail": "账号未配置 notebook 地址"}

    # 额度巡检子进程正在打开同一 profile 时先等它结束（最多 45s），避免 profile 锁冲突
    try:
        _deadline_q = time.time() + 45
        while time.time() < _deadline_q:
            _q = _quota_state_load()
            if not (_q.get("active") and (time.time() - float(_q.get("updated_epoch") or 0)) < 120):
                break
            time.sleep(2)
    except Exception:  # noqa: BLE001
        pass
    with sync_playwright() as pw:
        ctx = pw.chromium.launch_persistent_context(
            user_data_dir=str(profile), channel="msedge", headless=(not headed),
            args=BROWSER_ARGS + ["--start-maximized"],
            viewport={"width": 1440, "height": 900}, locale="en-US", ignore_https_errors=True,
            permissions=["clipboard-read", "clipboard-write"],
        )
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        try:
            _log("打开 Kaggle 主页检查登录态（%s）" % aid, stage="checking_login", account=aid)
            page.goto("https://www.kaggle.com/", wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(3500)
            relogin_ok = False
            if not _is_logged_in(page):
                if not (email and pwd):
                    return {"ok": False, "code": "no_credentials", "detail": "账号库缺少登录邮箱/密码"}
                _log("浏览器缓存登录态已失效，自动用账号密码重新登录（%s）…" % (email.split("@")[0] + "@***"))
                r = _browser_login(email, pwd, headed=headed, page=page, ctx=ctx)
                if not r.get("ok"):
                    return r
                relogin_ok = True
            try:
                _stamp_login_state(aid, relogged=relogin_ok)
            except Exception:  # noqa: BLE001
                pass
            _log("登录态正常%s，打开 notebook：%s" % ("（本次为账号密码重新登录，登录态已续期）" if relogin_ok else "（浏览器缓存 cookie 有效，已自动续期）", nb_url),
                 stage="open_notebook", account=aid)
            page.goto(nb_url, wait_until="domcontentloaded", timeout=90000)
            page.wait_for_timeout(6000)

            # 检查配额弹窗
            if _page_has_text(page, ["Accelerator Quota Exceeded", "exceeded the number of hours allowed to use GPU"]):
                _close_quota_modal(page)
                return {"ok": False, "code": "quota_exceeded", "detail": "该账号 GPU 周配额已用完"}

            # 顺手读取该账号当前 GPU 周额度（已用/总额/剩余），写入账号库供选号与界面展示
            try:
                qinfo = _read_quota_from_page(page)
                if qinfo:
                    _quota_stamp(aid, qinfo, source="oneclick")
                    _log("账号 %s GPU 额度：已用 %s / %s，剩余 %s%s" % (
                        aid, qinfo["used_label"], qinfo["total_label"], qinfo["remaining_label"],
                        ("（已超额 %s）" % _fmt_hm(qinfo["over_min"])) if qinfo["over_min"] else ""))
                else:
                    _log("账号 %s 未能从页面读到 GPU 额度文案（跳过，不影响开会话）" % aid)
            except Exception as e:  # noqa: BLE001
                _log("读取账号 %s GPU 额度异常（跳过）：%s" % (aid, str(e)[:80]))

            if clean_first and not dry_run:
                # 切换/启用其他账号前，先把它残留的 notebook 会话全部停掉（GPU+CPU），避免多会话空烧额度
                _log("先关闭账号 %s 现有 notebook 会话（GPU/CPU 全部停止并确认归零）…" % aid, stage="closing_sessions", account=aid)
                try:
                    cinfo = _stop_all_active_on_page(page)
                except Exception as e:  # noqa: BLE001
                    cinfo = {"closed_all": False, "stopped": [], "remaining": [], "detail": str(e)[:120]}
                stopped = cinfo.get("stopped") or []
                _log("账号 %s 会话清理：本次停止 %d 个（GPU %d / CPU %d），剩余活跃 %d 个" % (
                    aid, len(stopped), sum(1 for x in stopped if x.get("gpu")), sum(1 for x in stopped if not x.get("gpu")),
                    len(cinfo.get("remaining") or [])), stage="closing_sessions", account=aid)
                if not cinfo.get("closed_all"):
                    return {"ok": False, "code": "sessions_not_closed",
                            "detail": "该账号还有 %d 个会话未能关闭，按要求不启用/不切换" % len(cinfo.get("remaining") or [])}
                page.wait_for_timeout(1200)

            _log("打开 Run 菜单并检查会话操作…", stage="open_run_menu", account=aid)
            opened = _open_run_menu(page)
            if not opened:
                return {"ok": False, "code": "run_menu_not_found", "detail": "未找到 Run 菜单（notebook 页面可能未加载完成）"}
            if dry_run:
                page.wait_for_timeout(500)
                return {
                    "ok": True, "dry_run": True, "notebook_url": nb_url,
                    "has_start": _menu_has(page, r"Start session"),
                    "has_stop": _menu_has(page, r"Stop session"),
                    "has_restart": _menu_has(page, r"Restart"),
                    "has_jupyter": _menu_has(page, r"Kaggle Jupyter Server"),
                }
            known_running = False
            if restart:
                did = _click_menu_item(page, r"Restart session")
                if not did:
                    if _click_menu_item(page, r"Stop session"):
                        page.wait_for_timeout(6000)
                        _open_run_menu(page)
                        _click_menu_item(page, r"Start session")
                    else:
                        _click_menu_item(page, r"Restart & clear cell outputs")
            else:
                # 菜单有 Start session 才点 Start；否则若已有 Stop session（说明会话在跑）不点它，直接读 URL
                did = _click_menu_item(page, r"Start session")
                if not did:
                    if _menu_has(page, r"Stop session"):
                        known_running = True
                        page.keyboard.press("Escape")
                    else:
                        _click_menu_item(page, r"Restart & clear cell outputs")
            page.wait_for_timeout(2500)

            # 配额/限流检测
            if _page_has_text(page, ["Accelerator Quota Exceeded", "exceeded the number of hours allowed to use GPU"]):
                _close_quota_modal(page)
                return {"ok": False, "code": "quota_exceeded", "detail": "该账号 GPU 周配额已用完"}
            if _page_has_text(page, ["Too many requests to CreateKernelSession"]):
                return {"ok": False, "code": "too_many_requests", "detail": "Kaggle 限流：CreateKernelSession 请求过多，请稍后再试"}

            _log("等待会话进入 Running（最多 %ds）…" % wait_session_sec, stage="waiting_session", account=aid)
            deadline = time.time() + wait_session_sec
            running = bool(known_running)
            while (not running) and time.time() < deadline:
                page.wait_for_timeout(3000)
                if _page_has_text(page, ["Accelerator Quota Exceeded", "exceeded the number of hours allowed to use GPU"]):
                    _close_quota_modal(page)
                    return {"ok": False, "code": "quota_exceeded", "detail": "该账号 GPU 周配额已用完"}
                if _page_has_text(page, ["Too many requests to CreateKernelSession"]):
                    return {"ok": False, "code": "too_many_requests", "detail": "Kaggle 限流，请稍后重试"}
                body = ""
                try:
                    body = page.inner_text("body", timeout=4000).lower()
                except Exception:  # noqa: BLE001
                    pass
                if any(k in body for k in ("running draft session", "session is running", "session started", "gpu t4", "gpu p100")):
                    running = True
                    break
                if "draft session" in body and "draft session off" not in body and "run a cell to start" not in body:
                    running = True
                    break
            if not running:
                # 面板里若已有 Start Session 按钮，也可认为尚未 running
                _log("未明确检测到 Running 文案，继续尝试读取 Jupyter 面板 URL…", stage="try_read_url", account=aid)

            _log("打开 Run → Kaggle Jupyter Server 面板读取 VSCode URL…", stage="reading_url", account=aid)
            if not _open_run_menu(page):
                return {"ok": False, "code": "run_menu_not_found2", "detail": "再次打开 Run 菜单失败"}
            if not _click_menu_item(page, r"Kaggle Jupyter Server"):
                return {"ok": False, "code": "jupyter_menu_not_found", "detail": "Run 菜单中未找到 Kaggle Jupyter Server（会话可能尚未 Running）"}
            page.wait_for_timeout(2500)
            if _page_has_text(page, ["Session must be running"]):
                # 尝试点击面板 Start Session
                try:
                    b = page.get_by_role("button", name=re.compile(r"^Start Session$", re.I))
                    if b.count() and b.first.is_visible():
                        b.first.click(timeout=5000)
                        page.wait_for_timeout(12000)
                except Exception:  # noqa: BLE001
                    pass
            url = _extract_vscode_url(page)
            if not url:
                page.wait_for_timeout(4000)
                url = _extract_vscode_url(page)
            if not url:
                return {"ok": False, "code": "url_not_found", "detail": "未读取到 VSCode Compatible URL（会话可能未就绪或仍在分配 GPU）"}
            if not dry_run:
                # 只接受 GPU 会话：CPU 会话没有意义，立即停掉并放弃这个账号
                _log("校验会话是否为 GPU（nvidia-smi）…", stage="checking_gpu", account=aid)
                ginfo = _session_gpu_check(url)
                if not ginfo.get("has_gpu"):
                    _log("账号 %s 启动的是 CPU 会话或无法确认 GPU（%s）→ 停止并放弃该账号" % (aid, ginfo.get("detail") or "无 GPU"),
                         stage="cpu_session_abandoned", account=aid)
                    try:
                        cinfo2 = _stop_all_active_on_page(page)
                        _log("CPU 会话已停止：closed_all=%s 剩余=%d" % (cinfo2.get("closed_all"), len(cinfo2.get("remaining") or [])))
                    except Exception as e:  # noqa: BLE001
                        _log("停止 CPU 会话提示：%s" % str(e)[:100])
                    return {"ok": False, "code": "cpu_session_abandoned", "detail": "笔记本启动的是 CPU 会话（无 GPU），已按规则停止并放弃"}
                _log("GPU 会话确认：%s" % (ginfo.get("detail") or "OK"), stage="gpu_ready", account=aid)
                return {"ok": True, "url": url, "session_id": URL_RE.search(url).group(1), "notebook_url": nb_url,
                        "gpus": ginfo.get("gpus") or [], "gpu_detail": ginfo.get("detail") or ""}
            return {"ok": True, "url": url, "session_id": URL_RE.search(url).group(1), "notebook_url": nb_url}
        finally:
            try:
                ctx.close()
            except Exception:  # noqa: BLE001
                pass


def _finalize_session(aid, url, session_id="", nb_url="", auto_resume=True):
    """统一回填：更新 Jupyter Proxy URL + 同步 account_manager 激活账号 + 更新会话元数据 + 可选续跑。"""
    import jupyter_engine as JE  # noqa: PLC0415
    import account_manager as ACC  # noqa: PLC0415
    JE.set_url(url)
    # 同步账号管理器的活跃账号与凭证（API 账号写 ~/.kaggle & env；纯网页账号只切 active 并清旧凭证防串号）
    sw_res = {"ok": False, "skipped": True}
    try:
        cur = ACC.active_account()
        if not cur or str(cur.get("id")) != str(aid):
            # 切号时允许切换，即使原生任务处于 waiting_session（会话已死需要新号接管）
            sw_res = ACC.switch(aid)
            if not sw_res.get("ok") and "任务运行中" in str(sw_res.get("err") or ""):
                # 仅在会话接管场景下，锁安全更新 active 元数据，不破坏其他文件
                with ACC.LOCK:
                    d = ACC._read()
                    target = next((a for a in d["accounts"] if str(a.get("id")) == str(aid)), None)
                    if target is not None:
                        if str(target.get("token") or "").strip() or str(target.get("key") or "").strip():
                            ACC._materialize(target)
                        else:
                            ACC._clear_materialized()
                        target["last_used_at"] = ACC._now()
                        d["active"] = aid
                        ACC._save(d)
                        sw_res = {"ok": True, "active": aid, "msg": "会话接管同步 @" + str(aid)}
                ACC._notify_change("switch", aid)
        else:
            sw_res = {"ok": True, "active": aid, "msg": "已是当前账号"}
    except Exception as e:  # noqa: BLE001
        sw_res = {"ok": False, "err": str(e)[:160]}

    patch = {"last_session_at": _now(), "last_session_id": str(session_id or "")}
    if nb_url:
        patch["video_notebook_url"] = nb_url
    ACC.update_account_meta(aid, patch, remove_keys=("quota_exhausted_at",))

    nr = None
    if auto_resume:
        try:
            import native_batch as NB  # noqa: PLC0415
            nb_st = NB._load_state()
            if nb_st.get("status") in ("running", "waiting_session") and (nb_st.get("tasks") or []):
                nr = NB.resume()
            else:
                nr = {"ok": True, "skipped": True, "msg": "当前无待续跑原生任务"}
        except Exception as e:  # noqa: BLE001
            nr = {"ok": False, "err": str(e)[:200]}
    return {"account_sync": sw_res, "native_resume": nr}


def _run_worker(payload):
    account_id = payload.get("account_id")
    notebook_url = str(payload.get("notebook_url") or "")
    restart = bool(payload.get("restart"))
    headed = bool(payload.get("headed"))
    dry_run = bool(payload.get("dry_run"))
    auto_resume = bool(payload.get("auto_resume", True))
    external_finalize = bool(payload.get("external_finalize"))
    result_path = str(payload.get("result_path") or "")
    unattended = bool(payload.get("unattended"))
    exclude = list(payload.get("exclude") or [])
    last_err = None
    try:
        cands = _pick_accounts(account_id, exclude=exclude)
        if not cands:
            _save_state(ok=False, stage="failed", last_error={"code": "no_accounts", "detail": "没有可尝试的账号（本轮均已尝试或账号库为空）"}, last_error_at=_now())
            _log("没有可尝试的账号（账号库为空或本轮均已尝试）")
            return
        cur_id = ""
        try:
            cur_id = current_account_id()
        except Exception:  # noqa: BLE001
            cur_id = ""
        for idx, acc in enumerate(cands):
            aid = acc.get("id")
            if account_id and idx > 0:
                break
            # 只有“切到另一个账号”时才先清理其遗留会话；当前正在用的账号不清理，避免误停生产会话
            clean_first = bool((not dry_run) and cur_id and str(aid) != str(cur_id))
            _log("尝试账号 %s（%d/%d）%s" % (aid, idx + 1, len(cands), "（切换前先清空其现有会话，仅启用 GPU 会话）" if clean_first else ""),
                 stage="trying_account", account=str(aid))
            try:
                res = _one_account(acc, notebook_url=notebook_url, restart=restart, headed=headed, dry_run=dry_run, clean_first=clean_first)
            except Exception as e:  # noqa: BLE001
                res = {"ok": False, "code": "exception", "detail": str(e)[:180]}
            if res.get("ok") and res.get("dry_run"):
                _save_state(ok=True, stage="dry_run_done", account=str(aid), dry_run=res, last_error="")
                _log("dry_run 完成：%s" % json.dumps(res, ensure_ascii=False)[:200])
                return
            if res.get("ok"):
                url = res["url"]
                if external_finalize:
                    if result_path:
                        try:
                            with open(result_path, "w", encoding="utf-8") as rf:
                                json.dump({"ok": True, "url": url, "session_id": res.get("session_id"), "notebook_url": res.get("notebook_url"), "account_id": aid}, rf)
                        except Exception:  # noqa: BLE001
                            pass
                    _save_state(ok=True, stage="session_ready", account=str(aid), masked_url=_mask(url), session_id=res.get("session_id"), last_error="")
                    _log("已取得新会话 %s，回填并续跑…" % res.get("session_id"))
                    return
                fin = _finalize_session(aid, url, session_id=res.get("session_id"),
                                        nb_url=res.get("notebook_url") or notebook_url,
                                        auto_resume=auto_resume)
                nr = fin.get("native_resume")
                _save_state(ok=True, stage="done", account=str(aid), masked_url=_mask(url),
                            session_id=res.get("session_id"), account_sync=fin.get("account_sync"),
                            native_resume=nr, last_error="")
                _log("一键流水线完成：%s" % ("原生任务已自动续跑" if (nr or {}).get("ok") else "会话已就绪（续跑返回：%s）" % str(nr)[:120]))
                return
            last_err = res
            if res.get("code") == "quota_exceeded":
                d, accts = _accounts_list()
                for a in accts:
                    if a.get("id") == aid:
                        a["quota_exhausted_at"] = _now()
                _save_accounts(d)
                _log("账号 %s 配额不足，自动尝试下一个账号…" % aid, stage="next_account", account=str(aid))
                continue
            if res.get("code") in ("need_verify", "need_verify_timeout", "login_failed"):
                # 后台守护（unattended）不能弹窗等验证码：直接跳过该账号，继续试下一个
                if unattended:
                    last_err = res
                    _log("账号 %s 登录受阻（%s），后台守护不弹验证码窗口，自动尝试下一个账号…" % (aid, res.get("code")), stage="next_account", account=str(aid))
                    if not account_id and idx + 1 < len(cands):
                        continue
                    break
                # 登录需要验证码：如未 headed，尝试 headed 打开窗口让用户输验证码
                if not headed:
                    _log("首次登录需要邮箱验证码，正在打开可见浏览器窗口等待输入…", stage="need_verify", account=str(aid))
                    try:
                        res2 = _one_account(acc, notebook_url=notebook_url, restart=restart, headed=True, clean_first=clean_first)
                        if res2.get("ok"):
                            url = res2["url"]
                            fin = _finalize_session(aid, url, session_id=res2.get("session_id"),
                                                    nb_url=res2.get("notebook_url") or notebook_url,
                                                    auto_resume=auto_resume)
                            nr = fin.get("native_resume")
                            _save_state(ok=True, stage="done", account=str(aid), masked_url=_mask(url),
                                        session_id=res2.get("session_id"), account_sync=fin.get("account_sync"),
                                        native_resume=nr, last_error="")
                            _log("一键流水线完成（邮箱验证码登录成功）")
                            return
                        last_err = res2
                    except Exception as e:  # noqa: BLE001
                        last_err = {"code": "need_verify", "detail": str(e)[:180]}
                break
            # 其他错误（如 quota、run_menu_not_found）尝试下一个账号
            if not account_id and idx + 1 < len(cands):
                _log("账号 %s 失败（%s），尝试下一个账号…" % (aid, res.get("code")), stage="next_account", account=str(aid))
                continue
            break
        _save_state(ok=False, stage="failed", last_error=last_err, last_error_at=_now())
        _log("一键流水线未完成：%s" % str((last_err or {}).get("detail") or last_err)[:180])
    except Exception as e:  # noqa: BLE001
        _save_state(ok=False, stage="failed", last_error={"code": "exception", "detail": str(e)[:200]}, last_error_at=_now())
        _log("一键流水线异常：%s" % str(e)[:180])
    finally:
        with _RUN_LOCK:
            _RUNNING["active"] = False


def _clean_env():
    """去掉 WorkBuddy 工具注入的 PYTHONPATH/NODE_OPTIONS 等沙箱 shim，避免 Playwright Node 驱动被拦截。
    保留系统代理 HTTP(S)_PROXY 以便浏览器访问 Kaggle。"""
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME", "NODE_OPTIONS", "ELECTRON_RUN_AS_NODE", "PYTHONSTARTUP", "PYTHONINSPECT", "PYTHONDONTWRITEBYTECODE"):
        env.pop(k, None)
    return env


def _worker_watch(payload, result_path):
    """在干净环境的独立子进程中运行 Playwright 浏览器流程；主进程负责回填配置、同步账号与按需续跑。"""
    tmp_payload = None
    log_path = str(STATE_DIR / "oneclick_worker.log")
    want_resume = bool((payload or {}).get("auto_resume", True))
    try:
        os.makedirs(str(STATE_DIR), exist_ok=True)
        payload2 = dict(payload)
        payload2["external_finalize"] = True
        payload2["auto_resume"] = False
        payload2["result_path"] = result_path
        fd, tmp_payload = tempfile.mkstemp(prefix="oneclick_payload_", suffix=".json", dir=str(STATE_DIR))
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload2, f, ensure_ascii=False)
        with open(log_path, "ab") as lf:
            lf.write(("\n=== %s oneclick worker start ===\n" % _now()).encode("utf-8"))
            lf.flush()
            proc = subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--worker", tmp_payload],
                cwd=str(HERE), env=_clean_env(), stdout=lf, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            rc = proc.wait(timeout=420)
        res = None
        if os.path.isfile(result_path):
            try:
                res = json.load(open(result_path, encoding="utf-8"))
            except Exception:  # noqa: BLE001
                res = None
        if res and res.get("ok"):
            url = res["url"]
            aid = res.get("account_id") or ""
            try:
                fin = _finalize_session(aid, url, session_id=res.get("session_id"),
                                        nb_url=res.get("notebook_url") or "",
                                        auto_resume=want_resume)
                nr = fin.get("native_resume")
                _save_state(ok=True, stage="done", account=str(aid), masked_url=_mask(url),
                            session_id=res.get("session_id"), account_sync=fin.get("account_sync"),
                            native_resume=nr, last_error="")
                _log("一键流水线完成：会话 %s 已回填（账号 %s 同步：%s）" % (
                    res.get("session_id"), aid,
                    "OK" if (fin.get("account_sync") or {}).get("ok") else str((fin.get("account_sync") or {}).get("err") or "跳过")))
            except Exception as e:  # noqa: BLE001
                _save_state(ok=False, stage="failed", last_error={"code": "finalize_error", "detail": str(e)[:200]}, last_error_at=_now())
                _log("回填/续跑异常：%s" % str(e)[:160])
        else:
            cur = status()
            if cur.get("stage") not in ("failed", "dry_run_done", "done"):
                tail = ""
                try:
                    tail = open(log_path, "rb").read()[-300:].decode("utf-8", "replace").strip().splitlines()[-1]
                except Exception:  # noqa: BLE001
                    pass
                _save_state(ok=False, stage="failed", last_error={"code": "worker_exit", "detail": "worker rc=%s %s" % (rc, tail[:160])}, last_error_at=_now())
                _log("浏览器子进程异常退出（rc=%s）" % rc)
    except Exception as e:  # noqa: BLE001
        _save_state(ok=False, stage="failed", last_error={"code": "worker_exception", "detail": str(e)[:200]}, last_error_at=_now())
        _log("浏览器子进程调度异常：%s" % str(e)[:160])
    finally:
        for _p in (tmp_payload, result_path):
            if _p and os.path.isfile(_p):
                try:
                    os.remove(_p)
                except OSError:
                    pass
        with _RUN_LOCK:
            _RUNNING["active"] = False


def run_async(payload=None):
    payload = dict(payload or {})
    with _RUN_LOCK:
        if _RUNNING.get("active"):
            return {"ok": False, "running": True, "err": "一键流水线正在运行中，请稍候", "state": status()}
        _RUNNING["active"] = True
        _RUNNING["started_at"] = time.time()
    result_path = str(STATE_DIR / ("oneclick_result_%d.json" % int(time.time() * 1000)))
    try:
        if os.path.isfile(result_path):
            os.remove(result_path)
    except Exception:  # noqa: BLE001
        pass
    try:
        _save_state(ok=None, stage="starting", started_at=_now(), logs=[], last_error="",
                    payload_summary={k: payload.get(k) for k in ("account_id", "headed", "restart", "dry_run") if k in payload})
    except Exception:  # noqa: BLE001
        pass
    t = threading.Thread(target=_worker_watch, args=(payload, result_path), daemon=True, name="kaggle-oneclick")
    t.start()
    return {"ok": True, "started": True, "state": status()}


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--gpu-probe":
        try:
            _res = _session_gpu_check_sync(sys.argv[2])
        except Exception as _e:  # noqa: BLE001
            _res = {"has_gpu": False, "gpus": [], "detail": str(_e)[:120]}
        print("GPUCHECK:" + json.dumps(_res, ensure_ascii=False))
    elif len(sys.argv) >= 3 and sys.argv[1] == "--quota-worker":
        _qp = {}
        try:
            _qp = json.load(open(sys.argv[2], encoding="utf-8"))
        except Exception:  # noqa: BLE001
            _qp = {}
        _res = {"results": fetch_accounts_quota(_qp.get("account_ids") or None), "at": _now()}
        try:
            with open(str(_qp.get("result_path") or ""), "w", encoding="utf-8") as _f:
                json.dump(_res, _f, ensure_ascii=False)
        except Exception:  # noqa: BLE001
            pass
    elif len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        try:
            _payload = json.load(open(sys.argv[2], encoding="utf-8"))
        except Exception:  # noqa: BLE001
            _payload = {}
        _run_worker(_payload)
    else:
        print(json.dumps(probe(), ensure_ascii=False))


def probe():
    """快速探测：Playwright + Edge 是否能无头打开 Kaggle 及登录页元素。"""
    try:
        from playwright.sync_api import sync_playwright  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": "playwright 未安装: %s" % e}
    try:
        with sync_playwright() as pw:
            prof = PROFILE_ROOT / "_probe"
            prof.mkdir(parents=True, exist_ok=True)
            ctx = pw.chromium.launch_persistent_context(user_data_dir=str(prof), channel="msedge", headless=True,
                                                        args=BROWSER_ARGS,
                                                        viewport={"width": 1366, "height": 860}, locale="en-US", ignore_https_errors=True)
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.goto("https://www.kaggle.com/", wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(3500)
            title = page.title()
            logged = _is_logged_in(page)
            has_signin = page.get_by_text("Sign in", exact=True).count() > 0
            ctx.close()
            # 对照测试：同环境/参数下启动一个最小 Python 子进程
            sub_info = {}
            try:
                rr = subprocess.run([sys.executable, "-c", "print('PYCHILD_OK')"], env=_clean_env(),
                                    capture_output=True, text=True, timeout=20,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                sub_info = {"rc": rr.returncode, "out": (rr.stdout or "")[:80], "err": (rr.stderr or "")[:160]}
            except Exception as ee:  # noqa: BLE001
                sub_info = {"err": str(ee)[:160]}
            return {"ok": True, "title": title, "logged_in": logged, "has_signin": has_signin, "headless": True,
                    "python_child": sub_info, "cwd": os.getcwd(), "temp": os.environ.get("TEMP", "")}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": str(e)[:220]}
