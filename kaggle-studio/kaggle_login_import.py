# -*- coding: utf-8 -*-
"""Kaggle 账号密码自动登录导入器（支持邮箱/2FA 验证码交互 + 自动生成 API Token + 持久化保活）。

安全约束：
- 仅用于用户输入自有账号密码登录；若遇 CAPTCHA / 人机验证立即停下并提示人工完成，绝不绕过。
- 内存中与接口返回严禁泄露明文密码、验证码、邮箱或 API Token。
- 登录后将浏览器 profile 存入 STATE_DIR/edge_profiles/<username>，自动纳入 cred_renewer 持续保活。
"""
import json
import os
import queue
import re
import shutil
import threading
import time
import uuid

import account_manager as ACC
import kaggle_session_oneclick as SO

_LOCK = threading.Lock()
_SESS = {
    "id": "",
    "state": "idle",        # idle / logging_in / need_code / finalizing / done / captcha_required / failed / cancelled
    "msg": "",
    "account_id": "",
    "has_token": False,
    "remaining_label": "",
    "started_at": 0.0,
    "updated_at": 0.0,
}
_CODE_Q = None
_CANCEL_EVT = None
_ACTIVE_THREAD = None


def _set(**kw):
    with _LOCK:
        _SESS.update(kw)
        _SESS["updated_at"] = time.time()


def _has_captcha(txt):
    low = (txt or "").lower()
    return any(k in low for k in (
        "verify you are human", "i'm not a robot", "recaptcha", "hcaptcha",
        "cloudflare turnstile", "security check", "captcha",
    ))


def _needs_code(page, txt):
    low = (txt or "").lower()
    if any(k in low for k in (
        "verification code", "enter the code", "check your email", "6-digit",
        "one-time", "two-factor", "authenticator", "sent a code", "confirm your email",
    )):
        return True
    try:
        for inp in page.locator("input").all():
            if not inp.is_visible():
                continue
            hint = " ".join(str(inp.get_attribute(k) or "") for k in ("name", "id", "placeholder", "aria-label", "autocomplete")).lower()
            if any(w in hint for w in ("code", "otp", "token", "one-time-code")):
                return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _discover_username(page):
    """登录后从个人页/设置页识别真实 Kaggle username。"""
    try:
        href = page.evaluate("""() => {
            const links = Array.from(document.querySelectorAll('a[href]'));
            for (const a of links) {
                const t = (a.innerText || '').trim();
                const h = a.getAttribute('href') || '';
                if (/Your profile/i.test(t) && /^\\/[A-Za-z0-9_-]{3,40}\\/?$/.test(h)) {
                    return h.replace(/\\//g, '');
                }
            }
            return '';
        }""")
        if href and re.fullmatch(r"[A-Za-z0-9_-]{2,40}", href):
            return href
    except Exception:  # noqa: BLE001
        pass
    try:
        page.goto("https://www.kaggle.com/", wait_until="domcontentloaded", timeout=45000)
        page.wait_for_timeout(2500)
        href = page.evaluate("""() => {
            const links = Array.from(document.querySelectorAll('a[href]'));
            for (const a of links) {
                const t = (a.innerText || '').trim();
                const h = a.getAttribute('href') || '';
                if (/Your profile/i.test(t) && /^\\/[A-Za-z0-9_-]{3,40}\\/?$/.test(h)) {
                    return h.replace(/\\//g, '');
                }
            }
            return '';
        }""")
        if href and re.fullmatch(r"[A-Za-z0-9_-]{2,40}", href):
            return href
    except Exception:  # noqa: BLE001
        pass
    try:
        m = re.search(r"Welcome,\s*([A-Za-z0-9_-]{2,40})", page.inner_text("body") or "")
        if m:
            return m.group(1)
    except Exception:  # noqa: BLE001
        pass
    return ""


def _try_create_token(page, password):
    """在已登录会话下尝试新建一个 KGAT_ API Token（不吊销任何旧令牌）。"""
    try:
        page.goto("https://www.kaggle.com/settings/api", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(4000)
        btn = page.get_by_role("button", name=re.compile(r"Generate New Token", re.I))
        if btn.count() == 0:
            return ""
        btn.first.click()
        page.wait_for_timeout(2500)
        txt = page.inner_text("body") or ""
        if _has_captcha(txt):
            return ""
        m = re.search(r"(KGAT_[A-Za-z0-9_-]{16,})", txt)
        if m:
            return m.group(1)
        dlg = page.locator("[role='dialog']")
        scope = dlg if dlg.count() > 0 else page
        for inp in scope.locator("input").all():
            try:
                if not inp.is_visible():
                    continue
                tp = (inp.get_attribute("type") or "text").lower()
                ph = (inp.get_attribute("placeholder") or "").lower()
                if tp == "password":
                    inp.fill(password)
                elif tp in ("text", "") and ("search" not in ph):
                    inp.fill("shortdrama-studio")
            except Exception:  # noqa: BLE001
                pass
        for name in (r"^Generate$", r"^Create$", r"^Confirm$", r"^Continue$"):
            gb = scope.get_by_role("button", name=re.compile(name, re.I))
            if gb.count() > 0 and gb.first.is_visible():
                gb.first.click()
                page.wait_for_timeout(4000)
                break
        txt2 = page.inner_text("body") or ""
        m = re.search(r"(KGAT_[A-Za-z0-9_-]{16,})", txt2)
        if m:
            return m.group(1)
        for inp in page.locator("input, textarea").all():
            try:
                mm = re.search(r"(KGAT_[A-Za-z0-9_-]{16,})", inp.input_value() or "")
                if mm:
                    return mm.group(1)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        return ""
    return ""


def _fill_code_and_submit(page, code):
    filled = False
    for sel in (
        "input[autocomplete='one-time-code']",
        "input[name*='code' i]",
        "input[placeholder*='code' i]",
        "input[inputmode='numeric']",
        "input[type='text']",
    ):
        loc = page.locator(sel)
        for i in range(loc.count()):
            el = loc.nth(i)
            try:
                if not el.is_visible():
                    continue
                ph = (el.get_attribute("placeholder") or "").lower()
                if "search" in ph or "email" in ph:
                    continue
                el.fill(code)
                filled = True
                break
            except Exception:  # noqa: BLE001
                continue
        if filled:
            break
    if not filled:
        return False
    for nm in (r"Verify", r"Submit", r"Continue", r"Confirm", r"Sign In", r"Next"):
        b = page.get_by_role("button", name=re.compile(nm, re.I))
        for i in range(b.count()):
            try:
                if b.nth(i).is_visible():
                    b.nth(i).click()
                    return True
            except Exception:  # noqa: BLE001
                continue
    try:
        page.keyboard.press("Enter")
        return True
    except Exception:  # noqa: BLE001
        return False


def _move_profile(tmp_dir, username):
    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", username)
    dst = os.path.join(str(SO.PROFILE_ROOT), safe_id)
    if os.path.isdir(dst):
        bak = dst + ".bak_%d" % int(time.time())
        try:
            os.replace(dst, bak)
        except Exception:  # noqa: BLE001
            shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(tmp_dir, dst)
    return dst


def _worker(sid, email, password, label, code_q, cancel_evt):
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    tmp_dir = os.path.join(str(SO.PROFILE_ROOT), "_import_tmp")
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    ctx = None
    logged_ok = False
    username = ""
    tok = ""
    try:
        _set(state="logging_in", msg="正在打开 Kaggle 登录页…")
        with sync_playwright() as pw:
            ctx = pw.chromium.launch_persistent_context(
                user_data_dir=tmp_dir, channel="msedge", headless=True,
                args=list(SO.BROWSER_ARGS), viewport={"width": 1440, "height": 900},
                locale="en-US", ignore_https_errors=True,
            )
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            page.goto("https://www.kaggle.com/account/login?phase=startSignInTab&returnUrl=%2F",
                      wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(3500)
            if cancel_evt.is_set():
                _set(state="cancelled", msg="已取消")
                return
            txt0 = page.inner_text("body") or ""
            if _has_captcha(txt0):
                _set(state="captcha_required", msg="检测到人机验证，请手动在浏览器完成登录")
                return

            try:
                page.get_by_role("button", name=re.compile(r"Sign in with Email", re.I)).click(timeout=8000)
                page.wait_for_timeout(1500)
            except Exception:  # noqa: BLE001
                pass
            page.locator("input[name='email'], input[type='email']").first.fill(email)
            page.locator("input[name='password'], input[type='password']").first.fill(password)
            page.get_by_role("button", name=re.compile(r"Sign In", re.I)).first.click()
            page.wait_for_timeout(5500)

            for attempt in range(4):
                if cancel_evt.is_set():
                    _set(state="cancelled", msg="已取消")
                    return
                if SO._is_logged_in(page):
                    logged_ok = True
                    break
                cur_txt = page.inner_text("body") or ""
                if _has_captcha(cur_txt):
                    _set(state="captcha_required", msg="检测到人机验证，请手动在浏览器完成登录")
                    return
                if _needs_code(page, cur_txt):
                    prompt_msg = "请输入发送到账号邮箱/验证器的验证码" if attempt == 0 else "验证码未通过，请重新输入"
                    _set(state="need_code", msg=prompt_msg)
                    code = None
                    deadline = time.time() + 300
                    while time.time() < deadline:
                        if cancel_evt.is_set():
                            _set(state="cancelled", msg="已取消")
                            return
                        try:
                            code = code_q.get(timeout=1.0)
                            break
                        except queue.Empty:
                            continue
                    if not code:
                        _set(state="failed", msg="等待验证码超时（5 分钟）")
                        return
                    _set(state="logging_in", msg="正在校验验证码…")
                    if not _fill_code_and_submit(page, code):
                        _set(state="failed", msg="未找到验证码输入框，请重试")
                        return
                    page.wait_for_timeout(5500)
                    continue
                low = cur_txt.lower()
                if any(k in low for k in ("incorrect", "wrong password", "invalid email", "unable to sign in", "couldn't sign in")):
                    _set(state="failed", msg="账号或密码错误，无法登录")
                    return
                page.wait_for_timeout(2000)

            if not logged_ok and SO._is_logged_in(page):
                logged_ok = True
            if not logged_ok:
                _set(state="failed", msg="未能完成登录（请检查密码或是否需要人工验证）")
                return

            _set(state="finalizing", msg="登录成功，正在读取用户名并配置 API Token…")
            username = _discover_username(page) or re.sub(r"[^A-Za-z0-9_-]", "", email.split("@")[0])[:32]
            tok = _try_create_token(page, password)
            ctx.close()
            ctx = None

        _move_profile(tmp_dir, username)
        res = ACC.upsert_login_account(
            username=username,
            label=(label or ("账号 " + username)),
            token=tok,
            email=email,
            password=password,
            video_kernel_slug=username + "/" + ACC.default_video_name(),
        )
        if not res.get("ok"):
            _set(state="failed", msg=str(res.get("err") or "账号录入失败"))
            return
        rem_lbl = ""
        if tok:
            info, _ = SO._fetch_quota_http({"username": username, "token": tok})
            if info:
                SO._quota_stamp(username, info, source="api_http")
                rem_lbl = info.get("remaining_label") or ""
        SO._stamp_login_state(username, relogged=True)
        tip = ("已录入 @" + username) + (" · 已创建 API Token" if tok else " · 已保存登录态（无 Token）")
        if rem_lbl:
            tip += " · 剩余 " + rem_lbl
        _set(state="done", msg=tip, account_id=username, has_token=bool(tok), remaining_label=rem_lbl)
    except Exception as e:  # noqa: BLE001
        err_s = re.sub(r'[\w.+-]+@[\w-]+\.[\w.-]+', '<EMAIL>', str(e))
        _set(state="failed", msg="登录导入异常：" + err_s[:140])
    finally:
        if ctx is not None:
            try:
                ctx.close()
            except Exception:  # noqa: BLE001
                pass
        if not logged_ok and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


def start(email, password, label=""):
    global _CODE_Q, _CANCEL_EVT, _ACTIVE_THREAD
    email = str(email or "").strip()
    password = str(password or "")
    label = str(label or "").strip()[:60]
    if not email or not password:
        return {"ok": False, "err": "请输入账号（邮箱）和密码"}
    with _LOCK:
        alive = _ACTIVE_THREAD is not None and _ACTIVE_THREAD.is_alive()
        if alive and _SESS["state"] in ("logging_in", "need_code", "finalizing"):
            return {"ok": False, "err": "已有登录任务正在进行中，请先完成或取消"}
        sid = uuid.uuid4().hex[:12]
        _SESS.update({
            "id": sid, "state": "logging_in", "msg": "正在启动自动登录…",
            "account_id": "", "has_token": False, "remaining_label": "",
            "started_at": time.time(), "updated_at": time.time(),
        })
        _CODE_Q = queue.Queue()
        _CANCEL_EVT = threading.Event()
        t = threading.Thread(target=_worker, args=(sid, email, password, label, _CODE_Q, _CANCEL_EVT),
                             daemon=True, name="kaggle-login-import")
        _ACTIVE_THREAD = t
        t.start()
    return {"ok": True, "session_id": sid, "status": status()}


def submit_code(session_id, code):
    code = str(code or "").strip()
    if not code:
        return {"ok": False, "err": "请输入验证码"}
    with _LOCK:
        if _SESS["state"] != "need_code" or _CODE_Q is None:
            return {"ok": False, "err": "当前不在等待验证码状态"}
        if session_id and session_id != _SESS["id"]:
            return {"ok": False, "err": "登录会话已过期，请重新开始"}
        _CODE_Q.put(code)
    return {"ok": True, "status": status()}


def cancel():
    with _LOCK:
        if _CANCEL_EVT is not None:
            _CANCEL_EVT.set()
        if _SESS["state"] in ("logging_in", "need_code"):
            _SESS["state"] = "cancelled"
            _SESS["msg"] = "已取消"
            _SESS["updated_at"] = time.time()
    return {"ok": True, "status": status()}


def status(session_id=""):
    with _LOCK:
        return {
            "ok": True,
            "session_id": _SESS["id"],
            "state": _SESS["state"],
            "msg": _SESS["msg"],
            "account_id": _SESS["account_id"],
            "has_token": _SESS["has_token"],
            "remaining_label": _SESS["remaining_label"],
        }
