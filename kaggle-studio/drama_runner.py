# -*- coding: utf-8 -*-
"""通用 AI 短剧持续生产守护脚本（通过独立 8801 服务驱动 Kaggle 双 T4 + 自动发邮件）。

特点：
1. 独立于原 8799 新概念服务：默认对接 http://127.0.0.1:8801（可用 VIDEO_STUDIO_PORT 覆盖）。
2. 先消化 drama_store 中全部 draft 分集；全部完成后自动按爆款题材库持续生成新剧集并过 P0 QC 门禁。
3. 每个分集提交到 Kaggle 双 T4（Wan2.2 parallel），出片后自动多角色 edge-tts 配音 + 离线 BGM + ASS 字幕，
   并由服务端自动发送至默认 QQ 邮箱（~/.nce-video-mail.json）；本脚本二次核验发送结果，避免漏发。
4. 遇到额度耗尽/403/429 自动尝试切换其他有额度的 API 账号；若全部 API 账号暂不可用，休眠 30 分钟后重试。
5. 写入 state/DRAMA_STOP 文件即可在当前集结束后优雅停止。

启动：
  python -u drama_runner.py
  python -u drama_runner.py --max-episodes 1   # 仅跑 1 集验收
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

STATE_DIR = os.path.join(HERE, "state")
os.makedirs(STATE_DIR, exist_ok=True)
RUNNER_STATE = os.path.join(STATE_DIR, "drama_runner.json")
STOP_FILE = os.path.join(STATE_DIR, "DRAMA_STOP")
LOG_FILE = os.path.join(STATE_DIR, "drama_runner.log")
MAIL_SENT_FILE = os.path.join(STATE_DIR, "mail_sent.json")

import drama_qa as DQA  # noqa: E402


def _count_mailed():
    try:
        if os.path.exists(MAIL_SENT_FILE):
            with open(MAIL_SENT_FILE, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict):
                return len([k for k in d if not k.startswith("test_")])
    except (OSError, ValueError):
        pass
    return 0


def _run_post_qa(job, st):
    """每集出片完成后自动运行画质/音频质检，并回写 prompt_tuning.json 供下一集使用。"""
    try:
        rep = DQA.inspect_episode(job, update_tuning=True)
        if not rep.get("summary"):
            log("[QA] 跳过 %s：%s" % (job.get("id"), rep.get("error")))
            return None
        s = rep["summary"]
        codes = ",".join(sorted({d["code"] for d in rep["defects"]})) or "NONE"
        tuning = rep.get("tuning_after") or {}
        log("[QA] %s 评分 %d/100 | 亮度 %.1f 死黑 %.1f%% 绿偏 %+.1f 运动 %.2f | 缺陷: %s"
            % (job.get("id"), rep["score"], s["avg_luma"], s["avg_crush_pct"],
               s["avg_green_cast"], s["avg_motion"], codes))
        for r in tuning.get("reasons") or []:
            log("[QA→调优] %s" % r)
        st["last_qa"] = {
            "job_id": job.get("id"), "score": rep["score"],
            "avg_luma": s["avg_luma"], "avg_crush_pct": s["avg_crush_pct"],
            "defects": codes, "at": rep["at"],
            "exposure_level": tuning.get("exposure_level", 0),
        }
        st["mailed"] = _count_mailed()
        _save_state(st)
        return rep
    except Exception as e:  # noqa: BLE001
        log("[QA] 执行异常（不阻塞生产）：%s" % str(e)[:160])
        return None

PORT = int(os.environ.get("VIDEO_STUDIO_PORT") or 8801)
BASE = "http://127.0.0.1:%d" % PORT
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# 爆款短剧持续创作题材池（无新概念耦合，可无限循环或由 LLM 扩写）
PREMISE_QUEUE = [
    ("revenge", "豪门归来：订婚宴当众打脸", "9:16", "cn_drama", "revenge",
     "被逐出家门三年的真千金在订婚宴甩出亲子鉴定和股权书，当场打脸继母与未婚夫"),
    ("urban_ceo", "辞职信甩在总裁桌上", "9:16", "cn_drama", "tension",
     "隐瞒幕后投资人身份的小助理把辞职信拍在冷面总裁桌上，十分钟后集团董事会易主"),
    ("suspense", "电梯停电后的三分钟", "16:9", "cinema_drama", "noir",
     "凌晨写字楼电梯骤停，女律师手机突然收到匿名发来的三年前车祸行车记录视频"),
    ("romance", "雨夜便利店的最后一把伞", "9:16", "cinema_drama", "warm",
     "雨夜分别五年的前任在便利店门口重逢，他递出当年没来得及送出的旧钥匙"),
    ("costume", "金殿之上：一枚裂开的玉佩", "16:9", "cinema", "epic",
     "夜宴大殿烛火骤暗，被废皇子当众亮出先帝亲笔密诏与半枚玉佩，满朝震惊"),
    ("urban_ceo", "保洁阿姨其实是董事长", "9:16", "short_drama", "revenge",
     "势利主管当众开除保洁阿姨，转身却在季度股东大会上看到她坐上首席主位"),
]


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _load_state():
    try:
        with open(RUNNER_STATE, encoding="utf-8") as f:
            d = json.load(f)
            if isinstance(d, dict):
                return d
    except Exception:  # noqa: BLE001
        pass
    return {
        "status": "starting", "pid": os.getpid(), "completed": 0, "failed": 0,
        "mailed": 0, "premise_cursor": 0, "current_job": "", "current_title": "",
        "active_account": "", "last_error": "", "history": [], "updated_at": _now(),
    }


def _save_state(st):
    st["updated_at"] = _now()
    st["pid"] = os.getpid()
    tmp = RUNNER_STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=2)
    os.replace(tmp, RUNNER_STATE)


def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def api_get(path, timeout=20):
    with OPENER.open(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace") or "{}")


def api_post(path, body, timeout=45):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace") or "{}")


def wait_server(timeout=45):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            d = api_get("/api/drama/projects", timeout=6)
            if d.get("ok"):
                return True
        except Exception:  # noqa: BLE001
            time.sleep(1.5)
    return False


def pick_next_episode(st):
    """优先取 draft 分集；全无 draft 时按题材池自动新建一集并过 QC 门禁。"""
    ps = (api_get("/api/drama/projects") or {}).get("projects") or []
    for pmeta in ps:
        full = (api_get("/api/drama/project?id=" + pmeta["id"]) or {}).get("project") or {}
        for ep in full.get("episodes") or []:
            if ep.get("status") in ("draft", ""):
                if ep.get("shots"):
                    return full, ep
    # 所有存量分集已产出 -> 自动生成新爆款短剧
    idx = int(st.get("premise_cursor") or 0)
    genre, title, aspect, style, bgm, idea = PREMISE_QUEUE[idx % len(PREMISE_QUEUE)]
    round_no = idx // len(PREMISE_QUEUE) + 1
    full_title = title if round_no == 1 else ("%s · 番外%d" % (title, round_no))
    st["premise_cursor"] = idx + 1
    _save_state(st)
    res = api_post("/api/drama/project/create", {
        "title": full_title, "genre": genre, "idea": idea, "logline": idea,
        "aspect": aspect, "style": style, "engine": "wan22",
        "bgm_mood": bgm, "bgm_enabled": True, "tts_enabled": True,
        "n_shots": 5, "auto_storyboard": True,
    })
    if not res.get("ok"):
        raise RuntimeError("自动创建新剧集失败：%s" % res.get("err"))
    proj = res["project"]
    ep = proj["episodes"][0]
    log("已自动创作新短剧：《%s》（%s · %s · %d 镜）" % (full_title, genre, aspect, len(ep.get("shots") or [])))
    return proj, ep


def try_switch_api_account(failed_id=""):
    """当当前账号额度耗尽或 403/429 时，自动切换到其他有可用 API Token 且未耗尽的账号。"""
    try:
        view = api_get("/api/studio/accounts")
    except Exception:  # noqa: BLE001
        return None
    if view.get("busy"):
        return None
    cands = []
    for a in view.get("accounts") or []:
        if a.get("id") == failed_id:
            continue
        if not (a.get("has_token") or a.get("has_key")):
            continue
        if a.get("quota_exhausted_at"):
            rem = a.get("quota_remaining_min")
            if rem is not None and int(rem) <= 0:
                continue
        cands.append(a)
    cands.sort(key=lambda x: -(int(x["quota_remaining_min"]) if x.get("quota_remaining_min") is not None else 0))
    for cand in cands:
        sw = api_post("/api/studio/account/switch", {"id": cand["id"]})
        if sw.get("ok"):
            log("已自动切换 Kaggle API 账号 -> @%s" % cand["id"])
            return cand["id"]
    return None


def wait_for_job(jid, st, poll_sec=25, max_wait=7200):
    t0 = time.time()
    last_stage = ""
    while True:
        if os.path.exists(STOP_FILE):
            log("检测到 DRAMA_STOP，将在当前任务完成后退出（继续监控当前任务 %s）" % jid)
        try:
            jobs = (api_get("/api/video/jobs", timeout=20) or {}).get("jobs") or []
        except Exception as e:  # noqa: BLE001
            log("轮询任务状态异常（重试）：%s" % str(e)[:120])
            time.sleep(poll_sec)
            continue
        job = next((j for j in jobs if j.get("id") == jid), None)
        if not job:
            return {"status": "unknown", "error": "任务记录已不在队列"}
        stage = "%s (%s%%)" % (job.get("stage") or job.get("status"), job.get("progress") or 0)
        if stage != last_stage:
            last_stage = stage
            log("[%s] %s" % (jid, stage))
            st["current_stage"] = stage
            _save_state(st)
        if job.get("status") in ("succeeded", "failed", "cancelled"):
            return job
        if time.time() - t0 > max_wait:
            return {"status": "failed", "error": "等待任务超时（%ds）" % max_wait}
        time.sleep(poll_sec)


def run_loop(max_episodes=0, strategy="parallel", res_mode="fast"):
    if not wait_server():
        log("无法连接视频工坊服务 %s，请先启动服务端！" % BASE)
        return 2
    st = _load_state()
    st["status"] = "running"
    _save_state(st)
    produced_this_run = 0
    log("短剧持续生产线已启动 -> 服务 %s | 策略 %s | 档位 %s" % (BASE, strategy, res_mode))

    while True:
        if os.path.exists(STOP_FILE):
            st["status"] = "stopped"
            _save_state(st)
            log("收到 DRAMA_STOP，优雅退出")
            return 0
        if max_episodes and produced_this_run >= max_episodes:
            st["status"] = "completed"
            _save_state(st)
            log("已完成指定数量 %d 集，正常退出" % produced_this_run)
            return 0

        # 确保没有残余卡住任务占着单账号锁；若有外部/重启前任务刚完成，补做自动质检
        try:
            acc_view = api_get("/api/studio/accounts")
            st["active_account"] = acc_view.get("active") or ""
            st["mailed"] = _count_mailed()
            if acc_view.get("busy"):
                bjobs = acc_view.get("busy_jobs") or []
                if bjobs and bjobs[0].get("id"):
                    st["current_job"] = bjobs[0]["id"]
                _save_state(st)
                log("等待现有任务完成：%s" % "、".join(acc_view.get("busy_reasons") or []))
                time.sleep(30)
                continue
            # 若刚从外部/重启续接的任务收尾，自动补做一次质检并刷新调优参数
            cur_jid = st.get("current_job") or ""
            if cur_jid and cur_jid not in {(h or {}).get("job_id") for h in (st.get("history") or [])}:
                try:
                    jlist = (api_get("/api/video/jobs", timeout=20) or {}).get("jobs") or []
                    jdone = next((j for j in jlist if j.get("id") == cur_jid), None)
                    if jdone and jdone.get("status") == "succeeded":
                        log("续接任务已出片：%s（%s），开始自动质检…" % (cur_jid, jdone.get("file")))
                        qa_rep = _run_post_qa(jdone, st)
                        st["completed"] = int(st.get("completed") or 0) + 1
                        st["history"] = (st.get("history") or [])[-29:] + [{
                            "job_id": cur_jid, "title": jdone.get("custom_title") or cur_jid,
                            "file": jdone.get("file") or "", "duration": jdone.get("duration"),
                            "at": _now(), "status": "succeeded", "account": st["active_account"],
                            "qa_score": qa_rep["score"] if qa_rep else None,
                        }]
                        _save_state(st)
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            log("查询账号状态异常：%s" % str(e)[:120])
            time.sleep(15)
            continue

        try:
            proj, ep = pick_next_episode(st)
        except Exception as e:  # noqa: BLE001
            st["last_error"] = str(e)[:200]
            _save_state(st)
            log("选题/建集异常，60s 后重试：%s" % str(e)[:160])
            time.sleep(60)
            continue

        aspect = proj.get("aspect") or "9:16"
        if strategy in ("minimax_h3_comfy", "minimax_h3_medium"):
            steps = 8 if strategy == "minimax_h3_medium" else 20
            w, h, frames = (480, 864, 73) if aspect == "9:16" else (864, 480, 73)
        elif strategy == "i2v_keyframe":
            steps = 4
            if res_mode == "hd720":
                w, h, frames = (704, 1280, 81) if aspect == "9:16" else (1280, 704, 81)
            elif res_mode == "fast":
                w, h, frames = (384, 640, 81) if aspect == "9:16" else (640, 384, 81)
            else:
                w, h, frames = (480, 832, 81) if aspect == "9:16" else (832, 480, 81)
        elif res_mode == "fast":
            w, h, frames, steps = (384, 640, 81, 20) if aspect == "9:16" else (640, 384, 81, 20)
        elif res_mode == "hd720":
            w, h, frames, steps = (704, 1280, 81, 24) if aspect == "9:16" else (1280, 704, 81, 24)
        else:
            w, h, frames, steps = (480, 832, 81, 24) if aspect == "9:16" else (832, 480, 81, 24)

        # 写入目标分辨率与策略（服务端 build_code 自动读取并保证方向与 aspect 一致）
        api_post("/api/video/config", {
            "strategy": strategy, "style": proj.get("style") or "cn_drama",
            "aspect": aspect, "width": w, "height": h, "frames": frames, "steps": steps,
            "letterbox": bool(proj.get("letterbox", False)) if aspect == "16:9" else False,
            "seed": -1,
        })

        # P0 机检
        eng_qc = "minimax_h3" if strategy in ("minimax_h3_comfy", "minimax_h3_medium") else "wan22"
        qc = (api_get("/api/drama/episode/qc?project_id=%s&episode_id=%s&engine=%s" % (proj["id"], ep["id"], eng_qc)) or {}).get("qc") or {}
        if not qc.get("ok"):
            log("WARN 分集《%s》QC 未通过：%s，跳过标记为 error" % (ep.get("title"), qc.get("issues")))
            api_post("/api/drama/episode/save", {"project_id": proj["id"], "episode_id": ep["id"], "status": "error"})
            continue

        title_full = "%s · %s" % (proj.get("title"), ep.get("title"))
        log("提交生产：%s（%s %dx%d · %d步 · QC %s/100 · @%s）" % (
            title_full, aspect, w, h, steps, qc.get("score"), st["active_account"]))
        sub = api_post("/api/drama/episode/submit", {
            "project_id": proj["id"], "episode_id": ep["id"], "engine": eng_qc,
            "backend": "kaggle_api", "strategy": strategy,
            "style": proj.get("style") or "cn_drama", "aspect": aspect,
            "tts_enabled": proj.get("tts_enabled", True),
            "tts_voice": proj.get("tts_voice") or "zh-CN-XiaoxiaoNeural",
            "tts_rate": proj.get("tts_rate") or "-2%",
            "bgm_enabled": proj.get("bgm_enabled", True),
            "bgm_mood": proj.get("bgm_mood") or "tension",
        })
        if not sub.get("ok"):
            err = str(sub.get("err") or "")
            st["last_error"] = err[:240]
            _save_state(st)
            log("提交失败：%s" % err[:200])
            if any(k in err.lower() for k in ("quota", "token", "401", "403", "kernel", "激活")):
                nxt = try_switch_api_account(st["active_account"])
                if nxt:
                    continue
            time.sleep(120)
            continue

        jid = sub["id"]
        st["current_job"] = jid
        st["current_title"] = title_full
        _save_state(st)
        log("已入队 Kaggle 双 T4：%s -> 等待云端出片并自动发邮箱…" % jid)

        done_job = wait_for_job(jid, st)
        status = done_job.get("status")
        if status == "succeeded":
            produced_this_run += 1
            st["completed"] = int(st.get("completed") or 0) + 1
            st["mailed"] = _count_mailed()
            st["last_error"] = ""
            fn = done_job.get("file") or ""
            log("完成出片：%s（%s · %.1fs）— 服务端已自动触发 QQ 邮箱发送，开始自动质检…" % (
                title_full, fn, float(done_job.get("duration") or 0)))
            qa_rep = _run_post_qa(done_job, st)
            st["history"] = (st.get("history") or [])[-29:] + [{
                "job_id": jid, "title": title_full, "file": fn,
                "duration": done_job.get("duration"), "at": _now(), "status": "succeeded",
                "account": st["active_account"],
                "qa_score": qa_rep["score"] if qa_rep else None,
            }]
            _save_state(st)
            time.sleep(15)
        else:
            err = str(done_job.get("error") or status)
            st["failed"] = int(st.get("failed") or 0) + 1
            st["last_error"] = err[:240]
            st["history"] = (st.get("history") or [])[-29:] + [{
                "job_id": jid, "title": title_full, "at": _now(), "status": status,
                "error": err[:160], "account": st["active_account"],
            }]
            _save_state(st)
            log("本集失败：%s -> %s" % (title_full, err[:200]))
            low = err.lower()
            if any(k in low for k in ("quota", "exceeded", "403", "401", "429", "maximum", "gpu")):
                nxt = try_switch_api_account(st["active_account"])
                if not nxt:
                    log("所有 API 账号额度受限，休眠 30 分钟后重试…")
                    st["status"] = "sleeping_quota"
                    _save_state(st)
                    time.sleep(1800)
                    st["status"] = "running"
                    _save_state(st)
                # 失败分集复位为 draft，等新账号接管重试
                api_post("/api/drama/episode/save", {"project_id": proj["id"], "episode_id": ep["id"], "status": "draft"})
            else:
                api_post("/api/drama/episode/save", {"project_id": proj["id"], "episode_id": ep["id"], "status": "error"})
                time.sleep(60)


def main():
    ap = argparse.ArgumentParser(description="通用 AI 短剧持续生产守护进程")
    ap.add_argument("--max-episodes", type=int, default=0, help="最多生产几集（0=持续不断）")
    ap.add_argument("--strategy", default="i2v_keyframe", choices=["minimax_h3_comfy", "minimax_h3_medium", "i2v_keyframe", "parallel", "pipeline", "quality_a14b"])
    ap.add_argument("--res", default="balanced", choices=["fast", "balanced", "hd720"], help="fast=384x640, balanced=480x832, hd720=704x1280")
    args = ap.parse_args()
    if os.path.exists(STOP_FILE):
        try:
            os.remove(STOP_FILE)
        except OSError:
            pass
    return run_loop(max_episodes=args.max_episodes, strategy=args.strategy, res_mode=args.res)


if __name__ == "__main__":
    sys.exit(main())
