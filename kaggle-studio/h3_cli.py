# -*- coding: utf-8 -*-
"""H3 部署 / 运维命令行（固定流程入口）。

用法：
    python h3_cli.py status                  # 会话 + 服务 + 保活 + 最近任务
    python h3_cli.py deploy                  # 一键部署（装 ComfyUI + 权重 + 起服务 + 保活）
    python h3_cli.py verify                  # 部署自检（权重/节点/补丁/服务）
    python h3_cli.py restart                 # 改启动参数或打补丁后重启服务
    python h3_cli.py keepalive on|off        # 心跳保活（防网页版 Notebook 闲置断开）
    python h3_cli.py submit --book 1 --lesson 1 --frames 81 --steps 8
    python h3_cli.py jobs                    # 最近任务
    python h3_cli.py assemble <job_id>       # 补救：下载镜头并合成（编排进程意外退出时）

说明：submit 走 8801 服务的 /api/video/h3/submit，编排进程由服务托管，
      不会因为命令行退出而被回收（直接调 h3_bridge.submit_lesson 会）。
"""
import argparse
import json
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PORT = int(os.environ.get("VIDEO_STUDIO_PORT") or 8801)
SERVER = "http://127.0.0.1:%d" % PORT


def api(path, body=None, timeout=120):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(SERVER + path, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace") or "{}")


def cmd_status(_):
    import h3_engine as H
    st = H.J.status()
    print("Jupyter：%s %s" % ("在线" if st.get("online") else "离线", st.get("masked_url", "")))
    try:
        full = api("/api/video/h3/status", timeout=30)
    except Exception as e:  # noqa: BLE001
        print("本地服务 %d 不可用：%s" % (PORT, str(e)[:80]))
        return 1
    ka = full.get("keepalive") or {}
    print("保活：%s 最后成功 %s" % ("运行中" if ka.get("running") else "未开启", ka.get("last_ok") or "—"))
    comfy = full.get("comfy") or {}
    print("ComfyUI：%s" % ("就绪" if comfy.get("ok") else "未就绪 " + str(comfy.get("detail"))[:80]))
    jobs = full.get("jobs") or []
    if jobs:
        print("最近任务：")
        for j in jobs[-3:]:
            print("  %s  %s  %s%%  %s" % (j.get("id"), j.get("state"), j.get("progress"), j.get("mp4") or ""))
    return 0


def cmd_deploy(_):
    import h3_bridge as HB
    res = HB.deploy()
    print("已启动引导：pid=%s" % res.get("pid"))
    print("进度：/api/video/h3/boot 或页面「🧠 H3」卡片；完成后跑 `h3_cli.py verify`")
    return 0


def cmd_verify(_):
    import h3_verify
    payload = h3_verify.verify()
    print(h3_verify.report(payload))
    return 0 if payload.get("ok") else 1


def cmd_restart(_):
    import h3_bridge as HB
    res = HB.restart()
    print("重启：%s %s" % ("成功" if res.get("ok") else "失败", res.get("out", "")[-160:]))
    return 0 if res.get("ok") else 1


def cmd_keepalive(args):
    import h3_bridge as HB
    print(HB.keepalive(args.action != "off"))
    return 0


def cmd_submit(args):
    body = {"book": args.book, "lesson": args.lesson, "frames": args.frames, "steps": args.steps,
            "width": args.width, "height": args.height, "seed": args.seed,
            "style": args.style, "aspect": args.aspect}
    res = api("/api/video/h3/submit", body, timeout=60)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("ok") else 1


def cmd_jobs(_):
    for j in (api("/api/video/h3/jobs").get("jobs") or []):
        print("%-26s %-9s %3s%%  %s" % (j.get("id"), j.get("state"), j.get("progress"), j.get("stage") or ""))
        if j.get("error"):
            print("   错误：%s" % str(j["error"])[:160])
    return 0


def cmd_submit_drama(args):
    body = {"project_id": args.project, "episode_id": args.episode,
            "frames": args.frames, "steps": args.steps,
            "width": args.width, "height": args.height, "seed": args.seed,
            "style": args.style, "aspect": args.aspect}
    res = api("/api/video/h3/submit", body, timeout=60)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("ok") else 1


def cmd_assemble(args):
    import h3_bridge as HB
    import h3_engine as H
    import h3_worker as W
    import video_bridge as VB
    jid = args.job_id
    job = next((j for j in HB._jobs() if j.get("id") == jid), None)
    if not job:
        print("任务不存在：%s" % jid)
        return 1
    if job.get("project_id") and job.get("episode_id"):
        import drama_store as DS
        plan = DS.compile_plan(job["project_id"], job["episode_id"], engine="minimax_h3")
    else:
        plan = VB._plan_from_prompts(int(job["book"]), int(job["lesson"]),
                                     style=job.get("style"), aspect=job.get("aspect"))
    clips_dir = os.path.join(VB._work_dir(jid), "clips")
    os.makedirs(clips_dir, exist_ok=True)
    got = H.download_batch(job.get("batch") or jid, clips_dir)
    clips = {}
    for sc in plan["scenes"]:
        sid = "s%02d" % sc["i"]
        if sid in got:
            clips[sc["i"]] = got[sid]
    print("下载 %d/%d 镜头" % (len(clips), len(plan["scenes"])))
    if not clips:
        print("没有可下载的镜头")
        return 1
    mp4 = W.assemble(jid, plan, clips)
    HB._patch(jid, state="done", stage="完成", progress=100, mp4=mp4, clips_done=len(clips))
    HB._log(jid, "成片：%s" % mp4)
    print("成片：%s" % mp4)
    return 0


def main():
    ap = argparse.ArgumentParser(description="MiniMax-H3 on Kaggle 运维 CLI")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("status")
    sub.add_parser("deploy")
    sub.add_parser("verify")
    sub.add_parser("restart")
    sub.add_parser("jobs")
    ka = sub.add_parser("keepalive")
    ka.add_argument("action", choices=["on", "off"])
    sb = sub.add_parser("submit")
    sb.add_argument("--book", type=int, default=1)
    sb.add_argument("--lesson", type=int, default=1)
    sb.add_argument("--frames", type=int, default=81)
    sb.add_argument("--steps", type=int, default=8)
    sb.add_argument("--width", type=int, default=640)
    sb.add_argument("--height", type=int, default=384)
    sb.add_argument("--seed", type=int, default=-1)
    sb.add_argument("--style", default="short_drama")
    sb.add_argument("--aspect", default="16:9")
    sd = sub.add_parser("submit-drama")
    sd.add_argument("--project", required=True)
    sd.add_argument("--episode", required=True)
    sd.add_argument("--frames", type=int, default=73)
    sd.add_argument("--steps", type=int, default=8)
    sd.add_argument("--width", type=int, default=640)
    sd.add_argument("--height", type=int, default=384)
    sd.add_argument("--seed", type=int, default=-1)
    sd.add_argument("--style", default="")
    sd.add_argument("--aspect", default="")
    asm = sub.add_parser("assemble")
    asm.add_argument("job_id")
    args = ap.parse_args()
    handlers = {"status": cmd_status, "deploy": cmd_deploy, "verify": cmd_verify,
                "restart": cmd_restart, "keepalive": cmd_keepalive, "submit": cmd_submit,
                "submit-drama": cmd_submit_drama, "jobs": cmd_jobs, "assemble": cmd_assemble}
    if not args.cmd:
        ap.print_help()
        return 0
    return handlers[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
