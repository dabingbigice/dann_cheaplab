# -*- coding: utf-8 -*-
"""MiniMax-H3 / ComfyUI 远程执行 worker（Kaggle 会话内运行）。

由 h3_engine.py 上传到 /kaggle/working/h3/h3_run.py，以脱离 WebSocket 的后台进程启动：

    python -u h3_run.py /kaggle/working/h3/jobs/<batch>.spec.json

两段式执行（T4 15GB 显存放不下 32B 文本编码器 + 扩散模型）：
  阶段1  encode：CLIP + MiniMaxH3ImageToVideo -> H3SaveConditioning（只驻留编码器）
  阶段2  sample：H3LoadConditioning + EmptyLatent + 采样 + VAE 解码（只驻留扩散模型）

spec: {"batch", "items":[{id,prompt,width,height,length,steps,seed,turbo,lora,fps}],
       "out_dir", "prefix"}
状态: /kaggle/working/h3/jobs/<batch>.status.json
日志: /kaggle/working/h3/jobs/<batch>.log
"""
import json
import os
import shutil
import sys
import time
import traceback
import urllib.error
import urllib.request

WORK = "/kaggle/working/h3"
JOBS = os.path.join(WORK, "jobs")
COMFY = "http://127.0.0.1:8188"
DEFAULT_UNET = "minimax_h3_fl2va_pruned-Q5_0.gguf"
DEFAULT_CLIP = "qwen3vl_32b_minimax_h3-Q2_K_M.gguf"
DEFAULT_VVAE = "minimax_h3_video_vae_fp16.safetensors"
DEFAULT_AVAE = "minimax_h3_audio_vae_fp32.safetensors"


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + str(msg), flush=True)


def http_json(path, body=None, timeout=60, base_url=None):
    url = (base_url or COMFY) + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8", "replace")
    return json.loads(raw) if raw.strip() else {}


def wait_server(timeout=900, base_url=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            http_json("/system_stats", timeout=8, base_url=base_url)
            return True
        except Exception:  # noqa: BLE001
            time.sleep(3)
    return False


def free_vram(base_url=None, label=""):
    """卸载 ComfyUI 已缓存模型并释放显存，供两段式切换使用。"""
    try:
        http_json("/free", {"unload_models": True, "free_memory": True}, timeout=60, base_url=base_url)
        time.sleep(3)
        log("freed VRAM" + ((" (%s)" % label) if label else ""))
    except Exception as e:  # noqa: BLE001
        log("free failed%s: %s" % ((" (%s)" % label) if label else "", e))


def check_nodes(obj, need_lora=False):
    need = ["UnetLoaderGGUF", "CLIPLoaderGGUF", "VAELoader", "MiniMaxH3ImageToVideo",
            "MiniMaxH3AddGuide", "LoadImage",
            "MiniMaxH3SigmaShift", "EmptyMiniMaxH3LatentAV", "BasicScheduler", "KSamplerSelect",
            "BasicGuider", "SamplerCustomAdvanced", "RandomNoise", "VAEDecode", "VAEDecodeAudio",
            "CreateVideo", "SaveVideo", "H3SaveConditioning", "H3LoadConditioning"]
    if need_lora:
        need.append("LoraLoaderModelOnly")
    missing = [n for n in need if n not in obj]
    if missing:
        raise RuntimeError("ComfyUI 缺少节点: %s" % missing)


def _loaders(it):
    return {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": it.get("unet") or DEFAULT_UNET}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": it.get("clip") or DEFAULT_CLIP,
                                                         "type": "minimax"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": it.get("video_vae") or DEFAULT_VVAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": it.get("audio_vae") or DEFAULT_AVAE}},
    }


def build_encode_wf(it, cond_path):
    """阶段1：只加载文本编码器 + 音频 VAE（node5 的 vae 仅首/尾帧才用），产出 conditioning。"""
    wf = {
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": it.get("clip") or DEFAULT_CLIP,
                                                         "type": "minimax"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": it.get("audio_vae") or DEFAULT_AVAE}},
        "5": {"class_type": "MiniMaxH3ImageToVideo",
              "inputs": {"clip": ["2", 0], "vae": ["4", 0], "prompt": it["prompt"],
                         "width": int(it.get("width") or 864), "height": int(it.get("height") or 480),
                         "length": int(it.get("length") or 121)}},
        "20": {"class_type": "H3SaveConditioning",
               "inputs": {"conditioning": ["5", 0], "path": cond_path}},
    }
    return wf


def build_sample_wf(it, cond_path, prefix):
    steps = int(it.get("steps") or 20)
    cond_ref = ["30", 0]
    wf = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": it.get("unet") or DEFAULT_UNET}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": it.get("video_vae") or DEFAULT_VVAE}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": it.get("audio_vae") or DEFAULT_AVAE}},
        "30": {"class_type": "H3LoadConditioning", "inputs": {"path": cond_path}},
        "31": {"class_type": "EmptyMiniMaxH3LatentAV",
               "inputs": {"width": int(it.get("width") or 864), "height": int(it.get("height") or 480),
                          "length": int(it.get("length") or 73)}},
    }
    first_img = str(it.get("first_frame") or "").strip()
    if first_img:
        wf["32"] = {"class_type": "LoadImage", "inputs": {"image": first_img}}
        wf["33"] = {"class_type": "MiniMaxH3AddGuide",
                    "inputs": {"positive": ["30", 0], "vae": ["3", 0], "latent": ["31", 0],
                               "image": ["32", 0], "frame_idx": 0}}
        cond_ref = ["33", 0]
    wf.update({
        "6": {"class_type": "MiniMaxH3SigmaShift",
              "inputs": {"model": ["1", 0], "shift_video": float(it.get("shift_video") or 12.0),
                         "shift_audio": float(it.get("shift_audio") or 3.0)}},
        "7": {"class_type": "BasicScheduler", "inputs": {"model": ["6", 0],
                                                         "scheduler": it.get("scheduler") or "simple",
                                                         "steps": steps, "denoise": 1.0}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": it.get("sampler") or "res_multistep"}},
        "9": {"class_type": "BasicGuider", "inputs": {"model": ["6", 0], "conditioning": cond_ref}},
        "11": {"class_type": "RandomNoise",
               "inputs": {"noise_seed": int(it.get("seed") if it.get("seed") is not None else 42)}},
        "10": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["11", 0], "guider": ["9", 0], "sampler": ["8", 0],
                          "sigmas": ["7", 0], "latent_image": ["31", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["4", 0]}},
        "14": {"class_type": "CreateVideo", "inputs": {"images": ["12", 0], "audio": ["13", 0],
                                                       "fps": float(it.get("fps") or 24)}},
        "15": {"class_type": "SaveVideo", "inputs": {"video": ["14", 0], "filename_prefix": prefix,
                                                     "format": "mp4", "codec": "h264"}},
    })
    if it.get("turbo") and it.get("lora"):
        wf["16"] = {"class_type": "LoraLoaderModelOnly",
                    "inputs": {"model": ["1", 0], "lora_name": it["lora"],
                               "strength_model": float(it.get("lora_strength") or 1.0)}}
        wf["6"]["inputs"]["model"] = ["16", 0]
    return wf


def find_mp4(obj, prompt_id):
    hist = obj.get(prompt_id) or {}
    for node_out in (hist.get("outputs") or {}).values():
        for key in ("images", "gifs", "video", "videos"):
            for item in node_out.get(key) or []:
                fn = item.get("filename") if isinstance(item, dict) else None
                if fn and fn.lower().endswith((".mp4", ".webm", ".mkv")):
                    return item.get("subfolder") or "", fn
    return None, None


_last_pid = [None]


def _cuda_count():
    try:
        import subprocess  # noqa: PLC0415
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, timeout=10)
        return len([ln for ln in out.splitlines() if ln.strip().startswith("GPU ")])
    except Exception:  # noqa: BLE001
        return 1


def _start_gpu1_server():
    import subprocess  # noqa: PLC0415
    boot = os.path.join(WORK, "h3_boot.py")
    if not os.path.isfile(boot):
        return None
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    log_file = os.path.join(WORK, "boot_g1.log")
    with open(log_file, "w", encoding="utf-8") as lf:
        subprocess.Popen(
            [sys.executable, "-u", boot, "--server-only", "--port", "8189", "--gpu", "1",
             "--log", "comfy_g1.log", "--pid", "comfy_g1.pid"],
            stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
    if wait_server(timeout=180, base_url="http://127.0.0.1:8189"):
        return ("http://127.0.0.1:8189", os.path.join(WORK, "comfy_g1.log"), "g1")
    return None


def _load_mail_cfg():
    """读取单镜直发邮件配置（优先 Kaggle Secrets，其次内存环境变量 H3_MAIL_CFG_B64）。绝不打印凭证。"""
    import base64  # noqa: PLC0415
    raw_b64 = os.environ.get("H3_MAIL_CFG_B64") or ""
    if raw_b64:
        try:
            d = json.loads(base64.b64decode(raw_b64.encode("ascii")).decode("utf-8"))
            if isinstance(d, dict) and d.get("user") and d.get("auth_code"):
                return {
                    "host": str(d.get("host") or "smtp.qq.com"),
                    "port": int(d.get("port") or 465),
                    "user": str(d["user"]),
                    "auth_code": str(d["auth_code"]),
                    "to": str(d.get("to") or d["user"]),
                }
        except Exception:  # noqa: BLE001
            pass
    try:
        from kaggle_secrets import UserSecretsClient  # noqa: PLC0415
        uc = UserSecretsClient()
        u = uc.get_secret("NCE_MAIL_USER")
        a = uc.get_secret("NCE_MAIL_AUTH")
        if u and a:
            try:
                to_addr = uc.get_secret("NCE_MAIL_TO") or u
            except Exception:  # noqa: BLE001
                to_addr = u
            return {"host": "smtp.qq.com", "port": 465, "user": u, "auth_code": a, "to": to_addr}
    except Exception:  # noqa: BLE001
        pass
    return None


def _send_shot_mail(mail_cfg, mp4_path, iid, idx_i, total_shots, title="", preset_label="", speech="", gpu_tag=""):
    """后台发送单个分镜 MP4 预览到默认邮箱；失败仅打脱敏告警，绝不阻塞 GPU 或拖垮任务。"""
    import re  # noqa: PLC0415
    import smtplib  # noqa: PLC0415
    import ssl  # noqa: PLC0415
    from email.message import EmailMessage  # noqa: PLC0415
    if not mail_cfg or not os.path.isfile(mp4_path):
        return
    size = os.path.getsize(mp4_path)
    if size <= 10000 or size > 45 * 1024 * 1024:
        log("WARN mail %s skipped (size=%d)" % (iid, size))
        return
    fname = "scene_%03d_%s.mp4" % (int(idx_i), iid)
    subj = "AI短剧分镜 %s (%d/%d)%s" % (iid, int(idx_i) + 1, max(1, int(total_shots or 1)), (" · " + title) if title else "")
    lines = [
        "分镜已完成，实时推送单镜预览（整集全部完成后会再发完整合成成片）",
        "镜头：%s（第 %d/%d 幕%s）" % (iid, int(idx_i) + 1, max(1, int(total_shots or 1)), (" · " + gpu_tag) if gpu_tag else ""),
    ]
    if title:
        lines.append("剧集：%s" % title)
    if preset_label:
        lines.append("配置：%s" % preset_label)
    if speech:
        lines.append("台词：%s" % speech)
    lines.append("大小：%.2f MB  时间(UTC)：%s" % (size / (1024.0 * 1024.0), time.strftime("%Y-%m-%d %H:%M:%S")))
    msg = EmailMessage()
    msg["Subject"] = subj
    msg["From"] = mail_cfg["user"]
    msg["To"] = mail_cfg.get("to") or mail_cfg["user"]
    msg.set_content("\n".join(lines))
    with open(mp4_path, "rb") as fh:
        msg.add_attachment(fh.read(), maintype="video", subtype="mp4", filename=fname)
    ctx = ssl.create_default_context()
    last_err = None
    for attempt in range(2):
        try:
            with smtplib.SMTP_SSL(mail_cfg["host"], int(mail_cfg["port"]), context=ctx, timeout=45) as s:
                s.login(mail_cfg["user"], mail_cfg["auth_code"])
                s.send_message(msg)
            log("mail %s sent ok (%d bytes)" % (iid, size))
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 + attempt * 2)
    safe_err = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "***", str(last_err or ""))
    safe_err = safe_err.replace(mail_cfg.get("auth_code") or "\x00", "***")[:120]
    log("WARN mail %s failed: %s" % (iid, safe_err))


def _stop_pid_file(pid_name):
    import signal  # noqa: PLC0415
    pfile = os.path.join(WORK, pid_name)
    if not os.path.isfile(pfile):
        return
    try:
        pid = int(open(pfile, encoding="utf-8").read().strip() or 0)
        if pid > 0:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
    except Exception:  # noqa: BLE001
        pass


def main_loop(spec_path):
    import queue  # noqa: PLC0415
    import threading  # noqa: PLC0415
    spec = json.load(open(spec_path, encoding="utf-8"))
    batch = spec.get("batch") or "b"
    out_dir = spec.get("out_dir") or os.path.join(WORK, "out")
    cond_dir = os.path.join(WORK, "cond", batch)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cond_dir, exist_ok=True)
    status_path = os.path.join(JOBS, "%s.status.json" % batch)
    items = spec.get("items") or []
    state_lock = threading.Lock()
    state = {"batch": batch, "state": "running", "phase": "encode", "items": {}, "updated_at": ""}
    for it in items:
        state["items"][it["id"]] = {"state": "queued"}

    def flush():
        with state_lock:
            state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            tmp = status_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=1)
            os.replace(tmp, status_path)

    flush()
    if not wait_server(base_url=COMFY):
        state["state"] = "error"
        state["error"] = "ComfyUI 服务未就绪"
        flush()
        return
    need_lora = any(it.get("turbo") and it.get("lora") for it in items)
    check_nodes(http_json("/object_info", timeout=60, base_url=COMFY), need_lora=need_lora)

    # 阶段1：全部镜头在 GPU0 串行编码（Qwen3-VL 32B 只加载一次）
    free_vram(base_url=COMFY, label="g0")
    for it in items:
        iid = it["id"]
        cond = os.path.join(cond_dir, "%s.pt" % iid)
        with state_lock:
            state["items"][iid] = {"state": "encoding", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        flush()
        try:
            t0 = time.time()
            submit_and_wait(build_encode_wf(it, cond), "%s/encode" % iid, timeout=3600,
                            base_url=COMFY, comfy_log=os.path.join(WORK, "comfy.log"), log_prefix="[comfy] ")
            if not os.path.exists(cond):
                raise RuntimeError("conditioning 未生成: %s" % cond)
            with state_lock:
                state["items"][iid] = {"state": "encoded", "encode_sec": round(time.time() - t0, 1),
                                       "cond": cond}
            log("%s encoded in %.0fs" % (iid, time.time() - t0))
        except Exception as e:  # noqa: BLE001
            log("%s ENCODE FAILED: %s" % (iid, e))
            with state_lock:
                state["items"][iid] = {"state": "error", "error": "encode: " + str(e)[:600]}
        flush()

    # 阶段2：释放编码器后，若 >=2 镜且存在双卡，自动拉起 GPU1:8189 双卡并行采样
    state["phase"] = "sample"
    flush()
    free_vram(base_url=COMFY, label="g0")
    encoded_items = [it for it in items if (state["items"].get(it["id"]) or {}).get("state") == "encoded"]
    workers = [(COMFY, os.path.join(WORK, "comfy.log"), "g0")]
    started_g1 = False
    if spec.get("dual_gpu") and len(encoded_items) >= 2 and _cuda_count() >= 2:
        try:
            log("starting dual-gpu worker on GPU1:8189 for %d encoded shots..." % len(encoded_items))
            w1 = _start_gpu1_server()
            if w1:
                workers.append(w1)
                started_g1 = True
                log("dual-gpu ready: GPU0:8188 + GPU1:8189 (dynamic queue)")
            else:
                log("WARN dual-gpu boot timed out, falling back to single GPU0")
        except Exception as _ge:  # noqa: BLE001
            log("WARN dual-gpu boot failed (%s), falling back to single GPU0" % str(_ge)[:160])

    run_t0 = time.time()
    max_rt = float(os.environ.get("H3_MAX_RUNTIME_SEC") or 0)
    mail_cfg = _load_mail_cfg()
    if mail_cfg:
        log("per-shot email enabled (async SMTP)")
    mail_threads = []
    mail_lock = threading.Lock()
    job_title = str(spec.get("title") or "")
    preset_label = str(spec.get("preset_label") or "")
    total_shots = int(spec.get("total_shots") or len(items))
    budget_flag = {"stopped": False}
    q = queue.Queue()
    for it in encoded_items:
        q.put(it)
    dual_mode = len(workers) > 1

    def _worker(base_url, comfy_log, tag):
        pfx = ("[comfy:%s] " % tag) if dual_mode else "[comfy] "
        while True:
            try:
                it = q.get_nowait()
            except queue.Empty:
                return
            iid = it["id"]
            if max_rt > 0 and (time.time() - run_t0) >= max_rt:
                with state_lock:
                    if not budget_flag["stopped"]:
                        done_n = sum(1 for v in state["items"].values() if v.get("state") == "done")
                        log("BUDGET_STOP done=%d/%d elapsed=%.0fs max=%.0fs" % (done_n, len(items), time.time() - run_t0, max_rt))
                        budget_flag["stopped"] = True
                q.task_done()
                return
            with state_lock:
                cur = dict(state["items"].get(iid) or {})
                state["items"][iid] = dict(cur, state="sampling", gpu=tag, sample_started=time.strftime("%Y-%m-%d %H:%M:%S"))
            flush()
            try:
                t0 = time.time()
                prefix = "%s/%s" % (spec.get("prefix") or ("h3/" + batch), iid)
                lbl = ("%s/%s/sample" % (tag, iid)) if dual_mode else ("%s/sample" % iid)
                pid, _entry = submit_and_wait(build_sample_wf(it, cur["cond"], prefix), lbl,
                                              base_url=base_url, comfy_log=comfy_log, log_prefix=pfx)
                hist = http_json("/history/%s" % pid, timeout=30, base_url=base_url)
                sub, fn = find_mp4(hist, pid)
                if not fn:
                    raise RuntimeError("未找到输出视频")
                src = os.path.join(WORK, "out", sub, fn) if sub else os.path.join(WORK, "out", fn)
                if not os.path.exists(src):
                    alt = os.path.join("/root/ComfyUI/output", sub, fn)
                    src = alt if os.path.exists(alt) else src
                dst = os.path.join(out_dir, "%s.mp4" % iid)
                shutil.copyfile(src, dst)
                if spec.get("copy_scenes_dir"):
                    os.makedirs(spec["copy_scenes_dir"], exist_ok=True)
                    sc_dst = os.path.join(spec["copy_scenes_dir"], "scene_%03d.mp4" % int(it.get("i", 0)))
                    shutil.copyfile(src, sc_dst)
                    log("[ckpt] scene_%03d.mp4 ready (%d bytes)" % (int(it.get("i", 0)), os.path.getsize(sc_dst)))
                with state_lock:
                    state["items"][iid] = dict(cur, state="done", gpu=tag, file=dst, sample_sec=round(time.time() - t0, 1))
                log("%s done in %.0fs -> %s (%s)" % (iid, time.time() - t0, dst, tag))
                if mail_cfg:
                    mt = threading.Thread(
                        target=_send_shot_mail,
                        args=(mail_cfg, dst, iid, int(it.get("i", 0)), total_shots,
                              job_title, preset_label, str(it.get("speech") or ""), tag),
                        daemon=True,
                    )
                    mt.start()
                    with mail_lock:
                        mail_threads.append(mt)
            except Exception as e:  # noqa: BLE001
                log("%s SAMPLE FAILED (%s): %s" % (iid, tag, e))
                traceback.print_exc()
                with state_lock:
                    state["items"][iid] = dict(cur, state="error", gpu=tag, error="sample: " + str(e)[:600])
            flush()
            q.task_done()

    try:
        if dual_mode:
            threads = [threading.Thread(target=_worker, args=w, daemon=True) for w in workers]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        else:
            _worker(*workers[0])
    finally:
        if started_g1:
            _stop_pid_file("comfy_g1.pid")
        for mt in list(mail_threads):
            mt.join(timeout=60)

    ok = all(v.get("state") == "done" for v in state["items"].values())
    state["state"] = "done" if ok else ("budget_stop" if budget_flag["stopped"] else "partial")
    flush()
    log("batch %s finished: %s" % (batch, state["state"]))


def _tail_comfy_log(stop_evt, log_path, start_pos, log_prefix="[comfy] "):
    """Tail ComfyUI step/progress/error lines into stdout so Kaggle live logs reflect H3 progress."""
    pos = start_pos
    last_emit = 0.0
    keys = ("%|", "it/s", "s/it", "VAEDecode", "Prompt executed", "got prompt", "OOM", "OutOfMemory", "ERROR", "Error", "Exception", "Traceback", "loading", "loaded")
    while not stop_evt.is_set():
        try:
            if os.path.isfile(log_path):
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(pos)
                    chunk = f.read()
                    pos = f.tell()
                if chunk:
                    # 处理 tqdm \r 刷新，只保留最后一段进度文本
                    for raw_ln in chunk.replace("\r", "\n").splitlines():
                        ln = raw_ln.strip()
                        if not ln or not any(k in ln for k in keys):
                            continue
                        now = time.time()
                        is_prog = ("% |" in ln or "%|" in ln or "it/s" in ln or "s/it" in ln)
                        if is_prog and now - last_emit < 15.0:
                            continue
                        if is_prog:
                            last_emit = now
                        log(log_prefix + ln[:220])
        except Exception:  # noqa: BLE001
            pass
        stop_evt.wait(4.0)


def submit_and_wait(wf, label, timeout=7200, base_url=None, comfy_log=None, log_prefix="[comfy] "):
    import threading  # noqa: PLC0415
    base_url = base_url or COMFY
    comfy_log = comfy_log or os.path.join(WORK, "comfy.log")
    start_pos = os.path.getsize(comfy_log) if os.path.isfile(comfy_log) else 0
    pid = http_json("/prompt", {"prompt": wf, "client_id": "nce-h3"}, base_url=base_url)["prompt_id"]
    _last_pid[0] = pid
    log("%s submitted -> %s" % (label, pid))
    stop_evt = threading.Event()
    tail_t = threading.Thread(target=_tail_comfy_log, args=(stop_evt, comfy_log, start_pos, log_prefix), daemon=True)
    tail_t.start()
    t0 = time.time()
    last = 0
    try:
        while True:
            time.sleep(5)
            hist = http_json("/history/%s" % pid, timeout=30, base_url=base_url)
            if hist:
                entry = hist.get(pid) or {}
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    detail = ""
                    for m in status.get("messages") or []:
                        if isinstance(m, list) and m and m[0] == "execution_error":
                            info = m[1] if len(m) > 1 else {}
                            detail = "%s@%s: %s" % (info.get("node_type"), info.get("node_id"),
                                                    info.get("exception_message"))
                    raise RuntimeError("ComfyUI 执行报错(%s): %s" % (label, (detail or json.dumps(status))[:800]))
                return pid, entry
            if time.time() - t0 > timeout:
                raise RuntimeError("%s 超时（%ds）" % (label, timeout))
            if time.time() - t0 - last > 120:
                last = time.time() - t0
                log("%s running %.0fs" % (label, last))
    finally:
        stop_evt.set()
        tail_t.join(timeout=2.0)


if __name__ == "__main__":
    try:
        main_loop(sys.argv[1])
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print("FATAL: %s" % e, flush=True)
        raise
