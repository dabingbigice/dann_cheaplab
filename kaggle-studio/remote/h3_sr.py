# -*- coding: utf-8 -*-
"""ByteDance SeedVR2-7B-Sharp (480p -> 1080p) 无头视频超分模块（Kaggle T4×2）。

由 h3_notebook.py 在 ComfyUI (MiniMax-H3) 退出并释放显存后执行：
    python -u h3_sr.py <outputs_dir>

特点（质量优先）：
- 默认采用 ByteDance 旗舰 SeedVR2-7B-Sharp Q8_0 GGUF（8.23GB）+ ema_vae_fp16；
  若某张 T4 OOM 或权重异常，自动回退同系列 7B-Sharp Q4_K_M（4.43GB）重试；
- 开启 --blocks_to_swap + --swap_io_components + VAE 分块编解码 + --color_correction lab
  + --attention_mode sdpa，适配 T4 (Turing, 15.3GB, 无原生 BF16/FP8)；
- >=2 段且存在双卡时，GPU0/GPU1 动态队列并行超分，退出自动清理；
- 用 ffmpeg 精确裁切/对齐至 1080x1920（9:16）或 1920x1080（16:9），无损拷贝原 MiniMax-H3 立体声音轨；
- 校验通过才替换 outputs/scene_XXX.mp4（原 480p 备份在 /kaggle/working/h3/sr_480p/）；
- 默认关闭单镜 1080p 邮件（仅在 H3_SR_MAIL_SHOTS=1 时发送），确保最终只交付/邮件推送合并后的 1080p 成片；
- 自动补丁 inference_cli.py 移除 --dit_model 的 choices 限制以原生支持 Q8_0 GGUF；
- 解码默认采用 bs=5 + vae_decode_tile_size=256/overlap=32，避免 T4 15GB 触发 InflatedCausalConv3d 8.41GiB OOM 切片回退。
"""
import base64
import json
import os
import queue
import re
import shutil
import smtplib
import ssl
import subprocess
import sys
import threading
import time
import traceback
from email.message import EmailMessage

SR_REPO = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git"
SR_DIR = "/root/SeedVR2"
SR_MODELS = "/root/sr_models"
BACKUP_480 = "/kaggle/working/h3/sr_480p"

PRIMARY_MODEL = os.environ.get("H3_SR_MODEL") or "seedvr2_ema_7b_sharp-Q8_0.gguf"
PRIMARY_REPO = os.environ.get("H3_SR_REPO") or "cmeka/SeedVR2-GGUF"
FALLBACK_MODEL = "seedvr2_ema_7b_sharp-Q4_K_M.gguf"
FALLBACK_REPO = "AInVFX/SeedVR2_comfyUI"
VAE_MODEL = "ema_vae_fp16.safetensors"
VAE_REPO = "numz/SeedVR2_comfyUI"


_LOG_LOCK = threading.Lock()
_SR_LOG_PATH = "/kaggle/working/outputs/sr.log"


def log(msg):
    line = time.strftime("[%H:%M:%S] ") + str(msg)
    with _LOG_LOCK:
        print(line, flush=True)
        try:
            os.makedirs(os.path.dirname(_SR_LOG_PATH), exist_ok=True)
            with open(_SR_LOG_PATH, "a", encoding="utf-8") as _lf:
                _lf.write(line + "\n")
        except Exception:  # noqa: BLE001
            pass


def _run(cmd, timeout=3600, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)


def _cuda_count():
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], text=True, timeout=10)
        return len([ln for ln in out.splitlines() if ln.strip().startswith("GPU ")])
    except Exception:  # noqa: BLE001
        return 1


def _probe_video(path):
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-show_entries", "format=duration",
             "-of", "json", path],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode != 0:
            return 0, 0, 0.0
        d = json.loads(r.stdout or "{}")
        st = (d.get("streams") or [{}])[0]
        return int(st.get("width") or 0), int(st.get("height") or 0), float((d.get("format") or {}).get("duration") or 0)
    except Exception:  # noqa: BLE001
        return 0, 0, 0.0


def _patch_seedvr2_cli():
    """移除 inference_cli.py 中 --dit_model 的 choices= 限制，原生放行本地 Q8_0 sharp GGUF。"""
    cli = os.path.join(SR_DIR, "inference_cli.py")
    if not os.path.isfile(cli):
        return
    try:
        src = open(cli, encoding="utf-8", errors="replace").read()
    except OSError:
        return
    if "SEEDVR2_PATCH_ALLOW_ANY_DIT" in src:
        return
    # 用括号深度匹配精确定位 add_argument("--dit_model", ...) 内的 choices=... 参数并整段移除
    idx = src.find('"--dit_model"')
    if idx < 0:
        idx = src.find("'--dit_model'")
    n = 0
    new_src = src
    if idx >= 0:
        call_start = src.rfind("add_argument(", 0, idx)
        if call_start >= 0:
            p = call_start + len("add_argument(")
            depth = 1
            while p < len(src) and depth > 0:
                ch = src[p]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                p += 1
            call_end = p
            seg = src[call_start:call_end]
            ci = seg.find("choices=")
            if ci >= 0:
                j = ci + len("choices=")
                d = 0
                while j < len(seg):
                    ch = seg[j]
                    if ch in "([{":
                        d += 1
                    elif ch in ")]}":
                        if d == 0:
                            break
                        d -= 1
                    elif ch == "," and d == 0:
                        j += 1
                        break
                    j += 1
                new_seg = seg[:ci] + seg[j:]
                new_src = src[:call_start] + new_seg + src[call_end:] + "\n# SEEDVR2_PATCH_ALLOW_ANY_DIT\n"
                n = 1
    if not n:
        log("WARN patch SeedVR2 CLI: --dit_model choices not found (skip)")
        return
    try:
        compile(new_src, cli, "exec")
        with open(cli, "w", encoding="utf-8") as fh:
            fh.write(new_src)
        log("patched inference_cli.py: unlocked --dit_model for %s" % PRIMARY_MODEL)
    except SyntaxError as _se:
        log("WARN patch SeedVR2 CLI syntax error (%s), kept original" % _se)


def _ensure_repo_and_deps():
    if not os.path.isdir(os.path.join(SR_DIR, ".git")):
        log("cloning SeedVR2 CLI repo ...")
        r = _run(["git", "clone", "--depth", "1", SR_REPO, SR_DIR], timeout=300)
        if r.returncode != 0:
            raise RuntimeError("git clone SeedVR2 failed: %s" % (r.stderr or r.stdout)[-300:])
    _patch_seedvr2_cli()
    deps = [
        "einops", "omegaconf>=2.3.0", "peft>=0.17.0",
        "rotary_embedding_torch>=0.5.3", "opencv-python", "gguf", "psutil", "matplotlib",
    ]
    log("installing SeedVR2 lightweight deps ...")
    r = _run([sys.executable, "-m", "pip", "install", "-q"] + deps, timeout=600)
    if r.returncode != 0:
        log("WARN pip deps rc=%d: %s" % (r.returncode, (r.stderr or "")[-200:]))


def _download_model(repo, filename):
    os.makedirs(SR_MODELS, exist_ok=True)
    target = os.path.join(SR_MODELS, filename)
    if os.path.isfile(target) and os.path.getsize(target) > 100 * 1024 * 1024:
        return target
    log("downloading %s from %s ..." % (filename, repo))
    code = (
        "from huggingface_hub import hf_hub_download\n"
        "import os, shutil\n"
        "p = hf_hub_download(repo_id=%r, filename=%r, local_dir=%r)\n"
        "dst = os.path.join(%r, os.path.basename(%r))\n"
        "if os.path.abspath(p) != os.path.abspath(dst):\n"
        "    shutil.move(p, dst)\n"
        "print('SR_DL:' + dst)\n"
    ) % (repo, filename, os.path.join(SR_MODELS, "_dl"), SR_MODELS, filename)
    r = _run([sys.executable, "-c", code], timeout=3600)
    if r.returncode != 0 or not os.path.isfile(target):
        raise RuntimeError("download %s failed: %s" % (filename, (r.stderr or r.stdout)[-300:]))
    log("downloaded %s (%.2f GB)" % (filename, os.path.getsize(target) / (1024.0 ** 3)))
    return target


def _load_mail_cfg():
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
    return None


def _send_sr_mail(mail_cfg, mp4_path, iid, idx_i, total_shots, title="", model_name="", gpu_tag=""):
    if not mail_cfg or not os.path.isfile(mp4_path):
        return
    size = os.path.getsize(mp4_path)
    if size <= 10000 or size > 45 * 1024 * 1024:
        log("WARN mail_sr %s skipped (size=%d)" % (iid, size))
        return
    fname = "scene_%03d_1080p.mp4" % int(idx_i)
    subj = "AI短剧 1080p 分镜 %s (%d/%d)%s" % (iid, int(idx_i) + 1, max(1, int(total_shots or 1)), (" · " + title) if title else "")
    lines = [
        "SeedVR2 超分已完成（480p → 1080p），保留 MiniMax-H3 原生立体声音轨。",
        "镜头：%s（第 %d/%d 幕%s）" % (iid, int(idx_i) + 1, max(1, int(total_shots or 1)), (" · " + gpu_tag) if gpu_tag else ""),
    ]
    if title:
        lines.append("剧集：%s" % title)
    if model_name:
        lines.append("超分模型：%s" % model_name)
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
            with smtplib.SMTP_SSL(mail_cfg["host"], int(mail_cfg["port"]), context=ctx, timeout=60) as s:
                s.login(mail_cfg["user"], mail_cfg["auth_code"])
                s.send_message(msg)
            log("mail_sr %s sent ok (%d bytes)" % (iid, size))
            return
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(2 + attempt * 2)
    safe_err = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "***", str(last_err or ""))
    safe_err = safe_err.replace(mail_cfg.get("auth_code") or "\x00", "***")[:120]
    log("WARN mail_sr %s failed: %s" % (iid, safe_err))


def _remux_1080p(raw_up, orig_480, out_final, target_w, target_h):
    vf = "scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,setsar=1" % (
        target_w, target_h, target_w, target_h,
    )
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", raw_up, "-i", orig_480,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-vf", vf,
        "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-shortest", "-movflags", "+faststart",
        out_final,
    ]
    r = _run(cmd, timeout=600)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg remux 1080p failed: %s" % (r.stderr or "")[-300:])


def _run_seedvr2_once(src_mp4, out_dir, dit_model, gpu_id, batch_size, blocks_to_swap, backend="ffmpeg", dec_tile=256, dec_overlap=32):
    os.makedirs(out_dir, exist_ok=True)
    raw_out = os.path.join(out_dir, "up_raw.mp4")
    if os.path.isfile(raw_out):
        os.remove(raw_out)
    cli = os.path.join(SR_DIR, "inference_cli.py")
    cmd = [
        sys.executable, "-u", cli, src_mp4,
        "--output", raw_out,
        "--output_format", "mp4",
        "--video_backend", backend,
        "--model_dir", SR_MODELS,
        "--dit_model", dit_model,
        "--resolution", "1080",
        "--batch_size", str(int(batch_size)),
        "--uniform_batch_size",
        "--temporal_overlap", "1",
        "--color_correction", "lab",
        "--attention_mode", "sdpa",
        "--dit_offload_device", "cpu",
        "--vae_offload_device", "cpu",
        "--blocks_to_swap", str(int(blocks_to_swap)),
        "--swap_io_components",
        "--vae_encode_tiled",
        "--vae_encode_tile_size", "512",
        "--vae_encode_tile_overlap", "64",
        "--vae_decode_tiled",
        "--vae_decode_tile_size", str(int(dec_tile)),
        "--vae_decode_tile_overlap", str(int(dec_overlap)),
        "--cuda_device", str(int(gpu_id)),
    ]
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["HF_HOME"] = os.path.join(SR_MODELS, "hf")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
    tail = []
    last_prog_ts = 0.0
    keys = (
        "Error", "ERROR", "OOM", "OutOfMemory", "Exception", "Traceback",
        "Saved", "Complete", "Processing", "Upscal", "Loading", "loaded",
        "block", "swap", "tile", "VRAM", "RAM", "batch", "frame", "model",
        "%|", "it/s", "s/it",
    )
    for raw_ln in p.stdout:
        ln = raw_ln.strip()
        if not ln:
            continue
        tail.append(ln)
        if len(tail) > 60:
            tail.pop(0)
        if any(k in ln for k in keys):
            is_prog = ("% |" in ln or "%|" in ln or "it/s" in ln or "s/it" in ln)
            now = time.time()
            if is_prog and now - last_prog_ts < 10.0:
                continue
            if is_prog:
                last_prog_ts = now
            log("[sr:g%d] %s" % (int(gpu_id), ln[:220]))
    p.wait()
    if p.returncode != 0:
        raise RuntimeError("SeedVR2 rc=%d: %s" % (p.returncode, " | ".join(tail[-6:])[-400:]))
    if os.path.isfile(raw_out) and os.path.getsize(raw_out) > 50000:
        return raw_out
    cands = [
        os.path.join(out_dir, f) for f in os.listdir(out_dir)
        if f.lower().endswith(".mp4") and os.path.getsize(os.path.join(out_dir, f)) > 50000
    ]
    if cands:
        cands.sort(key=lambda x: os.path.getmtime(x), reverse=True)
        return cands[0]
    raise RuntimeError("SeedVR2 produced no mp4 output")


def upscale_dir(outputs_dir):
    aspect = str(os.environ.get("H3_SR_ASPECT") or "9:16").strip()
    target_w, target_h = (1080, 1920) if aspect == "9:16" else (1920, 1080)
    want_dual = str(os.environ.get("H3_SR_DUAL_GPU") or "1").strip() not in ("0", "false", "False")
    job_title = str(os.environ.get("H3_SR_TITLE") or "")
    scenes = sorted(f for f in os.listdir(outputs_dir) if re.match(r"^scene_\d{3}\.mp4$", f))
    if not scenes:
        log("no scene_*.mp4 found, skip SR")
        return {"ok": True, "upgraded": 0, "total": 0}

    _ensure_repo_and_deps()
    _download_model(VAE_REPO, VAE_MODEL)

    # 优先下载旗舰 7B-Sharp Q8_0；失败自动回退 7B-Sharp Q4_K_M
    active_model = PRIMARY_MODEL
    try:
        _download_model(PRIMARY_REPO, PRIMARY_MODEL)
    except Exception as _e:  # noqa: BLE001
        log("WARN primary %s download failed (%s), switching to %s" % (PRIMARY_MODEL, str(_e)[:140], FALLBACK_MODEL))
        _download_model(FALLBACK_REPO, FALLBACK_MODEL)
        active_model = FALLBACK_MODEL

    os.makedirs(BACKUP_480, exist_ok=True)
    want_mail_shots = str(os.environ.get("H3_SR_MAIL_SHOTS") or "0").strip().lower() in ("1", "true", "yes")
    mail_cfg = _load_mail_cfg() if want_mail_shots else None
    mail_threads = []
    mail_lock = threading.Lock()
    fb_dl_lock = threading.Lock()
    fb_ready = {"ok": active_model == FALLBACK_MODEL}

    def _ensure_fallback():
        with fb_dl_lock:
            if not fb_ready["ok"]:
                _download_model(FALLBACK_REPO, FALLBACK_MODEL)
                fb_ready["ok"] = True

    ngpu = _cuda_count()
    gpu_ids = [0, 1] if (want_dual and ngpu >= 2 and len(scenes) >= 2) else [0]
    log("sr start: %d shots | target=%dx%d | model=%s | gpus=%s | mail_shots=%s | dec_tile=256" % (
        len(scenes), target_w, target_h, active_model, gpu_ids, want_mail_shots))

    q = queue.Queue()
    for fn in scenes:
        q.put(fn)
    done_lock = threading.Lock()
    upgraded = {"n": 0}

    def _worker(gid):
        while True:
            try:
                fn = q.get_nowait()
            except queue.Empty:
                return
            m = re.search(r"(\d{3})", fn)
            idx_i = int(m.group(1)) if m else 0
            iid = "s%02d" % idx_i
            src = os.path.join(outputs_dir, fn)
            w0, h0, _d0 = _probe_video(src)
            if min(w0, h0) >= 1000:
                log("sr %s already %dx%d, skip" % (iid, w0, h0))
                q.task_done()
                continue
            bak = os.path.join(BACKUP_480, fn)
            shutil.copyfile(src, bak)
            work_sub = os.path.join("/root/sr_work", iid)
            if os.path.isdir(work_sub):
                shutil.rmtree(work_sub, ignore_errors=True)
            os.makedirs(work_sub, exist_ok=True)
            t0 = time.time()
            used_model = active_model
            raw_up = None
            # 统一 bs=5 + dec_tile=256，避免 T4 15GB 解码触发 InflatedCausalConv3d 8.41GiB OOM 切片回退
            attempts = [(active_model, 5, 24 if "Q8_0" in active_model else 16, "ffmpeg"),
                        (active_model, 5, 24 if "Q8_0" in active_model else 16, "opencv")]
            if active_model != FALLBACK_MODEL:
                attempts.append((FALLBACK_MODEL, 5, 16, "ffmpeg"))
            last_err = None
            for mdl, bs, bts, be in attempts:
                try:
                    if mdl == FALLBACK_MODEL and not fb_ready["ok"]:
                        _ensure_fallback()
                    log("sr %s start (g%d model=%s bs=%d swap=%d be=%s)" % (iid, gid, mdl, bs, bts, be))
                    raw_up = _run_seedvr2_once(bak, work_sub, mdl, gid, bs, bts, backend=be)
                    used_model = mdl
                    break
                except Exception as _ae:  # noqa: BLE001
                    last_err = _ae
                    log("WARN sr %s attempt failed (%s/%s): %s" % (iid, mdl, be, str(_ae)[:180]))
            try:
                if not raw_up:
                    raise RuntimeError(str(last_err or "all SR attempts failed"))
                tmp_final = os.path.join(work_sub, "final_1080p.mp4")
                _remux_1080p(raw_up, bak, tmp_final, target_w, target_h)
                fw, fh, fd = _probe_video(tmp_final)
                if fw != target_w or fh != target_h or fd < 0.5 or os.path.getsize(tmp_final) < 100000:
                    raise RuntimeError("verify 1080p failed: %dx%d %.2fs %dB" % (fw, fh, fd, os.path.getsize(tmp_final)))
                shutil.copyfile(tmp_final, src)
                with done_lock:
                    upgraded["n"] += 1
                log("sr %s done in %.0fs -> %dx%d (%.2f MB, model=%s, g%d)" % (
                    iid, time.time() - t0, fw, fh, os.path.getsize(src) / (1024.0 ** 2), used_model, gid))
                if mail_cfg:
                    mt = threading.Thread(
                        target=_send_sr_mail,
                        args=(mail_cfg, src, iid, idx_i, len(scenes), job_title, used_model, "g%d" % gid),
                        daemon=True,
                    )
                    mt.start()
                    with mail_lock:
                        mail_threads.append(mt)
            except Exception as _fe:  # noqa: BLE001
                log("WARN sr %s keeping 480p fallback: %s" % (iid, str(_fe)[:200]))
                traceback.print_exc()
            finally:
                shutil.rmtree(work_sub, ignore_errors=True)
            q.task_done()

    threads = [threading.Thread(target=_worker, args=(gid,), daemon=True) for gid in gpu_ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for mt in list(mail_threads):
        mt.join(timeout=60)
    log("SR ALL DONE upgraded=%d/%d target=%dx%d" % (upgraded["n"], len(scenes), target_w, target_h))
    return {"ok": upgraded["n"] > 0, "upgraded": upgraded["n"], "total": len(scenes)}


if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/outputs"
    upscale_dir(out_dir)
