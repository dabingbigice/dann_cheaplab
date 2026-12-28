# -*- coding: utf-8 -*-
"""Kaggle 原生音画（Kandinsky 6.0 Lite Distill）批量生成执行器 —— 断点续跑版。

运行位置：Kaggle 交互会话（2×T4）。
目录约定：
  /kaggle/working/nce_native/
    tasks.json           全量任务列表（按课文顺序、镜号顺序）
    local_done.json      本机已下载保存完成的 {"uid:prompt_hash"} 列表（跨会话/跨账号续跑免重跑）
    STOP                 存在即优雅暂停（完成当前正在采样+解码的镜头后退出）
    clips/<uid>.mp4      完成的单镜原生 MP4（带 44.1kHz 音轨）
    clips/<uid>.ok.json  完成标记（含 prompt_hash，原子写入；半文件绝不算完成）
    status.json          供本地控制器 / 8799 轮询的轻量状态（REST contents 直接读）
    native_live.log      所有进程统一追加的实时日志（带 [enc]/[w0]/[w1]/[sup] 前缀）
  /tmp/k6_emb/<uid>.pt   文本嵌入缓存（断点：存在即跳过编码）
  /tmp/k6_lat/<uid>.pt   采样 latent 缓存（断点：采样完未解码崩溃时直接续解码，不重采样）
"""
from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import wave

# 本文件实际在 Kaggle(Linux) 上执行；本机 import（静态检查/单测）时不能因为
# fcntl / torch 缺失而失败，否则任何本地工具链都读不到这个模块。
try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
try:
    import msvcrt
except ImportError:  # Linux
    msvcrt = None
try:
    import numpy as np
    import torch
except ImportError:  # 本机没有 GPU 运行时
    np = None
    torch = None


def _flock(fd, blocking=True):
    """跨平台排他锁（Linux: fcntl / Windows: msvcrt），保证本地调试与远端行为一致。"""
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB))
        return
    if msvcrt is not None:
        msvcrt.locking(fd, msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
        return
    raise OSError("当前平台不支持文件锁")


def _funlock(fd):
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
    elif msvcrt is not None:
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


MODEL_DIR = "/tmp/k6_weights"
BASE = "/kaggle/working/nce_native"
EMB_DIR = "/tmp/k6_emb"
LAT_DIR = "/tmp/k6_lat"
CLIPS_DIR = os.path.join(BASE, "clips")
CLAIM_DIR = os.path.join(BASE, "claims")
ERR_DIR = os.path.join(BASE, "errs")
HB_DIR = os.path.join(BASE, "hb")
STOP_FILE = os.path.join(BASE, "STOP")
TASKS_PATH = os.path.join(BASE, "tasks.json")
LOCAL_DONE_PATH = os.path.join(BASE, "local_done.json")
STATUS_PATH = os.path.join(BASE, "status.json")
LIVE_LOG = os.path.join(BASE, "native_live.log")
ACTIVE_UIDS_PATH = os.path.join(BASE, "active_uids.json")
PHASE_PATH = os.path.join(BASE, "phase.txt")

CHUNK_LESSONS = 8          # 每批处理 8 课：先集中编码嵌入释放显存，再双卡并行采样解码
MAX_ATTEMPTS = 3           # 单镜最多重试次数（本轮运行内）
CHUNK_REENCODE_RETRY = 3

if os.name != "nt":  # 远端 Linux 专用目录；本机 import 时不要在盘上造 /kaggle 目录树
    for _d in (BASE, EMB_DIR, LAT_DIR, CLIPS_DIR, CLAIM_DIR, ERR_DIR, HB_DIR):
        os.makedirs(_d, exist_ok=True)


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), str(msg))
    print(line, flush=True)


def jload(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def jsave_atomic(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    tmp = os.path.join(d, ".%s.%d.%d.tmp" % (os.path.basename(path), os.getpid(), int(time.time() * 1000)))
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def torch_save_atomic(obj, path):
    tmp = path + ".part.%d" % os.getpid()
    torch.save(obj, tmp)
    os.replace(tmp, path)


class Flock:
    def __init__(self, name):
        self.p = os.path.join(BASE, name + ".flock")
        self.f = None

    def __enter__(self):
        self.f = open(self.p, "w")
        _flock(self.f.fileno(), blocking=True)
        return self

    def __exit__(self, *a):
        try:
            _funlock(self.f.fileno())
        except Exception:  # noqa: BLE001
            pass
        self.f.close()


def set_phase(ph):
    with open(PHASE_PATH, "w", encoding="utf-8") as f:
        f.write(ph)


def get_phase():
    try:
        return open(PHASE_PATH, encoding="utf-8").read().strip()
    except Exception:  # noqa: BLE001
        return ""


def tasks_by_id(tasks, uid):
    for t in tasks:
        if t.get("uid") == uid:
            return t
    return {}


def pid_alive(pid):
    if not pid or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        with open("/proc/%d/stat" % int(pid)) as f:
            st = f.read().split()[2]
        return st != "Z"
    except Exception:  # noqa: BLE001
        return False


def load_local_done():
    arr = jload(LOCAL_DONE_PATH, [])
    return set(arr if isinstance(arr, list) else [])


def emb_path(uid):
    return os.path.join(EMB_DIR, uid + ".pt")


def lat_path(uid):
    return os.path.join(LAT_DIR, uid + ".pt")


def mp4_path(uid):
    return os.path.join(CLIPS_DIR, uid + ".mp4")


def ok_path(uid):
    return os.path.join(CLIPS_DIR, uid + ".ok.json")


def err_path(uid):
    return os.path.join(ERR_DIR, uid + ".json")


def claim_path(uid):
    return os.path.join(CLAIM_DIR, uid + ".claim")


def is_done(task, local_done=None):
    if local_done is None:
        local_done = load_local_done()
    key = "%s:%s" % (task["uid"], task.get("prompt_hash", ""))
    if key in local_done:
        return True
    p_ok, p_mp4 = ok_path(task["uid"]), mp4_path(task["uid"])
    if os.path.exists(p_ok) and os.path.exists(p_mp4) and os.path.getsize(p_mp4) > 60000:
        rec = jload(p_ok, {})
        return rec.get("prompt_hash") == task.get("prompt_hash")
    return False


def attempts_of(uid):
    return int(jload(err_path(uid), {}).get("attempts") or 0)


def bump_attempt(uid, err_msg):
    with Flock("err"):
        d = jload(err_path(uid), {})
        d["attempts"] = int(d.get("attempts") or 0) + 1
        d["error"] = str(err_msg)[:300]
        d["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        jsave_atomic(err_path(uid), d)
    return d["attempts"]


def valid_lat(uid, ph):
    p = lat_path(uid)
    if not (os.path.exists(p) and os.path.getsize(p) > 100000):
        return False
    return True


# ------------------------------------------------------------------ ffmpeg 封装与解码

def save_mp4_ffmpeg(frames_arr, wav_1d, out_mp4):
    sr = 44100
    pcm = (np.clip(wav_1d, -1.0, 1.0) * 32767.0).astype(np.int16)
    wav_path = out_mp4 + ".%d.wav" % os.getpid()
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    h, w = frames_arr[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h), "-r", "24", "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for fr in frames_arr:
            p.stdin.write(fr.tobytes())
        p.stdin.close()
        _, err = p.communicate(timeout=180)
    finally:
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass
    if p.returncode != 0:
        raise RuntimeError("ffmpeg encode failed: " + (err or b"").decode(errors="replace")[-400:])
    return out_mp4


def probe_duration(path):
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           capture_output=True, text=True, timeout=30)
        return round(float((p.stdout or "0").strip()), 2)
    except Exception:  # noqa: BLE001
        return 0.0


def decode_latents_fp16(pipe, video_lat, audio_lat, dev, out_final):
    t_d0 = time.time()
    pipe.transformer.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    with torch.inference_mode():
        pipe.vae.to(dev)
        z = (video_lat.to(device=dev, dtype=pipe.vae.dtype) / pipe.vae.config.scaling_factor)
        vid = pipe.vae.decode(z, return_dict=False)[0]
        frames_arr = ((vid[0].permute(1, 2, 3, 0).float().cpu().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8).numpy()
        del vid, z
        pipe.vae.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        pipe.audio_vae.to(dev)
        pipe.vocoder.to(dev)
        al = audio_lat.to(device=dev, dtype=pipe.audio_vae.dtype) / pipe.audio_vae.config.scaling_factor
        mel = pipe.audio_vae.decode(al, return_dict=False)[0]
        wav = pipe.vocoder(mel.to(pipe.vocoder.dtype), return_dict=False)[0][:, 0].float().cpu().numpy()
        del al, mel
        pipe.audio_vae.to("cpu")
        pipe.vocoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
    n_frames = int(video_lat.shape[2] - 1) * 4 + 1
    wav = wav[:int(44100 * n_frames / 24)]
    out_tmp = out_final + ".part.%d.mp4" % os.getpid()
    save_mp4_ffmpeg(frames_arr, wav, out_tmp)
    dur = probe_duration(out_tmp)
    # 插镜可能是 61 帧（约 2.5 秒），阈值按 >1s 判定，避免把正常短插镜误判失败
    if dur < 1.0 or not os.path.exists(out_tmp) or os.path.getsize(out_tmp) < 60000:
        raise RuntimeError("解码产物异常 duration=%s size=%s" % (dur, os.path.getsize(out_tmp) if os.path.exists(out_tmp) else 0))
    os.replace(out_tmp, out_final)
    return out_final, round(time.time() - t_d0, 1), dur


# ------------------------------------------------------------------ 权重检查/下载

def ensure_deps():
    """新 Kaggle 镜像可能缺少 bitsandbytes（4bit 文本编码器需要），自动补装，避免新会话手工操作。"""
    try:
        import bitsandbytes  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        log("[sup] 缺少 bitsandbytes，自动安装 bitsandbytes>=0.46.1 ...")
        try:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes>=0.46.1"],
                               capture_output=True, text=True, timeout=300)
            log("[sup] bitsandbytes 自动安装完成 rc=%s" % r.returncode)
        except Exception as e:  # noqa: BLE001
            log("[sup] bitsandbytes 自动安装失败：%s" % str(e)[:160])
        return False


def ensure_weights():
    if os.path.exists(os.path.join(MODEL_DIR, "model_index.json")):
        return True
    set_phase("downloading_weights")
    log("[sup] 模型权重不存在，开始下载 Kandinsky-6.0-Lite-distill 到 %s（支持断点续传）..." % MODEL_DIR)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import snapshot_download
    snapshot_download(
        "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers",
        local_dir=MODEL_DIR,
        allow_patterns=["*.json", "*.txt", "*.jinja", "*.model",
                        "transformer/*", "vae/*", "audio_vae/*", "vocoder/*",
                        "text_encoder/*", "text_encoder_2/*", "tokenizer/*", "tokenizer_2/*", "scheduler/*"],
        ignore_patterns=["*.md", "*.webp", "assets/*", ".gitattributes"],
        max_workers=8,
    )
    log("[sup] 模型权重下载完成")
    return True


# ------------------------------------------------------------------ 阶段 1：嵌入编码子进程

def run_encoder(uids):
    from transformers import (
        Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor,
        CLIPTextModel, CLIPTokenizer, BitsAndBytesConfig,
    )
    from diffusers import Kandinsky6TI2VAPipeline

    all_tasks = {t["uid"]: t for t in jload(TASKS_PATH, [])}
    todo = [all_tasks[u] for u in uids if u in all_tasks and not os.path.exists(emb_path(u))]
    if not todo:
        log("[enc] 本批嵌入已全部就绪（跳过编码）")
        return 0

    t0 = time.time()
    log("[enc] 加载 4bit Qwen2.5-VL 文本编码器（待编码 %d 条）..." % len(todo))
    qconf = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
        llm_int8_skip_modules=["visual"],
    )
    te = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, subfolder="text_encoder", quantization_config=qconf, dtype=torch.float16,
        device_map="cuda:0", attn_implementation="sdpa",
    )
    tok = Qwen2_5_VLProcessor.from_pretrained(MODEL_DIR, subfolder="tokenizer")
    te2 = CLIPTextModel.from_pretrained(MODEL_DIR, subfolder="text_encoder_2", dtype=torch.float16).to("cuda:0")
    tok2 = CLIPTokenizer.from_pretrained(MODEL_DIR, subfolder="tokenizer_2")
    log("[enc] 编码器加载完成 %.1fs，开始编码..." % (time.time() - t0))
    dev = torch.device("cuda:0")

    done_cnt = 0
    with torch.inference_mode():
        for i in range(0, len(todo), 2):
            if os.path.exists(STOP_FILE):
                log("[enc] 收到暂停信号，已编码部分已落盘，退出编码")
                break
            batch = [x for x in todo[i:i + 2] if not os.path.exists(emb_path(x["uid"]))]
            if not batch:
                continue
            texts = [x["prompt"] for x in batch]
            pe, ppe, pm = Kandinsky6TI2VAPipeline._get_prompt_embeds(texts, tok, te, tok2, te2, 1024, dev)
            for j, item in enumerate(batch):
                rec = {
                    "pe": pe[j:j + 1].to(torch.float16).cpu(),
                    "ppe": ppe[j:j + 1].to(torch.float16).cpu(),
                    "pm": pm[j:j + 1].cpu() if pm is not None else None,
                    "ph": item.get("prompt_hash", ""),
                }
                torch_save_atomic(rec, emb_path(item["uid"]))
                done_cnt += 1
            if (i // 2) % 3 == 0 or i + 2 >= len(todo):
                log("[enc] 进度 %d/%d（本轮新编码 %d）uid=%s" % (min(i + len(batch), len(todo)), len(todo), done_cnt, batch[0]["uid"]))

    del te, te2, tok, tok2, qconf
    gc.collect()
    torch.cuda.empty_cache()
    log("[enc] 编码阶段结束（新编码 %d 条，耗时 %.1fs），显存已释放" % (done_cnt, time.time() - t0))
    return 0


# ------------------------------------------------------------------ 阶段 2：双卡采样解码 worker

def _claim_next(my_pid, tasks, active_uids, local_done):
    with Flock("queue"):
        for uid in active_uids:
            t = tasks.get(uid)
            if not t or is_done(t, local_done):
                continue
            if attempts_of(uid) >= MAX_ATTEMPTS:
                continue
            cp = claim_path(uid)
            if os.path.exists(cp):
                try:
                    other_pid = int(open(cp).read().split()[0])
                except Exception:  # noqa: BLE001
                    other_pid = -1
                if other_pid != my_pid and pid_alive(other_pid):
                    continue
            # 写入认领文件（覆盖死进程残留）
            with open(cp, "w") as f:
                f.write("%d %f" % (my_pid, time.time()))
            return t
    return None


def run_worker(gpu_tag, active_uids):
    from diffusers import (
        Kandinsky6TI2VAPipeline, Kandinsky6Transformer3DModel, AutoencoderKLHunyuanVideo,
        MMAudioVAE, MMAudioVocoder, PiflowScheduler,
    )
    dev = torch.device("cuda:0")  # CUDA_VISIBLE_DEVICES 已限定单卡
    my_pid = os.getpid()
    tasks = {t["uid"]: t for t in jload(TASKS_PATH, [])}
    local_done = load_local_done()

    log("[w%s] 加载 transformer fp16 与解码器..." % gpu_tag)
    transformer = Kandinsky6Transformer3DModel.from_pretrained(MODEL_DIR, subfolder="transformer", torch_dtype=torch.float16)
    vae = AutoencoderKLHunyuanVideo.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=torch.float16)
    audio_vae = MMAudioVAE.from_pretrained(MODEL_DIR, subfolder="audio_vae", torch_dtype=torch.float16)
    vocoder = MMAudioVocoder.from_pretrained(MODEL_DIR, subfolder="vocoder", torch_dtype=torch.float16)
    pipe = Kandinsky6TI2VAPipeline(
        transformer=transformer, vae=vae, text_encoder=None, tokenizer=None,
        text_encoder_2=None, tokenizer_2=None,
        scheduler=PiflowScheduler.from_pretrained(MODEL_DIR, subfolder="scheduler"),
        audio_vae=audio_vae, vocoder=vocoder,
    )
    pipe.vae.enable_tiling(
        tile_sample_min_height=128, tile_sample_min_width=128,
        tile_sample_min_num_frames=12, tile_sample_stride_height=96,
        tile_sample_stride_width=96, tile_sample_stride_num_frames=9,
    )
    pipe.transformer.to(dev)
    log("[w%s] 模型就绪，开始从断点队列领任务（本批 %d 个）" % (gpu_tag, len(active_uids)))

    while True:
        if os.path.exists(STOP_FILE):
            log("[w%s] 检测到 STOP，安全退出（已完成镜头全部保留）" % gpu_tag)
            break
        tasks = {t["uid"]: t for t in jload(TASKS_PATH, [])}
        t = _claim_next(my_pid, tasks, active_uids, local_done)
        if not t:
            log("[w%s] 本批可执行任务已全部完成或超出重试上限，worker 退出" % gpu_tag)
            break

        uid = t["uid"]
        ph = t.get("prompt_hash", "")
        t_start = time.time()
        hb_file = os.path.join(HB_DIR, "gpu%s.json" % gpu_tag)
        try:
            # 1) 若已有 latent（上次解码前崩溃），直接续解码不重复采样
            video_lat = audio_lat = None
            if valid_lat(uid, ph):
                try:
                    obj = torch.load(lat_path(uid), weights_only=False, map_location="cpu")
                    if obj.get("ph") == ph:
                        video_lat, audio_lat = obj["v"], obj["a"]
                        log("[w%s] 复用已存 latent 断点续解码 %s" % (gpu_tag, uid))
                except Exception as e:  # noqa: BLE001
                    log("[w%s] latent 读取失败将重采样 %s: %s" % (gpu_tag, uid, str(e)[:120]))

            if video_lat is None:
                eobj = torch.load(emb_path(uid), weights_only=False, map_location="cpu")
                if eobj.get("ph") not in ("", ph):
                    # 提示词改过导致嵌入过期：删除等待下轮重编码
                    log("[w%s] %s 嵌入 hash 不匹配，移除等待重编码" % (gpu_tag, uid))
                    try:
                        os.remove(emb_path(uid))
                    except OSError:
                        pass
                    raise RuntimeError("embedding hash mismatch (will re-encode on next pass)")

                jsave_atomic(hb_file, {"gpu": gpu_tag, "uid": uid, "lesson": t["lesson"], "idx": t["idx"],
                                       "stage": "sampling", "t0": t_start, "pid": my_pid})

                def _enc(prompt=None, _e=eobj, **kw):
                    pe = _e["pe"].to(device=dev, dtype=torch.float16)
                    ppe = _e["ppe"].to(device=dev, dtype=torch.float16)
                    pm = _e["pm"].to(device=dev) if _e.get("pm") is not None else None
                    return pe, ppe, pm, None, None, None

                pipe.encode_prompt = _enc
                # 上一条解码会把 transformer 移到 CPU，每镜采样前必须重新放回 GPU
                pipe.transformer.to(dev)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    res = pipe(
                        prompt=t["prompt"], height=int(t.get("height", 480)), width=int(t.get("width", 864)),
                        num_frames=int(t.get("frames", 121)), num_inference_steps=int(t.get("steps", 10)),
                        guidance_scale=1.0,
                        generator=torch.Generator(device="cuda").manual_seed(int(t.get("seed", 42))),
                        sample_audio=True, output_type="latent",
                    )
                torch.cuda.synchronize()
                sample_sec = time.time() - t_start
                vram_gb = torch.cuda.max_memory_allocated() / 1e9
                video_lat = res.frames.detach().cpu()
                audio_lat = res.audio.detach().cpu()
                torch_save_atomic({"v": video_lat, "a": audio_lat, "ph": ph}, lat_path(uid))
                del res
                log("[w%s] SAMPLED %s (L%s 镜%d) 采样 %.0fs 峰值显存 %.2fGB，开始解码" % (
                    gpu_tag, uid, t["lesson"], t["idx"] + 1, sample_sec, vram_gb))
            else:
                sample_sec = 0.0

            jsave_atomic(hb_file, {"gpu": gpu_tag, "uid": uid, "lesson": t["lesson"], "idx": t["idx"],
                                   "stage": "decoding", "t0": time.time(), "pid": my_pid})
            out_final = mp4_path(uid)
            path, dsec, dur = decode_latents_fp16(pipe, video_lat, audio_lat, dev, out_final)
            del video_lat, audio_lat
            jsave_atomic(ok_path(uid), {
                "uid": uid, "prompt_hash": ph, "size": os.path.getsize(out_final), "dur": dur,
                "sample_sec": round(sample_sec, 1), "decode_sec": dsec,
                "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            if os.path.exists(claim_path(uid)):
                try:
                    os.remove(claim_path(uid))
                except OSError:
                    pass
            try:
                os.remove(hb_file)
            except OSError:
                pass
            log("[w%s] DONE %s (L%s 镜%d) 解码 %.0fs → %s（本轮单镜总耗时 %.1f 分钟）" % (
                gpu_tag, uid, t["lesson"], t["idx"] + 1, dsec, path, (time.time() - t_start) / 60.0))

        except Exception as ex:  # noqa: BLE001
            traceback.print_exc()
            att = bump_attempt(uid, str(ex))
            log("[w%s] FAILED %s（第 %d 次失败）: %s" % (gpu_tag, uid, att, str(ex)[:260]))
            try:
                pipe.transformer.to(dev)
            except Exception:  # noqa: BLE001
                pass
            pipe.vae.to("cpu")
            pipe.audio_vae.to("cpu")
            pipe.vocoder.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            if os.path.exists(claim_path(uid)):
                # 若是失败且还要重试则释放认领；成功上面已删
                try:
                    if not is_done(t):
                        os.remove(claim_path(uid))
                except Exception:  # noqa: BLE001
                    pass
            try:
                os.remove(hb_file)
            except OSError:
                pass

    return 0


# ------------------------------------------------------------------ 状态汇总线程

def build_status(tasks):
    local_done = load_local_done()
    done_cnt = lat_cnt = fail_cnt = 0
    lesson_stats = {}
    done_lessons = []
    done_uids = []
    per_lesson = {}
    for t in tasks:
        no = t["lesson"]
        per_lesson.setdefault(no, {"total": 0, "done": 0})
        per_lesson[no]["total"] += 1
    for t in tasks:
        no = t["lesson"]
        if is_done(t, local_done):
            done_cnt += 1
            done_uids.append(t["uid"])
            per_lesson[no]["done"] += 1
        elif valid_lat(t["uid"], t.get("prompt_hash", "")):
            lat_cnt += 1
        elif attempts_of(t["uid"]) >= MAX_ATTEMPTS:
            fail_cnt += 1
    for no, st in sorted(per_lesson.items()):
        lesson_stats[str(no)] = st
        if st["total"] > 0 and st["done"] >= st["total"]:
            done_lessons.append(no)

    active = []
    if os.path.isdir(HB_DIR):
        for fn in sorted(os.listdir(HB_DIR)):
            if fn.endswith(".json"):
                rec = jload(os.path.join(HB_DIR, fn), {})
                if rec and pid_alive(rec.get("pid")):
                    rec["elapsed_sec"] = round(time.time() - float(rec.get("t0") or time.time()), 1)
                    active.append(rec)

    ph = get_phase()
    state = "running"
    if os.path.exists(STOP_FILE):
        state = "paused"
    elif done_cnt >= len(tasks) and tasks:
        state = "completed"
        ph = "completed"
    elif ph == "completed":
        state = "completed"
    elif ph in ("paused", "error") and not active:
        state = "paused" if ph == "paused" else "error"

    tail_txt = ""
    try:
        with open(LIVE_LOG, "rb") as f:
            f.seek(max(0, os.path.getsize(LIVE_LOG) - 6000))
            tail_txt = f.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        pass
    clean_tail = []
    for raw_ln in tail_txt.replace("\r", "\n").splitlines():
        s = raw_ln.strip()
        if not s or s.startswith(("Loading weights:", "Fetching ", "WARNING:", "warnings.warn", "Disabling torchao")):
            continue
        # 过滤 transformers 缺失键长列表与 config 提示，保留真正的训练/生成进度与业务日志
        if len(s) > 240 or ("weight'" in s and "alpha" in s) or s.startswith(("The config attributes", "0%|", "100%|")) and "it/s" not in s:
            continue
        if "it/s" in s and s.startswith("0%|"):
            continue
        if "Kandinsky6Transformer3DModel" in s:
            continue
        clean_tail.append(s)
    dedup_tail = []
    for s in clean_tail:
        if ("it/s" in s or "s/it" in s) and "|" in s and dedup_tail and ("it/s" in dedup_tail[-1] or "s/it" in dedup_tail[-1]):
            dedup_tail[-1] = s
        else:
            dedup_tail.append(s)

    # 附带带精确时间戳的实时进度摘要，让前端日志区每次轮询都有新行滚动
    now_hms = time.strftime("%H:%M:%S")
    prog_lines = []
    if ph in ("sampling", "encoding", "starting") or active:
        prog_lines.append("[%s] [总进度] 已落盘完成 %d/%d 镜，latent 已采样 %d 镜，阶段 %s" % (now_hms, done_cnt, len(tasks), lat_cnt, ph))
    for rec in active[:4]:
        stg_cn = "采样中" if rec.get("stage") == "sampling" else ("解码中" if rec.get("stage") == "decoding" else str(rec.get("stage")))
        prog_lines.append("[%s] [GPU%s] %s uid=%s，本镜已进行 %d 秒" % (
            now_hms, rec.get("gpu"), stg_cn, str(rec.get("uid") or ""), int(rec.get("elapsed_sec") or 0)))
    if active and dedup_tail and ("it/s" in dedup_tail[-1] or "s/it" in dedup_tail[-1]):
        prog_lines.append("[%s] [采样步] %s" % (now_hms, dedup_tail[-1][-105:]))
    out_tail = [s for s in dedup_tail[-30:] if not ("it/s" in s or "s/it" in s and "进度" not in s)] + prog_lines

    return {
        "state": state, "phase": ph, "updated_at": time.time(),
        "done_shots": done_cnt, "latent_ready_shots": lat_cnt,
        "failed_shots": fail_cnt, "total_shots": len(tasks),
        "done_uids": done_uids,
        "done_lessons": done_lessons, "lesson_count": len(lesson_stats),
        "lesson_stats": lesson_stats, "active": active, "bars": dedup_tail[-4:],
        "tail": out_tail[-55:],
    }


def status_loop(tasks, stop_evt):
    while not stop_evt.is_set():
        try:
            jsave_atomic(STATUS_PATH, build_status(tasks))
        except Exception as e:  # noqa: BLE001
            log("[status] summary err: %s" % str(e)[:120])
        stop_evt.wait(10)


def claimed_by_live_other(uid, self_pid=0):
    cp = claim_path(uid)
    if not os.path.exists(cp):
        return False
    try:
        other = int(open(cp).read().split()[0])
    except Exception:  # noqa: BLE001
        return False
    return other != self_pid and pid_alive(other)


# ------------------------------------------------------------------ 监督主进程

def run_supervisor():
    # 防止重复启动两个 supervisor
    lock_f = open(os.path.join(BASE, "supervisor.flock"), "w")
    try:
        _flock(lock_f.fileno(), blocking=False)
    except OSError:
        print("已有 supervisor 在运行，本次启动忽略", flush=True)
        return 0

    tasks = jload(TASKS_PATH, [])
    if not tasks:
        log("[sup] tasks.json 为空，退出")
        return 1
    log("[sup] 监督器启动 PID=%d，总任务 %d 镜（断点续跑已开启）" % (os.getpid(), len(tasks)))

    stop_evt = threading.Event()
    th = threading.Thread(target=status_loop, args=(tasks, stop_evt), daemon=True)
    th.start()

    ensure_deps()
    ensure_weights()

    # 按 tasks.json 顺序每批取 CHUNK_SHOTS 个待办任务（长镜头/优先课次排在前面即可优先生成）
    cfg_local = jload(os.path.join(BASE, "config.json"), {})
    batch_size = int(cfg_local.get("chunk_shots") or 12)
    gpu_ids = [str(g) for g in (cfg_local.get("gpu_ids") or ["0", "1"])]
    max_this_run = int(cfg_local.get("max_shots_this_run") or 0)
    start_done_cnt = sum(1 for t in tasks if is_done(t))
    stall_rounds = 0
    while True:
        if os.path.exists(STOP_FILE):
            log("[sup] STOP 标记存在，保持暂停状态退出")
            set_phase("paused")
            break
        done_now_cnt = sum(1 for t in tasks if is_done(t))
        if max_this_run > 0 and (done_now_cnt - start_done_cnt) >= max_this_run:
            log("[sup] 本次指定的新增镜头数（%d）已全部完成，监督器正常退出释放 GPU（断点已保存，可随时继续下一批）" % max_this_run)
            set_phase("completed")
            break

        local_done = load_local_done()
        pend_all = [t for t in tasks if not is_done(t, local_done) and attempts_of(t["uid"]) < MAX_ATTEMPTS]
        if not pend_all:
            log("[sup] 全部待办任务已完成！")
            break

        eff_batch = batch_size
        if max_this_run > 0:
            eff_batch = max(1, min(eff_batch, max_this_run - (done_now_cnt - start_done_cnt)))
        batch_tasks = pend_all[:max(1, eff_batch)]
        done_before_round = sum(1 for t in tasks if is_done(t, load_local_done()))
        lset = sorted(set(int(t["lesson"]) for t in batch_tasks))
        log("[sup] 新一轮待办池 %d 镜，本轮处理前 %d 镜（涉及课次 %s）" % (len(pend_all), len(batch_tasks), lset[:8]))

        # 1) 补齐本批缺失/过期的嵌入
        set_phase("encoding")
        need_enc = []
        for t in batch_tasks:
            ep = emb_path(t["uid"])
            ok_emb = False
            if os.path.exists(ep) and os.path.getsize(ep) > 5000:
                try:
                    r = torch.load(ep, map_location="cpu", weights_only=False)
                    if r.get("ph") in ("", t.get("prompt_hash", "")):
                        ok_emb = True
                except Exception:  # noqa: BLE001
                    ok_emb = False
                if not ok_emb:
                    try:
                        os.remove(ep)
                    except OSError:
                        pass
            if not ok_emb:
                need_enc.append(t["uid"])

        if need_enc:
            uids_file = os.path.join(BASE, "enc_uids.json")
            jsave_atomic(uids_file, need_enc)
            enc_gpu = str(cfg_local.get("enc_gpu") or (gpu_ids[0] if gpu_ids else "0"))
            for enc_try in range(1, CHUNK_REENCODE_RETRY + 1):
                if os.path.exists(STOP_FILE):
                    break
                log("[sup] 编码批次（缺 %d 条嵌入，使用 GPU%s，第 %d 次尝试）" % (len(need_enc), enc_gpu, enc_try))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=enc_gpu, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                rc = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--encode", uids_file], env=env).returncode
                if rc == 0:
                    break
                log("[sup] 编码子进程异常退出 rc=%s，10s 后重试" % rc)
                time.sleep(10)

        # 2) 启动双卡（或配置指定卡）worker 采样解码
        local_done = load_local_done()
        ready_uids = [t["uid"] for t in batch_tasks
                      if not is_done(t, local_done) and os.path.exists(emb_path(t["uid"]))]
        if ready_uids and not os.path.exists(STOP_FILE):
            set_phase("sampling")
            jsave_atomic(ACTIVE_UIDS_PATH, ready_uids)
            log("[sup] 开始双卡采样解码（本批可跑 %d 镜，已完成自动跳过）" % len(ready_uids))
            procs = {}
            restarts = {g: 0 for g in gpu_ids}
            for g in gpu_ids:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                procs[g] = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--worker", g], env=env)

            while procs:
                time.sleep(10)
                for g, p in list(procs.items()):
                    rc = p.poll()
                    if rc is None:
                        continue
                    procs.pop(g, None)
                    local_done = load_local_done()
                    # 只统计未被存活进程认领的剩余任务；其它卡正在跑的任务不算，避免空 worker 反复重启重载模型
                    still = [u for u in ready_uids
                             if not is_done(tasks_by_id(tasks, u), local_done)
                             and attempts_of(u) < MAX_ATTEMPTS
                             and not claimed_by_live_other(u, p.pid)]
                    if os.path.exists(STOP_FILE) or not still:
                        continue
                    restarts[g] += 1
                    if restarts[g] > 15:
                        log("[sup] GPU%s worker 重启次数过多（%d），暂停拉起该卡" % (g, restarts[g]))
                        continue
                    log("[sup] GPU%s worker 退出 rc=%s 但仍有 %d 镜无人认领，自动重启断点续跑（第 %d 次）" % (
                        g, rc, len(still), restarts[g]))
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                    procs[g] = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--worker", g], env=env)

        if os.path.exists(STOP_FILE):
            set_phase("paused")
            break
        # 防御性检查：本轮完成后相比轮前零推进则计入停滞，避免失败/配置异常导致死循环空转烧配额
        done_after_round = sum(1 for t in tasks if is_done(t, load_local_done()))
        if done_after_round <= done_before_round and not os.path.exists(STOP_FILE):
            stall_rounds += 1
            log("[sup] 警告：本轮无新增完成镜头（连续停滞 %d 轮）" % stall_rounds)
            if stall_rounds >= 3:
                set_phase("error")
                break
        else:
            stall_rounds = 0

    # 若所有课次全部完成则退出，不空转占 GPU
    local_done = load_local_done()
    rem = [t for t in tasks if not is_done(t, local_done) and attempts_of(t["uid"]) < MAX_ATTEMPTS]
    if rem and not os.path.exists(STOP_FILE):
        log("[sup] 本轮监督结束，剩余 %d 镜未完成（可能是失败重试耗尽，恢复后会从断点继续）" % len(rem))
    else:
        log("[sup] 所有任务完成或已进入安全暂停，监督器退出，GPU 释放")
    if get_phase() not in ("completed", "paused", "error") or (not rem and not os.path.exists(STOP_FILE)):
        set_phase("completed" if not rem else ("paused" if os.path.exists(STOP_FILE) else get_phase()))
    stop_evt.set()
    try:
        th.join(timeout=5)
    except Exception:  # noqa: BLE001
        pass
    # 同步写最后一次状态，保证本地轮询立即拿到 completed / paused / error
    try:
        jsave_atomic(STATUS_PATH, build_status(tasks))
    except Exception as e:  # noqa: BLE001
        log("[sup] 最终状态写入异常: %s" % str(e)[:120])
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(run_supervisor())
    if args[0] == "--encode":
        uids = json.load(open(args[1], encoding="utf-8"))
        sys.exit(run_encoder(uids))
    if args[0] == "--worker":
        active_uids = json.load(open(ACTIVE_UIDS_PATH, encoding="utf-8"))
        sys.exit(run_worker(args[1], active_uids))
    raise SystemExit("unknown mode: %s" % args[0])
