# -*- coding: utf-8 -*-
"""生成 Kaggle 文生视频 notebook 源码（课文文字 → 视频，不依赖插画）。

三种策略：
  parallel     任务级并行：父进程 CPU 统一编码提示词，每卡一个独立进程只跑 DiT+VAE
  pipeline     阶段流水线：卡0 采样（latent）→ 卡1 VAE 解码，跨片段重叠
  quality_a14b Wan2.2-A14B MoE + GGUF：高噪专家卡0、低噪专家卡1，umt5 在 CPU

两个坑（实测）：
1) 不能用 multiprocessing.fork：父进程 import torch 后 fork 的子进程无法重新初始化 CUDA。
2) 两个 worker 各自加载 umt5（约 11GB）会撑爆 32GB 内存；所以提示词在父进程编码一次，
   worker 只加载 transformer + vae（各约 10GB 显存）。
"""
import json
import random

import prompt_lib as P

PIP = ("diffusers", "accelerate", "safetensors", "sentencepiece", "protobuf",
       "imageio", "imageio-ffmpeg", "gguf", "huggingface_hub", "ftfy")

MODELS = {
    "parallel": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    "pipeline": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    "quality_a14b": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "i2v_keyframe": "yetter-ai/Wan2.2-TI2V-5B-Turbo-Diffusers",
    "minimax_h3_comfy": "unsloth/MiniMax-H3-GGUF",
    "minimax_h3_medium": "unsloth/MiniMax-H3-GGUF",
}
FLUX_MODEL = "black-forest-labs/FLUX.2-klein-4B"
GGUF_REPO = "city96/Wan2.2-T2V-A14B-gguf"

NEGATIVE = P.BASE_NEGATIVE

_TEMPLATE = r'''
# -*- coding: utf-8 -*-
import os, sys, json, subprocess, time, threading

CFG = __CFG__
OUT = "/kaggle/working/outputs"
LAT = "/kaggle/working/latents"
EMB = "/kaggle/working/embeds"
for _d in (OUT, LAT, EMB):
    os.makedirs(_d, exist_ok=True)


def _start_sys_telemetry(interval=10):
    def _cpu_sample():
        with open("/proc/stat", encoding="utf-8") as _f:
            _p = [float(x) for x in _f.readline().split()[1:]]
        return sum(_p), _p[3] + (_p[4] if len(_p) > 4 else 0.0)
    def _loop():
        try:
            _pt, _pi = _cpu_sample()
        except Exception:
            _pt, _pi = 0.0, 0.0
        while True:
            time.sleep(interval)
            try:
                _cpu = 0.0
                _t2, _i2 = _cpu_sample()
                if _t2 > _pt:
                    _cpu = round(100.0 * (1.0 - (_i2 - _pi) / (_t2 - _pt)), 1)
                _pt, _pi = _t2, _i2
                _mi = {}
                with open("/proc/meminfo", encoding="utf-8") as _f:
                    for _ln in _f:
                        _k = _ln.split(":", 1)[0]
                        if _k in ("MemTotal", "MemAvailable"):
                            _mi[_k] = float(_ln.split()[1]) / 1048576.0
                _rt = round(_mi.get("MemTotal", 0.0), 1)
                _ru = round(max(0.0, _rt - _mi.get("MemAvailable", 0.0)), 1)
                _gpus = []
                _p = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5)
                if _p.returncode == 0:
                    for _ln in (_p.stdout or "").splitlines():
                        _c = [x.strip() for x in _ln.split(",")]
                        if len(_c) >= 5:
                            _gpus.append({
                                "i": int(_c[0]),
                                "util": float(_c[1] or 0),
                                "mem_used": round(float(_c[2] or 0) / 1024.0, 2),
                                "mem_total": round(float(_c[3] or 0) / 1024.0, 2),
                                "temp": int(float(_c[4] or 0)),
                            })
                print("[kg] [sys] " + json.dumps({
                    "ts": time.strftime("%H:%M:%S"),
                    "cpu": _cpu, "ram_used": _ru, "ram_total": _rt, "gpus": _gpus,
                }, separators=(",", ":")), flush=True)
            except Exception:
                pass
    threading.Thread(target=_loop, daemon=True, name="sys-telemetry").start()

_start_sys_telemetry(10)

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.returncode != 0:
        print("[kg] cmd fail:", cmd[:90], (p.stderr or "")[-300:], flush=True)
    return p


print("[kg] installing deps ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U"] + __PIP_LIST__, check=False)
import torch
NGPU = max(1, torch.cuda.device_count())
print("[kg] torch", torch.__version__, "gpus", NGPU, flush=True)
for _i in range(torch.cuda.device_count()):
    print("[kg] gpu%d %s" % (_i, torch.cuda.get_device_name(_i)), flush=True)
print("[kg] strategy", CFG["strategy"], "model", CFG["model"],
      "style", CFG.get("style"), "aspect", CFG.get("aspect"),
      "seed", CFG.get("seed"),
      "res %dx%d frames %d steps %d" % (CFG["w"], CFG["h"], CFG["frames"], CFG["steps"]), flush=True)

CFG["out"] = OUT
CFG["lat"] = LAT
CFG["emb"] = EMB
CFG["ngpu"] = NGPU

ENCODER = r"""# -*- coding: utf-8 -*-
import os, sys, json, time
import torch
from transformers import UMT5EncoderModel, AutoTokenizer

cfg = json.load(open(sys.argv[1]))
MAXLEN = 512


def _load_te(dev, dtype):
    print("[kg] encoder loading umt5 on %s (%s)" % (dev, dtype), flush=True)
    te = UMT5EncoderModel.from_pretrained(cfg["model"], subfolder="text_encoder", torch_dtype=dtype).to(dev)
    te.eval()
    return te


def _encode_all(te, tok, dev):
    def encode(text):
        ti = tok([text or ""], padding="max_length", max_length=MAXLEN,
                 truncation=True, add_special_tokens=True,
                 return_attention_mask=True, return_tensors="pt")
        ids = ti.input_ids.to(dev)
        mask = ti.attention_mask.to(dev)
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            emb = te(ids, mask).last_hidden_state
        # 官方 WanPipeline._get_t5_prompt_embeds 强制将 padding 尾段置零
        out_list = []
        for u, v in zip(emb.float(), seq_lens):
            uu = u[:v]
            out_list.append(torch.cat([uu, uu.new_zeros(MAXLEN - uu.size(0), uu.size(1))], dim=0))
        return torch.stack(out_list, dim=0)

    t0 = time.time()
    ne = encode(cfg["negative"])
    if not torch.isfinite(ne).all() or ne.abs().max().item() > 50000:
        return False, None, t0, "negative emb overflow/nan (max=%s)" % str(ne.abs().max().item())
    out = []
    for t in cfg["tasks"]:
        pe = encode(t["prompt"])
        amax = float(pe.abs().max().item())
        fin = bool(torch.isfinite(pe).all().item())
        std = float(pe.float().std().item())
        if not fin or amax > 50000:
            return False, None, t0, "prompt %d overflow/nan (max=%.2f finite=%s)" % (t["i"], amax, fin)
        out.append((t["i"], pe.float().cpu(), amax, std))
    return True, (ne.float().cpu(), out), t0, "ok"


tok = AutoTokenizer.from_pretrained(cfg["model"], subfolder="tokenizer")
attempts = []
if torch.cuda.is_available() and cfg.get("encoder_device", "cuda") != "cpu":
    cap = torch.cuda.get_device_capability(0)
    if cap[0] >= 8:
        attempts.append((torch.device("cuda:0"), torch.bfloat16))
    else:
        # T4 优先 fp16 快速编码；一旦检测到 UMT5 溢出/NaN，自动切换 bfloat16 / cpu float32
        attempts.append((torch.device("cuda:0"), torch.float16))
        attempts.append((torch.device("cuda:0"), torch.bfloat16))
attempts.append((torch.device("cpu"), torch.float32))

done = False
for dev, dtype in attempts:
    te = None
    try:
        te = _load_te(dev, dtype)
        ok, payload, t0, reason = _encode_all(te, tok, dev)
        if not ok:
            print("[kg] WARN encoder %s/%s invalid: %s; retrying safer dtype" % (dev, dtype, reason), flush=True)
            del te
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        ne, items = payload
        for idx, pe, amax, std in items:
            torch.save({"pe": pe, "ne": ne}, os.path.join(cfg["emb"], "emb_%03d.pt" % idx))
            print("[kg] encode %d/%d done (%.1fs %s/%s max=%.1f std=%.3f)" % (idx + 1, cfg["n"], time.time() - t0, dev, dtype, amax, std), flush=True)
        print("[kg] encoder done %.1fs (%s/%s)" % (time.time() - t0, dev, dtype), flush=True)
        done = True
        break
    except Exception as _e:
        print("[kg] encoder %s/%s failed: %s" % (dev, dtype, str(_e)[:200]), flush=True)
        del te
        if dev.type == "cuda":
            torch.cuda.empty_cache()
if not done:
    raise SystemExit("encoder failed on all dtypes")
"""

WORKER = r"""# -*- coding: utf-8 -*-
import gc, os, sys, json, time, traceback
import numpy as np
import torch
from PIL import Image
from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, UniPCMultistepScheduler
from diffusers.utils import export_to_video

cfg = json.load(open(sys.argv[1]))
tasks = json.load(open(sys.argv[2]))
torch.backends.cuda.matmul.allow_tf32 = True
print("[kg] loading transformer (fp16->gpu) + vae (fp32->cpu) on gpu %s" % os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
# 关键防黑屏修复：
# 1) AutoencoderKLWan 必须使用 float32，fp16 会数值溢出产生 NaN -> 全黑/噪点；
# 2) 采样阶段把 VAE 留在 CPU，为 1280x704x121 腾出 ~2.8GB 显存余量，避免 T4 OOM；
# 3) 采样完成释放 transformer 后，再把 fp32 VAE 移上 GPU 做 tiling/slicing 解码。
vae = AutoencoderKLWan.from_pretrained(cfg["model"], subfolder="vae", torch_dtype=torch.float32)
sch = UniPCMultistepScheduler.from_pretrained(cfg["model"], subfolder="scheduler")
tr = WanTransformer3DModel.from_pretrained(cfg["model"], subfolder="transformer", torch_dtype=torch.float16).to("cuda")
pipe = WanPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=sch, transformer=tr, expand_timesteps=True)
WanPipeline._execution_device = property(lambda self: torch.device("cuda"))
print("[kg] worker ready (sample stage, vae on cpu fp32)", flush=True)


def _denorm_latents(lat, vae_mod):
    lat = lat.to(device=vae_mod.device, dtype=torch.float32)
    if getattr(vae_mod.config, "latents_mean", None) is not None and getattr(vae_mod.config, "latents_std", None) is not None:
        mean = torch.tensor(vae_mod.config.latents_mean, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae_mod.config.latents_std, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        return lat * std + mean
    return lat / float(vae_mod.config.scaling_factor)


def _sample_one(pipe_mod, t, dtype_tag):
    e = torch.load(os.path.join(cfg["emb"], "emb_%03d.pt" % t["i"]), map_location="cpu")
    pe = e["pe"].to(device="cuda", dtype=dtype_tag)
    ne = e["ne"].to(device="cuda", dtype=dtype_tag)
    if not (torch.isfinite(pe).all() and torch.isfinite(ne).all()):
        raise RuntimeError("emb_%03d contains non-finite values" % t["i"])
    gen = torch.Generator("cpu").manual_seed(cfg["seed"] + t["i"] * 131)
    res = pipe_mod(prompt_embeds=pe, negative_prompt_embeds=ne,
                   height=cfg["h"], width=cfg["w"], num_frames=int(t.get("frames") or cfg["frames"]),
                   num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"],
                   generator=gen, output_type="latent")
    return res.frames.detach().float().cpu()


sampled = []
nan_tasks = []
for t in tasks:
    t0 = time.time()
    try:
        lat = _sample_one(pipe, t, torch.float16)
        fin = bool(torch.isfinite(lat).all().item())
        lmin, lmax, lstd = float(lat.min().item()), float(lat.max().item()), float(lat.std().item())
        print("[kg] sample %d/%d fp16 %.0fs (min=%.2f max=%.2f std=%.3f finite=%s)" % (
            t["i"] + 1, cfg["n"], time.time() - t0, lmin, lmax, lstd, fin), flush=True)
        if not fin or lstd < 1e-4:
            print("[kg] WARN latent invalid in fp16 for scene %d, queuing bf16 retry" % t["i"], flush=True)
            nan_tasks.append((t, t0))
        else:
            lp = os.path.join(cfg["lat"], "lat_%03d.pt" % t["i"])
            torch.save(lat, lp)
            sampled.append((t, lp, time.time() - t0))
    except Exception:
        print("[kg] FAIL sample %d: %s" % (t["i"], traceback.format_exc()[-900:]), flush=True)
    torch.cuda.empty_cache()

del pipe, tr
gc.collect()
torch.cuda.empty_cache()

if nan_tasks:
    print("[kg] retrying %d non-finite scene(s) with transformer bfloat16" % len(nan_tasks), flush=True)
    tr_bf = WanTransformer3DModel.from_pretrained(cfg["model"], subfolder="transformer", torch_dtype=torch.bfloat16).to("cuda")
    pipe_bf = WanPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=sch, transformer=tr_bf, expand_timesteps=True)
    for t, t0 in nan_tasks:
        try:
            lat = _sample_one(pipe_bf, t, torch.bfloat16)
            fin = bool(torch.isfinite(lat).all().item())
            lstd = float(lat.std().item())
            print("[kg] sample %d/%d bf16 %.0fs (std=%.3f finite=%s)" % (
                t["i"] + 1, cfg["n"], time.time() - t0, lstd, fin), flush=True)
            if fin and lstd >= 1e-4:
                lp = os.path.join(cfg["lat"], "lat_%03d.pt" % t["i"])
                torch.save(lat, lp)
                sampled.append((t, lp, time.time() - t0))
        except Exception:
            print("[kg] FAIL bf16 retry %d: %s" % (t["i"], traceback.format_exc()[-900:]), flush=True)
        torch.cuda.empty_cache()
    del pipe_bf, tr_bf
    gc.collect()
    torch.cuda.empty_cache()

print("[kg] moving vae (float32) to cuda for decode (%d clip(s))" % len(sampled), flush=True)
vae = vae.to("cuda")
try:
    vae.enable_tiling()
except Exception:
    pass
try:
    vae.enable_slicing()
except Exception:
    pass
for t, lp, st_sec in sampled:
    td = time.time()
    try:
        lat = torch.load(lp, map_location="cuda")
        with torch.no_grad():
            video = vae.decode(_denorm_latents(lat, vae), return_dict=False)[0]
        arr = np.transpose(video.float().cpu().numpy(), (0, 2, 3, 4, 1))
        fin_v = bool(np.isfinite(arr).all())
        frames = [((np.nan_to_num(f, nan=0.0) / 2.0 + 0.5).clip(0.0, 1.0) * 255.0).round().astype("uint8") for f in arr[0]]
        stack = np.stack(frames[:min(12, len(frames))], axis=0).astype("float32")
        pmean, pstd = float(stack.mean()), float(stack.std())
        pmin, pmax = int(stack.min()), int(stack.max())
        warn = " WARN_BLANK" if (not fin_v or (pstd < 2.0 and pmean < 2.0) or pmax < 8) else ""
        # diffusers export_to_video 会对 uint8 np.ndarray 再次乘 255 溢出成全白！必须传 PIL.Image
        export_to_video([Image.fromarray(f) for f in frames], os.path.join(cfg["out"], "scene_%03d.mp4" % t["i"]), fps=cfg["fps"])
        print("[kg] clip %d/%d done %.0fs (dec=%.0fs mean=%.1f std=%.1f range=%d..%d finite=%s%s)" % (
            t["i"] + 1, cfg["n"], st_sec + (time.time() - td), time.time() - td, pmean, pstd, pmin, pmax, fin_v, warn), flush=True)
        del video, arr, frames, stack
    except Exception:
        print("[kg] FAIL decode %d: %s" % (t["i"], traceback.format_exc()[-900:]), flush=True)
    try:
        os.remove(lp)
    except OSError:
        pass
    torch.cuda.empty_cache()
"""

SAMPLER = r"""# -*- coding: utf-8 -*-
import os, sys, json, time, traceback
import torch
from PIL import Image
from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, UniPCMultistepScheduler

cfg = json.load(open(sys.argv[1]))
tasks = json.load(open(sys.argv[2]))
print("[kg] sampler loading transformer+vae", flush=True)
tr = WanTransformer3DModel.from_pretrained(cfg["model"], subfolder="transformer",
                                           torch_dtype=torch.float16)
vae = AutoencoderKLWan.from_pretrained(cfg["model"], subfolder="vae",
                                       torch_dtype=torch.float32)
sch = UniPCMultistepScheduler.from_pretrained(cfg["model"], subfolder="scheduler")
pipe = WanPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=sch, transformer=tr.to("cuda"), expand_timesteps=True)
# 没有 text_encoder 时 pipeline 会把时间步建在 CPU，这里强制执行设备为 cuda；VAE 留在 CPU 省 ~2.8GB 显存
WanPipeline._execution_device = property(lambda self: torch.device("cuda"))
print("[kg] sampler ready", flush=True)
for t in tasks:
    t0 = time.time()
    try:
        e = torch.load(os.path.join(cfg["emb"], "emb_%03d.pt" % t["i"]), map_location="cpu")
        gen = torch.Generator("cpu").manual_seed(cfg["seed"] + t["i"] * 131)
        res = pipe(prompt_embeds=e["pe"].to("cuda"), negative_prompt_embeds=e["ne"].to("cuda"),
                   height=cfg["h"], width=cfg["w"], num_frames=int(t.get("frames") or cfg["frames"]),
                   num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"],
                   generator=gen, output_type="latent")
        torch.save(res.frames.cpu(), os.path.join(cfg["lat"], "lat_%03d.pt" % t["i"]))
        print("[kg] clip %d/%d done %.0fs" % (t["i"] + 1, cfg["n"], time.time() - t0), flush=True)
    except Exception:
        print("[kg] FAIL sample %d: %s" % (t["i"], traceback.format_exc()[-700:]), flush=True)
    torch.cuda.empty_cache()
open(os.path.join(cfg["lat"], "DONE"), "w").write("1")
"""

DECODER = r"""# -*- coding: utf-8 -*-
import os, sys, json, time, traceback
import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLWan
from diffusers.utils import export_to_video

cfg = json.load(open(sys.argv[1]))
vae = AutoencoderKLWan.from_pretrained(cfg["model"], subfolder="vae",
                                       torch_dtype=torch.float32).to("cuda:0")
try:
    vae.enable_tiling()
except Exception:
    pass
try:
    vae.enable_slicing()
except Exception:
    pass
print("[kg] decoder ready", flush=True)
def _denorm_latents(lat, vae):
    lat = lat.to(device=vae.device, dtype=torch.float32)
    if getattr(vae.config, "latents_mean", None) is not None and getattr(vae.config, "latents_std", None) is not None:
        mean = torch.tensor(vae.config.latents_mean, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        return lat * std + mean
    return lat / float(vae.config.scaling_factor)
seen = set()
while True:
    files = sorted(f for f in os.listdir(cfg["lat"]) if f.startswith("lat_") and f.endswith(".pt"))
    for fn in files:
        if fn in seen:
            continue
        seen.add(fn)
        i = int(fn[4:7])
        try:
            lat = torch.load(os.path.join(cfg["lat"], fn), map_location="cuda:0")
            video = vae.decode(_denorm_latents(lat, vae), return_dict=False)[0]
            arr = np.transpose(video.float().cpu().numpy(), (0, 2, 3, 4, 1))
            frames = [((f / 2 + 0.5).clip(0, 1) * 255).round().astype("uint8") for f in arr[0]]
            export_to_video([Image.fromarray(f) for f in frames], os.path.join(cfg["out"], "scene_%03d.mp4" % i), fps=cfg["fps"])
            print("[kg] clip %d decoded" % (i + 1), flush=True)
        except Exception:
            print("[kg] FAIL decode %d: %s" % (i, traceback.format_exc()[-700:]), flush=True)
        try:
            os.remove(os.path.join(cfg["lat"], fn))
        except OSError:
            pass
    if os.path.exists(os.path.join(cfg["lat"], "DONE")) and not any(
            f.startswith("lat_") for f in os.listdir(cfg["lat"])):
        break
    time.sleep(5)
print("[kg] decoder finished", flush=True)
"""

QUALITY = r"""# -*- coding: utf-8 -*-
import os, sys, json, time, traceback
import numpy as np
import torch
from PIL import Image
from diffusers import (WanPipeline, WanTransformer3DModel, AutoencoderKLWan,
                       UniPCMultistepScheduler)
from diffusers.quantizers.gguf import GGUFQuantizationConfig
from diffusers.utils import export_to_video
from transformers import UMT5EncoderModel, AutoTokenizer
from huggingface_hub import hf_hub_download, list_repo_files

cfg = json.load(open(sys.argv[1]))
repo = cfg["model"]
gq = cfg["gguf_repo"]
q = cfg["gguf_q"].lower()
files = [f for f in list_repo_files(gq) if f.lower().endswith(".gguf")]


def pick(tag):
    cands = [f for f in files if tag in f.lower() and q in f.lower()]
    cands.sort(key=len)
    return cands[0] if cands else None


hi_name, lo_name = pick("high"), pick("low")
print("[kg] gguf", hi_name, lo_name, flush=True)
if not (hi_name and lo_name):
    raise SystemExit("gguf not matched")
hi_p = hf_hub_download(gq, hi_name)
lo_p = hf_hub_download(gq, lo_name)
qc = GGUFQuantizationConfig(compute_dtype=torch.float16)
print("[kg] loading high-noise expert -> cuda:0", flush=True)
hi = WanTransformer3DModel.from_single_file(hi_p, quantization_config=qc,
                                            torch_dtype=torch.float16).to("cuda:0")
print("[kg] loading low-noise expert -> cuda:1", flush=True)
lo = WanTransformer3DModel.from_single_file(lo_p, quantization_config=qc,
                                            torch_dtype=torch.float16).to("cuda:1")
vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae",
                                       torch_dtype=torch.float32).to("cuda:0")
try:
    vae.enable_tiling()
    vae.enable_slicing()
except Exception:
    pass
tok = AutoTokenizer.from_pretrained(repo, subfolder="tokenizer")
te = UMT5EncoderModel.from_pretrained(repo, subfolder="text_encoder",
                                      torch_dtype=torch.float32).to("cpu")
te.eval()
sch = UniPCMultistepScheduler.from_pretrained(repo, subfolder="scheduler")
pipe = WanPipeline(tokenizer=tok, text_encoder=te, vae=vae, scheduler=sch,
                   transformer=hi, transformer_2=lo)
print("[kg] experts ready: hi=cuda:0 lo=cuda:1 vae=cuda:0 umt5=cpu", flush=True)

steps = int(cfg["steps"])
boundary = int(round(steps * float(cfg.get("boundary_ratio") or 0.875)))
nch = hi.config.in_channels
spatial = int(getattr(pipe, "vae_scale_factor_spatial", 8) or 8)
def _denorm_latents(lat, vae):
    lat = lat.to(device="cuda:0", dtype=torch.float32)
    if getattr(vae.config, "latents_mean", None) is not None and getattr(vae.config, "latents_std", None) is not None:
        mean = torch.tensor(vae.config.latents_mean, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        return lat * std + mean
    return lat / float(vae.config.scaling_factor)
for t in cfg["tasks"]:
    t0 = time.time()
    try:
        pe, ne = pipe.encode_prompt(prompt=t["prompt"], negative_prompt=cfg["negative"],
                                    do_classifier_free_guidance=True, max_sequence_length=512)
        pe = pe.to("cuda:0")
        ne = ne.to("cuda:0")
        sch.set_timesteps(steps, device="cuda:0")
        ts = sch.timesteps
        g = torch.Generator("cuda:0").manual_seed(cfg["seed"] + t["i"] * 131)
        lat_frames = (int(t.get("frames") or cfg["frames"]) - 1) // 4 + 1
        lat = torch.randn(1, nch, lat_frames, cfg["h"] // spatial, cfg["w"] // spatial,
                          dtype=torch.float16, device="cuda:0", generator=g) * sch.init_noise_sigma
        for k, timestep in enumerate(ts):
            use_hi = k < boundary
            model = hi if use_hi else lo
            dev = "cuda:0" if use_hi else "cuda:1"
            cur = lat.to(dev)
            emb = torch.cat([ne.to(dev), pe.to(dev)])
            ts_dev = timestep.to(dev).expand(2)
            pred = model(hidden_states=torch.cat([cur, cur]), timestep=ts_dev,
                         encoder_hidden_states=emb, return_dict=False)[0]
            u, c = pred.chunk(2)
            gs = float(cfg["guidance"] if use_hi else (cfg.get("guidance2") or 3.0))
            noise_pred = (u + gs * (c - u)).to("cuda:0")
            lat = sch.step(noise_pred, timestep, lat.to("cuda:0"), return_dict=False)[0]
            if k == boundary - 1:
                print("[kg] expert switch at step %d/%d" % (k + 1, steps), flush=True)
        video = vae.decode(_denorm_latents(lat, vae), return_dict=False)[0]
        arr = np.transpose(video.float().cpu().numpy(), (0, 2, 3, 4, 1))
        fin_v = bool(np.isfinite(arr).all())
        frames = [((np.nan_to_num(f, nan=0.0) / 2.0 + 0.5).clip(0.0, 1.0) * 255.0).round().astype("uint8") for f in arr[0]]
        stack = np.stack(frames[:min(12, len(frames))], axis=0).astype("float32")
        pmean, pstd, pmax = float(stack.mean()), float(stack.std()), int(stack.max())
        warn = " WARN_BLANK" if (not fin_v or (pstd < 2.0 and pmean < 2.0) or pmax < 8) else ""
        export_to_video([Image.fromarray(f) for f in frames], os.path.join(cfg["out"], "scene_%03d.mp4" % t["i"]), fps=cfg["fps"])
        print("[kg] clip %d/%d done %.0fs (mean=%.1f std=%.1f finite=%s%s)" % (
            t["i"] + 1, cfg["n"], time.time() - t0, pmean, pstd, fin_v, warn), flush=True)
    except Exception:
        print("[kg] FAIL quality %d: %s" % (t["i"], traceback.format_exc()[-900:]), flush=True)
    torch.cuda.empty_cache()
"""

for _name, _src in (("encoder.py", ENCODER), ("worker.py", WORKER), ("sampler.py", SAMPLER),
                    ("decoder.py", DECODER), ("quality.py", QUALITY)):
    with open("/kaggle/working/" + _name, "w", encoding="utf-8") as _f:
        _f.write(_src)


def _dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def _spawn(script, cfg, tasks=None, gpu="0", tag="p"):
    cp = "/kaggle/working/cfg_%s.json" % tag
    _dump(cp, cfg)
    args = [sys.executable, "/kaggle/working/" + script, cp]
    if tasks is not None:
        tp = "/kaggle/working/tasks_%s.json" % tag
        _dump(tp, tasks)
        args.append(tp)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return subprocess.Popen(args, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)


def _pump(proc):
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            print(line, flush=True)


def _wait_all(procs):
    ths = [threading.Thread(target=_pump, args=(p,)) for p in procs]
    for t in ths:
        t.start()
    for p in procs:
        p.wait()
    for t in ths:
        t.join()
    for p in procs:
        print("[kg] child exit code", p.returncode, flush=True)
    return len([f for f in os.listdir(OUT) if f.endswith(".mp4")])


def run_encoder(cfg):
    """提示词编码放在独立子进程（优先 GPU0 fp16 约 10 秒编完，进程退出即释放全部显存）。"""
    gpu_arg = "0" if cfg.get("ngpu", 0) >= 1 else ""
    p = _spawn("encoder.py", cfg, cfg["tasks"], gpu=gpu_arg, tag="enc")
    _wait_all([p])


def run_parallel(cfg):
    run_encoder(cfg)
    n = max(1, min(2, cfg["ngpu"]))
    procs = []
    for rank in range(n):
        tasks = [t for t in cfg["tasks"] if t["slot"] % n == rank]
        if not tasks:
            continue
        procs.append(_spawn("worker.py", cfg, tasks, str(rank), "w%d" % rank))
        time.sleep(10)
    ok = _wait_all(procs)
    print("[kg] parallel finished, clips on disk:", ok, flush=True)
    return ok


def run_pipeline(cfg):
    run_encoder(cfg)
    for f in os.listdir(LAT):
        try:
            os.remove(os.path.join(LAT, f))
        except OSError:
            pass
    dec = _spawn("decoder.py", cfg, None, "1", "dec")
    time.sleep(8)
    sam = _spawn("sampler.py", cfg, cfg["tasks"], "0", "sam")
    ok = _wait_all([sam, dec])
    print("[kg] pipeline finished, clips on disk:", ok, flush=True)
    return ok


def run_quality(cfg):
    p = _spawn("quality.py", cfg, cfg["tasks"], "0,1", "q")
    ok = _wait_all([p])
    print("[kg] quality finished, clips on disk:", ok, flush=True)
    return ok


def main():
    import traceback
    cfg = CFG
    s = cfg["strategy"]
    ok = 0
    if s == "quality_a14b":
        try:
            ok = run_quality(cfg)
        except Exception:
            print("[kg] quality failed: %s" % traceback.format_exc()[-800:], flush=True)
        if ok == 0:
            c2 = dict(cfg)
            c2["model"] = cfg["fallback_model"]
            ok = run_parallel(c2)
    elif s == "pipeline":
        try:
            ok = run_pipeline(cfg)
        except Exception:
            print("[kg] pipeline failed: %s" % traceback.format_exc()[-800:], flush=True)
        if ok == 0:
            ok = run_parallel(cfg)
    else:
        ok = run_parallel(cfg)
    print("[kg] ALL DONE clips=%d expected=%d" % (ok, cfg["n"]), flush=True)


main()
'''


def _task_frames(sc, default_fr=49):
    """按镜头预计算的原生帧数选择（优先 plan 里预算好的 frames，使慢放比<=1.6 不倒放循环）。"""
    if sc.get("frames"):
        return int(sc["frames"])
    if sc.get("is_trailer"):
        return 97
    need = float(sc.get("dur") or 3.0) + 0.65  # 预留转场重叠与片尾余量
    if need <= 3.3:
        cand = 49
    elif need <= 4.4:
        cand = 65
    elif need <= 5.3:
        cand = 81
    else:
        cand = 97
    return cand


def build_code(plan, strategy="quality_a14b", job_id="", max_scenes=None, smoke=False,
               width=None, height=None, frames=None, steps=None, style=None, aspect=None, seed=None,
               skip_shots=None, max_runtime_sec=0, seed_kf_b64=None, mail_cfg=None):
    """把课文分镜或自由剧本编成 notebook 源码（纯文生视频：只送提示词，不送图片）。"""
    cfg = __import__("video_engine").config()
    strategy = strategy if strategy in MODELS else "quality_a14b"
    style = str(style or plan.get("style") or cfg.get("style") or P.DEFAULT_STYLE)
    aspect = str(aspect or plan.get("aspect") or cfg.get("aspect") or "16:9")
    w = int(width or cfg.get("width") or (480 if aspect == "9:16" else 832))
    h = int(height or cfg.get("height") or (832 if aspect == "9:16" else 480))
    # 确保分辨率方向与目标画幅一致（防止 9:16 配置误套给 16:9 剧集）
    if (aspect == "9:16" and w > h) or (aspect == "16:9" and h > w):
        w, h = h, w
    fr = int(frames or cfg.get("frames") or 81)
    st = int(steps or cfg.get("steps") or 24)
    if smoke:
        w, h, fr, st = (384, 640, 33, 6) if aspect == "9:16" else (640, 384, 33, 6)
    # 强制符合 Wan2.2-TI2V-5B 空间 32 对齐（1280×704 / 704×1280 原生 720p）& 时间 4k+1 对齐约束
    w = max(256, (w // 32) * 32)
    h = max(256, (h // 32) * 32)
    fr = max(17, ((fr - 1) // 4) * 4 + 1)

    raw_seed = cfg.get("seed", -1) if seed is None else seed
    try:
        raw_seed = int(raw_seed)
    except (TypeError, ValueError):
        raw_seed = -1
    resolved_seed = raw_seed if raw_seed >= 0 else random.randint(1000, 999999)

    scenes = plan["scenes"]
    if max_scenes:
        scenes = scenes[:max_scenes]

    world = plan.get("world") or ""
    total = len(scenes)
    if strategy in ("minimax_h3_comfy", "minimax_h3_medium"):
        import h3_notebook as H3NB  # noqa: PLC0415
        return H3NB.build_h3_code(
            plan, job_id=job_id, width=width or cfg.get("width"),
            height=height or cfg.get("height"), frames=frames, steps=steps,
            style=style, aspect=aspect, seed=seed, strategy=strategy,
            skip_shots=skip_shots, max_runtime_sec=max_runtime_sec, seed_kf_b64=seed_kf_b64,
            mail_cfg=mail_cfg, upscale_1080p=bool(plan.get("upscale_1080p", cfg.get("upscale_1080p", True))),
        )
    skip_set = {int(x) for x in (skip_shots or [])}
    if strategy == "i2v_keyframe":
        tasks = []
        for idx, sc in enumerate(scenes):
            if int(sc["i"]) in skip_set:
                continue
            kf_p = str(sc.get("keyframe_prompt") or "").strip()
            if not kf_p:
                raw_p = sc["prompt"] if (sc.get("designed") and sc.get("prompt")) else _prompt(
                    sc, world=world, style=style, aspect=aspect, index=idx, total=total)
                kf_p = "Photorealistic modern Chinese live-action TV drama film still, bright soft key light clearly illuminating faces. " + raw_p
            i2v_p = str(sc.get("i2v_prompt") or "").strip()
            if not i2v_p:
                i2v_p = "subtle natural breathing and quiet micro-expression, stable identity and lighting matching the starting frame, smooth slow camera push-in, live-action video"
            tasks.append({
                "i": sc["i"], "slot": sc["i"],
                "kf_prompt": kf_p,
                "prompt": i2v_p,
                "character_indices": list(sc.get("character_indices") or [])[:2],
                "frames": (33 if smoke else _task_frames(sc, fr)),
            })
        chars = list(plan.get("characters") or [])[:4]
        i2v_steps = 4 if (smoke or st <= 8 or st in (20, 24)) else st
        cfg_out = {
            "job": job_id, "lesson": plan.get("lesson", 1), "strategy": "i2v_keyframe",
            "style": style, "aspect": aspect,
            "flux_model": FLUX_MODEL,
            "model": MODELS["i2v_keyframe"],
            "w": w, "h": h, "frames": fr, "fps": int(cfg.get("fps") or 24),
            "kf_steps": 4 if smoke else 6,
            "steps": i2v_steps, "guidance": 1.0,
            "seed": resolved_seed, "n": len(tasks),
            "characters": chars, "tasks": tasks,
        }
        return (_I2V_KEYFRAME_TEMPLATE.replace("__CFG__", json.dumps(cfg_out, ensure_ascii=False))
                .replace("__PIP_LIST__", json.dumps(["diffusers>=0.37", "transformers", "accelerate", "safetensors", "sentencepiece", "protobuf", "imageio", "imageio-ffmpeg", "huggingface_hub", "ftfy"])))

    tasks = []
    for idx, sc in enumerate(scenes):
        if int(sc["i"]) in skip_set:
            continue
        if sc.get("designed") and sc.get("prompt"):
            prompt = P.compose(sc["prompt"], book=plan.get("book") or 1, style=style, aspect=aspect)
        else:
            prompt = _prompt(sc, world=world, style=style, aspect=aspect, index=idx, total=total)
        tasks.append({"i": sc["i"], "slot": sc["i"], "prompt": prompt,
                      "frames": (33 if smoke else _task_frames(sc, fr))})

    cfg_out = {
        "job": job_id, "lesson": plan["lesson"], "strategy": strategy,
        "style": style, "aspect": aspect,
        "model": MODELS[strategy], "fallback_model": MODELS["parallel"],
        "gguf_repo": GGUF_REPO, "gguf_q": cfg.get("gguf_q") or "Q5_K_M",
        "negative": P.negative_prompt(style), "w": w, "h": h, "frames": fr,
        "fps": int(cfg.get("fps") or 24),
        "steps": st, "guidance": 5.0, "guidance2": 3.0, "seed": resolved_seed,
        "n": len(tasks), "tasks": tasks, "boundary_ratio": 0.875,
    }
    return (_TEMPLATE.replace("__CFG__", json.dumps(cfg_out, ensure_ascii=False))
            .replace("__PIP_LIST__", json.dumps(list(PIP))))


def _prompt(scene, world="", style=None, aspect="16:9", index=0, total=1):
    """自动档：清洗旧插画提示词/台词，按电影感 + AI 短剧语法重新拼装（绝不直塞引号台词）。"""
    desc = _clean_desc(scene.get("prompt") or "")
    lines = " ".join((scene.get("text") or "").split())
    if desc:
        base = desc[:340]
    else:
        setting = P.infer_setting(lines)
        kws = P._extract_visual_keywords(lines, limit=4)
        cue = (", featuring " + ", ".join(kws)) if kws else ""
        base = "Cinematic moment set in %s%s, expressive character reaction" % (setting, cue)
    return P.enhance_prompt(
        base,
        shot_kind=scene.get("shot") or "two",
        style=style,
        aspect=aspect,
        index=index,
        total=total,
    )


def _clean_desc(txt):
    junk = ("anatomically", "exactly two arms", "natural face", "clean tidy",
            "16:9, photorealis", "photorealistic", "clean well-maintained",
            "no text", "no subtitles", "shot on 35mm", "documentary realism")
    out = []
    for sent in str(txt).replace("\n", " ").split("."):
        s = sent.strip()
        if not s or any(j.lower() in s.lower() for j in junk):
            continue
        out.append(s)
    return ". ".join(out[:3])


_I2V_KEYFRAME_TEMPLATE = r'''
# -*- coding: utf-8 -*-
"""两段式高清短剧生成：Stage1 FLUX.2-klein-4B 锁脸关键帧 -> Stage2 Wan2.2-TI2V-5B-Turbo 4步 I2V。"""
import os, sys, json, subprocess, time, threading, shutil

CFG = __CFG__
OUT = "/kaggle/working/outputs"
LAT = "/kaggle/working/latents"
EMB = "/kaggle/working/embeds"
for _d in (OUT, LAT, EMB):
    os.makedirs(_d, exist_ok=True)


def _start_sys_telemetry(interval=10):
    def _cpu_sample():
        with open("/proc/stat", encoding="utf-8") as _f:
            _p = [float(x) for x in _f.readline().split()[1:]]
        return sum(_p), _p[3] + (_p[4] if len(_p) > 4 else 0.0)
    def _loop():
        try:
            _pt, _pi = _cpu_sample()
        except Exception:
            _pt, _pi = 0.0, 0.0
        while True:
            time.sleep(interval)
            try:
                _cpu = 0.0
                _t2, _i2 = _cpu_sample()
                if _t2 > _pt:
                    _cpu = round(100.0 * (1.0 - (_i2 - _pi) / (_t2 - _pt)), 1)
                _pt, _pi = _t2, _i2
                _mi = {}
                with open("/proc/meminfo", encoding="utf-8") as _f:
                    for _ln in _f:
                        _k = _ln.split(":", 1)[0]
                        if _k in ("MemTotal", "MemAvailable"):
                            _mi[_k] = float(_ln.split()[1]) / 1048576.0
                _rt = round(_mi.get("MemTotal", 0.0), 1)
                _ru = round(max(0.0, _rt - _mi.get("MemAvailable", 0.0)), 1)
                _gpus = []
                _p = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5)
                if _p.returncode == 0:
                    for _ln in (_p.stdout or "").splitlines():
                        _c = [x.strip() for x in _ln.split(",")]
                        if len(_c) >= 5:
                            _gpus.append({
                                "i": int(_c[0]),
                                "util": float(_c[1] or 0),
                                "mem_used": round(float(_c[2] or 0) / 1024.0, 2),
                                "mem_total": round(float(_c[3] or 0) / 1024.0, 2),
                                "temp": int(float(_c[4] or 0)),
                            })
                print("[kg] [sys] " + json.dumps({
                    "ts": time.strftime("%H:%M:%S"),
                    "cpu": _cpu, "ram_used": _ru, "ram_total": _rt, "gpus": _gpus,
                }, separators=(",", ":")), flush=True)
            except Exception:
                pass
    threading.Thread(target=_loop, daemon=True, name="sys-telemetry").start()

_start_sys_telemetry(10)

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.returncode != 0:
        print("[kg] cmd fail:", cmd[:90], (p.stderr or "")[-300:], flush=True)
    return p


print("[kg] installing deps ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U"] + __PIP_LIST__, check=False)
import torch
NGPU = max(1, torch.cuda.device_count())
print("[kg] torch", torch.__version__, "gpus", NGPU,
      "strategy i2v_keyframe flux", CFG["flux_model"], "wan", CFG["model"],
      "aspect", CFG.get("aspect"), "seed", CFG.get("seed"),
      "res %dx%d frames %d i2v_steps %d" % (CFG["w"], CFG["h"], CFG["frames"], CFG["steps"]), flush=True)
for _i in range(torch.cuda.device_count()):
    print("[kg] gpu%d %s %.1fGB" % (_i, torch.cuda.get_device_name(_i), torch.cuda.get_device_properties(_i).total_memory / 1e9), flush=True)

CFG["out"] = OUT
CFG["lat"] = LAT
CFG["emb"] = EMB
CFG["ngpu"] = NGPU

FLUX_STAGE = r"""# -*- coding: utf-8 -*-
import gc, os, sys, json, time, shutil, traceback
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline

cfg = json.load(open(sys.argv[1]))
ngpu = max(1, int(cfg.get("ngpu") or 1))
out_dir = cfg["out"]
w, h = int(cfg["w"]), int(cfg["h"])
steps = int(cfg.get("kf_steps") or 6)
seed_base = int(cfg["seed"])

print("[kg] flux loading %s (fp16) ..." % cfg["flux_model"], flush=True)
pipe = Flux2KleinPipeline.from_pretrained(cfg["flux_model"], torch_dtype=torch.float16)
if ngpu >= 2:
    pipe.text_encoder.to("cuda:0")
    pipe.transformer.to("cuda:1")
    pipe.vae.to("cuda:1")
    Flux2KleinPipeline._execution_device = property(lambda self: torch.device("cuda:1"))
    exec_dev = "cuda:1"
else:
    pipe.enable_model_cpu_offload()
    exec_dev = "cuda"
try:
    pipe.vae.enable_tiling()
except Exception:
    pass
print("[kg] flux ready (ngpu=%d exec=%s)" % (ngpu, exec_dev), flush=True)


def _gen_image(prompt, width, height, seed, refs=None):
    gen = torch.Generator(device=exec_dev).manual_seed(int(seed))
    kw = dict(height=height, width=width, num_inference_steps=steps, guidance_scale=1.0, generator=gen)
    if refs:
        kw["image"] = refs
    if ngpu >= 2:
        with torch.no_grad():
            pe, _ = pipe.encode_prompt(prompt=prompt, device="cuda:0", max_sequence_length=512)
        pe = pe.to("cuda:1")
        return pipe(prompt=None, prompt_embeds=pe, **kw).images[0]
    return pipe(prompt=prompt, **kw).images[0]


chars = cfg.get("characters") or []
char_imgs = {}
for c in chars:
    ci = int(c.get("idx", 0))
    t0 = time.time()
    app = str(c.get("appearance_en") or "a poised Chinese adult in smart modern attire").strip()
    c_prompt = (
        "Photorealistic studio character portrait photograph, head and shoulders facing front-three-quarter toward camera, "
        "clean soft even studio lighting illuminating face clearly, neutral light gray softly blurred backdrop, "
        "natural neutral skin tones, sharp eyes, realistic skin texture, %s, no text, no watermark." % app
    )
    try:
        im = _gen_image(c_prompt, 512, 768, seed_base + 7919 * (ci + 1))
        cp = os.path.join(out_dir, "char_%02d.png" % ci)
        im.save(cp)
        ref_im = im.copy()
        ref_im.thumbnail((512, 512), Image.LANCZOS)
        char_imgs[ci] = ref_im
        print("[kg] char %d/%d done %.1fs (%s)" % (ci + 1, len(chars), time.time() - t0, c.get("name", "")), flush=True)
    except Exception as _e:
        print("[kg] WARN char %d failed: %s" % (ci, str(_e)[:220]), flush=True)

manifest = {"chars": sorted(char_imgs.keys()), "keyframes": []}
tasks = cfg.get("tasks") or []
for idx, t in enumerate(tasks):
    ti = int(t["i"])
    t0 = time.time()
    ref_ids = [ci for ci in (t.get("character_indices") or []) if ci in char_imgs][:2]
    refs = [char_imgs[ci] for ci in ref_ids]
    kp = str(t.get("kf_prompt") or "").strip()
    used_ref = False
    try:
        if refs:
            if len(refs) == 1:
                kp_ref = "Keep the exact same person, face, age, hair, and outfit as reference image 1. " + kp
            else:
                kp_ref = "Keep the exact same faces, ages, hair, and outfits as reference image 1 and reference image 2. " + kp
            try:
                im = _gen_image(kp_ref, w, h, seed_base + 131 * (ti + 1), refs=refs)
                used_ref = True
            except Exception as _re:
                print("[kg] WARN kf %d multi-ref fallback to text-only: %s" % (ti, str(_re)[:180]), flush=True)
                im = _gen_image(kp, w, h, seed_base + 131 * (ti + 1), refs=None)
        else:
            im = _gen_image(kp, w, h, seed_base + 131 * (ti + 1), refs=None)
        kp_out = os.path.join(out_dir, "kf_%03d.png" % ti)
        im.save(kp_out)
        manifest["keyframes"].append({"i": ti, "file": "kf_%03d.png" % ti, "ref_chars": ref_ids if used_ref else []})
        print("[kg] kf %d/%d done %.1fs (ref=%s size=%dx%d)" % (idx + 1, len(tasks), time.time() - t0, ref_ids if used_ref else "none", w, h), flush=True)
    except Exception:
        print("[kg] FAIL kf %d: %s" % (ti, traceback.format_exc()[-500:]), flush=True)

with open(os.path.join(out_dir, "kf_manifest.json"), "w", encoding="utf-8") as _f:
    json.dump(manifest, _f, ensure_ascii=False, indent=2)

del pipe
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# 释放 FLUX.2 缓存（约 16GB），避免下载 Wan2.2-5B-Turbo 时磁盘告急
for _root in (os.path.expanduser("~/.cache/huggingface/hub"), "/root/.cache/huggingface/hub"):
    _d = os.path.join(_root, "models--" + cfg["flux_model"].replace("/", "--"))
    if os.path.isdir(_d):
        try:
            shutil.rmtree(_d, ignore_errors=True)
            print("[kg] cache freed %s" % _d, flush=True)
        except Exception:
            pass
print("[kg] flux stage done (keyframes=%d/%d)" % (len(manifest["keyframes"]), len(tasks)), flush=True)
"""

I2V_ENC = r"""# -*- coding: utf-8 -*-
import os, sys, json, time
import torch
from transformers import UMT5EncoderModel, AutoTokenizer

cfg = json.load(open(sys.argv[1]))
MAXLEN = 512


def _load_te(dev, dtype):
    print("[kg] i2v encoder loading umt5 on %s (%s)" % (dev, dtype), flush=True)
    te = UMT5EncoderModel.from_pretrained(cfg["model"], subfolder="text_encoder", torch_dtype=dtype).to(dev)
    te.eval()
    return te


def _encode_all(te, tok, dev):
    def encode(text):
        ti = tok([text or ""], padding="max_length", max_length=MAXLEN,
                 truncation=True, add_special_tokens=True,
                 return_attention_mask=True, return_tensors="pt")
        ids = ti.input_ids.to(dev)
        mask = ti.attention_mask.to(dev)
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            emb = te(ids, mask).last_hidden_state
        out_list = []
        for u, v in zip(emb.float(), seq_lens):
            uu = u[:v]
            out_list.append(torch.cat([uu, uu.new_zeros(MAXLEN - uu.size(0), uu.size(1))], dim=0))
        return torch.stack(out_list, dim=0)

    t0 = time.time()
    out = []
    for t in cfg["tasks"]:
        pe = encode(t["prompt"])
        amax = float(pe.abs().max().item())
        fin = bool(torch.isfinite(pe).all().item())
        if not fin or amax > 50000:
            return False, None, t0, "prompt %d invalid (max=%.2f finite=%s)" % (t["i"], amax, fin)
        out.append((t["i"], pe.float().cpu(), amax))
    return True, out, t0, "ok"


tok = AutoTokenizer.from_pretrained(cfg["model"], subfolder="tokenizer")
attempts = []
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    if cap[0] >= 8:
        attempts.append((torch.device("cuda:0"), torch.bfloat16))
    else:
        attempts.append((torch.device("cuda:0"), torch.float16))
        attempts.append((torch.device("cuda:0"), torch.bfloat16))
attempts.append((torch.device("cpu"), torch.float32))

done = False
for dev, dtype in attempts:
    te = None
    try:
        te = _load_te(dev, dtype)
        ok, items, t0, reason = _encode_all(te, tok, dev)
        if not ok:
            print("[kg] WARN i2v encoder %s/%s invalid: %s" % (dev, dtype, reason), flush=True)
            del te
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        for idx, pe, amax in items:
            torch.save({"pe": pe}, os.path.join(cfg["emb"], "emb_%03d.pt" % idx))
            print("[kg] i2v encode %d/%d done (%.1fs %s/%s max=%.1f)" % (idx + 1, cfg["n"], time.time() - t0, dev, dtype, amax), flush=True)
        done = True
        break
    except Exception as _e:
        print("[kg] i2v encoder %s/%s failed: %s" % (dev, dtype, str(_e)[:200]), flush=True)
        del te
        if dev.type == "cuda":
            torch.cuda.empty_cache()
if not done:
    raise SystemExit("i2v encoder failed on all dtypes")
"""

I2V_WORKER = r"""# -*- coding: utf-8 -*-
import gc, os, sys, json, time, traceback
import numpy as np
import torch
from PIL import Image
from diffusers import WanImageToVideoPipeline, WanTransformer3DModel, AutoencoderKLWan, UniPCMultistepScheduler
from diffusers.utils import export_to_video

cfg = json.load(open(sys.argv[1]))
tasks = json.load(open(sys.argv[2]))
torch.backends.cuda.matmul.allow_tf32 = True
print("[kg] loading i2v transformer(fp16)+vae(fp32) on gpu %s" % os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)

vae = AutoencoderKLWan.from_pretrained(cfg["model"], subfolder="vae", torch_dtype=torch.float32)
try:
    vae.enable_tiling()
    vae.enable_slicing()
except Exception:
    pass
sch = UniPCMultistepScheduler.from_config(
    UniPCMultistepScheduler.from_pretrained(cfg["model"], subfolder="scheduler").config,
    flow_shift=5.0,
)
tr = WanTransformer3DModel.from_pretrained(cfg["model"], subfolder="transformer", torch_dtype=torch.float16).to("cuda")
vae = vae.to("cuda")
pipe = WanImageToVideoPipeline(
    tokenizer=None, text_encoder=None, vae=vae, scheduler=sch, transformer=tr, expand_timesteps=True
)
WanImageToVideoPipeline._execution_device = property(lambda self: torch.device("cuda"))
offload_mode = False
print("[kg] worker ready (i2v turbo 4-step stage)", flush=True)


def _denorm_latents(lat, vae_mod):
    lat = lat.to(device=vae_mod.device, dtype=torch.float32)
    if getattr(vae_mod.config, "latents_mean", None) is not None and getattr(vae_mod.config, "latents_std", None) is not None:
        mean = torch.tensor(vae_mod.config.latents_mean, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae_mod.config.latents_std, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        return lat * std + mean
    return lat / float(vae_mod.config.scaling_factor)


def _sample_i2v(pipe_mod, t, dtype_tag):
    kf_path = os.path.join(cfg["out"], "kf_%03d.png" % t["i"])
    if not os.path.exists(kf_path):
        raise FileNotFoundError("missing keyframe " + kf_path)
    kf_img = Image.open(kf_path).convert("RGB").resize((int(cfg["w"]), int(cfg["h"])), Image.LANCZOS)
    e = torch.load(os.path.join(cfg["emb"], "emb_%03d.pt" % t["i"]), map_location="cpu")
    pe = e["pe"].to(device="cuda", dtype=dtype_tag)
    if not torch.isfinite(pe).all():
        raise RuntimeError("emb_%03d non-finite" % t["i"])
    gen = torch.Generator("cpu").manual_seed(int(cfg["seed"]) + t["i"] * 131)
    with torch.inference_mode():
        res = pipe_mod(
            image=kf_img,
            prompt_embeds=pe,
            height=int(cfg["h"]),
            width=int(cfg["w"]),
            num_frames=int(t.get("frames") or cfg["frames"]),
            num_inference_steps=int(cfg["steps"]),
            guidance_scale=float(cfg.get("guidance") or 1.0),
            generator=gen,
            output_type="latent",
        )
    return res.frames.detach().float().cpu()


sampled = []
retry_bf16 = []
for t in tasks:
    t0 = time.time()
    try:
        lat = _sample_i2v(pipe, t, torch.float16)
        fin = bool(torch.isfinite(lat).all().item())
        lstd = float(lat.std().item())
        print("[kg] i2v sample %d/%d fp16 %.0fs (std=%.3f finite=%s)" % (
            t["i"] + 1, cfg["n"], time.time() - t0, lstd, fin), flush=True)
        if not fin or lstd < 1e-4:
            retry_bf16.append((t, t0))
        else:
            lp = os.path.join(cfg["lat"], "lat_%03d.pt" % t["i"])
            torch.save(lat, lp)
            sampled.append((t, lp, time.time() - t0))
    except RuntimeError as _oe:
        if "out of memory" in str(_oe).lower() and not offload_mode:
            print("[kg] WARN OOM in i2v sample %d, enabling cpu offload" % t["i"], flush=True)
            torch.cuda.empty_cache()
            pipe.enable_model_cpu_offload()
            offload_mode = True
            try:
                lat = _sample_i2v(pipe, t, torch.float16)
                if bool(torch.isfinite(lat).all().item()) and float(lat.std().item()) >= 1e-4:
                    lp = os.path.join(cfg["lat"], "lat_%03d.pt" % t["i"])
                    torch.save(lat, lp)
                    sampled.append((t, lp, time.time() - t0))
                    print("[kg] i2v sample %d/%d offload %.0fs ok" % (t["i"] + 1, cfg["n"], time.time() - t0), flush=True)
            except Exception:
                print("[kg] FAIL i2v offload %d: %s" % (t["i"], traceback.format_exc()[-700:]), flush=True)
        else:
            print("[kg] FAIL i2v sample %d: %s" % (t["i"], traceback.format_exc()[-700:]), flush=True)
    except Exception:
        print("[kg] FAIL i2v sample %d: %s" % (t["i"], traceback.format_exc()[-700:]), flush=True)
    torch.cuda.empty_cache()

del pipe, tr
gc.collect()
torch.cuda.empty_cache()

if retry_bf16:
    print("[kg] retrying %d scene(s) in bfloat16" % len(retry_bf16), flush=True)
    tr_bf = WanTransformer3DModel.from_pretrained(cfg["model"], subfolder="transformer", torch_dtype=torch.bfloat16).to("cuda")
    pipe_bf = WanImageToVideoPipeline(
        tokenizer=None, text_encoder=None, vae=vae, scheduler=sch, transformer=tr_bf, expand_timesteps=True
    )
    for t, t0 in retry_bf16:
        try:
            lat = _sample_i2v(pipe_bf, t, torch.bfloat16)
            if bool(torch.isfinite(lat).all().item()) and float(lat.std().item()) >= 1e-4:
                lp = os.path.join(cfg["lat"], "lat_%03d.pt" % t["i"])
                torch.save(lat, lp)
                sampled.append((t, lp, time.time() - t0))
                print("[kg] i2v sample %d/%d bf16 %.0fs ok" % (t["i"] + 1, cfg["n"], time.time() - t0), flush=True)
        except Exception:
            print("[kg] FAIL i2v bf16 %d: %s" % (t["i"], traceback.format_exc()[-700:]), flush=True)
        torch.cuda.empty_cache()
    del pipe_bf, tr_bf
    gc.collect()
    torch.cuda.empty_cache()

print("[kg] moving vae (float32) to cuda for decode (%d clip(s))" % len(sampled), flush=True)
vae = vae.to("cuda")
for t, lp, st_sec in sampled:
    td = time.time()
    try:
        lat = torch.load(lp, map_location="cuda")
        with torch.no_grad():
            video = vae.decode(_denorm_latents(lat, vae), return_dict=False)[0]
        arr = np.transpose(video.float().cpu().numpy(), (0, 2, 3, 4, 1))
        fin_v = bool(np.isfinite(arr).all())
        frames = [((np.nan_to_num(f, nan=0.0) / 2.0 + 0.5).clip(0.0, 1.0) * 255.0).round().astype("uint8") for f in arr[0]]
        stack = np.stack(frames[:min(12, len(frames))], axis=0).astype("float32")
        pmean, pstd = float(stack.mean()), float(stack.std())
        pmin, pmax = int(stack.min()), int(stack.max())
        warn = " WARN_BLANK" if (not fin_v or (pstd < 2.0 and pmean < 2.0) or pmax < 8) else ""
        export_to_video([Image.fromarray(f) for f in frames], os.path.join(cfg["out"], "scene_%03d.mp4" % t["i"]), fps=cfg["fps"])
        print("[kg] clip %d/%d done %.0fs (dec=%.0fs mean=%.1f std=%.1f range=%d..%d finite=%s%s)" % (
            t["i"] + 1, cfg["n"], st_sec + (time.time() - td), time.time() - td, pmean, pstd, pmin, pmax, fin_v, warn), flush=True)
        del video, arr, frames, stack
    except Exception:
        print("[kg] FAIL decode %d: %s" % (t["i"], traceback.format_exc()[-800:]), flush=True)
    try:
        os.remove(lp)
    except OSError:
        pass
    torch.cuda.empty_cache()
"""

for _nm, _src in (("flux_stage.py", FLUX_STAGE), ("i2v_enc.py", I2V_ENC), ("i2v_worker.py", I2V_WORKER)):
    with open("/kaggle/working/" + _nm, "w", encoding="utf-8") as _f:
        _f.write(_src)


def _dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def _spawn(script, cfg, tasks=None, gpu="0", tag="p"):
    cp = "/kaggle/working/cfg_%s.json" % tag
    _dump(cp, cfg)
    args = [sys.executable, "/kaggle/working/" + script, cp]
    if tasks is not None:
        tp = "/kaggle/working/tasks_%s.json" % tag
        _dump(tp, tasks)
        args.append(tp)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return subprocess.Popen(args, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)


def _pump(proc):
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            print(line, flush=True)


def _wait_all(procs):
    ths = [threading.Thread(target=_pump, args=(p,)) for p in procs]
    for t in ths:
        t.start()
    for p in procs:
        p.wait()
    for t in ths:
        t.join()
    for p in procs:
        print("[kg] child exit code", p.returncode, flush=True)


def main():
    # Stage 1: FLUX.2-klein-4B（双卡可见，内部分配 te=cuda:0, dit+vae=cuda:1）
    p_fx = _spawn("flux_stage.py", CFG, None, gpu="0,1" if NGPU >= 2 else "0", tag="fx")
    _wait_all([p_fx])
    kf_count = len([f for f in os.listdir(OUT) if f.startswith("kf_") and f.endswith(".png")])
    if kf_count == 0:
        raise SystemExit("flux_stage produced 0 keyframes")

    # Stage 2a: UMT5 编码动作提示词
    p_en = _spawn("i2v_enc.py", CFG, None, gpu="0", tag="en")
    _wait_all([p_en])

    # Stage 2b: 双卡并行 Wan2.2-TI2V-5B-Turbo 4步 I2V
    n = max(1, min(2, NGPU))
    procs = []
    for rank in range(n):
        tasks = [t for t in CFG["tasks"] if t["slot"] % n == rank]
        if not tasks:
            continue
        procs.append(_spawn("i2v_worker.py", CFG, tasks, str(rank), "iw%d" % rank))
        time.sleep(10)
    _wait_all(procs)
    ok = len([f for f in os.listdir(OUT) if f.endswith(".mp4")])
    print("[kg] ALL DONE clips=%d expected=%d keyframes=%d" % (ok, CFG["n"], kf_count), flush=True)


main()
'''


_PACK_TEMPLATE = r'''
# -*- coding: utf-8 -*-
import os, sys, json, subprocess, time, threading, shutil

CFG = __CFG__
OUT = "/kaggle/working/outputs"
EMB = "/tmp/nce_embeds"
LAT = "/tmp/nce_latents"
ABORT_FLAG = "/tmp/nce_pack_abort"
for _d in (OUT, EMB, LAT):
    os.makedirs(_d, exist_ok=True)
if os.path.exists(ABORT_FLAG):
    os.remove(ABORT_FLAG)


def _start_sys_telemetry(interval=10):
    def _cpu_sample():
        with open("/proc/stat", encoding="utf-8") as _f:
            _p = [float(x) for x in _f.readline().split()[1:]]
        return sum(_p), _p[3] + (_p[4] if len(_p) > 4 else 0.0)
    def _loop():
        try:
            _pt, _pi = _cpu_sample()
        except Exception:
            _pt, _pi = 0.0, 0.0
        while True:
            time.sleep(interval)
            try:
                _cpu = 0.0
                _t2, _i2 = _cpu_sample()
                if _t2 > _pt:
                    _cpu = round(100.0 * (1.0 - (_i2 - _pi) / (_t2 - _pt)), 1)
                _pt, _pi = _t2, _i2
                _mi = {}
                with open("/proc/meminfo", encoding="utf-8") as _f:
                    for _ln in _f:
                        _k = _ln.split(":", 1)[0]
                        if _k in ("MemTotal", "MemAvailable"):
                            _mi[_k] = float(_ln.split()[1]) / 1048576.0
                _rt = round(_mi.get("MemTotal", 0.0), 1)
                _ru = round(max(0.0, _rt - _mi.get("MemAvailable", 0.0)), 1)
                _gpus = []
                _p = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5)
                if _p.returncode == 0:
                    for _ln in (_p.stdout or "").splitlines():
                        _c = [x.strip() for x in _ln.split(",")]
                        if len(_c) >= 5:
                            _gpus.append({
                                "i": int(_c[0]),
                                "util": float(_c[1] or 0),
                                "mem_used": round(float(_c[2] or 0) / 1024.0, 2),
                                "mem_total": round(float(_c[3] or 0) / 1024.0, 2),
                                "temp": int(float(_c[4] or 0)),
                            })
                print("[kg] [sys] " + json.dumps({
                    "ts": time.strftime("%H:%M:%S"),
                    "cpu": _cpu, "ram_used": _ru, "ram_total": _rt, "gpus": _gpus,
                }, separators=(",", ":")), flush=True)
            except Exception:
                pass
    threading.Thread(target=_loop, daemon=True, name="sys-telemetry").start()

_start_sys_telemetry(10)

def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.returncode != 0:
        print("[kg] cmd fail:", cmd[:90], (p.stderr or "")[-300:], flush=True)
    return p


SESSION_T0 = time.time()
print("[kg] installing deps ...", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U"] + __PIP_LIST__, check=False)
import torch
NGPU = max(1, torch.cuda.device_count())
print("[kg] torch", torch.__version__, "gpus", NGPU,
      "pack_lessons", len(CFG["lessons"]),
      "budget_sec", CFG["session_budget_sec"],
      "res %dx%d frames %d steps %d" % (CFG["w"], CFG["h"], CFG["frames"], CFG["steps"]), flush=True)
for _i in range(torch.cuda.device_count()):
    print("[kg] gpu%d %s" % (_i, torch.cuda.get_device_name(_i)), flush=True)

CFG["out"] = OUT
CFG["emb"] = EMB
CFG["lat"] = LAT
CFG["abort"] = ABORT_FLAG
CFG["ngpu"] = NGPU
CFG["session_t0"] = SESSION_T0

PACK_ENC = r"""# -*- coding: utf-8 -*-
import os, sys, json, time
import torch
from transformers import UMT5EncoderModel, AutoTokenizer

cfg = json.load(open(sys.argv[1]))
MAXLEN = 512
all_tasks = []
for ls in cfg["lessons"]:
    for t in ls["tasks"]:
        all_tasks.append((ls["key"], t["i"], t["prompt"]))
total = len(all_tasks)


def _load_te(dev, dtype):
    print("[kg] encoder loading umt5 on %s (%s) for %d prompts" % (dev, dtype, total), flush=True)
    te = UMT5EncoderModel.from_pretrained(cfg["model"], subfolder="text_encoder", torch_dtype=dtype).to(dev)
    te.eval()
    return te


def _encode_all(te, tok, dev):
    def encode(text):
        ti = tok([text or ""], padding="max_length", max_length=MAXLEN,
                 truncation=True, add_special_tokens=True,
                 return_attention_mask=True, return_tensors="pt")
        ids = ti.input_ids.to(dev)
        mask = ti.attention_mask.to(dev)
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.no_grad():
            emb = te(ids, mask).last_hidden_state
        # 官方 WanPipeline._get_t5_prompt_embeds 强制将 padding 尾段置零
        out_list = []
        for u, v in zip(emb.float(), seq_lens):
            uu = u[:v]
            out_list.append(torch.cat([uu, uu.new_zeros(MAXLEN - uu.size(0), uu.size(1))], dim=0))
        return torch.stack(out_list, dim=0)

    t0 = time.time()
    ne = encode(cfg["negative"])
    if not torch.isfinite(ne).all() or ne.abs().max().item() > 50000:
        return False, None, t0, "negative overflow/nan"
    ne_cpu = ne.float().cpu()
    torch.save(ne_cpu, os.path.join(cfg["emb"], "neg.pt"))
    for idx, (lkey, si, prompt) in enumerate(all_tasks, 1):
        pe = encode(prompt)
        amax = float(pe.abs().max().item())
        fin = bool(torch.isfinite(pe).all().item())
        if not fin or amax > 50000:
            return False, None, t0, "%s_%d overflow/nan (max=%.2f finite=%s)" % (lkey, si, amax, fin)
        torch.save(pe.float().cpu(), os.path.join(cfg["emb"], "pe_%s_%03d.pt" % (lkey, si)))
        if idx == 1 or idx % 6 == 0 or idx == total:
            print("[kg] encode %d/%d done (%.1fs %s/%s max=%.1f)" % (idx, total, time.time() - t0, dev, dtype, amax), flush=True)
    return True, total, t0, "ok"


tok = AutoTokenizer.from_pretrained(cfg["model"], subfolder="tokenizer")
attempts = []
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    if cap[0] >= 8:
        attempts.append((torch.device("cuda:0"), torch.bfloat16))
    else:
        attempts.append((torch.device("cuda:0"), torch.float16))
        attempts.append((torch.device("cuda:1"), torch.float16))
        attempts.append((torch.device("cuda:0"), torch.bfloat16))
attempts.append((torch.device("cpu"), torch.float32))

ok_all = False
for dev, dtype in attempts:
    te = None
    try:
        te = _load_te(dev, dtype)
        ok, n_done, t0, reason = _encode_all(te, tok, dev)
        if not ok:
            print("[kg] WARN encoder %s/%s invalid: %s; retrying" % (dev, dtype, reason), flush=True)
            del te
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue
        print("[kg] encoder done %.1fs (%d prompts, %s/%s)" % (time.time() - t0, n_done, dev, dtype), flush=True)
        ok_all = True
        break
    except Exception as _e:
        print("[kg] encoder %s/%s failed: %s" % (dev, dtype, str(_e)[:200]), flush=True)
        del te
        if dev.type == "cuda":
            torch.cuda.empty_cache()
if not ok_all:
    raise SystemExit("pack encoder failed on all dtypes")
"""

PACK_WORKER = r"""# -*- coding: utf-8 -*-
import gc, os, sys, json, time, shutil, traceback
import numpy as np
import torch
from PIL import Image
from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, UniPCMultistepScheduler
from diffusers.utils import export_to_video

cfg = json.load(open(sys.argv[1]))
rank = int(sys.argv[2])
ngpu = max(1, int(cfg.get("ngpu") or 1))
torch.backends.cuda.matmul.allow_tf32 = True

vae = AutoencoderKLWan.from_pretrained(cfg["model"], subfolder="vae", torch_dtype=torch.float32)
sch = UniPCMultistepScheduler.from_pretrained(cfg["model"], subfolder="scheduler")
ne_cpu = torch.load(os.path.join(cfg["emb"], "neg.pt"), map_location="cpu")
WanPipeline._execution_device = property(lambda self: torch.device("cuda"))


def _aborted():
    return os.path.exists(cfg["abort"])


def _denorm_latents(lat, vae_mod):
    lat = lat.to(device=vae_mod.device, dtype=torch.float32)
    if getattr(vae_mod.config, "latents_mean", None) is not None and getattr(vae_mod.config, "latents_std", None) is not None:
        mean = torch.tensor(vae_mod.config.latents_mean, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae_mod.config.latents_std, device=lat.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        return lat * std + mean
    return lat / float(vae_mod.config.scaling_factor)


def _decode_batch(items, check_first_blank=False):
    global vae
    if not items:
        return True
    print("[kg] gpu%d moving vae (float32) to cuda for %d clip(s)" % (rank, len(items)), flush=True)
    vae = vae.to("cuda")
    try:
        vae.enable_tiling()
    except Exception:
        pass
    try:
        vae.enable_slicing()
    except Exception:
        pass
    all_ok = True
    for lkey, si, n_clips, lp, st_sec in items:
        if _aborted():
            break
        td = time.time()
        try:
            lat = torch.load(lp, map_location="cuda")
            with torch.no_grad():
                video = vae.decode(_denorm_latents(lat, vae), return_dict=False)[0]
            arr = np.transpose(video.float().cpu().numpy(), (0, 2, 3, 4, 1))
            fin_v = bool(np.isfinite(arr).all())
            frames = [((np.nan_to_num(f, nan=0.0) / 2.0 + 0.5).clip(0.0, 1.0) * 255.0).round().astype("uint8") for f in arr[0]]
            stack = np.stack(frames[:min(12, len(frames))], axis=0).astype("float32")
            pmean, pstd = float(stack.mean()), float(stack.std())
            pmin, pmax = int(stack.min()), int(stack.max())
            is_blank = (not fin_v or (pstd < 2.0 and pmean < 2.0) or pmax < 8)
            out_p = os.path.join(cfg["out"], "%s_scene_%03d.mp4" % (lkey, si))
            tmp_p = out_p + ".part.mp4"
            # diffusers export_to_video 会对 uint8 np.ndarray 再次乘 255 溢出成全白！必须传 PIL.Image
            export_to_video([Image.fromarray(f) for f in frames], tmp_p, fps=cfg["fps"])
            os.replace(tmp_p, out_p)
            print("[kg] lesson %s clip %d/%d done %.0fs (dec=%.0fs mean=%.1f std=%.1f range=%d..%d finite=%s%s)" % (
                lkey, si + 1, n_clips, st_sec + (time.time() - td), time.time() - td, pmean, pstd, pmin, pmax, fin_v,
                " WARN_BLANK" if is_blank else ""), flush=True)
            del video, arr, frames, stack
            if is_blank and check_first_blank:
                print("[kg] FATAL WARN_BLANK on first lesson %s scene %d, aborting pack" % (lkey, si), flush=True)
                open(cfg["abort"], "w").write("blank:%s:%d" % (lkey, si))
                all_ok = False
                break
        except Exception:
            print("[kg] FAIL decode %s_%d: %s" % (lkey, si, traceback.format_exc()[-800:]), flush=True)
        try:
            os.remove(lp)
        except OSError:
            pass
        torch.cuda.empty_cache()
    vae = vae.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    return all_ok


# 首课独立成组先解码做防黑屏 fail-fast 校验，后续每 4 课一组复用驻留显存的 transformer
lessons = cfg["lessons"]
groups = []
if lessons:
    groups.append(lessons[:1])
    rest = lessons[1:]
    for g0 in range(0, len(rest), 4):
        groups.append(rest[g0:g0 + 4])

budget = float(cfg["session_budget_sec"])
session_t0 = float(cfg["session_t0"])
est_lesson_sec = float(cfg.get("est_lesson_sec") or 1400.0)
reserve_decode_sec = 900.0

for gidx, grp in enumerate(groups):
    if _aborted():
        break
    elapsed = time.time() - session_t0
    if elapsed + est_lesson_sec * 0.6 + reserve_decode_sec > budget:
        print("[kg] BUDGET_STOP gpu%d elapsed=%.0fs budget=%.0fs" % (rank, elapsed, budget), flush=True)
        break
    print("[kg] gpu%d loading transformer (fp16) for group %d/%d (%s..%s)" % (
        rank, gidx + 1, len(groups), grp[0]["key"], grp[-1]["key"]), flush=True)
    tr = WanTransformer3DModel.from_pretrained(cfg["model"], subfolder="transformer", torch_dtype=torch.float16).to("cuda")
    pipe = WanPipeline(tokenizer=None, text_encoder=None, vae=vae, scheduler=sch, transformer=tr, expand_timesteps=True)
    pending_decode = []
    for ls in grp:
        if _aborted():
            break
        elapsed = time.time() - session_t0
        if pending_decode and elapsed + est_lesson_sec + reserve_decode_sec > budget:
            print("[kg] BUDGET_STOP gpu%d before %s elapsed=%.0fs" % (rank, ls["key"], elapsed), flush=True)
            break
        if shutil.disk_usage("/kaggle/working").free < 1.5e9:
            print("[kg] DISK_STOP gpu%d before %s" % (rank, ls["key"]), flush=True)
            break
        lkey = ls["key"]
        my_tasks = [t for t in ls["tasks"] if t["slot"] % ngpu == rank]
        n_clips = len(ls["tasks"])
        for t in my_tasks:
            if _aborted():
                break
            t0 = time.time()
            ep = os.path.join(cfg["emb"], "pe_%s_%03d.pt" % (lkey, t["i"]))
            try:
                pe = torch.load(ep, map_location="cpu").to(device="cuda", dtype=torch.float16)
                ne = ne_cpu.to(device="cuda", dtype=torch.float16)
                if not (torch.isfinite(pe).all() and torch.isfinite(ne).all()):
                    raise RuntimeError("emb non-finite")
                gen = torch.Generator("cpu").manual_seed(cfg["seed"] + int(ls["lesson"]) * 997 + t["i"] * 131)
                res = pipe(prompt_embeds=pe, negative_prompt_embeds=ne,
                           height=cfg["h"], width=cfg["w"], num_frames=int(t.get("frames") or cfg["frames"]),
                           num_inference_steps=cfg["steps"], guidance_scale=cfg["guidance"],
                           generator=gen, output_type="latent")
                lat = res.frames.detach().float().cpu()
                fin = bool(torch.isfinite(lat).all().item())
                lstd = float(lat.std().item())
                print("[kg] sample %s %d/%d %.0fs (std=%.3f finite=%s)" % (
                    lkey, t["i"] + 1, n_clips, time.time() - t0, lstd, fin), flush=True)
                if fin and lstd >= 1e-4:
                    lp = os.path.join(cfg["lat"], "lat_%s_%03d.pt" % (lkey, t["i"]))
                    torch.save(lat, lp)
                    pending_decode.append((lkey, t["i"], n_clips, lp, time.time() - t0))
                else:
                    print("[kg] WARN invalid latent %s_%d" % (lkey, t["i"]), flush=True)
            except Exception:
                print("[kg] FAIL sample %s_%d: %s" % (lkey, t["i"], traceback.format_exc()[-800:]), flush=True)
            try:
                os.remove(ep)
            except OSError:
                pass
            torch.cuda.empty_cache()
    del pipe, tr
    gc.collect()
    torch.cuda.empty_cache()
    if pending_decode:
        ok_dec = _decode_batch(pending_decode, check_first_blank=(gidx == 0))
        if not ok_dec:
            break
    if time.time() - session_t0 + est_lesson_sec * 0.6 + reserve_decode_sec > budget:
        print("[kg] BUDGET_STOP gpu%d after group %d" % (rank, gidx + 1), flush=True)
        break
print("[kg] gpu%d pack worker finished" % rank, flush=True)
"""

for _nm, _src in (("pack_enc.py", PACK_ENC), ("pack_worker.py", PACK_WORKER)):
    with open("/kaggle/working/" + _nm, "w", encoding="utf-8") as _f:
        _f.write(_src)


def _dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def _spawn(args, gpu="0"):
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return subprocess.Popen(args, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)


def _pump(proc):
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            print(line, flush=True)


def _scan_manifest(done_set):
    completed = []
    clips_map = {}
    for ls in CFG["lessons"]:
        lkey = ls["key"]
        want = [t["i"] for t in ls["tasks"]]
        have = [i for i in want if os.path.isfile(os.path.join(OUT, "%s_scene_%03d.mp4" % (lkey, i)))]
        if have:
            clips_map[lkey] = have
        if len(have) == len(want) and want:
            completed.append(lkey)
            if lkey not in done_set:
                done_set.add(lkey)
                print("[kg] LESSON_DONE %s (%d/%d)" % (lkey, len(done_set), len(CFG["lessons"])), flush=True)
    man = {
        "pack_id": CFG["job"],
        "completed_lessons": completed,
        "clips": clips_map,
        "aborted": os.path.exists(ABORT_FLAG),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp = os.path.join(OUT, "manifest.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    os.replace(tmp, os.path.join(OUT, "manifest.json"))
    return man


def main():
    cp = "/kaggle/working/cfg_pack.json"
    _dump(cp, CFG)
    pe = _spawn([sys.executable, "/kaggle/working/pack_enc.py", cp], gpu="0")
    te = threading.Thread(target=_pump, args=(pe,))
    te.start(); pe.wait(); te.join()
    print("[kg] pack_enc exit", pe.returncode, flush=True)
    if pe.returncode != 0:
        raise SystemExit("pack_enc failed")

    n = max(1, min(2, NGPU))
    done_set = set()
    stop_watch = threading.Event()

    def watch():
        while not stop_watch.wait(20):
            try:
                _scan_manifest(done_set)
            except Exception:
                pass

    wt = threading.Thread(target=watch, daemon=True)
    wt.start()

    procs = []
    for rank in range(n):
        procs.append(_spawn([sys.executable, "/kaggle/working/pack_worker.py", cp, str(rank)], gpu=str(rank)))
        time.sleep(10)
    ths = [threading.Thread(target=_pump, args=(p,)) for p in procs]
    for t in ths:
        t.start()
    for p in procs:
        p.wait()
    for t in ths:
        t.join()
    stop_watch.set()
    wt.join(timeout=5)
    man = _scan_manifest(done_set)
    total_clips = sum(len(v) for v in man["clips"].values())
    print("[kg] PACK DONE lessons=%d/%d clips=%d aborted=%s" % (
        len(man["completed_lessons"]), len(CFG["lessons"]), total_clips, man["aborted"]), flush=True)


main()
'''


def estimate_lesson_sec(width, height, frames, steps):
    """按实测 832x480/81/24（采样 ~14.2s/it + float32 VAE 解码 ~395s/幕）估算单课 6 幕双 T4 耗时（秒）。"""
    tok = (max(32, int(width)) / 32.0) * (max(32, int(height)) / 32.0) * ((max(17, int(frames)) - 1) / 4.0 + 1.0)
    scale = tok / 8190.0
    sit = 14.5 * (scale ** 1.63)
    dec_clip = 395.0 * scale
    return max(300.0, (sit * int(steps) + dec_clip) * 3.0 + 80.0)


def build_pack_code(plans, job_id="", width=None, height=None, frames=None, steps=None,
                    style=None, aspect=None, seed=None, session_budget_sec=43200):
    """将多节课打包进同一个 Kaggle GPU kernel（仅排队 1 次、下载/加载权重 1 次、8.3h 安全收尾）。"""
    cfg = __import__("video_engine").config()
    style = str(style or cfg.get("style") or P.DEFAULT_STYLE)
    aspect = str(aspect or cfg.get("aspect") or "16:9")
    w = max(256, (int(width or cfg.get("width") or (480 if aspect == "9:16" else 832)) // 32) * 32)
    h = max(256, (int(height or cfg.get("height") or (832 if aspect == "9:16" else 480)) // 32) * 32)
    fr = max(17, ((int(frames or cfg.get("frames") or 81) - 1) // 4) * 4 + 1)
    st = int(steps or cfg.get("steps") or 24)
    raw_seed = cfg.get("seed", -1) if seed is None else seed
    try:
        raw_seed = int(raw_seed)
    except (TypeError, ValueError):
        raw_seed = -1
    resolved_seed = raw_seed if raw_seed >= 0 else random.randint(1000, 999999)

    packed_lessons = []
    for plan in plans:
        bk = int(plan.get("book") or 0)
        no = int(plan.get("lesson") or 1)
        lkey = str(plan.get("episode_code") or ("B%dL%03d" % (bk or 1, no)))
        scenes = plan["scenes"]
        total = len(scenes)
        tasks = []
        for idx, sc in enumerate(scenes):
            if sc.get("designed") and sc.get("prompt"):
                prompt = P.compose(sc["prompt"], book=bk, style=style, aspect=aspect)
            else:
                prompt = _prompt(sc, world=plan.get("world") or "", style=style, aspect=aspect, index=idx, total=total)
            tasks.append({"i": sc["i"], "slot": sc["i"], "prompt": prompt,
                          "frames": _task_frames(sc, fr)})
        packed_lessons.append({"key": lkey, "book": bk, "lesson": no, "tasks": tasks})

    cfg_out = {
        "job": job_id,
        "strategy": "pack",
        "style": style,
        "aspect": aspect,
        "model": MODELS["parallel"],
        "negative": P.negative_prompt(style),
        "w": w, "h": h, "frames": fr, "fps": int(cfg.get("fps") or 24),
        "steps": st, "guidance": 5.0, "seed": resolved_seed,
        "session_budget_sec": int(session_budget_sec or 43200),
        "est_lesson_sec": round(estimate_lesson_sec(w, h, fr, st), 1),
        "lessons": packed_lessons,
    }
    return (_PACK_TEMPLATE.replace("__CFG__", json.dumps(cfg_out, ensure_ascii=False))
            .replace("__PIP_LIST__", json.dumps(list(PIP))))
