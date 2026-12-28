# -*- coding: utf-8 -*-
"""生成 Kaggle 无头版 MiniMax-H3 + ComfyUI + FLUX.2-klein-4B 最高画质短剧 Notebook。

特点：
1. 无需网页登录或手动粘贴 Jupyter Proxy URL，直接走 Kaggle REST API 推送运行。
2. 复用 remote/ 下的真实单源脚本（h3_boot.py / h3_run.py / patch_gguf.py / h3_cond_nodes.py），零重复维护。
3. 最高画质组合（适配 Kaggle 2×T4 15.3GB + 31.3GB RAM）：
   - Stage 1：FLUX.2-klein-4B（fp16 双卡）先生成角色定妆参考图 + 每镜多参考锁脸关键帧 -> 自动释放 16GB 缓存
   - Stage 2：部署 ComfyUI + ComfyUI-GGUF + nce-h3-patch + nce_h3_cond，下载：
       * minimax_h3_fl2va_pruned-Q5_0.gguf (13.92GB)
       * qwen3vl_32b_minimax_h3-Q2_K_M.gguf (13.10GB)
       * minimax_h3_video_vae_fp16.safetensors (5.21GB，无量化损耗)
       * minimax_h3_audio_vae_fp32.safetensors (0.61GB)
   - Stage 3：两段式运行（encode 存 conditioning -> /free -> sample + MiniMaxH3AddGuide 首帧锚定 + 20 步官方非 Turbo 采样）
     原生输出带中文口型/对白/立体声音效的 scene_00X.mp4 到 /kaggle/working/outputs/。
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
REMOTE = os.path.join(HERE, "remote")
FLUX_MODEL = "black-forest-labs/FLUX.2-klein-4B"


def _frames_h3(sec, fps=24):
    """MiniMax-H3 帧数网格：17k + 5（24fps）。"""
    n = max(22, min(124, int(round(float(sec or 3.04) * fps))))
    rem = (n - 5) % 17
    if rem:
        n = n + (17 - rem)
    return min(124, n)


def _read_remote(name):
    with open(os.path.join(REMOTE, name), encoding="utf-8") as f:
        return f.read()


_H3_HEADLESS_TEMPLATE = r'''
# -*- coding: utf-8 -*-
"""Headless Kaggle 2xT4: FLUX.2-klein-4B Keyframes -> ComfyUI + MiniMax-H3 Q5_0 fp16-VAE (20 steps, native AV)."""
import json, os, shutil, subprocess, sys, threading, time

CFG = __CFG__
OUT = "/kaggle/working/outputs"
H3_WORK = "/kaggle/working/h3"
for _d in (OUT, H3_WORK, os.path.join(H3_WORK, "jobs"), os.path.join(H3_WORK, "out"), os.path.join(H3_WORK, "tmp")):
    os.makedirs(_d, exist_ok=True)

SCRIPTS = __SCRIPTS__
for _name, _src in SCRIPTS.items():
    with open(os.path.join(H3_WORK, _name), "w", encoding="utf-8") as _f:
        _f.write(_src)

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

# 若为断点续跑，先恢复前序账号已锁脸的 char_*.png / kf_*.png，确保跨账号人脸 100% 一致
if CFG.get("seed_kf_b64"):
    import base64 as _b64, io as _io
    for _bn, _raw in (CFG.get("seed_kf_b64") or {}).items():
        try:
            _dst = os.path.join(OUT, os.path.basename(_bn))
            _data = _b64.b64decode(_raw)
            try:
                from PIL import Image as _Im
                _Im.open(_io.BytesIO(_data)).convert("RGB").save(_dst, "PNG")
            except Exception:
                with open(_dst, "wb") as _f:
                    _f.write(_data)
        except Exception as _e:
            print("[kg] WARN restore kf %s: %s" % (_bn, str(_e)[:120]), flush=True)
    print("[kg] restored %d carried keyframes/portraits" % len(CFG.get("seed_kf_b64") or {}), flush=True)

def _pump(proc, prefix=""):
    for ln in proc.stdout:
        ln = ln.rstrip()
        if ln:
            print((prefix + ln) if prefix else ln, flush=True)

def _run_py(script_path, args=None, env=None, prefix=""):
    cmd = [sys.executable, "-u", script_path] + list(args or [])
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    t = threading.Thread(target=_pump, args=(p, prefix))
    t.start()
    p.wait()
    t.join()
    return p.returncode

# ---------------- Stage 1: FLUX.2-klein-4B 锁脸关键帧 ----------------
_need_flux = bool(CFG.get("use_flux_kf", True)) and any(
    not os.path.isfile(os.path.join(OUT, "kf_%03d.png" % int(t["i"]))) for t in (CFG.get("tasks") or [])
)
if _need_flux:
    print("[kg] installing deps (flux) ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                    "diffusers>=0.37", "transformers", "accelerate", "safetensors", "sentencepiece", "protobuf", "huggingface_hub"],
                   check=False)
    FLUX_STAGE = r"""# -*- coding: utf-8 -*-
import gc, json, os, shutil, sys, time, traceback
import torch
from PIL import Image
from diffusers import Flux2KleinPipeline

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
out_dir = cfg["out"]
w, h = int(cfg["w"]), int(cfg["h"])
steps = int(cfg.get("kf_steps") or 8)
seed_base = int(cfg["seed"])
ngpu = max(1, torch.cuda.device_count())

print("[kg] flux loading %s (fp16, ngpu=%d) ..." % (cfg["flux_model"], ngpu), flush=True)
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

def _gen(prompt, width, height, seed, refs=None):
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

char_imgs = {}
is_manhua = str(cfg.get("style") or "").strip().lower() == "guofeng_manhua"
for c in (cfg.get("characters") or []):
    ci = int(c.get("idx", 0))
    t0 = time.time()
    app = str(c.get("appearance_en") or "a poised Chinese adult").strip()
    if is_manhua:
        cp_text = (
            "High-detail 2D Chinese donghua manhua character reference portrait illustration, refined painterly digital art "
            "with crisp delicate ink lineart and luminous cel-shading, NOT photorealistic, NOT a photograph, "
            "head and shoulders facing front-three-quarter toward camera, clean soft even lighting illuminating face clearly, "
            "softly blurred atmospheric donghua backdrop, expressive detailed anime eyes, %s, no text, no speech bubble, no watermark." % app
        )
    else:
        cp_text = (
            "Photorealistic studio character portrait photograph, head and shoulders facing front-three-quarter toward camera, "
            "clean soft even studio lighting illuminating face clearly, neutral softly blurred backdrop, "
            "natural neutral skin tones, sharp eyes, realistic skin texture, %s, no text, no watermark." % app
        )
    try:
        _cpath = os.path.join(out_dir, "char_%02d.png" % ci)
        if os.path.isfile(_cpath):
            im = Image.open(_cpath).convert("RGB")
            ref_im = im.copy()
            ref_im.thumbnail((512, 512), Image.LANCZOS)
            char_imgs[ci] = ref_im
            print("[kg] char %d/%d reused from checkpoint" % (ci + 1, len(cfg.get("characters") or [])), flush=True)
            continue
        im = _gen(cp_text, 512, 768, seed_base + 7919 * (ci + 1))
        im.save(os.path.join(out_dir, "char_%02d.png" % ci))
        ref_im = im.copy()
        ref_im.thumbnail((512, 512), Image.LANCZOS)
        char_imgs[ci] = ref_im
        print("[kg] char %d/%d done %.1fs" % (ci + 1, len(cfg.get("characters") or []), time.time() - t0), flush=True)
    except Exception as _e:
        print("[kg] WARN char %d failed: %s" % (ci, str(_e)[:200]), flush=True)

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
        _kpath = os.path.join(out_dir, "kf_%03d.png" % ti)
        if os.path.isfile(_kpath):
            manifest["keyframes"].append({"i": ti, "file": "kf_%03d.png" % ti, "ref_chars": ref_ids, "reused": True})
            print("[kg] kf %d/%d reused from checkpoint" % (idx + 1, len(tasks)), flush=True)
            continue
        if refs:
            pre = ("Keep the exact same person, face, age, hair, and outfit as reference image 1. "
                   if len(refs) == 1 else
                   "Keep the exact same faces, ages, hair, and outfits as reference image 1 and reference image 2. ")
            try:
                im = _gen(pre + kp, w, h, seed_base + 131 * (ti + 1), refs=refs)
                used_ref = True
            except Exception as _re:
                print("[kg] WARN kf %d ref fallback: %s" % (ti, str(_re)[:160]), flush=True)
                im = _gen(kp, w, h, seed_base + 131 * (ti + 1), refs=None)
        else:
            im = _gen(kp, w, h, seed_base + 131 * (ti + 1), refs=None)
        im.save(os.path.join(out_dir, "kf_%03d.png" % ti))
        manifest["keyframes"].append({"i": ti, "file": "kf_%03d.png" % ti, "ref_chars": ref_ids if used_ref else []})
        print("[kg] kf %d/%d done %.1fs (ref=%s size=%dx%d)" % (idx + 1, len(tasks), time.time() - t0, ref_ids if used_ref else "none", w, h), flush=True)
    except Exception:
        print("[kg] FAIL kf %d: %s" % (ti, traceback.format_exc()[-400:]), flush=True)

with open(os.path.join(out_dir, "kf_manifest.json"), "w", encoding="utf-8") as _f:
    json.dump(manifest, _f, ensure_ascii=False, indent=2)

del pipe
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

for _root in (os.path.expanduser("~/.cache/huggingface/hub"), "/root/.cache/huggingface/hub"):
    _d = os.path.join(_root, "models--" + cfg["flux_model"].replace("/", "--"))
    if os.path.isdir(_d):
        shutil.rmtree(_d, ignore_errors=True)
        print("[kg] cache freed %s" % _d, flush=True)
print("[kg] flux stage done (keyframes=%d/%d)" % (len(manifest["keyframes"]), len(tasks)), flush=True)
"""
    fx_script = os.path.join(H3_WORK, "flux_stage.py")
    fx_cfg = os.path.join(H3_WORK, "flux_cfg.json")
    with open(fx_script, "w", encoding="utf-8") as _f:
        _f.write(FLUX_STAGE)
    cfg_fx = dict(CFG, out=OUT)
    with open(fx_cfg, "w", encoding="utf-8") as _f:
        json.dump(cfg_fx, _f, ensure_ascii=False)
    rc_fx = _run_py(fx_script, [fx_cfg])
    print("[kg] flux_stage exit code %d" % rc_fx, flush=True)

# ---------------- Stage 2: 部署 ComfyUI + MiniMax-H3 Q5_0 + fp16 VAE ----------------
env_h3 = dict(os.environ)
env_h3["H3_UNET"] = CFG["unet"]
env_h3["H3_CLIP"] = CFG["clip"]
env_h3["H3_VIDEO_VAE"] = CFG["video_vae"]
env_h3["H3_AUDIO_VAE"] = CFG["audio_vae"]
if CFG.get("lora_path"):
    env_h3["H3_LORA_REPO"] = CFG.get("lora_repo") or "Comfy-Org/MiniMax-H3"
    env_h3["H3_LORA_PATH"] = CFG["lora_path"]
env_h3["H3_INPUT_DIR"] = OUT
env_h3["H3_MAX_RUNTIME_SEC"] = str(int(CFG.get("max_runtime_sec") or 0))
if CFG.get("mail_cfg_b64"):
    env_h3["H3_MAIL_CFG_B64"] = str(CFG["mail_cfg_b64"])
env_h3["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

print("[kg] h3 boot start: preset=%s unet=%s clip=%s vvae=%s steps=%d turbo=%s dual_gpu=%s res=%dx%d" % (
    CFG.get("strategy", "minimax_h3_comfy"), CFG["unet"], CFG["clip"], CFG["video_vae"],
    CFG["steps"], bool(CFG.get("turbo")), bool(CFG.get("dual_gpu", True)), CFG["w"], CFG["h"]), flush=True)
rc_boot = _run_py(os.path.join(H3_WORK, "h3_boot.py"), env=env_h3, prefix="[kg] h3boot: ")
if rc_boot != 0:
    raise SystemExit("h3_boot failed rc=%d" % rc_boot)

# ---------------- Stage 3: 两段式执行 H3 (encode -> /free -> 双卡并行 sample + AddGuide) ----------------
items = []
for t in CFG["tasks"]:
    ti = int(t["i"])
    kf_name = "kf_%03d.png" % ti
    has_kf = os.path.isfile(os.path.join(OUT, kf_name))
    items.append({
        "i": ti,
        "id": "s%02d" % ti,
        "prompt": t["prompt"],
        "width": int(CFG["w"]),
        "height": int(CFG["h"]),
        "length": int(t["frames"]),
        "steps": int(CFG["steps"]),
        "fps": int(CFG.get("fps") or 24),
        "seed": int(CFG["seed"]) + ti * 131,
        "turbo": bool(CFG.get("turbo")),
        "lora": CFG.get("lora") or "",
        "lora_strength": float(CFG.get("lora_strength") or 1.0),
        "sampler": CFG.get("sampler") or "res_multistep",
        "scheduler": CFG.get("scheduler") or "simple",
        "unet": CFG["unet"],
        "clip": CFG["clip"],
        "video_vae": CFG["video_vae"],
        "audio_vae": CFG["audio_vae"],
        "first_frame": kf_name if has_kf else "",
        "speech": str(t.get("speech") or ""),
    })

spec = {
    "batch": CFG["job"] or "h3_headless",
    "title": str(CFG.get("title") or ""),
    "preset_label": str(CFG.get("preset_label") or ""),
    "total_shots": int(CFG.get("total_shots") or len(items)),
    "items": items,
    "prefix": "h3/" + (CFG["job"] or "run"),
    "out_dir": os.path.join(H3_WORK, "out"),
    "copy_scenes_dir": OUT,
    "dual_gpu": bool(CFG.get("dual_gpu", True)),
}
spec_path = os.path.join(H3_WORK, "jobs", "headless.spec.json")
with open(spec_path, "w", encoding="utf-8") as _f:
    json.dump(spec, _f, ensure_ascii=False, indent=2)

print("[kg] h3 run start: %d shots" % len(items), flush=True)
rc_run = _run_py(os.path.join(H3_WORK, "h3_run.py"), [spec_path], env=env_h3, prefix="[kg] h3run: ")
print("[kg] h3 run exit code %d" % rc_run, flush=True)

# 拷贝 status json 到 outputs 便于本机排查
st_src = os.path.join(H3_WORK, "jobs", "%s.status.json" % spec["batch"])
if os.path.exists(st_src):
    shutil.copyfile(st_src, os.path.join(OUT, "h3_status.json"))

# 优雅结束 ComfyUI 子进程（含双卡 GPU1 实例）以免阻塞超分与 kernel 收尾
for _pf in ("comfy.pid", "comfy_g1.pid"):
    try:
        import signal
        _p = os.path.join(H3_WORK, _pf)
        if os.path.isfile(_p):
            pid = int(open(_p).read().strip() or 0)
            if pid > 0:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
    except Exception:
        pass

# ---------------- Stage 4: ByteDance SeedVR2-7B-Sharp (480p -> 1080p) ----------------
if CFG.get("upscale_1080p", True) and os.path.isfile(os.path.join(H3_WORK, "h3_sr.py")):
    import time as _t_sr
    _t_sr.sleep(3)
    env_sr = dict(env_h3)
    env_sr["H3_SR_ASPECT"] = str(CFG.get("aspect") or "9:16")
    env_sr["H3_SR_DUAL_GPU"] = "1" if CFG.get("dual_gpu", True) else "0"
    env_sr["H3_SR_TITLE"] = str(CFG.get("title") or "")
    env_sr["H3_SR_MAIL_SHOTS"] = "1" if CFG.get("mail_sr_shots", False) else "0"
    print("[kg] h3 sr start: ByteDance SeedVR2-7B-Sharp 480p->1080p", flush=True)
    rc_sr = _run_py(os.path.join(H3_WORK, "h3_sr.py"), [OUT], env=env_sr, prefix="[kg] h3sr: ")
    print("[kg] h3 sr exit code %d" % rc_sr, flush=True)

clips_ok = len([f for f in os.listdir(OUT) if f.startswith("scene_") and f.endswith(".mp4")])
kfs_ok = len([f for f in os.listdir(OUT) if f.startswith("kf_") and f.endswith(".png")])
print("[kg] ALL DONE clips=%d expected=%d keyframes=%d" % (clips_ok, len(items), kfs_ok), flush=True)
'''


H3_PRESETS = {
    "minimax_h3_comfy": {
        "label": "MiniMax-H3 · 最高画质（Q5_0 · 20步）",
        "unet": "minimax_h3_fl2va_pruned-Q5_0.gguf",
        "clip": "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
        "video_vae": "minimax_h3_video_vae_fp16.safetensors",
        "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
        "steps": 20,
        "turbo": False,
        "lora": "",
        "lora_repo": "",
        "lora_path": "",
        "lora_strength": 1.0,
        "sampler": "res_multistep",
        "scheduler": "simple",
        "dual_gpu": True,
    },
    "minimax_h3_medium": {
        "label": "MiniMax-H3 · 中等均衡（Q4_K · 8步Turbo）",
        "unet": "minimax_h3_fl2va_pruned-Q4_K.gguf",
        "clip": "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
        "video_vae": "minimax_h3_video_vae_fp16.safetensors",
        "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
        "steps": 8,
        "turbo": True,
        "lora": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "lora_repo": "Comfy-Org/MiniMax-H3",
        "lora_path": "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        "lora_strength": 1.0,
        "sampler": "res_multistep",
        "scheduler": "simple",
        "dual_gpu": True,
    },
}
H3_STRATEGIES = tuple(H3_PRESETS.keys())


def build_h3_code(plan, job_id="", width=None, height=None, frames=None, steps=None,
                  style=None, aspect=None, seed=None, unet=None, video_vae=None,
                  use_flux_kf=True, skip_shots=None, max_runtime_sec=0, seed_kf_b64=None,
                  strategy="minimax_h3_comfy", dual_gpu=None, turbo=None, lora=None,
                  lora_repo=None, lora_path=None, lora_strength=None, sampler=None, scheduler=None,
                  mail_cfg=None, upscale_1080p=True):
    """生成无头 MiniMax-H3 + ComfyUI + FLUX.2-klein-4B Kaggle notebook 源码（支持最高/中等两档 + 双卡并行采样）。"""
    strat = strategy if strategy in H3_PRESETS else "minimax_h3_comfy"
    preset = H3_PRESETS[strat]
    aspect = "9:16" if str(aspect or plan.get("aspect") or "9:16").strip() == "9:16" else "16:9"
    # 默认 0.4MP 原生比例（对齐 32）：480x864 (9:16) / 864x480 (16:9)
    w = int(width or (480 if aspect == "9:16" else 864))
    h = int(height or (864 if aspect == "9:16" else 480))
    if (aspect == "9:16" and w > h) or (aspect == "16:9" and h > w):
        w, h = h, w
    w = max(256, (w // 32) * 32)
    h = max(256, (h // 32) * 32)
    st = int(steps) if (steps is not None and int(steps) > 0) else int(preset["steps"])
    raw_seed = -1 if seed is None else int(seed)
    resolved_seed = raw_seed if raw_seed >= 0 else random.randint(1000, 999999)

    skip_set = {int(x) for x in (skip_shots or [])}
    scenes = plan.get("scenes") or []
    tasks = []
    for idx, sc in enumerate(scenes):
        si = int(sc.get("i", idx))
        if si in skip_set:
            continue
        dur = float(sc.get("dur") or 3.04)
        fr = int(frames) if frames else _frames_h3(dur)
        if fr % 17 != 5:
            fr = _frames_h3(fr / 24.0)
        kf_p = str(sc.get("keyframe_prompt") or sc.get("prompt") or "").strip()
        tasks.append({
            "i": si,
            "prompt": str(sc.get("prompt") or "").strip(),
            "kf_prompt": kf_p,
            "character_indices": list(sc.get("character_indices") or [])[:2],
            "frames": fr,
            "speech": str((sc.get("speech") or [""])[0] or "").strip(),
        })

    mail_cfg_b64 = ""
    if isinstance(mail_cfg, dict) and mail_cfg.get("user") and mail_cfg.get("auth_code"):
        import base64 as _b64  # noqa: PLC0415
        slim_mail = {
            "host": str(mail_cfg.get("host") or "smtp.qq.com"),
            "port": int(mail_cfg.get("port") or 465),
            "user": str(mail_cfg["user"]),
            "auth_code": str(mail_cfg["auth_code"]),
            "to": str(mail_cfg.get("to") or mail_cfg["user"]),
        }
        mail_cfg_b64 = _b64.b64encode(json.dumps(slim_mail, ensure_ascii=False).encode("utf-8")).decode("ascii")

    eff_turbo = bool(preset["turbo"] if turbo is None else turbo)
    cfg_out = {
        "job": job_id,
        "title": str(plan.get("titleCn") or plan.get("title") or plan.get("titleEn") or ""),
        "preset_label": preset["label"],
        "total_shots": len(scenes),
        "strategy": strat,
        "style": str(style or plan.get("style") or "cn_drama"),
        "aspect": aspect,
        "flux_model": FLUX_MODEL,
        "use_flux_kf": bool(use_flux_kf),
        "unet": unet or preset["unet"],
        "clip": preset["clip"],
        "video_vae": video_vae or preset["video_vae"],
        "audio_vae": preset["audio_vae"],
        "turbo": eff_turbo,
        "lora": (lora if lora is not None else preset["lora"]) if eff_turbo else "",
        "lora_repo": (lora_repo if lora_repo is not None else preset["lora_repo"]) if eff_turbo else "",
        "lora_path": (lora_path if lora_path is not None else preset["lora_path"]) if eff_turbo else "",
        "lora_strength": float(preset["lora_strength"] if lora_strength is None else lora_strength),
        "sampler": sampler or preset["sampler"],
        "scheduler": scheduler or preset["scheduler"],
        "dual_gpu": bool(preset["dual_gpu"] if dual_gpu is None else dual_gpu),
        "upscale_1080p": bool(upscale_1080p),
        "w": w, "h": h, "fps": 24, "kf_steps": 8, "steps": st,
        "seed": resolved_seed,
        "max_runtime_sec": int(max_runtime_sec or 0),
        "seed_kf_b64": dict(seed_kf_b64 or {}),
        "mail_cfg_b64": mail_cfg_b64,
        "characters": list(plan.get("characters") or [])[:4],
        "tasks": tasks,
    }
    scripts = {
        "h3_boot.py": _read_remote("h3_boot.py"),
        "h3_run.py": _read_remote("h3_run.py"),
        "h3_sr.py": _read_remote("h3_sr.py"),
        "patch_gguf.py": _read_remote("patch_gguf.py"),
        "h3_cond_nodes.py": _read_remote("h3_cond_nodes.py"),
    }
    return (_H3_HEADLESS_TEMPLATE
            .replace("__CFG__", repr(cfg_out))
            .replace("__SCRIPTS__", repr(scripts)))
