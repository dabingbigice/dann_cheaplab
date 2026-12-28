# -*- coding: utf-8 -*-
"""Kaggle T4×2 上部署 ComfyUI + MiniMax-H3（GGUF 量化）的引导脚本。

由 kaggle-studio/h3_engine.py 上传到 /kaggle/working/h3/h3_boot.py，以脱离 WebSocket
的后台进程启动；日志 /kaggle/working/h3/boot.log，阶段状态 /kaggle/working/h3/boot_status.json。

磁盘策略：/kaggle/working 仅 20GB（只放代码、日志、成片），模型落 /root/h3models（overlay 2.5TB）。
显存策略：T4 15.3GB → 扩散 Q4_K(11.4GB) 与 文本编码器 Q2_K_M(13.1GB) 串行换入，--lowvram。
"""
import json
import os
import shutil
import subprocess
import sys
import time

WORK = "/kaggle/working/h3"
MODELS = "/root/h3models"
COMFY = "/root/ComfyUI"
STATUS = os.path.join(WORK, "boot_status.json")

DIFFUSION = (
    "unsloth/MiniMax-H3-GGUF",
    os.environ.get("H3_UNET") or "minimax_h3_fl2va_pruned-Q5_0.gguf",
    "diffusion_models",
)
TEXT_ENC = (
    "unsloth/MiniMax-H3-GGUF",
    os.environ.get("H3_CLIP") or "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
    "text_encoders",
)
VIDEO_VAE = (
    "Comfy-Org/MiniMax-H3",
    "vae/" + (os.environ.get("H3_VIDEO_VAE") or "minimax_h3_video_vae_fp16.safetensors"),
    "vae",
)
AUDIO_VAE = (
    "Comfy-Org/MiniMax-H3",
    "vae/" + (os.environ.get("H3_AUDIO_VAE") or "minimax_h3_audio_vae_fp32.safetensors"),
    "vae",
)
LORA_REPO = os.environ.get("H3_LORA_REPO") or "Comfy-Org/MiniMax-H3"
LORA_PATH = os.environ.get("H3_LORA_PATH") or ""

_state = {"stage": "init", "pct": 0, "msg": "", "done": False, "error": ""}


def write_status(**kw):
    _state.update(kw)
    _state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(WORK, exist_ok=True)
    tmp = STATUS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_state, f, ensure_ascii=False)
    os.replace(tmp, STATUS)


def run(cmd, timeout=7200):
    print("$ " + (" ".join(cmd) if isinstance(cmd, list) else cmd), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (p.stdout or "") + (p.stderr or "")
    print(out[-3000:], flush=True)
    if p.returncode != 0:
        raise RuntimeError("命令失败(%d): %s\n%s" % (p.returncode, cmd, out[-1500:]))
    return out


def has_internet():
    import urllib.request
    try:
        urllib.request.urlopen("https://huggingface.co", timeout=15).read(200)
        return True
    except Exception as e:  # noqa: BLE001
        print("internet check failed:", e, flush=True)
        return False


def install_comfy():
    write_status(stage="comfy", pct=5, msg="克隆 ComfyUI")
    if not os.path.isdir(os.path.join(COMFY, ".git")):
        run(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", COMFY])
    req = os.path.join(COMFY, "requirements.txt")
    keep = []
    with open(req, encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            name = s.split("=")[0].split(">")[0].split("<")[0].split("[")[0].strip().lower()
            if name in ("torch", "torchvision", "torchaudio"):
                continue
            keep.append(s)
    req2 = os.path.join(COMFY, "requirements-kaggle.txt")
    with open(req2, "w", encoding="utf-8") as f:
        f.write("\n".join(keep) + "\n")
    write_status(stage="comfy", pct=12, msg="安装 ComfyUI 依赖（保留 Kaggle 自带 torch）")
    run([sys.executable, "-m", "pip", "install", "-q", "-r", req2])
    gguf_dir = os.path.join(COMFY, "custom_nodes", "ComfyUI-GGUF")
    write_status(stage="comfy", pct=18, msg="安装 ComfyUI-GGUF")
    if not os.path.isdir(os.path.join(gguf_dir, ".git")):
        run(["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF.git", gguf_dir])
    run([sys.executable, "-m", "pip", "install", "-q", "gguf"])
    patch_gguf()
    install_cond_nodes()


def patch_gguf():
    """unsloth 的 qwen3vl GGUF 没有 general.architecture，需打补丁才能被加载。"""
    p = os.path.join(WORK, "patch_gguf.py")
    if not os.path.exists(p):
        print("patch_gguf.py 缺失，跳过", flush=True)
        return
    out = run([sys.executable, p])
    if "PATCH_OK" not in out and "PATCH_SKIP" not in out:
        print("WARN: GGUF 补丁未生效", flush=True)


def install_cond_nodes():
    """安装 H3 两段式执行用的 conditioning 存/读节点。"""
    src = os.path.join(WORK, "h3_cond_nodes.py")
    dst_dir = os.path.join(COMFY, "custom_nodes", "nce_h3_cond")
    os.makedirs(dst_dir, exist_ok=True)
    if not os.path.exists(src):
        print("h3_cond_nodes.py 缺失，跳过", flush=True)
        return
    shutil.copyfile(src, os.path.join(dst_dir, "__init__.py"))
    print("installed nce_h3_cond", flush=True)


def write_model_paths():
    """用 extra_model_paths.yaml 把模型目录指到 overlay 盘，避免 20GB working 限额。"""
    for sub in ("diffusion_models", "text_encoders", "vae", "loras"):
        os.makedirs(os.path.join(MODELS, sub), exist_ok=True)
    yml = (
        "h3_overlay:\n"
        "  base_path: %s\n"
        "  diffusion_models: diffusion_models\n"
        "  text_encoders: text_encoders\n"
        "  clip: text_encoders\n"
        "  vae: vae\n"
        "  loras: loras\n" % MODELS
    )
    with open(os.path.join(COMFY, "extra_model_paths.yaml"), "w", encoding="utf-8") as f:
        f.write(yml)


def download(repo, path, sub, pct, label):
    target = os.path.join(MODELS, sub, os.path.basename(path))
    if os.path.exists(target) and os.path.getsize(target) > 100 * 1024 * 1024:
        print("skip existing", target, os.path.getsize(target), flush=True)
        write_status(stage="download", pct=pct, msg="已存在 " + label)
        return target
    write_status(stage="download", pct=pct, msg="下载 " + label)
    code = (
        "from huggingface_hub import hf_hub_download\n"
        "import shutil, os\n"
        "p = hf_hub_download(repo_id=%r, filename=%r, local_dir='/root/h3models/_dl')\n"
        "d = %r\n"
        "os.makedirs(d, exist_ok=True)\n"
        "shutil.move(p, os.path.join(d, os.path.basename(p)))\n"
        "print('DOWNLOADED:' + os.path.join(d, os.path.basename(p)))\n"
    ) % (repo, path, os.path.dirname(target))
    run([sys.executable, "-c", code], timeout=10800)
    return target


def start_server(port=8188, gpu=None, log_name="comfy.log", pid_name="comfy.pid"):
    write_status(stage="server", pct=88, msg="启动 ComfyUI 服务 (port=%d%s)" % (int(port), (", gpu=%s" % gpu) if gpu is not None else ""))
    log = os.path.join(WORK, log_name)
    input_dir = os.environ.get("H3_INPUT_DIR") or "/kaggle/working/outputs"
    os.makedirs(input_dir, exist_ok=True)
    port = int(port)
    args = [
        sys.executable, "-u", os.path.join(COMFY, "main.py"),
        "--listen", "127.0.0.1", "--port", str(port),
        "--lowvram", "--reserve-vram", "0.25", "--use-pytorch-cross-attention", "--disable-auto-launch",
        "--input-directory", input_dir,
        "--output-directory", os.path.join(WORK, "out"),
        "--temp-directory", os.path.join(WORK, "tmp_p%d" % port),
    ]
    env = dict(os.environ)
    env["HF_HOME"] = os.path.join(MODELS, "hf")
    env["NCE_H3_NO_VISION"] = "1"   # T4 显存不够，跳过 Qwen3-VL 视觉塔（T2V 不需要）
    if gpu is not None and str(gpu) != "":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(args, cwd=COMFY, stdout=lf, stderr=subprocess.STDOUT,
                             env=env, start_new_session=True)
    with open(os.path.join(WORK, pid_name), "w") as f:
        f.write(str(p.pid))
    import urllib.request
    url = "http://127.0.0.1:%d/system_stats" % port
    for _ in range(180):
        time.sleep(2)
        try:
            with urllib.request.urlopen(url, timeout=4) as r:
                if r.status == 200:
                    if port == 8188:
                        write_status(stage="ready", pct=100, msg="ComfyUI 已就绪", done=True,
                                     pid=p.pid, comfy="http://127.0.0.1:%d" % port)
                    print("COMFY_READY pid=%s port=%d gpu=%s" % (p.pid, port, gpu if gpu is not None else "default"), flush=True)
                    return p.pid
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError("ComfyUI 启动超时(port=%d)，见 %s" % (port, log))


def main():
    os.makedirs(WORK, exist_ok=True)
    write_status(stage="init", pct=1, msg="检查网络")
    if not has_internet():
        raise RuntimeError("Kaggle 会话未开启 Internet，请在 Notebook 设置里打开后重试")
    install_comfy()
    write_model_paths()
    download(*DIFFUSION, pct=30, label="H3 扩散 " + DIFFUSION[1])
    download(*TEXT_ENC, pct=55, label="Qwen3VL 32B 文本编码器 " + TEXT_ENC[1])
    download(*VIDEO_VAE, pct=78, label="视频 VAE " + os.path.basename(VIDEO_VAE[1]))
    download(*AUDIO_VAE, pct=82, label="音频 VAE " + os.path.basename(AUDIO_VAE[1]))
    if LORA_PATH:
        download(LORA_REPO, LORA_PATH, "loras", pct=85, label="Turbo LoRA " + os.path.basename(LORA_PATH))
    start_server(port=8188, gpu=os.environ.get("H3_GPU0") or "0", log_name="comfy.log", pid_name="comfy.pid")


if __name__ == "__main__":
    try:
        if "--server-only" in sys.argv:
            def _arg(flag, default):
                if flag in sys.argv:
                    idx = sys.argv.index(flag)
                    if idx + 1 < len(sys.argv):
                        return sys.argv[idx + 1]
                return default
            start_server(
                port=int(_arg("--port", "8188")),
                gpu=_arg("--gpu", None),
                log_name=_arg("--log", "comfy.log"),
                pid_name=_arg("--pid", "comfy.pid"),
            )
        else:
            main()
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        write_status(stage="error", error=str(e)[:800], msg="引导失败")
        raise
