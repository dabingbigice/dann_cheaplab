# -*- coding: utf-8 -*-
"""生成 DANN CheapLab 云端训练 Notebook 源码（在 Kaggle GPU 上运行）。

云端流程：
  1. 解包随 Notebook 下发的项目代码（训练脚本 + nets/ + utils/）
  2. 解压挂载的 Kaggle 数据集 tar 到 /kaggle/working/data
  3. 按训练配置改写原训练脚本的配置项（epochs / batch / lr / 数据路径 / save_dir ...）
  4. 兼容垫片（functorch.einops -> einops.rearrange）后启动训练子进程
  5. 逐行写 /kaggle/working/dann_cheaplab/logs/cloud_train.log，并在每个 epoch 写
     /kaggle/working/train_progress.json，供本机实时拉取进度与日志
"""
import base64
import io
import json
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # dann_cheaplab 项目根目录

CODE_FILES = [
    "train_dann_vis_target_cheap_two_domain.py",
]
CODE_DIRS = ["nets", "utils"]

DEFAULT_CFG = {
    "job_id": "",
    "dataset_slug": "dann-cheaplab-data",
    "data_tar_name": "dann_data.tar",
    "source_dir": "VOCdevkit_1-2仁",
    "target_dir": "banli",
    "epochs": 300,
    "batch_size": 4,
    "lr": 5e-4,
    "save_period": 1,
    "eval_period": 10,
    "num_workers": 2,
    "visual_num": 8,
    "lambda_domain": 0.5,
    # ---- 目标域自训练 / 目标域评估（v2 改进）----
    "use_target_pl": True,
    "pl_start_epoch": 2,
    "pl_weight": 1.0,
    "pl_thresh_bg": 0.95,
    "pl_thresh_fg": 0.80,
    "pl_fg_weight": 3.0,
    "target_val_dir": "",      # 挂载的 banli-val25 数据集（/kaggle/input/banli-val25）
    "target_val_tta": True,
    "bn_recal_steps": 50,      # 评估前 BN 重校准用的源域 batch 数（0=关闭）
    "alpha_ramp_epochs": 300,  # GRL alpha 斜坡总 epoch 数（短训不要压到 epochs）
    "resume_b64": "",
    "code_b64": "",
    "use_kaggle_datasets": False,
    "source_mount_dir": "",
    "target_mount_dir": "",
}


def build_code_bundle(project_root=None):
    """把训练所需源码打成 zip 并返回 base64 字符串。"""
    root = project_root or ROOT
    buf = io.BytesIO()
    n = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in CODE_FILES:
            p = os.path.join(root, rel)
            if os.path.isfile(p):
                z.write(p, rel)
                n += 1
        for d in CODE_DIRS:
            base = os.path.join(root, d)
            if not os.path.isdir(base):
                continue
            for fn in sorted(os.listdir(base)):
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(base, fn)
                if os.path.isfile(p):
                    z.write(p, d + "/" + fn)
                    n += 1
    if n == 0:
        raise RuntimeError("没有找到可打包的训练源码（%s）" % root)
    return base64.b64encode(buf.getvalue()).decode("ascii"), n


_TEMPLATE = r'''# ===== DANN CheapLab 云端训练（kaggle-studio 训练控制台生成，job=__JOB_ID__）=====
import base64, glob, importlib.util, io, json, os, re, shutil, subprocess, sys, tarfile, time, zipfile

CFG = json.loads(__CFG_LITERAL__)
WORK = "/kaggle/working"
PROJ = os.path.join(WORK, "dann_cheaplab")
LOGS = os.path.join(PROJ, "logs")
os.makedirs(os.path.join(LOGS, "pth"), exist_ok=True)  # 训练脚本 torch.save 到 save_dir/pth，但自己不会建这个目录
PROGRESS = os.path.join(WORK, "train_progress.json")
os.makedirs(PROJ, exist_ok=True)
T0 = time.time()

def _write_progress(**kw):
    kw.setdefault("job_id", CFG["job_id"])
    kw.setdefault("updated_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    kw.setdefault("elapsed_sec", int(time.time() - T0))
    try:
        with open(PROGRESS + ".tmp", "w", encoding="utf-8") as f:
            json.dump(kw, f, ensure_ascii=False)
        os.replace(PROGRESS + ".tmp", PROGRESS)
    except Exception as exc:
        print("[progress] 写入失败:", exc, flush=True)

_write_progress(stage="bootstrap", status="running", epoch=0, total_epochs=CFG["epochs"])
print("[bootstrap] job=%s 开始准备云端训练环境" % CFG["job_id"], flush=True)
try:
    _gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                          capture_output=True, text=True, timeout=20)
    print("[bootstrap] GPU:", (_gpu.stdout or "").strip().replace("\n", " | ") or "未知", flush=True)
except Exception as exc:
    print("[bootstrap] nvidia-smi 不可用:", exc, flush=True)

# ---------- 1) 解包项目代码 ----------
with zipfile.ZipFile(io.BytesIO(base64.b64decode(CFG["code_b64"]))) as z:
    z.extractall(PROJ)
print("[bootstrap] 项目代码已解包:", sorted(os.listdir(PROJ)), flush=True)

# ---------- 2) 准备数据集（挂载已有 Kaggle 数据集 或 合并/解压上传的 tar）----------
DATA_DIR = os.path.join(WORK, "data")
def _resolve_mount(hint):
    # 兼容两种 Kaggle 挂载布局：/kaggle/input/<slug> 与 /kaggle/input/datasets/<owner>/<slug>
    if os.path.isdir(os.path.join(hint, "VOC2007")):
        return hint
    slug = hint.rstrip("/").split("/")[-1]
    base = "/kaggle/input"
    for dp, dns, _fns in os.walk(base):
        depth = dp[len(base):].count(os.sep)
        if os.path.basename(dp) == slug and os.path.isdir(os.path.join(dp, "VOC2007")):
            return dp
        if depth >= 3:
            dns[:] = []
    return hint

if CFG.get("use_kaggle_datasets"):
    src_dir = _resolve_mount(CFG["source_mount_dir"])
    tgt_dir = _resolve_mount(CFG["target_mount_dir"])
    print("[bootstrap] 使用已挂载 Kaggle 数据集: 源域=%s | 目标域=%s" % (src_dir, tgt_dir), flush=True)
else:
    DS_ROOT = "/kaggle/input/" + CFG["dataset_slug"]
    src_dir = os.path.join(DATA_DIR, CFG["source_dir"])
    tgt_dir = os.path.join(DATA_DIR, CFG["target_dir"])
    if not (os.path.isdir(src_dir) and os.path.isdir(tgt_dir)):
        _write_progress(stage="extract_data", status="running", epoch=0, total_epochs=CFG["epochs"])
        tar_path = os.path.join(DS_ROOT, CFG["data_tar_name"])
        parts = sorted(glob.glob(os.path.join(DS_ROOT, CFG["data_tar_name"] + ".part*")))
        if parts:
            merged = os.path.join(WORK, CFG["data_tar_name"])
            total = sum(os.path.getsize(p) for p in parts)
            if not (os.path.exists(merged) and os.path.getsize(merged) == total):
                print("[bootstrap] 合并数据集分片 %d 个 -> %s (%.2f GB)" % (len(parts), merged, total / 1e9), flush=True)
                with open(merged, "wb") as out:
                    for p in parts:
                        with open(p, "rb") as f:
                            shutil.copyfileobj(f, out, 16 * 1024 * 1024)
            tar_path = merged
        elif not os.path.exists(tar_path):
            for dp, _dns, fns in os.walk(DS_ROOT):
                if CFG["data_tar_name"] in fns:
                    tar_path = os.path.join(dp, CFG["data_tar_name"])
                    break
        if not os.path.exists(tar_path):
            raise FileNotFoundError("找不到数据集压缩包 %s（挂载目录 %s，/kaggle/input 内容: %s）" % (
                CFG["data_tar_name"], DS_ROOT,
                os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else []))
        os.makedirs(DATA_DIR, exist_ok=True)
        print("[bootstrap] 解压数据集:", tar_path, "->", DATA_DIR, flush=True)
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(DATA_DIR)
        try:
            if parts and os.path.exists(tar_path):
                os.remove(tar_path)  # 合并包用完即删，释放 /kaggle/working 空间
        except OSError:
            pass
# 目标域带标注验证集（可选）：单独挂载的 banli-val25 数据集（VOC2007/JPEGImages + SegmentationClass + train_labeled.txt）
tval_dir = ""
if CFG.get("target_val_dir"):
    tval_dir = _resolve_mount(CFG["target_val_dir"])
    print("[bootstrap] 目标域带标注验证集:", tval_dir, flush=True)
print("[bootstrap] 源域:", src_dir, "| 目标域:", tgt_dir, flush=True)
if not (os.path.isdir(src_dir) and os.path.isdir(tgt_dir)):
    raise FileNotFoundError("数据集目录不完整: %s / %s（/kaggle/input 内容: %s）" % (
        src_dir, tgt_dir, os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else []))

# ---------- 3) 依赖检查 ----------
for mod, pkg in (("pywt", "PyWavelets"), ("einops", "einops"), ("tensorboard", "tensorboard")):
    if importlib.util.find_spec(mod) is None:
        print("[deps] pip install", pkg, flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

# ---------- 4) 恢复权重（断点续训）----------
resume_path = ""
if CFG.get("resume_b64"):
    resume_path = os.path.join(WORK, "resume_weights.pth")
    with open(resume_path, "wb") as f:
        f.write(base64.b64decode(CFG["resume_b64"]))
    print("[resume] 已写入续训权重:", resume_path, flush=True)

# ---------- 5) 改写原训练脚本配置 ----------
src_path = os.path.join(PROJ, "train_dann_vis_target_cheap_two_domain.py")
src = open(src_path, encoding="utf-8").read()

def _patch(text, pattern, replacement, label):
    new, n = re.subn(pattern, lambda m: m.group(1) + replacement, text, count=1, flags=re.M)
    print("[patch] %-24s %s" % (label, "ok" if n == 1 else "WARN 未匹配"), flush=True)
    return new

PATCHES = [
    (r"^(\s*)source_VOCdevkit_path\s*=\s*'[^']*'", "source_VOCdevkit_path = " + repr(src_dir), "source_VOCdevkit_path"),
    (r"^(\s*)target_VOCdevkit_path\s*=\s*'[^']*'", "target_VOCdevkit_path = " + repr(tgt_dir), "target_VOCdevkit_path"),
    (r"^(\s*)UnFreeze_Epoch\s*=\s*\d+", "UnFreeze_Epoch = %d" % CFG["epochs"], "UnFreeze_Epoch"),
    (r"^(\s*)Freeze_batch_size\s*=\s*\d+", "Freeze_batch_size = %d" % CFG["batch_size"], "Freeze_batch_size"),
    (r"^(\s*)Unfreeze_batch_size\s*=\s*\d+", "Unfreeze_batch_size = %d" % CFG["batch_size"], "Unfreeze_batch_size"),
    (r"^(\s*)Init_lr\s*=\s*[0-9.eE+-]+", "Init_lr = %r" % CFG["lr"], "Init_lr"),
    (r"^(\s*)save_period\s*=\s*\d+", "save_period = %d" % CFG["save_period"], "save_period"),
    (r"^(\s*)eval_period\s*=\s*\d+", "eval_period = %d" % CFG["eval_period"], "eval_period"),
    (r"^(\s*)num_workers\s*=\s*\d+", "num_workers = %d" % CFG["num_workers"], "num_workers"),
    (r"^(\s*)lambda_domain\s*=\s*[0-9.eE+-]+", "lambda_domain = %r" % CFG["lambda_domain"], "lambda_domain"),
    (r"^(\s*)model_path\s*=\s*['\"][^'\"]*['\"]", "model_path = " + repr(resume_path), "model_path"),
    (r"^(\s*)save_dir\s*=\s*'[^']*'", "save_dir = " + repr(LOGS), "save_dir"),
    (r"^(\s*)use_target_pl\s*=\s*(True|False)", "use_target_pl = %r" % bool(CFG["use_target_pl"]), "use_target_pl"),
    (r"^(\s*)pl_start_epoch\s*=\s*\d+", "pl_start_epoch = %d" % int(CFG["pl_start_epoch"]), "pl_start_epoch"),
    (r"^(\s*)pl_weight\s*=\s*[0-9.eE+-]+", "pl_weight = %r" % float(CFG["pl_weight"]), "pl_weight"),
    (r"^(\s*)pl_thresh_bg\s*=\s*[0-9.eE+-]+", "pl_thresh_bg = %r" % float(CFG["pl_thresh_bg"]), "pl_thresh_bg"),
    (r"^(\s*)pl_thresh_fg\s*=\s*[0-9.eE+-]+", "pl_thresh_fg = %r" % float(CFG["pl_thresh_fg"]), "pl_thresh_fg"),
    (r"^(\s*)pl_fg_weight\s*=\s*[0-9.eE+-]+", "pl_fg_weight = %r" % float(CFG["pl_fg_weight"]), "pl_fg_weight"),
    (r"^(\s*)target_val_dir\s*=\s*'[^']*'", "target_val_dir = " + repr(tval_dir), "target_val_dir"),
    (r"^(\s*)target_val_tta\s*=\s*(True|False)", "target_val_tta = %r" % bool(CFG["target_val_tta"]), "target_val_tta"),
    (r"^(\s*)bn_recal_steps\s*=\s*\d+", "bn_recal_steps = %d" % int(CFG["bn_recal_steps"]), "bn_recal_steps"),
    (r"^(\s*)alpha_ramp_epochs\s*=\s*\d+", "alpha_ramp_epochs = %d" % int(CFG["alpha_ramp_epochs"]), "alpha_ramp_epochs"),
]
for _pat, _rep, _label in PATCHES:
    src = _patch(src, _pat, _rep, _label)
# 多卡(DataParallel)下，单张图/尾批推理会缺输入（replica 1 报 forward() missing 'x'）：
# 验证与可视化的前向统一走未包装的 model（权重与 model_train 共享）。
for _old, _new, _lbl in (
    ("visualize_results(\n                    model_train,", "visualize_results(\n                    model,", "visualize->model"),
    ("outputs = model_train(imgs, mode='val')", "outputs = model(imgs, mode='val')", "val_infer->model"),
):
    _cnt = src.count(_old)
    src = src.replace(_old, _new)
    print("[patch] %-24s %s (x%d)" % (_lbl, "ok" if _cnt else "WARN 未匹配", _cnt), flush=True)
src = re.sub(r"(\n\s*)40,(\s*#\s*每个epoch可视化)", lambda m: m.group(1) + str(CFG["visual_num"]) + "," + m.group(2), src)
open(os.path.join(PROJ, "train_cloud.py"), "w", encoding="utf-8").write(src)
print("[patch] epochs=%d batch=%d lr=%s save_period=%d eval_period=%d visual=%d lambda=%s" % (
    CFG["epochs"], CFG["batch_size"], CFG["lr"], CFG["save_period"], CFG["eval_period"],
    CFG["visual_num"], CFG["lambda_domain"]), flush=True)
print("[patch] target_pl=%s start=%s w=%s thr_fg=%s thr_bg=%s fg_w=%s | target_val=%s tta=%s" % (
    CFG["use_target_pl"], CFG["pl_start_epoch"], CFG["pl_weight"], CFG["pl_thresh_fg"], CFG["pl_thresh_bg"],
    CFG["pl_fg_weight"], tval_dir or "(未挂载)", CFG["target_val_tta"]), flush=True)
print("[patch] bn_recal_steps=%d alpha_ramp_epochs=%d" % (CFG["bn_recal_steps"], CFG["alpha_ramp_epochs"]), flush=True)

# ---------- 6) 兼容垫片：functorch.einops -> einops.rearrange ----------
RUNNER = r"""
import runpy, sys, types
try:
    import einops
except Exception:
    einops = None
if "functorch" not in sys.modules:
    try:
        import functorch  # noqa: F401
    except Exception:
        _pkg = types.ModuleType("functorch"); _pkg.__path__ = []
        sys.modules["functorch"] = _pkg
try:
    from functorch.einops import rearrange  # noqa: F401
except Exception:
    if einops is None:
        raise
    _sub = types.ModuleType("functorch.einops")
    _sub.rearrange = einops.rearrange
    sys.modules["functorch.einops"] = _sub
    sys.modules["functorch"].einops = _sub
sys.argv = ["train_cloud.py"]
runpy.run_path("train_cloud.py", run_name="__main__")
"""
runner_path = os.path.join(PROJ, "_cloud_run.py")
open(runner_path, "w", encoding="utf-8").write(RUNNER)

# ---------- 7) 启动训练并实时落日志 / 进度 ----------
log_path = os.path.join(LOGS, "cloud_train.log")
os.makedirs(LOGS, exist_ok=True)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
env["MPLBACKEND"] = "Agg"
print("[train] 启动训练进程（日志: %s）" % log_path, flush=True)
proc = subprocess.Popen([sys.executable, "-u", runner_path], cwd=PROJ, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
epoch_re = re.compile(r"^Epoch:\s*(\d+)\s*/\s*(\d+)")
loss_re = re.compile(r"Total Loss:\s*([0-9.eE+-]+)\s*\|\|\s*Val Loss:\s*([0-9.eE+-]+)")
cur = {"epoch": 0, "loss": None, "val_loss": None}
with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        lf.write(line + "\n")
        lf.flush()
        print(line, flush=True)
        m = epoch_re.match(line.strip())
        if m:
            cur["epoch"] = int(m.group(1))
            _write_progress(stage="train", status="running", epoch=cur["epoch"],
                            total_epochs=int(m.group(2)), loss=cur["loss"], val_loss=cur["val_loss"])
            continue
        m2 = loss_re.search(line)
        if m2:
            cur["loss"] = float(m2.group(1))
            cur["val_loss"] = float(m2.group(2))
            _write_progress(stage="train", status="running", epoch=cur["epoch"],
                            total_epochs=CFG["epochs"], loss=cur["loss"], val_loss=cur["val_loss"])
rc = proc.wait()
_write_progress(stage="done" if rc == 0 else "failed", status="complete" if rc == 0 else "error",
                epoch=cur["epoch"], total_epochs=CFG["epochs"], loss=cur["loss"],
                val_loss=cur["val_loss"], returncode=rc)
print("[train] 训练进程结束 rc=%s status=%s" % (rc, "complete" if rc == 0 else "error"), flush=True)
if rc != 0:
    raise SystemExit(rc)
'''


def build(cfg):
    """把配置 dict 渲染成 Kaggle Notebook 源码字符串。"""
    c = dict(DEFAULT_CFG)
    c.update({k: v for k, v in (cfg or {}).items() if v is not None})
    if not c.get("code_b64"):
        c["code_b64"], _n = build_code_bundle()
    cfg_literal = repr(json.dumps(c, ensure_ascii=True))
    return _TEMPLATE.replace("__CFG_LITERAL__", cfg_literal).replace("__JOB_ID__", str(c.get("job_id") or ""))
