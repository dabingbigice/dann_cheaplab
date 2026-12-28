# -*- coding: utf-8 -*-
"""修补 ComfyUI-GGUF：允许没有 general.architecture 元数据的文本编码器 GGUF。

unsloth/MiniMax-H3-GGUF 的 qwen3vl_32b 权重是 HF 命名的量化张量，但没写
general.architecture，ComfyUI-GGUF 会直接 raise "incompatible with llama.cpp"。
补丁：arch 缺失时先 detect_arch（按张量名推断），文本编码器再失败则回落到
qwen3vl（H3 的文本编码器就是 Qwen3-VL 主干）。

幂等：已打过补丁先 git checkout 还原，再重新应用。
"""
import os
import subprocess
import sys

GGUF_DIR = "/root/ComfyUI/custom_nodes/ComfyUI-GGUF"
LOADER = os.path.join(GGUF_DIR, "loader.py")
MARK = "# nce-h3-patch"

OLD = '''    if arch_str in [None, "pig", "cow"]:
        if is_text_model:
            raise ValueError(f"This gguf file is incompatible with llama.cpp!\\nConsider using safetensors or a compatible gguf file\\n({path})")
        compat = "sd.cpp" if arch_str is None else arch_str
        # import here to avoid changes to convert.py breaking regular models
        from .tools.convert import detect_arch
        try:
            arch_str = detect_arch(set(val[0] for val in tensors)).arch
        except Exception as e:
            raise ValueError(f"This model is not currently supported - ({e})")'''

NEW = '''    if arch_str in [None, "pig", "cow"]:
        compat = "sd.cpp" if arch_str is None else arch_str
        # nce-h3-patch: 文本编码器 GGUF 缺 arch 时按张量名推断；H3 的 TE 是 Qwen3-VL
        from .tools.convert import detect_arch
        try:
            arch_str = detect_arch(set(val[0] for val in tensors)).arch
        except Exception:
            # 扩散模型同样缺 arch 元数据：给出占位 arch（ComfyUI 靠 state dict 识别模型）
            arch_str = "qwen3vl" if is_text_model else "minimax_h3"
        if is_text_model:
            logging.warning("[nce-h3-patch] text encoder gguf arch -> %r", arch_str)'''


OLD2 = """    else:
        pass
    return sd"""

NEW2 = """    else:
        pass
    # nce-h3-patch: GGUF 里 BF16 卷积权重是 uint8 原始字节（5D conv 被压成 4D），
    # 直接读 reader 的字节重建 (out, in, kt, kh, kw)，否则 load_state_dict size mismatch
    try:
        import gguf as _gguf
        import torch as _torch
        _reader = _gguf.GGUFReader(path)
        for _t in _reader.tensors:
            _k = _t.name
            _v = sd.get(_k)
            if _v is None or getattr(_v, "ndim", 0) != 4:
                continue
            _raw = _torch.from_numpy(_t.data.copy())
            _ne = 1
            for _d in _v.shape:
                _ne *= int(_d)
            if _raw.dtype != _torch.uint8 or _raw.numel() != 2 * _ne:
                continue
            _w = _raw.view(_torch.bfloat16).reshape((_v.shape[0] // 3, 3) + tuple(_v.shape[1:]))
            sd[_k] = _w
            logging.warning("[nce-h3-patch] rebuilt conv weight %s -> %s", _k, tuple(_w.shape))
    except Exception as _e:
        logging.warning("[nce-h3-patch] conv weight rebuild skipped: %s", _e)
    # nce-h3-patch: token embedding 是 BF16 大张量，forward 时反量化会瞬时多占 ~2.9GB，
    # 提前在加载阶段转成 fp16，避免 T4 上 OOM
    for _k in ("model.embed_tokens.weight", "model.lm_head.weight"):
        _v = sd.get(_k)
        if _v is not None and hasattr(_v, "tensor_type"):
            try:
                import torch as _torch
                sd[_k] = dequantize_tensor(_v, dtype=_torch.float16)
                logging.warning("[nce-h3-patch] pre-dequantized %s -> %s", _k, tuple(sd[_k].shape))
            except Exception as _e:
                logging.warning("[nce-h3-patch] pre-dequant %s failed: %s", _k, _e)
    if __import__("os").environ.get("NCE_H3_NO_VISION") == "1":
        _keep = "visual.deepstack_merger_list.0.norm.weight"
        _vis = [k for k in sd if k.startswith("visual.") and k != _keep]
        for _k in _vis:
            del sd[_k]
        logging.warning("[nce-h3-patch] vision disabled, dropped %d visual tensors", len(_vis))
    return sd"""


QV = "/root/ComfyUI/comfy/text_encoders/qwen3vl.py"
QV_OLD = "        self.visual = Qwen3VLVisionModel(vision_config, device=device, dtype=dtype, ops=operations)"
QV_NEW = """        # nce-h3-patch: T2V 不需要视觉塔，T4 显存紧张时用环境变量跳过
        if __import__("os").environ.get("NCE_H3_NO_VISION") == "1":
            self.visual = None
        else:
            self.visual = Qwen3VLVisionModel(vision_config, device=device, dtype=dtype, ops=operations)"""


def patch_no_vision():
    src = open(QV, encoding="utf-8").read()
    if "nce-h3-patch: T2V" in src:
        print("QV_SKIP: already patched")
        return
    if QV_OLD not in src:
        print("QV_FAIL: anchor not found")
        return
    open(QV, "w", encoding="utf-8").write(src.replace(QV_OLD, QV_NEW, 1))
    print("QV_OK")


def main():
    if os.path.isdir(os.path.join(GGUF_DIR, ".git")):
        subprocess.run(["git", "-C", GGUF_DIR, "checkout", "--", "loader.py"],
                       capture_output=True, text=True)
    src = open(LOADER, encoding="utf-8").read()
    if MARK in src:
        print("PATCH_SKIP: already patched")
        patch_no_vision()
        return 0
    if OLD2 in src:
        src = src.replace(OLD2, NEW2, 1)
    if OLD not in src:
        print("PATCH_FAIL: anchor not found (ComfyUI-GGUF 版本变化，需人工确认)")
        return 1
    open(LOADER, "w", encoding="utf-8").write(src.replace(OLD, NEW, 1))
    print("PATCH_OK")
    patch_no_vision()
    return 0


if __name__ == "__main__":
    sys.exit(main())
