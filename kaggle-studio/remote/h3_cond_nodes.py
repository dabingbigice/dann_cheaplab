# -*- coding: utf-8 -*-
"""NCE 视频工坊的 H3 辅助节点：把 conditioning 存盘/读盘，实现「先编码、后采样」两段式执行。

背景：MiniMax-H3 的文本编码器是 Qwen3-VL-32B（Q2 GGUF 约 12.5GB），
Kaggle 单卡 T4 只有 15GB，无法与扩散模型/VAE 同时驻留。
两段式执行让每个阶段只占一份大模型显存。
"""
import os

import torch


class H3SaveConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "path": ("STRING", {"default": "/kaggle/working/h3/cond.pt"}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "nce/h3"
    TITLE = "H3 Save Conditioning"

    def save(self, conditioning, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # conditioning: [(tensor, dict), ...]，全部为 CPU tensor，可直接 torch.save
        payload = [(t.detach().cpu(), {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                                      for k, v in d.items()}) for t, d in conditioning]
        torch.save(payload, path)
        print("[nce] saved conditioning -> %s (%d entries)" % (path, len(payload)), flush=True)
        return {}


class H3LoadConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"path": ("STRING", {"default": "/kaggle/working/h3/cond.pt"})}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"
    CATEGORY = "nce/h3"
    TITLE = "H3 Load Conditioning"

    def load(self, path):
        try:
            return (torch.load(path, map_location="cpu", weights_only=False),)
        except TypeError:
            return (torch.load(path, map_location="cpu"),)


NODE_CLASS_MAPPINGS = {
    "H3SaveConditioning": H3SaveConditioning,
    "H3LoadConditioning": H3LoadConditioning,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3SaveConditioning": "H3 Save Conditioning",
    "H3LoadConditioning": "H3 Load Conditioning",
}
