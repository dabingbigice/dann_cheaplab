# -*- coding: utf-8 -*-
"""H3 部署自检：一次检查会话 / 权重 / 服务 / 节点 / 自定义节点 / 补丁。

供 h3_cli.py verify 与工坊「🧠 H3」卡片调用；只读，不修改远端环境。
"""
import json

import jupyter_engine as J

REMOTE_CHECK = """
import json, os, urllib.request
r = {'weights': {}, 'nodes': [], 'custom': False, 'patch': False, 'server': False}
files = ['/root/h3models/diffusion_models/minimax_h3_fl2va_pruned-Q5_0.gguf',
         '/root/h3models/text_encoders/qwen3vl_32b_minimax_h3-Q2_K_M.gguf',
         '/root/h3models/vae/minimax_h3_video_vae_fp16.safetensors',
         '/root/h3models/vae/minimax_h3_audio_vae_fp32.safetensors']
for f in files:
    r['weights'][os.path.basename(f)] = round(os.path.getsize(f) / 1e9, 2) if os.path.exists(f) else 0
r['custom'] = os.path.exists('/root/ComfyUI/custom_nodes/nce_h3_cond/__init__.py')
try:
    r['patch'] = 'nce-h3-patch' in open('/root/ComfyUI/custom_nodes/ComfyUI-GGUF/loader.py', encoding='utf-8').read()
except Exception:
    r['patch'] = False
try:
    d = json.loads(urllib.request.urlopen('http://127.0.0.1:8188/object_info', timeout=30).read())
    r['server'] = True
    need = ['UnetLoaderGGUF', 'CLIPLoaderGGUF', 'VAELoader', 'MiniMaxH3ImageToVideo',
            'MiniMaxH3AddGuide', 'LoadImage', 'MiniMaxH3SigmaShift',
            'EmptyMiniMaxH3LatentAV', 'BasicScheduler', 'KSamplerSelect', 'BasicGuider', 'SamplerCustomAdvanced',
            'RandomNoise', 'VAEDecode', 'VAEDecodeAudio', 'CreateVideo', 'SaveVideo',
            'H3SaveConditioning', 'H3LoadConditioning']
    r['nodes'] = [n for n in need if n not in d]
except Exception as e:
    r['server_err'] = str(e)[:120]
print('VERIFY_JSON:' + json.dumps(r, ensure_ascii=False))
"""


def verify():
    """返回 {ok, session_online, server, nodes(缺失), custom, patch, weights}。"""
    payload = {}
    try:
        res = J.exec_code(REMOTE_CHECK, timeout=90)
        for ln in (res.get("stdout") or "").splitlines():
            if ln.startswith("VERIFY_JSON:"):
                payload = json.loads(ln[12:])
    except Exception as e:  # noqa: BLE001
        payload = {"exec_err": str(e)[:160]}
    st = J.status()
    payload["session_online"] = bool(st.get("online"))
    payload["masked_url"] = st.get("masked_url", "")
    weights = payload.get("weights") or {}
    payload["ok"] = bool(
        payload.get("session_online") and payload.get("server")
        and not payload.get("nodes") and payload.get("custom") and payload.get("patch")
        and all(v > 0.3 for v in weights.values())
    )
    return payload


def report(payload=None):
    """把自检结果渲染成可读文本。"""
    p = payload or verify()
    lines = []
    lines.append("会话：%s  %s" % ("在线" if p.get("session_online") else "离线", p.get("masked_url", "")))
    lines.append("ComfyUI 服务：%s%s" % ("就绪" if p.get("server") else "未就绪",
                                        ("（%s）" % p.get("server_err")) if p.get("server_err") else ""))
    missing = p.get("nodes") or []
    lines.append("H3 节点：%s" % ("齐全" if not missing else "缺失 " + ", ".join(missing)))
    lines.append("自定义节点 nce_h3_cond：%s" % ("已安装" if p.get("custom") else "缺失"))
    lines.append("GGUF 补丁：%s" % ("已应用" if p.get("patch") else "缺失"))
    w = p.get("weights") or {}
    for k, v in w.items():
        lines.append("  %-52s %s" % (k, ("%.2f GB" % v) if v else "缺失"))
    lines.append("结论：%s" % ("通过" if p.get("ok") else "未通过"))
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
