# -*- coding: utf-8 -*-
"""通用 AI 短剧提示词编译器与爆款规则引擎（多引擎：Wan2.2 / Kandinsky 6 / MiniMax-H3）。

设计依据（参考开源短剧项目与各模型官方指南）：
1. manju-laoli-skill（漫剧老李 AIGC 短剧工业化 Skill）：
   - 锁系统：画风锁 / 资产锁（角色外貌锚点全片一致）/ 场景锁 / 道具锁
   - 七段式结构：[画幅风格] + [场景资产] + [核心人物] + [站位声明] + [时间轴分镜] + [音效/对白] + [强制禁止项]
   - 黄金 3 秒钩子：首镜 ≤3.0s，直接切入冲突/动作/反常识结果，禁止慢铺垫建立镜头
   - 机检门禁（P0 QC）：零中文泄露 / 标签成对 / 单镜单一运镜 / 台词时长匹配 / 角色描述一致
2. chatfire-AI/huobao-drama & Forget-C/Jellyfish：
   - 资产化引用：每镜引用 `character_ids` / `scene_id` / `prop_ids`，由编译器自动注入锁定描述
3. 官方模型语法：
   - Wan2.2:      [Subject & Locked Appearance] + [Scene] + [Action] + [Single Camera Move] + [Lighting/Style Tail]（无中文/无引号/精简高遵从）
   - Kandinsky 6: 画面描述 + `<S>台词<E>`（仅原生对白开启时）+ `Audio: ...` + `No dialogue/watermark/text/logos.`
   - MiniMax-H3:  单段多模态 + 单个具名运镜(幅度/速度) + `(S1) says in a <tone> voice, <d>[Chinese|English] 台词</d>` + `Audio: ...`

可选 LLM 扩写：环境变量 `VIDEO_LLM_API_KEY`（或 `OPENAI_API_KEY`）+ `VIDEO_LLM_BASE_URL`（默认 OpenAI 兼容）
未配置或失败时自动回退至离线确定性编排，零外网硬依赖。
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

import prompt_lib as P

# ------------------------------------------------------------------ 标准枚举元数据

ENGINES = [
    {"id": "wan22", "name": "Wan2.2（Kaggle 双 T4）", "native_audio": False,
     "desc": "纯动态画面 + 本地 edge-tts 多角色配音 + BGM + 字幕，支持 REST API 与 Jupyter 直连"},
    {"id": "kandinsky6", "name": "Kandinsky 6.0（原生音画 · 双 T4）", "native_audio": True,
     "desc": "原生同步音画（<S>..<E> 对白 + Audio 音效），三级断点续跑"},
    {"id": "minimax_h3", "name": "MiniMax-H3（ComfyUI · 双 T4）", "native_audio": True,
     "desc": "两段式编码+采样 GGUF，原生 <d> 对白口型与运镜速度幅度控制"},
]

GENRES = [
    {"id": "urban_ceo", "name": "都市豪门 / 反转", "default_style": "cn_drama", "default_bgm": "tension",
     "hook_pattern": "冲突前置：合同/股权/身份当众翻转，首镜 1.5s 特写切动作 + 震惊反打"},
    {"id": "revenge", "name": "复仇逆袭 / 打脸", "default_style": "short_drama", "default_bgm": "revenge",
     "hook_pattern": "屈辱或反击瞬间切入，快推+手持微晃+重低音鼓点"},
    {"id": "suspense", "name": "悬疑反转 / 推理", "default_style": "cinema_drama", "default_bgm": "noir",
     "hook_pattern": "关键证物/异常画面ECU特写+环境音骤停，留好奇心缺口"},
    {"id": "romance", "name": "甜虐情感 / 重逢", "default_style": "cinema_drama", "default_bgm": "warm",
     "hook_pattern": "雨夜/门缝/眼神交汇特写，慢推配温冷对比轮廓光"},
    {"id": "costume", "name": "古风权谋 / 虐恋", "default_style": "cinema", "default_bgm": "epic",
     "hook_pattern": "烛火/匕首/圣旨大特写，冷暖对比体积光+低机位"},
]

SHOT_TYPES = [
    {"id": "hook", "name": "HOOK 黄金钩子", "en": "Extreme close-up opening hook already in motion", "default_dur": 2.8},
    {"id": "closeup", "name": "CU 情绪特写", "en": "Tight emotional close-up", "default_dur": 3.0},
    {"id": "reaction", "name": "REACTION 震惊反打", "en": "Reactive close-up catching a sudden micro-expression shift", "default_dur": 2.6},
    {"id": "ots", "name": "OTS 过肩对峙", "en": "Tense over-the-shoulder shot", "default_dur": 3.4},
    {"id": "two", "name": "TWO 双人构图", "en": "Medium two-shot", "default_dur": 3.8},
    {"id": "insert", "name": "INSERT 道具插入", "en": "Macro insert close-up on the key prop", "default_dur": 2.2},
    {"id": "establish", "name": "EST 环境交代", "en": "Atmospheric establishing wide shot", "default_dur": 3.2},
    {"id": "payoff", "name": "PAYOFF 悬念收尾", "en": "Lingering dramatic pull-back payoff shot", "default_dur": 4.2},
]

# 单镜只选一个具名运镜（MiniMax-H3 与 Wan2.2 最佳实践）
CAMERA_MOVES = [
    {"id": "push_in", "name": "推进 (Push In)", "wan": "the camera pushes in", "h3": "The camera pushes in"},
    {"id": "pull_out", "name": "拉远 (Pull Out)", "wan": "the camera pulls back", "h3": "The camera pulls out"},
    {"id": "whip_pan", "name": "甩镜 (Whip Pan)", "wan": "the camera whips right sharply", "h3": "The camera pans right"},
    {"id": "pan_left", "name": "左摇 (Pan Left)", "wan": "the camera pans smoothly left", "h3": "The camera pans left"},
    {"id": "pan_right", "name": "右摇 (Pan Right)", "wan": "the camera pans smoothly right", "h3": "The camera pans right"},
    {"id": "track", "name": "跟拍 (Tracking)", "wan": "a tracking camera glides alongside", "h3": "The camera tracks forward"},
    {"id": "arc", "name": "环绕 (Arc)", "wan": "the camera arcs subtly around the subject", "h3": "The camera arcs around the subject"},
    {"id": "tilt_up", "name": "上摇 (Tilt Up)", "wan": "the camera tilts up steadily", "h3": "The camera tilts up"},
    {"id": "handheld", "name": "手持微晃 (Shake)", "wan": "subtle handheld camera movement adds immediacy", "h3": "The camera shakes slightly"},
    {"id": "static", "name": "固定机位 (Static)", "wan": "a single unmoving static camera holds locked framing", "h3": "The camera remains static"},
]

CAMERA_SPEEDS = {"slow": "slow", "medium": "steady", "fast": "fast"}
CAMERA_AMPS = {"small": "small", "medium": "moderate", "large": "large"}

TRANSITIONS = [
    {"id": "", "name": "硬切（短剧默认）"},
    {"id": "fade", "name": "叠化淡入淡出"},
    {"id": "fadeblack", "name": "过黑转场"},
    {"id": "fadewhite", "name": "闪白转场"},
    {"id": "dissolve", "name": "柔化叠化"},
    {"id": "wipeleft", "name": "左划转场"},
    {"id": "slideleft", "name": "推入转场"},
]

BGM_MOODS = [
    {"id": "none", "name": "无 BGM"},
    {"id": "tension", "name": "都市紧绷悬疑"},
    {"id": "revenge", "name": "暗黑复仇低频"},
    {"id": "noir", "name": "冷峻推理氛围"},
    {"id": "warm", "name": "情感钢琴/暖弦"},
    {"id": "epic", "name": "大气权谋史诗"},
]

HOOK_FORMULAS = [
    {"id": "conflict_action", "name": "强动作冲突开场", "desc": "0.5s 内甩合同/泼酒/抢包/拦路，直接给情绪爆点"},
    {"id": "status_flip", "name": "身份反差开场", "desc": "表面卑微角色瞬间亮出关键筹码（黑卡/股权书/印章）"},
    {"id": "secret_prop", "name": "悬疑证物开场", "desc": "DNA 报告/旧照片/录音笔 ECU 大特写 + 环境音骤停"},
    {"id": "betrayal_line", "name": "背叛/摊牌台词钩子", "desc": "10 字内极短反问/宣言切近景微表情，制造好奇心缺口"},
]

_SHOT_MAP = {s["id"]: s for s in SHOT_TYPES}
_CAM_MAP = {c["id"]: c for c in CAMERA_MOVES}


def _clean_en(text):
    s = " ".join(str(text or "").split())
    s = s.replace('"', "").replace("“", "").replace("”", "")
    return s.strip(" ,;.")


def _to_en_text(cn_or_en, fallback=""):
    raw = str(cn_or_en or "").strip()
    if not raw:
        return fallback
    if not P.has_cjk(raw):
        return _clean_en(raw)
    conv = P.cn_to_en(raw, limit=20)
    return _clean_en(conv.get("en") or "") or fallback


def _frames_for(engine, dur_sec, fps=24):
    dur = max(1.5, min(12.0, float(dur_sec or 3.5)))
    if engine == "minimax_h3":
        # H3 时间网格 17k+5 @24fps
        n = max(22, min(124, int(round(dur * fps))))
        rem = (n - 5) % 17
        if rem:
            n = n + (17 - rem)
        return min(124, n)
    if engine == "kandinsky6":
        return max(37, min(121, int(round(dur * fps))))
    # Wan2.2 时间网格 4k+1 @24fps
    n = max(33, min(121, int(round(dur * fps))))
    return ((n - 1) // 4) * 4 + 1


def load_prompt_tuning():
    """读取每集自动质检回写的提示词调优参数（失败则返回默认值，避免影响离线单测）。"""
    tp = os.environ.get("VIDEO_STUDIO_TUNING_FILE") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "state", "prompt_tuning.json"
    )
    default = {
        "exposure_lift": False,
        "exposure_level": 0,
        "anti_crop": True,
        "calm_camera": True,
        "anti_color_cast": False,
        "extra_negative": [],
        "reasons": [],
    }
    try:
        if os.path.exists(tp):
            with open(tp, encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict):
                default.update(d)
    except (OSError, ValueError):
        pass
    return default


def _soften_dark_words(text, level=1):
    """根据质检曝光反馈，将易诱导死黑剪影的弱光词替换为可读电影光影描述。"""
    s = str(text or "")
    if not s:
        return s
    replacements = [
        (r"\bdim\b", "softly lit"),
        (r"\bdark shadows?\b", "soft sculpted shadows"),
        (r"\bdeep corridor shadow\b", "warm corridor bounce light"),
        (r"\bdeep shadows?\b", "gentle shadows"),
        (r"\bpitch[- ]?black\b", "rich evening"),
        (r"\bunderexposed\b", "balanced exposure"),
        (r"\bhigh[- ]contrast\b", "balanced cinematic contrast"),
        (r"\bshadowed intense eyes\b", "well-lit intense eyes"),
        (r"\bdark moody\b", "atmospheric softly lit"),
        (r"\bflickering\b", "steady"),
    ]
    if level >= 2:
        replacements += [
            (r"\bmoody\b", "clearly lit atmospheric"),
            (r"\bat midnight\b", "at night under bright warm practical lights"),
        ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip(" ,;.")


def _short_title(text, max_len=24):
    """按标点边界干净截取短剧标题，避免出现「在订婚宴甩」式半截词。"""
    s = str(text or "").strip()
    if len(s) <= max_len:
        return s
    for sep in ("，", "。", "；", "：", "、", " "):
        cut = s.rfind(sep, 4, max_len + 1)
        if cut >= 6:
            return s[:cut].rstrip("，。；：、 ")
    return s[:max_len].rstrip("，。；：、 ")


def _camera_phrase(shot, engine="wan22", tuning=None):
    tuning = tuning or {}
    cam_id = str(shot.get("camera_move") or "push_in").strip().lower()
    shot_type = str(shot.get("shot_type") or "").strip().lower()
    spd_raw = str(shot.get("camera_speed") or "medium").lower()
    # 官方 Wan2.2 最佳实践：对白近景或启用 calm_camera 时避免 whip_pan / fast 导致切头与糊帧
    if tuning.get("calm_camera", True) and shot_type in ("closeup", "reaction", "ots", "two", "payoff"):
        if cam_id in ("whip_pan", "handheld"):
            cam_id = "push_in" if shot_type in ("closeup", "reaction") else "static"
        if spd_raw == "fast":
            spd_raw = "slow" if shot_type in ("closeup", "payoff") else "medium"
    cam = _CAM_MAP.get(cam_id) or _CAM_MAP["push_in"]
    spd = CAMERA_SPEEDS.get(spd_raw, "slow")
    amp = CAMERA_AMPS.get(str(shot.get("camera_amp") or "small").lower(), "small")
    if cam_id == "static":
        return cam["h3"] + "." if engine == "minimax_h3" else cam["wan"]
    if engine == "minimax_h3":
        return "%s with %s amplitude at %s speed." % (cam["h3"], amp, spd)
    if cam_id == "handheld":
        return "gentle steady handheld camera breathing"
    move = cam["wan"]
    if "smoothly" in move:
        return "%s at %s pace" % (move, spd)
    return "%s smoothly at %s pace" % (move, spd)


def _detect_lang(text):
    return "Chinese" if P.has_cjk(text) else "English"


def _voice_tone_en(char):
    role = str((char or {}).get("role") or "").lower()
    gender = str((char or {}).get("gender") or "").lower()
    if any(k in role for k in ("ceo", "总裁", "boss", "反派", "villain")):
        return "calm, commanding"
    if any(k in role for k in ("detective", "侦探", "律师")):
        return "measured, sharp"
    if gender in ("male", "m", "男"):
        return "low, restrained"
    return "clear, emotionally taut"


def compile_shot(shot, project=None, assets=None):
    """把单镜 + 项目风格锁 + 资产锁编译为 3 个引擎的七段式原生提示词。

    返回 dict:
      {
        "segments": {style, scene, characters, blocking, action, audio, forbidden},
        "wan22": "...",
        "kandinsky6": "...",
        "minimax_h3": "...",
        "frames_by_engine": {"wan22": n, "kandinsky6": n, "minimax_h3": n},
        "cn_coverage": float,
        "cn_unknown": list,
      }
    """
    project = project or {}
    assets = assets or {}
    style_id = project.get("style") or P.DEFAULT_STYLE
    aspect = "9:16" if str(project.get("aspect") or "9:16").strip() == "9:16" else "16:9"
    preset = P.get_style(style_id)
    tail = preset["tail_9x16"] if aspect == "9:16" else preset["tail_16x9"]

    chars_by_id = {c["id"]: c for c in (assets.get("characters") or []) if c.get("id")}
    scenes_by_id = {s["id"]: s for s in (assets.get("scenes") or []) if s.get("id")}
    props_by_id = {p["id"]: p for p in (assets.get("props") or []) if p.get("id")}

    # 读取每集自动质检反馈（若前集偏暗/偏绿/切脸，自动收紧光影与构图策略）
    tuning = load_prompt_tuning()
    exp_lvl = int(tuning.get("exposure_level") or (1 if tuning.get("exposure_lift") else 0))

    # 1. 画幅风格锁（官方 Wan2.2 要求把前 3~4 个核心视觉/光影/景别标签放在句首）
    shot_meta = _SHOT_MAP.get(str(shot.get("shot_type") or "two").lower()) or _SHOT_MAP["two"]
    shot_prefix = preset["hook_prefix"].rstrip(" ,") if shot_meta["id"] == "hook" else shot_meta["en"]

    # 2. 场景资产锁（始终保证有明确的面部补光，拒绝纯黑剪影）
    scene_obj = scenes_by_id.get(shot.get("scene_id") or "")
    if scene_obj:
        scene_loc = _to_en_text(scene_obj.get("location_en") or scene_obj.get("name"), "a modern urban interior")
        scene_light = _to_en_text(scene_obj.get("lighting_en") or "soft key light illuminating faces with warm amber rim light")
        scene_mood = _to_en_text(scene_obj.get("mood_en") or "")
    else:
        scene_loc = "modern Chinese urban interior"
        scene_light = "soft flattering key light illuminating faces clearly with warm amber rim light"
        scene_mood = ""
    if exp_lvl > 0:
        scene_loc = _soften_dark_words(scene_loc, level=exp_lvl)
        scene_light = _soften_dark_words(scene_light, level=exp_lvl)
        scene_mood = _soften_dark_words(scene_mood, level=exp_lvl)
        key_boost = (
            "bright soft practical key light clearly illuminating faces and natural skin tones, balanced exposure"
            if exp_lvl >= 2 else
            "soft key light clearly illuminating faces, balanced readable shadows"
        )
        scene_light = key_boost + (", " + scene_light if scene_light else "")
    if tuning.get("anti_color_cast"):
        scene_light = "neutral white balance, natural warm skin tones, " + scene_light
    scene_seg = ", ".join(x for x in (scene_loc, scene_light, scene_mood) if x)

    # 3. 核心人物资产锁（跨镜头复用同一外貌串，杜绝换脸/换衣漂移）
    char_objs = [chars_by_id[cid] for cid in (shot.get("character_ids") or []) if cid in chars_by_id]
    char_descs = []
    for c in char_objs:
        app = _to_en_text(c.get("appearance_en") or c.get("name"), "a sharply dressed young adult")
        if exp_lvl > 0:
            app = _soften_dark_words(app, level=exp_lvl)
        char_descs.append(app)
    char_seg = "; ".join(char_descs[:3]) if char_descs else ""

    # 道具锁
    prop_objs = [props_by_id[pid] for pid in (shot.get("prop_ids") or []) if pid in props_by_id]
    prop_descs = [_to_en_text(p.get("desc_en") or p.get("name")) for p in prop_objs]
    prop_descs = [x for x in prop_descs if x]
    prop_seg = ("key prop: " + ", ".join(prop_descs[:2])) if prop_descs else ""

    # 4. 说话人与站位锁（防止对白镜切头/背对镜头/黑边空屏）
    dialogue = str(shot.get("dialogue") or "").strip().replace("<", "").replace(">", "")
    speaker_id = str(shot.get("speaker_id") or "").strip()
    speaker_idx = 1
    speaker_obj = chars_by_id.get(speaker_id)
    if speaker_id:
        for idx_c, c in enumerate(char_objs, 1):
            if c["id"] == speaker_id:
                speaker_idx = idx_c
                break

    blocking_raw = str(shot.get("blocking_en") or "").strip()
    if blocking_raw:
        blocking_seg = _to_en_text(blocking_raw)
    elif dialogue and shot_meta["id"] in ("closeup", "reaction", "payoff"):
        blocking_seg = "centered speaker facing three-quarter toward camera, full head with headroom"
    elif len(char_objs) >= 2 and shot_meta["id"] in ("two", "ots"):
        blocking_seg = (
            "over-the-shoulder view, facing character clearly lit and centered"
            if shot_meta["id"] == "ots" else
            "medium two-shot, both characters clearly lit facing each other with headroom"
        )
    elif char_objs or tuning.get("anti_crop", True):
        blocking_seg = "centered framing, full head and shoulders inside frame, clear headroom"
    else:
        blocking_seg = ""

    # 5. 动作与时间轴分镜（优先手写英文 action_en，否则离线词表翻译 action_cn）
    action_en_raw = str(shot.get("action_en") or "").strip()
    action_cn_raw = str(shot.get("action_cn") or "").strip()
    cn_cov, cn_unk = 1.0, []
    if action_en_raw and not P.has_cjk(action_en_raw):
        action_seg = _clean_en(P._strip_quotes(action_en_raw))
    elif action_cn_raw:
        conv = P.cn_to_en(action_cn_raw, limit=20)
        cn_cov, cn_unk = conv["coverage"], conv["unknown"]
        action_seg = _clean_en(conv["en"])
    elif action_en_raw:
        conv = P.cn_to_en(action_en_raw, limit=20)
        cn_cov, cn_unk = conv["coverage"], conv["unknown"]
        action_seg = _clean_en(conv["en"])
    else:
        action_seg = ""
    if exp_lvl > 0 and action_seg:
        action_seg = _soften_dark_words(action_seg, level=exp_lvl)

    # 6. 音效 & 对白
    sfx_raw = str(shot.get("sfx") or "").strip()
    sfx_en = _to_en_text(sfx_raw, "subtle room ambience, restrained dramatic tension underscore")

    # 7. 强制禁止项
    forbidden = (
        "no text, no subtitles, no watermark, no logos, no extra limbs, no deformed hands, "
        "no cropped face, no pitch black silhouette"
    )

    # ---------------- 组装 Wan2.2（官方语序：[光影/景别] -> [主体] -> [动作] -> [站位/道具] -> [场景] -> [单运镜与节奏]）
    # 控制精炼词数（约 90~140 词，避免重复堆叠稀释注意力）
    lead_light = (
        "Bright soft key light, balanced exposure, clear faces"
        if exp_lvl >= 2 else
        ("Well-lit soft key light, balanced exposure" if exp_lvl == 1 else "Soft practical key light, clear facial exposure")
    )
    if tuning.get("anti_color_cast"):
        lead_light += ", natural skin tones"
    wan_parts = [lead_light, shot_prefix]
    if char_seg:
        wan_parts.append(char_seg)
    if blocking_seg:
        wan_parts.append(blocking_seg)
    if action_seg:
        wan_parts.append(action_seg)
    if prop_seg:
        wan_parts.append(prop_seg)
    if scene_loc:
        wan_parts.append(scene_loc)
    wan_parts.append(_camera_phrase(shot, "wan22", tuning=tuning))
    wan_body = ". ".join(p.strip(" .") for p in wan_parts if p and p.strip(" ."))
    wan22 = (wan_body + ". " + tail) if wan_body else ""
    # 去重句末重复的 headroom / face phrases 不会改变语义，再做一次中文兜底清除
    if P.has_cjk(wan22):
        wan22 = re.sub(r"[\u4e00-\u9fff]+", "", wan22).replace("  ", " ").strip()

    # ---------------- 组装 Kandinsky 6.0（画面 + 可选 <S>..<E> + Audio: + 否定项）
    k_parts = [lead_light, shot_prefix]
    if char_seg:
        k_parts.append(char_seg)
    if blocking_seg:
        k_parts.append(blocking_seg)
    if action_seg:
        k_parts.append(action_seg)
    if prop_seg:
        k_parts.append(prop_seg)
    if scene_loc:
        k_parts.append(scene_loc)
    k_parts.append(_camera_phrase(shot, "wan22", tuning=tuning))
    k_visual = ". ".join(p.strip(" .") for p in k_parts if p and p.strip(" ."))
    if dialogue:
        k_audio_block = "says <S>%s<E>. Audio: clear spoken line, %s." % (dialogue, sfx_en)
    else:
        k_audio_block = "Audio: %s. No dialogue, text, subtitles, or logos." % sfx_en
    kandinsky6 = "%s. %s %s" % (k_visual, k_audio_block, tail)

    # ---------------- 组装 MiniMax-H3（单段多模态 + 具名运镜幅度速度 + (S1) <d>[lang]...</d>）
    is_manhua = (preset["id"] == "guofeng_manhua")
    h3_parts = []
    if is_manhua:
        h3_parts.append("High-detail 2D Chinese donghua manhua animation, refined painterly digital art with crisp ink lineart and luminous cel-shading, NOT live-action, NOT photorealistic.")
    h3_parts.extend([lead_light + ".", shot_prefix + "."])
    if char_seg:
        h3_parts.append(char_seg + ".")
    if blocking_seg:
        h3_parts.append(blocking_seg.capitalize() + ".")
    if action_seg:
        h3_parts.append(action_seg.capitalize() + ".")
    if prop_seg:
        h3_parts.append(prop_seg.capitalize() + ".")
    if scene_seg:
        h3_parts.append(scene_seg.capitalize() + ".")
    if dialogue:
        lang = _detect_lang(dialogue)
        tone = _voice_tone_en(speaker_obj)
        h3_parts.append("(S%d) says in a %s voice, <d>[%s] %s</d>" % (speaker_idx, tone, lang, dialogue))
    h3_parts.append(_camera_phrase(shot, "minimax_h3", tuning=tuning))
    h3_parts.append("Audio: %s%s." % ("spoken line, " if dialogue else "", sfx_en))
    h3_parts.append(tail)
    if is_manhua:
        h3_parts.append("Clean borderless animated donghua frame strictly with NO subtitles, NO captions, NO speech bubbles, NO comic panel borders, NO burned-in Chinese or English text, and NO overlays on screen.")
    else:
        h3_parts.append("Clean borderless cinematic image strictly with NO subtitles, NO captions, NO burned-in Chinese or English text, and NO overlays on screen.")
    minimax_h3 = " ".join(p.strip() for p in h3_parts if p and p.strip())

    # ---------------- 组装 FLUX.2-klein 关键帧提示词（静帧锁脸：亮光、锐利、构图完整，不写动态废话）
    if is_manhua:
        kf_parts = [
            "High-detail 2D Chinese donghua manhua animated keyframe illustration, refined painterly digital art with crisp delicate ink lineart and luminous cel-shading, NOT photorealistic, NOT live-action photo",
            "bright luminous anime key light clearly illuminating faces, vivid clean colors, balanced exposure",
            shot_prefix,
        ]
    else:
        kf_parts = [
            "Photorealistic modern Chinese live-action TV drama film still",
            "bright soft practical key light clearly illuminating faces, natural neutral skin tones, balanced exposure",
            shot_prefix,
        ]
    if char_seg:
        kf_parts.append(char_seg)
    if blocking_seg:
        kf_parts.append(blocking_seg)
    if action_seg:
        kf_parts.append(action_seg)
    if prop_seg:
        kf_parts.append(prop_seg)
    if scene_loc:
        kf_parts.append(scene_loc)
    if is_manhua:
        kf_parts.append("expressive detailed anime eyes, clean cel-shaded lighting, theatrical donghua background art, no speech bubbles, no comic panel borders, no text, no subtitles, no watermark")
    else:
        kf_parts.append("shallow depth of field, crisp eyes and skin texture, 35mm cinema still, no text, no subtitles, no watermark")
    kf_parts.append("vertical 9:16 framing" if aspect == "9:16" else "widescreen 16:9 framing")
    keyframe_prompt = ". ".join(p.strip(" .") for p in kf_parts if p and p.strip(" .")) + "."
    if P.has_cjk(keyframe_prompt):
        keyframe_prompt = re.sub(r"[\u4e00-\u9fff]+", "", keyframe_prompt).replace("  ", " ").strip()

    # ---------------- 组装 Wan2.2-TI2V-5B I2V 动作提示词（官方 I2V 规则：不重复描述服装/墙面，只写动作+环境微动+单运镜）
    i2v_parts = []
    if action_seg:
        i2v_parts.append(action_seg)
    else:
        i2v_parts.append("subtle natural breathing and quiet eye movement")
    i2v_parts.append("natural blinking, subtle restrained micro-expression, stable identity and lighting matching the starting frame")
    i2v_parts.append(_camera_phrase(shot, "wan22", tuning=tuning))
    i2v_parts.append(
        "smooth cinematic 2D donghua animation motion, no sudden jump cuts, no face distortion, no speech bubbles"
        if is_manhua else
        "smooth cinematic motion, photorealistic live-action video, no sudden jump cuts, no face distortion"
    )
    i2v_prompt = ". ".join(p.strip(" .") for p in i2v_parts if p and p.strip(" .")) + "."
    if P.has_cjk(i2v_prompt):
        i2v_prompt = re.sub(r"[\u4e00-\u9fff]+", "", i2v_prompt).replace("  ", " ").strip()

    # ---------------- 注入分集评分蒸馏的全局生产策略（安全可选，失败不影响独立运行）
    policy_ver = 0
    policy_applied = []
    if not os.environ.get("VIDEO_STUDIO_DISABLE_POLICY"):
        try:
            import sys as _sys  # noqa: PLC0415
            _rtx_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rtx3090-studio")
            if os.path.isdir(_rtx_dir) and _rtx_dir not in _sys.path:
                _sys.path.append(_rtx_dir)
            import rtx_prompt_trainer as _TR  # noqa: PLC0415
            _proj_sid = str((project or {}).get("series_id") or (project or {}).get("id") or (project or {}).get("title") or "").strip()
            _g = _TR.get_production_guidance(expect_hud=False, task_type="drama_compile", max_directives=3, series_id=_proj_sid)
            policy_ver = int(_g.get("policy_version") or 0)
            _clean_patches = []
            for _d in _g.get("directives") or []:
                _pt = str(_d.get("patch") or "").replace('"', "").strip()
                if not _pt or P.has_cjk(_pt):
                    continue
                _low_pt = _pt.lower()
                if _d.get("id") == "fix_style_cg_fidelity" or ("pixar" in _low_pt and preset["id"] != "3d_cartoon"):
                    continue
                if "chitin" in _low_pt:
                    _pt = _pt.replace("chitin ", "surface ")
                _clean_patches.append((_d.get("id") or "policy", _pt))
            if _clean_patches:
                # Wan2.2：严控 <= 170 词，仅在有预算时追加最多 1 条英文短句
                _p0 = _clean_patches[0][1]
                if len(wan22.split()) + len(_p0.split()) <= 170 and _p0.lower()[:32] not in wan22.lower():
                    wan22 = (wan22.rstrip(" .") + ". " + _p0).strip()
                    policy_applied.append(_clean_patches[0][0])
                # Kandinsky6 & MiniMax-H3：最多追加 2 条英文指令
                _add_str = " ".join(pt for _, pt in _clean_patches if pt.lower()[:32] not in minimax_h3.lower())
                if _add_str:
                    kandinsky6 = (kandinsky6.rstrip() + " " + _add_str).strip()
                    if "Clean borderless" in minimax_h3:
                        _m1, _msep, _m2 = minimax_h3.partition("Clean borderless")
                        minimax_h3 = _m1.rstrip() + " " + _add_str + " " + _msep + _m2
                    else:
                        minimax_h3 = (minimax_h3.rstrip() + " " + _add_str).strip()
                    for _pid, _ in _clean_patches:
                        if _pid not in policy_applied:
                            policy_applied.append(_pid)
        except Exception:
            pass

    dur = float(shot.get("dur") or shot_meta["default_dur"])
    return {
        "segments": {
            "style": "%s · %s" % (preset["name"], aspect),
            "scene": scene_seg,
            "characters": char_seg,
            "blocking": blocking_seg,
            "action": action_seg,
            "prop": prop_seg,
            "audio": ("台词：%s | 音效：%s" % (dialogue, sfx_en)) if dialogue else ("音效：" + sfx_en),
            "forbidden": forbidden,
        },
        "wan22": wan22,
        "keyframe_prompt": keyframe_prompt,
        "i2v_prompt": i2v_prompt,
        "kandinsky6": kandinsky6,
        "minimax_h3": minimax_h3,
        "frames_by_engine": {
            "wan22": _frames_for("wan22", dur),
            "kandinsky6": _frames_for("kandinsky6", dur),
            "minimax_h3": _frames_for("minimax_h3", dur),
        },
        "policy_version": policy_ver,
        "policy_applied": policy_applied,
        "cn_coverage": cn_cov,
        "cn_unknown": cn_unk,
    }


def compile_episode(episode, project, assets, engine=None):
    """编译整集所有镜头，返回同构于 video_bridge/native_batch/h3_worker 的可执行计划。"""
    eng = str(engine or project.get("engine") or "wan22").strip().lower()
    if eng == "minimax_h3_medium":
        eng = "minimax_h3"
    if eng not in ("wan22", "kandinsky6", "minimax_h3"):
        eng = "wan22"
    style = P.get_style(project.get("style"))["id"]
    aspect = "9:16" if str(project.get("aspect") or "9:16").strip() == "9:16" else "16:9"
    chars_list = list(assets.get("characters") or [])
    chars_by_id = {c["id"]: c for c in chars_list if c.get("id")}
    char_idx_by_id = {c["id"]: idx_c for idx_c, c in enumerate(chars_list) if c.get("id")}
    plan_chars = [
        {
            "idx": idx_c,
            "id": c.get("id") or ("c%d" % idx_c),
            "name": c.get("name") or ("角色%d" % (idx_c + 1)),
            "gender": str(c.get("gender") or ""),
            "appearance_en": _to_en_text(c.get("appearance_en") or c.get("name"), "a poised Chinese adult"),
        }
        for idx_c, c in enumerate(chars_list[:4])
    ]

    scenes, subs = [], []
    t = 0.0
    for idx, raw_sh in enumerate(episode.get("shots") or []):
        sh = dict(raw_sh)
        sh["idx"] = idx
        dur = max(1.5, min(12.0, float(sh.get("dur") or 3.5)))
        comp = compile_shot(sh, project=project, assets=assets)
        prompt = comp[eng]
        sp_id = str(sh.get("speaker_id") or "")
        sp_obj = chars_by_id.get(sp_id) or {}
        dlg = str(sh.get("dialogue") or "").strip()
        is_cjk_dlg = P.has_cjk(dlg)
        c_indices = [char_idx_by_id[cid] for cid in (sh.get("character_ids") or []) if cid in char_idx_by_id and char_idx_by_id[cid] < len(plan_chars)]
        scenes.append({
            "i": idx,
            "shot_id": sh.get("id") or ("sh_%02d" % idx),
            "shot": sh.get("shot_type") or "two",
            "img": "",
            "crop": 0.0,
            "img_name": "",
            "text": dlg or sh.get("action_cn") or sh.get("action_en") or "",
            "prompt": prompt,
            "keyframe_prompt": comp.get("keyframe_prompt") or prompt,
            "i2v_prompt": comp.get("i2v_prompt") or prompt,
            "character_indices": c_indices[:2],
            "designed": True,
            "start": round(t, 2),
            "end": round(t + dur, 2),
            "dur": round(dur, 2),
            "frames": int(sh.get("frames") or comp["frames_by_engine"][eng]),
            "trans": str(sh.get("transition") or ("fade" if idx + 1 == len(episode.get("shots") or []) else "")),
            "speech": [dlg] if dlg else [],
            "speaker_id": sp_id,
            "speaker_name": sp_obj.get("name") or "",
            "speaker_voice": sp_obj.get("voice_id") or "",
            "is_transition": False,
            "compiled": comp,
        })
        if dlg:
            subs.append({
                "start": round(t + 0.08, 2),
                "end": round(max(t + 0.8, t + dur - 0.08), 2),
                "cn": dlg[:90] if is_cjk_dlg else "",
                "en": "" if is_cjk_dlg else dlg[:140],
                "speaker_id": sp_id,
                "speaker_name": sp_obj.get("name") or "",
                "voice": sp_obj.get("voice_id") or "",
            })
        t += dur

    ep_code = "D_%s_E%02d" % (
        re.sub(r"[^A-Za-z0-9]", "", str(project.get("id") or "DRAMA"))[:10].upper(),
        int(episode.get("ep_no") or 1),
    )
    title = str(episode.get("title") or project.get("title") or "AI 短剧").strip()
    is_cn = P.has_cjk(title)
    return {
        "project_id": project.get("id") or "",
        "episode_id": episode.get("id") or "",
        "episode_code": ep_code,
        "book": 0,
        "lesson": int(episode.get("ep_no") or 1),
        "source": "drama",
        "engine": eng,
        "style": style,
        "aspect": aspect,
        "letterbox": bool(project.get("letterbox", False)) if aspect == "16:9" else False,
        "titleEn": "AI SHORT DRAMA" if is_cn else title,
        "titleCn": title if is_cn else "",
        "world": "",
        "audio": None,
        "native_audio": eng in ("kandinsky6", "minimax_h3"),
        "reuse_local_audio": False,
        "audio_start": 0.0,
        "raw_audio_dur": round(t, 2),
        "audio_dur": round(t, 2),
        "subs": subs,
        "scenes": scenes,
        "characters": plan_chars,
        "aligned": len(scenes),
        "question": str(episode.get("cliffhanger") or ""),
        "questionCn": str(episode.get("cliffhanger") or "") if P.has_cjk(episode.get("cliffhanger") or "") else "",
        "tts_voice": project.get("tts_voice") or "",
        "tts_rate": project.get("tts_rate") or "",
        "bgm_mood": project.get("bgm_mood") or "tension",
        "tts_enabled": project.get("tts_enabled", True),
        "bgm_enabled": project.get("bgm_enabled", True),
        "trailer": None,
    }


def qc_episode(episode, project, assets, engine=None):
    """P0 机检门禁（参考 manju-laoli-skill C1~C41 思路，精简可落地）：
    返回 {"ok": bool, "score": 0..100, "issues": [{level, shot_idx, code, msg}], "warnings": int, "errors": int}
    """
    eng = str(engine or project.get("engine") or "wan22").strip().lower()
    shots = episode.get("shots") or []
    issues = []
    if not shots:
        return {"ok": False, "score": 0, "errors": 1, "warnings": 0,
                "issues": [{"level": "error", "shot_idx": -1, "code": "NO_SHOTS", "msg": "本集没有任何分镜"}]}

    # 黄金 3 秒钩子检测
    s0 = shots[0]
    if float(s0.get("dur") or 3.5) > 3.5:
        issues.append({"level": "warn", "shot_idx": 0, "code": "HOOK_TOO_LONG",
                       "msg": "首镜 %.1fs 超过 3.5s：爆款短剧建议黄金 3 秒内切入冲突或特写动作" % float(s0.get("dur") or 0)})
    if str(s0.get("shot_type") or "") == "establish":
        issues.append({"level": "warn", "shot_idx": 0, "code": "SLOW_HOOK",
                       "msg": "首镜使用 establish 慢建立镜头，容易在前 1.7 秒流失观众，建议改用 hook / closeup"})

    chars_by_id = {c["id"]: c for c in (assets.get("characters") or []) if c.get("id")}
    for idx, sh in enumerate(shots):
        comp = compile_shot(sh, project=project, assets=assets)
        p_txt = comp.get(eng) or ""
        if not p_txt.strip():
            issues.append({"level": "error", "shot_idx": idx, "code": "EMPTY_PROMPT",
                           "msg": "第 %d 镜编译提示词为空" % (idx + 1)})
        if eng == "wan22" and P.has_cjk(p_txt):
            issues.append({"level": "error", "shot_idx": idx, "code": "CJK_LEAK",
                           "msg": "第 %d 镜 Wan2.2 提示词泄露中文字符" % (idx + 1)})
        if eng == "kandinsky6":
            if p_txt.count("<S>") != p_txt.count("<E>"):
                issues.append({"level": "error", "shot_idx": idx, "code": "TAG_MISMATCH",
                               "msg": "第 %d 镜 Kandinsky <S>/<E> 标签未成对" % (idx + 1)})
            if "Audio:" not in p_txt:
                issues.append({"level": "error", "shot_idx": idx, "code": "MISSING_AUDIO",
                               "msg": "第 %d 镜 Kandinsky 缺少 Audio: 音效段" % (idx + 1)})
        if eng == "minimax_h3" and sh.get("dialogue"):
            if "<d>" not in p_txt or "</d>" not in p_txt:
                issues.append({"level": "error", "shot_idx": idx, "code": "MISSING_D_TAG",
                               "msg": "第 %d 镜 MiniMax-H3 有台词但缺少 <d>...</d> 标签" % (idx + 1)})
        if comp["cn_coverage"] < 0.55 and (sh.get("action_cn") or "").strip() and not (sh.get("action_en") or "").strip():
            issues.append({"level": "warn", "shot_idx": idx, "code": "LOW_CN_COV",
                           "msg": "第 %d 镜中文动作词表覆盖率仅 %.0f%%（未识别：%s），建议补充英文动作描述"
                                  % (idx + 1, comp["cn_coverage"] * 100, "/".join(comp["cn_unknown"][:3]))})
        # 台词长度 vs 时长（中文约 4.2 字/秒上限）
        dlg = str(sh.get("dialogue") or "").strip()
        dur = float(sh.get("dur") or 3.5)
        if dlg and P.has_cjk(dlg) and len(dlg) > max(6, dur * 5.0):
            issues.append({"level": "warn", "shot_idx": idx, "code": "DLG_OVERFLOW",
                           "msg": "第 %d 镜台词 %d 字，在 %.1fs 内语速可能偏快，建议精简台词或拉长镜头"
                                  % (idx + 1, len(dlg), dur)})
        # 资产锁检查
        for cid in (sh.get("character_ids") or []):
            c = chars_by_id.get(cid)
            if c and not str(c.get("appearance_en") or "").strip():
                issues.append({"level": "warn", "shot_idx": idx, "code": "CHAR_NO_ANCHOR",
                               "msg": "角色「%s」缺少英文外貌锚点（appearance_en），跨镜头可能崩脸/换衣" % c.get("name")})
        # 曝光/运镜/长度预检（基于官方 Wan2.2 实践与第 1–3 集黑镜复盘）
        low_p = p_txt.lower()
        if any(w in low_p for w in ("pitch black", "deep shadow", "deep corridor shadow", "underexposed")):
            issues.append({"level": "warn", "shot_idx": idx, "code": "DARK_PROMPT_RISK",
                           "msg": "第 %d 镜含高风险暗词，易导致暗部死黑剪影" % (idx + 1)})
        if str(sh.get("shot_type") or "") in ("closeup", "reaction") and str(sh.get("camera_move") or "") == "whip_pan":
            issues.append({"level": "warn", "shot_idx": idx, "code": "FAST_CAM_CLOSEUP",
                           "msg": "第 %d 镜特写对白使用 whip_pan 易裁切人脸" % (idx + 1)})
        if eng == "wan22" and len(p_txt.split()) > 175:
            issues.append({"level": "warn", "shot_idx": idx, "code": "PROMPT_TOO_LONG",
                           "msg": "第 %d 镜提示词达 %d 词，超过 Wan2.2 建议精炼范围，易稀释光影与构图控制"
                                  % (idx + 1, len(p_txt.split()))})

    errors = sum(1 for x in issues if x["level"] == "error")
    warns = sum(1 for x in issues if x["level"] == "warn")
    score = max(0, 100 - errors * 25 - warns * 7)
    return {"ok": errors == 0, "score": score, "errors": errors, "warnings": warns, "issues": issues}


def generate_storyboard_from_idea(idea, genre="urban_ceo", aspect="9:16", style=None, n_shots=5, use_llm=True):
    """根据一句话灵感生成结构化短剧分镜（可选 OpenAI 兼容 LLM，失败自动离线兜底）。"""
    idea = str(idea or "").strip()
    n_shots = max(3, min(12, int(n_shots or 5)))
    api_key = os.environ.get("VIDEO_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if use_llm and api_key and idea:
        base_url = (os.environ.get("VIDEO_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
                    or "https://api.openai.com/v1").rstrip("/")
        model = os.environ.get("VIDEO_LLM_MODEL") or "gpt-4o-mini"
        sys_prompt = (
            "You are a top vertical micro-drama director. Turn the user's premise into a tight JSON object:\n"
            '{"title": "...", "hook": "...", "cliffhanger": "...", "characters": [{"name":"...", "gender":"female|male", '
            '"role":"...", "appearance_en":"concise locked outfit+hair+age+Asian features"}], '
            '"scenes": [{"name":"...", "location_en":"...", "lighting_en":"..."}], '
            '"shots": [{"shot_type":"hook|closeup|reaction|ots|two|insert|payoff", "dur":2.8, '
            '"action_cn":"...", "action_en":"concise literal English action", "dialogue":"<=16 Chinese chars or empty", '
            '"camera_move":"push_in|pull_out|whip_pan|pan_left|pan_right|track|arc|tilt_up|handheld|static", '
            '"camera_speed":"fast|medium|slow", "camera_amp":"small|medium|large", "sfx":"short English SFX"}]}.\n'
            "Rules: Shot 0 MUST be a <=3.0s conflict/action hook with NO establishing fluff. "
            "One named camera move per shot. Output pure JSON only."
        )
        body = json.dumps({
            "model": model,
            "temperature": 0.7,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "Genre: %s | Aspect: %s | Shots: %d | Premise: %s"
                                            % (genre, aspect, n_shots, idea)},
            ],
            "response_format": {"type": "json_object"},
        }).encode("utf-8")
        try:
            req = urllib.request.Request(
                base_url + "/chat/completions", data=body,
                headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            if isinstance(parsed, dict) and parsed.get("shots"):
                parsed["source"] = "llm"
                return parsed
        except Exception:  # noqa: BLE001
            pass

    # 离线确定性爆款题材库（按题材+关键词差异化：亮光主光、清晰服化、稳健运镜、说话人居中）
    idea_low = idea
    if "保洁" in idea_low or "阿姨" in idea_low or "股东大会" in idea_low:
        preset_key = "hidden_boss"
    elif "便利店" in idea_low or "伞" in idea_low:
        preset_key = "romance"
    elif "电梯" in idea_low or "车祸" in idea_low:
        preset_key = "suspense"
    elif "辞职" in idea_low:
        preset_key = "urban_ceo"
    else:
        preset_key = genre if genre in ("revenge", "urban_ceo", "suspense", "romance", "costume") else "urban_ceo"

    tpls = {
        "revenge": {
            "title": "订婚宴当众摊牌",
            "hook": "三年前欠我的，今天连本带利还清。",
            "cliffhanger": "下一集：真正的家族遗嘱当场宣读。",
            "chars": [
                {"name": "苏清", "gender": "female", "role": "女主 / 真千金",
                 "appearance_en": "a poised 26-year-old Chinese woman with long dark wavy hair, tailored champagne silk dress and cream blazer, pearl drop earrings"},
                {"name": "顾明", "gender": "male", "role": "男二 / 未婚夫",
                 "appearance_en": "a sharp 29-year-old Chinese man with neat short black hair, midnight-blue tailored tuxedo, crisp white shirt and bow tie"},
            ],
            "scene": {"name": "宴会厅主桌",
                      "location_en": "a grand warmly lit modern Chinese banquet hall with sparkling golden chandeliers, floral table arrangements and soft background bokeh",
                      "lighting_en": "bright warm chandelier key light illuminating faces clearly with subtle golden rim light",
                      "mood_en": "luxurious high-society confrontation"},
            "beats": [
                ("hook", 2.8, "特写女主将鉴定报告稳稳拍在亮堂宴会桌中央",
                 "Extreme close-up of a woman's hand placing a crisp white DNA report folder onto a brightly lit banquet table",
                 "", "push_in", "slow", "small", "crisp paper thud, chatter stopping suddenly, low bass hit", -1),
                ("closeup", 3.2, "女主正面微抬下巴，眼神清冷直视镜头前方",
                 "Centered medium close-up of the woman facing three-quarter toward camera, lifting her chin with calm resolute eyes",
                 "三年前欠我的，今天连本带利还清。", "push_in", "slow", "small", "hushed crowd murmur, tense rising strings", 0),
                ("reaction", 2.8, "男主正面微愣，眉头紧锁，眼神慌乱",
                 "Centered close-up of the man facing three-quarter toward camera, brows tightening and jaw clenching in startled disbelief",
                 "你……怎么会有这份报告？", "static", "slow", "small", "sharp breath intake, soft glass clink", 1),
                ("closeup", 3.4, "女主神色从容，展开股权确认书亮向桌前",
                 "Medium close-up of the woman holding open a red-stamped equity certificate clearly in warm chandelier light, calm slight smile",
                 "不仅是报告，还有这家酒店的控股权。", "pan_right", "slow", "small", "paper unfolding crisply, steady ticking pulse", 0),
                ("payoff", 4.0, "拉远双人正面隔桌对峙，暖金灯光通透",
                 "Balanced medium two-shot of both characters clearly lit facing each other across the white tablecloth, soft chandelier bokeh behind",
                 "订婚宴，改成股东大会吧。", "pull_out", "slow", "small", "dramatic resolving chord, soft hall applause echo", 0),
            ],
        },
        "urban_ceo": {
            "title": "辞职信拍在总裁桌上",
            "hook": "这封辞职信，您最好先翻到第二页。",
            "cliffhanger": "下一集：新任董事会主席步入会议厅。",
            "chars": [
                {"name": "林晚", "gender": "female", "role": "女主 / 幕后投资人",
                 "appearance_en": "a sharp 27-year-old Chinese woman with sleek black hair in a low ponytail, tailored ivory blazer over a soft beige blouse, minimal gold watch"},
                {"name": "周延", "gender": "male", "role": "男主 / 集团总裁",
                 "appearance_en": "a composed 31-year-old Chinese man with neat side-parted black hair, charcoal wool suit, crisp white shirt and silk tie"},
            ],
            "scene": {"name": "落地窗总裁办",
                      "location_en": "a bright modern high-rise CEO office with panoramic glass windows overlooking soft evening city lights and a clean oak desk",
                      "lighting_en": "soft diffused office ceiling light paired with warm golden desk lamp key lighting on faces",
                      "mood_en": "sleek modern corporate power shift"},
            "beats": [
                ("hook", 2.8, "特写一封白色辞职信推过木桌停在总裁手边",
                 "Well-lit close-up of a woman's hand sliding a crisp cream resignation envelope across a polished oak desk",
                 "", "push_in", "slow", "small", "crisp envelope slide, quiet clock tick, deep muted thud", -1),
                ("closeup", 3.2, "林晚站在光亮落地窗前，平静直视对方",
                 "Centered medium close-up of the woman facing three-quarter toward camera, calm confident gaze and slight posture shift",
                 "这封辞职信，您最好先翻到第二页。", "push_in", "slow", "small", "air conditioning hum fading, subtle tense strings", 0),
                ("reaction", 2.8, "周延展开信纸，神情骤然凝住抬眼看她",
                 "Centered close-up of the man glancing down at the paper then raising shocked eyes toward camera, jaw subtly tightening",
                 "你……才是最大股东？", "static", "slow", "small", "paper rustle, sharp breath, soft piano hit", 1),
                ("closeup", 3.4, "林晚轻敲桌面文件，语气温和却锋利",
                 "Medium close-up of the woman gently resting her fingers beside a red-stamped takeover file, calm steady expression",
                 "十分钟后，集团董事会正式易主。", "pan_right", "slow", "small", "soft knuckle tap on desk, building cello undertone", 0),
                ("payoff", 4.0, "拉远展现明亮办公室里两人隔桌定格",
                 "Balanced medium two-shot across the oak desk with warm evening cityscape glowing softly through tall windows behind them",
                 "现在，轮到我签你的去留了。", "pull_out", "slow", "small", "deep cinematic sting, lingering modern string chord", 0),
            ],
        },
        "hidden_boss": {
            "title": "保洁阿姨竟是董事长",
            "hook": "开除我之前，先看看你手里的授权书。",
            "cliffhanger": "下一集：整层高管起立迎接新董事长。",
            "chars": [
                {"name": "陈岚", "gender": "female", "role": "女主 / 隐藏董事长",
                 "appearance_en": "a dignified 52-year-old Chinese woman with neatly pinned graying black hair, simple crisp navy work jacket over a white collar shirt, calm wise eyes"},
                {"name": "赵辉", "gender": "male", "role": "男二 / 部门主管",
                 "appearance_en": "an arrogant 34-year-old Chinese man with slicked-back black hair, light gray slim suit, bright patterned tie, smug expression turning pale"},
            ],
            "scene": {"name": "明亮公司大厅",
                      "location_en": "a bright modern corporate shareholder conference hall with cream marble columns, warm recessed ceiling lights and long oak table",
                      "lighting_en": "clean bright soft key lighting evenly illuminating faces with natural neutral skin tones",
                      "mood_en": "crisp modern workplace reversal drama"},
            "beats": [
                ("hook", 2.8, "特写一张烫金工牌轻放在光亮会议桌中央",
                 "Bright crisp close-up of a weathered hand setting a gold-embossed executive chairman badge onto a clean wooden conference table",
                 "", "push_in", "slow", "small", "metallic badge click on wood, sudden quiet", -1),
                ("closeup", 3.2, "陈岚神情淡定抬眼，正面对镜开口",
                 "Centered medium close-up of the dignified woman facing three-quarter toward camera with calm piercing eyes and composed expression",
                 "开除我之前，先看看桌上的签字。", "push_in", "slow", "small", "chair scrape, subtle tense string swell", 0),
                ("reaction", 2.8, "赵辉低头看清铭牌，脸色瞬间发白",
                 "Centered close-up of the man staring down then looking up pale-faced in stunned panic, mouth slightly open",
                 "董、董事长？怎么会是您？", "static", "slow", "small", "sharp gasp, microphone feedback soft chirp", 1),
                ("closeup", 3.4, "陈岚从容整理袖口，目光稳稳落向众人",
                 "Medium close-up of the woman smoothing her collar calmly while sitting straight at the head of the bright conference table",
                 "公司基层怎么样，我亲眼看清了。", "pan_right", "slow", "small", "quiet murmurs of agreement, warm rising strings", 0),
                ("payoff", 4.0, "拉远明亮大厅里她稳坐主位的气场画面",
                 "Clean medium two-shot in the bright sunlit conference hall as the woman sits poised at the head table while the manager bows hesitantly",
                 "散会后，去人事交接吧。", "pull_out", "slow", "small", "decisive warm orchestral hit, lingering room tone", 0),
            ],
        },
        "suspense": {
            "title": "电梯停电后的三分钟",
            "hook": "这段车祸录像，你昨晚刚删过。",
            "cliffhanger": "下一集：匿名发件人就在同一栋楼里。",
            "chars": [
                {"name": "沈暮", "gender": "female", "role": "女主 / 刑辩律师",
                 "appearance_en": "a sharp-eyed 28-year-old Chinese female lawyer with shoulder-length straight black hair, camel wool trench coat over a cream knit top"},
                {"name": "顾言", "gender": "male", "role": "男主 / 神秘知情人",
                 "appearance_en": "a calm 32-year-old Chinese man with neat damp dark hair, navy wool coat over a slate turtleneck, focused observant eyes"},
            ],
            "scene": {"name": "写字楼电梯厅",
                      "location_en": "a clean modern office elevator lobby at night with brushed steel doors, glass notice wall and warm amber wall sconces",
                      "lighting_en": "soft warm practical emergency wall light illuminating faces clearly against cool slate steel reflections",
                      "mood_en": "crisp urban mystery suspense"},
            "beats": [
                ("hook", 2.8, "特写手机屏幕亮起冷暖微光，映出女律师惊愕眼神",
                 "Well-lit close-up of a smartphone screen glowing softly in a woman's hands beside sleek brushed-steel elevator doors",
                 "", "push_in", "slow", "small", "elevator chime stop, sudden quiet vibration buzz", -1),
                ("closeup", 3.2, "沈暮抬起目光看向对面，脸色紧绷但清晰",
                 "Centered medium close-up of the woman facing three-quarter toward camera, eyebrows knit in tense realization, phone held at chest height",
                 "这段车祸录像，你昨晚刚删过。", "push_in", "slow", "small", "quiet fluorescent hum, low suspense pulse", 0),
                ("reaction", 2.8, "顾言神情一僵，眼神沉稳却微露警惕",
                 "Centered close-up of the man facing three-quarter toward camera, eyes narrowing slightly and throat tightening in restrained tension",
                 "别点开第二段，有人在看我们。", "static", "slow", "small", "subtle heartbeat thump, distant elevator cable creak", 1),
                ("closeup", 3.4, "沈暮指尖悬停屏幕上方，目光锐利追问",
                 "Medium close-up of the woman lifting the phone slightly under warm amber sconce light, determined investigative gaze",
                 "发视频的人，究竟是谁？", "pan_right", "slow", "small", "soft phone tap, rising mystery cello note", 0),
                ("payoff", 4.0, "拉远展现钢门前两人清晰对峙与顶灯微亮",
                 "Balanced medium two-shot in the softly lit brushed-steel elevator lobby, both faces clearly illuminated under warm sconce and overhead light",
                 "门开的时候，假装不认识我。", "pull_out", "slow", "small", "elevator bell ding, tense echoing chord", 0),
            ],
        },
        "romance": {
            "title": "雨夜便利店的最后一把伞",
            "hook": "这把旧钥匙，我还是想亲手还给你。",
            "cliffhanger": "下一集：钥匙背后刻着五年前的约定日期。",
            "chars": [
                {"name": "许知夏", "gender": "female", "role": "女主",
                 "appearance_en": "a gentle 26-year-old Chinese woman with soft chestnut shoulder-length hair, cream knitted cardigan under a beige trench coat"},
                {"name": "江叙", "gender": "male", "role": "男主",
                 "appearance_en": "a warm 28-year-old Chinese man with slightly tousled short black hair, dark olive wool overcoat over a white crew-neck sweater"},
            ],
            "scene": {"name": "雨夜便利店屋檐",
                      "location_en": "outside a warmly glowing modern Chinese convenience store window on a rainy evening, clean glass reflections and soft bokeh raindrops",
                      "lighting_en": "bright warm storefront light illuminating both faces clearly with gentle cool blue rain rim light",
                      "mood_en": "tender nostalgic urban romance"},
            "beats": [
                ("hook", 2.8, "特写暖黄橱窗光下，一把透明雨伞轻轻递过",
                 "Warmly lit close-up of a man's hand extending a clear umbrella and a small brass key across soft falling raindrops outside a glowing shop window",
                 "", "push_in", "slow", "small", "soft steady rain pattering on awning, gentle bell chime", -1),
                ("closeup", 3.2, "江叙眼神温柔带笑，站在暖光下看向对面",
                 "Centered medium close-up of the man facing three-quarter toward camera, warm gentle smile mixed with quiet longing under storefront light",
                 "五年没见，你还是没带伞。", "push_in", "slow", "small", "soft piano chord entering, gentle rain", 1),
                ("reaction", 2.8, "许知夏微微一怔，眼眶泛起柔光",
                 "Centered close-up of the woman facing three-quarter toward camera, eyes softening with quiet surprise and restrained emotion",
                 "江叙……你怎么还留着它？", "static", "slow", "small", "soft breath, warm delicate string swell", 0),
                ("closeup", 3.4, "江叙轻轻托出旧钥匙，眼神真诚专注",
                 "Medium close-up of the man holding a small vintage brass key under glowing amber window light, earnest steady gaze",
                 "怕有一天再遇见，找不到还你的理由。", "pan_right", "slow", "small", "tiny metallic key clink, warm piano arpeggio", 1),
                ("payoff", 4.0, "拉远暖光便利店屋檐下两人并肩微望",
                 "Balanced medium two-shot beneath the bright convenience store awning as gentle rain glistens behind them in warm golden bokeh",
                 "雨停之前，聊聊那年吧。", "pull_out", "slow", "small", "gentle warm orchestral resolve, soft evening rain", 0),
            ],
        },
        "costume": {
            "title": "金殿之上：裂开的玉佩",
            "hook": "先帝密诏在此，谁敢再拦我？",
            "cliffhanger": "下一集：满朝文武齐望向龙椅之后的阴影。",
            "chars": [
                {"name": "萧衡", "gender": "male", "role": "男主 / 归朝皇子",
                 "appearance_en": "a dignified 27-year-old Chinese man in traditional historical attire with sleek tied-up black hair and jade hairpin, deep teal embroidered silk hanfu robe with gold trim"},
                {"name": "沈昭", "gender": "female", "role": "女主 / 女史官",
                 "appearance_en": "a poised 25-year-old Chinese woman in traditional historical attire with neat updo and delicate pearl hairpin, ivory and crimson silk hanfu robe"},
            ],
            "scene": {"name": "烛火金殿",
                      "location_en": "a grand warmly lit traditional Chinese palace hall with red lacquered pillars, glowing golden lanterns and delicate drifting incense",
                      "lighting_en": "bright warm golden lantern and candlelight illuminating faces clearly with subtle soft blue moonlight accents",
                      "mood_en": "epic prestige historical palace drama"},
            "beats": [
                ("hook", 2.8, "特写半枚温润白玉佩稳稳落在红木御案上",
                 "Warmly lit close-up of a noble hand placing half of a carved white jade pendant beside a rolled golden silk imperial decree on a lacquered table",
                 "", "push_in", "slow", "small", "jade clink on wood, ceremonial drum distant pulse", -1),
                ("closeup", 3.2, "萧衡立于金灯暖光下，眉宇清冷坚毅",
                 "Centered medium close-up of the prince facing three-quarter toward camera under warm palace lanterns, calm commanding eyes",
                 "先帝密诏在此，谁敢再拦我？", "push_in", "slow", "small", "silk robe rustle, hushed court gasp, deep string hit", 0),
                ("reaction", 2.8, "沈昭微抬眼眸，神情震惊随即镇定",
                 "Centered close-up of the woman facing three-quarter toward camera, eyes widening briefly then settling into resolute composure",
                 "另一半玉佩……一直都在你身上？", "static", "slow", "small", "soft lantern flicker, delicate guzheng pluck", 1),
                ("closeup", 3.4, "萧衡展开明黄诏书，神色端正从容",
                 "Medium close-up of the prince lifting the golden silk decree cleanly in bright amber lantern light, calm steady expression",
                 "十年前的冤案，今日该大白于天下。", "pan_right", "slow", "small", "silk scroll unfurling, swelling orchestral strings", 0),
                ("payoff", 4.0, "拉远红柱金灯大殿中两人隔案对视定格",
                 "Grand balanced medium two-shot inside the brightly lantern-lit palace hall with warm incense haze and sweeping crimson pillars",
                 "这一局，才刚刚开始。", "pull_out", "slow", "small", "epic gong shimmer, lingering minor orchestral chord", 0),
            ],
        },
    }
    tpl = tpls[preset_key]
    title = _short_title(idea, 24) if idea else tpl["title"]
    beats = list(tpl["beats"])
    while len(beats) < n_shots:
        beats.insert(-1, (
            "two", 3.2, "双人中景对峙，画面明亮清晰",
            "Balanced medium two-shot with both characters clearly lit facing each other in charged silence",
            "别急，还有最后一张牌。", "static", "slow", "small", "subtle heartbeat thump, soft room tone", 0,
        ))
    beats = beats[:n_shots]
    return {
        "source": "offline_template",
        "title": title,
        "hook": tpl["hook"],
        "cliffhanger": tpl["cliffhanger"],
        "characters": tpl["chars"],
        "scenes": [tpl["scene"]],
        "shots": [
            {"shot_type": b[0], "dur": b[1], "action_cn": b[2], "action_en": b[3],
             "dialogue": b[4], "camera_move": b[5], "camera_speed": b[6], "camera_amp": b[7], "sfx": b[8],
             "speaker_idx": b[9]}
            for b in beats
        ],
    }


def meta_catalog():
    return {
        "engines": ENGINES,
        "genres": GENRES,
        "shot_types": SHOT_TYPES,
        "camera_moves": CAMERA_MOVES,
        "transitions": TRANSITIONS,
        "bgm_moods": BGM_MOODS,
        "hook_formulas": HOOK_FORMULAS,
        "styles": P.styles_catalog(),
        "default_style": P.DEFAULT_STYLE,
    }
