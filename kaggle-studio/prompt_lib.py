# -*- coding: utf-8 -*-
"""提示词库：电影风格 + AI 短剧风格提示词体系。

设计文件：prompts/nce1_prompts.json（第一册手工精修 L1–L19）
  - shot.prompt 只写画面主体，风格尾串按所选 style_preset（cinema_drama / cinema / short_drama）
    与画幅（16:9 / 9:16）统一拼装，保证整片影像语言一致
  - 未手工设计的课（第一册后续课 / 第二册 / 第三册 / 自由剧本）通过 auto_lesson() 或
    enhance_prompt() 生成电影感 + AI 短剧分镜提示词，绝不把原始台词引号塞进 Wan2.2 提示词

对外接口：
  styles_catalog() / get_style(style) / style_tail(book, style, aspect) / negative_prompt(style)
  enhance_prompt(text, shot_kind, style, aspect, index, total)
  load(book) / lessons(book) / lesson(book, no) / shots(book, no, style, aspect)
  timeline(book, no, style, aspect) / auto_lesson(...) / validate(book)
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROMPT_DIR = os.path.join(HERE, "prompts")

BOOK_FILES = {1: "nce1_prompts.json", 2: "nce2_prompts.json"}
DEFAULT_STYLE = "short_drama"

BASE_NEGATIVE = (
    "blurry, low quality, distorted anatomy, extra limbs, deformed hands, fused fingers, "
    "morphing face, text, subtitles, captions, speech bubble, watermark, logo, jitter, "
    "flicker, static frame, oversaturated, flat lighting, amateur video, webcam look, "
    "overexposed, washed out, shaky camera, cartoon, anime, 3d render"
)

STYLE_PRESETS = {
    "cinema_drama": {
        "id": "cinema_drama",
        "name": "电影感 AI 短剧",
        "short": "电影质感 + 短剧钩子",
        "desc": "2K 变形宽银幕光影、青橙电影调色、清晰面部补光与强轮廓光，搭配前 3 秒钩子特写与正反打节奏。",
        "tail_16x9": (
            "Cinematic 2K film frame, anamorphic lens, soft flattering key light illuminating faces clearly, "
            "warm rim light, balanced exposure with rich teal-and-amber grade, fine 35mm film grain, "
            "shallow depth of field, prestige TV short-drama look, natural micro-expressions, "
            "16:9 widescreen, no text, no subtitles."
        ),
        "tail_9x16": (
            "Cinematic 2K vertical film frame, anamorphic bokeh, soft flattering key light illuminating faces clearly, "
            "warm rim light, balanced exposure with rich teal-and-amber grade, fine 35mm film grain, "
            "shallow depth of field, prestige vertical short-drama look, natural micro-expressions, "
            "full head visible with headroom, 9:16 vertical, no text, no subtitles."
        ),
        "negative": BASE_NEGATIVE + (
            ", cropped head, cut off face, face out of frame, half face at edge, back of head only, "
            "pitch black, underexposed, crushed shadows, dark silhouette, obscured face, muddy shadows"
        ),
        "grade": {
            "eq": "contrast=1.05:brightness=0.05:gamma=1.24:saturation=1.08",
            "colorbalance": "rs=0.025:gs=0.0:bs=-0.02:rm=0.015:gm=0.0:bm=-0.01:rh=0.03:gh=0.01:bh=-0.025",
            "vignette": "PI/7.5",
        },
        "accent_rgb": [235, 168, 82],
        "hook_prefix": "Dramatic opening hook, well-lit extreme close-up with crisp rack focus, ",
    },
    "cinema": {
        "id": "cinema",
        "name": "电影大片",
        "short": "ARRI 宽银幕 · 院线调色",
        "desc": "院线电影构图、丁达尔体积光、克制自然表演、缓慢推轨镜头与低饱和胶片质感（可开 2.39:1 黑边）。",
        "tail_16x9": (
            "Shot on ARRI Alexa 35 with anamorphic prime lens, theatrical 2K cinema frame, "
            "atmospheric volumetric light, moody layered shadows, refined muted teal-and-ochre film grade, "
            "organic 35mm film grain, creamy bokeh, restrained naturalistic acting, "
            "slow deliberate dolly move, 16:9 widescreen, no text, no subtitles."
        ),
        "tail_9x16": (
            "Shot on ARRI Alexa 35 with anamorphic prime lens, theatrical 2K vertical cinema frame, "
            "atmospheric volumetric light, moody layered shadows, refined muted teal-and-ochre film grade, "
            "organic 35mm film grain, creamy bokeh, restrained naturalistic acting, "
            "slow deliberate dolly move, 9:16 vertical, no text, no subtitles."
        ),
        "negative": BASE_NEGATIVE + ", soap opera look, glossy plastic skin, harsh flash, rapid cuts",
        "grade": {
            "eq": "contrast=1.10:brightness=-0.025:saturation=0.92",
            "colorbalance": "rs=-0.02:gs=0.0:bs=0.03:rm=0.0:gm=0.0:bm=0.0:rh=0.03:gh=0.01:bh=-0.025",
            "vignette": "PI/4.6",
        },
        "accent_rgb": [135, 185, 232],
        "hook_prefix": "Atmospheric theatrical opening shot, wide moody composition with volumetric light, ",
    },
    "short_drama": {
        "id": "short_drama",
        "name": "AI 爆款短剧",
        "short": "前3秒强钩子 · 高对比近景",
        "desc": "爆款短剧镜头语法：电影预告片式悬念冷开场、冲突前置、明亮通透面部主光、情绪微表情与叠化/过黑转场。",
        "tail_16x9": (
            "Photorealistic live-action prestige short drama, bright flattering key light with warm rim light, "
            "natural skin texture, rich balanced colour, cinematic depth of field, expressive film acting, "
            "well-framed composition with full heads visible, bright detailed background, "
            "16:9 widescreen, no text, no subtitles."
        ),
        "tail_9x16": (
            "Photorealistic live-action prestige vertical short drama, bright flattering key light with warm rim light, "
            "natural skin texture, rich balanced colour, cinematic depth of field, expressive film acting, "
            "well-framed close composition with full heads visible, bright detailed background, "
            "9:16 vertical frame, no text, no subtitles."
        ),
        "negative": BASE_NEGATIVE + (
            ", dull flat tones, distant tiny subjects, muddy shadows, plain documentary look, "
            "cropped head, cut off head, head out of frame, face cut off, pitch black, underexposed, "
            "dark silhouette, obscured face, cloned person, duplicate face"
        ),
        "grade": {
            "eq": "contrast=1.05:brightness=0.025:gamma=1.10:saturation=1.08",
            "colorbalance": "rs=0.02:gs=0.0:bs=-0.01:rm=0.015:gm=0.0:bm=-0.005:rh=0.025:gh=0.01:bh=-0.015",
            "vignette": "PI/8",
        },
        "accent_rgb": [242, 138, 92],
        "hook_prefix": "Gripping 3-second viral short-drama hook, tight punchy close-up with sharp glance and tension, ",
    },
    "cn_drama": {
        "id": "cn_drama",
        "name": "中国都市短剧",
        "short": "3秒一镜 · 亚洲面孔 · 冲突前置",
        "desc": "爆款都市短剧节奏：首镜 3 秒内冲突前置、亚洲面孔、现代中国都市场景、清晰面部主光叠暖橙轮廓光、浅景深。",
        "tail_16x9": (
            "Photorealistic modern Chinese urban short drama, Asian cast with natural Chinese features, "
            "soft flattering key light illuminating faces clearly with warm amber rim light, balanced exposure, "
            "shallow depth of field, natural neutral skin tones, fine 35mm grain, full heads visible, "
            "16:9 widescreen, no text, no subtitles, no watermark."
        ),
        "tail_9x16": (
            "Photorealistic modern Chinese vertical short drama, Asian cast with natural Chinese features, "
            "soft flattering key light illuminating faces clearly with warm amber rim light, balanced exposure, "
            "shallow depth of field, natural neutral skin tones, fine 35mm grain, full head visible with headroom, "
            "9:16 vertical, no text, no subtitles, no watermark."
        ),
        "negative": BASE_NEGATIVE + (
            ", western caucasian features, european hotel interior, ornate lobby, "
            "cropped head, cut off head, cut off face, face out of frame, half face at edge, back of head only, "
            "pitch black, underexposed, crushed shadows, dark silhouette, obscured face, black screen, "
            "green tint, muddy cyan cast, stiff posing, plastic skin, empty frame, distant tiny subject, "
            "dead-eyed stare, slow empty pan"
        ),
        "grade": {
            "eq": "contrast=1.05:brightness=0.055:gamma=1.22:saturation=1.06",
            "colorbalance": "rs=0.015:gs=0.0:bs=0.0:rm=0.02:gm=-0.005:bm=-0.01:rh=0.03:gh=0.01:bh=-0.02",
            "vignette": "PI/7.8",
        },
        "accent_rgb": [242, 138, 92],
        "hook_prefix": "Well-lit opening hook, tight close-up with clear subject centered, ",
    },
    "guofeng_manhua": {
        "id": "guofeng_manhua",
        "name": "国风 AI 漫剧",
        "short": "2D 精致国漫厚涂 · 玄幻光影",
        "desc": "高燃国风漫剧/动态漫质感：细腻勾线与赛璐珞厚涂光影、灵气粒子与戏剧轮廓光、锐利动漫眼神与连贯分镜节奏。",
        "tail_16x9": (
            "High-detail 2D Chinese donghua manhua animated drama frame, refined painterly digital illustration "
            "with crisp ink lineart and luminous cel-shading, dynamic glowing spirit qi particles, expressive anime eyes, "
            "warm-gold and cyan cinematic rim lighting, theatrical anime studio quality, smooth 2D animation motion, "
            "NOT live-action, NOT photorealistic photograph, 16:9 widescreen, no text, no subtitles, no speech bubbles, no comic borders."
        ),
        "tail_9x16": (
            "High-detail 2D Chinese donghua manhua animated drama frame, refined painterly digital illustration "
            "with crisp ink lineart and luminous cel-shading, dynamic glowing spirit qi particles, expressive anime eyes, "
            "warm-gold and cyan cinematic rim lighting, theatrical anime studio quality, smooth 2D animation motion, "
            "NOT live-action, NOT photorealistic photograph, full head visible with headroom, "
            "9:16 vertical, no text, no subtitles, no speech bubbles, no comic borders."
        ),
        "negative": (
            "photorealistic photograph, live-action actor, DSLR photo, real skin pores, western cartoon, "
            "speech bubble, comic panel borders, manga gutter, blurry, low quality, distorted anatomy, "
            "extra limbs, deformed hands, fused fingers, morphing face, text, subtitles, captions, watermark, "
            "logo, jitter, flicker, static frame, cropped head, cut off face, pitch black, muddy shadows"
        ),
        "grade": {
            "eq": "contrast=1.06:brightness=0.03:gamma=1.12:saturation=1.14",
            "colorbalance": "rs=0.01:gs=0.0:bs=0.01:rm=0.01:gm=0.0:bm=0.0:rh=0.025:gh=0.01:bh=-0.01",
            "vignette": "PI/8.5",
        },
        "accent_rgb": [92, 200, 242],
        "hook_prefix": "Dramatic 2D donghua opening hook, dynamic anime close-up with glowing eyes and swirling spirit energy, ",
    },
}

# 转场动画时长映射（xfade transition name -> 秒数）
TRANSITION_DUR = {
    "fade": 0.40,
    "dissolve": 0.45,
    "fadeblack": 0.70,
    "fadewhite": 0.32,
    "wipeleft": 0.45,
    "wiperight": 0.45,
    "slideleft": 0.45,
    "smoothleft": 0.45,
    "circleopen": 0.50,
}

DEFAULT_TAIL = STYLE_PRESETS[DEFAULT_STYLE]["tail_16x9"]

_CACHE = {}

# 场景关键词映射（按课文标题/文本推断电影感外景或内景）
_SETTING_RULES = [
    (("airport", "customs", "passport", "plane", "flight", "pilot"), "a misty airport arrivals hall under cool overhead lights and warm departure glow"),
    (("theatre", "theater", "play", "stage", "cloakroom", "cinema"), "a dim vintage British theatre foyer with marble floors, brass fixtures, and warm velvet lamps"),
    (("train", "station", "platform", "railway"), "a moody European railway platform in drifting mist with warm carriage windows"),
    (("hotel", "lobby", "reception", "room key"), "an upscale boutique hotel lobby at dusk with golden sconces and glossy dark stone"),
    (("restaurant", "cafe", "coffee", "breakfast", "lunch", "dinner", "waiter", "menu", "tea"), "a warm sunlit bistro interior with linen tables, window shafts, and glowing pendant lamps"),
    (("hospital", "doctor", "nurse", "patient", "ill", "medicine"), "a quiet modern hospital corridor with crisp blue-white daylight and warm bedside lamp accents"),
    (("bank", "money", "robber", "police", "prison", "detective", "court", "thief", "steal", "stolen"), "a rain-slicked British street outside classic stonework lit by amber streetlamps and cool night reflections"),
    (("office", "boss", "manager", "secretary", "desk", "typing", "company", "business"), "a sleek glass-walled London office at golden hour with dramatic long shadows across wooden desks"),
    (("school", "teacher", "student", "classroom", "lesson", "exam", "homework"), "a sunlit classic British school corridor with tall arched windows, floating dust motes, and timber floors"),
    (("park", "garden", "tree", "bench", "ice cream", "flower", "grass"), "a leafy London park at golden afternoon with dappled sun rays and cinematic lens bokeh"),
    (("sea", "beach", "ship", "boat", "swim", "ocean", "island", "harbour", "harbor"), "a dramatic coastal harbour at twilight with shimmering slate-blue waves and warm lighthouse glow"),
    (("mountain", "forest", "wood", "village", "countryside", "hill", "puma", "wolf", "bear", "deer"), "misty English countryside woods at dawn with golden backlight cutting through tall pines"),
    (("car", "drive", "driver", "garage", "road", "street", "bridge", "bus", "taxi", "traffic"), "a wet twilight London street with gleaming headlights, brick facades, and rich cinematic reflections"),
    (("shop", "market", "buy", "sell", "dress", "hat", "coat", "shirt", "store", "boutique"), "a stylish boutique interior with dramatic display spotlights, mirrors, and warm timber shelves"),
    (("museum", "gallery", "painting", "statue", "antique", "art"), "a grand quiet museum gallery with skylights casting sharp diagonal beams across polished floors"),
    (("letter", "post", "envelope", "telephone", "phone", "call", "telegram"), "a moody wood-panelled study lit by a green banker lamp and cool blue rain against the window"),
    (("kitchen", "cook", "sofa", "bedroom", "flat", "house", "home", "stairs", "door", "window"), "an atmospheric contemporary London apartment with sheer curtains, warm table lamps, and evening window light"),
]

# 每课独立选角池（按课次确定性轮换，避免相邻课撞脸）
_CAST_POOL = [
    ("a woman in her late twenties with a dark sleek bob in a rust-red wool coat",
     "a silver-haired man in his fifties wearing a charcoal tailored waistcoat"),
    ("a poised man in his early thirties with wavy chestnut hair in a camel trench coat",
     "a sharp-eyed woman in her forties with a low chignon in an emerald silk blouse"),
    ("a young woman in her twenties with long espresso curls in a cream knit sweater",
     "a bearded man in his thirties wearing round tortoiseshell glasses and a navy blazer"),
    ("a charismatic man in his forties with salt-and-pepper hair in a dark olive jacket",
     "a young woman in her late twenties with shoulder-length auburn hair in a burgundy dress"),
    ("a woman in her fifties with short silver hair wearing a slate cashmere cardigan",
     "a lean man in his late twenties with cropped black hair in a mustard turtleneck"),
    ("a woman in her early thirties with a neat ponytail in a tailored black blazer",
     "a gentle older man in his sixties with a trimmed white beard in a tweed overcoat"),
    ("a young man in his mid-twenties with messy dark hair in a denim overshirt",
     "a stylish woman in her early thirties with wavy dark hair in a plum trench coat"),
    ("a confident woman in her thirties wearing amber earrings and an ivory coat",
     "a reserved man in his fifties with steel-grey hair in a dark slate suit"),
]

_SHOT_GRAMMAR = {
    "hook": "Opening hook shot, extreme close-up with tense rack focus",
    "establish": "Wide atmospheric establishing shot, slow motivated dolly-in",
    "two": "Medium two-shot, subtle push-in with dramatic over-light separation",
    "ots": "Tense over-the-shoulder shot, shallow depth of field",
    "close": "Expressive emotional close-up, soft key light and glowing rim",
    "wide": "Wide cinematic pull-back shot, lingering dramatic payoff beat",
    "payoff": "Cinematic pull-back resolution shot, silhouettes balanced against atmospheric light",
}


# ---------------------------------------------------------------- 中文分镜 → 英文画面描述
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
# 中文虚词/助词：不承载画面信息，跳过且不计入未识别
_CN_SKIP = set("的地得了着过把被在是和与就都也还又很太更不没有一上中里外前后时个之而且住起出进来去到向从给让")
_CN_LEX = None


def has_cjk(text):
    """是否含中文：文生视频提示词不允许出现中文（会烧出乱码或直接失效）。"""
    return bool(_CJK_RE.search(str(text or "")))


def _cn_lex():
    global _CN_LEX
    if _CN_LEX is None:
        from cn_lexicon import LEX  # noqa: PLC0415
        # 长词优先，避免「特写」被更短的词切碎
        _CN_LEX = sorted(((cn, en) for cn, en in LEX), key=lambda p: -len(p[0]))
    return _CN_LEX


def cn_to_en(text, limit=14):
    """中文分镜 → 英文画面描述（离线词表，无外网依赖）。

    返回 {"en": 英文描述, "coverage": 中文覆盖率 0~1, "unknown": [未识别片段]}。
    coverage=0 表示一个画面要素都没识别到，调用方应提示用户改写或填英文描述。
    """
    s = re.sub(r"\s+", "", str(text or ""))
    if not s:
        return {"en": "", "coverage": 0.0, "unknown": []}
    total = len(_CJK_RE.findall(s))
    lex = _cn_lex()
    out, unknown = [], []
    i, n = 0, len(s)
    while i < n:
        hit = None
        for cn, en in lex:
            if s.startswith(cn, i):
                hit = (cn, en)
                break
        if hit:
            cn, en = hit
            if not out or out[-1] != en:
                out.append(en)
            i += len(cn)
            continue
        if s[i] in _CN_SKIP:
            i += 1
            continue
        if _CJK_RE.match(s[i]):
            j = i + 1
            while (j < n and _CJK_RE.match(s[j]) and s[j] not in _CN_SKIP
                   and not any(s.startswith(cn, j) for cn, _ in lex)):
                j += 1
            unknown.append(s[i:j])
            i = j
        else:
            i += 1
    lost = sum(len(_CJK_RE.findall(u)) for u in unknown)
    coverage = round(1.0 - lost / float(total), 3) if total else 0.0
    return {"en": ", ".join(out[:limit]), "coverage": coverage, "unknown": unknown[:6]}


def _path(book):
    fn = BOOK_FILES.get(int(book))
    return os.path.join(PROMPT_DIR, fn) if fn else None


def styles_catalog():
    return [
        {
            "id": v["id"],
            "name": v["name"],
            "short": v["short"],
            "desc": v["desc"],
            "accent_rgb": v["accent_rgb"],
        }
        for v in STYLE_PRESETS.values()
    ]


def get_style(style=None):
    key = str(style or DEFAULT_STYLE).strip().lower()
    return STYLE_PRESETS.get(key) or STYLE_PRESETS[DEFAULT_STYLE]


def load(book=1):
    book = int(book)
    if book in _CACHE:
        return _CACHE[book]
    p = _path(book)
    data = {"book": book, "style_tail": DEFAULT_TAIL, "lessons": {}}
    if p and os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        data["lessons"] = {int(k): v for k, v in (data.get("lessons") or {}).items()}
    data.setdefault("style_tail", DEFAULT_TAIL)
    _CACHE[book] = data
    return data


def style_tail(book=1, style=None, aspect="16:9"):
    preset = get_style(style)
    if str(aspect or "16:9").strip() == "9:16":
        return preset["tail_9x16"]
    return preset["tail_16x9"]


def negative_prompt(style=None):
    base = get_style(style)["negative"]
    # 融合每集自动质检回写到 prompt_tuning.json 的额外负向词（避免测试污染，读失败则忽略）
    try:
        tp = os.environ.get("VIDEO_STUDIO_TUNING_FILE") or os.path.join(HERE, "state", "prompt_tuning.json")
        if os.path.exists(tp):
            with open(tp, encoding="utf-8") as f:
                extras = (json.load(f) or {}).get("extra_negative") or []
            seen = {x.strip().lower() for x in base.split(",")}
            add = [str(x).strip() for x in extras if str(x).strip() and str(x).strip().lower() not in seen]
            if add:
                return base + ", " + ", ".join(add[:16])
    except Exception:  # noqa: BLE001
        pass
    return base


def lessons(book=1):
    return sorted(load(book)["lessons"].keys())


def lesson(book, no):
    return load(book)["lessons"].get(int(no))


def _strip_existing_tail(text):
    """去掉旧尾串，避免切换风格时重复拼接。"""
    s = " ".join(str(text or "").split())
    markers = (
        "Cinematic 2K film frame",
        "Cinematic 2K vertical film frame",
        "Shot on ARRI Alexa 35",
        "High-budget modern AI short-drama",
        "High-budget modern vertical AI short-drama",
        "Shot on 35mm film, bright natural light",
        "Cinematic 16:9 film, natural lighting",
        "Photorealistic live-action prestige short drama",
        "Photorealistic live-action prestige vertical short drama",
        "Photorealistic modern Chinese urban short drama",
        "Photorealistic modern Chinese vertical short drama",
    )
    for m in markers:
        idx = s.find(m)
        if idx > 0:
            s = s[:idx].rstrip(" .,;")
    return s.rstrip(".")


def _strip_quotes(text):
    """去掉可能导致 Wan2.2 在画面里烧出乱码字幕的引号台词。"""
    s = str(text or "")
    s = re.sub(r'["“”\']([^"“”\']{2,120})["“”\']', "", s)
    s = re.sub(r"\b(saying|asks?|replies|says)\s*:\s*[^.;]*", "", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip(" ,;.")
    return s


def compose(body, book=1, style=None, aspect="16:9"):
    """画面主体 + 当前风格与画幅尾串。"""
    body = _strip_existing_tail(body)
    if not body:
        return ""
    return "%s. %s" % (body, style_tail(book, style=style, aspect=aspect))


def enhance_prompt(text, shot_kind="two", style=None, aspect="16:9", index=0, total=1):
    """把自由剧本或简短描述润色为电影感 + AI 短剧可执行提示词（纯本地，无外网依赖）。"""
    preset = get_style(style)
    raw = _strip_existing_tail(_strip_quotes(text))
    if not raw:
        return ""
    if has_cjk(raw):
        # 中文必须转成英文画面描述，否则会在画面里烧出乱码或完全失效
        raw = cn_to_en(raw)["en"]
        if not raw:
            return ""
    low = raw.lower()
    has_shot_word = any(
        w in low for w in ("close-up", "medium shot", "two-shot", "wide shot", "over-the-shoulder",
                           "tracking shot", "establishing shot", "low angle", "dolly", "hook")
    )
    if not has_shot_word:
        if index == 0 and total >= 1:
            prefix = preset["hook_prefix"]
        elif index == total - 1 and total >= 3:
            prefix = _SHOT_GRAMMAR["payoff"] + ", "
        else:
            prefix = _SHOT_GRAMMAR.get(shot_kind, _SHOT_GRAMMAR["two"]) + ", "
        raw = prefix + raw[0].lower() + raw[1:] if len(raw) > 1 and raw[0].isupper() and not raw[:2].isupper() else (prefix + raw)
    # 补充光线/运动细节（若原文未提及）
    extras = []
    if not any(w in low for w in ("light", "lamp", "glow", "sun", "shadow", "neon", "rain", "dusk")):
        extras.append("dramatic motivated lighting with subtle atmospheric haze")
    if not any(w in low for w in ("focus", "depth", "bokeh", "grain", "expression", "eyes")):
        extras.append("subtle emotional micro-expressions")
    if extras:
        raw = raw.rstrip(".") + ", " + ", ".join(extras)
    return "%s. %s" % (raw.rstrip("."), style_tail(1, style=style, aspect=aspect))


def infer_setting(text_blob):
    low = str(text_blob or "").lower()
    for keys, setting in _SETTING_RULES:
        if any(k in low for k in keys):
            return setting
    return "an atmospheric contemporary British interior with warm practical lamps and moody evening window light"


def _extract_visual_keywords(lines_text, limit=5):
    """提取适合画面表达的英文关键词，不直接把完整句子丢进文生视频模型。"""
    stop = {
        "the", "and", "for", "that", "this", "with", "from", "have", "were", "what", "when",
        "where", "which", "their", "there", "about", "would", "could", "should", "into",
        "been", "very", "just", "then", "than", "some", "they", "them", "your", "ours",
        "here", "will", "dont", "didnt", "cant", "isnt", "wasnt", "werent", "does", "done",
        "listen", "tape", "answer", "question", "lesson", "please", "thank", "sorry", "excuse",
        "pardon", "said", "says", "asked", "told", "again", "much", "good", "well", "like",
    }
    words = re.findall(r"[a-zA-Z]{4,}", str(lines_text or "").lower())
    seen, out = set(), []
    for w in words:
        if w in stop or w in seen:
            continue
        seen.add(w)
        out.append(w)
        if len(out) >= limit:
            break
    return out


def shots(book, no, style=None, aspect="16:9"):
    """返回已拼装的镜头列表；未设计时返回 None。

    native_audio=True 的课程直接返回完整原生音画提示词（保留 <S>...<E> 与 Audio:），
    不剥离台词标签、不拼接 Wan2.2 尾串。
    """
    it = lesson(book, no)
    if not it:
        return None
    native = bool(it.get("native_audio"))
    out = []
    for s in it.get("shots") or []:
        cov = s.get("covers") or [0, 0]
        item = {
            "i": int(s.get("i", len(out))),
            "shot": s.get("shot") or "two",
            "covers": [int(cov[0]), int(cov[-1])],
            "dur": float(s.get("dur") or (8 if not native else 4.0)),
            "trans": s.get("transition") or "",
            "prompt": s.get("prompt") if native else compose(s.get("prompt"), book, style=style, aspect=aspect),
            "quality": s.get("quality") or "designed",
        }
        if native:
            item.update({
                "frames": int(s.get("frames") or 121),
                "speech": list(s.get("speech") or []),
                "subs": list(s.get("subs") or []),
                "mode": s.get("mode") or ("none" if s.get("is_transition") else "lip"),
                "roles": list(s.get("roles") or []),
                "est_speech": float(s.get("est_speech") or max(1.0, float(s.get("dur") or 3.5) - 0.6)),
                "is_transition": bool(s.get("is_transition")),
                "auto_trim": bool(s.get("auto_trim")),
            })
        out.append(item)
    return out


# ------------------------------------------------------------------ 时间轴

def parse_lrc(path):
    lines = []
    try:
        raw = open(path, encoding="utf-8-sig", errors="replace").read().splitlines()
    except OSError:
        return lines
    for ln in raw:
        m = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)", ln.strip())
        if not m:
            continue
        t = int(m.group(1)) * 60 + float(m.group(2))
        txt = m.group(3).strip()
        if not txt:
            continue
        en, cn = (txt.split(" | ", 1) + [""])[:2] if " | " in txt else (txt, "")
        lines.append({"t": round(t, 2), "en": en.strip(), "cn": cn.strip()})
    return lines


def _norm_hdr(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]+", " ", str(s or "").lower())).strip()


def _is_instruction(en):
    low = _norm_hdr(en)
    return (
        bool(re.match(r"^lesson\s+\d+\b", low))
        or low.startswith("listen to the tape")
        or low.startswith("first listen and then answer")
        or "answer the following question" in low
        or "answer this question" in low
    )


def body_bundle(book, no):
    """提取纯正文台词及音频裁剪起点，严格剔除课次、标题、引导语和听前问句。

    返回: {"lines": [...], "header_lines": [...], "body_start": float}
      - Book 1（72 课）：剔除 Lesson X + 标题 + Listen to the tape... + 听前问句（全部 72 课一致）
      - Book 2（96 课）：剔除前导问句（含 L8/L37 跨行问句及 L25 标题+问句）
      - Book 3（60 课）：剔除 Lesson X + 标题（含 L29/L47/L54 问句式标题）+ 听前问句（保留 L7 正文反问句）
    """
    book = int(book or 3)
    audio_dir = os.path.join(ROOT, {1: "audio", 2: "audio2", 3: "audio3"}.get(book, "audio3"))
    path = os.path.join(audio_dir, "%03d.lrc" % int(no))
    raw = parse_lrc(path)
    if not raw:
        return {"lines": [], "header_lines": [], "body_start": 0.0}

    start_idx = 0
    if book == 1:
        li = next((i for i, ln in enumerate(raw[:6]) if "listen to the tape" in ln["en"].lower()
                   or "first listen" in ln["en"].lower()), -1)
        if li >= 0:
            start_idx = li + 1
            # 跳过紧跟在引导语之后的听前问句（若被拆为两行则延续到 ? 结尾）
            while start_idx < min(len(raw), li + 4):
                txt = raw[start_idx]["en"].strip()
                start_idx += 1
                if txt.endswith("?"):
                    break
        else:
            while start_idx < len(raw) and _is_instruction(raw[start_idx]["en"]):
                start_idx += 1
            if start_idx < len(raw) and raw[start_idx]["en"].strip().endswith("?"):
                start_idx += 1
    elif book == 2:
        while start_idx < min(len(raw), 4) and _is_instruction(raw[start_idx]["en"]):
            start_idx += 1
        if start_idx < len(raw):
            t0 = raw[start_idx]["en"].strip()
            t1 = raw[start_idx + 1]["en"].strip() if start_idx + 1 < len(raw) else ""
            if t0.endswith("?") and t1.endswith("?"):
                # 例：L25 行0为问句式标题 "Do they speak English?"，行1为听前问句
                start_idx += 2
            elif not t0.endswith("?") and t1.endswith("?"):
                # 例：L8/L37 听前问句被拆成两行
                start_idx += 2
            elif t0.endswith("?"):
                start_idx += 1
    else:  # book == 3
        if re.match(r"^lesson\s+\d+\b", raw[0]["en"].strip(), re.I):
            # 第3册全部 60 课固定结构：[0] Lesson X  [1] 标题  [2] 听前问句  [3+] 正文
            start_idx = min(3, len(raw))
            if (start_idx > 2 and not raw[start_idx - 1]["en"].strip().endswith("?")
                    and start_idx < len(raw) and raw[start_idx]["en"].strip().endswith("?")):
                start_idx += 1
        else:
            while start_idx < min(len(raw), 4) and _is_instruction(raw[start_idx]["en"]):
                start_idx += 1
            if start_idx < len(raw) and raw[start_idx]["en"].strip().endswith("?"):
                start_idx += 1

    # 兜底：避免误删全部内容
    if start_idx >= len(raw):
        start_idx = 0

    header_lines = raw[:start_idx]
    body = raw[start_idx:]
    # 留 0.15s 气口缓冲，同时严格保证不切回上一条问句/标题结尾
    body_start = max(0.0, body[0]["t"] - 0.15) if start_idx > 0 and body else 0.0
    if header_lines and body_start < header_lines[-1]["t"] + 0.35:
        body_start = max(0.0, body[0]["t"] - 0.05)

    # 单独抽出听前听力问题（绝不含 Lesson X、课文标题或 Listen to the tape...）
    if book == 1:
        li = next((i for i, h in enumerate(header_lines)
                   if "listen to the tape" in h["en"].lower() or "first listen" in h["en"].lower()), -1)
        qlines = header_lines[li + 1:] if li >= 0 else header_lines[-1:]
    elif book == 2:
        if (len(header_lines) >= 2 and header_lines[0]["en"].strip().endswith("?")
                and header_lines[1]["en"].strip().endswith("?")):
            qlines = header_lines[1:]
        else:
            qlines = header_lines
    else:
        qlines = header_lines[2:] if len(header_lines) >= 3 else header_lines[-1:]

    question = None
    if qlines:
        q_text = " ".join(x["en"].strip() for x in qlines if x["en"].strip()).strip()
        q_cn = " ".join(x.get("cn", "").strip() for x in qlines if x.get("cn", "").strip()).strip()
        q_start = max(0.0, qlines[0]["t"] - 0.12)
        q_end = body_start if body_start > q_start + 0.5 else (qlines[-1]["t"] + 3.0)
        q_dur = max(0.8, q_end - q_start)
        if q_text:
            question = {
                "text": q_text,
                "cn": q_cn,
                "start": round(q_start, 2),
                "end": round(q_end, 2),
                "dur": round(q_dur, 2),
            }
    return {"lines": body, "header_lines": header_lines, "body_start": round(body_start, 2), "question": question}


def trailer_prompt(book, no, lines=None, style=None, aspect="16:9"):
    """生成电影预告片式冷开场镜头提示词（优先使用本课专属高张力预告画面，与正片同人物同场景）。"""
    style_id = get_style(style)["id"]
    it = lesson(book, no) or {}
    custom = str(it.get("trailer") or "").strip()
    if custom:
        if it.get("native_audio"):
            return custom
        return compose(custom, book=book, style=style_id, aspect=aspect)
    lines = lines if lines is not None else dialogue_lines(book, no)
    blob = " ".join(ln["en"] for ln in (lines or [])[:16])
    setting = infer_setting(blob)
    kws = _extract_visual_keywords(blob, limit=4)
    cue = ("key mysterious details of " + ", ".join(kws)) if kws else "a telltale prop catching a razor glint of light"
    if style_id == "cinema":
        body = (
            "Theatrical feature-film teaser trailer opening, sweeping anamorphic crane shot descending into %s, "
            "towering volumetric shafts of golden-and-slate light through drifting haze, %s, "
            "moody deep shadows, a solitary silhouette pausing on the threshold building quiet dread and mystery, "
            "awe-inspiring cinema atmosphere"
            % (setting, cue)
        )
    elif style_id == "short_drama":
        body = (
            "Explosive high-budget AI short-drama teaser opening, gripping hook shot in slow motion inside %s, "
            "dramatic rack focus onto %s, glowing edge rim light and pulsing deep shadows, "
            "a character turning sharply with urgent mystery and unspoken tension in their eyes"
            % (setting, cue)
        )
    else:
        body = (
            "High-concept movie trailer cold open, dramatic slow-motion tracking shot plunging through %s, "
            "intense rim light slicing through drifting haze, %s, "
            "an enigmatic figure turning toward the camera in suspenseful half-shadow, "
            "breathtaking theatrical scale and rising dramatic tension"
            % (setting, cue)
        )
    return compose(body, book=book, style=style_id, aspect=aspect)


def dialogue_lines(book, no):
    """仅返回课文正文台词行（不含课次、标题、引导语、听前问句）。"""
    return body_bundle(book, no)["lines"]


def _allocate_durations(weights, total, min_d=2.2, max_d=6.5):
    """按权重把 total 秒分配给各镜头，带上下限水填分配，总和严格等于 total。"""
    n = len(weights)
    if n == 0:
        return []
    min_d = min(min_d, total / n)
    max_d = max(min_d, min(max_d, total / n * 1.8))
    fixed = [False] * n
    ds = [0.0] * n
    for _ in range(n + 2):
        rem_idx = [i for i in range(n) if not fixed[i]]
        if not rem_idx:
            break
        wsum = sum(max(0.1, weights[i]) for i in rem_idx)
        budget = max(0.0, total - sum(ds[i] for i in range(n) if fixed[i]))
        changed = False
        for i in rem_idx:
            v = budget * (max(0.1, weights[i]) / wsum)
            if v < min_d:
                ds[i] = min_d
                fixed[i] = True
                changed = True
            elif v > max_d:
                ds[i] = max_d
                fixed[i] = True
                changed = True
        if not changed:
            for i in rem_idx:
                ds[i] = budget * (max(0.1, weights[i]) / wsum)
            break
    # 舍入并微调使总和精确等于 total（两位小数）
    out = [round(max(0.5, d), 2) for d in ds]
    diff = round(round(total, 2) - sum(out), 2)
    out[-1] = round(max(0.8, out[-1] + diff), 2)
    diff2 = round(round(total, 2) - sum(out), 2)
    if diff2:
        out[0] = round(max(0.8, out[0] + diff2), 2)
    return out


def timeline(book, no, style=None, aspect="16:9", audio_start=None, audio_dur=None):
    """把导演重排后的短剧镜头序列铺到课文正文音频时间轴上。

    新版（lesson 带 directed=True）：镜头顺序就是戏剧播放顺序，不按 covers 原文行号定位；
    各镜时长按戏剧权重分配并精确铺满正文音频时长；附带 trans_out（与下一镜的转场动画类型）。
    """
    bundle = body_bundle(book, no)
    lines = bundle["lines"]
    sh = shots(book, no, style=style, aspect=aspect)
    if not sh or (not lines and not (lesson(book, no) or {}).get("native_audio")):
        return None
    it = lesson(book, no) or {}

    if it.get("native_audio"):
        # 原生音画：时长由模型自配音口播决定，与本地课文 MP3 解耦，按每镜自带 dur 顺序硬切拼接
        out = []
        cur = 0.0
        for k, s in enumerate(sh):
            dur = max(1.5, round(float(s.get("dur") or 3.6), 2))
            start = round(cur, 2)
            end = round(start + dur, 2)
            cur = end
            is_tr = bool(s.get("is_transition")) or s.get("mode") == "none"
            subs = [] if is_tr else list(s.get("subs") or [])
            # 镜头内部字幕按台词权重铺在口播窗口内
            win_end = min(end - 0.05, start + 0.18 + float(s.get("est_speech") or dur - 0.6))
            win_end = max(start + 0.4, win_end)
            win_start = min(win_end - 0.3, start + 0.15)
            weights = [max(1.0, float(x.get("w") or 4)) for x in subs]
            tot_w = sum(weights) or 1.0
            sub_items = []
            acc = win_start
            for j, sub in enumerate(subs):
                seg = (win_end - win_start) * (weights[j] / tot_w)
                nxt = win_end if j + 1 == len(subs) else min(win_end, acc + seg)
                sub_items.append({
                    "start": round(acc, 2), "end": round(max(acc + 0.3, nxt), 2),
                    "en": sub.get("en") or "", "cn": "",
                })
                acc = nxt
            trans = s.get("trans") or ""
            if trans not in TRANSITION_DUR:
                trans = ""
            if k + 1 == len(sh):
                trans = ""
            out.append({
                "i": k, "shot": s["shot"], "prompt": s["prompt"],
                "start": start, "end": end, "dur": round(end - start, 2),
                "frames": int(s.get("frames") or 121),
                "lines": [] if is_tr else [x.get("en") or "" for x in subs],
                "sub_items": sub_items,
                "speech": [] if is_tr else list(s.get("speech") or []),
                "mode": "none" if is_tr else s.get("mode"),
                "is_transition": is_tr,
                "trans_out": trans,
            })
        return out

    offset = bundle["body_start"] if audio_start is None else float(audio_start)
    rel_end = float(audio_dur) if audio_dur and audio_dur > 0 else max(1.0, (lines[-1]["t"] - offset) + 4.0)

    if it.get("directed"):
        weights = []
        for s in sh:
            w = float(s.get("dur") or 0)
            if w <= 0:
                w = {"close": 3.0, "ots": 3.2, "hook": 3.0, "two": 4.0, "wide": 4.2, "payoff": 4.2}.get(s["shot"], 3.4)
            weights.append(w)
        ds = _allocate_durations(weights, rel_end)
        out = []
        cur = 0.0
        for k, s in enumerate(sh):
            a, b = s["covers"]
            a = max(0, min(a, len(lines) - 1))
            b = max(a, min(b, len(lines) - 1))
            start = cur
            end = rel_end if k + 1 == len(sh) else round(cur + ds[k], 2)
            d = round(end - start, 2)
            cur = end
            trans = "" if k + 1 == len(sh) else (s.get("trans") or "fade")
            if trans not in TRANSITION_DUR:
                trans = "fade" if trans else ""
            out.append({
                "i": k, "shot": s["shot"], "prompt": s["prompt"],
                "start": round(start, 2), "end": round(end, 2), "dur": d,
                "lines": [lines[j]["en"] for j in range(a, b + 1)],
                "trans_out": trans,
            })
        return out

    out = []
    for k, s in enumerate(sh):
        a, b = s["covers"]
        a = max(0, min(a, len(lines) - 1))
        b = max(a, min(b, len(lines) - 1))
        start = 0.0 if k == 0 else max(0.0, lines[a]["t"] - offset)
        if k + 1 < len(sh):
            nxt = sh[k + 1]["covers"][0]
            nxt = max(0, min(nxt, len(lines) - 1))
            end = max(start + 1.0, lines[nxt]["t"] - offset)
        else:
            end = max(start + 1.0, rel_end)
        out.append({
            "i": k, "shot": s["shot"], "prompt": s["prompt"],
            "start": round(start, 2), "end": round(end, 2), "dur": round(end - start, 2),
            "lines": [lines[j]["en"] for j in range(a, b + 1)],
            "trans_out": "",
        })
    return out


# ------------------------------------------------------------------ 自动档（电影感 + AI 短剧）

def auto_lesson(book, no, lines=None, setting=None, cast=None, style=None, aspect="16:9", title_en=""):
    """未手工设计的课：根据课次与内容自动编排 5 镜电影感 + AI 短剧分镜（quality=auto）。"""
    lines = lines or dialogue_lines(book, no)
    if not lines:
        return None
    full_text = (title_en + " " + " ".join(ln["en"] for ln in lines[:18])).strip()
    inferred_setting = setting or infer_setting(full_text)
    lead_a, lead_b = _CAST_POOL[(int(no) + int(book) * 3) % len(_CAST_POOL)]
    if cast:
        two_cast = cast
        single_a = cast
        single_b = cast
    else:
        two_cast = "%s and %s" % (lead_a, lead_b)
        single_a = lead_a
        single_b = lead_b

    n = len(lines)
    groups = [lines[i * n // 5:(i + 1) * n // 5] or lines[min(i, n - 1):min(i, n - 1) + 1] for i in range(5)]
    kws = [_extract_visual_keywords(" ".join(g["en"] for g in grp), limit=3) for grp in groups]

    def motif(i, fallback):
        return ("featuring visual cues of " + ", ".join(kws[i])) if kws[i] else fallback

    preset = get_style(style)
    bodies = [
        ("establish", "%s%s, %s; dust motes drifting across shafts of dramatic light, tense opening beat."
         % (preset["hook_prefix"], inferred_setting, motif(0, "a key prop catching a sharp glint of warm light"))),
        ("two", "Medium two-shot with slow dolly-in, %s face each other in %s, exchanging a charged moment %s; rim light separating them from moody shadow."
         % (two_cast, inferred_setting, motif(1, "with expressive body language"))),
        ("ots", "Tense over-the-shoulder shot from behind %s, focusing on %s reacting with subtle hesitation and sharp eyes; %s, rich foreground bokeh."
         % (single_b, single_a, motif(2, "holding a telling glance"))),
        ("close", "Emotional close-up on %s, subtle eyebrow shift and knowing micro-expression, soft sculpted window light and glowing rim edge; %s."
         % (single_b, inferred_setting)),
        ("wide", "Wide cinematic pull-back shot, %s inside %s as the tension resolves into a lingering dramatic ending beat, atmospheric backlight and deep shadows."
         % (two_cast, inferred_setting)),
    ]
    out = []
    for i, (kind, body) in enumerate(bodies):
        cov_a = i * n // 5
        cov_b = max(cov_a, (i + 1) * n // 5 - 1)
        out.append({
            "i": i, "shot": kind, "covers": [cov_a, cov_b],
            "dur": 8.0, "prompt": compose(body, book, style=style, aspect=aspect), "quality": "auto",
        })
    return out


def validate(book=1):
    """结构自检：镜头 i 连续、参考 covers 在台词范围内、预告片与提示词非空无中文、转场类型合法。"""
    errs = []
    path = _path(book)
    # 数据文件缺失必须报错：以前直接返回 {"ok": true, "lessons": 0}，会让 CI/自检误判为通过
    if path and not os.path.exists(path):
        return {"ok": False, "lessons": 0,
                "errors": ["提示词数据缺失：%s（先运行 build_story_av_b1.py 生成）" % path]}
    data = load(book)
    if not data["lessons"]:
        return {"ok": False, "lessons": 0, "errors": ["提示词数据为空：%s" % (path or "内置默认")]}
    for no, it in sorted(data["lessons"].items()):
        lines = dialogue_lines(book, no)
        sh = it.get("shots") or []
        if not sh:
            errs.append("L%d: 无镜头" % no)
            continue
        if it.get("directed") and not (it.get("trailer") or "").strip():
            errs.append("L%d: 缺少专属 trailer 预告片提示词" % no)
        for k, s in enumerate(sh):
            if s.get("i") != k:
                errs.append("L%d shot%d: i 不连续" % (no, k))
            cov = s.get("covers") or []
            if len(cov) != 2 or cov[0] > cov[1]:
                errs.append("L%d shot%d: covers 非法 %s" % (no, k, cov))
            elif lines and (cov[0] < 0 or cov[1] >= len(lines)):
                errs.append("L%d shot%d: covers 超出台词行数 %d" % (no, k, len(lines)))
            if re.search(r"[\u4e00-\u9fff]", s.get("prompt") or ""):
                errs.append("L%d shot%d: 提示词含中文" % (no, k))
            native = bool(it.get("native_audio"))
            native_dub = bool(it.get("native_dub"))
            if not native and ('"' in (s.get("prompt") or "") or '"' in (it.get("trailer") or "")) and not native_dub:
                errs.append("L%d shot%d: 提示词含英文双引号" % (no, k))
            if not (s.get("prompt") or "").strip():
                errs.append("L%d shot%d: 提示词为空" % (no, k))
            if native_dub:
                p = s.get("prompt") or ""
                if "Audio:" not in p:
                    errs.append("L%d shot%d: 缺少 Audio: 环境音效描述" % (no, k))
                if "<S>" in p:
                    errs.append("L%d shot%d: native_dub 提示词不应包含 <S> 模型人声标签" % (no, k))
                if not (s.get("dub_items") and s.get("subs")):
                    errs.append("L%d shot%d: native_dub 缺少配音或字幕时间" % (no, k))
                if not (1.2 <= float(s.get("dur") or 0) <= 7.8):
                    errs.append("L%d shot%d: native_dub dur 超出合理区间 %s" % (no, k, s.get("dur")))
                # 原文顺序无缝覆盖：每镜 covers 必须紧接着上一镜末尾
                if k == 0 and int(cov[0]) != 0:
                    errs.append("L%d: native_dub 首镜未从第 0 句开始" % no)
                if k > 0 and int(cov[0]) != int(sh[k - 1].get("covers", [-1, -1])[-1]) + 1:
                    errs.append("L%d shot%d: native_dub 正文行号不连续 covers=%s" % (no, k, cov))
            elif native:
                p = s.get("prompt") or ""
                sp_list = s.get("speech") or []
                if p.count("<S>") != p.count("<E>") or p.count("<S>") != len(sp_list):
                    errs.append("L%d shot%d: <S>/<E> 标签与 speech 数不匹配" % (no, k))
                if not ("Audio:" in p or ("<AUDCAP>" in p and "<ENDAUDCAP>" in p)):
                    errs.append("L%d shot%d: 缺少 Audio: 或 <AUDCAP> 音效描述" % (no, k))
                if not (1.5 <= float(s.get("dur") or 0) <= 5.05):
                    errs.append("L%d shot%d: native dur 超出 1.5~5.05 秒 %s" % (no, k, s.get("dur")))
            tr = s.get("transition") or ""
            if tr and tr not in TRANSITION_DUR:
                errs.append("L%d shot%d: 未知转场 %s" % (no, k, tr))
        if (not it.get("directed") or it.get("native_dub")) and lines and sh[-1]["covers"][1] < len(lines) - 1:
            errs.append("L%d: 末镜未覆盖到最后一句（%d/%d）" % (no, sh[-1]["covers"][1], len(lines) - 1))
    return {"ok": not errs, "errors": errs, "lessons": len(data["lessons"])}


if __name__ == "__main__":
    rep = validate(1)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
