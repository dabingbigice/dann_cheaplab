# -*- coding: utf-8 -*-
"""通用短剧数据模型与本地存储（Project -> Assets[Character/Scene/Prop] -> Episode -> Shot）。

参考 chatfire-AI/huobao-drama 与 Forget-C/Jellyfish 的关系型实体设计，
使用本地 JSON + 原子写入 + 线程锁实现，零外部数据库依赖、零 NCE 业务耦合。

目录：kaggle-studio/state/dramas/projects.json（可用 VIDEO_STUDIO_DRAMA_DIR 覆盖）
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid

import drama_prompts as DP
import prompt_lib as P

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.join(HERE, "state", "dramas")
_LOCK = threading.RLock()


def _store_path():
    d = os.environ.get("VIDEO_STUDIO_DRAMA_DIR") or DEFAULT_DIR
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "projects.json")


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _uid(prefix):
    return "%s_%s" % (prefix, uuid.uuid4().hex[:8])


def _load_raw():
    p = _store_path()
    if not os.path.exists(p):
        data = {"version": 1, "projects": _seed_projects()}
        _save_raw(data)
        return data
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and isinstance(d.get("projects"), list):
            return d
    except (OSError, ValueError):
        pass
    return {"version": 1, "projects": []}


def _save_raw(data):
    p = _store_path()
    d = os.path.dirname(p)
    os.makedirs(d, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=d, prefix=".drama-", suffix=".tmp", delete=False) as f:
            tmp = f.name
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _seed_projects():
    """内置 2 部通用爆款短剧示范项目（不含任何新概念课文业务）。"""
    now = _now()
    # 示范 1：都市豪门反转（9:16 竖屏 · 5 镜黄金钩子）
    p1_id = "proj_rainy_reckoning"
    c1, c2 = "char_linwan", "char_luchen"
    sc1, sc2 = "sc_boardroom", "sc_corridor"
    pr1 = "prop_contract"
    p1 = {
        "id": p1_id,
        "title": "雨夜摊牌：董事局反转",
        "genre": "urban_ceo",
        "logline": "隐忍三年的前首席法务在雨夜董事局甩出股权转让底牌，当场逆转局面。",
        "aspect": "9:16",
        "style": "cn_drama",
        "engine": "wan22",
        "letterbox": False,
        "tts_enabled": True,
        "tts_voice": "zh-CN-XiaoxiaoNeural",
        "tts_rate": "+2%",
        "bgm_enabled": True,
        "bgm_mood": "tension",
        "created_at": now,
        "updated_at": now,
        "assets": {
            "characters": [
                {
                    "id": c1, "name": "林晚", "role": "女主 / 前首席法务", "gender": "female", "age": "27",
                    "appearance_en": "a poised 27-year-old Chinese woman with sleek black hair in a low ponytail, tailored ivory blazer over a dark silk top, subtle pearl earrings, calm determined eyes",
                    "voice_id": "zh-CN-XiaoxiaoNeural", "ref_image": "",
                },
                {
                    "id": c2, "name": "陆沉", "role": "男主 / 执行董事", "gender": "male", "age": "30",
                    "appearance_en": "a sharp 30-year-old Chinese man with neat short black hair, charcoal tailored suit and crisp white shirt, dark silk tie, intense brooding gaze",
                    "voice_id": "zh-CN-YunxiNeural", "ref_image": "",
                },
            ],
            "scenes": [
                {
                    "id": sc1, "name": "顶层董事局",
                    "location_en": "a sleek modern Chinese high-rise boardroom with floor-to-ceiling windows streaked by city night rain and a dark glass conference table",
                    "lighting_en": "cool white overhead practical light mixed with warm amber rim light reflecting off wet glass",
                    "mood_en": "high-stakes corporate tension, cinematic shallow depth of field",
                },
                {
                    "id": sc2, "name": "雨夜走廊",
                    "location_en": "a dim modern office corridor with marble reflections and tall glass panes overlooking neon rain",
                    "lighting_en": "cool slate-blue window glow contrasted against warm golden wall sconces",
                    "mood_en": "moody neo-noir stillness before confrontation",
                },
            ],
            "props": [
                {"id": pr1, "name": "股权转让书",
                 "desc_en": "a thick matte-black leather folder containing a red-stamped equity transfer contract"},
            ],
        },
        "episodes": [
            {
                "id": "ep_rr_01",
                "ep_no": 1,
                "title": "第1集 · 这份合同今天作废",
                "hook_text": "这份合同，今天作废。",
                "cliffhanger": "下一集：真正的幕后股东现身。",
                "status": "draft",
                "last_job_id": "",
                "mp4": "",
                "created_at": now,
                "updated_at": now,
                "shots": [
                    {
                        "id": "sh_rr_01", "shot_type": "hook", "dur": 2.6,
                        "action_cn": "特写一只手把黑色股权文件夹狠狠拍在玻璃桌面上，陆沉的手瞬间僵在半空",
                        "action_en": "a woman's hand slams a thick matte-black leather contract folder onto the glossy glass table while a man's hand freezes mid-reach",
                        "dialogue": "", "speaker_id": "", "scene_id": sc1,
                        "character_ids": [c1, c2], "prop_ids": [pr1],
                        "camera_move": "whip_pan", "camera_speed": "fast", "camera_amp": "small",
                        "sfx": "sharp leather folder slam on glass, rain outside, single deep sub-bass drum hit",
                        "transition": "",
                    },
                    {
                        "id": "sh_rr_02", "shot_type": "closeup", "dur": 3.0,
                        "action_cn": "林晚微微抬头，眼神冰冷坚定，直视桌对面",
                        "action_en": "the poised woman lifts her chin calmly, eyes piercing and resolute across the table",
                        "dialogue": "这份合同，今天作废。", "speaker_id": c1, "scene_id": sc1,
                        "character_ids": [c1], "prop_ids": [],
                        "camera_move": "push_in", "camera_speed": "fast", "camera_amp": "small",
                        "sfx": "room murmur cutting out, rising tense string swell",
                        "transition": "",
                    },
                    {
                        "id": "sh_rr_03", "shot_type": "reaction", "dur": 2.8,
                        "action_cn": "陆沉瞳孔骤缩，咬紧牙关，脸色一沉",
                        "action_en": "the man's brows lift in sudden shock then tighten, jaw clenching as he leans back slightly",
                        "dialogue": "林晚，你敢当众撕破脸？", "speaker_id": c2, "scene_id": sc1,
                        "character_ids": [c2], "prop_ids": [],
                        "camera_move": "handheld", "camera_speed": "medium", "camera_amp": "small",
                        "sfx": "chair creaking, sharp breath, low ticking percussion",
                        "transition": "",
                    },
                    {
                        "id": "sh_rr_04", "shot_type": "ots", "dur": 3.4,
                        "action_cn": "过肩镜头，林晚冷静翻开股权转让书推向陆沉",
                        "action_en": "over-the-shoulder shot as she flips open the red-stamped contract and slides it firmly across the dark glass table",
                        "dialogue": "三年前的账，今天一笔算清。", "speaker_id": c1, "scene_id": sc1,
                        "character_ids": [c1, c2], "prop_ids": [pr1],
                        "camera_move": "pan_right", "camera_speed": "slow", "camera_amp": "small",
                        "sfx": "crisp paper slide across glass, distant thunder rumble",
                        "transition": "fadeblack",
                    },
                    {
                        "id": "sh_rr_05", "shot_type": "payoff", "dur": 3.8,
                        "action_cn": "拉远定格，落地窗外暴雨霓虹闪烁，两人隔桌冷暖对峙",
                        "action_en": "both figures hold a razor-tense stare across the reflective table as neon rain streaks down towering windows behind them",
                        "dialogue": "现在，轮到董事会投票了。", "speaker_id": c1, "scene_id": sc1,
                        "character_ids": [c1, c2], "prop_ids": [pr1],
                        "camera_move": "pull_out", "camera_speed": "slow", "camera_amp": "small",
                        "sfx": "deep resolving cinematic boom, lingering minor string chord, steady rain",
                        "transition": "fade",
                    },
                ],
            }
        ],
    }

    # 示范 2：悬疑午夜来信（16:9 横屏电影感 · 4 镜）
    p2_id = "proj_midnight_tape"
    c3, c4 = "char_shenmu", "char_guyan"
    sc3 = "sc_apt_door"
    pr2 = "prop_recorder"
    p2 = {
        "id": p2_id,
        "title": "午夜录音笔",
        "genre": "suspense",
        "logline": "失踪案三周年夜，门缝下塞进一支录音笔，里面的声音竟然属于已经“去世”的他。",
        "aspect": "16:9",
        "style": "cinema_drama",
        "engine": "minimax_h3",
        "letterbox": True,
        "tts_enabled": True,
        "tts_voice": "zh-CN-YunjianNeural",
        "tts_rate": "-4%",
        "bgm_enabled": True,
        "bgm_mood": "noir",
        "created_at": now,
        "updated_at": now,
        "assets": {
            "characters": [
                {
                    "id": c3, "name": "沈暮", "role": "女记者", "gender": "female", "age": "28",
                    "appearance_en": "a sharp-eyed 28-year-old Chinese female investigative reporter with shoulder-length dark hair, camel trench coat over a black turtleneck",
                    "voice_id": "zh-CN-XiaoyiNeural", "ref_image": "",
                },
                {
                    "id": c4, "name": "顾言", "role": "神秘来客", "gender": "male", "age": "32",
                    "appearance_en": "a weary 32-year-old Chinese man with damp dark hair, dark navy wool overcoat, shadowed intense eyes",
                    "voice_id": "zh-CN-YunjianNeural", "ref_image": "",
                },
            ],
            "scenes": [
                {
                    "id": sc3, "name": "老旧公寓走廊",
                    "location_en": "a narrow moody apartment hallway at midnight with peeling plaster walls, flickering ceiling tube, and rain tapping a stairwell window",
                    "lighting_en": "cold fluorescent overhead light cutting against warm amber light spilling from a cracked doorway",
                    "mood_en": "claustrophobic suspense, 35mm neo-noir film grain",
                },
            ],
            "props": [
                {"id": pr2, "name": "金属录音笔", "desc_en": "a scratched silver metal voice recorder with a tiny blinking red LED"},
            ],
        },
        "episodes": [
            {
                "id": "ep_mt_01",
                "ep_no": 1,
                "title": "第1集 · 死去三年的声音",
                "hook_text": "这支录音笔，昨晚就该毁掉。",
                "cliffhanger": "下一集：录音第 47 秒到底说了什么？",
                "status": "draft",
                "last_job_id": "",
                "mp4": "",
                "created_at": now,
                "updated_at": now,
                "shots": [
                    {
                        "id": "sh_mt_01", "shot_type": "hook", "dur": 2.6,
                        "action_cn": "大特写，金属录音笔红灯闪烁，在木地板上停住",
                        "action_en": "macro extreme close-up of a scratched silver voice recorder sliding across worn wood floorboards as its red LED blinks sharply",
                        "dialogue": "", "speaker_id": "", "scene_id": sc3,
                        "character_ids": [], "prop_ids": [pr2],
                        "camera_move": "push_in", "camera_speed": "fast", "camera_amp": "small",
                        "sfx": "metallic scrape on wood, electronic beep, low sub-bass thrum",
                        "transition": "",
                    },
                    {
                        "id": "sh_mt_02", "shot_type": "closeup", "dur": 3.2,
                        "action_cn": "沈暮弯腰捡起录音笔，脸色骤变",
                        "action_en": "the female reporter lifts the recorder toward the dim doorway light, eyes widening in disbelief",
                        "dialogue": "这声音……怎么可能是他？", "speaker_id": c3, "scene_id": sc3,
                        "character_ids": [c3], "prop_ids": [pr2],
                        "camera_move": "push_in", "camera_speed": "slow", "camera_amp": "small",
                        "sfx": "soft tape click, muffled voice playback hiss, eerie drone",
                        "transition": "",
                    },
                    {
                        "id": "sh_mt_03", "shot_type": "reaction", "dur": 3.2,
                        "action_cn": "阴影里顾言走出一半，神色冷峻",
                        "action_en": "the man in the wet navy overcoat steps halfway out of deep corridor shadow, rainwater gleaming on his shoulders",
                        "dialogue": "别按下一段，你还没准备好。", "speaker_id": c4, "scene_id": sc3,
                        "character_ids": [c4], "prop_ids": [],
                        "camera_move": "tilt_up", "camera_speed": "slow", "camera_amp": "small",
                        "sfx": "slow footsteps on tile, distant rain, muted brass swell",
                        "transition": "",
                    },
                    {
                        "id": "sh_mt_04", "shot_type": "payoff", "dur": 3.8,
                        "action_cn": "拉远，走廊灯闪烁一瞬，两人隔着昏黄门光沉默对峙",
                        "action_en": "wide corridor pull-back as the overhead fluorescent tube flickers once, leaving both silhouettes divided by amber doorway light",
                        "dialogue": "你到底是谁？", "speaker_id": c3, "scene_id": sc3,
                        "character_ids": [c3, c4], "prop_ids": [pr2],
                        "camera_move": "pull_out", "camera_speed": "slow", "camera_amp": "small",
                        "sfx": "fluorescent buzz, sharp sting chord fading into rain",
                        "transition": "fade",
                    },
                ],
            }
        ],
    }
    return [p1, p2]


def _find_project(data, project_id):
    return next((p for p in data["projects"] if p.get("id") == project_id), None)


def _find_episode(project, episode_id):
    if not project:
        return None
    return next((e for e in (project.get("episodes") or []) if e.get("id") == episode_id), None)


# ------------------------------------------------------------------ 对外 CRUD

def list_projects():
    with _LOCK:
        data = _load_raw()
        out = []
        for p in data["projects"]:
            eps = p.get("episodes") or []
            out.append({
                "id": p["id"],
                "title": p.get("title") or "",
                "genre": p.get("genre") or "urban_ceo",
                "logline": p.get("logline") or "",
                "aspect": p.get("aspect") or "9:16",
                "style": p.get("style") or P.DEFAULT_STYLE,
                "engine": p.get("engine") or "wan22",
                "letterbox": bool(p.get("letterbox", False)),
                "tts_enabled": p.get("tts_enabled", True),
                "tts_voice": p.get("tts_voice") or "",
                "tts_rate": p.get("tts_rate") or "",
                "bgm_enabled": p.get("bgm_enabled", True),
                "bgm_mood": p.get("bgm_mood") or "tension",
                "counts": {
                    "characters": len((p.get("assets") or {}).get("characters") or []),
                    "scenes": len((p.get("assets") or {}).get("scenes") or []),
                    "props": len((p.get("assets") or {}).get("props") or []),
                    "episodes": len(eps),
                    "shots": sum(len(e.get("shots") or []) for e in eps),
                },
                "updated_at": p.get("updated_at") or "",
            })
        return out


def get_project(project_id):
    with _LOCK:
        data = _load_raw()
        p = _find_project(data, project_id)
        return json.loads(json.dumps(p)) if p else None


def get_episode(project_id, episode_id):
    with _LOCK:
        data = _load_raw()
        p = _find_project(data, project_id)
        e = _find_episode(p, episode_id)
        if not p or not e:
            return None, None
        return json.loads(json.dumps(p)), json.loads(json.dumps(e))


def create_project(payload):
    payload = dict(payload or {})
    title = str(payload.get("title") or "").strip()[:60]
    if not title:
        raise ValueError("请填写剧集标题")
    genre = str(payload.get("genre") or "urban_ceo").strip()
    aspect = "16:9" if str(payload.get("aspect") or "9:16").strip() == "16:9" else "9:16"
    style = P.get_style(payload.get("style") or "cn_drama")["id"]
    engine = str(payload.get("engine") or "wan22").strip().lower()
    if engine not in ("wan22", "kandinsky6", "minimax_h3", "minimax_h3_medium"):
        engine = "wan22"
    now = _now()
    proj = {
        "id": _uid("proj"),
        "title": title,
        "genre": genre,
        "logline": str(payload.get("logline") or "").strip()[:300],
        "aspect": aspect,
        "style": style,
        "engine": engine,
        "letterbox": bool(payload.get("letterbox", False)) if aspect == "16:9" else False,
        "tts_enabled": bool(payload.get("tts_enabled", True)),
        "tts_voice": str(payload.get("tts_voice") or "zh-CN-XiaoxiaoNeural").strip(),
        "tts_rate": str(payload.get("tts_rate") or "+0%").strip(),
        "bgm_enabled": bool(payload.get("bgm_enabled", True)),
        "bgm_mood": str(payload.get("bgm_mood") or "tension").strip(),
        "created_at": now,
        "updated_at": now,
        "assets": {"characters": [], "scenes": [], "props": []},
        "episodes": [],
    }

    # 若传了 idea（一句话灵感），自动生成角色/场景/第1集分镜（支持可选 LLM，离线稳健兜底）
    idea = str(payload.get("idea") or payload.get("logline") or "").strip()
    if payload.get("auto_storyboard", bool(idea)):
        gen = DP.generate_storyboard_from_idea(
            idea or title, genre=genre, aspect=aspect, style=style,
            n_shots=int(payload.get("n_shots") or 5),
            use_llm=bool(payload.get("use_llm", True)),
        )
        c_ids, s_ids = [], []
        for idx, c in enumerate(gen.get("characters") or []):
            cid = _uid("char")
            c_ids.append(cid)
            proj["assets"]["characters"].append({
                "id": cid,
                "name": str(c.get("name") or ("角色%d" % (idx + 1)))[:24],
                "role": str(c.get("role") or "")[:30],
                "gender": str(c.get("gender") or "female").lower(),
                "age": str(c.get("age") or ""),
                "appearance_en": str(c.get("appearance_en") or "").strip(),
                "voice_id": "zh-CN-YunxiNeural" if str(c.get("gender")).lower() == "male" else "zh-CN-XiaoxiaoNeural",
                "ref_image": "",
            })
        for s in gen.get("scenes") or []:
            sid = _uid("sc")
            s_ids.append(sid)
            proj["assets"]["scenes"].append({
                "id": sid,
                "name": str(s.get("name") or "主场景")[:30],
                "location_en": str(s.get("location_en") or "").strip(),
                "lighting_en": str(s.get("lighting_en") or "").strip(),
                "mood_en": str(s.get("mood_en") or "").strip(),
            })
        shots = []
        for i, sh in enumerate(gen.get("shots") or []):
            sp_idx = sh.get("speaker_idx")
            sp_id = c_ids[sp_idx] if isinstance(sp_idx, int) and 0 <= sp_idx < len(c_ids) else ""
            st_kind = str(sh.get("shot_type") or "two").lower()
            act_low = str(sh.get("action_en") or "").lower()
            # 双人/过肩/收尾或描述含 both/two 时必须传入双角色参考图，避免 FLUX.2 克隆出两张同一张脸
            if st_kind in ("two", "ots", "payoff", "hook") and len(c_ids) >= 2 and (
                not sp_id or st_kind in ("two", "ots", "payoff") or "both" in act_low or "two" in act_low
            ):
                shot_chars = c_ids[:2]
            else:
                shot_chars = [sp_id] if sp_id else c_ids[:2]
            shots.append({
                "id": _uid("sh"),
                "shot_type": str(sh.get("shot_type") or "two"),
                "dur": max(1.5, min(12.0, float(sh.get("dur") or 3.2))),
                "action_cn": str(sh.get("action_cn") or ""),
                "action_en": str(sh.get("action_en") or ""),
                "dialogue": str(sh.get("dialogue") or "")[:90],
                "speaker_id": sp_id,
                "scene_id": s_ids[0] if s_ids else "",
                "character_ids": shot_chars,
                "prop_ids": [],
                "camera_move": str(sh.get("camera_move") or "push_in"),
                "camera_speed": str(sh.get("camera_speed") or "medium"),
                "camera_amp": str(sh.get("camera_amp") or "small"),
                "sfx": str(sh.get("sfx") or ""),
                "transition": "fade" if i + 1 == len(gen.get("shots") or []) else "",
            })
        proj["episodes"].append({
            "id": _uid("ep"),
            "ep_no": 1,
            "title": "第1集 · " + str(gen.get("title") or title)[:28],
            "hook_text": str(gen.get("hook") or ""),
            "cliffhanger": str(gen.get("cliffhanger") or ""),
            "status": "draft",
            "last_job_id": "",
            "mp4": "",
            "created_at": now,
            "updated_at": now,
            "shots": shots,
        })

    with _LOCK:
        data = _load_raw()
        data["projects"].insert(0, proj)
        _save_raw(data)
    return proj


def update_project(project_id, patch):
    patch = dict(patch or {})
    allowed = ("title", "genre", "logline", "aspect", "style", "engine", "letterbox",
               "tts_enabled", "tts_voice", "tts_rate", "bgm_enabled", "bgm_mood")
    with _LOCK:
        data = _load_raw()
        p = _find_project(data, project_id)
        if not p:
            raise ValueError("剧集项目不存在")
        for k in allowed:
            if k not in patch:
                continue
            if k == "aspect":
                p[k] = "16:9" if str(patch[k]).strip() == "16:9" else "9:16"
            elif k == "style":
                p[k] = P.get_style(patch[k])["id"]
            elif k == "engine":
                eng = str(patch[k]).strip().lower()
                if eng in ("wan22", "kandinsky6", "minimax_h3", "minimax_h3_medium"):
                    p[k] = eng
            elif k in ("letterbox", "tts_enabled", "bgm_enabled"):
                p[k] = bool(patch[k])
            else:
                p[k] = str(patch[k] or "").strip()[:300]
        if p.get("aspect") != "16:9":
            p["letterbox"] = False
        p["updated_at"] = _now()
        _save_raw(data)
        return json.loads(json.dumps(p))


def delete_project(project_id):
    with _LOCK:
        data = _load_raw()
        before = len(data["projects"])
        data["projects"] = [p for p in data["projects"] if p.get("id") != project_id]
        if len(data["projects"]) == before:
            return {"ok": False, "err": "项目不存在"}
        _save_raw(data)
        return {"ok": True}


def save_asset(project_id, kind, item):
    if kind not in ("characters", "scenes", "props"):
        raise ValueError("资产类型只能是 characters / scenes / props")
    item = dict(item or {})
    name = str(item.get("name") or "").strip()[:40]
    if not name:
        raise ValueError("请填写资产名称")
    with _LOCK:
        data = _load_raw()
        p = _find_project(data, project_id)
        if not p:
            raise ValueError("项目不存在")
        p.setdefault("assets", {}).setdefault(kind, [])
        bucket = p["assets"][kind]
        aid = str(item.get("id") or "").strip() or _uid(kind[:2])
        existing = next((x for x in bucket if x.get("id") == aid), None)
        if kind == "characters":
            rec = {
                "id": aid, "name": name,
                "role": str(item.get("role") or "")[:40],
                "gender": "male" if str(item.get("gender") or "").lower() in ("male", "m", "男") else "female",
                "age": str(item.get("age") or "")[:12],
                "appearance_en": str(item.get("appearance_en") or "").strip()[:400],
                "voice_id": str(item.get("voice_id") or "").strip()[:60],
                "ref_image": str(item.get("ref_image") or "").strip()[:260],
            }
        elif kind == "scenes":
            rec = {
                "id": aid, "name": name,
                "location_en": str(item.get("location_en") or "").strip()[:400],
                "lighting_en": str(item.get("lighting_en") or "").strip()[:260],
                "mood_en": str(item.get("mood_en") or "").strip()[:200],
            }
        else:
            rec = {
                "id": aid, "name": name,
                "desc_en": str(item.get("desc_en") or "").strip()[:300],
            }
        if existing:
            existing.clear()
            existing.update(rec)
        else:
            bucket.append(rec)
        p["updated_at"] = _now()
        _save_raw(data)
        return rec


def delete_asset(project_id, kind, asset_id):
    if kind not in ("characters", "scenes", "props"):
        raise ValueError("无效资产类型")
    with _LOCK:
        data = _load_raw()
        p = _find_project(data, project_id)
        if not p:
            raise ValueError("项目不存在")
        bucket = (p.get("assets") or {}).get(kind) or []
        p["assets"][kind] = [x for x in bucket if x.get("id") != asset_id]
        p["updated_at"] = _now()
        _save_raw(data)
        return {"ok": True}


def create_episode(project_id, payload=None):
    payload = dict(payload or {})
    with _LOCK:
        data = _load_raw()
        p = _find_project(data, project_id)
        if not p:
            raise ValueError("项目不存在")
        eps = p.setdefault("episodes", [])
        ep_no = int(payload.get("ep_no") or (max([int(e.get("ep_no") or 0) for e in eps] or [0]) + 1))
        title = str(payload.get("title") or ("第%d集" % ep_no)).strip()[:60]
        now = _now()
        ep = {
            "id": _uid("ep"),
            "ep_no": ep_no,
            "title": title,
            "hook_text": str(payload.get("hook_text") or "").strip()[:120],
            "cliffhanger": str(payload.get("cliffhanger") or "").strip()[:160],
            "status": "draft",
            "last_job_id": "",
            "mp4": "",
            "created_at": now,
            "updated_at": now,
            "shots": [],
        }
        if payload.get("idea"):
            gen = DP.generate_storyboard_from_idea(
                payload["idea"], genre=p.get("genre") or "urban_ceo", aspect=p.get("aspect") or "9:16",
                style=p.get("style"), n_shots=int(payload.get("n_shots") or 5),
                use_llm=bool(payload.get("use_llm", True)),
            )
            c_ids = [c["id"] for c in (p.get("assets") or {}).get("characters") or []]
            s_ids = [s["id"] for s in (p.get("assets") or {}).get("scenes") or []]
            ep["hook_text"] = ep["hook_text"] or str(gen.get("hook") or "")
            ep["cliffhanger"] = ep["cliffhanger"] or str(gen.get("cliffhanger") or "")
            for i, sh in enumerate(gen.get("shots") or []):
                sp_idx = sh.get("speaker_idx")
                sp_id = c_ids[sp_idx] if isinstance(sp_idx, int) and 0 <= sp_idx < len(c_ids) else ""
                ep["shots"].append({
                    "id": _uid("sh"),
                    "shot_type": str(sh.get("shot_type") or "two"),
                    "dur": max(1.5, min(12.0, float(sh.get("dur") or 3.2))),
                    "action_cn": str(sh.get("action_cn") or ""),
                    "action_en": str(sh.get("action_en") or ""),
                    "dialogue": str(sh.get("dialogue") or "")[:90],
                    "speaker_id": sp_id,
                    "scene_id": s_ids[0] if s_ids else "",
                    "character_ids": ([sp_id] if sp_id else c_ids[:2]),
                    "prop_ids": [],
                    "camera_move": str(sh.get("camera_move") or "push_in"),
                    "camera_speed": str(sh.get("camera_speed") or "medium"),
                    "camera_amp": str(sh.get("camera_amp") or "small"),
                    "sfx": str(sh.get("sfx") or ""),
                    "transition": "fade" if i + 1 == len(gen.get("shots") or []) else "",
                })
        eps.append(ep)
        p["updated_at"] = now
        _save_raw(data)
        return json.loads(json.dumps(ep))


def save_episode(project_id, episode_id, patch):
    patch = dict(patch or {})
    with _LOCK:
        data = _load_raw()
        p = _find_project(data, project_id)
        e = _find_episode(p, episode_id)
        if not p or not e:
            raise ValueError("剧集或分集不存在")
        for k in ("title", "hook_text", "cliffhanger", "status", "last_job_id", "mp4"):
            if k in patch:
                e[k] = str(patch[k] or "").strip()[:300]
        if "ep_no" in patch:
            e["ep_no"] = int(patch["ep_no"] or 1)
        if isinstance(patch.get("shots"), list):
            clean_shots = []
            for idx, sh in enumerate(patch["shots"][:24]):
                if not isinstance(sh, dict):
                    continue
                clean_shots.append({
                    "id": str(sh.get("id") or _uid("sh")),
                    "shot_type": str(sh.get("shot_type") or "two").strip(),
                    "dur": max(1.5, min(12.0, float(sh.get("dur") or 3.2))),
                    "action_cn": str(sh.get("action_cn") or "").strip()[:400],
                    "action_en": str(sh.get("action_en") or "").strip()[:600],
                    "dialogue": str(sh.get("dialogue") or "").strip()[:140],
                    "speaker_id": str(sh.get("speaker_id") or "").strip(),
                    "scene_id": str(sh.get("scene_id") or "").strip(),
                    "character_ids": [str(x) for x in (sh.get("character_ids") or []) if x][:4],
                    "prop_ids": [str(x) for x in (sh.get("prop_ids") or []) if x][:3],
                    "camera_move": str(sh.get("camera_move") or "push_in").strip(),
                    "camera_speed": str(sh.get("camera_speed") or "medium").strip(),
                    "camera_amp": str(sh.get("camera_amp") or "small").strip(),
                    "blocking_en": str(sh.get("blocking_en") or "").strip()[:260],
                    "sfx": str(sh.get("sfx") or "").strip()[:260],
                    "transition": str(sh.get("transition") or "").strip(),
                })
            e["shots"] = clean_shots
        e["updated_at"] = _now()
        p["updated_at"] = _now()
        _save_raw(data)
        return json.loads(json.dumps(e))


def mark_episode_job(project_id, episode_id, status, job_id="", mp4=""):
    if not (project_id and episode_id):
        return None
    try:
        patch = {"status": status}
        if job_id:
            patch["last_job_id"] = job_id
        if mp4:
            patch["mp4"] = mp4
        return save_episode(project_id, episode_id, patch)
    except Exception:  # noqa: BLE001
        return None


def compile_plan(project_id, episode_id, engine=None):
    p, e = get_episode(project_id, episode_id)
    if not p or not e:
        raise ValueError("剧集或分集不存在")
    return DP.compile_episode(e, p, p.get("assets") or {}, engine=engine or p.get("engine"))


def qc(project_id, episode_id, engine=None):
    p, e = get_episode(project_id, episode_id)
    if not p or not e:
        raise ValueError("剧集或分集不存在")
    return DP.qc_episode(e, p, p.get("assets") or {}, engine=engine or p.get("engine"))
