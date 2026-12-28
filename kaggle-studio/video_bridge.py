# -*- coding: utf-8 -*-
"""视频工坊业务层：新概念三册课文 & 自由剧本 → 电影/AI短剧分镜 → Kaggle 双 T4 生成 → 成片归档。

三模式（纯动态 AI 视频，已移除静态图文成片模式）：
  ai          课文 AI 文生视频（Kaggle 双 T4 跑 Wan2.2 + 本机调色拼接 + 课文音频 + 英文字幕）
  pack        单 Kernel 12h 满量断点打包连跑（优先走 Jupyter 直连实时下载）
  custom      自由剧本 / 分镜 AI 文生视频（1–12 镜，支持电影感 / 电影大片 / AI 短剧风格 + 16:9 / 9:16）
"""
import json
import os
import re
import shutil
import tempfile
import threading
import time
import urllib.parse

import account_manager as ACC
import jupyter_engine as JE
import prompt_lib as P
import video_engine as V
import video_render as R

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUB_BAND = 0.095  # 原插画底部烧录字幕带的默认比例（检测失败时兜底）

BOOKS = {
    1: {
        "name": "第一册", "code": "NCE1", "sub": "First Things First",
        "audio": "audio", "total": 144, "ill": "nce1",
        "js_files": ["js/lessons-part1.js", "js/lessons-part2.js"],
    },
    2: {
        "name": "第二册", "code": "NCE2", "sub": "Practice and Progress",
        "audio": "audio2", "total": 96, "ill": "nce2",
        "js_files": ["js/nce2-lessons.js"],
    },
    3: {
        "name": "第三册", "code": "NCE3", "sub": "Developing Skills",
        "audio": "audio3", "total": 60, "ill": "nce3",
        "js_files": ["js/nce3-lessons.js"],
    },
}

STATE = os.path.join(HERE, "state")
BAND_CACHE = os.path.join(STATE, "sub_bands.json")
OUT = os.path.join(ROOT, "video")   # 成片归档目录：项目根/video
WORK = os.path.join(STATE, "video_work")
JOBS_PATH = os.path.join(STATE, "video_jobs.json")
PROGRESS_PATH = os.path.join(STATE, "video_progress.json")  # 跨账号断点进度台账（记录已完成课次）
JOBS_KEEP = 5  # 任务记录仅保留最近 5 条（进行中的排队/运行任务会被完整保留以免打断批次）
PACK_BUDGET_SEC = 43200  # 12h 打包量（依赖断点台账随时中断重启续跑，不按 9h 截断）

TITLE_SEC, END_SEC, TAIL_SEC = 0.0, 0.0, 0.35   # 课文成片不加片头片尾卡，纯正文输出
CUSTOM_TITLE_SEC, CUSTOM_END_SEC = 0.0, 0.0   # 自由剧本默认亦直出画面，不插文字片头片尾
MODES = {
    "drama": {"name": "剧集短剧 · Kaggle", "desc": "项目→角色/场景/道具资产锁→分集分镜→七段式提示词→配音BGM字幕成片"},
    "custom": {"name": "自由剧本 · Kaggle", "desc": "输入 1–12 镜自由剧本，按电影/AI短剧风格直出成片"},
    "ai": {"name": "AI 动态 · Kaggle（兼容旧模式）", "desc": "双 T4 生成动态片段并合成视频"},
    "pack": {"name": "断点满会话打包 · Kaggle（兼容旧模式）", "desc": "单 Kernel 连跑多课（12h 满量）"},
}
_LOCK = threading.RLock()
_THREADS = {}
_BATCH_THREADS = {}
_BATCH_CANCELLED = set()

for _d in (STATE, OUT, WORK):
    os.makedirs(_d, exist_ok=True)


def _on_account_change(event="", account_id=""):
    V.invalidate_cache()


ACC.register_change_listener(_on_account_change)


# ------------------------------------------------------------------ 基础工具

def _jload(p, default):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return default


def _jsave(p, obj):
    """Windows 安全的原子写入：唯一临时文件 + 并发读写冲突重试（防 WinError 5/32）。"""
    d = os.path.dirname(os.path.abspath(p))
    os.makedirs(d, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=d, prefix=".vjobs-", suffix=".tmp", delete=False) as f:
            tmp = f.name
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        last_err = None
        for attempt in range(10):
            try:
                os.replace(tmp, p)
                tmp = None
                return
            except OSError as exc:
                last_err = exc
                time.sleep(0.025 * (attempt + 1))
        raise last_err
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _sub_band(img_path):
    """检测原插画底部烧录字幕带的高度占比（白字+描边，逐行统计近白像素）。"""
    cache = _jload(BAND_CACHE, {})
    key = os.path.basename(img_path)
    if key in cache:
        return cache[key]
    ratio = SUB_BAND
    try:
        import numpy as np
        from PIL import Image
        im = Image.open(img_path).convert("L")
        im.thumbnail((512, 512))
        a = np.asarray(im, dtype=np.uint8)
        h = a.shape[0]
        band = a[int(h * 0.68):, :]
        rows = np.where((band > 232).mean(axis=1) > 0.012)[0]
        ratio = round(min(0.32, (len(band) - rows.min()) / h + 0.02), 3) if len(rows) else 0.0
    except Exception:  # noqa: BLE001
        ratio = SUB_BAND
    cache[key] = ratio
    try:
        _jsave(BAND_CACHE, cache)
    except Exception:  # noqa: BLE001
        pass
    return ratio


# ------------------------------------------------------------------ 课文数据（支持三册）

def _titles(book=3):
    """从 js/ 课文文件中提取英文/中文标题（按册缓存到 state/nce{book}_lessons.json）。"""
    book = int(book or 3)
    meta = BOOKS.get(book) or BOOKS[3]
    cache_path = os.path.join(STATE, "nce%d_lessons.json" % book)
    min_expected = 60 if book == 3 else (90 if book == 2 else 70)
    cached = _jload(cache_path, None)
    if isinstance(cached, dict) and len(cached) >= min_expected:
        return {int(k): v for k, v in cached.items()}

    out = {}
    pat = re.compile(
        r'id:\s*(\d+),\s*odd:\s*(\d+)[^}]{0,700}?titleEn:\s*"([^"]*)"[^}]{0,120}?titleCn:\s*"([^"]*)"'
    )
    for rel in meta["js_files"]:
        fp = os.path.join(ROOT, rel)
        try:
            src = open(fp, encoding="utf-8").read()
        except OSError:
            continue
        for m in pat.finditer(src):
            no = int(m.group(2)) if book == 1 else int(m.group(1))
            if no not in out:
                out[no] = {"titleEn": m.group(3), "titleCn": m.group(4)}
    if out:
        _jsave(cache_path, out)
    return {int(k): v for k, v in out.items()}


def parse_lrc(path):
    """LRC → [{t, en, cn}]，跳过文件头元信息。"""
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


def _norm(s):
    s = re.sub(r"[^a-z0-9' ]+", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def _scene_images(no, book=3):
    """返回 [{img, orig, crop, name}]；同一课优先用合并版 -gNN，避免混入旧单句版 -sNN 导致画面重复。"""
    book = int(book or 3)
    ill_name = (BOOKS.get(book) or BOOKS[3])["ill"]
    ill_dir = os.path.join(ROOT, "illustrations", ill_name)
    nosub_dir = os.path.join(ROOT, "illustrations", "nosub", ill_name)
    pat_g = re.compile(r"^lesson%03d-g\d+\.jpg$" % int(no))
    pat_s = re.compile(r"^lesson%03d-s\d+\.jpg$" % int(no))
    names = []
    if os.path.isdir(ill_dir):
        all_files = sorted(os.listdir(ill_dir))
        names = [fn for fn in all_files if pat_g.match(fn)]
        if not names:
            names = [fn for fn in all_files if pat_s.match(fn)]
    if not names:
        d = os.path.join(ill_dir, "lesson%03d" % int(no))
        if os.path.isdir(d):
            all_sub = sorted(os.listdir(d))
            names = [fn for fn in all_sub if re.match(r"lesson\d+-g\d+\.jpg$", fn)] or [
                fn for fn in all_sub if re.match(r"lesson\d+-s\d+\.jpg$", fn)
            ]
            return [{"img": os.path.join(d, fn), "orig": os.path.join(d, fn),
                     "crop": SUB_BAND, "name": fn} for fn in names]
    out = []
    for fn in names:
        orig = os.path.join(ill_dir, fn)
        nosub = os.path.join(nosub_dir, fn)
        if os.path.exists(nosub):
            out.append({"img": nosub, "orig": orig, "crop": 0.0, "name": fn})
        else:
            out.append({"img": orig, "orig": orig, "crop": _sub_band(orig), "name": fn})
    return out


def _scene_text(img_path):
    sub = img_path[:-4] + ".sub.json"
    d = _jload(sub, {})
    return str(d.get("text") or "")


def _prompts(book=3):
    """插画任务库里已有的英文场景提示词（按册缓存）。"""
    book = int(book or 3)
    cache_path = os.path.join(STATE, "nce%d_prompts.json" % book)
    cached = _jload(cache_path, None)
    if isinstance(cached, dict) and cached:
        out = {}
        for k, v in cached.items():
            try:
                lno, sno = k.split("|")
                out[(int(lno), int(sno))] = str(v)
            except (ValueError, TypeError):
                continue
        return out
    src = _jload(os.path.join(ROOT, "illustrations", "nce_batch_tasks.json"), [])
    out = {}
    for it in src if isinstance(src, list) else []:
        if int(it.get("book") or 0) != book or not it.get("prompt"):
            continue
        try:
            out["%d|%d" % (int(it["lesson"]), max(0, int(it["scene"]) - 1))] = str(it["prompt"])
        except (KeyError, TypeError, ValueError):
            continue
    if out:
        _jsave(cache_path, out)
    parsed = {}
    for k, v in out.items():
        lno, sno = k.split("|")
        parsed[(int(lno), int(sno))] = v
    return parsed


def lessons(book=1):
    book = int(book or 1)
    meta = BOOKS.get(book) or BOOKS[3]
    audio_dir = os.path.join(ROOT, meta["audio"])
    titles = _titles(book)
    out = []
    lesson_nos = range(1, meta["total"] + 1, 2) if book == 1 else range(1, meta["total"] + 1)
    for no in lesson_nos:
        mp3 = os.path.join(audio_dir, "%03d.mp3" % no)
        has_audio = os.path.exists(mp3)
        if not has_audio and book == 1:
            continue
        t = titles.get(no) or {}
        if book == 1:
            d = P.lesson(1, no) or {}
            designed = bool(d)
            scenes = len(d.get("shots") or []) if designed else 5
            ready = has_audio or bool(d.get("native_audio"))
            title_en = d.get("titleEn") or t.get("titleEn") or ("Lesson %d" % no)
            title_cn = d.get("titleCn") or t.get("titleCn") or ""
        else:
            d = P.lesson(book, no) or {}
            imgs = _scene_images(no, book=book)
            designed = bool(d)
            scenes = len(d.get("shots") or []) if designed else (len(imgs) if imgs else 5)
            ready = (bool(imgs) or bool(d.get("native_audio"))) and (has_audio or bool(d.get("native_audio")))
            title_en = t.get("titleEn") or ("Lesson %d" % no)
            title_cn = t.get("titleCn") or ""
        out.append({
            "no": no,
            "titleEn": title_en,
            "titleCn": title_cn,
            "scenes": scenes,
            "audio": has_audio,
            "duration": round(R.probe_duration(mp3), 1) if has_audio else 0,
            "ready": ready,
            "designed": designed,
            "has_images": len(_scene_images(no, book=book)) > 0,
        })
    return out


def _is_header_image(text, header_lines, first_body_text):
    """识别并剔除仅对应课次/标题/引导语/听前问句的开头插画（如 NCE2/NCE3 的 g00）。"""
    nt = _norm(text)
    if not nt:
        return False
    nb = _norm(first_body_text)
    if nb and (nt.startswith(nb[:28]) or nb.startswith(nt[:28])):
        return False
    hdr_joined = " ".join(_norm(h.get("en") or "") for h in (header_lines or []))
    if not hdr_joined:
        return False
    # 图片文本完整落在标题+问句范围内，或与其中某条高度重合，且未进入正文
    if nt in hdr_joined or any(
        _norm(h.get("en") or "") and (
            _norm(h.get("en") or "")[:32] in nt or nt[:32] in _norm(h.get("en") or "")
        )
        for h in header_lines
    ):
        return True
    return False


def plan(no, book=3, style=None, aspect="16:9"):
    """生成纯正文插画分镜（剔除标题/问句插画与字幕，音频时间轴相对 body_start 归零）。"""
    book = int(book or 3)
    no = int(no or 1)
    meta = BOOKS.get(book) or BOOKS[3]
    style = P.get_style(style)["id"]
    aspect = "9:16" if str(aspect or "16:9").strip() == "9:16" else "16:9"

    imgs = _scene_images(no, book=book)
    mp3 = os.path.join(ROOT, meta["audio"], "%03d.mp3" % no)
    if not os.path.exists(mp3):
        raise RuntimeError("第 %d 册第 %d 课缺少课文音频（%s/%03d.mp3）" % (book, no, meta["audio"], no))
    titles = _titles(book).get(no) or {}
    if not imgs:
        return _plan_auto(book, no, style=style, aspect=aspect, title_meta=titles)

    raw_audio_dur = R.probe_duration(mp3) or 0
    bundle = P.body_bundle(book, no)
    body_lines = bundle["lines"]
    header_lines = bundle["header_lines"]
    audio_start = bundle["body_start"] if body_lines else 0.0
    audio_dur = max(1.0, raw_audio_dur - audio_start)
    subs = body_lines

    # 剔除开头的标题/问句插画（如 NCE2/NCE3 的 g00）
    first_body_en = body_lines[0]["en"] if body_lines else ""
    while len(imgs) > 1 and _is_header_image(_scene_text(imgs[0]["orig"]), header_lines, first_body_en):
        imgs = imgs[1:]

    texts = [_scene_text(it["orig"]) for it in imgs]

    anchors = []
    j = 0
    for tx in texts:
        key = _norm(tx)[:60]
        hit = -1
        for k in range(j, min(len(subs), j + 6)):
            s_en = _norm(subs[k]["en"])
            if s_en and (key.startswith(s_en[:40]) or s_en.startswith(key[:40])):
                hit = k
                break
        if hit >= 0:
            j = hit
            anchors.append(max(0.0, subs[hit]["t"] - audio_start))
        else:
            anchors.append(None)

    known = [(i, a) for i, a in enumerate(anchors) if a is not None]
    if len(known) >= max(3, len(imgs) // 2):
        for i, a in enumerate(anchors):
            if a is None:
                prev = max([(k, v) for k, v in known if k < i], default=None)
                nxt = min([(k, v) for k, v in known if k > i], default=None)
                if prev and nxt:
                    anchors[i] = prev[1] + (nxt[1] - prev[1]) * (i - prev[0]) / (nxt[0] - prev[0])
                elif prev:
                    anchors[i] = prev[1] + 4.0 * (i - prev[0])
                elif nxt:
                    anchors[i] = max(0.0, nxt[1] - 4.0 * (nxt[0] - i))
    else:
        weights = [max(1, len(t)) for t in texts]
        total = sum(weights) or 1
        acc, anchors = 0.0, []
        for w in weights:
            anchors.append(acc)
            acc += audio_dur * w / total

    anchors[0] = 0.0
    for i in range(1, len(anchors)):
        if anchors[i] <= anchors[i - 1] + 0.8:
            anchors[i] = anchors[i - 1] + 0.8

    raw_prompts = _prompts(book)
    # 若原图是 g01..gN（剔除了 g00），取提示词索引时保持与原始 scene 编号一致
    kind_cycle = ["hook", "two", "ots", "close", "wide"]
    total_sc = len(imgs)
    scenes = []
    for i, it in enumerate(imgs):
        start = anchors[i]
        end = anchors[i + 1] if i + 1 < len(anchors) else audio_dur
        m_idx = re.search(r"-[sg](\d+)\.jpg$", it["name"])
        raw_idx = int(m_idx.group(1)) if m_idx else i
        raw_p = (raw_prompts.get((no, raw_idx)) or "").strip()
        shot_kind = "hook" if i == 0 else ("payoff" if i == total_sc - 1 else kind_cycle[i % len(kind_cycle)])
        if not raw_p or any(bad in raw_p.lower() for bad in (
            "solo female", "chinese heroine", "18-26", "beautiful young chinese", "saleswoman", "busty", "tight dress"
        )):
            setting = P.infer_setting(texts[i])
            kws = P._extract_visual_keywords(texts[i], limit=4)
            cue = (", featuring visual cues of " + ", ".join(kws)) if kws else ""
            raw_p = "Set in %s%s, cinematic storytelling action with expressive reaction" % (setting, cue)
        enhanced = P.enhance_prompt(raw_p, shot_kind=shot_kind, style=style, aspect=aspect,
                                    index=i, total=total_sc)
        scenes.append({
            "i": i,
            "shot": shot_kind,
            "img": it["img"],
            "crop": it["crop"],
            "img_name": it["name"],
            "text": texts[i],
            "prompt": enhanced,
            "designed": False,
            "start": round(start, 2),
            "end": round(max(end, start + 1.2), 2),
            "dur": round(max(end - start, 1.2), 2),
        })
    return {
        "book": book,
        "lesson": no,
        "source": "images",
        "style": style,
        "aspect": aspect,
        "world": ("A continuous cinematic short-drama passage. "
                  "Maintain consistent cast appearance, wardrobe, era and colour grade across shots."),
        "titleEn": titles.get("titleEn") or ("Lesson %d" % no),
        "titleCn": titles.get("titleCn") or "",
        "audio": mp3,
        "audio_start": round(audio_start, 2),
        "raw_audio_dur": round(raw_audio_dur, 2),
        "audio_dur": round(audio_dur, 2),
        "subs": [{
            "start": round(max(0.0, s["t"] - audio_start), 2),
            "end": round(max(0.6, (subs[k + 1]["t"] - audio_start) if k + 1 < len(subs) else audio_dur), 2),
            "en": s["en"], "cn": s["cn"],
        } for k, s in enumerate(subs)],
        "scenes": scenes,
        "aligned": sum(1 for a in anchors if a is not None),
    }


def _normalize(scenes, total, min_dur=4.5):
    """镜头时长下限：太短的镜头补到 min_dur，同时防止结尾超过音频总时长太多。"""
    for i, sc in enumerate(scenes):
        sc["end"] = max(sc["end"], min(total, sc["start"] + min_dur))
        sc["dur"] = round(max(1.5, sc["end"] - sc["start"]), 2)
        if i + 1 < len(scenes) and scenes[i + 1]["start"] < sc["end"]:
            scenes[i + 1]["start"] = sc["end"]
    if scenes and total > 0 and scenes[-1]["end"] > total:
        scenes[-1]["end"] = round(total, 2)
        scenes[-1]["dur"] = round(max(1.5, scenes[-1]["end"] - scenes[-1]["start"]), 2)
    return scenes


def _frames_for_render(slow_target, min_frames=49, max_frames=105):
    """选满足原生播放时长*1.62 >= slow_target 的最小 4k+1 帧数（正片慢放<=1.62x，多余转场尾巴由定格补齐）。"""
    f = int(min_frames)
    f = ((max(17, f) - 1) // 4) * 4 + 1
    while f < max_frames and (f / 24.0) * 1.62 < float(slow_target):
        f += 4
    return f


def _attach_render_meta(p, tail_sec=0.35):
    """统一预计算每段呈现时长 pres、补偿后渲染时长 render_dur 与原生帧数 frames。

    与 _assemble 中的转场补偿公式保持一致，确保成片总时长 == 音频+预告片总长且画面不倒放循环。
    """
    scs = p.get("scenes") or []
    for idx, sc in enumerate(scs):
        is_last = idx + 1 == len(scs)
        if sc.get("is_trailer"):
            pres = float(sc["dur"])
            t_spec = ("fadeblack", 0.45) if not is_last else None
        elif is_last:
            pres = float(sc["dur"]) + float(tail_sec or 0.0)
            t_spec = None
        else:
            pres = float(sc["dur"])
            tr_name = str(sc.get("trans") or "fade").strip()
            t_spec = (tr_name, float(P.TRANSITION_DUR.get(tr_name, 0.40)))
        t_add = float(t_spec[1]) if t_spec else 0.0
        render_dur = round(pres + t_add + (0.25 if t_spec else 0.0), 3)
        slow_target = round(min(pres, 7.0), 3) if sc.get("is_trailer") else round(pres, 3)
        sc["pres_dur"] = round(pres, 3)
        sc["slow_target"] = slow_target
        sc["trans_spec"] = list(t_spec) if t_spec else None
        sc["render_dur"] = render_dur
        sc["frames"] = _frames_for_render(slow_target, min_frames=(65 if sc.get("is_trailer") else 49), max_frames=105)
    return p


def _plan_from_prompts(book, no, style=None, aspect="16:9"):
    """用 prompt_lib 里手工精修的分镜生成纯正文计划（音频已裁剪掉标题与问句）。"""
    style = P.get_style(style)["id"]
    aspect = "9:16" if str(aspect or "16:9").strip() == "9:16" else "16:9"
    meta = P.lesson(book, no) or {}

    if meta.get("native_audio"):
        # 原生音画模式：声音由 Kandinsky 视频片段自带，不绑定本地朗读 MP3
        shots = P.timeline(book, no, style=style, aspect=aspect)
        if not shots:
            raise RuntimeError("第 %d 册第 %d 课还没有原生音画提示词设计" % (book, no))
        subs = []
        scenes = []
        for sh in shots:
            for si in sh.get("sub_items") or []:
                subs.append({
                    "start": si["start"], "end": si["end"],
                    "en": si.get("en") or "", "cn": "",
                })
            scenes.append({
                "i": sh["i"], "img": "", "crop": 0.0, "img_name": "",
                "text": " ".join(sh.get("lines") or []),
                "prompt": sh["prompt"], "designed": True,
                "start": sh["start"], "end": sh["end"], "dur": sh["dur"],
                "frames": sh.get("frames") or 121,
                "shot": sh["shot"], "trans": sh.get("trans_out") or "",
                "speech": list(sh.get("speech") or []),
                "is_transition": bool(sh.get("is_transition")),
            })
        total_dur = round(shots[-1]["end"], 2)
        return {
            "lesson": no, "book": book, "source": "prompts_native", "style": style, "aspect": aspect,
            "titleEn": meta.get("titleEn") or ("Lesson %d" % no),
            "titleCn": meta.get("titleCn") or "",
            "world": "", "audio": None, "native_audio": True, "reuse_local_audio": False,
            "layout": meta.get("layout"), "style_id": meta.get("style_id"),
            "native_trailer_prompt": meta.get("trailer") or "",
            "native_trailer_meta": meta.get("trailer_meta") or {},
            "audio_start": 0.0, "raw_audio_dur": 0.0, "audio_dur": total_dur,
            "subs": subs, "scenes": scenes, "aligned": len(scenes),
        }

    audio = os.path.join(ROOT, BOOKS[book]["audio"], "%03d.mp3" % no)
    if not os.path.exists(audio):
        raise RuntimeError("缺少课文音频：%s" % os.path.relpath(audio, ROOT))
    raw_audio_dur = R.probe_duration(audio) or 0
    bundle = P.body_bundle(book, no)
    lines = bundle["lines"]
    audio_start = bundle["body_start"] if lines else 0.0
    audio_dur = max(1.0, raw_audio_dur - audio_start)
    shots = P.timeline(book, no, style=style, aspect=aspect, audio_start=audio_start, audio_dur=audio_dur)
    if not shots:
        raise RuntimeError("第 %d 册第 %d 课还没有提示词设计" % (book, no))
    subs = []
    for k, ln in enumerate(lines):
        start = max(0.0, ln["t"] - audio_start)
        end = (lines[k + 1]["t"] - audio_start) if k + 1 < len(lines) else audio_dur
        subs.append({"start": round(start, 2), "end": round(max(end, start + 0.5), 2),
                     "en": ln["en"], "cn": ln["cn"]})
    imgs = _scene_images(no, book=book)
    scenes = []
    for sh in shots:
        im = imgs[sh["i"]] if sh["i"] < len(imgs) else None
        scenes.append({
            "i": sh["i"],
            "img": im["img"] if im else "",
            "crop": im["crop"] if im else 0.0,
            "img_name": im["name"] if im else "",
            "text": " ".join(sh["lines"]),
            "prompt": sh["prompt"],
            "designed": True,
            "start": sh["start"], "end": sh["end"], "dur": sh["dur"], "shot": sh["shot"],
            "trans": sh.get("trans_out") or "",
        })
    if not meta.get("directed"):
        _normalize(scenes, audio_dur, min_dur=3.0)
    return {
        "lesson": no, "book": book, "source": "prompts", "style": style, "aspect": aspect,
        "titleEn": meta.get("titleEn") or ("Lesson %d" % no),
        "titleCn": meta.get("titleCn") or "",
        "world": "", "audio": audio,
        "audio_start": round(audio_start, 2),
        "raw_audio_dur": round(raw_audio_dur, 2),
        "audio_dur": round(audio_dur, 2),
        "subs": subs, "scenes": scenes, "aligned": len(scenes),
    }


def _plan_auto(book, no, style=None, aspect="16:9", title_meta=None):
    """未手工设计的课文：仅按纯正文台词切 5 段，自动套用电影感 + AI 短剧分镜。"""
    style = P.get_style(style)["id"]
    aspect = "9:16" if str(aspect or "16:9").strip() == "9:16" else "16:9"
    bundle = P.body_bundle(book, no)
    lines = bundle["lines"]
    header_lines = bundle["header_lines"]
    audio_start = bundle["body_start"] if lines else 0.0
    tmeta = title_meta if title_meta is not None else (_titles(book).get(no) or {})
    title_en = tmeta.get("titleEn") or ("Lesson %d" % no)
    title_cn = tmeta.get("titleCn") or ""
    # 只用正文内容推断场景与视觉关键词，不把问句或标题词带进提示词
    shots = P.auto_lesson(book, no, lines, style=style, aspect=aspect, title_en="") if lines else None
    if not shots:
        raise RuntimeError(
            "第 %d 册第 %d 课没有可用正文台词（缺少语料 %s；自由剧本模式不受影响）"
            % (book, no, os.path.join(ROOT, (BOOKS.get(book) or {}).get("audio") or "audio", "%03d.lrc" % no)))
    audio = os.path.join(ROOT, BOOKS[book]["audio"], "%03d.mp3" % no)
    if not os.path.exists(audio):
        raise RuntimeError("缺少课文音频：%s" % os.path.relpath(audio, ROOT))
    raw_audio_dur = R.probe_duration(audio) or 0
    audio_dur = max(1.0, raw_audio_dur - audio_start)
    subs = []
    for k, ln in enumerate(lines):
        start = max(0.0, ln["t"] - audio_start)
        end = (lines[k + 1]["t"] - audio_start) if k + 1 < len(lines) else audio_dur
        subs.append({"start": round(start, 2), "end": round(max(end, start + 0.5), 2),
                     "en": ln["en"], "cn": ln["cn"]})
    imgs = _scene_images(no, book=book)
    first_body_en = lines[0]["en"] if lines else ""
    while len(imgs) > 1 and _is_header_image(_scene_text(imgs[0]["orig"]), header_lines, first_body_en):
        imgs = imgs[1:]
    scenes = []
    for k, sh in enumerate(shots):
        a, b = sh["covers"]
        start = 0.0 if k == 0 else max(0.0, lines[max(0, min(a, len(lines) - 1))]["t"] - audio_start)
        nxt = shots[k + 1]["covers"][0] if k + 1 < len(shots) else len(lines)
        end = audio_dur if k + 1 == len(shots) else max(start + 1.5, lines[max(0, min(nxt, len(lines) - 1))]["t"] - audio_start)
        im = imgs[k] if k < len(imgs) else None
        scenes.append({
            "i": sh["i"],
            "img": im["img"] if im else "",
            "crop": im["crop"] if im else 0.0,
            "img_name": im["name"] if im else "",
            "text": " ".join(g["en"] for g in lines[a:b + 1]),
            "prompt": sh["prompt"],
            "start": round(start, 2), "end": round(max(end, start + 1.5), 2),
            "dur": round(max(end - start, 1.5), 2), "shot": sh["shot"], "designed": False,
        })
    _normalize(scenes, audio_dur, min_dur=3.0)
    return {
        "lesson": no, "book": book, "source": "auto", "style": style, "aspect": aspect,
        "titleEn": title_en, "titleCn": title_cn,
        "world": "", "audio": audio,
        "audio_start": round(audio_start, 2),
        "raw_audio_dur": round(raw_audio_dur, 2),
        "audio_dur": round(audio_dur, 2),
        "subs": subs, "scenes": scenes, "aligned": len(scenes),
    }


def _plan_custom(raw_prompts, title="", clip_sec=5.0, style=None, aspect="16:9", dialogues=None):
    """自由剧本 / 分镜计划（不依赖课文音频，纯电影 / AI 短剧短片）。

    - 画面描述可以是英文，也可以是中文（用离线词表转成英文；模型不认中文）
    - dialogues：逐镜台词，作为中文字幕烧进成片；没填时若该镜是中文描述，就用它当字幕
    """
    style = P.get_style(style)["id"]
    aspect = "9:16" if str(aspect or "16:9").strip() == "9:16" else "16:9"
    cleaned = [str(x or "").strip() for x in (raw_prompts or []) if str(x or "").strip()][:12]
    if not cleaned:
        raise RuntimeError("请至少填写 1 条镜头画面描述")
    dlg = [str(x or "").strip() for x in (dialogues or [])][:len(cleaned)]
    dur = max(2.0, min(12.0, float(clip_sec or 5.0)))
    kinds = ["hook", "two", "ots", "close", "payoff"]
    total = len(cleaned)
    scenes, subs = [], []
    t = 0.0
    for i, text in enumerate(cleaned):
        shot_kind = kinds[i] if i < len(kinds) else ("payoff" if i == total - 1 else "two")
        prompt = P.enhance_prompt(text, shot_kind=shot_kind, style=style, aspect=aspect,
                                  index=i, total=total)
        if not prompt:
            raise RuntimeError(
                "第 %d 镜生成不出画面描述：中文里没有识别到可拍摄的人物/动作/场景，"
                "请改写这一镜或直接填英文画面描述" % (i + 1))
        if P.has_cjk(prompt):
            raise RuntimeError("第 %d 镜提示词仍含中文，文生视频模型无法理解，请改写这一镜" % (i + 1))
        scenes.append({
            "i": i, "shot": shot_kind, "img": "", "crop": 0.0, "img_name": "",
            "text": text[:160], "prompt": prompt, "designed": True,
            "start": round(t, 2), "end": round(t + dur, 2), "dur": round(dur, 2),
        })
        line = dlg[i] if i < len(dlg) and dlg[i] else (text if P.has_cjk(text) else "")
        if line:
            subs.append({"start": round(t, 2), "end": round(t + dur, 2), "cn": line[:90], "en": ""})
        t += dur
    title_txt = str(title or "").strip()[:48] or "AI 短剧片段"
    is_cn = bool(re.search(r"[\u4e00-\u9fff]", title_txt))
    return {
        "book": 0, "lesson": 0, "source": "custom", "style": style, "aspect": aspect,
        "titleEn": "AI CINEMATIC SHORT" if is_cn else title_txt,
        "titleCn": title_txt if is_cn else "",
        "world": "", "audio": None, "audio_dur": round(t, 2),
        "subs": subs, "scenes": scenes, "aligned": len(scenes),
    }


def _attach_trailer(p, book, no, style=None, aspect="16:9", trailer_hook=True):
    """在纯正文分镜前挂载电影预告片冷开场，并在预告片末尾抛出原声听力问题。"""
    p["trailer"] = None
    if not trailer_hook or not book or int(book) <= 0:
        return p
    bundle = P.body_bundle(book, no)
    q = bundle.get("question")
    if not q:
        return p
    lead_sec = 1.6
    hold_sec = 0.7
    total_dur = round(lead_sec + float(q["dur"]) + hold_sec, 2)

    # 预告片兜底静态图优先用无字幕 g00（若已去字幕），否则取正文首图，绝不出现原图烧录标题字
    ill_name = (BOOKS.get(int(book)) or BOOKS[3])["ill"]
    nosub_g00 = os.path.join(ROOT, "illustrations", "nosub", ill_name, "lesson%03d-g00.jpg" % int(no))
    if os.path.exists(nosub_g00):
        t_img, t_crop, t_name = nosub_g00, 0.0, os.path.basename(nosub_g00)
    elif p.get("scenes"):
        sc0 = p["scenes"][0]
        t_img, t_crop, t_name = sc0.get("img") or "", sc0.get("crop") or 0.0, sc0.get("img_name") or ""
    else:
        t_img, t_crop, t_name = "", 0.0, ""

    shifted = []
    for s in p["scenes"]:
        ns = dict(s)
        ns["i"] = int(s["i"]) + 1
        ns["start"] = round(float(s["start"]) + total_dur, 2)
        ns["end"] = round(float(s["end"]) + total_dur, 2)
        shifted.append(ns)

    trailer_scene = {
        "i": 0,
        "shot": "trailer",
        "is_trailer": True,
        "designed": True,
        "img": t_img,
        "crop": t_crop,
        "img_name": t_name,
        "text": "预告片结尾提问：%s" % q["text"],
        "prompt": P.trailer_prompt(book, no, lines=bundle["lines"], style=style, aspect=aspect),
        "start": 0.0,
        "end": total_dur,
        "dur": total_dur,
        "dim_at": lead_sec,
    }
    p["scenes"] = [trailer_scene] + shifted
    p["trailer"] = {
        "enabled": True,
        "text": q["text"],
        "cn": q.get("cn") or "",
        "q_start": q["start"],
        "q_end": q["end"],
        "q_dur": q["dur"],
        "lead_sec": lead_sec,
        "hold_sec": hold_sec,
        "total_dur": total_dur,
    }
    return p


def plan_video(book, no, style=None, aspect="16:9", mode="ai", trailer_hook=True):
    """生成分镜计划：
    - 开启 trailer_hook 时：第 0 镜为电影预告片冷开场（末尾抛出原声听力问题并落黑），随后无缝切入纯正文
    - 正文部分严格不含 Lesson X、标题、引导语、问句、片头片尾卡与角标
    """
    book = int(book or 1)
    mode = str(mode or "ai").strip().lower()
    if P.lesson(book, no):
        p = _plan_from_prompts(book, no, style=style, aspect=aspect)
    else:
        p = _plan_auto(book, no, style=style, aspect=aspect)
    if p.get("native_audio"):
        p["trailer"] = None
    else:
        p = _attach_trailer(p, book, no, style=style, aspect=aspect, trailer_hook=bool(trailer_hook))
    if not is_custom_plan(p):
        _attach_render_meta(p, tail_sec=TAIL_SEC)
    return p


def is_custom_plan(p):
    return p.get("source") == "custom"


# ------------------------------------------------------------------ 任务管理

def lan_url(port=8801):
    """局域网访问地址：手机与电脑同一 WiFi 时，扫码/粘贴即可在微信里打开成片。"""
    ip = "127.0.0.1"
    try:
        import socket
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sk.connect(("8.8.8.8", 80))
        ip = sk.getsockname()[0]
        sk.close()
    except Exception:  # noqa: BLE001
        pass
    return {"ip": ip, "port": int(port), "url": "http://%s:%d/video" % (ip, int(port))}


def open_folder():
    """在资源管理器里打开成片目录（本机操作）。"""
    try:
        os.makedirs(OUT, exist_ok=True)
        import subprocess  # noqa: PLC0415
        subprocess.Popen(["explorer", os.path.normpath(OUT)])
        return {"ok": True, "dir": OUT}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "err": str(e)[:200]}


def _trim_jobs(items):
    """仅保留最近 JOBS_KEEP 条任务记录；运行中/排队中任务优先保留以免中断批次。"""
    active_ids = {j.get("id") for j in items if j.get("status") in ("queued", "running")}
    extra_budget = max(0, JOBS_KEEP - len(active_ids))
    out = []
    used_extra = 0
    for j in items:
        if j.get("id") in active_ids:
            out.append(j)
        elif used_extra < extra_budget:
            out.append(j)
            used_extra += 1
    return out


def jobs():
    return _trim_jobs(_jload(JOBS_PATH, []))


def _upsert(job):
    with _LOCK:
        items = [j for j in _jload(JOBS_PATH, []) if j.get("id") != job["id"]]
        items.insert(0, job)
        _jsave(JOBS_PATH, _trim_jobs(items))


MAIL_SENT = os.path.join(STATE, "mail_sent.json")
_MAIL_LOCK = threading.Lock()


def _mail_sent_before(mp4):
    """同一支成片只发一次：按文件名 + 字节数去重（重新生成会变大小，会再发）。"""
    try:
        rec = _jload(MAIL_SENT, {}).get(os.path.basename(mp4)) or {}
        return rec.get("size") == os.path.getsize(mp4)
    except Exception:  # noqa: BLE001
        return False


def _mail_mark(mp4):
    try:
        d = _jload(MAIL_SENT, {})
        d[os.path.basename(mp4)] = {"size": os.path.getsize(mp4), "at": _now()}
        if len(d) > 500:
            d = dict(sorted(d.items(), key=lambda kv: kv[1].get("at", ""), reverse=True)[:500])
        _jsave(MAIL_SENT, d)
    except Exception:  # noqa: BLE001
        pass


def _mail_async(jid, mp4_paths):
    """每新生成一部视频发一封邮件（mp4 + 封面）。只发本次真正产出的文件。"""
    try:
        import mailer  # noqa: PLC0415
        if not mailer.configured():
            return
        paths = [f for f in (mp4_paths or []) if f and str(f).lower().endswith(".mp4")
                 and os.path.exists(f)]
        if not paths:
            return
        job = next((j for j in jobs() if j.get("id") == jid), {})

        def _worker():
            with _MAIL_LOCK:
                for mp4 in paths:
                    if _mail_sent_before(mp4):
                        _log(jid, "邮件跳过（已发过）：%s" % os.path.basename(mp4))
                        continue
                    poster = os.path.splitext(mp4)[0] + ".jpg"
                    files = [mp4] + ([poster] if os.path.exists(poster) else [])
                    res = mailer.send_video(files, job)
                    if res.get("ok"):
                        _mail_mark(mp4)
                    _log(jid, "邮件：%s → %s" % (os.path.basename(mp4),
                                                 res.get("detail") or res.get("err") or ""))

        threading.Thread(target=_worker, daemon=True).start()
    except Exception as e:  # noqa: BLE001
        try:
            _log(jid, "邮件同步失败：%s" % str(e)[:160])
        except Exception:  # noqa: BLE001
            pass


def _parse_epoch(ts_str):
    if not ts_str:
        return 0.0
    try:
        return time.mktime(time.strptime(str(ts_str)[:19], "%Y-%m-%d %H:%M:%S"))
    except Exception:  # noqa: BLE001
        return 0.0


def _update_stage_times(job, now=None):
    now = float(now if now is not None else time.time())
    step, done = _pipeline_step(job)
    if step < 0:
        return
    st_low = str(job.get("status") or "").lower()
    terminal = done or st_low in ("failed", "error", "cancelled")
    times = dict(job.get("stage_times") or {})
    t0 = _parse_epoch(job.get("started_at") or job.get("created_at")) or now
    if "0" not in times and step >= 0:
        times["0"] = {"start": t0}
    for k in range(0, min(step, 7)):
        sk = str(k)
        ent = dict(times.get(sk) or {})
        if "start" not in ent:
            continue
        if "end" not in ent:
            ent["end"] = now
        times[sk] = ent
    if not done and 0 <= step <= 6:
        sk = str(step)
        ent = dict(times.get(sk) or {})
        if "start" not in ent:
            ent["start"] = now if step > 0 else t0
        if terminal and "end" not in ent:
            ent["end"] = now
        times[sk] = ent
    if done:
        for sk, ent in list(times.items()):
            ent = dict(ent or {})
            if "start" in ent and "end" not in ent:
                ent["end"] = now
            times[sk] = ent
    job["stage_times"] = times


def _patch(job_id, **kw):
    with _LOCK:
        items = _jload(JOBS_PATH, [])
        job = next((j for j in items if j.get("id") == job_id), None)
        if job:
            job.update(kw)
            if any(k in kw for k in ("stage", "status", "progress")):
                try:
                    _update_stage_times(job)
                except Exception:  # noqa: BLE001
                    pass
            _jsave(JOBS_PATH, _trim_jobs(items))


def _log(job_id, msg):
    with _LOCK:
        items = _jload(JOBS_PATH, [])
        job = next((j for j in items if j.get("id") == job_id), None)
        if not job:
            return
        lines = (job.get("logs") or [])[-120:] + ["[%s] %s" % (time.strftime("%H:%M:%S"), msg)]
        job["logs"] = lines
        _jsave(JOBS_PATH, _trim_jobs(items))


def submit(payload):
    if V.config().get("paused") and not payload.get("force"):
        return {"ok": False, "paused": True, "err": "视频生产已暂停：当前不接收新的生成任务（恢复需把 video_config.json 的 paused 设为 false）"}
    mode = str(payload.get("mode") or "custom").strip().lower()
    if mode not in ("ai", "custom", "drama"):
        return {"ok": False, "err": "仅支持 AI 动态短剧模式（drama / custom / ai）"}

    cfg = V.config()
    strategy = str(payload.get("strategy") or cfg.get("strategy") or "quality_a14b")
    style = P.get_style(payload.get("style") or cfg.get("style"))["id"]
    aspect = "9:16" if str(payload.get("aspect") or cfg.get("aspect") or "16:9").strip() == "9:16" else "16:9"
    letterbox = bool(payload.get("letterbox") if "letterbox" in payload else cfg.get("letterbox", False))
    trailer_hook = bool(payload.get("trailer_hook") if "trailer_hook" in payload else cfg.get("trailer_hook", True))
    if aspect != "16:9":
        letterbox = False
    try:
        seed = int(payload["seed"]) if "seed" in payload and payload["seed"] not in ("", None) else int(cfg.get("seed", -1))
    except (TypeError, ValueError):
        seed = -1

    is_kaggle = mode in ("ai", "custom", "drama")
    custom_prompts = []
    custom_dialogues = []
    custom_title = ""
    project_id = ""
    episode_id = ""
    tts_enabled = payload.get("tts_enabled", True)
    tts_voice = str(payload.get("tts_voice") or "").strip()
    tts_rate = str(payload.get("tts_rate") or "").strip()
    bgm_enabled = payload.get("bgm_enabled", True)
    bgm_mood = str(payload.get("bgm_mood") or "tension").strip()
    clip_sec = round((int(cfg.get("frames") or 121) - 1) / float(cfg.get("fps") or 24), 2)

    if mode == "drama":
        import drama_store as DS  # noqa: PLC0415
        project_id = str(payload.get("project_id") or "").strip()
        episode_id = str(payload.get("episode_id") or "").strip()
        if not project_id or not episode_id:
            return {"ok": False, "err": "缺少 project_id 或 episode_id"}
        plan_engine = "minimax_h3" if strategy in ("minimax_h3_comfy", "minimax_h3_medium") else "wan22"
        try:
            dplan = DS.compile_plan(project_id, episode_id, engine=plan_engine)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "err": str(exc)[:200]}
        if not dplan.get("scenes"):
            return {"ok": False, "err": "该分集没有分镜，请先添加镜头"}
        style = P.get_style(payload.get("style") or dplan.get("style"))["id"]
        aspect = "9:16" if str(payload.get("aspect") or dplan.get("aspect") or "9:16") == "9:16" else "16:9"
        letterbox = bool(dplan.get("letterbox", False)) if aspect == "16:9" else False
        book, no = 0, int(dplan.get("lesson") or 1)
        custom_title = str(dplan.get("titleCn") or dplan.get("titleEn") or "AI 短剧")[:48]
        tts_enabled = bool(payload.get("tts_enabled", dplan.get("tts_enabled", True)))
        tts_voice = tts_voice or str(dplan.get("tts_voice") or "")
        tts_rate = tts_rate or str(dplan.get("tts_rate") or "")
        bgm_enabled = bool(payload.get("bgm_enabled", dplan.get("bgm_enabled", True)))
        bgm_mood = str(payload.get("bgm_mood") or dplan.get("bgm_mood") or "tension")
        job_id = "vid_%s_%s" % (time.strftime("%Y%m%d-%H%M%S"), dplan.get("episode_code") or "DRAMA")
    elif mode == "custom":
        book, no = 0, 0
        raw_cp = payload.get("custom_prompts") or payload.get("prompts_list") or []
        if isinstance(raw_cp, str):
            raw_cp = raw_cp.splitlines()
        custom_prompts = [str(x or "").strip() for x in raw_cp if str(x or "").strip()][:12]
        if not custom_prompts:
            return {"ok": False, "err": "请至少填写 1 条自由剧本镜头提示词"}
        raw_dl = payload.get("dialogues") or []
        if isinstance(raw_dl, str):
            raw_dl = raw_dl.splitlines()
        # 保留空行，避免静默钩子首镜导致后续台词整体前移错位
        custom_dialogues = [str(x or "").strip() for x in raw_dl][:len(custom_prompts)]
        # 提交前就拦掉「中文写了但转不出画面」的镜头，避免排上队再失败
        for i, txt in enumerate(custom_prompts):
            if P.has_cjk(txt) and not P.cn_to_en(txt)["en"]:
                return {"ok": False,
                        "err": "第 %d 镜的中文描述里没有识别到可拍摄的人物/动作/场景，请改写这一镜或填英文画面描述" % (i + 1)}
        custom_title = str(payload.get("title") or "").strip()[:48]
        try:
            if payload.get("clip_sec"):
                clip_sec = max(2.0, min(12.0, float(payload["clip_sec"])))
        except (TypeError, ValueError):
            pass
        job_id = "vid_%s_CUSTOM" % time.strftime("%Y%m%d-%H%M%S")
    else:
        try:
            no = int(payload.get("lesson") or 1)
            book = int(payload.get("book") or 1)
        except (TypeError, ValueError):
            return {"ok": False, "err": "课次必须是数字"}
        if book not in BOOKS:
            return {"ok": False, "err": "册别只支持 1/2/3"}
        if not 1 <= no <= BOOKS[book]["total"]:
            return {"ok": False, "err": "%s 课次范围 1–%d" % (BOOKS[book]["name"], BOOKS[book]["total"])}
        job_id = "vid_%s_B%dL%03d" % (time.strftime("%Y%m%d-%H%M%S"), book, no)

    job = {
        "id": job_id,
        "book": book, "lesson": no, "mode": mode,
        "project_id": project_id, "episode_id": episode_id,
        "strategy": strategy if is_kaggle else "-",
        "style": style, "aspect": aspect, "letterbox": letterbox, "trailer_hook": trailer_hook, "seed": seed,
        "status": "queued", "stage": "排队中", "progress": 0,
        "created_at": _now(), "started_at": None, "finished_at": None,
        "scenes": 0, "duration": 0, "file": "", "poster": "", "error": "",
        "logs": [], "detail": {},
        "custom_title": custom_title, "custom_prompts": custom_prompts, "clip_sec": clip_sec,
        "custom_dialogues": custom_dialogues,
        "tts_enabled": bool(tts_enabled), "tts_voice": tts_voice, "tts_rate": tts_rate,
        "bgm_enabled": bool(bgm_enabled), "bgm_mood": bgm_mood,
        "overrides": {str(k): str(v)[:2000] for k, v in (payload.get("prompts") or {}).items()}
        if isinstance(payload.get("prompts"), dict) else {},
        "quota_handoff_count": int(payload.get("quota_handoff_count") or 0),
        "quota_tried_accounts": list(payload.get("quota_tried_accounts") or []),
        "handoff_from_job": str(payload.get("handoff_from_job") or ""),
        "carried_clips": {str(k): str(v) for k, v in (payload.get("carried_clips") or {}).items()
                          if v and os.path.exists(str(v))},
        **({"upscale_1080p": bool(payload["upscale_1080p"])} if "upscale_1080p" in payload else {}),
    }
    try:
        import checkpoint_store as CS  # noqa: PLC0415
        import random as _rnd  # noqa: PLC0415
        ck_key = str(payload.get("checkpoint_key") or CS.episode_key(job))
        job["checkpoint_key"] = ck_key
        ck_old = CS.load(ck_key) if is_kaggle else None
        if ck_old and ck_old.get("status") != "done" and not job["carried_clips"] and payload.get("use_checkpoint", True):
            job["carried_clips"] = dict(ck_old.get("done_clips") or {})
            if int(ck_old.get("resolved_seed", -1)) >= 0 and int(job.get("seed", -1)) < 0:
                job["seed"] = int(ck_old["resolved_seed"])
        if int(job.get("seed", -1)) >= 0:
            job["resolved_seed"] = int(job["seed"])
        elif is_kaggle:
            job["resolved_seed"] = _rnd.randint(1000, 999999)
    except Exception:  # noqa: BLE001
        job["checkpoint_key"] = ""
        job["resolved_seed"] = int(job.get("seed", -1))

    with ACC.LOCK:
        if is_kaggle:
            reasons = ACC.busy_reasons()
            if reasons:
                return {"ok": False, "err": "请等待当前 Kaggle 任务结束：" + "、".join(reasons)}
            pref = str(payload.get("backend") or cfg.get("backend") or "auto").strip().lower()
            # auto：Jupyter 在线就走直连，离线自动回落到 Kaggle API 推 kernel
            jup_online = bool(JE.status(timeout=6).get("online"))
            use_jupyter = (pref == "jupyter") or (pref == "auto" and jup_online)
            if use_jupyter and not jup_online:
                return {"ok": False, "err": "Jupyter 通道未在线：请在 Kaggle Notebook 用 VSCode 打开会话，再把代理链接填入视频工坊；"
                                              "或把提交通道改为「Kaggle API」"}
            # 提交前自动额度检查：当前账号剩余不足时直接切换到下一个额度最充足的账号
            pre_logs = []
            if (not use_jupyter) and bool(cfg.get("auto_switch_quota", True)):
                min_t = int(cfg.get("quota_min_target") or 20)
                cur_acc = ACC.active_account()
                cur_rem = _check_account_remaining_min(cur_acc) if cur_acc else None
                if cur_acc and cur_rem is not None and cur_rem < min_t:
                    nxt = _pick_next_quota_account(exclude_ids=[cur_acc["id"]], min_remaining_min=min_t)
                    if nxt:
                        sw = ACC.switch(nxt["id"])
                        if sw.get("ok"):
                            pre_logs.append("[%s] 提交前额度检测：@%s 仅剩 %dm，已自动切换至 @%s（剩 %s）" % (
                                time.strftime("%H:%M:%S"), cur_acc["id"], cur_rem, nxt["id"],
                                nxt.get("remaining_label") or ("%dm" % nxt["remaining_min"])))
            if pre_logs:
                job["logs"] = pre_logs
            try:
                account = ACC.ensure_active(purpose="video", require_api=not use_jupyter)
            except (ValueError, RuntimeError) as exc:
                return {"ok": False, "err": str(exc)}
            job["account_id"] = account["id"]
            job["account_username"] = account.get("username") or account["id"]
            job["backend"] = "jupyter" if use_jupyter else "kaggle_api"
            job["video_slug"] = JE.mask_url(JE.get_url()) if use_jupyter else account["video_kernel_resolved"]
        _upsert(job)
        if mode == "drama":
            try:
                import drama_store as DS  # noqa: PLC0415
                DS.mark_episode_job(project_id, episode_id, "queued", job_id=job_id)
            except Exception:  # noqa: BLE001
                pass
        if is_kaggle:
            ACC.reserve_job("AI 视频任务")
        t = threading.Thread(target=_run, args=(job,), daemon=True, name=job["id"])
        _THREADS[job["id"]] = t
        try:
            t.start()
        except Exception:
            if is_kaggle:
                ACC.release_job("AI 视频任务")
            _patch(job["id"], status="failed", error="任务线程未能启动", finished_at=_now())
            return {"ok": False, "err": "任务线程未能启动"}
    return {"ok": True, "id": job["id"], "job": job}


def _build_plan_for_job(job):
    style = job.get("style") or P.DEFAULT_STYLE
    aspect = job.get("aspect") or "16:9"
    if job.get("mode") == "drama":
        import drama_store as DS  # noqa: PLC0415
        plan_engine = "minimax_h3" if job.get("strategy") in ("minimax_h3_comfy", "minimax_h3_medium") else "wan22"
        p = DS.compile_plan(job.get("project_id") or "", job.get("episode_id") or "", engine=plan_engine)
        p["style"] = style
        p["aspect"] = aspect
        p["letterbox"] = bool(job.get("letterbox", p.get("letterbox", False))) if aspect == "16:9" else False
        p["tts_enabled"] = bool(job.get("tts_enabled", p.get("tts_enabled", True)))
        p["tts_voice"] = job.get("tts_voice") or p.get("tts_voice") or ""
        p["tts_rate"] = job.get("tts_rate") or p.get("tts_rate") or ""
        p["bgm_enabled"] = bool(job.get("bgm_enabled", p.get("bgm_enabled", True)))
        p["bgm_mood"] = job.get("bgm_mood") or p.get("bgm_mood") or "tension"
        if "upscale_1080p" in job:
            p["upscale_1080p"] = bool(job["upscale_1080p"])
        for k, v in (job.get("overrides") or {}).items():
            for sc in p["scenes"]:
                if str(sc["i"]) == str(k):
                    sc["prompt"] = v
                    sc["designed"] = True
        return p
    if job.get("mode") == "custom":
        p = _plan_custom(
            job.get("custom_prompts") or [],
            title=job.get("custom_title") or "",
            clip_sec=job.get("clip_sec") or 5.0,
            style=style,
            aspect=aspect,
            dialogues=job.get("custom_dialogues") or [],
        )
        p["tts_enabled"] = bool(job.get("tts_enabled", True))
        p["tts_voice"] = job.get("tts_voice") or ""
        p["tts_rate"] = job.get("tts_rate") or ""
        p["bgm_enabled"] = bool(job.get("bgm_enabled", True))
        p["bgm_mood"] = job.get("bgm_mood") or "tension"
        return p
    p = plan_video(
        job.get("book", 1), job["lesson"],
        style=style, aspect=aspect, mode=job.get("mode", "ai"),
        trailer_hook=bool(job.get("trailer_hook", True)),
    )
    for k, v in (job.get("overrides") or {}).items():
        for sc in p["scenes"]:
            if str(sc["i"]) == str(k):
                sc["prompt"] = v
                sc["designed"] = True
    return p


class QuotaExhaustedError(RuntimeError):
    """当前账号免费 GPU 额度不足或耗尽，需要切换下一账号接力续跑。"""


def _check_account_remaining_min(acc):
    """通过 Kaggle 官方 HTTP API 实时查询单个账号剩余免费 GPU 分钟数；失败返回 None。"""
    if not acc or not (acc.get("token") or acc.get("key")):
        return None
    try:
        import kaggle_session_oneclick as SO  # noqa: PLC0415
        info, _ = SO._fetch_quota_http(acc, timeout=12)
        if info:
            SO._quota_stamp(acc["id"], info, source="api_http")
            return int(info.get("remaining_min") or 0)
    except Exception:  # noqa: BLE001
        pass
    return None


def _pick_next_quota_account(exclude_ids=None, min_remaining_min=20):
    """刷新全部含 API 凭证账号的实时 GPU 额度，选出剩余额度最高且 >= min_remaining_min 的账号。"""
    excl = {str(x) for x in (exclude_ids or [])}
    try:
        import kaggle_session_oneclick as SO  # noqa: PLC0415
        _, accts = SO._accounts_list()
        cands = []
        for a in accts:
            aid = str(a.get("id") or "")
            if not aid or aid in excl or not (a.get("token") or a.get("key")):
                continue
            info, _ = SO._fetch_quota_http(a, timeout=12)
            if not info:
                continue
            SO._quota_stamp(aid, info, source="api_http")
            rem = int(info.get("remaining_min") or 0)
            if rem >= int(min_remaining_min):
                cands.append({"id": aid, "remaining_min": rem,
                              "remaining_label": info.get("remaining_label") or ("%dm" % rem)})
        cands.sort(key=lambda x: -x["remaining_min"])
        return cands[0] if cands else None
    except Exception:  # noqa: BLE001
        return None


def _harvest_partial_clips(jid, slug, carried=None, job=None, total_scenes=0):
    """尽力下载旧任务已产出的 scene_*.mp4 与锁脸关键帧，并写入持久化断点库。"""
    merged = {}
    for k, v in (carried or {}).items():
        if v and os.path.exists(str(v)):
            merged[str(k)] = str(v)
    kf_paths = []
    if slug:
        try:
            got = V.download(os.path.join(WORK, jid, "clips"), exts=(".mp4", ".png", ".json"), slug=slug)
            for path in got:
                bn = os.path.basename(path)
                m = re.search(r"scene_(\d+)\.mp4$", bn)
                if m and os.path.getsize(path) > 10000:
                    merged[str(int(m.group(1)))] = path
                elif (bn.startswith(("kf_", "char_")) and bn.endswith(".png")) or bn == "kf_manifest.json":
                    kf_paths.append(path)
        except Exception:  # noqa: BLE001
            pass
    if job is not None and (merged or kf_paths):
        try:
            import checkpoint_store as CS  # noqa: PLC0415
            ck_key = job.get("checkpoint_key") or CS.episode_key(job)
            CS.save_clips(ck_key, job, total_scenes=total_scenes or job.get("scenes") or 0,
                          clip_map=merged, kf_paths=kf_paths,
                          resolved_seed=job.get("resolved_seed"), status="partial")
        except Exception:  # noqa: BLE001
            pass
    return merged


def resume_checkpoint(ep_key):
    """手动/自动从持久化断点库恢复未完成分镜（保留 seed、已生成镜头与锁脸关键帧）。"""
    import checkpoint_store as CS  # noqa: PLC0415
    ck = CS.load(ep_key)
    if not ck:
        return {"ok": False, "err": "断点不存在或已清理"}
    if not ck.get("done_clips") and not ck.get("kf_files"):
        return {"ok": False, "err": "该断点暂无可复用分镜或关键帧"}
    payload = {
        "mode": ck.get("mode") or "drama",
        "project_id": ck.get("project_id") or "",
        "episode_id": ck.get("episode_id") or "",
        "strategy": ck.get("strategy") or "minimax_h3_comfy",
        "style": ck.get("style") or "cn_drama",
        "aspect": ck.get("aspect") or "9:16",
        "letterbox": bool(ck.get("letterbox", False)),
        "seed": int(ck["resolved_seed"]) if int(ck.get("resolved_seed", -1)) >= 0 else -1,
        "backend": "kaggle_api",
        "tts_enabled": ck.get("tts_enabled"),
        "tts_voice": ck.get("tts_voice") or "",
        "tts_rate": ck.get("tts_rate") or "",
        "bgm_enabled": ck.get("bgm_enabled"),
        "bgm_mood": ck.get("bgm_mood") or "",
        "custom_title": ck.get("title") or "",
        "custom_prompts": ck.get("custom_prompts") or [],
        "custom_dialogues": ck.get("custom_dialogues") or [],
        "clip_sec": ck.get("clip_sec") or 3.0,
        "prompts": ck.get("overrides") or {},
        "checkpoint_key": ck["key"],
        "carried_clips": dict(ck.get("done_clips") or {}),
        "quota_handoff_count": 0,
        "quota_tried_accounts": [],
    }
    return submit(payload)


def _is_quota_failure_msg(msg):
    low = str(msg or "").lower()
    return any(k in low for k in ("quota", "exceeded", "out of gpu", "gpu limit", "insufficient", "limit reached", "cancelled", "cancelacknowledged"))


def _maybe_handoff_quota(job, err_msg, manage_reservation=True):
    """当未完成任务遇到额度不足/耗尽时：保存已完成分镜 → 释放旧锁 → 自动切换下一有额度账号 → 重新提交续跑。"""
    cfg = V.config()
    if not bool(cfg.get("auto_switch_quota", True)):
        return None
    if job.get("backend") == "jupyter":
        return None
    jid = job["id"]
    cur_id = str(job.get("account_id") or "")
    handoffs = int(job.get("quota_handoff_count") or 0)
    max_h = int(cfg.get("quota_max_handoffs") or 3)
    if handoffs >= max_h:
        _log(jid, "已达自动切号接力上限（%d 次），停止继续切号" % max_h)
        return None
    tried = list(job.get("quota_tried_accounts") or [])
    if cur_id and cur_id not in tried:
        tried.append(cur_id)
    min_t = int(cfg.get("quota_min_target") or 20)
    nxt = _pick_next_quota_account(exclude_ids=tried, min_remaining_min=min_t)
    if not nxt:
        _log(jid, "额度不足触发自动切号，但暂无其他剩余 ≥%dm 的可用 API 账号" % min_t)
        return None
    partial = _harvest_partial_clips(jid, str(job.get("video_slug") or ""), job.get("carried_clips"), job=job)
    _patch(jid, status="failed", stage="额度耗尽 · 已切号 @%s 续跑" % nxt["id"],
           error=str(err_msg)[:500], finished_at=_now())
    _log(jid, "额度不足（已保存 %d 段成片），自动切换至 @%s（剩余 %s）接力续跑" % (
        len(partial), nxt["id"], nxt["remaining_label"]))
    if manage_reservation:
        ACC.release_job("AI 视频任务")
    sw = ACC.switch(nxt["id"])
    if not sw.get("ok"):
        _log(jid, "自动切号失败：%s" % (sw.get("err") or ""))
        return None
    payload = {
        "mode": job.get("mode"), "book": job.get("book"), "lesson": job.get("lesson"),
        "project_id": job.get("project_id"), "episode_id": job.get("episode_id"),
        "strategy": job.get("strategy"), "style": job.get("style"), "aspect": job.get("aspect"),
        "letterbox": job.get("letterbox"), "trailer_hook": job.get("trailer_hook"),
        "seed": int(job["resolved_seed"]) if int(job.get("resolved_seed", -1)) >= 0 else job.get("seed", -1),
        "backend": "kaggle_api",
        "checkpoint_key": job.get("checkpoint_key") or "",
        "custom_title": job.get("custom_title"), "custom_prompts": job.get("custom_prompts"),
        "clip_sec": job.get("clip_sec"), "custom_dialogues": job.get("custom_dialogues"),
        "tts_enabled": job.get("tts_enabled"), "tts_voice": job.get("tts_voice"), "tts_rate": job.get("tts_rate"),
        "bgm_enabled": job.get("bgm_enabled"), "bgm_mood": job.get("bgm_mood"),
        "prompts": job.get("overrides") or {},
        "quota_handoff_count": handoffs + 1,
        "quota_tried_accounts": tried,
        "handoff_from_job": jid,
        "carried_clips": partial,
    }
    res = submit(payload)
    if res.get("ok"):
        _log(jid, "已自动创建接力任务：%s（账号 @%s）" % (res.get("id"), nxt["id"]))
        return res
    _log(jid, "接力任务提交失败：%s" % (res.get("err") or ""))
    return None


def _poll_and_download(jid, p, slug, t0=None, progress_base=20, account_id="", carried_clips=None):
    """统一轮询 Kaggle 视频 kernel 并实时同步日志/采样步数/各阶段进度；运行中实时监控额度。"""
    t0 = t0 or time.time()
    total_scenes = max(1, len(p.get("scenes") or []))
    done_clips = set()
    done_samples = set()
    encoded_clips = set()
    done_sr_shots = set()
    seen_kg = set()
    last_pct = int(progress_base)
    last_stage = "Kaggle 云端排队/启动"
    last_quota_chk = 0.0
    low_quota_hits = 0
    saw_budget_stop = False
    while True:
        st = V.status(slug, use_cache=True)
        elapsed = int(time.time() - t0)
        if st.get("transient"):
            time.sleep(max(20, int(V.config().get("poll_interval_sec") or 35)))
            continue
        status_low = (st.get("status") or "").lower()
        if status_low in ("error", "failed", "cancelled", "cancelacknowledged"):
            fail_msg = str(st.get("failure") or st.get("error") or status_low)
            cur_acc = ACC.active_account() if not account_id else next(
                (a for a in (ACC._read().get("accounts") or []) if a.get("id") == account_id), None)
            rem = _check_account_remaining_min(cur_acc) if cur_acc else None
            min_left = int(V.config().get("quota_handoff_min_left") or 2)
            if _is_quota_failure_msg(fail_msg) or (rem is not None and rem <= min_left):
                raise QuotaExhaustedError("Kaggle 任务因额度/中断终止（%s，剩余 %s 分钟）" % (fail_msg, rem if rem is not None else "未知"))
            raise RuntimeError("Kaggle 运行失败：%s" % fail_msg)
        if status_low == "complete":
            break
        if elapsed > int(V.config().get("job_timeout_sec") or 18000):
            raise RuntimeError("等待 Kaggle 超时（%ds）" % elapsed)
        # 周期性检测当前账号免费 GPU 额度，防止 Pay-to-Scale 账户超额计费或任务中途无声中断
        cfg_now = V.config()
        if bool(cfg_now.get("auto_switch_quota", True)) and time.time() - last_quota_chk >= 180:
            last_quota_chk = time.time()
            cur_acc = ACC.active_account() if not account_id else next(
                (a for a in (ACC._read().get("accounts") or []) if a.get("id") == account_id), None)
            rem = _check_account_remaining_min(cur_acc) if cur_acc else None
            min_left = int(cfg_now.get("quota_handoff_min_left") or 2)
            if rem is not None and rem <= min_left:
                low_quota_hits += 1
                _log(jid, "⚠ 检测到当前账号 @%s 剩余免费 GPU 额度仅 %dm（确认 %d/2）" % (
                    (cur_acc or {}).get("id") or account_id, rem, low_quota_hits))
                if low_quota_hits >= 2:
                    raise QuotaExhaustedError("账号 @%s 免费 GPU 额度仅剩 %dm，主动触发自动切号续跑" % (
                        (cur_acc or {}).get("id") or account_id, rem))
            else:
                low_quota_hits = 0
        if status_low == "queued":
            _patch(jid, stage="Kaggle 排队分配双 T4 · %ds" % elapsed, progress=last_pct)
            time.sleep(max(20, int(V.config().get("poll_interval_sec") or 35)))
            continue

        lines = V.logs(slug=slug, n=80, use_cache=True)
        latest_step_info = ""
        latest_step_frac = 0.0
        for raw_ln in lines:
            ln = raw_ln.strip()
            if "[kg]" in ln:
                if any(k in ln for k in ("encode ", "encoder done", "worker ready", "sample ", "moving vae", "clip ", "flux", "char ", "kf ", "i2v ", "h3 ", "h3boot", "h3run", "h3sr", "COMFY_READY", "encoded in", "done in", "cache freed", "SR ALL DONE", "FAIL", "WARN", "ALL DONE")):
                    if ln not in seen_kg:
                        seen_kg.add(ln)
                        _log(jid, _cloud_line_to_bjt(ln)[-200:])
                if "BUDGET_STOP" in ln:
                    saw_budget_stop = True
                if "installing deps" in ln and last_pct < 21:
                    last_pct, last_stage = 21, "Kaggle 安装依赖"
                if "h3 boot start" in ln and last_pct < 34:
                    last_pct, last_stage = 34, "部署 ComfyUI + 下载 H3 权重"
                if "COMFY_READY" in ln and last_pct < 44:
                    last_pct, last_stage = 44, "ComfyUI 就绪，准备 H3 编码"
                mh3e = re.search(r"h3run:.* (s\d+) encoded in", ln)
                if mh3e:
                    encoded_clips.add(mh3e.group(1))
                    pct_he = min(50, 44 + int(6 * len(encoded_clips) / max(1, total_scenes)))
                    if pct_he >= last_pct:
                        last_pct = pct_he
                        last_stage = "H3 Qwen3-VL 编码 %d/%d" % (len(encoded_clips), total_scenes)
                mh3r = re.search(r"h3run:.* (?:(g\d+)/)?(s\d+)/sample (submitted|running (\d+)s)", ln)
                if mh3r and last_pct < 72 and len(done_clips) < total_scenes:
                    gpu_tag = (" [%s]" % mh3r.group(1)) if mh3r.group(1) else ""
                    sec_n = int(mh3r.group(4) or 0)
                    sec_s = (" · %ss" % sec_n) if sec_n else ""
                    last_stage = "H3 采样 %s%s%s" % (mh3r.group(2), gpu_tag, sec_s)
                    # 按单镜参考时长平滑推进当前分镜内进度（完成前不跳至下一镜）
                    if sec_n > 0 and total_scenes > 0:
                        shot_frac = min(0.92, sec_n / 4200.0)
                        pct_hr = min(70, 50 + int(21.0 * (len(done_clips) + shot_frac) / max(1, total_scenes)))
                        last_pct = max(last_pct, pct_hr)
                mh3d = re.search(r"h3run:.* (s\d+) done in", ln)
                if mh3d:
                    done_clips.add(mh3d.group(1))
                    if last_pct < 72:
                        pct_hd = min(71, 50 + int(21 * len(done_clips) / max(1, total_scenes)))
                        last_pct = max(last_pct, pct_hd)
                        last_stage = "H3 原生音画完成 %d/%d 段" % (len(done_clips), total_scenes)
                if ("h3 sr start" in ln or "h3sr:" in ln) and last_pct < 72:
                    last_pct, last_stage = 72, "SeedVR2 1080p 超分准备中"
                msrs = re.search(r"h3sr:.*\bsr (s\d+) start \((g\d+)\b", ln)
                if msrs and last_pct < 79:
                    last_pct = max(last_pct, 72)
                    last_stage = "SeedVR2 1080p 超分 %s [%s]" % (msrs.group(1), msrs.group(2))
                msrb = re.search(r"h3sr:.*\[sr:(g\d+)\].*\b(Encoding|Upscaling|Decoding)\s+batch\s+(\d+)/(\d+)", ln)
                if msrb and last_pct < 79:
                    sg, sph, sb, stot = msrb.group(1), msrb.group(2), int(msrb.group(3)), max(1, int(msrb.group(4)))
                    ph_cn = {"Encoding": "编码", "Upscaling": "放大", "Decoding": "解码"}[sph]
                    ph_off = {"Encoding": 0.0, "Upscaling": 0.45, "Decoding": 0.72}[sph]
                    shot_base = len(done_sr_shots) / max(1, total_scenes)
                    pct_sr = min(78, 72 + int(7.0 * (shot_base + (ph_off + 0.28 * sb / stot) / max(1, total_scenes))))
                    last_pct = max(last_pct, pct_sr)
                    last_stage = "SeedVR2 超分%s [%s] %d/%d" % (ph_cn, sg, sb, stot)
                msr = re.search(r"h3sr:.* sr (s\d+) done in", ln)
                if msr:
                    done_sr_shots.add(msr.group(1))
                    last_pct = min(79, max(last_pct, 72 + int(7.0 * len(done_sr_shots) / max(1, total_scenes))))
                    last_stage = "SeedVR2 1080p 超分完成 %d/%d 段（%s）" % (len(done_sr_shots), total_scenes, msr.group(1))
                if "SR ALL DONE" in ln:
                    last_pct = max(last_pct, 79)
                    last_stage = "SeedVR2 1080p 超分全部完成"
                if "flux loading" in ln and last_pct < 22:
                    last_pct, last_stage = 22, "加载 FLUX.2-klein 锁脸模型"
                mch = re.search(r"\[kg\] char (\d+)/(\d+) done", ln)
                if mch and last_pct < 25:
                    last_pct = 23 + min(2, int(mch.group(1)))
                    last_stage = "角色定妆参考图 %s/%s" % (mch.group(1), mch.group(2))
                mkf = re.search(r"\[kg\] kf (\d+)/(\d+) done", ln)
                if mkf:
                    tot_k = max(1, int(mkf.group(2)))
                    pct_k = 25 + int(8 * int(mkf.group(1)) / tot_k)
                    if pct_k >= last_pct:
                        last_pct = pct_k
                        last_stage = "FLUX.2 关键帧 %s/%s" % (mkf.group(1), mkf.group(2))
                me = re.search(r"\[kg\] (?:i2v )?encode (\d+)/(\d+) done", ln)
                if me:
                    encoded_clips.add(int(me.group(1)))
                    tot_e = max(1, int(me.group(2)))
                    pct = 33 + int(4 * len(encoded_clips) / tot_e) if "i2v" in ln else 21 + int(4 * len(encoded_clips) / tot_e)
                    if pct >= last_pct:
                        last_pct = pct
                        last_stage = "GPU 编码提示词 %d/%d" % (len(encoded_clips), tot_e)
                if "loading transformer" in ln and last_pct < 26:
                    last_pct, last_stage = 26, "加载 Wan2.2 权重"
                if "loading i2v" in ln and last_pct < 38:
                    last_pct, last_stage = 38, "加载 Wan2.2-5B-Turbo I2V"
                if "worker ready" in ln and last_pct < 28:
                    last_pct, last_stage = 28, "双 T4 就绪，开始采样"
                ms = re.search(r"\[kg\] (?:i2v )?sample (\d+)/(\d+)", ln)
                if ms:
                    done_samples.add(int(ms.group(1)))
                    total_scenes = max(total_scenes, int(ms.group(2)))
                if "moving vae" in ln and last_pct < 64:
                    last_pct, last_stage = 64, "VAE float32 解码中"
                mc = re.search(r"\[kg\] clip (\d+)/(\d+) done", ln)
                if mc:
                    clip_no, tot_c = int(mc.group(1)), max(1, int(mc.group(2)))
                    total_scenes = max(total_scenes, tot_c)
                    done_clips.add(clip_no)
                    pct = min(71, 64 + int(7 * len(done_clips) / tot_c))
                    last_pct = max(last_pct, pct)
                    last_stage = "解码完成 %d/%d 段" % (len(done_clips), tot_c)
            # 识别 tqdm 采样步数（如 12/24 [02:36<02:42, 13.51s/it]）；跳过 FLUX 阶段以免误标成 H3 双卡采样
            mt = re.search(r"(\d+)/(\d+)\s+\[([^\]]+)\]", ln)
            if mt and ("s/it" in mt.group(3) or "it/s" in mt.group(3)) and last_pct >= 44:
                cur_s, tot_s = int(mt.group(1)), max(1, int(mt.group(2)))
                if tot_s >= 6:  # 兼容 8步 Turbo，跳过 Loading checkpoint shards 0/5 等小进度条
                    latest_step_frac = max(0.0, min(1.0, cur_s / float(tot_s)))
                    latest_step_info = "%d/%d步（%s）" % (cur_s, tot_s, mt.group(3).split(",")[-1].strip())

        if not done_clips and last_pct < 72 and (done_samples or latest_step_info):
            # 采样阶段按 2 卡并行估算总进度（28% -> 63%）
            in_flight = latest_step_frac * min(2, max(1, total_scenes - len(done_samples)))
            eff = min(float(total_scenes), len(done_samples) + in_flight)
            pct = min(63, 28 + int(35 * eff / max(1, total_scenes)))
            last_pct = max(last_pct, pct)
            last_stage = "双卡采样 %d/%d 段" % (len(done_samples), total_scenes)
            if latest_step_info:
                last_stage += " · " + latest_step_info

        if lines:
            sr_lines = [_cloud_line_to_bjt(x) for x in lines if any(k in str(x) for k in ("h3sr:", "h3 sr ", "SR ALL DONE"))][-80:]
            patch_kw = {"progress": last_pct, "stage": "%s · %ds" % (last_stage, elapsed),
                        "remote_logs": lines[-35:], "remote_sync_at": time.strftime("%H:%M:%S")}
            if sr_lines:
                patch_kw["sr_logs"] = sr_lines
            _patch(jid, **patch_kw)
        else:
            _patch(jid, progress=last_pct, stage="%s · %ds" % (last_stage, elapsed))
        time.sleep(max(20, int(V.config().get("poll_interval_sec") or 35)))

    _patch(jid, stage="下载云端片段", progress=72)
    got = V.download(os.path.join(WORK, jid, "clips"), exts=(".mp4", ".png", ".json", ".log"), slug=slug)
    clips = {}
    for k, v in (carried_clips or {}).items():
        if v and os.path.exists(str(v)):
            clips[int(k)] = str(v)
    kfs = 0
    kf_paths = []
    qa_kf_dir = os.path.join(STATE, "qa", jid + "_kf")
    sr_log_dir = os.path.join(STATE, "sr_logs")
    for path in got:
        bn = os.path.basename(path)
        m = re.search(r"scene_(\d+)\.mp4$", bn)
        if m:
            clips[int(m.group(1))] = path
        elif bn == "sr.log":
            try:
                import shutil as _sh  # noqa: PLC0415
                os.makedirs(sr_log_dir, exist_ok=True)
                dst_sr = os.path.join(sr_log_dir, jid + ".log")
                _sh.copy2(path, dst_sr)
                raw_sr = open(dst_sr, encoding="utf-8", errors="replace").read().splitlines()
                sr_bjt = [_cloud_line_to_bjt("[kg] h3sr: " + x) for x in raw_sr if x.strip()][-120:]
                _patch(jid, sr_logs=sr_bjt, sr_log_file=dst_sr)
                _log(jid, "已拉取云端超分日志 sr.log（%d 行，已归档至 state/sr_logs/）" % len(raw_sr))
            except OSError:
                pass
        elif (bn.startswith(("kf_", "char_")) and bn.endswith(".png")) or bn == "kf_manifest.json":
            kfs += 1
            kf_paths.append(path)
            try:
                import shutil as _sh  # noqa: PLC0415
                os.makedirs(qa_kf_dir, exist_ok=True)
                _sh.copy2(path, os.path.join(qa_kf_dir, bn))
            except OSError:
                pass
    _log(jid, "云端片段 %d 段已下载%s" % (len(clips), ("（含关键帧/定妆图 %d 张，已归档至 qa/）" % kfs) if kfs else ""))
    # 立即落盘进持久化断点库（开启只交付成片 1080p 且已收齐全部镜头时，不额外保存单镜 1080p 分镜副本）
    missing = [s["i"] for s in p["scenes"] if s["i"] not in clips]
    job_want_sr = bool(p.get("upscale_1080p", V.config().get("upscale_1080p", True)))
    skip_sr_shot_ckpt = job_want_sr and not bool(V.config().get("keep_sr_shots", False)) and not missing
    if (clips or kf_paths) and not skip_sr_shot_ckpt:
        try:
            import checkpoint_store as CS  # noqa: PLC0415
            cur_job = next((x for x in jobs() if x.get("id") == jid), None) or {"id": jid, "mode": "drama"}
            ck_key = cur_job.get("checkpoint_key") or CS.episode_key(cur_job)
            CS.save_clips(ck_key, cur_job, total_scenes=len(p.get("scenes") or []),
                          clip_map=clips, kf_paths=kf_paths,
                          resolved_seed=cur_job.get("resolved_seed"), status="partial")
        except Exception:  # noqa: BLE001
            pass
    if not clips:
        raise RuntimeError("云端没有产出片段，请查看 Kaggle 日志")
    if missing and saw_budget_stop:
        raise QuotaExhaustedError("云端按当前账号额度优雅停机（BUDGET_STOP），已存盘 %d/%d 镜，自动切换下一账号补齐剩余 %s" % (
            len(clips), len(p["scenes"]), missing))
    if missing:
        _log(jid, "缺 %d 段，改用相邻片段兜底：%s" % (len(missing), missing))
    return clips


def _finish_job(jid, p, clips, style, aspect, letterbox, strict_video=False):
    # MiniMax-H3 原生音画通道：保留 H3 生成的立体声中文口型对白与环境音效，严禁用 edge-tts 覆盖
    if p.get("native_audio") or p.get("engine") == "minimax_h3":
        _patch(jid, stage="合成 H3 原生音画与字幕")
        import h3_worker as HW  # noqa: PLC0415
        out_mp4 = HW.assemble(jid, p, clips)
        # 只交付成片 1080p：合成并校验通过后清理本地单镜 1080p 临时分镜文件，仅保留最终 1080p 成片
        cfg_fin = V.config()
        if bool(p.get("upscale_1080p", cfg_fin.get("upscale_1080p", True))) and not bool(cfg_fin.get("keep_sr_shots", False)) and os.path.isfile(out_mp4) and os.path.getsize(out_mp4) > 100000:
            rm_n = 0
            for _cp in list((clips or {}).values()):
                if _cp and os.path.isfile(_cp) and os.path.abspath(_cp) != os.path.abspath(out_mp4):
                    try:
                        os.remove(_cp)
                        rm_n += 1
                    except OSError:
                        pass
            if rm_n:
                _log(jid, "已清理单镜 1080p 临时分镜 %d 段（仅保留最终 1080p 成片）" % rm_n)
        poster = os.path.join(OUT, os.path.splitext(os.path.basename(out_mp4))[0] + ".jpg")
        try:
            R.poster(out_mp4, poster, at=2.2)
        except Exception:  # noqa: BLE001
            poster = ""
        _patch(
            jid, status="succeeded", stage="完成", progress=100,
            file=os.path.basename(out_mp4),
            poster=os.path.basename(poster) if poster else "",
            duration=round(R.probe_duration(out_mp4), 1),
            finished_at=_now(),
        )
        if p.get("source") == "drama" and p.get("project_id") and p.get("episode_id"):
            try:
                import drama_store as DS  # noqa: PLC0415
                DS.mark_episode_job(p["project_id"], p["episode_id"], "done", job_id=jid, mp4=os.path.basename(out_mp4))
            except Exception:  # noqa: BLE001
                pass
        try:
            import checkpoint_store as CS  # noqa: PLC0415
            cur_job = next((x for x in jobs() if x.get("id") == jid), None)
            if cur_job and cur_job.get("checkpoint_key"):
                CS.mark_done(cur_job["checkpoint_key"], os.path.basename(out_mp4))
        except Exception:  # noqa: BLE001
            pass
        _mail_async(jid, [out_mp4])
        return
    # 自由剧本 / 剧集短剧：本地多角色 TTS 配音 + 无版权氛围 BGM 混轨；失败自动降级绝不阻塞出片
    if p.get("source") in ("custom", "drama") and (p.get("subs") or p.get("bgm_enabled")):
        try:
            import video_dub as DUB  # noqa: PLC0415
            use_tts = bool(p.get("tts_enabled", True)) and DUB.enabled() and bool(p.get("subs"))
            use_bgm = bool(p.get("bgm_enabled", True)) and str(p.get("bgm_mood") or "tension") not in ("", "none", "off", "0")
            if use_tts or use_bgm:
                _patch(jid, stage="多角色配音 / BGM 混音")
                wav = DUB.build_track(
                    p.get("subs") or [], p.get("audio_dur") or 0,
                    os.path.join(_work_dir(jid), "dub.wav"),
                    voice=p.get("tts_voice") or None,
                    rate=p.get("tts_rate") or None,
                    bgm_mood=p.get("bgm_mood") or "tension",
                    tts_enabled=use_tts,
                    bgm_enabled=use_bgm,
                    log=lambda m: _log(jid, m),
                )
                if wav:
                    p["audio"] = wav
                    p["audio_start"] = 0.0
                    _log(jid, "音轨合成完成：%d 句台词（BGM=%s）" % (len(p.get("subs") or []), p.get("bgm_mood") if use_bgm else "off"))
                else:
                    _log(jid, "未生成音轨，成片仅保留字幕")
        except Exception as _e:  # noqa: BLE001
            _log(jid, "配音/BGM 异常，成片仅保留字幕：%s" % str(_e)[:120])
    out_mp4 = _assemble(jid, p, clips, style=style, aspect=aspect, letterbox=letterbox, strict_video=strict_video)
    poster = os.path.join(OUT, os.path.splitext(os.path.basename(out_mp4))[0] + ".jpg")
    try:
        tr = p.get("trailer") or {}
        at = float(tr.get("total_dur") or 0.0) + 2.2
        R.poster(out_mp4, poster, at=at)
    except Exception:  # noqa: BLE001
        poster = ""
    _patch(
        jid, status="succeeded", stage="完成", progress=100,
        file=os.path.basename(out_mp4),
        poster=os.path.basename(poster) if poster else "",
        duration=round(R.probe_duration(out_mp4), 1),
        finished_at=_now(),
    )
    if p.get("source") == "drama" and p.get("project_id") and p.get("episode_id"):
        try:
            import drama_store as DS  # noqa: PLC0415
            DS.mark_episode_job(p["project_id"], p["episode_id"], "done", job_id=jid, mp4=os.path.basename(out_mp4))
        except Exception:  # noqa: BLE001
            pass
    _mail_async(jid, [out_mp4])
    if p.get("book") and p.get("lesson") and clips:
        try:
            _mark_progress_done(p["book"], p["lesson"], out_mp4)
        except Exception:  # noqa: BLE001
            pass
    _log(jid, "成片完成：%s" % os.path.basename(out_mp4))


def submit_batch(payload):
    """一次性批量提交多节选中课文（串行队列，单账号独占执行）。"""
    mode = str(payload.get("mode") or "ai").strip().lower()
    if mode != "ai":
        return {"ok": False, "err": "已移除图文成片模式，批量生成仅支持 AI 动态视频（ai）"}

    raw_items = payload.get("items")
    pairs = []
    if isinstance(raw_items, list) and raw_items:
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            try:
                b = int(it.get("book") or 1)
                no = int(it.get("lesson") or 0)
            except (TypeError, ValueError):
                return {"ok": False, "err": "批次项册别/课次必须是数字"}
            pairs.append((b, no))
    elif isinstance(payload.get("lessons"), list) and payload.get("lessons"):
        try:
            b = int(payload.get("book") or 1)
            for no in payload.get("lessons"):
                pairs.append((b, int(no)))
        except (TypeError, ValueError):
            return {"ok": False, "err": "课次列表必须是数字"}
    else:
        return {"ok": False, "err": "请先勾选至少 1 节课文"}

    seen = set()
    uniq = []
    for b, no in pairs:
        if (b, no) in seen:
            continue
        seen.add((b, no))
        if b not in BOOKS:
            return {"ok": False, "err": "册别只支持 1/2/3"}
        if not 1 <= no <= BOOKS[b]["total"]:
            return {"ok": False, "err": "%s 课次范围 1–%d（发现 L%d）" % (BOOKS[b]["name"], BOOKS[b]["total"], no)}
        mp3 = os.path.join(ROOT, BOOKS[b]["audio"], "%03d.mp3" % no)
        if not os.path.exists(mp3):
            return {"ok": False, "err": "第%d册 L%02d 缺少课文音频，请取消勾选后再提交" % (b, no)}
        uniq.append((b, no))

    if not uniq:
        return {"ok": False, "err": "有效课次为空"}
    if len(uniq) > 60:
        return {"ok": False, "err": "单次批量上限 60 课，请分批提交"}

    cfg = V.config()
    strategy = str(payload.get("strategy") or cfg.get("strategy") or "quality_a14b")
    style = P.get_style(payload.get("style") or cfg.get("style"))["id"]
    aspect = "9:16" if str(payload.get("aspect") or cfg.get("aspect") or "16:9").strip() == "9:16" else "16:9"
    letterbox = bool(payload.get("letterbox") if "letterbox" in payload else cfg.get("letterbox", False))
    trailer_hook = bool(payload.get("trailer_hook") if "trailer_hook" in payload else cfg.get("trailer_hook", True))
    if aspect != "16:9":
        letterbox = False
    try:
        seed = int(payload["seed"]) if "seed" in payload and payload["seed"] not in ("", None) else int(cfg.get("seed", -1))
    except (TypeError, ValueError):
        seed = -1

    is_kaggle = mode == "ai"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    batch_id = "batch_%s" % stamp
    total = len(uniq)
    reserve_lbl = "批量 AI 视频（%s · %d 课）" % (batch_id, total)

    with ACC.LOCK:
        acct_info = {}
        if is_kaggle:
            reasons = ACC.busy_reasons()
            if reasons:
                return {"ok": False, "err": "请等待当前 Kaggle 任务结束：" + "、".join(reasons)}
            try:
                account = ACC.ensure_active(purpose="video")
            except (ValueError, RuntimeError) as exc:
                return {"ok": False, "err": str(exc)}
            acct_info = {
                "account_id": account["id"],
                "account_username": account.get("username") or account["id"],
                "video_slug": account["video_kernel_resolved"],
            }

        batch_jobs = []
        created_at = _now()
        for idx, (b, no) in enumerate(uniq, 1):
            jid = "vid_%s_%02d_B%dL%03d" % (stamp, idx, b, no)
            batch_jobs.append({
                "id": jid,
                "batch_id": batch_id,
                "batch_index": idx,
                "batch_total": total,
                "book": b, "lesson": no, "mode": mode,
                "strategy": strategy if is_kaggle else "-",
                "style": style, "aspect": aspect, "letterbox": letterbox, "trailer_hook": trailer_hook, "seed": seed,
                "status": "queued",
                "stage": "排队中（批次 %d/%d）" % (idx, total),
                "progress": 0,
                "created_at": created_at, "started_at": None, "finished_at": None,
                "scenes": 0, "duration": 0, "file": "", "poster": "", "error": "",
                "logs": ["[%s] 已加入批次 %s（第 %d/%d 课）" % (time.strftime("%H:%M:%S"), batch_id, idx, total)],
                "detail": {},
                "custom_title": "", "custom_prompts": [], "clip_sec": 0,
                "overrides": {},
                **acct_info,
            })

        with _LOCK:
            new_ids = {j["id"] for j in batch_jobs}
            existing = [x for x in _jload(JOBS_PATH, []) if x.get("id") not in new_ids]
            _jsave(JOBS_PATH, _trim_jobs(list(reversed(batch_jobs)) + existing))

        if is_kaggle:
            ACC.reserve_job(reserve_lbl)
        t = threading.Thread(
            target=_run_batch,
            args=(batch_id, [j["id"] for j in batch_jobs], is_kaggle, reserve_lbl, False),
            daemon=True,
            name="vbatch-" + batch_id,
        )
        _BATCH_THREADS[batch_id] = t
        try:
            t.start()
        except Exception:
            _BATCH_THREADS.pop(batch_id, None)
            if is_kaggle:
                ACC.release_job(reserve_lbl)
            for j in batch_jobs:
                _patch(j["id"], status="failed", stage="失败", error="批次线程未能启动", finished_at=_now())
            return {"ok": False, "err": "批次线程未能启动"}

    return {
        "ok": True,
        "batch_id": batch_id,
        "count": total,
        "ids": [j["id"] for j in batch_jobs],
        "strategy": strategy if is_kaggle else "-",
        "mode": mode,
        **acct_info,
    }


def cancel_batch(batch_id):
    """取消某批次尚未开始的排队任务（正在云端执行的单课完成后队列停止）。"""
    bid = str(batch_id or "").strip()
    if not bid:
        return {"ok": False, "err": "缺少 batch_id"}
    cancelled = 0
    with _LOCK:
        _BATCH_CANCELLED.add(bid)
        items = jobs()
        now = _now()
        for j in items:
            if j.get("batch_id") == bid and j.get("status") == "queued":
                j["status"] = "cancelled"
                j["stage"] = "已取消排队"
                j["finished_at"] = now
                j["logs"] = (j.get("logs") or [])[-120:] + ["[%s] 用户已取消该批次排队" % time.strftime("%H:%M:%S")]
                cancelled += 1
        if cancelled:
            _jsave(JOBS_PATH, _trim_jobs(items))
    if cancelled == 0 and bid not in _BATCH_THREADS:
        return {"ok": False, "err": "该批次没有可取消的排队任务"}
    return {"ok": True, "batch_id": bid, "cancelled": cancelled,
            "msg": "已取消 %d 个排队任务（若当前有正在执行的课，结束后将停止该批次）" % cancelled}


def _run_batch(batch_id, job_ids, is_kaggle=True, reserve_lbl="", resume_running=False):
    """按选中顺序串行执行同一批次的全部课文。"""
    try:
        for idx, jid in enumerate(job_ids):
            with _LOCK:
                is_cancel = batch_id in _BATCH_CANCELLED
                job = next((j for j in jobs() if j.get("id") == jid), None)
            if not job:
                continue
            if job.get("status") in ("succeeded", "failed", "cancelled"):
                continue
            if is_cancel:
                _patch(jid, status="cancelled", stage="批次已取消", finished_at=_now())
                continue
            if is_kaggle and job.get("account_id"):
                if (ACC.active_account() or {}).get("id") != job["account_id"]:
                    _patch(jid, status="cancelled", stage="账号已变化，已中止",
                           error="当前激活账号已变化，停止批次剩余任务", finished_at=_now())
                    continue
            if resume_running and job.get("status") == "running" and is_kaggle:
                _resume_ai(job)
                resume_running = False
            else:
                _run(job, manage_reservation=False)
            if idx + 1 < len(job_ids):
                time.sleep(2)
    finally:
        with _LOCK:
            _BATCH_THREADS.pop(batch_id, None)
            _BATCH_CANCELLED.discard(batch_id)
        if is_kaggle and reserve_lbl:
            ACC.release_job(reserve_lbl)


def _run(job, manage_reservation=True):
    jid = job["id"]
    is_kaggle = job["mode"] in ("ai", "custom", "drama")
    style = job.get("style") or P.DEFAULT_STYLE
    aspect = job.get("aspect") or "16:9"
    letterbox = bool(job.get("letterbox", False))
    try:
        _patch(jid, status="running", started_at=_now(), stage="准备分镜")
        p = _build_plan_for_job(job)
        if p.get("native_audio") and not job.get("native_engine_ready") and job.get("strategy") not in ("minimax_h3_comfy", "minimax_h3_medium"):
            raise RuntimeError(
                "本课已升级为原生音画短剧提示词（Kandinsky 6 模型同步生成角色配音/音效，含 <S> 台词标签），"
                "当前提交走的是 Wan2.2 无声模型通道，直接运行不会产出这段配音。请先确认原生音画样片效果后切换到原生音画引擎。"
            )
        _patch(jid, scenes=len(p["scenes"]), duration=p["audio_dur"], detail={
            "book": p.get("book", job.get("book", 1)),
            "titleEn": p["titleEn"], "titleCn": p["titleCn"],
            "source": p.get("source", "images"),
            "style": style, "aspect": aspect, "letterbox": letterbox,
            "scenes": [
                {
                    "i": s["i"], "shot": s.get("shot", ""),
                    "start": s["start"], "end": s["end"], "dur": s["dur"],
                    "text": s["text"], "prompt": (s.get("prompt") or "")[:400],
                }
                for s in p["scenes"]
            ],
            "audio_dur": p["audio_dur"],
        })
        _log(jid, "风格=%s | 画幅=%s | 分镜 %d 幕 | 时长 %.1fs" % (style, aspect, len(p["scenes"]), p["audio_dur"]))
        if is_kaggle:
            if (ACC.active_account() or {}).get("id") != job.get("account_id"):
                raise RuntimeError("账号状态已变化，拒绝以其他账号运行该任务")
            if job.get("backend") == "jupyter":
                clips = _run_ai_jupyter(jid, p, style=style, aspect=aspect, seed=job.get("seed", -1))
            else:
                clips = _run_ai(jid, p, job["strategy"], job["video_slug"],
                                style=style, aspect=aspect,
                                seed=(int(job["resolved_seed"]) if int(job.get("resolved_seed", -1)) >= 0 else job.get("seed", -1)),
                                account_id=job.get("account_id") or "",
                                carried_clips=job.get("carried_clips") or {},
                                ck_key=job.get("checkpoint_key") or "")
        else:
            clips = {}
        _finish_job(jid, p, clips, style=style, aspect=aspect, letterbox=letterbox, strict_video=is_kaggle)
    except QuotaExhaustedError as qe:
        handed = _maybe_handoff_quota(job, str(qe), manage_reservation=(is_kaggle and manage_reservation))
        if handed:
            manage_reservation = False  # 已在 _maybe_handoff_quota 内释放旧锁
            return
        try:
            _patch(jid, status="failed", stage="额度不足", error=str(qe)[:500], finished_at=_now())
            _log(jid, "失败：%s" % str(qe)[:300])
        except Exception:  # noqa: BLE001
            pass
    except Exception as e:  # noqa: BLE001
        if is_kaggle and _is_quota_failure_msg(str(e)):
            handed = _maybe_handoff_quota(job, str(e), manage_reservation=(is_kaggle and manage_reservation))
            if handed:
                manage_reservation = False
                return
        try:
            _patch(jid, status="failed", stage="失败", error=str(e)[:500], finished_at=_now())
            _log(jid, "失败：%s" % str(e)[:300])
        except Exception:  # noqa: BLE001
            pass
    finally:
        if is_kaggle and manage_reservation:
            ACC.release_job("AI 视频任务")


def _run_ai(jid, p, strategy, slug, style=None, aspect="16:9", seed=-1, account_id="", carried_clips=None, ck_key=""):
    """把分镜推到选中账号的 Kaggle 双 T4 kernel 并轮询下载（支持断点跳过、关键帧跨号复用、BUDGET_STOP）。"""
    import video_notebook as NB  # noqa: PLC0415
    import checkpoint_store as CS  # noqa: PLC0415

    _patch(jid, stage="准备云端素材", progress=10)
    _log(jid, "策略：%s | 风格：%s | 画幅：%s" % (strategy, style or p.get("style"), aspect))
    skip_shots = sorted(int(k) for k in (carried_clips or {}).keys())
    if skip_shots and all(int(s["i"]) in skip_shots for s in (p.get("scenes") or [])):
        _log(jid, "全部 %d 段分镜已由前序任务完成，直接跳过云端重跑进入合成" % len(skip_shots))
        return {int(k): str(v) for k, v in (carried_clips or {}).items() if v and os.path.exists(str(v))}
    # 按当前账号剩余免费额度计算优雅停机预算（留 8 分钟余量），让 Kaggle 正常收尾发布已完成镜头
    max_rt_sec = 0
    try:
        cur_acc = next((a for a in (ACC._read().get("accounts") or []) if a.get("id") == account_id), None) or ACC.active_account()
        cur_rem = _check_account_remaining_min(cur_acc)
        if cur_rem is not None and cur_rem > 0 and bool(V.config().get("auto_switch_quota", True)):
            max_rt_sec = max(600, int((cur_rem - 8) * 60))
            _log(jid, "按账号 @%s 剩余额度（%dm）设定云端预算：%dm（到期自动存盘停机切号）" % (
                (cur_acc or {}).get("id") or account_id, cur_rem, max_rt_sec // 60))
    except Exception:  # noqa: BLE001
        max_rt_sec = 0
    # 恢复前序断点锁脸关键帧（base64 JPEG），跨账号人脸 100% 一致
    seed_kf_b64 = {}
    if ck_key:
        ck = CS.load(ck_key)
        if ck and ck.get("kf_files"):
            missing = [int(s["i"]) for s in (p.get("scenes") or []) if int(s["i"]) not in skip_shots]
            seed_kf_b64 = CS.encode_kf_b64(ck["kf_files"], priority_shots=missing)
            if seed_kf_b64:
                _log(jid, "已嵌入 %d 张前序锁脸关键帧/定妆图供断点续跑复用" % len(seed_kf_b64))
    if skip_shots:
        _log(jid, "断点续跑：跳过已完成镜头 %s，仅生成剩余分镜" % skip_shots)
    mail_cfg = None
    if strategy in ("minimax_h3_comfy", "minimax_h3_medium"):
        try:
            import mailer as _MAIL  # noqa: PLC0415
            if _MAIL.configured():
                mail_cfg = _MAIL._load()
                _log(jid, "已启用分镜完成云端直发邮件（整片合成后再次发送）")
        except Exception as _me:  # noqa: BLE001
            _log(jid, "WARN 云端单镜邮件未启用：%s" % str(_me)[:80])
            mail_cfg = None
    code = NB.build_code(p, strategy=strategy, job_id=jid, style=style, aspect=aspect, seed=seed,
                         skip_shots=skip_shots, max_runtime_sec=max_rt_sec, seed_kf_b64=seed_kf_b64,
                         mail_cfg=mail_cfg)
    _log(jid, "notebook 体积 %.1f KB" % (len(code) / 1024.0))
    pushed = V.push_notebook(code, slug=slug, gpu=True)
    real_slug = str(pushed.get("ref") or slug).strip()
    if real_slug and real_slug != slug:
        _patch(jid, video_slug=real_slug)
        slug = real_slug
    _log(jid, "已推送 kernel：%s（v%s）" % (slug, pushed.get("version")))
    _patch(jid, stage="Kaggle 云端生成", progress=20)
    return _poll_and_download(jid, p, slug, t0=time.time(), progress_base=20,
                              account_id=account_id, carried_clips=carried_clips)


def _jupyter_cleanup(jid=""):
    """清掉上次会话遗留的 pack/video 后台进程：它们会占住 GPU 显存与系统内存，导致新任务 OOM。"""
    try:
        res = JE.exec_code(
            "import os, signal, subprocess\n"
            "keep = {os.getpid()}\n"
            "out = subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True).stdout\n"
            "killed = []\n"
            "for ln in out.splitlines()[1:]:\n"
            "    parts = ln.strip().split(None, 1)\n"
            "    if len(parts) < 2 or not parts[0].isdigit():\n"
            "        continue\n"
            "    pid = int(parts[0]); cmd = parts[1]\n"
            "    if pid in keep:\n"
            "        continue\n"
            "    if any(k in cmd for k in ('pack_worker.py', 'pack_runner.py', 'video_runner.py')):\n"
            "        try:\n"
            "            os.killpg(os.getpgid(pid), signal.SIGKILL); killed.append(pid)\n"
            "        except Exception:\n"
            "            try:\n"
            "                os.kill(pid, signal.SIGKILL); killed.append(pid)\n"
            "            except Exception:\n"
            "                pass\n"
            "print('CLEANED:' + ','.join(map(str, killed)))\n",
            timeout=30,
        )
        line = next((ln for ln in (res.get("stdout") or "").splitlines() if ln.startswith("CLEANED:")), "")
        ids = [x for x in line.replace("CLEANED:", "").split(",") if x.strip()]
        if ids and jid:
            _log(jid, "已清理 Jupyter 残留进程 %d 个：%s" % (len(ids), ",".join(ids)[:80]))
        return ids
    except Exception as exc:  # noqa: BLE001
        if jid:
            _log(jid, "清理残留进程失败（忽略）：%s" % str(exc)[:120])
        return []


def _run_ai_jupyter(jid, p, style=None, aspect="16:9", seed=-1):
    """单课 AI 视频：在 Kaggle Notebook 的交互式 Jupyter（VSCode 会话）里跑，不在本机 push kernel。"""
    import video_notebook as NB  # noqa: PLC0415

    if not JE.status().get("online"):
        raise RuntimeError("Jupyter 通道未在线：请先在 Kaggle Notebook 用 VSCode 打开会话并填入代理链接")
    _jupyter_cleanup(jid)
    lkey = str(p.get("episode_code") or lesson_key(p.get("book") or 1, p["lesson"]))
    cfg = V.config()
    code = NB.build_pack_code([p], job_id=jid, style=style or p.get("style"), aspect=aspect,
                              seed=seed, session_budget_sec=int(cfg.get("job_timeout_sec") or 3600))
    _log(jid, "Jupyter 通道：分镜脚本 %.1f KB（%s · %d 幕）" % (len(code) / 1024.0, lkey, len(p["scenes"])))
    try:
        JE.exec_code(
            "import os\n"
            "d = '/kaggle/working/outputs'\n"
            "os.makedirs(d, exist_ok=True)\n"
            "for fn in os.listdir(d):\n"
            "  if fn.startswith('%s_scene_'):\n"
            "    try: os.remove(os.path.join(d, fn))\n"
            "    except Exception: pass\n" % lkey,
            timeout=20,
        )
    except Exception:  # noqa: BLE001
        pass

    last_err = None
    for att in range(3):
        try:
            JE.upload_text("video_runner.py", code, timeout=90)
            last_err = None
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            _log(jid, "上传脚本重试 %d/3：%s" % (att + 1, str(exc)[:100]))
            time.sleep(2.0 * (att + 1))
    if last_err:
        raise last_err

    pid = 0
    for att in range(3):
        try:
            pid = JE.start_background("video_runner.py", log_rel="video_live.log", pid_rel="video.pid")
            last_err = None
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            _log(jid, "启动后台进程重试 %d/3：%s" % (att + 1, str(exc)[:100]))
            time.sleep(2.0 * (att + 1))
    if last_err:
        raise last_err
    _patch(jid, remote_pid=pid, stage="Jupyter 后台生成中（PID %d）" % pid, progress=22)

    t0 = time.time()
    timeout = int(cfg.get("job_timeout_sec") or 7200)
    seen = set()
    lines = []
    net_err = 0
    done = False
    finished = 0
    total = max(1, len(p["scenes"]))
    while True:
        time.sleep(12)
        elapsed = int(time.time() - t0)
        try:
            raw = JE.read_text("video_live.log", timeout=20)
            net_err = 0
        except Exception as exc:  # noqa: BLE001
            net_err += 1
            _patch(jid, stage="Jupyter 网络波动重试 %d/10 · %ds" % (net_err, elapsed))
            if net_err >= 10:
                raise RuntimeError("Jupyter 会话连接中断（已运行 %ds）：%s" % (elapsed, str(exc)[:120]))
            continue
        lines = [ln.strip() for ln in raw.replace("\r", "\n").splitlines() if ln.strip()]
        step = ""
        for ln in lines[-160:]:
            if "[kg]" in ln and ln not in seen:
                seen.add(ln)
                if any(k in ln for k in ("installing deps", "loading", "encoder done", "clip ", "sample ", "FAIL", "WARN", "ALL DONE", "PACK DONE")):
                    _log(jid, ln[-200:])
                mc = re.search(r"\[kg\] (?:lesson \S+ )?clip (\d+)/(\d+)", ln)
                if mc:
                    finished = max(finished, int(mc.group(1)))
                if "PACK DONE" in ln:
                    done = True
            m = re.search(r"(\d+)/(\d+)\s+\[([^\]]+)\]", ln)
            if m and ("s/it" in m.group(3) or "it/s" in m.group(3)) and int(m.group(2)) >= 10:
                step = "%s/%s步（%s）" % (m.group(1), m.group(2), m.group(3).split(",")[-1].strip())
        pct = min(70, 24 + int(46 * finished / float(total)))
        parts = ["Jupyter直连 · 片段 %d/%d" % (finished, total)]
        if step:
            parts.append(step)
        parts.append("%.1f分" % (elapsed / 60.0))
        _patch(jid, progress=max(22, pct), stage=" · ".join(parts), remote_logs=lines[-30:])
        if done:
            break
        if elapsed > timeout:
            raise RuntimeError("等待 Jupyter 生成超时（%ds）" % elapsed)
        if pid and elapsed % 60 < 12:
            try:
                if not JE.is_pid_alive(pid):
                    break
            except Exception:  # noqa: BLE001
                pass

    _patch(jid, stage="下载云端片段", progress=72)
    try:
        entries = JE.list_dir("outputs", timeout=25)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("读取 Jupyter 输出目录失败：%s" % str(exc)[:120])
    dl_dir = os.path.join(WORK, jid, "clips")
    os.makedirs(dl_dir, exist_ok=True)
    clips = {}
    for ent in entries:
        nm = str(ent.get("name") or "")
        m = re.match(r"^%s_scene_(\d+)\.mp4$" % lkey, nm, re.I)
        if not m:
            continue
        dst = os.path.join(dl_dir, nm)
        if not os.path.exists(dst):
            JE.download_file("outputs/" + nm, dst, timeout=240)
        clips[int(m.group(1))] = dst
    if not clips:
        tail = " | ".join(lines[-3:])[:300] if lines else "无日志"
        raise RuntimeError("Jupyter 通道未产出片段：%s" % tail)
    _log(jid, "Jupyter 片段已下载 %d/%d 段" % (len(clips), total))
    return clips


def lesson_key(book, no):
    return "B%dL%03d" % (int(book), int(no))


def _load_progress():
    """读取断点台账，并与成片目录（项目根 video/）现有 _ai.mp4 对齐（被删文件自动移出已完成）。"""
    data = _jload(PROGRESS_PATH, {})
    if not isinstance(data, dict):
        data = {}
    cleaned = {}
    changed = False
    for k, rec in data.items():
        if not isinstance(rec, dict):
            changed = True
            continue
        fn = str(rec.get("file") or "")
        if fn and os.path.isfile(os.path.join(OUT, fn)):
            cleaned[k] = rec
        else:
            changed = True
    # 若磁盘上已有外部/历史生成的 _ai.mp4（B1L001_ai.mp4），自动补录进断点台账
    if os.path.isdir(OUT):
        for fn in os.listdir(OUT):
            m = re.search(r"_(B(\d)L(\d{3}))_ai\.mp4$", fn, re.I)
            if m:
                lkey = m.group(1).upper()
                if lkey not in cleaned:
                    fp = os.path.join(OUT, fn)
                    cleaned[lkey] = {
                        "key": lkey, "book": int(m.group(2)), "lesson": int(m.group(3)),
                        "file": fn, "duration": round(R.probe_duration(fp) or 0.0, 1),
                        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(fp))),
                    }
                    changed = True
    if changed:
        _jsave(PROGRESS_PATH, cleaned)
    return cleaned


def _mark_progress_done(book, no, out_mp4, account_id="", cfg_meta=None):
    lkey = lesson_key(book, no)
    with _LOCK:
        data = _jload(PROGRESS_PATH, {})
        if not isinstance(data, dict):
            data = {}
        data[lkey] = {
            "key": lkey, "book": int(book), "lesson": int(no),
            "file": os.path.basename(out_mp4),
            "duration": round(R.probe_duration(out_mp4) or 0.0, 1),
            "account_id": account_id or "",
            "meta": cfg_meta or {},
            "finished_at": _now(),
        }
        _jsave(PROGRESS_PATH, data)


def _clear_progress_by_file(safe_name):
    with _LOCK:
        data = _jload(PROGRESS_PATH, {})
        if not isinstance(data, dict):
            return
        drop = [k for k, v in data.items() if isinstance(v, dict) and v.get("file") == safe_name]
        if not drop:
            m = re.search(r"_(B\dL\d{3})_ai\.mp4$", safe_name, re.I)
            if m and m.group(1).upper() in data:
                drop.append(m.group(1).upper())
        for k in drop:
            data.pop(k, None)
        if drop:
            _jsave(PROGRESS_PATH, data)


def progress_summary(book=1):
    """返回指定册别的断点完成状态与单会话（8h20m）建议打包课数。"""
    import video_notebook as NB  # noqa: PLC0415

    book = int(book or 1)
    cfg = V.config()
    prog = _load_progress()
    all_ls = [x["no"] for x in lessons(book) if x.get("audio")]
    done = [no for no in all_ls if lesson_key(book, no) in prog]
    pending = [no for no in all_ls if lesson_key(book, no) not in prog]
    est_sec = NB.estimate_lesson_sec(cfg.get("width") or 832, cfg.get("height") or 480,
                                     cfg.get("frames") or 81, cfg.get("steps") or 24)
    # 留 ~12 分钟给依赖安装 + GPU0 编码 + 权重加载 + 收尾解码
    rec_cnt = max(1, int((PACK_BUDGET_SEC - 720) // max(300.0, est_sec)))
    return {
        "ok": True,
        "book": book,
        "total": len(all_ls),
        "done_count": len(done),
        "pending_count": len(pending),
        "done_lessons": done,
        "pending_lessons": pending,
        "next_pack_lessons": pending[:rec_cnt],
        "recommended_pack_count": min(len(pending), rec_cnt),
        "est_lesson_min": round(est_sec / 60.0, 1),
        "session_budget_hours": round(PACK_BUDGET_SEC / 3600.0, 2),
        "kaggle_gpu_cap_hours": 12,
    }


def submit_pack(payload):
    """从断点处一次性打包多课推入单个 Kaggle GPU Kernel（填满 9h 会话上限，避免反复排队/重复加载权重）。"""
    if V.config().get("paused") and not payload.get("force"):
        return {"ok": False, "paused": True, "err": "视频生产已暂停：当前不接收新的打包任务（恢复需把 video_config.json 的 paused 设为 false）"}
    import video_notebook as NB  # noqa: PLC0415

    book = int(payload.get("book") or 1)
    if book not in BOOKS:
        return {"ok": False, "err": "册别只支持 1/2/3"}
    cfg = V.config()
    style = P.get_style(payload.get("style") or cfg.get("style"))["id"]
    aspect = "9:16" if str(payload.get("aspect") or cfg.get("aspect") or "16:9").strip() == "9:16" else "16:9"
    letterbox = bool(payload.get("letterbox") if "letterbox" in payload else cfg.get("letterbox", False))
    trailer_hook = bool(payload.get("trailer_hook") if "trailer_hook" in payload else cfg.get("trailer_hook", True))
    if aspect != "16:9":
        letterbox = False
    try:
        seed = int(payload["seed"]) if "seed" in payload and payload["seed"] not in ("", None) else int(cfg.get("seed", -1))
    except (TypeError, ValueError):
        seed = -1
    budget_sec = int(payload.get("session_budget_sec") or PACK_BUDGET_SEC)
    budget_sec = max(1800, min(46800, budget_sec))  # 0.5h..13h

    prog = _load_progress()
    raw_items = payload.get("items")
    chosen = []
    if isinstance(raw_items, list) and raw_items:
        for it in raw_items:
            if not isinstance(it, dict):
                continue
            b, no = int(it.get("book") or book), int(it.get("lesson") or 0)
            if b in BOOKS and 1 <= no <= BOOKS[b]["total"] and lesson_key(b, no) not in prog:
                mp3 = os.path.join(ROOT, BOOKS[b]["audio"], "%03d.mp3" % no)
                if os.path.exists(mp3) and (b, no) not in chosen:
                    chosen.append((b, no))
    else:
        est_sec = NB.estimate_lesson_sec(cfg.get("width") or 832, cfg.get("height") or 480,
                                         cfg.get("frames") or 81, cfg.get("steps") or 24)
        cap_n = max(1, min(60, int(payload.get("max_lessons") or ((budget_sec - 720) // max(300.0, est_sec)))))
        for x in lessons(book):
            no = x["no"]
            if x.get("audio") and lesson_key(book, no) not in prog:
                chosen.append((book, no))
                if len(chosen) >= cap_n:
                    break
    if not chosen:
        return {"ok": False, "err": "当前册没有待生成的未完成课文（全部已完成或已无可用音频）"}

    pack_items = [{"book": b, "lesson": no, "key": lesson_key(b, no)} for b, no in chosen]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    jid = "pack_%s_%s-%s" % (stamp, pack_items[0]["key"], pack_items[-1]["key"])
    reserve_lbl = "断点打包 AI 视频（%d 课：%s..%s）" % (len(pack_items), pack_items[0]["key"], pack_items[-1]["key"])

    with ACC.LOCK:
        reasons = ACC.busy_reasons()
        if reasons:
            return {"ok": False, "err": "请等待当前任务结束：" + "、".join(reasons)}
        pref = str(payload.get("backend") or cfg.get("backend") or "auto").strip().lower()
        use_jupyter = (pref == "jupyter") or (pref == "auto" and bool(JE.status().get("online")))
        if use_jupyter:
            j_st = JE.status()
            if not j_st.get("online"):
                return {"ok": False, "err": "Jupyter URL 未在线：%s" % (j_st.get("err") or "请检查链接是否过期")}
            account = ACC.active_account() or {"id": "jupyter", "username": "jupyter", "video_kernel_resolved": JE.mask_url(JE.get_url())}
            backend_name = "jupyter"
            target_slug = JE.mask_url(JE.get_url())
        else:
            try:
                account = ACC.ensure_active(purpose="video")
            except (ValueError, RuntimeError) as exc:
                return {"ok": False, "err": str(exc)}
            backend_name = "kaggle_api"
            target_slug = account["video_kernel_resolved"]
        job = {
            "id": jid,
            "book": book,
            "lesson": pack_items[0]["lesson"],
            "mode": "pack",
            "backend": backend_name,
            "strategy": "pack-jupyter" if use_jupyter else "pack",
            "style": style, "aspect": aspect, "letterbox": letterbox, "trailer_hook": trailer_hook, "seed": seed,
            "session_budget_sec": budget_sec,
            "pack_lessons": pack_items,
            "completed_lessons": [],
            "account_id": account["id"],
            "account_username": account.get("username") or account["id"],
            "video_slug": target_slug,
            "remote_pid": 0,
            "status": "queued", "stage": "准备打包 %d 课（%s）" % (len(pack_items), "Jupyter 直连" if use_jupyter else "Kaggle API"), "progress": 0,
            "created_at": _now(), "started_at": None, "finished_at": None,
            "scenes": len(pack_items) * 6, "duration": 0, "file": "", "poster": "", "error": "",
            "logs": ["[%s] 准备断点打包 %d 课：%s … %s（上限 %.1fh · 通道=%s）" % (
                time.strftime("%H:%M:%S"), len(pack_items), pack_items[0]["key"], pack_items[-1]["key"], budget_sec / 3600.0, backend_name)],
            "detail": {},
            "custom_title": "%d课连跑 (%s–%s)" % (len(pack_items), pack_items[0]["key"], pack_items[-1]["key"]),
            "custom_prompts": [], "clip_sec": 0, "overrides": {},
        }
        _upsert(job)
        ACC.reserve_job(reserve_lbl)
        target_fn = _run_pack_jupyter if use_jupyter else _run_pack
        t = threading.Thread(target=target_fn, args=(job, reserve_lbl, False), daemon=True, name=jid)
        _THREADS[jid] = t
        try:
            t.start()
        except Exception:
            ACC.release_job(reserve_lbl)
            _patch(jid, status="failed", stage="失败", error="打包任务线程未能启动", finished_at=_now())
            return {"ok": False, "err": "打包任务线程未能启动"}

    return {
        "ok": True, "id": jid, "count": len(pack_items), "backend": backend_name,
        "lessons": pack_items, "budget_hours": round(budget_sec / 3600.0, 2),
        "account_username": job["account_username"], "video_slug": job["video_slug"],
    }


def _poll_pack(jid, pack_items, slug, t0=None):
    t0 = t0 or time.time()
    total_ls = max(1, len(pack_items))
    done_ls = set()
    done_clips = set()
    seen_kg = set()
    last_pct = 20
    last_stage = "Kaggle 排队分配双 T4"
    while True:
        st = V.status(slug, use_cache=True)
        elapsed = int(time.time() - t0)
        if st.get("transient"):
            time.sleep(max(20, int(V.config().get("poll_interval_sec") or 35)))
            continue
        s_low = (st.get("status") or "").lower()
        if s_low in ("error", "failed", "cancelled", "cancelacknowledged"):
            raise RuntimeError("Kaggle 打包任务失败：%s" % (st.get("failure") or st.get("error") or s_low))
        if s_low == "complete":
            break
        if elapsed > int(V.config().get("job_timeout_sec") or 33600):
            raise RuntimeError("等待 Kaggle 打包任务超时（%ds）" % elapsed)
        if s_low == "queued":
            _patch(jid, stage="Kaggle 排队分配双 T4 · %ds" % elapsed, progress=last_pct)
            time.sleep(max(20, int(V.config().get("poll_interval_sec") or 35)))
            continue
        lines = V.logs(slug=slug, n=100, use_cache=True)
        latest_step = ""
        cur_lesson = ""
        for raw_ln in lines:
            ln = raw_ln.strip()
            if "[kg]" in ln:
                if any(k in ln for k in ("encode ", "encoder done", "loading transformer", "LESSON_DONE", "lesson ", "sample ", "moving vae", "BUDGET_STOP", "DISK_STOP", "FATAL", "WARN", "FAIL", "PACK DONE")):
                    if ln not in seen_kg:
                        seen_kg.add(ln)
                        _log(jid, _cloud_line_to_bjt(ln)[-200:])
                ml = re.search(r"\[kg\] LESSON_DONE (B\dL\d{3})", ln)
                if ml:
                    done_ls.add(ml.group(1))
                mc = re.search(r"\[kg\] lesson (B\dL\d{3}) clip (\d+)/(\d+) done", ln)
                if mc:
                    done_clips.add((mc.group(1), int(mc.group(2))))
                    cur_lesson = mc.group(1)
                ms = re.search(r"\[kg\] sample (B\dL\d{3}) (\d+)/(\d+)", ln)
                if ms:
                    cur_lesson = ms.group(1)
                if "FATAL WARN_BLANK" in ln:
                    last_stage = "首课检测到黑屏，已自动止损中止"
            mt = re.search(r"(\d+)/(\d+)\s+\[([^\]]+)\]", ln)
            if mt and ("s/it" in mt.group(3) or "it/s" in mt.group(3)) and int(mt.group(2)) >= 10:
                latest_step = "%s/%s步（%s）" % (mt.group(1), mt.group(2), mt.group(3).split(",")[-1].strip())
        pct = min(74, 20 + int(54 * len(done_ls) / total_ls))
        last_pct = max(last_pct, pct)
        parts = ["连跑 %d/%d 课" % (len(done_ls), total_ls)]
        if cur_lesson:
            parts.append("当前 " + cur_lesson)
        if latest_step:
            parts.append(latest_step)
        parts.append("%.1f分" % (elapsed / 60.0))
        last_stage = " · ".join(parts)
        if lines:
            _patch(jid, progress=last_pct, stage=last_stage,
                   completed_lessons=sorted(done_ls),
                   remote_logs=lines[-40:], remote_sync_at=time.strftime("%H:%M:%S"))
        else:
            _patch(jid, progress=last_pct, stage=last_stage, completed_lessons=sorted(done_ls))
        time.sleep(max(20, int(V.config().get("poll_interval_sec") or 35)))


def _download_and_assemble_pack(jid, job, plans_by_key):
    slug = job["video_slug"]
    style = job.get("style") or P.DEFAULT_STYLE
    aspect = job.get("aspect") or "16:9"
    letterbox = bool(job.get("letterbox", False))
    dl_dir = os.path.join(WORK, jid, "clips")
    _patch(jid, stage="批量下载云端片段", progress=76)
    got = V.download(dl_dir, exts=(".mp4", ".json"), slug=slug)
    by_lesson = {}
    for fp in got:
        bn = os.path.basename(fp)
        m = re.match(r"^(B\dL\d{3})_scene_(\d+)\.mp4$", bn, re.I)
        if m:
            by_lesson.setdefault(m.group(1).upper(), {})[int(m.group(2))] = fp
    _log(jid, "已下载 %d 个文件，涉及 %d 课" % (len(got), len(by_lesson)))

    assembled = []
    cfg_snap = {k: V.config().get(k) for k in ("width", "height", "frames", "steps")}
    total_ls = max(1, len(by_lesson))
    for idx, (lkey, clips) in enumerate(sorted(by_lesson.items()), 1):
        p = plans_by_key.get(lkey)
        if not p:
            continue
        expected = len(p["scenes"])
        if len(clips) < expected:
            _log(jid, "跳过未完课 %s（仅 %d/%d 段，下次从断点重跑）" % (lkey, len(clips), expected))
            continue
        _patch(jid, stage="本地合成 %d/%d · %s" % (idx, total_ls, lkey), progress=78 + int(20 * idx / total_ls))
        try:
            sub_jid = "%s_%s" % (jid[:18], lkey)
            out_mp4 = _assemble(sub_jid, p, clips, style=style, aspect=aspect, letterbox=letterbox, strict_video=True)
            poster = os.path.join(OUT, os.path.splitext(os.path.basename(out_mp4))[0] + ".jpg")
            try:
                tr = p.get("trailer") or {}
                R.poster(out_mp4, poster, at=float(tr.get("total_dur") or 0.0) + 2.2)
            except Exception:  # noqa: BLE001
                pass
            _mark_progress_done(p["book"], p["lesson"], out_mp4, account_id=job.get("account_id") or "", cfg_meta=cfg_snap)
            assembled.append(lkey)
            _mail_async(jid, [out_mp4])
            _log(jid, "完成归档 %s → %s" % (lkey, os.path.basename(out_mp4)))
        except Exception as exc:  # noqa: BLE001
            _log(jid, "合成失败 %s：%s" % (lkey, str(exc)[:200]))
    shutil.rmtree(os.path.join(WORK, jid), ignore_errors=True)
    return assembled


def _sync_jupyter_outputs(jid, job, plans_by_key, assembled_set):
    """实时扫描远端 outputs/ 目录：某课全部片段就绪后立刻下载并本机合成归档。"""
    try:
        entries = JE.list_dir("outputs", timeout=20)
    except Exception:  # noqa: BLE001
        return []
    by_lesson = {}
    for ent in entries:
        nm = str(ent.get("name") or "")
        m = re.match(r"^(B\dL\d{3})_scene_(\d+)\.mp4$", nm, re.I)
        if m:
            by_lesson.setdefault(m.group(1).upper(), {})[int(m.group(2))] = nm
    newly_done = []
    style = job.get("style") or P.DEFAULT_STYLE
    aspect = job.get("aspect") or "16:9"
    letterbox = bool(job.get("letterbox", False))
    cfg_snap = {k: V.config().get(k) for k in ("width", "height", "frames", "steps")}
    for lkey, fmap in sorted(by_lesson.items()):
        if lkey in assembled_set:
            continue
        p = plans_by_key.get(lkey)
        if not p or len(fmap) < len(p["scenes"]):
            continue
        dl_dir = os.path.join(WORK, jid, lkey)
        os.makedirs(dl_dir, exist_ok=True)
        clips = {}
        try:
            _log(jid, "检测到 %s 全部 %d 段已完成，开始实时下载并合成…" % (lkey, len(fmap)))
            for si, rname in sorted(fmap.items()):
                dst = os.path.join(dl_dir, rname)
                if not os.path.exists(dst):
                    JE.download_file("outputs/" + rname, dst, timeout=180)
                clips[si] = dst
            sub_jid = "%s_%s" % (jid[:18], lkey)
            out_mp4 = _assemble(sub_jid, p, clips, style=style, aspect=aspect, letterbox=letterbox, strict_video=True)
            poster = os.path.join(OUT, os.path.splitext(os.path.basename(out_mp4))[0] + ".jpg")
            try:
                tr = p.get("trailer") or {}
                R.poster(out_mp4, poster, at=float(tr.get("total_dur") or 0.0) + 2.2)
            except Exception:  # noqa: BLE001
                pass
            _mark_progress_done(p["book"], p["lesson"], out_mp4, account_id=job.get("account_id") or "", cfg_meta=cfg_snap)
            _mail_async(jid, [out_mp4])
            assembled_set.add(lkey)
            newly_done.append(lkey)
            _log(jid, "实时归档完成 %s → %s" % (lkey, os.path.basename(out_mp4)))
        except Exception as exc:  # noqa: BLE001
            _log(jid, "实时下载/合成 %s 失败（稍后重试）：%s" % (lkey, str(exc)[:180]))
        finally:
            if lkey in assembled_set:
                shutil.rmtree(dl_dir, ignore_errors=True)
    return newly_done


def _run_pack_jupyter(job, reserve_lbl="", resume_only=False):
    import video_notebook as NB  # noqa: PLC0415

    jid = job["id"]
    pack_items = job.get("pack_lessons") or []
    style = job.get("style") or P.DEFAULT_STYLE
    aspect = job.get("aspect") or "16:9"
    assembled_set = set(job.get("completed_lessons") or [])
    try:
        plans = []
        plans_by_key = {}
        for it in pack_items:
            p = plan_video(it["book"], it["lesson"], style=style, aspect=aspect, mode="ai",
                           trailer_hook=bool(job.get("trailer_hook", True)))
            if p.get("native_audio") and not job.get("native_engine_ready") and job.get("strategy") not in ("minimax_h3_comfy", "minimax_h3_medium"):
                raise RuntimeError(
                    "打包内包含原生音画短剧课程（Kandinsky 6 原生配音提示词），与当前 Wan2.2 无声打包通道不兼容，"
                    "请切换到原生音画引擎后再提交打包任务。"
                )
            plans.append(p)
            plans_by_key[it["key"]] = p

        pid = int(job.get("remote_pid") or 0)
        if not resume_only:
            _patch(jid, status="running", started_at=_now(), stage="上传打包脚本至 Jupyter", progress=8)
            _jupyter_cleanup(jid)
            code = NB.build_pack_code(
                plans, job_id=jid, style=style, aspect=aspect, seed=job.get("seed", -1),
                session_budget_sec=int(job.get("session_budget_sec") or PACK_BUDGET_SEC),
            )
            # 先清旧输出/日志，避免混入历史片段
            try:
                JE.exec_code("import os, shutil\nos.makedirs('/kaggle/working/outputs', exist_ok=True)\n"
                             "for fn in os.listdir('/kaggle/working/outputs'):\n"
                             "  fp = os.path.join('/kaggle/working/outputs', fn)\n"
                             "  try: os.remove(fp) if os.path.isfile(fp) else shutil.rmtree(fp)\n"
                             "  except Exception: pass\n", timeout=20)
            except Exception:  # noqa: BLE001
                pass
            # 上传与启动带 3 次退避重试，避免代理瞬时抖动导致任务直接失败
            last_up_err = None
            for att in range(3):
                try:
                    JE.upload_text("pack_runner.py", code, timeout=90)
                    last_up_err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_up_err = exc
                    _log(jid, "上传 pack_runner.py 重试 %d/3：%s" % (att + 1, str(exc)[:100]))
                    time.sleep(2.0 * (att + 1))
            if last_up_err:
                raise last_up_err
            last_st_err = None
            for att in range(3):
                try:
                    pid = JE.start_background("pack_runner.py", log_rel="pack_live.log", pid_rel="pack.pid")
                    last_st_err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_st_err = exc
                    _log(jid, "启动后台进程重试 %d/3：%s" % (att + 1, str(exc)[:100]))
                    time.sleep(2.0 * (att + 1))
            if last_st_err:
                raise last_st_err
            _patch(jid, remote_pid=pid, stage="Jupyter 后台已启动（PID %d）" % pid, progress=12)
            _log(jid, "已上传 pack_runner.py（%.1f KB）并启动后台 PID=%d" % (len(code) / 1024.0, pid))
        else:
            _log(jid, "服务重启后自动续接 Jupyter 后台任务 PID=%d" % pid)

        t0 = time.time()
        seen_kg = set()
        net_errs = 0
        last_pct = max(12, int(job.get("progress") or 12))
        total_ls = max(1, len(pack_items))
        while True:
            time.sleep(15)
            elapsed = int(time.time() - t0)
            try:
                raw_log = JE.read_text("pack_live.log", timeout=20)
                net_errs = 0
            except Exception as exc:  # noqa: BLE001
                net_errs += 1
                _patch(jid, stage="Jupyter 网络波动重试 %d/12 · %s" % (net_errs, str(exc)[:60]))
                if net_errs >= 12:
                    raise RuntimeError("Jupyter 会话连接中断（连续 12 次失败，已下载 %d 课均已落盘保存）" % len(assembled_set))
                continue

            lines = [ln.strip() for ln in raw_log.replace("\r", "\n").splitlines() if ln.strip()]
            skip = ("Warning: Looks like", "Fetching ", "Loading weights:", "Disabling torchao", "/usr/local/lib", "warnings.warn(")
            clean_lines = [ln for ln in lines if not ln.startswith(skip)]
            latest_step = ""
            cur_lesson = ""
            pack_finished = False
            for ln in clean_lines[-120:]:
                if "[kg]" in ln:
                    if any(k in ln for k in ("installing deps", "torch ", "encode ", "encoder done", "loading transformer", "LESSON_DONE", "lesson ", "sample ", "moving vae", "BUDGET_STOP", "DISK_STOP", "FATAL", "WARN", "FAIL", "PACK DONE")):
                        if ln not in seen_kg:
                            seen_kg.add(ln)
                            _log(jid, ln[-200:])
                    if "PACK DONE" in ln:
                        pack_finished = True
                    mc = re.search(r"\[kg\] (?:lesson|sample) (B\dL\d{3})", ln)
                    if mc:
                        cur_lesson = mc.group(1)
                mt = re.search(r"(\d+)/(\d+)\s+\[([^\]]+)\]", ln)
                if mt and ("s/it" in mt.group(3) or "it/s" in mt.group(3)) and int(mt.group(2)) >= 10:
                    latest_step = "%s/%s步（%s）" % (mt.group(1), mt.group(2), mt.group(3).split(",")[-1].strip())

            # 实时扫描并下载已经完成整课的 mp4 片段，边生成边归档至作品库！
            _sync_jupyter_outputs(jid, job, plans_by_key, assembled_set)

            pct = min(98, 12 + int(86 * len(assembled_set) / total_ls))
            last_pct = max(last_pct, pct)
            parts = ["Jupyter直连 · 已归档 %d/%d 课" % (len(assembled_set), total_ls)]
            if cur_lesson:
                parts.append("当前 " + cur_lesson)
            if latest_step:
                parts.append(latest_step)
            parts.append("%.1f分" % (elapsed / 60.0))
            _patch(jid, progress=last_pct, stage=" · ".join(parts),
                   completed_lessons=sorted(assembled_set),
                   remote_logs=clean_lines[-40:], remote_sync_at=time.strftime("%H:%M:%S"))

            if pack_finished:
                _sync_jupyter_outputs(jid, job, plans_by_key, assembled_set)
                break
            if elapsed % 60 < 15 and pid:
                try:
                    if not JE.is_pid_alive(pid):
                        _sync_jupyter_outputs(jid, job, plans_by_key, assembled_set)
                        break
                except Exception:  # noqa: BLE001
                    pass

        shutil.rmtree(os.path.join(WORK, jid), ignore_errors=True)
        if not assembled_set:
            raise RuntimeError("Jupyter 后台任务已结束，但未产出完整课视频（请检查实时日志中是否有报错/WARN_BLANK）")
        _patch(jid, status="succeeded", stage="完成 %d/%d 课（实时归档）" % (len(assembled_set), len(pack_items)),
               progress=100, completed_lessons=sorted(assembled_set), finished_at=_now())
        _log(jid, "Jupyter 打包结束：已实时归档 %d/%d 课" % (len(assembled_set), len(pack_items)))
    except Exception as exc:  # noqa: BLE001
        try:
            _patch(jid, status="failed", stage="中断（已完成 %d 课）" % len(assembled_set),
                   error=str(exc)[:500], completed_lessons=sorted(assembled_set), finished_at=_now())
            _log(jid, "Jupyter 任务中断：%s" % str(exc)[:300])
        except Exception:  # noqa: BLE001
            pass
    finally:
        _THREADS.pop(jid, None)
        if reserve_lbl:
            ACC.release_job(reserve_lbl)


def _run_pack(job, reserve_lbl="", resume_only=False):
    import video_notebook as NB  # noqa: PLC0415

    jid = job["id"]
    pack_items = job.get("pack_lessons") or []
    style = job.get("style") or P.DEFAULT_STYLE
    aspect = job.get("aspect") or "16:9"
    try:
        plans = []
        plans_by_key = {}
        for it in pack_items:
            p = plan_video(it["book"], it["lesson"], style=style, aspect=aspect, mode="ai",
                           trailer_hook=bool(job.get("trailer_hook", True)))
            if p.get("native_audio") and not job.get("native_engine_ready") and job.get("strategy") not in ("minimax_h3_comfy", "minimax_h3_medium"):
                raise RuntimeError(
                    "打包内包含原生音画短剧课程（Kandinsky 6 原生配音提示词），与当前 Wan2.2 无声打包通道不兼容，"
                    "请切换到原生音画引擎后再提交打包任务。"
                )
            plans.append(p)
            plans_by_key[it["key"]] = p
        if not resume_only:
            _patch(jid, status="running", started_at=_now(), stage="构建打包 notebook", progress=8)
            code = NB.build_pack_code(
                plans, job_id=jid, style=style, aspect=aspect, seed=job.get("seed", -1),
                session_budget_sec=int(job.get("session_budget_sec") or PACK_BUDGET_SEC),
            )
            _log(jid, "打包 %d 课 notebook %.1f KB" % (len(plans), len(code) / 1024.0))
            pushed = V.push_notebook(code, slug=job["video_slug"], gpu=True)
            _log(jid, "已推送 kernel：%s（v%s）" % (pushed.get("ref"), pushed.get("version")))
            _patch(jid, stage="Kaggle 排队分配双 T4", progress=20)
        else:
            _log(jid, "服务重启/同步后自动续接打包任务：%s" % job["video_slug"])
        _poll_pack(jid, pack_items, job["video_slug"], t0=time.time())
        assembled = _download_and_assemble_pack(jid, job, plans_by_key)
        if not assembled:
            raise RuntimeError("云端打包任务结束，但未合成出完整课视频（请查看日志是否因首课黑屏中止或配额耗尽）")
        _patch(jid, status="succeeded", stage="完成 %d/%d 课" % (len(assembled), len(pack_items)),
               progress=100, completed_lessons=assembled, finished_at=_now())
        _log(jid, "打包完成：成功归档 %d/%d 课（%s）" % (len(assembled), len(pack_items), ", ".join(assembled)))
    except Exception as exc:  # noqa: BLE001
        try:
            _patch(jid, status="failed", stage="失败", error=str(exc)[:500], finished_at=_now())
            _log(jid, "打包失败：%s" % str(exc)[:300])
        except Exception:  # noqa: BLE001
            pass
    finally:
        _THREADS.pop(jid, None)
        if reserve_lbl:
            ACC.release_job(reserve_lbl)


def _resume_ai(job):
    jid = job["id"]
    slug = str(job.get("video_slug") or "").strip()
    try:
        active = ACC.active_account()
        if job.get("account_id") and (active or {}).get("id") != job["account_id"]:
            raise RuntimeError("当前激活账号已变化（任务属于 %s），拒绝跨账号续接" % job["account_id"])
        p = _build_plan_for_job(job)
        _log(jid, "服务重启/同步后自动续接云端任务：%s" % slug)
        clips = _poll_and_download(jid, p, slug, t0=time.time(), progress_base=max(20, int(job.get("progress") or 20)),
                                   account_id=job.get("account_id") or "",
                                   carried_clips=job.get("carried_clips") or {})
        _finish_job(jid, p, clips,
                    style=job.get("style") or P.DEFAULT_STYLE,
                    aspect=job.get("aspect") or "16:9",
                    letterbox=bool(job.get("letterbox", False)),
                    strict_video=True)
    except QuotaExhaustedError as qe:
        if _maybe_handoff_quota(job, str(qe), manage_reservation=False):
            return
        _patch(jid, status="failed", stage="额度不足", error=str(qe)[:500], finished_at=_now())
        _log(jid, "续接失败：%s" % str(qe)[:300])
    except Exception as e:  # noqa: BLE001
        if _is_quota_failure_msg(str(e)) and _maybe_handoff_quota(job, str(e), manage_reservation=False):
            return
        _patch(jid, status="failed", stage="失败", error=str(e)[:500], finished_at=_now())
        _log(jid, "续接失败：%s" % str(e)[:300])


def reconcile_and_resume():
    """服务启动或手动同步时：续接仍在运行的 Kaggle 视频任务（含批量队列），清理已中断任务。"""
    resumed = 0
    try:
        import mail_watcher as MW
        import native_batch as NB
        MW.start_daemon(25)
        resumed += NB.on_service_start()
        _ensure_bg_status()
    except Exception as exc:  # noqa: BLE001
        print("[video_bridge] native/mail resume err:", str(exc)[:150], flush=True)
    if V.config().get("paused"):
        return 0
    active_jobs = [j for j in jobs() if j.get("status") in ("queued", "running", "pending")]
    batches = {}
    singles = []
    for job in active_jobs:
        bid = str(job.get("batch_id") or "").strip()
        if bid:
            batches.setdefault(bid, []).append(job)
        else:
            singles.append(job)

    for bid, bjobs in batches.items():
        if bid in _BATCH_THREADS and _BATCH_THREADS[bid].is_alive():
            continue
        bjobs.sort(key=lambda x: int(x.get("batch_index") or 0))
        is_kaggle = any(j.get("mode") in ("ai", "custom") for j in bjobs)
        if not is_kaggle:
            for j in bjobs:
                _patch(j["id"], status="failed", stage="服务重启已中断",
                       error="服务重启，本地批量图文渲染已中断，请重新提交", finished_at=_now())
            continue
        running_job = next((j for j in bjobs if j.get("status") == "running"), None)
        if running_job and running_job.get("video_slug"):
            st = V.status(running_job["video_slug"])
            s_low = (st.get("status") or "").lower()
            if s_low in ("error", "failed", "cancelled", "cancelacknowledged") and not st.get("transient"):
                _patch(running_job["id"], status="failed", stage="失败",
                       error="Kaggle 运行已终止：%s" % (st.get("failure") or s_low), finished_at=_now())
                running_job = None
        lbl = "批量 AI 视频续接（%s）" % bid
        ACC.reserve_job(lbl)
        t = threading.Thread(
            target=_run_batch,
            args=(bid, [j["id"] for j in bjobs], True, lbl, bool(running_job)),
            daemon=True,
            name="resume-batch-" + bid,
        )
        _BATCH_THREADS[bid] = t
        t.start()
        resumed += 1

    for job in singles:
        jid = job["id"]
        if jid in _THREADS and _THREADS[jid].is_alive():
            continue
        if job.get("mode") not in ("ai", "custom", "pack", "drama"):
            _patch(jid, status="failed", stage="服务重启已中断",
                   error="服务重启，本地图文渲染已中断，请重新提交", finished_at=_now())
            continue
        if job.get("mode") == "pack" and job.get("backend") == "jupyter":
            if JE.status().get("online"):
                lbl = "Jupyter 打包续接（%s）" % jid
                ACC.reserve_job(lbl)
                t = threading.Thread(target=_run_pack_jupyter, args=(job, lbl, True), daemon=True, name="resume-" + jid)
                _THREADS[jid] = t
                t.start()
                resumed += 1
            else:
                _patch(jid, status="failed", stage="Jupyter 已离线", error="服务重启且 Jupyter URL 已离线", finished_at=_now())
            continue
        slug = str(job.get("video_slug") or "").strip()
        if not slug:
            _patch(jid, status="failed", stage="失败",
                   error="缺少 video_slug，无法续接", finished_at=_now())
            continue
        st = V.status(slug)
        s_low = (st.get("status") or "").lower()
        if s_low in ("error", "failed", "cancelled", "cancelacknowledged") and not st.get("transient"):
            _patch(jid, status="failed", stage="失败",
                   error="Kaggle 运行已终止：%s" % (st.get("failure") or s_low), finished_at=_now())
            _log(jid, "检测到云端状态 %s，已自动解锁账号切换" % s_low)
            continue
        if job.get("mode") == "pack":
            if job.get("backend") == "jupyter":
                lbl = "Jupyter 打包续接（%s）" % jid
                ACC.reserve_job(lbl)
                t = threading.Thread(target=_run_pack_jupyter, args=(job, lbl, True), daemon=True, name="resume-" + jid)
                _THREADS[jid] = t
                t.start()
                resumed += 1
                continue
            lbl = "断点打包 AI 视频续接（%s）" % jid
            ACC.reserve_job(lbl)
            t = threading.Thread(target=_run_pack, args=(job, lbl, True), daemon=True, name="resume-" + jid)
        else:
            t = threading.Thread(target=_resume_ai, args=(job,), daemon=True, name="resume-" + jid)
        _THREADS[jid] = t
        t.start()
        resumed += 1
    return resumed


def _work_dir(job_id):
    d = os.path.join(WORK, job_id)
    os.makedirs(d, exist_ok=True)
    return d


def _assemble(jid, p, clips, style="short_drama", aspect="16:9", letterbox=False, strict_video=False):
    """分镜 → 电影感调色片段 → 拼接 → 音频 + 英文字幕。"""
    d = _work_dir(jid)
    is_custom = p.get("source") in ("custom", "drama")
    book_no = int(p.get("book") or 0)
    no = int(p.get("lesson") or 0)
    size = R.target_size(aspect)
    trailer = p.get("trailer") if not is_custom else None
    trailer_offset = float(trailer["total_dur"]) if trailer else 0.0
    title_sec = CUSTOM_TITLE_SEC if is_custom else TITLE_SEC
    end_sec = CUSTOM_END_SEC if is_custom else END_SEC
    tail_sec = 0.0 if is_custom else TAIL_SEC
    audio_start = float(p.get("audio_start") or 0.0) if not is_custom else 0.0

    if is_custom:
        book_name, book_code, book_sub = "AI 短剧", "AI DRAMA", P.get_style(style)["name"]
    else:
        meta = BOOKS.get(book_no) or BOOKS[3]
        book_name, book_code, book_sub = meta["name"], meta["code"], meta["sub"]

    _patch(jid, stage="电影调色与分镜渲染", progress=74 if clips else 15)
    segs = []
    pres_durs = []     # 每段在成片中呈现的叙事时长 D_k
    trans_specs = []   # 第 k 段到第 k+1 段的转场 (name, dur) 或 None
    # 纯正文模式：不生成课文标题片头卡、片尾卡与角落课程角标
    card_meta = {
        "no": no, "titleEn": p["titleEn"], "titleCn": p["titleCn"],
        "book": book_name, "book_code": book_code, "sub": book_sub,
    }
    bg = None
    try:
        first_clip = clips.get(min(clips)) if clips else None
        if first_clip and os.path.exists(first_clip):
            bg = R.frame_at(first_clip, 1.0, os.path.join(d, "title_bg.jpg"))
        elif p["scenes"] and p["scenes"][0].get("img") and os.path.exists(p["scenes"][0]["img"]):
            bg = p["scenes"][0]["img"]
    except Exception:  # noqa: BLE001
        bg = None
    if title_sec > 0:
        card = R.title_card(card_meta, os.path.join(d, "card_title.jpg"), "title", size=size, style=style, bg=bg)
        t_spec0 = ("fade", 0.40) if p["scenes"] else None
        render_d0 = title_sec + (t_spec0[1] if t_spec0 else 0.0)
        segs.append(R.image_segment(card, render_d0, os.path.join(d, "s_title.ts"), "in", size=size, grade=False))
        pres_durs.append(float(title_sec))
        trans_specs.append(t_spec0)

    dirs = ["in", "left", "out", "right"]
    total_sc = max(1, len(p["scenes"]))
    for idx, sc in enumerate(p["scenes"]):
        out_ts = os.path.join(d, "s%02d.ts" % sc["i"])
        clip = clips.get(sc["i"])
        if not (clip and os.path.exists(clip)) and clips:
            near = clips.get(sc["i"] - 1) or clips.get(sc["i"] + 1) or list(clips.values())[0]
            if near and os.path.exists(near):
                clip = near
        dim_at = sc.get("dim_at") if sc.get("is_trailer") else None

        # 是否末镜必须在分支外算：分镜计划带 pres_dur/render_dur（课文模式都会带）时
        # 走上面的预计算分支，以前会把 is_last 留在 else 里，导致 UnboundLocalError 整片合成失败
        is_last = idx + 1 == len(p["scenes"]) and end_sec <= 0
        if sc.get("render_dur") and sc.get("trans_spec") is not None or sc.get("pres_dur") is not None:
            pres = float(sc["pres_dur"])
            t_spec = tuple(sc["trans_spec"]) if sc.get("trans_spec") else None
            render_dur = float(sc["render_dur"])
        else:
            if sc.get("is_trailer"):
                pres = float(sc["dur"])
                t_spec = ("fadeblack", 0.45) if not is_last else None
            elif is_last:
                pres = float(sc["dur"]) + tail_sec
                t_spec = None
            else:
                pres = float(sc["dur"])
                tr_name = str(sc.get("trans") or "fade").strip()
                t_spec = (tr_name, float(P.TRANSITION_DUR.get(tr_name, 0.40)))
            t_add = float(t_spec[1]) if t_spec else 0.0
            render_dur = pres + t_add + (0.25 if t_spec else 0.0)
        fade_in_flag = (idx == 0 and title_sec <= 0 and not dim_at)
        fade_out_flag = bool(is_last)

        if clip and os.path.exists(clip):
            R.clip_segment(clip, render_dur, out_ts, size=size, style=style,
                           letterbox=letterbox, grade=True, dim_at=dim_at,
                           fade_in=fade_in_flag, fade_out=fade_out_flag,
                           present_dur=sc.get("slow_target"))
        elif not strict_video and sc.get("img") and os.path.exists(sc["img"]):
            R.image_segment(sc["img"], render_dur, out_ts, dirs[sc["i"] % len(dirs)],
                            size=size, crop=sc.get("crop") or 0.0, style=style,
                            letterbox=letterbox, grade=True, dim_at=dim_at)
        else:
            raise RuntimeError("第 %d 幕没有可用视频片段（AI 模式不回退静态图片），已停止合成" % (sc["i"] + 1))
        segs.append(out_ts)
        pres_durs.append(round(pres, 3))
        trans_specs.append(t_spec)
        base_pct = 74 if clips else 15
        span = 14 if clips else 60
        _patch(jid, progress=base_pct + int(span * (idx + 1) / total_sc))

    if end_sec > 0:
        end_card = R.title_card(card_meta, os.path.join(d, "card_end.jpg"), "end", size=size, style=style)
        segs.append(R.image_segment(end_card, end_sec, os.path.join(d, "s_end.ts"), "out", size=size, grade=False))
        pres_durs.append(float(end_sec))
        trans_specs.append(None)

    _patch(jid, stage="拼接与正文字幕合成", progress=90)
    if len(segs) > 1 and any(t and t[1] > 0 for t in trans_specs[:-1]):
        ts = R.concat_transitions(segs, os.path.join(d, "video_trans.mp4"),
                                  present_durs=pres_durs, trans_specs=trans_specs,
                                  size=size, fps=R.FPS)
    else:
        ts = R.concat(segs, os.path.join(d, "video.ts"))
    ass = None
    if p.get("subs") or trailer:
        ass = R.build_ass(no, p.get("subs") or [], os.path.join(d, "subs.ass"),
                          offset=title_sec + trailer_offset, play_res=size, book_code=book_code,
                          duration=p["audio_dur"], letterbox=letterbox, style=style,
                          show_tag=False, trailer=trailer)
    total = title_sec + trailer_offset + max(p["audio_dur"], 1.0) + end_sec + tail_sec
    suffix = "drama" if p.get("source") == "drama" else ("custom" if is_custom else "ai")
    out_mp4 = os.path.join(OUT, "%s_%s.mp4" % (jid, suffix))
    R.mux(ts, p.get("audio"), ass, out_mp4, audio_delay=title_sec, audio_start=audio_start,
          total=total, trailer=trailer)
    shutil.rmtree(d, ignore_errors=True)
    return out_mp4


# ------------------------------------------------------------------ 作品库与状态

def gallery(limit=120):
    """作品库：显示 video/ 根目录及预览子目录里的所有 MP4（含原生短剧、历史成片、AI/自由剧本），不再只限 ai/custom。"""
    items = []
    if not os.path.isdir(OUT):
        return items
    by_file = {}
    for j in jobs():
        fn = str(j.get("file") or "").strip().replace("\\", "/")
        if fn and fn not in by_file:
            by_file[fn] = j
    prog = _jload(PROGRESS_PATH, {})
    if not isinstance(prog, dict):
        prog = {}
    title_cache = {}
    for dp, dns, fns in os.walk(OUT):
        dns[:] = [d for d in dns if not d.startswith(".") and d not in ("_share", "native_work", "clips")]
        for fn in fns:
            if not fn.lower().endswith(".mp4") or any(k in fn for k in ("_orig", "_tmp", "_fix")):
                continue
            fp = os.path.join(dp, fn)
            rel = os.path.relpath(fp, OUT).replace("\\", "/")
            try:
                st = os.stat(fp)
            except OSError:
                continue
            poster_rel = os.path.splitext(rel)[0] + ".jpg"
            poster_abs = os.path.join(OUT, poster_rel)
            j = by_file.get(rel) or by_file.get(fn) or {}
            det = j.get("detail") or {}
            mode = j.get("mode")
            if not mode:
                low_fn = fn.lower()
                mode = ("native" if ("native" in low_fn or "drama_cut" in low_fn or "preview" in low_fn)
                        else ("drama" if "_drama" in low_fn else ("custom" if "_custom" in low_fn else ("ai" if "_ai" in low_fn else "storyboard"))))
            book_no = j.get("book")
            lesson_no = j.get("lesson")
            mb = re.search(r"B(\d)L(\d{3})", rel, re.I)
            if (not book_no or not lesson_no) and mb:
                book_no, lesson_no = int(mb.group(1)), int(mb.group(2))
            prog_rec = prog.get(lesson_key(book_no, lesson_no)) if (book_no and lesson_no and mode == "ai") else {}
            if not isinstance(prog_rec, dict):
                prog_rec = {}
            style_id = j.get("style") or det.get("style") or ("short_drama" if mode in ("ai", "native") else "")
            try:
                style_name = P.get_style(style_id)["name"] if style_id else ""
            except Exception:  # noqa: BLE001
                style_name = ""
            tr_text = ""
            for sc in det.get("scenes") or []:
                if sc.get("shot") == "trailer" or str(sc.get("text") or "").startswith("预告片结尾提问"):
                    tr_text = str(sc.get("text") or "").replace("预告片结尾提问：", "").strip()
                    break
            if mode == "drama":
                title = "短剧" + ((" · " + j["custom_title"]) if j.get("custom_title") else "")
            elif mode == "custom":
                title = "自由剧本" + ((" · " + j["custom_title"]) if j.get("custom_title") else "")
            elif book_no and lesson_no:
                cn = det.get("titleCn") or det.get("titleEn") or ""
                if not cn:
                    if int(book_no) not in title_cache:
                        try:
                            title_cache[int(book_no)] = _titles(int(book_no))
                        except Exception:  # noqa: BLE001
                            title_cache[int(book_no)] = {}
                    tm = title_cache[int(book_no)].get(int(lesson_no)) or {}
                    cn = tm.get("titleCn") or tm.get("titleEn") or ""
                tag_sfx = ""
                if mode == "native" or "native" in fn.lower():
                    tag_sfx = " · 原生短剧" if "preview" not in fn.lower() and "drama_cut" not in fn.lower() else " · 原生预览"
                title = "第%d册 L%02d%s%s" % (int(book_no), int(lesson_no), (" · " + cn) if cn else "", tag_sfx)
            else:
                title = fn
            try:
                dur = j.get("duration") or prog_rec.get("duration") or round(R.probe_duration(fp) or 0, 1)
            except Exception:  # noqa: BLE001
                dur = j.get("duration") or prog_rec.get("duration") or 0
            items.append({
                "name": rel,
                "title": title,
                "mode": mode,
                "book": book_no,
                "lesson": lesson_no,
                "style": style_id,
                "style_name": style_name,
                "aspect": j.get("aspect") or det.get("aspect") or "16:9",
                "letterbox": bool(j.get("letterbox", False)),
                "trailer_hook": bool(j.get("trailer_hook") or tr_text),
                "question": tr_text,
                "duration": dur,
                "account": j.get("account_username") or prog_rec.get("account_id") or "",
                "size": st.st_size,
                "mtime": st.st_mtime,
                "url": "/video-media?name=" + urllib.parse.quote(rel),
                "poster": ("/video-media?name=" + urllib.parse.quote(poster_rel)) if os.path.exists(poster_abs) else "",
                "time": time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime)),
                "mb": round(st.st_size / 1048576.0, 1),
            })
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items[:max(1, int(limit or 120))]


def delete_media(name):
    """彻底删除作品库视频：mp4 + 封面 jpg + srt/part + 残留工作目录 + 对应已结束任务记录。"""
    safe = _safe_media_rel(name)
    if not safe or not safe.lower().endswith(".mp4"):
        return {"ok": False, "err": "非法视频文件名"}
    out_real = os.path.realpath(OUT)
    base_safe = os.path.basename(safe)
    stem = os.path.splitext(safe)[0]
    removed_files = []
    removed_jobs = 0
    with _LOCK:
        items = _jload(JOBS_PATH, [])
        active_hit = next(
            (j for j in items if j.get("status") in ("queued", "running") and (j.get("file") == safe or safe.startswith(str(j.get("id") or "") + "_"))),
            None,
        )
        if active_hit:
            return {"ok": False, "err": "该视频对应任务仍在运行中，请等待结束后再删除"}

        for ext_name in (safe, stem + ".jpg", stem + ".srt", safe + ".part"):
            target = os.path.realpath(os.path.join(OUT, ext_name))
            try:
                if os.path.commonpath([out_real, target]) == out_real and os.path.isfile(target):
                    os.remove(target)
                    removed_files.append(ext_name)
            except OSError as exc:
                return {"ok": False, "err": "删除文件失败：%s" % exc}

        kept = []
        work_real = os.path.realpath(WORK)
        for j in items:
            jid = str(j.get("id") or "")
            is_match = (j.get("file") == safe) or (jid and safe.startswith(jid + "_") and j.get("status") not in ("queued", "running"))
            if is_match:
                removed_jobs += 1
                if jid:
                    wdir = os.path.realpath(os.path.join(WORK, jid))
                    try:
                        if os.path.commonpath([work_real, wdir]) == work_real and os.path.isdir(wdir):
                            shutil.rmtree(wdir, ignore_errors=True)
                    except ValueError:
                        pass
            else:
                kept.append(j)
        if removed_jobs:
            _jsave(JOBS_PATH, _trim_jobs(kept))

    if not removed_files and not removed_jobs:
        return {"ok": False, "err": "未找到该视频文件"}
    _clear_progress_by_file(safe)
    return {"ok": True, "removed_files": removed_files, "removed_jobs": removed_jobs, "remaining": len(gallery())}


def _safe_media_rel(name):
    """允许 OUT 下的安全相对路径（如 native_preview/xx.mp4），拒绝 .. 与绝对路径。"""
    raw = str(name or "").strip().replace("\\", "/")
    if not raw or raw.startswith("/") or ":" in raw or ".." in raw.split("/"):
        return ""
    out_real = os.path.realpath(OUT)
    fp = os.path.realpath(os.path.join(OUT, raw))
    try:
        if os.path.commonpath([out_real, fp]) != out_real:
            return ""
    except ValueError:
        return ""
    return raw


def media_path(name):
    rel = _safe_media_rel(name)
    if not rel:
        return None
    fp = os.path.join(OUT, rel)
    return fp if os.path.isfile(fp) else None


_BG_CACHE_LOCK = threading.RLock()
_BG_CACHE = {"ts": 0, "jup_st": {}, "kernel_st": {"status": "unknown"}, "kernel_logs": [],
             "jup_logs": [], "jup_source": "", "started": False}


def _clean_jup_text(raw, n=40):
    out = []
    bars = []
    for ln in str(raw or "").replace("\r", "\n").splitlines():
        s = ln.strip()
        if not s or s.startswith(("Loading weights:", "Fetching ", "warnings.warn", "WARNING:")):
            continue
        if "it/s" in s and ("[00:" in s or "%|" in s):
            bars.append(s[-150:])
            continue
        if len(s) > 320:
            s = s[-320:]
        out.append(s)
    if bars:
        out.append(bars[-1])
    # 去掉连续重复行
    dedup = []
    for s in out:
        if dedup and dedup[-1] == s:
            continue
        dedup.append(s)
    return dedup[-n:]


def _utc_hms_to_bjt(hms):
    m = re.match(r"^(\d{1,2}):(\d{2}):(\d{2})$", str(hms or "").strip())
    if not m:
        return str(hms or "")
    h, mi, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return "%02d:%02d:%02d" % ((h + 8) % 24, mi, s)


def _cloud_line_to_bjt(ln):
    return re.sub(r"(h3(?:run|sr):\s*\[)(\d{1,2}:\d{2}:\d{2})(\])",
                  lambda m: m.group(1) + _utc_hms_to_bjt(m.group(2)) + m.group(3),
                  str(ln or ""))


def _pipeline_step(job):
    """把任务状态映射为 7 段流水线步骤索引（0..6）和是否已完成。"""
    if not isinstance(job, dict) or not job:
        return -1, False
    st = str(job.get("status") or "").lower()
    stage = str(job.get("stage") or "")
    pct = int(job.get("progress") or 0)
    if st == "succeeded":
        return 7, True
    if pct >= 80 or any(k in stage for k in ("下载云端片段", "合成", "邮件", "收尾", "归档")):
        return 6, False
    if any(k in stage for k in ("SeedVR2", "超分", "1080p")) or pct >= 72 or bool((job.get("stage_times") or {}).get("5")) or bool(job.get("sr_logs")):
        return 5, False
    if any(k in stage for k in ("部署 ComfyUI", "下载 H3")):
        return 2, False
    if any(k in stage for k in ("采样", "原生音画完成", "解码", "Wan2.2")):
        return 4, False
    if any(k in stage for k in ("编码", "Qwen3-VL", "COMFY_READY", "就绪")):
        return 3, False
    if any(k in stage for k in ("FLUX", "定妆", "关键帧", "安装依赖", "加载 FLUX")):
        return 1, False
    if any(k in stage for k in ("下载云端片段", "下载", "合成", "邮件", "收尾", "归档", "完成")):
        return 6, False
    if pct >= 80:
        return 6, False
    if pct >= 72:
        return 5, False
    if pct >= 50:
        return 4, False
    if pct >= 44:
        return 3, False
    if pct >= 34:
        return 2, False
    if pct >= 21:
        return 1, False
    return 0, False


def _hms_to_sec(s):
    parts = [int(x) for x in str(s or "").strip().split(":") if x.isdigit()]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return 0


def _estimate_eta(job, step, done, now=None):
    """基于双卡实时 tqdm 剩余时间与动态队列仿真估算整集剩余秒数与预计完成时间（北京时间）。"""
    now = float(now if now is not None else time.time())
    if done:
        return 0, "", "已完成"
    st_low = str(job.get("status") or "").lower()
    if st_low in ("failed", "error", "cancelled"):
        return -1, "", ""
    strat = str(job.get("strategy") or "")
    is_h3 = strat in ("minimax_h3_comfy", "minimax_h3_medium")
    if not is_h3:
        return -1, "", ""
    is_med = strat == "minimax_h3_medium"
    default_shot_sec = 2100.0 if is_med else 5200.0
    total_scenes = max(1, int(job.get("scenes") or 4))
    want_sr = True
    try:
        want_sr = bool(V.config().get("upscale_1080p", True))
    except Exception:  # noqa: BLE001
        want_sr = True
    sr_est = 600.0 if want_sr else 0.0
    merge_est = 120.0
    if step == 0:
        return -1, "", "排队分配中，拿卡后自动测算"
    if step == 6:
        eta = 90
        return eta, time.strftime("%H:%M", time.localtime(now + eta)), "即将完成"
    if step == 5:
        return -1, "", "SeedVR2 超分中（EP1 实测约 94-127m/镜）"

    # job["logs"] 已转北京时间；job["remote_logs"] 仍为 UTC，统一转换后再参与时差计算
    lines = list(job.get("logs") or []) + [_cloud_line_to_bjt(x) for x in (job.get("remote_logs") or [])]
    done_shots = {}
    active_shot = {}   # tag -> shot_id
    gpu_rem = {}       # tag -> rem_sec
    gpu_full_est = {}  # tag -> estimated full shot duration from live rate
    max_seen_idx = -1
    now_lt = time.localtime(now)
    now_sod = now_lt.tm_hour * 3600 + now_lt.tm_min * 60 + now_lt.tm_sec

    def _age_from_hms(hms):
        m = re.match(r"^(\d{1,2}):(\d{2}):(\d{2})$", hms or "")
        if not m:
            return 0.0
        sod = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        diff = now_sod - sod
        if diff < -43200:
            diff += 86400
        # 若偏差超过 2 小时（如未转换的跨时区日志），视为不可靠陈旧时间，返回 0 而非把剩余压成 30s
        if diff > 7200 or diff < -300:
            return None
        return max(0.0, float(diff))

    for raw in lines:
        s = str(raw or "")
        md = re.search(r"(s(\d+)) done in (\d+)s(?:\s*->\s*\S+\s*\((g\d+)\))?", s)
        if md:
            sid, sidx, dur_s, gtag = md.group(1), int(md.group(2)), float(md.group(3)), md.group(4)
            done_shots[sid] = dur_s
            max_seen_idx = max(max_seen_idx, sidx)
            if gtag:
                active_shot.pop(gtag, None)
                gpu_rem.pop(gtag, None)
            for k, v in list(active_shot.items()):
                if v == sid:
                    active_shot.pop(k, None)
                    gpu_rem.pop(k, None)
        ms = re.search(r"(g\d+)/(s(\d+))/sample (?:submitted|running)", s)
        if ms:
            tag, sid, sidx = ms.group(1), ms.group(2), int(ms.group(3))
            max_seen_idx = max(max_seen_idx, sidx)
            if sid not in done_shots:
                active_shot[tag] = sid
        mt = re.search(
            r"h3run:\s*\[(\d{1,2}:\d{2}:\d{2})\].*\[comfy:(g\d+)\]\s*\d+%\|[^\[]*?(\d+)/(\d+)\s*\[[^\]<]+<([^,\]]+),\s*([\d.]+)(s/it|it/s)\]",
            s,
        )
        if mt:
            hms, tag, tot_s, rem_s, rate_s, unit = (
                mt.group(1), mt.group(2), int(mt.group(4)), mt.group(5), float(mt.group(6)), mt.group(7),
            )
            rem_sec = float(_hms_to_sec(rem_s))
            age = _age_from_hms(hms)
            if rem_sec > 0 and age is not None:
                gpu_rem[tag] = max(30.0, rem_sec - age)
            if tot_s >= 6 and rate_s > 0:
                sec_per_it = rate_s if unit == "s/it" else (1.0 / rate_s)
                est_full = tot_s * sec_per_it + 180.0
                if 600.0 <= est_full <= 9000.0:
                    gpu_full_est[tag] = est_full

    # 兼容单卡格式 [comfy] ... <H:MM:SS, ...
    if not gpu_rem:
        for raw in lines:
            s = str(raw or "")
            mt1 = re.search(
                r"h3run:\s*\[(\d{1,2}:\d{2}:\d{2})\].*\[comfy\]\s*\d+%\|[^\[]*?(\d+)/(\d+)\s*\[[^\]<]+<([^,\]]+),\s*([\d.]+)(s/it|it/s)\]",
                s,
            )
            if mt1:
                rem_sec = float(_hms_to_sec(mt1.group(4)))
                age = _age_from_hms(mt1.group(1))
                if rem_sec > 0 and age is not None:
                    gpu_rem["g0"] = max(30.0, rem_sec - age)

    if gpu_full_est:
        avg_shot = max(gpu_full_est.values())
    elif done_shots:
        avg_shot = sum(done_shots.values()) / len(done_shots)
        if not is_med and avg_shot < 4200:
            # s00(73fr) 偏短，后续 90fr 镜头按至少 4900s 估算更贴合实测
            avg_shot = max(avg_shot, 4900.0)
    else:
        avg_shot = default_shot_sec
    if step < 4:
        # 仍在 FLUX/部署/编码阶段：粗略按双卡 2 波次估算
        setup_left = 480.0 if step == 1 else (300.0 if step == 2 else 90.0)
        waves = max(1, (total_scenes + 1) // 2)
        eta = int(setup_left + waves * default_shot_sec + sr_est + merge_est)
        return eta, time.strftime("%H:%M", time.localtime(now + eta)), "按历史均值估算"

    # 双卡动态队列 makespan 仿真（兼容日志环形截断：结合 max_seen_idx 避免重复计数）
    lanes = []
    for tag in ("g0", "g1"):
        if tag in gpu_rem:
            lanes.append(gpu_rem[tag])
        elif tag in active_shot:
            lanes.append(avg_shot * 0.85)
    if not lanes:
        lanes = [default_shot_sec, default_shot_sec] if total_scenes >= 2 else [default_shot_sec]
    in_flight = len(set(active_shot.keys()) | set(gpu_rem.keys()))
    assigned_floor = max(len(done_shots) + in_flight, max_seen_idx + 1)
    unassigned = max(0, total_scenes - assigned_floor)
    for _ in range(unassigned):
        idx = lanes.index(min(lanes))
        lanes[idx] += avg_shot
    sample_left = max(lanes) if lanes else 0.0
    note = "双卡实测推算" if gpu_rem else "按实测均值估算"
    if want_sr:
        note += "（含超分估算）"
    eta = int(max(60.0, sample_left + sr_est + merge_est))
    return eta, time.strftime("%H:%M", time.localtime(now + eta)), note


def _job_brief(job):
    if not isinstance(job, dict) or not job:
        return None
    step, done = _pipeline_step(job)
    now = time.time()
    st_low = str(job.get("status") or "").lower()
    terminal = done or st_low in ("failed", "error", "cancelled")
    t_start = _parse_epoch(job.get("started_at") or job.get("created_at"))
    t_end = _parse_epoch(job.get("finished_at")) if terminal else now
    total_elapsed = max(0, int((t_end or now) - t_start)) if t_start else 0
    raw_times = dict(job.get("stage_times") or {})
    # 兼容重启前已开始但尚未写入 stage_times 的任务：至少补上当前阶段或第 0 阶段起点
    if not raw_times and t_start and step >= 0:
        sk = "0" if step == 0 else str(step)
        raw_times[sk] = {"start": t_start, **({"end": t_end} if terminal else {})}
    stage_elapsed = {}
    stage_open_start = {}
    for k in range(7):
        sk = str(k)
        ent = raw_times.get(sk)
        if not isinstance(ent, dict) or not ent.get("start"):
            continue
        s_ep = float(ent["start"])
        if ent.get("end"):
            stage_elapsed[sk] = max(0, int(float(ent["end"]) - s_ep))
        elif not terminal:
            stage_elapsed[sk] = max(0, int(now - s_ep))
            stage_open_start[sk] = s_ep
        else:
            stage_elapsed[sk] = max(0, int((t_end or now) - s_ep))
    eta_sec, eta_finish_at, eta_note = _estimate_eta(job, step, done, now=now)
    return {
        "id": job.get("id") or "",
        "title": job.get("custom_title") or job.get("id") or "",
        "strategy": job.get("strategy") or "",
        "account": job.get("account_username") or job.get("account_id") or "",
        "status": job.get("status") or "",
        "stage": job.get("stage") or "",
        "progress": int(job.get("progress") or 0),
        "remote_sync_at": job.get("remote_sync_at") or "",
        "step": step,
        "done": done,
        "error": (job.get("error") or "")[:160],
        "has_sr_log": bool(job.get("sr_logs") or job.get("sr_log_file")),
        "stage_elapsed": stage_elapsed,
        "stage_open_start": stage_open_start,
        "total_elapsed": total_elapsed,
        "eta_sec": eta_sec,
        "eta_finish_at": eta_finish_at,
        "eta_note": eta_note,
        "server_now": now,
    }


def get_sr_log(job_id=""):
    """读取指定任务（默认活跃/最近任务）的云端 SeedVR2 超分日志（实时 + 本地归档）。"""
    all_jobs = jobs()
    target = None
    if job_id:
        target = next((j for j in all_jobs if j.get("id") == job_id), None)
    if not target and not job_id:
        target = next((j for j in all_jobs if j.get("status") in ("queued", "running")), None) or (all_jobs[0] if all_jobs else None)
    jid = (target or {}).get("id") or job_id
    lines = []
    source = "empty"
    if jid:
        arch = os.path.join(STATE, "sr_logs", jid + ".log")
        if os.path.isfile(arch):
            try:
                raw = open(arch, encoding="utf-8", errors="replace").read().splitlines()
                lines = [_cloud_line_to_bjt("[kg] h3sr: " + x) for x in raw if x.strip()][-200:]
                source = "archived"
            except OSError:
                lines = []
    if not lines and target and target.get("sr_logs"):
        lines = list(target.get("sr_logs"))[-120:]
        source = "job-live"
    if not lines:
        with _BG_CACHE_LOCK:
            cached_sr = list(_BG_CACHE.get("sr_logs") or [])
        if cached_sr:
            lines = cached_sr[-120:]
            source = "cache-live"
    return {
        "ok": True,
        "job_id": jid,
        "title": (target or {}).get("custom_title") or jid,
        "source": source,
        "lines": lines,
        "count": len(lines),
        "updated_at": time.strftime("%H:%M:%S"),
    }


def _parse_sys_metrics(raw_lines, kernel_status="unknown"):
    for ln in reversed(raw_lines or []):
        idx = str(ln).find("[kg] [sys] ")
        if idx >= 0:
            payload = str(ln)[idx + len("[kg] [sys] "):].strip()
            try:
                d = json.loads(payload)
                if isinstance(d, dict):
                    return {
                        "has_live": True,
                        "kernel_status": kernel_status,
                        "ts": _utc_hms_to_bjt(str(d.get("ts") or "")),
                        "cpu": float(d.get("cpu") or 0),
                        "ram_used": float(d.get("ram_used") or 0),
                        "ram_total": float(d.get("ram_total") or 0),
                        "gpus": list(d.get("gpus") or [])[:4],
                        "note": "",
                    }
            except Exception:  # noqa: BLE001
                continue
    note = ("旧内核未内置遥测采样（下轮任务自动开启）" if str(kernel_status).lower() == "running" else "云端空闲，等待任务分配")
    return {"has_live": False, "kernel_status": kernel_status, "ts": "", "cpu": None, "ram_used": None, "ram_total": None, "gpus": [], "note": note}


def _bg_status_loop():
    while True:
        try:
            import mail_watcher as MW
            import native_batch as NB
            import mailer as M  # noqa: F401
            MW.start_daemon(25)
            NB.on_service_start()

            jup_st = JE.status(timeout=8)
            nb_view = NB.status_view()
            nb_active = nb_view.get("status") in ("running", "pausing", "waiting_session")

            # 普通 kernel 状态与日志（走代理 + 当前账号 token 覆盖；优先使用活跃任务的真实 video_slug，避免标题去重后缀导致监控失联）
            all_jobs = jobs()
            active_api_job = next((j for j in all_jobs if j.get("backend") != "jupyter" and j.get("status") in ("queued", "running") and j.get("video_slug")), None)
            recent_api_job = active_api_job or next((j for j in all_jobs if j.get("backend") != "jupyter" and j.get("video_slug")), None)
            account = ACC.active_account() or {}
            slug = str((active_api_job or {}).get("video_slug") or "").strip() or (ACC.video_kernel_slug(account) if account else "") or str((recent_api_job or {}).get("video_slug") or "").strip()
            if account.get("token") or account.get("key"):
                V.set_active_credentials(token=account.get("token", ""), username=account.get("username", ""), key=account.get("key", ""))
            kst, klogs, live_sr = {"status": "unknown"}, [], []
            has_jup_run = any(j.get("backend") == "jupyter" and j.get("status") in ("queued", "running") for j in all_jobs)
            # 原生音画批量已接管 Jupyter 会话时，不再去轮询早已 cancelacknowledged 的旧 Kaggle kernel（避免 CLI 代理报错污染日志区并拖慢刷新）
            nb_native_mode = bool(nb_view.get("total_shots")) or nb_active
            if nb_active or nb_native_mode:
                kst = {"status": "jupyter_direct" if (nb_active or jup_st.get("online")) else kst.get("status", "unknown")}
            elif has_jup_run:
                kst = {"status": "jupyter_direct"}
            elif slug and not jup_st.get("online"):
                try:
                    kst = V.status(slug, use_cache=True)
                    raw_klogs = V.logs(slug=slug, n=120, use_cache=True)
                    if raw_klogs:
                        sys_m = _parse_sys_metrics(raw_klogs, kst.get("status") or "unknown")
                        klogs = [_cloud_line_to_bjt(x) for x in raw_klogs if "[kg] [sys] " not in str(x)][-30:]
                        live_sr = [_cloud_line_to_bjt(x) for x in raw_klogs if any(k in str(x) for k in ("h3sr:", "h3 sr ", "SR ALL DONE"))][-80:]
                    else:
                        # Kaggle 瞬态返回空日志时保留上一帧遥测与日志，避免仪表盘闪烁
                        prev_m = _BG_CACHE.get("sys_metrics") or {}
                        sys_m = prev_m if (prev_m.get("has_live") and str(kst.get("status") or "").lower() == "running") else _parse_sys_metrics([], kst.get("status") or "unknown")
                        klogs = list(_BG_CACHE.get("kernel_logs") or [])
                        live_sr = list(_BG_CACHE.get("sr_logs") or [])
                except Exception:  # noqa: BLE001
                    kst = {"status": "unknown"}
                    sys_m = _parse_sys_metrics([], "unknown")
                    live_sr = []
            else:
                sys_m = _parse_sys_metrics([], kst.get("status") or "unknown")
                live_sr = []
            if not live_sr and recent_api_job and recent_api_job.get("sr_logs"):
                live_sr = list(recent_api_job.get("sr_logs"))[-80:]
            cur_job_brief = _job_brief(active_api_job or (all_jobs[0] if all_jobs else None))

            # Jupyter 交互会话实时日志：原生批量有实时日志即优先显示（含暂停/收尾状态），绝不用空列表或旧报错覆盖
            jup_logs, jup_src = [], ""
            if not has_jup_run and (nb_view.get("live_logs") or nb_active):
                jup_logs = list(nb_view.get("live_logs") or [])[-70:]
                jup_src = "jupyter-native"
            if not jup_logs and jup_st.get("online"):
                try:
                    # 当前试跑进程若还在跑，读它的实时日志
                    lines = []
                    for wf in ("k6_v3_worker0.log", "k6_v3_worker1.log"):
                        t = JE.read_text(wf, timeout=6) or ""
                        t_lines = _clean_jup_text(t, n=14)
                        if t_lines:
                            lines.append("—— %s ——" % wf + "\n" + "\n".join(t_lines[-10:]))
                    if lines and not klogs:
                        jup_logs = "\n".join(lines).splitlines()[-30:]
                        jup_src = "jupyter-pilot"
                except Exception:  # noqa: BLE001
                    pass
            if not jup_logs:
                rj = next((j for j in jobs() if j.get("backend") == "jupyter" and j.get("status") in ("queued", "running")), {})
                if rj.get("remote_logs"):
                    jup_logs = list(rj.get("remote_logs"))[-40:]
                    jup_src = "jupyter-job"

            with _BG_CACHE_LOCK:
                _BG_CACHE.update({
                    "ts": time.time(), "jup_st": jup_st, "kernel_st": kst,
                    "kernel_logs": klogs, "jup_logs": jup_logs, "jup_source": jup_src,
                    "native_batch": nb_view, "sys_metrics": sys_m,
                    "sr_logs": live_sr, "active_job": cur_job_brief,
                })
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)


def _ensure_bg_status():
    with _BG_CACHE_LOCK:
        if _BG_CACHE.get("started"):
            return
        _BG_CACHE["started"] = True
    threading.Thread(target=_bg_status_loop, daemon=True, name="video-status-bg").start()


def status():
    _ensure_bg_status()
    cfg = V.config()
    account = ACC.active_account()
    owner = ACC.api_owner(account) if account else ""
    slug = ACC.video_kernel_slug(account) if account else ""
    has_cred = bool(account and (account.get("token") or account.get("key")))
    cred = {
        "configured": has_cred,
        "account_id": (account or {}).get("id", ""),
        "username": (account or {}).get("username", ""),
        "label": (account or {}).get("label", ""),
        "auth": "api-token" if (account or {}).get("token") else ("key" if (account or {}).get("key") else "none"),
        "help": ("已使用当前账号 @" + str(account.get("username") or account.get("id"))) if account else "请先在账号管理中切换激活账号",
    }
    with _BG_CACHE_LOCK:
        jup_st = dict(_BG_CACHE.get("jup_st") or {})
        st = dict(_BG_CACHE.get("kernel_st") or {"status": "unknown"})
        klogs = list(_BG_CACHE.get("kernel_logs") or [])
        jup_logs = list(_BG_CACHE.get("jup_logs") or [])
        jup_src = _BG_CACHE.get("jup_source") or ""
        nb_view = _BG_CACHE.get("native_batch") or {}
        cache_age = time.time() - float(_BG_CACHE.get("ts") or 0)

    # 若原生批量正在跑，明确把状态置为 jupyter_direct 并把实时 Jupyter 日志作为主日志返回
    nb_running = nb_view.get("status") in ("running", "pausing", "waiting_session")
    if nb_running or (jup_logs and jup_src.startswith("jupyter")):
        st = {"status": "jupyter_direct"}
    logs = jup_logs if jup_logs else klogs
    log_source = jup_src if jup_logs else "kaggle-kernel"

    import mailer as MAIL  # noqa: PLC0415
    busy_reasons = ACC.busy_reasons()
    return {
        "credentials": cred,
        "jupyter": jup_st or {"configured": bool(JE.get_url()), "online": False},
        "kernel": {
            "owner": owner, "slug": slug,
            "collision": ACC.has_kernel_collision(account),
            "status": st.get("status"), "failure": st.get("failure", ""),
        },
        "busy": bool(busy_reasons),
        "busy_reasons": busy_reasons,
        "config": {
            k: cfg.get(k) for k in (
                "strategy", "style", "aspect", "letterbox", "trailer_hook", "seed",
                "width", "height", "frames", "fps", "steps", "machine_shape", "poll_interval_sec",
            )
        },
        "styles": P.styles_catalog(),
        "default_style": P.DEFAULT_STYLE,
        "logs": logs,
        "kernel_logs": klogs,
        "jupyter_logs": jup_logs,
        "log_source": log_source,
        "cache_age_sec": round(cache_age, 1),
        "native_batch": nb_view,
        "sys_metrics": _BG_CACHE.get("sys_metrics") or _parse_sys_metrics([], st.get("status") or "unknown"),
        "sr_logs": list(_BG_CACHE.get("sr_logs") or []),
        "active_job": _BG_CACHE.get("active_job"),
        "mail_last": MAIL.last_status(),
        "modes": MODES,
    }
