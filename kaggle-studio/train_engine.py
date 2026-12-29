# -*- coding: utf-8 -*-
"""DANN CheapLab 训练云端引擎（Kaggle REST API）。

在 video_engine 的基础上增加训练所需能力：
  - 数据集上传（blob 上传 + /datasets/create/new 或 create/version，支持断点进度回调）
  - 带 datasetSources 的 Notebook 推送（/kernels/push）
  - 训练 kernel 状态 / 日志 / 产物（保留完整相对路径）

鉴权与网络完全复用 video_engine（当前激活账号的 API Token / kaggle.json + 代理）。
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import video_engine as VE

API_BASE = "https://www.kaggle.com/api/v1"
UPLOAD_CHUNK = 2 * 1024 * 1024  # 2MB/片（256KB 整数倍；代理对 4MB 以上分片不稳定）
UPLOAD_PARTS = 8                # 大 tar 切成 8 份并行上传
UPLOAD_THREADS = 6              # 并行上传线程数


def _api(method, path, body=None, timeout=120, retries=3):
    return VE.api(method, path, body=body, timeout=timeout, retries=retries)


# ------------------------------------------------------------------ 数据集

def dataset_status(owner, slug):
    """查询数据集状态。返回 (http_code, data)；404 表示尚未创建。"""
    try:
        return _api("GET", "/datasets/status/%s/%s" % (owner, slug), timeout=30)
    except Exception as exc:  # noqa: BLE001
        return 0, {"error": str(exc)[:200]}


def dataset_view(owner, slug):
    try:
        return _api("GET", "/datasets/view/%s/%s" % (owner, slug), timeout=30)
    except Exception as exc:  # noqa: BLE001
        return 0, {"error": str(exc)[:200]}


def dataset_ready_state(owner, slug):
    """返回 (exists, ready, status_text, version)。"""
    code, data = dataset_status(owner, slug)
    if code == 404:
        return False, False, "not_created", 0
    if code != 200 or not isinstance(data, dict):
        return False, False, "unknown(%s)" % code, 0
    st = str(data.get("status") or "").lower()
    ver = int(data.get("currentVersionNumber") or data.get("versionNumber") or 0)
    return True, st in ("ready", "ok", "okay"), st or "unknown", ver


class _ProgressReader:
    """给 urllib 的流式上传包装：边读边回调进度。"""

    def __init__(self, fp, total, progress_cb=None):
        self.fp = fp
        self.total = max(1, int(total))
        self.done = 0
        self.cb = progress_cb
        self._last = 0.0

    def read(self, size=-1):
        chunk = self.fp.read(size)
        if chunk:
            self.done += len(chunk)
            now = time.time()
            if self.cb and (now - self._last >= 1.0 or self.done >= self.total):
                self._last = now
                try:
                    self.cb(self.done, self.total)
                except Exception:  # noqa: BLE001
                    pass
        return chunk

    def close(self):
        try:
            self.fp.close()
        except Exception:  # noqa: BLE001
            pass


def _blob_start(name, size, mtime, content_type=""):
    body = {
        "type": "DATASET",
        "name": name,
        "contentLength": int(size),
        "lastModifiedEpochSeconds": int(mtime),
    }
    if content_type:
        body["contentType"] = content_type
    code, data = _api("POST", "/blobs/upload", body, timeout=60)
    if code != 200 or not isinstance(data, dict) or not data.get("createUrl"):
        raise RuntimeError("申请上传地址失败（HTTP %s）：%s" % (code, str(data)[:240]))
    return str(data.get("token") or ""), str(data.get("createUrl") or "")


def _upload_openers():
    """上传通道：有代理时只用代理（直连 googleapis 不通，回退直连会卡满超时）。"""
    ops = VE._opener_list()
    if len(ops) > 1:
        return ops[:1]
    return ops


def _open_upload(req, timeout=60):
    last = None
    for op in _upload_openers():
        try:
            return op.open(req, timeout=timeout)
        except urllib.error.HTTPError:
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise last if last else RuntimeError("上传连接失败")


def _upload_offset(create_url, size):
    """查询 GCS 断点上传会话已接收字节数。返回 (code, offset)：200=已完成，308=未完成，404=会话过期。"""
    last = None
    for attempt in range(3):
        req = urllib.request.Request(create_url, data=b"", method="PUT")
        req.add_header("Content-Length", "0")
        req.add_header("Content-Range", "bytes */%d" % size)
        try:
            for op in _upload_openers():
                try:
                    with op.open(req, timeout=30) as r:
                        return 200, size
                except urllib.error.HTTPError as he:
                    if he.code == 308:
                        rng = he.headers.get("Range") or ""
                        m = re.search(r"bytes=0-(\d+)", rng)
                        return 308, (int(m.group(1)) + 1 if m else 0)
                    if he.code == 404:
                        return 404, 0
                    last = "HTTP %d" % he.code
                except Exception as exc:  # noqa: BLE001
                    last = exc
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(1 + attempt)
    raise RuntimeError("查询上传进度失败：%s" % str(last)[:160])


def _put_file(create_url, path, size, progress_cb=None, chunk=None, stop_fn=None):
    """分块断点上传（GCS resumable upload）：每片 2MB，失败后查询已收字节并续传。"""
    chunk = int(chunk or UPLOAD_CHUNK)
    try:
        code, offset = _upload_offset(create_url, size)
    except Exception:  # noqa: BLE001
        code, offset = 308, 0
    if code == 200:
        if progress_cb:
            progress_cb(size, size)
        return True
    if code == 404:
        raise RuntimeError("上传会话已过期")
    fails = 0
    with open(path, "rb") as fp:
        while offset < size:
            if stop_fn and stop_fn():
                raise RuntimeError("已取消")
            n = min(chunk, size - offset)
            fp.seek(offset)
            data = fp.read(n)
            req = urllib.request.Request(create_url, data=data, method="PUT")
            req.add_header("Content-Length", str(len(data)))
            req.add_header("Content-Type", "application/octet-stream")
            req.add_header("Content-Range", "bytes %d-%d/%d" % (offset, offset + len(data) - 1, size))
            try:
                with _open_upload(req, timeout=60) as r:
                    r.read()
                    st = r.status
                offset = size if st in (200, 201) else offset + len(data)
                fails = 0
            except urllib.error.HTTPError as he:
                if he.code in (200, 201):
                    offset = size
                    fails = 0
                elif he.code == 404:
                    raise RuntimeError("上传会话已过期")
                elif he.code in (401, 403):
                    raise RuntimeError("上传被拒绝：HTTP %d" % he.code)
                else:
                    fails += 1
                    if fails >= 10:
                        raise RuntimeError("上传分片连续失败：HTTP %d" % he.code)
                    time.sleep(min(12, 1 + fails))
                    code, offset = _upload_offset(create_url, size)
                    if code == 404:
                        raise RuntimeError("上传会话已过期")
                    if code == 200:
                        offset = size
            except Exception as exc:  # noqa: BLE001
                fails += 1
                if fails >= 10:
                    raise RuntimeError("上传分片连续失败：%s" % str(exc)[:160])
                time.sleep(min(12, 1 + fails))
                try:
                    code, offset = _upload_offset(create_url, size)
                except Exception:  # noqa: BLE001
                    code = 308
                if code == 404:
                    raise RuntimeError("上传会话已过期")
                if code == 200:
                    offset = size
            if progress_cb:
                try:
                    progress_cb(min(offset, size), size)
                except Exception:  # noqa: BLE001
                    pass
    return True


def _upload_one_blob(name, path, size, mtime, progress_cb=None, stop_fn=None):
    """单个文件（或分片）上传到独立 blob，失败自动重开新会话重试。"""
    last_err = None
    for attempt in range(3):
        if stop_fn and stop_fn():
            raise RuntimeError("已取消")
        token, create_url = _blob_start(name, size, mtime, content_type="application/x-tar")
        try:
            _put_file(create_url, path, size, progress_cb=progress_cb, stop_fn=stop_fn)
            return token
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < 2:
                time.sleep(2 + attempt * 3)
    raise RuntimeError("上传文件失败：%s" % str(last_err)[:200])


def _split_tar(tar_path, parts):
    """把大 tar 切成 parts 份（.part00..），已存在且大小匹配的分片直接复用。"""
    size = os.path.getsize(tar_path)
    base = os.path.basename(tar_path)
    out_dir = os.path.join(os.path.dirname(tar_path), "parts")
    os.makedirs(out_dir, exist_ok=True)
    align = 256 * 1024
    part_size = max(align, ((size + parts - 1) // parts + align - 1) // align * align)
    info = []
    with open(tar_path, "rb") as src:
        idx = 0
        remaining = size
        while remaining > 0:
            n = min(part_size, remaining)
            name = "%s.part%02d" % (base, idx)
            p = os.path.join(out_dir, name)
            if os.path.isfile(p) and os.path.getsize(p) == n:
                src.seek(n, 1)
            else:
                with open(p, "wb") as dst:
                    left = n
                    while left > 0:
                        buf = src.read(min(8 * 1024 * 1024, left))
                        if not buf:
                            raise RuntimeError("切分 tar 时读取提前结束")
                        dst.write(buf)
                        left -= len(buf)
            info.append((name, p, n))
            idx += 1
            remaining -= n
    return info


def upload_dataset_file(owner, slug, tar_path, title, subtitle="", description="",
                        version_notes="", progress_cb=None, parts=None, threads=None, stop_fn=None):
    """上传 tar 作为数据集文件（大文件切多份并行分片上传）；已存在则创建新版本。"""
    size = os.path.getsize(tar_path)
    mtime = os.path.getmtime(tar_path)
    name = os.path.basename(tar_path)
    parts = int(parts if parts is not None else UPLOAD_PARTS)
    threads = int(threads if threads is not None else UPLOAD_THREADS)
    if size <= 64 * 1024 * 1024 or parts <= 1:
        tokens = [_upload_one_blob(name, tar_path, size, mtime, progress_cb=progress_cb, stop_fn=stop_fn)]
    else:
        chunks = _split_tar(tar_path, parts)
        done = [0] * len(chunks)
        lock = threading.Lock()

        def _make_cb(i):
            def cb(d, t):
                with lock:
                    done[i] = d
                    if progress_cb:
                        progress_cb(sum(done), size)
            return cb

        tokens = [None] * len(chunks)
        errors = []

        def _worker(i):
            cname, cpath, csize = chunks[i]
            try:
                tokens[i] = _upload_one_blob(cname, cpath, csize, mtime, progress_cb=_make_cb(i), stop_fn=stop_fn)
            except Exception as exc:  # noqa: BLE001
                errors.append("%s: %s" % (cname, str(exc)[:120]))

        pool = []
        next_i = 0
        while next_i < len(chunks):
            if errors:
                break
            while len(pool) < max(1, threads) and next_i < len(chunks):
                t = threading.Thread(target=_worker, args=(next_i,), daemon=True)
                t.start()
                pool.append(t)
                next_i += 1
            time.sleep(0.5)
            for t in list(pool):
                if not t.is_alive():
                    t.join()
                    pool.remove(t)
        for t in pool:
            t.join()
        if errors:
            raise RuntimeError("分片上传失败：%s" % "；".join(errors[:3])[:300])
        if any(not x for x in tokens):
            raise RuntimeError("分片上传未完成")
    exists, _ready, _st, _ver = dataset_ready_state(owner, slug)
    files = [{"token": t, "description": ""} for t in tokens]
    if exists:
        body = {
            "versionNotes": str(version_notes or "更新训练数据集")[:400],
            "files": files,
            "deleteOldVersions": False,
        }
        code, data = _api("POST", "/datasets/create/version/%s/%s" % (owner, slug), body, timeout=180)
    else:
        body = {
            "ownerSlug": owner,
            "slug": slug,
            "title": str(title or slug)[:50],
            "licenseName": "CC0-1.0",
            "subtitle": str(subtitle or "DANN CheapLab segmentation training dataset")[:80],
            "description": str(description or "dann_cheaplab 源域核桃仁 + 目标域板栗仁 训练数据")[:2000],
            "isPrivate": True,
            "files": files,
            "categoryIds": ["image-processing"],
        }
        code, data = _api("POST", "/datasets/create/new", body, timeout=180)
    if code != 200 or not isinstance(data, dict):
        return False, "%s/%s" % (owner, slug), 0, "创建数据集失败（HTTP %s）：%s" % (code, str(data)[:240])
    err = str(data.get("error") or "").strip()
    if err:
        return False, "%s/%s" % (owner, slug), 0, err[:300]
    ref = str(data.get("ref") or ("%s/%s" % (owner, slug))).strip()
    ver = int(data.get("versionNumber") or 0)
    return True, ref, ver, ""


def wait_dataset_ready(owner, slug, timeout=1800, poll=15, on_tick=None, stop_fn=None):
    """轮询直到数据集处理完成（ready）。返回 (ready, status_text, version)。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if stop_fn and stop_fn():
            return False, "cancelled", 0
        exists, ready, st, ver = dataset_ready_state(owner, slug)
        if on_tick:
            try:
                on_tick({"exists": exists, "ready": ready, "status": st, "version": ver})
            except Exception:  # noqa: BLE001
                pass
        if exists and ready:
            return True, st, ver
        if exists and st in ("error", "failed"):
            return False, st, ver
        time.sleep(poll)
    return False, "timeout", 0


# ------------------------------------------------------------------ Kernel

def push_kernel(code, slug, title="DANN CheapLab Train", dataset_sources=None, machine=None,
                gpu=True, internet=True, timeout=150, no_run=False):
    """把一段 Python 源码作为 notebook 推到 Kaggle 并触发运行（可挂载数据集）。"""
    if "/" not in slug:
        raise ValueError("kernel slug 需要 owner/name 格式：%r" % slug)
    owner, name = slug.split("/", 1)
    body = {
        "slug": "%s/%s" % (owner, name),
        "newTitle": title,
        "text": json.dumps(VE._notebook(code, title), ensure_ascii=False),
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": bool(gpu),
        "enableInternet": bool(internet),
        "machineShape": machine or "NvidiaTeslaT4",
        "datasetDataSources": list(dataset_sources or []),
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
    }
    if no_run:
        # Quick Save：只保存版本（写入 datasetDataSources / 设置），不触发后台运行
        body["kernelExecutionType"] = "QUICK_SAVE"
    status, data = _api("POST", "/kernels/push", body, timeout=timeout)
    msg = str((data or {}).get("error") or (data or {}).get("message") or "").lower() if isinstance(data, dict) else ""
    if (status != 200 or (isinstance(data, dict) and data.get("hasError"))) and "already in use" in msg:
        alt_title = "%s %s" % (title, time.strftime("%m%d%H%M"))
        body["newTitle"] = alt_title
        body["text"] = json.dumps(VE._notebook(code, alt_title), ensure_ascii=False)
        status, data = _api("POST", "/kernels/push", body, timeout=timeout)
    if status != 200 or not isinstance(data, dict) or data.get("hasError"):
        raise RuntimeError("推送失败：%s" % str(data)[:320])
    ref = str(data.get("ref") or "").lstrip("/").replace("code/", "", 1) or slug
    try:
        VE.invalidate_cache("%s/%s" % (owner, name))
    except Exception:  # noqa: BLE001
        pass
    return {"ok": True, "ref": ref, "version": data.get("versionNumber"), "url": data.get("url")}


def kernel_status(slug):
    try:
        return VE.status(slug, retries=1)
    except Exception as exc:  # noqa: BLE001
        return {"status": "unknown", "transient": True, "error": str(exc)[:200]}


def kernel_logs(slug, n=120):
    try:
        return VE.logs(slug, n=n, use_cache=False)
    except Exception as exc:  # noqa: BLE001
        return ["[日志通道异常] %s" % str(exc)[:160]]


# ------------------------------------------------------------------ 产物

def output_files(slug):
    """列出 kernel 输出产物（保留完整相对路径）：[{path, url, size}]。"""
    try:
        code, data = VE._output_payload(slug)
    except Exception:  # noqa: BLE001
        return []
    if code != 200 or not isinstance(data, dict):
        return []
    out = []
    for f in data.get("files") or []:
        if not isinstance(f, dict):
            continue
        path = str(f.get("name") or f.get("fileName") or "").strip().lstrip("/")
        if not path:
            continue
        url = f.get("url") or f.get("signedUrl") or ""
        size = int(f.get("totalBytes") or f.get("size") or 0)
        out.append({"path": path, "url": url, "size": size})
    return out


def download_url(url, dest, timeout=900, progress_cb=None):
    """按 URL 下载到本地（先写 .part 再原子替换）。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last_err = None
    for op in VE._opener_list():
        try:
            with op.open(url, timeout=timeout) as r, open(dest + ".part", "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done = 0
                last = time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if progress_cb and (now - last >= 1.0):
                        last = now
                        try:
                            progress_cb(done, total or done)
                        except Exception:  # noqa: BLE001
                            pass
            os.replace(dest + ".part", dest)
            return True
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)[:160]
            try:
                if os.path.exists(dest + ".part"):
                    os.remove(dest + ".part")
            except OSError:
                pass
            continue
    raise RuntimeError("下载失败：%s" % (last_err or "未知错误"))
