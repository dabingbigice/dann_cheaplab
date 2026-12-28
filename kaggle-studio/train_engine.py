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
import time
import urllib.error
import urllib.parse
import urllib.request

import video_engine as VE

API_BASE = "https://www.kaggle.com/api/v1"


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


def _put_file(create_url, path, size, progress_cb=None):
    """把本地文件 PUT 到 blob 上传地址（GCS 断点上传会话，一次性整文件上传）。"""
    last_err = None
    for attempt in range(3):
        reader = None
        try:
            with open(path, "rb") as fp:
                reader = _ProgressReader(fp, size, progress_cb)
                req = urllib.request.Request(create_url, data=reader, method="PUT")
                req.add_header("Content-Length", str(size))
                req.add_header("Content-Type", "application/octet-stream")
                for op in VE._opener_list():
                    try:
                        with op.open(req, timeout=1800) as r:
                            r.read()
                            if 200 <= r.status < 300:
                                return True
                            last_err = "HTTP %s" % r.status
                            break
                    except urllib.error.HTTPError as he:
                        last_err = "HTTP %s" % he.code
                        if he.code in (400, 401, 403, 404):
                            raise RuntimeError("上传被拒绝：HTTP %d" % he.code) from he
                        continue
                    except Exception as exc:  # noqa: BLE001
                        last_err = str(exc)[:160]
                        continue
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)[:160]
        if attempt < 2:
            time.sleep(3 + attempt * 4)
    raise RuntimeError("上传文件失败：%s" % (last_err or "未知错误"))


def upload_dataset_file(owner, slug, tar_path, title, subtitle="", description="",
                        version_notes="", progress_cb=None):
    """上传一个 tar 作为数据集文件；已存在则创建新版本。返回 (ok, ref, version, error)。"""
    size = os.path.getsize(tar_path)
    mtime = os.path.getmtime(tar_path)
    name = os.path.basename(tar_path)
    token, create_url = _blob_start(name, size, mtime, content_type="application/x-tar")
    _put_file(create_url, tar_path, size, progress_cb=progress_cb)
    exists, _ready, _st, _ver = dataset_ready_state(owner, slug)
    files = [{"token": token, "description": ""}]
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
                gpu=True, internet=True, timeout=150):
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
        "datasetSources": list(dataset_sources or []),
        "competitionSources": [],
        "kernelSources": [],
        "modelSources": [],
    }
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
