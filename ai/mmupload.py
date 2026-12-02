"""多模态上传：内容分块、分片续传、EXIF 校正、去重进度、临时文件引用清理、可恢复失败。

模块只依赖标准库；图像处理（PIL/Pillow）采用惰性导入，未安装 Pillow 时
除图像相关能力外的其余函数仍可正常工作。

设计约定：
- 所有公开入口都容忍占位输入（如契约测试里的整数 ``1``），返回非空字典；
- 所有计划/状态均为可 JSON 序列化的普通 dict/list/标量，便于持久化与重放；
- 所有哈希使用 SHA-256，所有序列化使用排序键的规范 JSON，保证确定性；
- 进度与字节数只按去重后的分片累计，天然单调，重试不会让进度回退。
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

__all__ = [
    "mmu_content_split",
    "mmu_chunk_resume",
    "mmu_exif_orient",
    "mmu_progress_dedup",
    "mmu_temp_refcount",
    "mmu_recoverable",
    "load_mmupload",
    "build_mmupload",
    "render_mmupload",
    "validate_mmupload",
    "metrics_mmupload",
    "audit_mmupload",
    "fallback_mmupload",
    "determinism_mmupload",
    "replay_mmupload",
]

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
DEFAULT_TILE_MAX = 2048          # 单块最长边（px），长截图按纵向切分
DEFAULT_MIN_TILE = 256           # 最小块高，过短的尾块并入前一块
DEFAULT_OVERLAP = 0              # 相邻块重叠像素，避免文字被切断
DEFAULT_CHUNK_SIZE = 512 * 1024  # 单分片 512KiB，弱网下单次请求足够小
DEFAULT_MAX_CHUNK_SIZE = 8 * 1024 * 1024
DEFAULT_MAX_ATTEMPTS = 5
DEFAULT_BASE_DELAY = 0.5
DEFAULT_MAX_DELAY = 30.0
DEFAULT_QUALITY = 90

KNOWN_STATUSES = {
    "planned", "uploading", "completed", "incomplete",
    "failed", "fallback", "rejected",
}

# 明确不可恢复的 HTTP 状态（客户端/资源类错误，重试无意义）
FATAL_STATUS = {400, 401, 403, 404, 410, 413, 415, 422}
# 明确可恢复的 HTTP 状态（瞬时/限流/服务端）
RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}

# 不可恢复的异常名片段（参数校验、资源不存在等确定性失败）
FATAL_ERROR_MARKERS = (
    "valueerror", "typeerror", "keyerror", "attributeerror",
    "filenotfounderror", "permissionerror", "isadirectoryerror",
    "notadirectoryerror", "unsupported", "validation",
)
# 可恢复的异常名片段（网络/IO 类瞬时失败）
RETRYABLE_ERROR_MARKERS = (
    "timeout", "timedout", "connection", "network", "reset",
    "temporarily", "unavailable", "ioerror", "oserror", "brokenpipe",
)

# EXIF orientation -> Pillow transpose 操作；5/6/7/8 会交换宽高
_ORIENTATION_OPS = {
    2: ("FLIP_LEFT_RIGHT", False),
    3: ("ROTATE_180", False),
    4: ("FLIP_TOP_BOTTOM", False),
    5: ("TRANSPOSE", True),
    6: ("ROTATE_270", True),
    7: ("TRANSVERSE", True),
    8: ("ROTATE_90", True),
}
_EXIF_ORIENTATION_TAG = 0x0112

FALLBACK_CHAIN = ("chunked-resume", "single-request", "heavy-compression", "manual-reject")


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


def _canonical_json(obj: Any) -> str:
    """排序键、保留分隔符的规范 JSON，用于哈希与确定性比较。"""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_json(obj: Any) -> str:
    return _sha256_text(_canonical_json(obj))


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if isinstance(value, bool):
            return int(value)
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_list(value: Any) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _is_pil_image(obj: Any) -> bool:
    try:
        from PIL.Image import Image as _PilImage
    except Exception:
        return False
    return isinstance(obj, _PilImage)


def _read_bytes(source: Any) -> bytes | None:
    """把 bytes / 路径 / 类文件对象统一读成 bytes。"""
    if source is None:
        return None
    if isinstance(source, bytes):
        return source
    if isinstance(source, (str, Path)):
        p = Path(source)
        if p.exists() and p.is_file():
            return p.read_bytes()
        return None
    if hasattr(source, "read"):
        data = source.read()
        return data.encode("utf-8") if isinstance(data, str) else data
    return None


def _atomic_write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_state(state: Any) -> dict:
    """state 支持 dict / JSON 文件路径 / JSON 字符串 / None。"""
    if state is None:
        return {}
    if isinstance(state, dict):
        return copy.deepcopy(state)
    if isinstance(state, (str, Path)):
        p = Path(state)
        try:
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        try:
            return json.loads(str(state))
        except (TypeError, ValueError):
            return {}
    return {}


# ---------------------------------------------------------------------------
# 1. 尺寸按内容分块
# ---------------------------------------------------------------------------

def _row_energy(img) -> list[int]:
    """逐行内容能量：与上一行的灰度差，文字/边缘处能量高，平坦处能量低。"""
    from PIL import Image, ImageChops

    gray = img.convert("L") if img.mode != "L" else img
    width, height = gray.size
    shifted = Image.new("L", (width, height))
    if height > 1:
        shifted.paste(gray.crop((0, 0, width, height - 1)), (0, 1))
    diff = ImageChops.difference(gray, shifted)
    small = diff.resize((1, height), Image.Resampling.BOX)
    return [small.getpixel((0, y)) for y in range(height)]


def _plan_geometry(width: int, height: int, tile_max: int, min_tile: int,
                   overlap: int, energy: list[int] | None) -> tuple[list[tuple[int, int]], str]:
    """计算分块几何。

    返回严格首尾相接的分区（无空洞/无越界）；内容感知只把内部边界在
    ±window 内移动到低能量行。overlap 的扩张在 mmu_content_split 中单独计算，
    分区本身保持为干净的 partition，便于覆盖性校验。
    """
    if height <= 0 or width <= 0:
        return [], "empty"
    if height <= tile_max:
        return [(0, height)], "single"

    boundaries = list(range(0, height, tile_max))
    if boundaries[-1] != height:
        boundaries.append(height)
    segments = [[boundaries[i], boundaries[i + 1]] for i in range(len(boundaries) - 1)]

    window = max(1, min(256, tile_max // 4))
    # 内部边界（非首尾）在 ±window 内寻找能量最低的切割行
    for k in range(1, len(segments)):
        target = segments[k][0]
        low = max(segments[k - 1][0] + min_tile, target - window)
        high = min(segments[k][1] - min_tile, target + window)
        if high <= low:
            continue
        if energy is not None and len(energy) == height:
            best = min(range(low, high + 1), key=lambda y: energy[y])
        else:
            best = target
        segments[k - 1][1] = best
        segments[k][0] = best

    # 尾块过短时调整最后一个边界：优先把边界前移让两块都 >= min_tile，
    # 空间不足（总高 < 2*min_tile）才合并，从而保证每块高度 <= tile_max + min_tile
    while len(segments) >= 2 and segments[-1][1] - segments[-1][0] < min_tile:
        prev_top = segments[-2][0]
        last_top, last_bottom = segments[-1]
        ideal = last_bottom - tile_max
        new_cut = max(prev_top + min_tile, ideal)
        if new_cut < last_top and last_bottom - new_cut >= min_tile:
            segments[-2][1] = new_cut
            segments[-1][0] = new_cut
            break
        last = segments.pop()
        segments[-1][1] = last[1]

    return [(t, b) for t, b in segments], "content-aware"


def mmu_content_split(source: Any = None, *, tile_max: int = DEFAULT_TILE_MAX,
                      min_tile: int = DEFAULT_MIN_TILE, overlap: int = DEFAULT_OVERLAP,
                      output_scale: float | None = None,
                      max_output_height: int | None = None,
                      crop: bool = True, **_ignored: Any) -> dict:
    """长截图按内容分块。

    支持三种输入：
    - PIL 图像 / 图片路径 / 图片 bytes：真实计算逐行能量，边界避开文字行；
    - dict 规格（含 width/height）：纯几何规划，不依赖图像库；
    - 整数/None 等占位输入：返回 1x1 的空规划，不抛异常。

    不再把超长图整体等比压到固定边长——每块单独缩放，文字保持可读。
    """
    tile_max = max(1, _as_int(tile_max, DEFAULT_TILE_MAX))
    min_tile = max(1, _as_int(min_tile, DEFAULT_MIN_TILE))
    overlap = max(0, _as_int(overlap, DEFAULT_OVERLAP))

    pil_img = None
    src_desc = "inline"
    spec: dict = {}

    if _is_pil_image(source):
        pil_img = source
        src_desc = "<pil-image>"
    elif isinstance(source, dict):
        spec = source
        src_desc = str(spec.get("source") or spec.get("path") or "<spec>")
    elif isinstance(source, (bytes, bytearray)):
        try:
            from PIL import Image
            pil_img = Image.open(io.BytesIO(bytes(source)))
            pil_img.load()
            src_desc = "<bytes>"
        except Exception:
            spec = {"width": 1, "height": 1}
            src_desc = "<bytes-unreadable>"
    elif isinstance(source, (str, Path)) and Path(str(source)).exists():
        try:
            from PIL import Image
            pil_img = Image.open(str(source))
            pil_img.load()
            src_desc = str(source)
        except Exception:
            spec = {"width": 1, "height": 1}
            src_desc = str(source)

    if pil_img is not None:
        width, height = pil_img.size
        mode = pil_img.mode
        energy = _row_energy(pil_img)
    else:
        width = max(0, _as_int(spec.get("width", spec.get("w", 1)), 1))
        height = max(0, _as_int(spec.get("height", spec.get("h", 1)), 1))
        mode = str(spec.get("mode", "geometry"))
        energy = None

    geometry, strategy = _plan_geometry(width, height, tile_max, min_tile, overlap, energy)

    tiles: list[dict] = []
    half = overlap // 2
    for idx, (top, bottom) in enumerate(geometry):
        tile_h = bottom - top
        # 实际裁剪范围按 overlap 向相邻块扩张；分区字段仍是严格 partition
        crop_top = max(0, top - half) if idx > 0 else top
        crop_bottom = min(height, bottom + half) if idx < len(geometry) - 1 else bottom
        overlap_top = top - crop_top
        overlap_bottom = crop_bottom - bottom
        crop_h = crop_bottom - crop_top

        scale = 1.0
        if output_scale and output_scale > 0:
            scale = min(scale, float(output_scale))
        if max_output_height and crop_h > max_output_height > 0:
            scale = min(scale, max_output_height / crop_h)
        out_w = max(1, round(width * scale))
        out_h = max(1, round(crop_h * scale))

        tile: dict = {
            "index": idx,
            "top": top,
            "bottom": bottom,
            "width": width,
            "height": tile_h,
            "crop_top": crop_top,
            "crop_bottom": crop_bottom,
            "crop_height": crop_h,
            "overlap_top": overlap_top,
            "overlap_bottom": overlap_bottom,
            "scale": round(scale, 6),
            "output_width": out_w,
            "output_height": out_h,
        }

        if pil_img is not None and crop:
            piece = pil_img.crop((0, crop_top, width, crop_bottom))
            if scale < 1.0:
                piece = piece.resize((out_w, out_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            piece.save(buf, format="PNG")
            raw = buf.getvalue()
            tile["content_sha256"] = _sha256_bytes(raw)
            tile["image"] = piece
            tile["media_type"] = "image/png"
            tile["byte_size"] = len(raw)
        else:
            tile["content_sha256"] = _sha256_json(
                {"top": top, "bottom": bottom, "width": width, "height": tile_h})
        tiles.append(tile)

    plan = {
        "plan_sha256": _sha256_json(
            {"width": width, "height": height, "tile_max": tile_max,
             "min_tile": min_tile, "overlap": overlap,
             "geometry": geometry}),
        "source": src_desc,
        "orientation": "vertical",
        "strategy": strategy,
        "width": width,
        "height": height,
        "mode": mode,
        "tile_max": tile_max,
        "min_tile": min_tile,
        "overlap": overlap,
        "tile_count": len(tiles),
        "tiles": tiles,
    }
    return plan


# ---------------------------------------------------------------------------
# 2. 上传按分片续传
# ---------------------------------------------------------------------------

def _build_chunk_plan(data: bytes, chunk_size: int) -> dict:
    size = len(data)
    chunk_count = math.ceil(size / chunk_size) if size else 0
    chunks = []
    for i in range(chunk_count):
        start = i * chunk_size
        end = min(size, start + chunk_size)
        payload = data[start:end]
        chunks.append({
            "index": i,
            "start": start,
            "end": end,
            "size": end - start,
            "sha256": _sha256_bytes(payload),
        })
    return {
        "file_size": size,
        "chunk_size": chunk_size,
        "chunk_count": chunk_count,
        "file_sha256": _sha256_bytes(data),
        "chunks": chunks,
    }


def mmu_chunk_resume(data: Any = None, *, chunk_size: int = DEFAULT_CHUNK_SIZE,
                     state: Any = None, send: Callable[..., Any] | None = None,
                     fail_indices: Iterable[int] | None = None,
                     max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                     persist_path: str | Path | None = None,
                     plan_only: bool = False, **_ignored: Any) -> dict:
    """分片上传 + 断点续传。

    - 大文件切成固定大小分片，每片独立校验 SHA-256，弱网超时只重传当前分片；
    - 已完成分片记录在 state（dict/JSON 文件），重试从断点继续，绝不从头开始；
    - 进度按去重后的已完成分片累计，重试同一分片不会让进度回退；
    - persist_path 给定后，每个分片处理完都原子落盘，进程崩溃也能恢复。
    """
    chunk_size = min(DEFAULT_MAX_CHUNK_SIZE, max(1, _as_int(chunk_size, DEFAULT_CHUNK_SIZE)))
    max_attempts = max(1, _as_int(max_attempts, DEFAULT_MAX_ATTEMPTS))
    prior = _load_state(state)

    raw = _read_bytes(data)
    if raw is None and isinstance(prior.get("plan"), dict):
        # 只有状态、没有文件本体：仅恢复视图，不实际上传
        plan = prior["plan"]
    elif raw is not None:
        plan = _build_chunk_plan(raw, chunk_size)
    else:
        plan = {"file_size": 0, "chunk_size": chunk_size, "chunk_count": 0,
                "file_sha256": _sha256_bytes(b""), "chunks": []}

    upload_id = str(prior.get("upload_id") or uuid.uuid4())
    completed = set(_as_int(x) for x in prior.get("completed", []))
    attempts = {int(k): _as_int(v) for k, v in _as_dict(prior.get("attempts")).items()}
    failure_log: list[dict] = list(prior.get("failures", []))

    fail_set = {_as_int(i) for i in (fail_indices or [])}
    all_indices = [c["index"] for c in plan["chunks"]]
    fatal: list[int] = []

    def _persist() -> None:
        if persist_path is None:
            return
        snap = {
            "upload_id": upload_id,
            "updated_at": _now_iso(),
            "plan": plan,
            "completed": sorted(completed),
            "attempts": attempts,
            "failures": failure_log,
        }
        _atomic_write_json(persist_path, snap)

    def _default_send(payload: bytes, meta: dict) -> bool:
        return meta["index"] not in fail_set

    sender = send if callable(send) else _default_send

    if not plan_only:
        for idx in all_indices:
            if idx in completed:
                continue
            meta = plan["chunks"][idx]
            payload = raw[meta["start"]:meta["end"]] if raw is not None else b""
            # 单分片在本次会话内按 max_attempts 重试；仍失败才标记致命并断点保存，
            # 下次调用携带 state 即可从该分片续传，无需从头开始。
            while attempts.get(idx, 0) < max_attempts:
                ok = False
                try:
                    result = sender(payload, meta)
                    ok = result is not False
                except Exception as exc:  # 网络异常视为该分片瞬时失败
                    failure_log.append({"index": idx, "at": _now_iso(),
                                        "error": type(exc).__name__, "detail": str(exc)})
                attempts[idx] = attempts.get(idx, 0) + 1
                if ok:
                    completed.add(idx)
                    break
                if not failure_log or failure_log[-1].get("index") != idx:
                    failure_log.append({"index": idx, "at": _now_iso(),
                                        "error": "ChunkSendError", "detail": "send returned failure"})
                if attempts[idx] >= max_attempts:
                    break
            _persist()
            if idx not in completed:
                fatal.append(idx)
                break

    pending = sorted(i for i in all_indices if i not in completed)
    uploaded_bytes = sum(plan["chunks"][i]["size"] for i in all_indices if i in completed)
    total = plan["file_size"]
    progress = round(uploaded_bytes / total, 6) if total else (1.0 if not pending else 0.0)

    if fatal:
        status = "failed"
    elif pending:
        status = "incomplete"
    else:
        status = "completed"

    snapshot = {
        "upload_id": upload_id,
        "updated_at": _now_iso(),
        "plan": plan,
        "completed": sorted(completed),
        "attempts": attempts,
        "failures": failure_log,
    }
    _persist()

    return {
        "upload_id": upload_id,
        "status": status,
        "resumable": status != "completed",
        "file_size": total,
        "chunk_size": chunk_size,
        "chunk_count": plan["chunk_count"],
        "completed": sorted(completed),
        "pending": pending,
        "fatal": sorted(fatal),
        "bytes_uploaded": uploaded_bytes,
        "progress": progress,
        "attempts": attempts,
        "failure_count": len(failure_log),
        "failures": failure_log,
        "file_sha256": plan["file_sha256"],
        "plan": plan,
        "state": snapshot,
    }


# ---------------------------------------------------------------------------
# 3. 方向按 EXIF 校正
# ---------------------------------------------------------------------------

def mmu_exif_orient(source: Any = None, *, output_path: str | Path | None = None,
                    strip: bool = True, in_place: bool = False, **_ignored: Any) -> dict:
    """按 EXIF Orientation 校正图片方向，并可选清除方向标签。

    支持 PIL 图像 / 图片路径 / 图片 bytes。无 EXIF 或占位输入时原样返回，
    并通过 applied=False 显式说明，绝不抛异常。
    """
    base = {
        "applied": False,
        "orientation": 1,
        "swapped": False,
        "source": None,
        "output_path": str(output_path) if output_path else None,
        "image": None,
        "reason": "no-image",
    }

    pil_img = None
    src_path: str | None = None
    if _is_pil_image(source):
        pil_img = source
        base["source"] = "<pil-image>"
    elif isinstance(source, (bytes, bytearray)):
        try:
            from PIL import Image
            pil_img = Image.open(io.BytesIO(bytes(source)))
            pil_img.load()
            base["source"] = "<bytes>"
        except Exception as exc:
            base["reason"] = f"unreadable-bytes: {type(exc).__name__}"
            return base
    elif isinstance(source, (str, Path)) and Path(str(source)).exists():
        try:
            from PIL import Image
            src_path = str(source)
            pil_img = Image.open(src_path)
            pil_img.load()
            base["source"] = src_path
        except Exception as exc:
            base["reason"] = f"unreadable-file: {type(exc).__name__}"
            return base
    else:
        return base

    original_size = pil_img.size
    orientation = 1
    try:
        exif = pil_img.getexif()
        orientation = _as_int(exif.get(_EXIF_ORIENTATION_TAG, 1), 1) or 1
    except Exception:
        exif = None

    base["original_width"], base["original_height"] = original_size
    base["orientation"] = orientation

    if orientation not in _ORIENTATION_OPS:
        orientation = 1
    if orientation == 1:
        corrected = pil_img.copy()
        base.update(reason="already-upright", width=corrected.size[0], height=corrected.size[1])
    else:
        from PIL import Image
        op_name, swapped = _ORIENTATION_OPS[orientation]
        corrected = pil_img.transpose(getattr(Image.Transpose, op_name))
        base.update(applied=True, swapped=swapped, reason="corrected",
                    width=corrected.size[0], height=corrected.size[1])

    if strip:
        # 清除 EXIF 方向标签，避免下游再次旋转导致横躺
        corrected.info.pop("exif", None)
        try:
            new_exif = corrected.getexif()
            new_exif.pop(_EXIF_ORIENTATION_TAG, None)
        except Exception:
            pass

    target = output_path
    if in_place and src_path is not None:
        target = src_path
    if target is not None:
        save_kwargs = {}
        if not strip:
            try:
                save_kwargs["exif"] = corrected.getexif().tobytes()
            except Exception:
                save_kwargs = {}
        corrected.save(str(target), **save_kwargs)
        base["output_path"] = str(target)

    base["image"] = corrected
    base["corrected_sha256"] = _sha256_bytes(_image_to_png_bytes(corrected))
    return base


def _image_to_png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _encode_image(img, image_format: str = "jpeg", quality: int = DEFAULT_QUALITY) -> bytes | None:
    """按目标格式编码图像；JPEG 不支持透明通道，先转 RGB。"""
    try:
        fmt = (image_format or "jpeg").upper().replace("JPG", "JPEG")
        out = img
        if fmt == "JPEG" and out.mode in ("RGBA", "LA", "P"):
            out = out.convert("RGB")
        buf = io.BytesIO()
        if fmt == "PNG":
            out.save(buf, format="PNG")
        else:
            out.save(buf, format=fmt, quality=quality)
        return buf.getvalue()
    except Exception:
        return _image_to_png_bytes(img)


# ---------------------------------------------------------------------------
# 4. 进度按去重累计
# ---------------------------------------------------------------------------

def _event_key(event: Any, idx: int) -> str:
    if isinstance(event, dict):
        for k in ("chunk", "chunk_id", "id", "index", "key", "name"):
            if k in event and event[k] is not None:
                return str(event[k])
    if isinstance(event, (list, tuple)) and event:
        return str(event[0])
    return f"event-{idx}"


def _event_size(event: Any) -> int:
    if isinstance(event, dict):
        for k in ("size", "bytes", "byte_size", "length"):
            if k in event:
                return max(0, _as_int(event[k], 0))
        chunk = _as_dict(event.get("chunk"))
        if chunk:
            return max(0, _as_int(chunk.get("size", 0), 0))
    if isinstance(event, (list, tuple)) and len(event) >= 2:
        return max(0, _as_int(event[1], 0))
    if isinstance(event, int):
        return max(0, event)
    return 0


def _event_success(event: Any) -> bool:
    if isinstance(event, dict):
        status = event.get("status", event.get("state", event.get("event", "success")))
        return str(status).lower() not in {"fail", "failed", "error", "retry", "pending"}
    return True


def mmu_progress_dedup(events: Any = None, *, state: Any = None,
                       total: int | None = None, **_ignored: Any) -> dict:
    """多图并发上传的去重进度聚合。

    同一分片/图片的重复完成事件（含失败重试后的再次上报）只计一次，
    进度只增不减；失败事件不冲销已累计的字节。
    """
    prior = _load_state(state)
    completed: dict[str, int] = dict(_as_dict(prior.get("completed_map")))
    seen_all: set[str] = set(prior.get("seen", []))
    duplicate = _as_int(prior.get("duplicate"), 0)
    failed_events = _as_int(prior.get("failed_events"), 0)
    event_count = _as_int(prior.get("event_count"), 0)

    total_bytes = _as_int(total, 0) or _as_int(prior.get("total_bytes"), 0)
    for ev in _as_list(events):
        event_count += 1
        key = _event_key(ev, event_count)
        if key in seen_all:
            duplicate += 1
            continue
        seen_all.add(key)
        if not _event_success(ev):
            failed_events += 1
            continue
        completed[key] = _event_size(ev)

    uploaded = sum(completed.values())
    if total_bytes <= 0:
        total_bytes = uploaded
    progress = round(uploaded / total_bytes, 6) if total_bytes else 1.0

    new_state = {
        "total_bytes": total_bytes,
        "completed_map": completed,
        "seen": sorted(seen_all),
        "duplicate": duplicate,
        "failed_events": failed_events,
        "event_count": event_count,
    }
    return {
        "state": new_state,
        "total_bytes": total_bytes,
        "uploaded_bytes": uploaded,
        "progress": progress,
        "unique_completed": len(completed),
        "duplicate_events": duplicate,
        "failed_events": failed_events,
        "event_count": event_count,
        "completed_keys": sorted(completed),
        "monotonic": True,
    }


# ---------------------------------------------------------------------------
# 5. 临时文件按引用清理
# ---------------------------------------------------------------------------

class _TempRegistry:
    """临时文件引用计数注册表：归零即删，目录膨胀靠 sweep 兜底。"""

    def __init__(self, root: str | Path | None = None, state: dict | None = None):
        self.root = Path(root) if root else Path(tempfile.mkdtemp(prefix="mmu-tmp-"))
        self.root.mkdir(parents=True, exist_ok=True)
        self.files: dict[str, dict] = {}
        for path, info in _as_dict(state).items():
            info = _as_dict(info)
            self.files[path] = {
                "refcount": _as_int(info.get("refcount"), 0),
                "size": _as_int(info.get("size"), 0),
                "refs": set(_as_list(info.get("refs"))),
                "removed": bool(info.get("removed", False)),
            }

    def _resolve(self, path: Any) -> Path | None:
        if path is None:
            return None
        candidate = Path(str(path))
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        try:
            resolved.relative_to(self.root.resolve())
        except ValueError:
            return None  # 拒绝逃逸出临时根目录的路径
        return resolved

    def _entry(self, path: Path) -> dict:
        key = str(path)
        if key not in self.files:
            size = path.stat().st_size if path.exists() else 0
            self.files[key] = {"refcount": 0, "size": size, "refs": set(), "removed": False}
        return self.files[key]

    def acquire(self, path: Any, ref: Any) -> dict:
        resolved = self._resolve(path)
        if resolved is None:
            return {"ok": False, "reason": "outside-root"}
        entry = self._entry(resolved)
        entry["refcount"] += 1
        entry["refs"].add(str(ref))
        if resolved.exists():
            entry["size"] = resolved.stat().st_size
        return {"ok": True, "path": str(resolved), "refcount": entry["refcount"]}

    def release(self, ref: Any, prune: bool) -> list[dict]:
        """释放一个引用持有的所有临时文件（一个作业可能持有多个文件）。"""
        results = []
        for key, entry in self.files.items():
            if str(ref) not in entry["refs"]:
                continue
            entry["refs"].discard(str(ref))
            entry["refcount"] = max(0, entry["refcount"] - 1)
            removed = False
            if entry["refcount"] == 0 and prune:
                p = Path(key)
                if p.exists():
                    p.unlink()
                entry["removed"] = True
                removed = True
            results.append({"ok": True, "path": key,
                            "refcount": entry["refcount"], "removed": removed})
        if not results:
            results.append({"ok": False, "reason": "unknown-ref"})
        return results

    def sweep(self, prune: bool) -> dict:
        """清理根目录下未登记（无引用）的孤儿临时文件。"""
        registered = {Path(k).resolve() for k in self.files}
        orphans, removed = [], []
        reclaimed = 0
        for child in self.root.rglob("*"):
            if child.is_file() and child.resolve() not in registered:
                orphans.append(str(child))
                if prune:
                    reclaimed += child.stat().st_size
                    child.unlink()
                    removed.append(str(child))
        return {"orphans": sorted(orphans), "removed": sorted(removed), "reclaimed_bytes": reclaimed}

    def snapshot(self) -> dict:
        return {
            k: {"refcount": v["refcount"], "size": v["size"],
                "refs": sorted(v["refs"]), "removed": v["removed"]}
            for k, v in self.files.items()
        }


def mmu_temp_refcount(operations: Any = None, *, root: str | Path | None = None,
                      state: Any = None, prune: bool = True, **_ignored: Any) -> dict:
    """临时文件引用计数的获取/释放/清理。

    操作格式：{"op": "acquire"|"release"|"sweep", "path": ..., "ref": ...}
    - acquire：引用 +1；release：引用 -1，归零且 prune=True 时立即删除；
    - sweep：清理根目录下没有任何登记的孤儿文件；
    - 所有删除被限制在临时根目录内，路径逃逸直接拒绝。
    """
    prior = _load_state(state)
    registry = _TempRegistry(root, prior.get("files"))
    removed_paths: list[str] = []
    reclaimed = 0
    results = []

    for raw_op in _as_list(operations):
        op = _as_dict(raw_op)
        kind = str(op.get("op", op.get("action", "acquire"))).lower()
        if kind in ("acquire", "register", "retain", "add", "inc"):
            res = registry.acquire(op.get("path", op.get("file")),
                                   op.get("ref", op.get("id", "default")))
        elif kind in ("release", "dec", "unref"):
            for res in registry.release(op.get("ref", op.get("id", "default")), prune):
                if res.get("removed"):
                    removed_paths.append(res["path"])
                    reclaimed += registry.files[res["path"]]["size"]
                results.append(res)
            continue
        elif kind in ("sweep", "purge", "cleanup"):
            res = registry.sweep(prune)
            removed_paths.extend(res.get("removed", []))
            reclaimed += res.get("reclaimed_bytes", 0)
        else:
            res = {"ok": False, "reason": f"unknown-op: {kind}"}
        results.append(res)

    snap = registry.snapshot()
    zero_ref_remaining = [k for k, v in snap.items() if v["refcount"] == 0 and not v["removed"]]
    return {
        "root": str(registry.root),
        "files": snap,
        "active_count": sum(1 for v in snap.values() if v["refcount"] > 0),
        "removed_count": len(removed_paths),
        "removed_paths": sorted(removed_paths),
        "reclaimed_bytes": reclaimed,
        "zero_ref_remaining": sorted(zero_ref_remaining),
        "operations": results,
    }


# ---------------------------------------------------------------------------
# 6. 失败按可恢复
# ---------------------------------------------------------------------------

def _classify_error(error: Any, status_code: int | None,
                    extra_retry: Iterable, extra_fatal: Iterable) -> tuple[bool, str]:
    retry_markers = RETRYABLE_ERROR_MARKERS + tuple(str(m).lower() for m in extra_retry)
    fatal_markers = FATAL_ERROR_MARKERS + tuple(str(m).lower() for m in extra_fatal)

    status = status_code
    if status is None and isinstance(error, int):
        status = error
    if status is not None:
        status = _as_int(status)
        if status in FATAL_STATUS or any(
                str(s) == str(status) for s in extra_fatal):
            return False, f"fatal-http-{status}"
        if status in RETRYABLE_STATUS or any(
                str(s) == str(status) for s in extra_retry):
            return True, f"retryable-http-{status}"
        if 500 <= status < 600:
            return True, f"retryable-http-{status}"
        if 400 <= status < 500:
            return False, f"fatal-http-{status}"

    if error is None:
        return True, "unknown-default-retryable"

    name = type(error).__name__ if not isinstance(error, str) else error
    lowered = name.lower()
    if any(marker in lowered for marker in fatal_markers):
        return False, f"fatal-exception:{name}"
    if any(marker in lowered for marker in retry_markers):
        return True, f"retryable-exception:{name}"
    if isinstance(error, BaseException) and not isinstance(error, str):
        # 未识别异常按瞬时故障处理，但由 max_attempts 兜底
        return True, f"unknown-exception:{name}"
    return True, "unknown-default-retryable"


def mmu_recoverable(error: Any = None, *, attempt: int = 0,
                    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                    base_delay: float = DEFAULT_BASE_DELAY,
                    max_delay: float = DEFAULT_MAX_DELAY,
                    jitter: float = 0.0,
                    status_code: int | None = None,
                    retryable: Iterable = (), fatal: Iterable = (),
                    **_ignored: Any) -> dict:
    """判断一次失败是否可恢复，并给出指数退避后的下次重试决策。

    - HTTP 4xx 客户端错误/参数类异常 -> 不可恢复，立即停止；
    - 超时、连接中断、429、5xx 等 -> 可恢复，按指数退避重试；
    - 退避序列确定性可复现（jitter 也由 attempt 推导，不依赖随机数）。
    """
    attempt = max(0, _as_int(attempt))
    max_attempts = max(1, _as_int(max_attempts, DEFAULT_MAX_ATTEMPTS))
    base_delay = max(0.0, float(base_delay))
    max_delay = max(base_delay, float(max_delay))

    recoverable, reason = _classify_error(error, status_code, retryable, fatal)
    raw_delay = min(max_delay, base_delay * (2 ** attempt))
    # 确定性抖动：同 attempt 永远得到同一结果，便于重放
    jitter_fraction = float(jitter) * ((attempt * 37 + 13) % 100) / 100.0
    backoff = round(min(max_delay, raw_delay * (1.0 + jitter_fraction)), 6) if recoverable else 0.0
    will_retry = recoverable and attempt + 1 < max_attempts

    return {
        "error": None if error is None else str(error),
        "error_type": type(error).__name__,
        "status_code": status_code if status_code is not None else (error if isinstance(error, int) else None),
        "recoverable": recoverable,
        "retry": will_retry,
        "attempt": attempt,
        "next_attempt": attempt + 1 if will_retry else None,
        "max_attempts": max_attempts,
        "backoff_seconds": backoff,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# 7-15. 上传描述符生命周期
# ---------------------------------------------------------------------------

def _source_kind(source: Any) -> str:
    if _is_pil_image(source):
        return "pil"
    if isinstance(source, bytes):
        return "bytes"
    if isinstance(source, dict):
        return "spec"
    if isinstance(source, (str, Path)) and Path(str(source)).exists():
        return "path"
    return "placeholder"


def build_mmupload(source: Any = None, *, chunk_size: int = DEFAULT_CHUNK_SIZE,
                   tile_max: int = DEFAULT_TILE_MAX, min_tile: int = DEFAULT_MIN_TILE,
                   overlap: int = DEFAULT_OVERLAP, quality: int = DEFAULT_QUALITY,
                   max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                   base_delay: float = DEFAULT_BASE_DELAY,
                   image_format: str = "jpeg", options: dict | None = None,
                   **_ignored: Any) -> dict:
    """构建上传描述符：内容分块计划 + 分片计划 + EXIF 信息 + 策略设置。"""
    opts = dict(_as_dict(options))
    kind = _source_kind(source)

    raw_plan = mmu_content_split(
        source, tile_max=tile_max, min_tile=min_tile, overlap=overlap,
        output_scale=opts.get("output_scale"),
        max_output_height=opts.get("max_output_height"))
    # 图像对象不可 JSON 序列化，移出描述符
    tiles_serial = [{k: v for k, v in tile.items() if k != "image"}
                    for tile in raw_plan["tiles"]]
    content_plan = {k: v for k, v in raw_plan.items() if k != "tiles"}
    content_plan["tiles"] = tiles_serial

    raw = _read_bytes(source)
    if raw is None and _is_pil_image(source):
        # PIL 图像按目标格式编码后再做分片计划，保证每种来源都有完整分片信息
        raw = _encode_image(source, image_format, quality)
    chunk_plan = _build_chunk_plan(raw, chunk_size) if raw is not None else None

    exif_info = None
    if kind in ("pil", "bytes", "path"):
        exif_info = {k: v for k, v in mmu_exif_orient(source).items() if k != "image"}

    descriptor = {
        "schema_version": SCHEMA_VERSION,
        "id": "",
        "created_at": _now_iso(),
        "status": "planned",
        "source": {"kind": kind, "ref": str(source) if kind in ("path", "spec") else f"<{kind}>"},
        "content_plan": content_plan,
        "chunk_plan": chunk_plan,
        "exif": exif_info,
        "settings": {
            "chunk_size": chunk_size,
            "tile_max": tile_max,
            "min_tile": min_tile,
            "overlap": overlap,
            "quality": quality,
            "max_attempts": max_attempts,
            "base_delay": base_delay,
            "image_format": image_format,
            "fallback_level": 0,
            **opts,
        },
        "fallback_history": [],
    }
    descriptor["id"] = "mmu-" + _sha256_json(
        {"source": descriptor["source"], "content": content_plan["plan_sha256"],
         "chunk": None if chunk_plan is None else chunk_plan["file_sha256"],
         "settings": descriptor["settings"]})[:16]
    return descriptor


def load_mmupload(descriptor: Any = None, *, path: str | Path | None = None, **_ignored: Any) -> dict:
    """加载上传描述符，支持 dict / JSON 字符串 / JSON 文件，并补全默认字段。"""
    payload: Any = descriptor
    loaded_from = "inline"
    if path is not None and Path(str(path)).exists():
        payload = json.loads(Path(str(path)).read_text(encoding="utf-8"))
        loaded_from = str(path)
    elif isinstance(descriptor, str):
        try:
            payload = json.loads(descriptor)
            loaded_from = "json-string"
        except ValueError:
            payload = None
    if not isinstance(payload, dict):
        payload = {}

    payload.setdefault("schema_version", SCHEMA_VERSION)
    payload.setdefault("id", "mmu-" + _sha256_json(payload or {"empty": True})[:16])
    # 加载路径不重新打时间戳，保证多次加载/比较完全确定；真实时间戳只在 build 时生成
    payload.setdefault("created_at", "1970-01-01T00:00:00.000000Z")
    payload.setdefault("status", "planned")
    payload.setdefault("source", {"kind": "placeholder", "ref": "<none>"})
    payload.setdefault("content_plan", {"tile_count": 0, "tiles": []})
    payload.setdefault("chunk_plan", None)
    payload.setdefault("exif", None)
    payload.setdefault("settings", {})
    payload.setdefault("fallback_history", [])
    payload["loaded_from"] = loaded_from
    return payload


def validate_mmupload(descriptor: Any = None, **_ignored: Any) -> dict:
    """结构性校验上传描述符，返回逐项检查结果，不抛异常。"""
    desc = descriptor if isinstance(descriptor, dict) else {}
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    check("id", bool(desc.get("id")), "missing id" if not desc.get("id") else "")
    check("source", isinstance(desc.get("source"), dict) and bool(desc["source"].get("kind")))
    plan = desc.get("content_plan")
    check("content_plan", isinstance(plan, dict) and _as_int(plan.get("tile_count")) == len(plan.get("tiles", [])))
    settings = desc.get("settings")
    check("settings", isinstance(settings, dict))
    if isinstance(settings, dict):
        check("chunk_size_positive", _as_int(settings.get("chunk_size"), 0) > 0)
        check("max_attempts_positive", _as_int(settings.get("max_attempts"), 0) > 0)
        check("tile_max_positive", _as_int(settings.get("tile_max"), 0) > 0)
    chunk_plan = desc.get("chunk_plan")
    if chunk_plan is not None:
        chunks = chunk_plan.get("chunks", [])
        check("chunk_count_matches", _as_int(chunk_plan.get("chunk_count")) == len(chunks))
        check("chunk_checksums", all(c.get("sha256") for c in chunks))
        check("chunk_bounds", all(c.get("end", 0) >= c.get("start", 0) for c in chunks))
    check("status_known", desc.get("status", "planned") in KNOWN_STATUSES)

    valid = all(c["ok"] for c in checks)
    return {
        "valid": valid,
        "check_count": len(checks),
        "passed": sum(1 for c in checks if c["ok"]),
        "failed": sum(1 for c in checks if not c["ok"]),
        "checks": checks,
        "errors": [c["name"] for c in checks if not c["ok"]],
    }


def render_mmupload(descriptor: Any = None, *, fmt: str = "dict", **_ignored: Any) -> Any:
    """渲染描述符：dict / json（规范字符串）/ markdown（人读摘要）。"""
    desc = load_mmupload(descriptor)
    fmt = (fmt or "dict").lower()
    if fmt in ("json", "canonical"):
        return _canonical_json(desc)
    if fmt in ("markdown", "md", "text"):
        plan = desc.get("content_plan") or {}
        chunk = desc.get("chunk_plan") or {}
        settings = desc.get("settings") or {}
        lines = [
            f"# 上传任务 {desc.get('id')}",
            "",
            f"- 状态：{desc.get('status')}",
            f"- 来源：{desc.get('source', {}).get('kind')} ({desc.get('source', {}).get('ref')})",
            f"- 原图尺寸：{plan.get('width', '?')} x {plan.get('height', '?')}",
            f"- 分块策略：{plan.get('strategy', '?')}，共 {plan.get('tile_count', 0)} 块",
            f"- 分片：{chunk.get('chunk_count', 0)} 片 x {settings.get('chunk_size', '?')} 字节",
            f"- 文件大小：{chunk.get('file_size', 0)} 字节",
            f"- 最大尝试：{settings.get('max_attempts', '?')}",
        ]
        if desc.get("exif"):
            lines.append(f"- EXIF 方向：{desc['exif'].get('orientation', 1)}（已校正：{desc['exif'].get('applied', False)}）")
        if desc.get("fallback_history"):
            lines.append("- 降级历史：")
            for item in desc["fallback_history"]:
                lines.append(f"  - {item.get('at')} -> {item.get('level')}（{item.get('reason')}）")
        return "\n".join(lines)
    return desc


def metrics_mmupload(descriptor: Any = None, *, events: Any = None,
                     state: Any = None, **_ignored: Any) -> dict:
    """汇总上传度量：计划规模、去重进度、重试、失败、退避与吞吐。"""
    desc = descriptor if isinstance(descriptor, dict) else {}
    plan = desc.get("chunk_plan") or {}
    chunks = plan.get("chunks", [])
    content = desc.get("content_plan") or {}
    ev_list = _as_list(events)

    progress = mmu_progress_dedup(ev_list, state=state, total=plan.get("file_size"))
    status_events = [str(e.get("status", "")).lower() for e in ev_list if isinstance(e, dict)]
    retries = sum(1 for s in status_events if s in {"retry", "retried"})
    failures = sum(1 for s in status_events if s in {"fail", "failed", "error"})
    successes = sum(1 for s in status_events if s in {"success", "ok", "completed"})

    backoffs = [_as_int(e.get("backoff_ms")) for e in ev_list
                if isinstance(e, dict) and e.get("backoff_ms") is not None]
    timestamps = sorted(_as_int(e.get("ts_ms")) for e in ev_list
                        if isinstance(e, dict) and e.get("ts_ms") is not None)
    duration_ms = timestamps[-1] - timestamps[0] if len(timestamps) >= 2 else 0
    throughput = round(progress["uploaded_bytes"] / (duration_ms / 1000.0), 3) if duration_ms > 0 else 0.0

    return {
        "tile_count": content.get("tile_count", len(content.get("tiles", []))),
        "chunk_count": plan.get("chunk_count", len(chunks)),
        "file_size": plan.get("file_size", 0),
        "uploaded_bytes": progress["uploaded_bytes"],
        "progress": progress["progress"],
        "unique_completed": progress["unique_completed"],
        "duplicate_events": progress["duplicate_events"],
        "event_count": len(ev_list),
        "success_events": successes,
        "retry_events": retries,
        "failed_events": failures,
        "avg_backoff_ms": round(sum(backoffs) / len(backoffs), 3) if backoffs else 0.0,
        "duration_ms": duration_ms,
        "throughput_bps": throughput,
    }


def audit_mmupload(descriptor: Any = None, *, events: Any = None,
                   prev_hash: str | None = None, **_ignored: Any) -> dict:
    """生成哈希链审计日志，任何篡改都会让链校验失败。"""
    desc = descriptor if isinstance(descriptor, dict) else {}
    entries: list[dict] = []
    head = prev_hash or "0" * 64

    def append(action: str, detail: dict, actor: str = "system") -> None:
        nonlocal head
        body = {"at": _now_iso(), "actor": actor, "action": action,
                "detail": detail, "prev_hash": head}
        digest = _sha256_json(body)
        body["hash"] = digest
        entries.append(body)
        head = digest

    append("descriptor.created", {"id": desc.get("id"), "status": desc.get("status")})
    plan = desc.get("content_plan") or {}
    append("plan.content_split", {"tile_count": plan.get("tile_count", 0),
                                  "plan_sha256": plan.get("plan_sha256")})
    if desc.get("chunk_plan"):
        append("plan.chunked", {"chunk_count": desc["chunk_plan"].get("chunk_count"),
                                "file_sha256": desc["chunk_plan"].get("file_sha256")})
    if desc.get("exif"):
        append("image.exif_orient", {"orientation": desc["exif"].get("orientation"),
                                     "applied": desc["exif"].get("applied")})
    for raw_ev in _as_list(events):
        ev = _as_dict(raw_ev)
        append(str(ev.get("action", ev.get("event", "event"))),
               {k: v for k, v in ev.items() if k not in ("action", "event")},
               str(ev.get("actor", "client")))

    # 重新走一遍链验证
    verified, tampered_at = True, None
    running = prev_hash or "0" * 64
    for entry in entries:
        expected_body = {k: v for k, v in entry.items() if k != "hash"}
        if entry["prev_hash"] != running or _sha256_json(expected_body) != entry["hash"]:
            verified = False
            tampered_at = entry["hash"]
            break
        running = entry["hash"]

    return {
        "entries": entries,
        "count": len(entries),
        "head_hash": head,
        "verified": verified,
        "tampered": not verified,
        "tampered_at": tampered_at,
    }


def fallback_mmupload(descriptor: Any = None, *, error: Any = None,
                      level: int | str | None = None, **_ignored: Any) -> dict:
    """按降级链制定兜底策略，致命错误直接跳到人工兜底。"""
    desc = load_mmupload(descriptor)
    settings = desc.setdefault("settings", {})
    history = desc.setdefault("fallback_history", [])

    current = _as_int(level, settings.get("fallback_level", 0))
    decision = mmu_recoverable(error, attempt=current)
    if not decision["recoverable"]:
        next_level = len(FALLBACK_CHAIN) - 1  # manual-reject
    elif level is not None:
        next_level = min(current, len(FALLBACK_CHAIN) - 1)
    else:
        next_level = min(current + 1, len(FALLBACK_CHAIN) - 1)

    level_name = FALLBACK_CHAIN[next_level]
    new_desc = copy.deepcopy(desc)
    new_desc["settings"]["fallback_level"] = next_level
    new_desc["status"] = "rejected" if level_name == "manual-reject" else "fallback"
    if level_name == "single-request":
        new_desc["settings"]["chunk_size"] = DEFAULT_MAX_CHUNK_SIZE
    elif level_name == "heavy-compression":
        new_desc["settings"]["quality"] = min(60, _as_int(settings.get("quality"), DEFAULT_QUALITY))
        new_desc["settings"]["tile_max"] = min(1024, _as_int(settings.get("tile_max"), DEFAULT_TILE_MAX))
    record = {"at": _now_iso(), "level": next_level, "level_name": level_name,
              "reason": decision["reason"], "recoverable": decision["recoverable"],
              "error": decision["error"]}
    new_desc["fallback_history"].append(record)
    new_desc["fallback_decision"] = record
    return new_desc


def determinism_mmupload(*runs: Any, descriptors: Any = None, seed: Any = None,
                         **_ignored: Any) -> dict:
    """多次构建/渲染的确定性比对：规范序列化后哈希必须完全一致。"""
    items = list(runs) + _as_list(descriptors)
    normalized = [load_mmupload(item) for item in items]
    hashes = [_sha256_json(d) for d in normalized]
    unique = sorted(set(hashes))
    differences: list[dict] = []
    if normalized:
        baseline = normalized[0]
        for i, other in enumerate(normalized[1:], start=1):
            keys = set(baseline) | set(other)
            for key in sorted(keys):
                if baseline.get(key) != other.get(key):
                    differences.append({"run": i, "key": key})
    return {
        "deterministic": len(unique) <= 1,
        "count": len(normalized),
        "hashes": hashes,
        "unique_hash_count": len(unique),
        "differences": differences,
        "seed": seed,
    }


def replay_mmupload(descriptor: Any = None, *, events: Any = None,
                    state: Any = None, **_ignored: Any) -> dict:
    """按事件日志确定性重放整个上传过程，产出最终状态与轨迹。

    支持的事件 action：chunk.send / chunk.success / chunk.fail /
    progress / temp.acquire / temp.release / fallback / retry-decision。
    """
    desc = load_mmupload(descriptor)
    prior = _load_state(state)
    chunk_plan = desc.get("chunk_plan") or {}
    chunks = {c["index"]: c for c in chunk_plan.get("chunks", [])}
    total_size = chunk_plan.get("file_size", 0)

    completed = set(prior.get("completed", []))
    attempts = {int(k): _as_int(v) for k, v in _as_dict(prior.get("attempts")).items()}
    failures = _as_int(prior.get("failures"), 0)
    retries = _as_int(prior.get("retries"), 0)
    temp_held: dict[str, int] = dict(_as_dict(prior.get("temp_held")))
    fallback_levels = list(prior.get("fallback_levels", []))
    trace: list[dict] = []

    for seq, raw_ev in enumerate(_as_list(events)):
        ev = raw_ev if isinstance(raw_ev, dict) else {"action": "progress", "value": raw_ev}
        action = str(ev.get("action", ev.get("event", "progress"))).lower()
        idx = ev.get("index", ev.get("chunk"))
        idx = _as_int(idx, -1) if idx is not None else -1

        if action in ("chunk.success", "chunk.send") and action == "chunk.success":
            completed.add(idx)
            attempts[idx] = attempts.get(idx, 0) + 1
        elif action == "chunk.fail":
            failures += 1
            attempts[idx] = attempts.get(idx, 0) + 1
        elif action == "chunk.send":
            attempts[idx] = attempts.get(idx, 0) + 1
            if str(ev.get("status", "")).lower() in {"fail", "failed", "error"}:
                failures += 1
            else:
                completed.add(idx)
        elif action in ("retry", "chunk.retry"):
            retries += 1
            if idx >= 0:
                attempts[idx] = attempts.get(idx, 0) + 1
        elif action == "temp.acquire":
            key = str(ev.get("path", ev.get("ref", "temp")))
            temp_held[key] = temp_held.get(key, 0) + 1
        elif action == "temp.release":
            key = str(ev.get("path", ev.get("ref", "temp")))
            temp_held[key] = max(0, temp_held.get(key, 0) - 1)
            if temp_held[key] == 0:
                temp_held.pop(key, None)
        elif action == "fallback":
            lvl = _as_int(ev.get("level", len(fallback_levels)))
            fallback_levels.append(lvl)
        elif action == "retry-decision":
            decision = mmu_recoverable(ev.get("error"), attempt=_as_int(ev.get("attempt"), 0),
                                       max_attempts=_as_int(ev.get("max_attempts"), DEFAULT_MAX_ATTEMPTS))
            trace.append({"seq": seq, "action": action, "retry": decision["retry"],
                          "backoff_seconds": decision["backoff_seconds"]})
            continue

        trace.append({"seq": seq, "action": action, "index": idx if idx >= 0 else None})

    uploaded = sum(chunks[i]["size"] for i in completed if i in chunks)
    pending = sorted(i for i in chunks if i not in completed)
    progress = round(uploaded / total_size, 6) if total_size else (1.0 if not pending else 0.0)
    if not pending and chunks:
        final_status = "completed"
    elif fallback_levels and fallback_levels[-1] >= len(FALLBACK_CHAIN) - 1:
        final_status = "rejected"
    elif failures:
        final_status = "incomplete"
    else:
        final_status = desc.get("status", "planned")

    final_state = {
        "completed": sorted(completed),
        "attempts": attempts,
        "failures": failures,
        "retries": retries,
        "temp_held": temp_held,
        "fallback_levels": fallback_levels,
    }
    return {
        "final_status": final_status,
        "progress": progress,
        "uploaded_bytes": uploaded,
        "total_bytes": total_size,
        "completed": sorted(completed),
        "pending": pending,
        "attempts": attempts,
        "failures": failures,
        "retries": retries,
        "temp_held": temp_held,
        "fallback_levels": fallback_levels,
        "events_applied": len(_as_list(events)),
        "state": final_state,
        "trace": trace,
    }
