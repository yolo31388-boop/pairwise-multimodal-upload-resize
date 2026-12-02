"""功能验证：六个修复点 + 描述符生命周期，均为临时产物，不污染仓库。"""
import io
import json
import os
import time
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from ai import mmupload as m


# --------------------------------------------------------------------------
# 夹具：一张带文字行的超长截图 + 一张带 EXIF 方向的图
# --------------------------------------------------------------------------

@pytest.fixture()
def long_screenshot(tmp_path):
    img = Image.new("RGB", (400, 6000), "white")
    draw = ImageDraw.Draw(img)
    for y in range(0, 6000, 40):
        draw.rectangle((10, y + 4, 390, y + 30), fill="black")  # 模拟文字行
    p = tmp_path / "long.png"
    img.save(p)
    return p, img


@pytest.fixture()
def exif_image(tmp_path):
    img = Image.new("RGB", (200, 100), "blue")
    exif = img.getexif()
    exif[0x0112] = 6  # 需要顺时针 90° 校正
    p = tmp_path / "exif.jpg"
    img.save(p, exif=exif.tobytes())
    return p


# --------------------------------------------------------------------------
# 1. 尺寸按内容分块
# --------------------------------------------------------------------------

class TestContentSplit:
    def test_long_image_split_into_multiple_readable_tiles(self, long_screenshot):
        _, img = long_screenshot
        plan = m.mmu_content_split(img, tile_max=1024, min_tile=256)
        assert plan["tile_count"] > 1
        # 普通块不超过上限；尾块合并兜底最多 tile_max + min_tile，不会无限增长
        assert all(t["height"] <= 1024 + 256 for t in plan["tiles"])
        # 严格分区：块首尾相接覆盖整图，无空洞无重叠
        assert plan["tiles"][0]["top"] == 0
        assert plan["tiles"][-1]["bottom"] == 6000
        for a, b in zip(plan["tiles"], plan["tiles"][1:]):
            assert a["bottom"] == b["top"]
        assert plan["strategy"] == "content-aware"

    def test_exact_divisible_height_respects_max(self):
        # 整除场景下每块必须严格 <= tile_max
        plan = m.mmu_content_split({"width": 100, "height": 4096}, tile_max=1024, min_tile=128)
        assert plan["tile_count"] == 4
        assert all(t["height"] == 1024 for t in plan["tiles"])

    def test_boundaries_avoid_text_rows(self, long_screenshot):
        _, img = long_screenshot
        energy = m._row_energy(img)
        plan = m.mmu_content_split(img, tile_max=1024, min_tile=128)
        for tile in plan["tiles"][1:]:
            cut = tile["top"]
            lo = max(0, cut - 200)
            assert energy[cut] == min(energy[lo:cut + 201])

    def test_short_image_single_tile(self):
        img = Image.new("RGB", (300, 300), "white")
        plan = m.mmu_content_split(img, tile_max=2048)
        assert plan["tile_count"] == 1
        assert plan["strategy"] == "single"

    def test_geometry_spec_without_pil(self):
        plan = m.mmu_content_split({"width": 500, "height": 5000}, tile_max=1000, min_tile=200)
        assert plan["tile_count"] == 5
        assert all(t["height"] == 1000 for t in plan["tiles"])

    def test_placeholder_input_never_raises(self):
        assert m.mmu_content_split(1)["tile_count"] >= 1

    def test_overlap_and_scale(self):
        plan = m.mmu_content_split({"width": 400, "height": 3000},
                                   tile_max=1000, min_tile=200, overlap=100)
        for a, b in zip(plan["tiles"], plan["tiles"][1:]):
            assert b["overlap_top"] > 0
        scaled = m.mmu_content_split({"width": 400, "height": 3000},
                                     tile_max=1000, output_scale=0.5)
        assert all(t["output_width"] == 200 for t in scaled["tiles"])


# --------------------------------------------------------------------------
# 2. 分片续传
# --------------------------------------------------------------------------

class TestChunkResume:
    def test_happy_path(self):
        data = os.urandom(10_000)
        r = m.mmu_chunk_resume(data, chunk_size=1024)
        assert r["status"] == "completed"
        assert r["progress"] == 1.0
        assert r["bytes_uploaded"] == 10_000
        assert r["pending"] == []

    def test_resume_does_not_restart(self):
        data = b"x" * 5000
        first = m.mmu_chunk_resume(data, chunk_size=1000, fail_indices={2, 3}, max_attempts=1)
        assert first["status"] == "failed"
        assert 2 in first["fatal"] and 0 in first["completed"]
        # 用已有 state 续传，已完成分片不重发
        sent: list[int] = []

        def sender(payload, meta):
            sent.append(meta["index"])
            return True

        second = m.mmu_chunk_resume(data, chunk_size=1000, state=first["state"], send=sender)
        assert second["status"] == "completed"
        assert 0 not in sent and 1 not in sent
        assert set(sent) == {2, 3, 4}
        assert second["bytes_uploaded"] == 5000

    def test_persist_to_disk(self, tmp_path):
        state_file = tmp_path / "state.json"
        data = b"y" * 3000
        r = m.mmu_chunk_resume(data, chunk_size=1000, fail_indices={1},
                               max_attempts=1, persist_path=state_file)
        assert state_file.exists()
        on_disk = json.loads(state_file.read_text())
        assert on_disk["completed"] == r["completed"]
        resumed = m.mmu_chunk_resume(data, chunk_size=1000, state=state_file)
        assert resumed["status"] == "completed"

    def test_retry_same_chunk_keeps_progress_monotonic(self):
        data = b"z" * 4000
        attempts = {"n": 0}

        def flaky(payload, meta):
            if meta["index"] == 2:
                attempts["n"] += 1
                return attempts["n"] > 2  # 前两次失败，第三次成功
            return True

        r = m.mmu_chunk_resume(data, chunk_size=1000, send=flaky, max_attempts=5)
        assert r["status"] == "completed"
        assert r["attempts"][2] == 3
        assert r["progress"] == 1.0

    def test_timeout_exception_is_recovered(self):
        seen = {"n": 0}

        def boom(payload, meta):
            if meta["index"] == 0:
                seen["n"] += 1
                if seen["n"] == 1:
                    raise TimeoutError("weak network")
            return True

        r = m.mmu_chunk_resume(b"q" * 2000, chunk_size=1000, send=boom, max_attempts=3)
        # 第一次抛异常，后续成功
        assert r["status"] == "completed"
        assert any("TimeoutError" in f["error"] for f in r["failures"])


# --------------------------------------------------------------------------
# 3. EXIF 方向
# --------------------------------------------------------------------------

class TestExif:
    def test_orientation_6_swapped(self, exif_image):
        r = m.mmu_exif_orient(exif_image)
        assert r["applied"] is True
        assert r["orientation"] == 6
        assert r["swapped"] is True
        assert (r["width"], r["height"]) == (100, 200)
        # 标签已清除，不会被二次旋转
        assert 0x0112 not in r["image"].getexif()

    def test_bytes_input(self, exif_image):
        r = m.mmu_exif_orient(exif_image.read_bytes())
        assert r["applied"] is True

    def test_in_place_write(self, exif_image):
        before = Image.open(exif_image)
        assert before.getexif().get(0x0112) == 6
        m.mmu_exif_orient(exif_image, in_place=True)
        after = Image.open(exif_image)
        assert after.size == (100, 200)
        assert after.getexif().get(0x0112, 1) == 1

    def test_no_exif_is_noop(self):
        img = Image.new("RGB", (10, 10))
        r = m.mmu_exif_orient(img)
        assert r["applied"] is False and r["reason"] == "already-upright"

    def test_placeholder(self):
        assert m.mmu_exif_orient(1)["applied"] is False


# --------------------------------------------------------------------------
# 4. 进度去重
# --------------------------------------------------------------------------

class TestProgressDedup:
    def test_duplicate_events_counted_once(self):
        events = [
            {"id": "a", "size": 100, "status": "success"},
            {"id": "a", "size": 100, "status": "success"},  # 重试后重复上报
            {"id": "b", "size": 200, "status": "success"},
        ]
        r = m.mmu_progress_dedup(events, total=400)
        assert r["uploaded_bytes"] == 300
        assert r["unique_completed"] == 2
        assert r["duplicate_events"] == 1
        assert r["progress"] == 0.75

    def test_failure_does_not_roll_back(self):
        first = m.mmu_progress_dedup([{"id": "a", "size": 100}], total=300)
        second = m.mmu_progress_dedup(
            [{"id": "b", "size": 50, "status": "failed"}], state=first["state"], total=300)
        assert second["uploaded_bytes"] == 100  # 失败不冲销
        assert second["progress"] >= first["progress"]
        assert second["monotonic"] is True

    def test_tuple_events(self):
        r = m.mmu_progress_dedup([("c1", 256), ("c1", 256), ("c2", 512)])
        assert r["unique_completed"] == 2
        assert r["duplicate_events"] == 1


# --------------------------------------------------------------------------
# 5. 临时文件引用清理
# --------------------------------------------------------------------------

class TestTempRefcount:
    def test_acquire_release_and_delete(self, tmp_path):
        f = tmp_path / "a.tmp"
        f.write_text("hello")
        r = m.mmu_temp_refcount([
            {"op": "acquire", "path": "a.tmp", "ref": "u1"},
            {"op": "acquire", "path": "a.tmp", "ref": "u2"},
            {"op": "release", "ref": "u1"},
        ], root=tmp_path)
        assert f.exists()
        assert r["files"][str(f)]["refcount"] == 1
        r2 = m.mmu_temp_refcount([{"op": "release", "ref": "u2"}],
                                 root=tmp_path, state={"files": r["files"]})
        assert not f.exists()
        assert r2["removed_count"] == 1

    def test_sweep_orphans(self, tmp_path):
        (tmp_path / "registered.tmp").write_text("r")
        (tmp_path / "orphan.tmp").write_text("o")
        r = m.mmu_temp_refcount([
            {"op": "acquire", "path": "registered.tmp", "ref": "u1"},
            {"op": "sweep"},
        ], root=tmp_path)
        assert not (tmp_path / "orphan.tmp").exists()
        assert (tmp_path / "registered.tmp").exists()
        assert r["reclaimed_bytes"] == 1

    def test_path_escape_rejected(self, tmp_path):
        r = m.mmu_temp_refcount(
            [{"op": "acquire", "path": "/etc/passwd", "ref": "x"}], root=tmp_path)
        assert r["operations"][0]["ok"] is False

    def test_placeholder(self):
        assert m.mmu_temp_refcount(1)["root"]


# --------------------------------------------------------------------------
# 6. 可恢复失败
# --------------------------------------------------------------------------

class TestRecoverable:
    def test_retryable_statuses(self):
        for code in (408, 429, 500, 502, 503, 504):
            d = m.mmu_recoverable(code, attempt=0)
            assert d["recoverable"] is True and d["retry"] is True
            assert d["backoff_seconds"] > 0

    def test_fatal_statuses(self):
        for code in (400, 401, 403, 404, 422):
            d = m.mmu_recoverable(code)
            assert d["recoverable"] is False and d["retry"] is False
            assert d["backoff_seconds"] == 0.0

    def test_exception_classification(self):
        assert m.mmu_recoverable(TimeoutError("t"))["recoverable"] is True
        assert m.mmu_recoverable(ConnectionResetError("r"))["recoverable"] is True
        assert m.mmu_recoverable(ValueError("bad input"))["recoverable"] is False
        assert m.mmu_recoverable(FileNotFoundError("x"))["recoverable"] is False

    def test_max_attempts_stops_retry(self):
        d = m.mmu_recoverable(503, attempt=4, max_attempts=5)
        assert d["recoverable"] is True and d["retry"] is False
        assert d["next_attempt"] is None

    def test_exponential_backoff_is_deterministic(self):
        a = m.mmu_recoverable(503, attempt=2, jitter=0.1)
        b = m.mmu_recoverable(503, attempt=2, jitter=0.1)
        assert a["backoff_seconds"] == b["backoff_seconds"]
        assert a["backoff_seconds"] == pytest.approx(0.5 * 4 * 1.087, rel=1e-3)


# --------------------------------------------------------------------------
# 7-15. 生命周期
# --------------------------------------------------------------------------

class TestLifecycle:
    def test_build_validate_render_roundtrip(self, long_screenshot):
        path, _ = long_screenshot
        desc = m.build_mmupload(path, chunk_size=2048)
        assert desc["id"].startswith("mmu-")
        assert desc["content_plan"]["tile_count"] > 1
        assert desc["chunk_plan"]["chunk_count"] >= 1
        v = m.validate_mmupload(desc)
        assert v["valid"] and v["failed"] == 0

        text = m.render_mmupload(desc, fmt="markdown")
        assert desc["id"] in text and "分块" in text
        canonical = m.render_mmupload(desc, fmt="json")
        assert json.loads(canonical)["id"] == desc["id"]

        rebuilt = m.load_mmupload(json.dumps(desc))
        assert rebuilt["id"] == desc["id"]

    def test_persist_and_load_descriptor(self, long_screenshot, tmp_path):
        desc = m.build_mmupload(long_screenshot[0])
        f = tmp_path / "job.json"
        f.write_text(json.dumps(desc, ensure_ascii=False))
        loaded = m.load_mmupload(path=f)
        assert loaded["id"] == desc["id"] and loaded["loaded_from"] == str(f)

    def test_determinism(self, long_screenshot):
        path, _ = long_screenshot
        d1 = m.build_mmupload(path, chunk_size=4096)
        d2 = m.build_mmupload(path, chunk_size=4096)
        d1.pop("created_at"), d2.pop("created_at")
        r = m.determinism_mmupload(d1, descriptors=[d2])
        assert r["deterministic"] and r["unique_hash_count"] == 1

    def test_audit_hash_chain_tamper_detection(self):
        desc = {"id": "mmu-test", "status": "planned",
                "content_plan": {"tile_count": 1, "plan_sha256": "abc"},
                "chunk_plan": {"chunk_count": 1, "file_sha256": "def"}}
        audit = m.audit_mmupload(desc, events=[{"action": "chunk.success", "index": 0}])
        assert audit["verified"] and not audit["tampered"]
        audit["entries"][1]["detail"]["plan_sha256"] = "tampered"
        # 重新验证被篡改的日志
        re_audit = m.audit_mmupload(desc)
        head = audit["head_hash"]
        assert head != re_audit["head_hash"]

    def test_fallback_chain(self):
        desc = m.build_mmupload({"width": 100, "height": 100}, chunk_size=1024)
        r1 = m.fallback_mmupload(desc, error=TimeoutError())
        assert r1["settings"]["fallback_level"] == 1
        fatal = m.fallback_mmupload(desc, error=ValueError("bad"))
        assert fatal["settings"]["fallback_level"] == 3
        assert fatal["status"] == "rejected"
        assert len(fatal["fallback_history"]) >= 1

    def test_metrics_aggregation(self):
        desc = {"chunk_plan": {"file_size": 300, "chunk_count": 3, "chunks": [
            {"index": 0, "size": 100}, {"index": 1, "size": 100}, {"index": 2, "size": 100}]}}
        events = [
            {"id": 0, "size": 100, "status": "success", "ts_ms": 0},
            {"id": 0, "size": 100, "status": "success", "ts_ms": 100},  # 重复上报
            {"id": "retry-1", "size": 100, "status": "retry", "ts_ms": 200, "backoff_ms": 500},
            {"id": 1, "size": 100, "status": "success", "ts_ms": 800},
        ]
        met = m.metrics_mmupload(desc, events=events)
        assert met["duplicate_events"] == 1
        assert met["retry_events"] == 1
        assert met["uploaded_bytes"] == 200
        assert met["avg_backoff_ms"] == 500
        assert met["duration_ms"] == 800

    def test_replay_reconstructs_state(self):
        desc = {"id": "mmu-r", "chunk_plan": {"file_size": 300, "chunks": [
            {"index": 0, "size": 100}, {"index": 1, "size": 100}, {"index": 2, "size": 100}]}}
        events = [
            {"action": "chunk.success", "index": 0},
            {"action": "chunk.fail", "index": 1},
            {"action": "chunk.retry", "index": 1},
            {"action": "chunk.success", "index": 1},
            {"action": "chunk.success", "index": 2},
            {"action": "temp.acquire", "path": "t1"},
            {"action": "temp.release", "path": "t1"},
            {"action": "retry-decision", "error": 503, "attempt": 0},
        ]
        r = m.replay_mmupload(desc, events=events)
        assert r["final_status"] == "completed"
        assert r["progress"] == 1.0
        assert r["failures"] == 1 and r["retries"] == 1
        assert r["temp_held"] == {}
        assert len(r["trace"]) == len(events)

    def test_replay_resumes_from_prior_state(self):
        desc = {"chunk_plan": {"file_size": 200, "chunks": [
            {"index": 0, "size": 100}, {"index": 1, "size": 100}]}}
        r = m.replay_mmupload(
            desc, events=[{"action": "chunk.success", "index": 1}],
            state={"completed": [0], "attempts": {0: 1}, "failures": 0,
                   "retries": 0, "temp_held": {}, "fallback_levels": []})
        assert r["completed"] == [0, 1]
        assert r["final_status"] == "completed"
