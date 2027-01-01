#!/usr/bin/env python3
"""End-to-end IPC smoke test for the standalone MonelWebCore daemon."""

import json
import math
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time

PROTOCOL_VERSION = 5


class MsgPackError(Exception):
    pass


def pack_msgpack(obj):
    if obj is None:
        return b"\xc0"
    if isinstance(obj, bool):
        return b"\xc3" if obj else b"\xc2"
    if isinstance(obj, int):
        if obj >= 0:
            if obj <= 0x7F:
                return bytes([obj])
            if obj <= 0xFF:
                return b"\xcc" + struct.pack(">B", obj)
            if obj <= 0xFFFF:
                return b"\xcd" + struct.pack(">H", obj)
            if obj <= 0xFFFFFFFF:
                return b"\xce" + struct.pack(">I", obj)
            return b"\xcf" + struct.pack(">Q", obj)
        if obj >= -32:
            return struct.pack(">b", obj)
        if obj >= -128:
            return b"\xd0" + struct.pack(">b", obj)
        if obj >= -32768:
            return b"\xd1" + struct.pack(">h", obj)
        if obj >= -2147483648:
            return b"\xd2" + struct.pack(">i", obj)
        return b"\xd3" + struct.pack(">q", obj)
    if isinstance(obj, float):
        return b"\xcb" + struct.pack(">d", obj)
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        n = len(raw)
        if n <= 31:
            hdr = bytes([0xA0 | n])
        elif n <= 0xFF:
            hdr = b"\xd9" + struct.pack(">B", n)
        elif n <= 0xFFFF:
            hdr = b"\xda" + struct.pack(">H", n)
        else:
            hdr = b"\xdb" + struct.pack(">I", n)
        return hdr + raw
    if isinstance(obj, (bytes, bytearray)):
        raw = bytes(obj)
        n = len(raw)
        if n <= 0xFF:
            hdr = b"\xc4" + struct.pack(">B", n)
        elif n <= 0xFFFF:
            hdr = b"\xc5" + struct.pack(">H", n)
        else:
            hdr = b"\xc6" + struct.pack(">I", n)
        return hdr + raw
    if isinstance(obj, (list, tuple)):
        n = len(obj)
        if n <= 15:
            hdr = bytes([0x90 | n])
        elif n <= 0xFFFF:
            hdr = b"\xdc" + struct.pack(">H", n)
        else:
            hdr = b"\xdd" + struct.pack(">I", n)
        return hdr + b"".join(pack_msgpack(x) for x in obj)
    if isinstance(obj, dict):
        n = len(obj)
        if n <= 15:
            hdr = bytes([0x80 | n])
        elif n <= 0xFFFF:
            hdr = b"\xde" + struct.pack(">H", n)
        else:
            hdr = b"\xdf" + struct.pack(">I", n)
        parts = [hdr]
        for k, v in obj.items():
            parts.append(pack_msgpack(k))
            parts.append(pack_msgpack(v))
        return b"".join(parts)
    raise TypeError(f"Unsupported type: {type(obj)}")


def unpack_msgpack(buf):
    view = memoryview(buf)
    pos = 0

    def read(n):
        nonlocal pos
        if pos + n > len(view):
            raise MsgPackError("unexpected EOF")
        chunk = view[pos : pos + n]
        pos += n
        return chunk

    def decode():
        b = read(1)[0]
        if b <= 0x7F:
            return b
        if b >= 0xE0:
            return struct.unpack(">b", bytes([b]))[0]
        if (b & 0xF0) == 0x80:
            count = b & 0x0F
            return {decode(): decode() for _ in range(count)}
        if (b & 0xF0) == 0x90:
            count = b & 0x0F
            return [decode() for _ in range(count)]
        if (b & 0xE0) == 0xA0:
            n = b & 0x1F
            return bytes(read(n)).decode("utf-8")
        if b == 0xC0:
            return None
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b == 0xC4:
            n = read(1)[0]
            return bytes(read(n))
        if b == 0xC5:
            n = struct.unpack(">H", read(2))[0]
            return bytes(read(n))
        if b == 0xC6:
            n = struct.unpack(">I", read(4))[0]
            return bytes(read(n))
        if b == 0xCA:
            return struct.unpack(">f", read(4))[0]
        if b == 0xCB:
            return struct.unpack(">d", read(8))[0]
        if b == 0xCC:
            return read(1)[0]
        if b == 0xCD:
            return struct.unpack(">H", read(2))[0]
        if b == 0xCE:
            return struct.unpack(">I", read(4))[0]
        if b == 0xCF:
            return struct.unpack(">Q", read(8))[0]
        if b == 0xD0:
            return struct.unpack(">b", read(1))[0]
        if b == 0xD1:
            return struct.unpack(">h", read(2))[0]
        if b == 0xD2:
            return struct.unpack(">i", read(4))[0]
        if b == 0xD3:
            return struct.unpack(">q", read(8))[0]
        if b == 0xD9:
            n = read(1)[0]
            return bytes(read(n)).decode("utf-8")
        if b == 0xDA:
            n = struct.unpack(">H", read(2))[0]
            return bytes(read(n)).decode("utf-8")
        if b == 0xDB:
            n = struct.unpack(">I", read(4))[0]
            return bytes(read(n)).decode("utf-8")
        if b == 0xDC:
            n = struct.unpack(">H", read(2))[0]
            return [decode() for _ in range(n)]
        if b == 0xDD:
            n = struct.unpack(">I", read(4))[0]
            return [decode() for _ in range(n)]
        if b == 0xDE:
            n = struct.unpack(">H", read(2))[0]
            return {decode(): decode() for _ in range(n)}
        if b == 0xDF:
            n = struct.unpack(">I", read(4))[0]
            return {decode(): decode() for _ in range(n)}
        raise MsgPackError(f"unsupported tag 0x{b:02x}")

    val = decode()
    if pos != len(view):
        raise MsgPackError(f"trailing bytes: {len(view) - pos}")
    return val


class DaemonClient:
    def __init__(self, binary_path):
        # A pipe can fill before a failed daemon closes stdout. Keep its
        # diagnostics available even if it exits before the first reply.
        self._stderr = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            [binary_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
        )
        self.seq = 1
        self.events = []
        self._write_lock = threading.Lock()
        self._frames = queue.Queue()
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

    def _read_stream_exact(self, stream, n):
        out = bytearray()
        while len(out) < n:
            chunk = stream.read(n - len(out))
            if not chunk:
                raise EOFError("MonelWebCore closed stdout unexpectedly")
            out.extend(chunk)
        return bytes(out)

    def _reader_loop(self):
        try:
            while True:
                hdr = self._read_stream_exact(self.proc.stdout, 4)
                length = struct.unpack("<I", hdr)[0]
                if not (0 < length <= 8 * 1024 * 1024):
                    raise ValueError(f"invalid frame length {length}")
                body = self._read_stream_exact(self.proc.stdout, length)
                self._frames.put((body, None))
        except Exception as exc:
            self._frames.put((None, exc))

    def send(self, payload):
        # Sequence allocation, packing and the write must stay atomic: the
        # vsync pacer thread sends concurrently and envelope seqs must stay
        # strictly monotonic.
        with self._write_lock:
            env = {"version": PROTOCOL_VERSION, "seq": self.seq, "payload": payload}
            self.seq += 1
            body = pack_msgpack(env)
            frame = struct.pack("<I", len(body)) + body
            self.proc.stdin.write(frame)
            self.proc.stdin.flush()

    def start_vsync_pacer(self, page_id, fps=60):
        """Send explicit VsyncTick at `fps` until stopped. Raw IPC clients must
        drive the presentation clock: paints, the discrete-wheel ease and rAF
        only advance on host ticks now that the engine owns no internal timer."""
        stop = threading.Event()

        def loop():
            period = 1.0 / fps
            while not stop.wait(period):
                try:
                    self.send({"type": "VsyncTick", "page_id": page_id, "nominal_fps": fps})
                except (BrokenPipeError, OSError, ValueError):
                    return

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        return stop, thread

    def recv(self, timeout=10.0):
        try:
            body, err = self._frames.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError("Timed out reading IPC frame from MonelWebCore") from exc
        if err is not None:
            raise err
        env = unpack_msgpack(body)
        assert env["version"] == PROTOCOL_VERSION, f"bad version {env}"
        self.events.append(env["payload"])
        return env["payload"]

    def wait_for(self, predicate, timeout=10.0):
        return self.wait_for_all(predicate, timeout=timeout)[0]

    def wait_for_all(self, *predicates, timeout=10.0):
        """Collect independent replies in any order, starting at the next IPC frame."""
        deadline = time.monotonic() + timeout
        pending = dict(enumerate(predicates))
        replies = [None] * len(predicates)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Missing replies {list(pending)} after {timeout}s")
            message = self.recv(timeout=remaining)
            for index, predicate in tuple(pending.items()):
                if predicate(message):
                    replies[index] = message
                    del pending[index]
        return replies

    def close(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        rc = self.proc.wait(timeout=10.0)
        self._stderr.seek(0)
        stderr_data = self._stderr.read()
        self._stderr.close()
        return rc, stderr_data.decode("utf-8", errors="replace")


PACKED_OP_NAMES = {
    0: "Save",
    1: "Restore",
    2: "ConcatTransform",
    3: "ClipRect",
    4: "ClipRoundedRect",
    5: "ClipPath",
    6: "SetFillColor",
    7: "SetStrokeColor",
    8: "SetStrokeStyle",
    9: "SetAlpha",
    10: "SetCompositeMode",
    11: "SetDropShadow",
    12: "ClearDropShadow",
    13: "BeginTransparencyLayer",
    14: "EndTransparencyLayer",
    15: "FillRect",
    16: "FillRoundedRect",
    17: "FillPath",
    18: "StrokePath",
    19: "DrawGlyphs",
    20: "DrawImage",
    21: "DrawVideoPlane",
    22: "FillLinearGradient",
    23: "FillRadialGradient",
    24: "StrokeCircularArc",
    25: "FillCircularPie",
}


def decode_packed_op_types(data, circles=None, images=None, strokes=None):
    pos = 0
    n = len(data)

    def skip(count):
        nonlocal pos
        if pos + count > n:
            raise ValueError(f"truncated packed_ops at offset {pos}, need {count}, len={n}")
        pos += count

    def read_u8():
        nonlocal pos
        if pos + 1 > n:
            raise ValueError("truncated u8 in packed_ops")
        v = data[pos]
        pos += 1
        return v

    def read_u32():
        nonlocal pos
        if pos + 4 > n:
            raise ValueError("truncated u32 in packed_ops")
        v = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        return v

    def read_path(points=None):
        count = read_u32()
        coordinates = (1, 1, 2, 3, 0)  # Move, line, quadratic, cubic, close.
        for _ in range(count):
            tag = read_u8()
            if tag >= len(coordinates):
                raise ValueError(f"unknown path tag {tag}")
            start = pos
            skip(16 * coordinates[tag])
            if points is not None:
                points.extend(struct.iter_unpack("<dd", data[start:pos]))
        return count

    # Keep each saved scope's transforms so tests can inspect stroke
    # geometry in canvas coordinates, including cached text display lists.
    transforms = []
    saved = []
    op_count = read_u32()
    types = []
    for _ in range(op_count):
        tag = read_u8()
        if tag not in PACKED_OP_NAMES:
            raise ValueError(f"unknown packed op tag {tag}")
        types.append(PACKED_OP_NAMES[tag])
        if tag == 0:
            saved.append(len(transforms))
        elif tag == 1:
            del transforms[saved.pop():]
        elif tag == 2:
            transforms.append(struct.unpack_from("<6d", data, pos))
            skip(48)
        elif tag in (3, 15):
            skip(32)
        elif tag in (4, 16):
            skip(64)
        elif tag in (5, 17):
            read_u8()
            read_path()
        elif tag in (6, 7):
            skip(17)
        elif tag == 8:
            skip(14)
            dash_count = read_u32()
            skip(dash_count * 4)
        elif tag == 9:
            skip(4)
        elif tag == 10:
            skip(2)
        elif tag == 11:
            skip(24 + 17 + 4)
        elif tag == 13:
            skip(6)
            has_blur = read_u8()
            if has_blur == 1:
                skip(4)
            elif has_blur != 0:
                raise ValueError(f"bad has_blur {has_blur}")
        elif tag == 18:
            points = [] if strokes is not None else None
            count = read_path(points)
            if strokes is not None:
                for a, b, c, d, e, f in reversed(transforms):
                    points = [(a*x + c*y + e, b*x + d*y + f) for x, y in points]
                strokes.append((count, points))
        elif tag == 19:
            skip(8 + 12)
            gn = read_u32()
            skip(gn * 12)
            vn = read_u32()
            skip(vn * 8)
        elif tag == 20:
            if images is not None:
                images.append(struct.unpack_from("<Q32x4d", data, pos))
            skip(8 + 32 + 32 + 1 + 4)
        elif tag == 21:
            skip(8 + 4 + 4 + 1 + 32 + 32 + 4)
        elif tag == 22:
            skip(32 + 32 + 1)
            sn = read_u32()
            skip(sn * 21)
        elif tag in (24, 25):
            if circles is not None:
                circles.append(struct.unpack_from("<5d", data, pos))
            skip(5 * 8)
        elif tag == 23:
            skip(32 + 16 + 4 + 16 + 4 + 4 + 1)
            sn = read_u32()
            skip(sn * 21)
    if pos != n:
        raise ValueError(f"trailing bytes in packed_ops: pos={pos}, len={n}")
    return types


def check_layer_pictures(client, page_id):
    fixture = Path(__file__).parent / "fixtures" / "layer-pictures.html"

    def updates(frame):
        if frame["type"] == "CommitLayerTree" and frame["page_id"] == page_id:
            for mutation in frame["mutations"]:
                if mutation["type"] == "UpdateContent":
                    yield mutation["layer_id"], mutation["content"]

    def text_pictures(frame):
        pictures = {}
        for layer_id, content in updates(frame):
            if content["type"] == "PicturePacked":
                data = content["packed_ops"]
                ops = decode_packed_op_types(data)
                assert len(ops) == content["op_count"]
                if "DrawGlyphs" in ops:
                    pictures[layer_id] = data
        return pictures

    def evaluate(request_id, script):
        client.send({"type": "EvalJs", "page_id": page_id, "request_id": request_id, "script": script})

    # A small picture precedes a text layer that outgrows the initial buffer.
    # The page may also send an empty startup frame before either is painted.
    client.send({"type": "LoadHtml", "page_id": page_id, "html": fixture.read_text(encoding="ascii"), "base_url": "https://example.test/"})
    first = text_pictures(client.wait_for(lambda m: len(text_pictures(m)) == 2))
    small, large = sorted(first, key=lambda layer_id: len(first[layer_id]))
    assert len(first[small]) < 8192 < len(first[large])

    evaluate(108, "document.getElementById('first').textContent = 'Changed'; second.style.backgroundColor = 'green'")
    changed = text_pictures(client.wait_for(lambda m: text_pictures(m).keys() == first.keys()))
    assert all(changed[layer] != first[layer] for layer in first)
    evaluate(109, "second.replaceChildren(); second.style.backgroundColor = 'transparent'")
    client.wait_for(lambda m: any(layer == large and content["type"] == "None" for layer, content in updates(m)))
    evaluate(110, "second.textContent = 'Recreated'; second.style.backgroundColor = 'red'")
    restored = text_pictures(client.wait_for(lambda m: large in text_pictures(m)))
    assert len(restored[large]) < len(first[large])


def frame_op_types(msg):
    if msg["type"] == "CommitFrame":
        return [op["type"] for op in msg["ops"]]
    if msg["type"] == "CommitFramePacked":
        return decode_packed_op_types(msg["packed_ops"])
    if msg["type"] == "CommitLayerTree":
        ops = []
        for mut in msg.get("mutations", []):
            if mut.get("type") != "UpdateContent":
                continue
            content = mut.get("content") or {}
            if content.get("type") == "PicturePacked":
                ops.extend(decode_packed_op_types(content["packed_ops"]))
        return ops
    return []


def is_commit_frame(msg):
    return msg["type"] in ("CommitFrame", "CommitFramePacked", "CommitLayerTree")


def check_webgpu(client, page_id):
    fixture = Path(__file__).parent / "fixtures" / "webgpu-commands.html"
    start = len(client.events)
    client.send({"type": "LoadHtml", "page_id": page_id, "html": fixture.read_text(encoding="ascii"), "base_url": "https://example.test/"})
    event = client.wait_for(lambda m: m.get("page_id") == page_id and m["type"] == "TitleChanged" and m["title"].startswith("webgpu "))
    assert event["title"] == "webgpu ok", event
    messages = [m["payload"] for m in client.events[start:] if m["type"] == "Phase2"
                and m["payload"].get("page_id") == page_id and m["payload"]["type"].startswith("Gpu3d")]
    first, *submissions, last = messages
    assert first["type"] == "Gpu3dCreateContext" and first["api"] == "WebGpu", first
    assert last["type"] == "Gpu3dDestroyContext", last
    assert all(m["context_id"] == first["context_id"] for m in messages)
    assert all(m["type"] == "Gpu3dSubmitCommands" for m in submissions), submissions
    commands = [cmd for m in submissions for cmd in m["commands"]]
    buffer_id = commands[0]["buffer_id"]
    # GPUBufferUsage.COPY_SRC | COPY_DST | VERTEX. An out-of-bounds
    # queue write must reach the validation scope without leaving WebCore.
    assert commands == [
        {"op": "CreateBuffer", "buffer_id": buffer_id, "usage_bits": 0x04 | 0x08 | 0x20, "size": 16, "label": "vertices"},
        {"op": "WriteBuffer", "buffer_id": buffer_id, "offset": 4, "data": bytes([1, 2, 3, 4])},
        {"op": "ResizeSurface", "width": 16, "height": 12},
        {"op": "ResizeSurface", "width": 32, "height": 12},
        {"op": "DestroyBuffer", "buffer_id": buffer_id},
    ], commands


def check_glyph_outlines(client, page_id):
    fixture = Path(__file__).parent / "fixtures" / "glyph-outlines.html"
    client.send({"type": "LoadHtml", "page_id": page_id, "html": fixture.read_text(encoding="ascii"), "base_url": "https://example.test/"})
    canvas = client.wait_for(lambda m: m["type"] == "Canvas2DCommitOps" and m["page_id"] == page_id)
    strokes = []
    decode_packed_op_types(canvas["packed_ops"], strokes=strokes)
    (_, first), (_, second), (_, moved) = strokes
    # Capital H has no descender. Its outline must rise above the baseline.
    x, y = zip(*first)
    assert min(x) >= 32 and min(y) < 36 and max(y) <= 49, first
    assert min(px for px, _ in second) > max(x), second
    assert tuple(py for _, py in second) == y, second
    assert len(moved) == len(first)
    for (x, y), (mx, my) in zip(first, moved):
        assert math.isclose(mx - x, 8, abs_tol=0.01) and math.isclose(my - y, 48, abs_tol=0.01), moved


def check_overflow_tiles(client, page_id):
    fixture = Path(__file__).parent / "fixtures" / "overflow-tiles.html"
    client.send({"type": "LoadHtml", "page_id": page_id, "html": fixture.read_text(encoding="ascii"),
                 "base_url": "https://example.test/overflow"})

    def scrolling_layers(msg, top):
        if msg["type"] != "CommitLayerTree" or msg["page_id"] != page_id:
            return []
        return [m["layer_id"] for m in msg["mutations"]
                if m.get("properties", {}).get("scroll_offset") == [384, top]]

    initial = client.wait_for(lambda m: scrolling_layers(m, 17140))
    container, = scrolling_layers(initial, 17140)
    # A short scroll stays inside the same resident rows and columns.
    client.send({"type": "EvalJs", "page_id": page_id, "request_id": 108,
                 "script": "inner.scrollTop += 12"})
    moved = client.wait_for(lambda m: container in scrolling_layers(m, 17152))
    assert not any(m["type"] == "UpdateContent" for m in moved["mutations"]), "scroll repainted resident tiles"


def check_canvas_copies(client, page_id):
    fixture = Path(__file__).parent / "fixtures" / "canvas-copies.html"
    start = len(client.events)
    client.send({"type": "LoadHtml", "page_id": page_id, "html": fixture.read_text(encoding="ascii"), "base_url": "https://example.test/"})
    client.wait_for(lambda m: m.get("page_id") == page_id and m["type"] == "TitleChanged" and m["title"] == "canvas copies recorded")
    events = [m for m in client.events[start:] if m.get("page_id") == page_id and "canvas_id" in m]
    source, first, second, discarded = [m["canvas_id"] for m in events if m["type"] == "CreateCanvas2D"]
    operations = [(m["type"], m["canvas_id"]) for m in events if m["type"] != "CreateCanvas2D"
                  and m["canvas_id"] in (source, first, second, discarded)]
    commit = "Canvas2DCommitOps"
    assert operations[:2] == [(commit, source), ("DestroyCanvas2D", discarded)], operations
    # Independent readers can commit in either order. Repeated draws into
    # the same target must stay in one batch until the source changes.
    assert set(operations[2:4]) == {(commit, first), (commit, second)}, operations
    assert operations[4:] == [
        ("Canvas2DPutPixels", source), (commit, first), (commit, source),
        (commit, second), ("DestroyCanvas2D", source),
    ], operations


def check_navigation_cache(client, page_id):
    base = "https://cache.test/"
    resources = Path(__file__).parent / "fixtures"
    page = (resources / "navigation-cache.html").read_bytes()
    image = (resources / "navigation-cache.svg").read_bytes()
    requests = []

    for route in ("first", "between", "second"):
        url = base + route
        client.send({"type": "Navigate", "page_id": page_id, "url": url})
        deadline = time.monotonic() + 10
        while True:
            event = client.recv(timeout=deadline - time.monotonic())
            if event["type"] == "NavigationFinished" and event["url"] == url:
                break
            if event["type"] != "FetchRequest" or not event["url"].startswith(base):
                continue
            path = event["url"][len(base):]
            if path == "favicon.ico":
                continue
            if event["url"] == url:
                mime = "text/html"
                data = b"<!doctype html><title>Between</title>" if route == "between" else page
            else:
                assert path in ("fresh.svg", "private.svg"), event
                requests.append((route, path))
                mime, data = "image/svg+xml", image
            policy = "max-age=3600" if path == "fresh.svg" else "no-store"
            rid = event["request_id"]
            client.send({"type": "FetchResponseHead", "request_id": rid, "status": 200,
                         "final_url": event["url"], "headers": [["content-type", mime], ["cache-control", policy]],
                         "mime_type": mime})
            client.send({"type": "FetchResponseChunk", "request_id": rid, "data": data})
            client.send({"type": "FetchResponseComplete", "request_id": rid})

        if route != "between":
            client.send({"type": "EvalJs", "page_id": page_id, "request_id": 121, "script": "document.title"})
            title = client.wait_for(lambda m: m["type"] == "JsResult" and m["request_id"] == 121)
            assert title["ok"] and json.loads(title["value"]) == "32,32", title

    assert sorted(requests) == [("first", "fresh.svg"), ("first", "private.svg"), ("second", "private.svg")], requests


def check_canvas_readbacks(client, page_id):
    fixture = Path(__file__).parent / "fixtures" / "canvas-readback.html"
    client.send({"type": "LoadHtml", "page_id": page_id, "html": fixture.read_text(encoding="ascii"), "base_url": "https://example.test/"})
    start = len(client.events)
    reads = []
    while True:
        event = client.wait_for(lambda m: m.get("page_id") == page_id and (
            m["type"] == "Canvas2DReadbackRequest" or
            (m["type"] == "TitleChanged" and m["title"].startswith("readbacks "))))
        if event["type"] == "TitleChanged":
            break
        reads.append(event["canvas_id"])
        # Fail the first read. Each subsequent reply has a distinct red
        # channel so the page can report which successful result it received.
        ok = len(reads) != 1
        width, height = (event["width"], event["height"]) if ok else (0, 0)
        client.send({
            "type": "Canvas2DReadbackReply", "page_id": page_id, "request_id": event["request_id"],
            "ok": ok, "width": width, "height": height,
            "pixels": bytes([len(reads), 0, 0, 255]) * (width * height),
            "error": "" if ok else "readback failed",
        })
    commits = [m for m in client.events[start:] if m["type"] == "Canvas2DCommitOps" and m["page_id"] == page_id]
    assert len(commits) == 12, len(commits)
    # The same image ID and draw commands refer to different source pixels.
    images = []
    for commit in commits[-4:]:
        decode_packed_op_types(commit["packed_ops"], images=images)
    assert len(images) == 2 and images[0] == images[1], images
    assert event["title"] == "readbacks 0,2,3,4,5,6,3,3,7,8", (event, reads)
    assert len(reads) == 8 and reads[0] == reads[1] and reads[2] == reads[3], reads


def check_interrupted_responses(client):
    page_id = 3
    client.send({"type": "CreatePage", "page_id": page_id, "width": 800, "height": 600, "scale": 1.0})

    def start_response(url):
        client.send({"type": "Navigate", "page_id": page_id, "url": url})
        request = client.wait_for(lambda m: m["type"] == "FetchRequest" and m["url"] == url)
        rid = request["request_id"]
        client.send({
            "type": "FetchResponseHead", "request_id": rid, "status": 200,
            "final_url": url, "headers": [["content-type", "text/html"]], "mime_type": "text/html",
        })
        client.send({"type": "FetchResponseChunk", "request_id": rid, "data": b"<title>partial"})
        return rid

    failed_url = "https://monel.test/interrupted"
    failed = start_response(failed_url)
    client.send({"type": "FetchResponseFailed", "request_id": failed, "error": "connection reset"})
    failure = client.wait_for(lambda m: m["type"] == "NavigationFailed" and m["page_id"] == page_id)
    assert failure["url"] == failed_url and failure["error"] == "connection reset", failure

    cancelled = start_response("https://monel.test/cancelled")
    client.send({"type": "ClosePage", "page_id": page_id})
    client.wait_for(lambda m: m["type"] == "FetchCancel" and m["request_id"] == cancelled)
    # A frame sent before the network process sees the cancellation can still arrive.
    client.send({"type": "FetchResponseChunk", "request_id": cancelled, "data": b" late</title>"})
    client.send({"type": "FetchResponseComplete", "request_id": cancelled})


def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/repos/monel/build-webkit-linux/bin/MonelWebCore"
    client = DaemonClient(binary)

    # 1. Handshake
    try:
        client.send({"type": "Hello", "protocol_version": PROTOCOL_VERSION, "max_message_bytes": 8 * 1024 * 1024})
        ready = client.wait_for(lambda m: m["type"] == "Ready")
    except (BrokenPipeError, EOFError) as error:
        rc, stderr_text = client.close()
        raise RuntimeError(f"MonelWebCore exited before Ready (status {rc}): {stderr_text}") from error
    assert ready["protocol_version"] == PROTOCOL_VERSION
    assert ready["engine_name"] == "monel-webcore"
    print(f"[PASS] Handshake: {ready}")

    # 2. Negative check: unknown command returns Error without crashing
    client.send({"type": "BogusUnknownCommand"})
    err = client.wait_for(lambda m: m["type"] == "Error")
    assert err["code"] != 0
    print(f"[PASS] Negative malformed command rejected: code={err['code']} msg={err['message']}")

    for encoding, data in (("Binary", [256]), ("Binary", bytes(256 * 1024 + 1)), ("Text", False)):
        client.send({"type": "Phase2", "payload": {
            "type": "RtcEvent", "kind": "DataChannelMessage", "page_id": 1,
            "peer_id": 1, "channel_id": 1, "label": "test",
            "payload": {"encoding": encoding, "data": data},
        }})
        error = client.wait_for(lambda m: m["type"] == "Error")
        assert error["code"] == 1003 and "DataChannelMessage" in error["message"], error

    # 3. CreatePage(800, 600)
    client.send({"type": "CreatePage", "page_id": 1, "width": 800, "height": 600, "scale": 1.0})
    # This raw client owns the presentation clock: paints, rAF and the discrete
    # wheel ease only advance on VsyncTick.
    vsync_stop, vsync_pacer = client.start_vsync_pacer(page_id=1, fps=60)

    # 4. LoadHtml with CSS flexbox, rounded button, text, and inline <script>
    html = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Initial Title</title>
  <style>
    body {
      margin: 0;
      padding: 24px;
      background: #f5f7fb;
      font-family: sans-serif;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .card {
      background: #ffffff;
      border-radius: 16px;
      padding: 20px;
      border: 2px solid #d0d7de;
    }
    #btn {
      width: 220px;
      height: 48px;
      background: #2563eb;
      color: #ffffff;
      border: none;
      border-radius: 12px;
      font-size: 16px;
      cursor: pointer;
    }
  </style>
</head>
<body>
  <div class="card">
    <h1 id="heading">Before Script</h1>
    <p>Direct WebCore to Cherenkov IPC pipeline.</p>
    <button id="btn">Click Me</button>
  </div>
  <script>
    window.__clicked = false;
    document.getElementById("heading").textContent = "Hello from MonelWebCore";
    document.title = "Monel WebCore Live";
    document.getElementById("btn").addEventListener("click", function() {
      window.__clicked = true;
      this.textContent = "Clicked!";
      this.style.background = "#16a34a";
    });
  </script>
</body>
</html>
"""
    load_event_start = len(client.events)
    client.send({"type": "LoadHtml", "page_id": 1, "html": html, "base_url": "https://example.test/"})

    def has_since(idx, pred):
        return any(pred(e) for e in client.events[idx:])

    while not (
        has_since(load_event_start, lambda m: m["type"] == "TitleChanged" and m["title"] == "Monel WebCore Live")
        and has_since(load_event_start, lambda m: is_commit_frame(m) and "DrawGlyphs" in frame_op_types(m))
    ):
        client.recv(timeout=10.0)

    titles = [m["title"] for m in client.events[load_event_start:] if m["type"] == "TitleChanged"]
    assert "Monel WebCore Live" in titles, f"Expected updated title in {titles}"
    print(f"[PASS] TitleChanged observed: {titles}")

    fonts = [m for m in client.events if m["type"] == "RegisterFont"]
    assert len(fonts) >= 1, "Expected at least one RegisterFont event"
    faces = {(f["sfnt_bytes"], f["face_index"]) for f in fonts}
    assert len(faces) == len(fonts), "A font face was registered more than once"
    assert len({f["content_hash"] for f in fonts}) == len(faces)
    for f in fonts:
        assert f["font_id"] > 0
        assert isinstance(f["sfnt_bytes"], bytes) and len(f["sfnt_bytes"]) > 100
    print(f"[PASS] RegisterFont emitted: count={len(fonts)}, first_sfnt_bytes={len(fonts[0]['sfnt_bytes'])}")

    frames = [m for m in client.events if is_commit_frame(m)]
    assert len(frames) >= 1, "Expected at least one CommitLayerTree/CommitFramePacked/CommitFrame event"
    latest_frame = frames[-1]
    assert latest_frame["type"] in ("CommitLayerTree", "CommitFramePacked"), (
        f"Expected retained CommitLayerTree or CommitFramePacked, got {latest_frame['type']}"
    )
    op_types = frame_op_types(latest_frame)
    counts = {}
    for t in op_types:
        counts[t] = counts.get(t, 0) + 1
    assert counts.get("FillRect", 0) > 0, f"Expected FillRect ops, got {counts}"
    assert counts.get("FillRoundedRect", 0) > 0 or counts.get("FillPath", 0) > 0, f"Expected rounded geometry ops, got {counts}"
    assert counts.get("DrawGlyphs", 0) > 0, f"Expected DrawGlyphs ops, got {counts}"
    assert counts.get("Save", 0) == counts.get("Restore", 0), f"Unbalanced Save/Restore: {counts}"
    if latest_frame["type"] == "CommitLayerTree":
        pic_bytes = sum(
            len(mut["content"]["packed_ops"])
            for mut in latest_frame.get("mutations", [])
            if mut.get("type") == "UpdateContent" and (mut.get("content") or {}).get("type") == "PicturePacked"
        )
    else:
        pic_bytes = len(latest_frame["packed_ops"])
    print(f"[PASS] {latest_frame['type']} gen={latest_frame['generation']} packed_bytes={pic_bytes} total_ops={len(op_types)} breakdown={counts}")

    # 5. EvalJs("document.title")
    client.send({"type": "EvalJs", "page_id": 1, "request_id": 101, "script": "document.title"})
    js_title = client.wait_for(lambda m: m["type"] == "JsResult" and m["request_id"] == 101)
    assert js_title["ok"] is True and json.loads(js_title["value"]) == "Monel WebCore Live", js_title
    print(f"[PASS] EvalJs(document.title) -> {js_title}")

    # 6. EvalJs to get button center, then dispatch PointerButton click
    client.send({
        "type": "EvalJs",
        "page_id": 1,
        "request_id": 102,
        "script": "(() => { const r = document.getElementById('btn').getBoundingClientRect(); return {x: r.left + r.width/2, y: r.top + r.height/2}; })()",
    })
    js_rect = client.wait_for(lambda m: m["type"] == "JsResult" and m["request_id"] == 102)
    assert js_rect["ok"] is True, js_rect
    pos = json.loads(js_rect["value"])
    assert math.isfinite(pos["x"]) and math.isfinite(pos["y"])

    prev_gen = latest_frame["generation"]
    client.send({"type": "PointerMove", "page_id": 1, "x": pos["x"], "y": pos["y"]})
    client.send({
        "type": "PointerButton",
        "page_id": 1,
        "x": pos["x"],
        "y": pos["y"],
        "button": "Primary",
        "pressed": True,
        "click_count": 1,
    })
    client.send({
        "type": "PointerButton",
        "page_id": 1,
        "x": pos["x"],
        "y": pos["y"],
        "button": "Primary",
        "pressed": False,
        "click_count": 1,
    })

    client.send({"type": "EvalJs", "page_id": 1, "request_id": 103, "script": "JSON.stringify({clicked: window.__clicked, label: document.getElementById('btn').textContent})"})
    js_click = client.wait_for(lambda m: m["type"] == "JsResult" and m["request_id"] == 103)
    assert js_click["ok"] is True, js_click
    click_state = json.loads(json.loads(js_click["value"]))
    assert click_state["clicked"] is True and click_state["label"] == "Clicked!", click_state
    new_frame = client.wait_for(lambda m: is_commit_frame(m) and m["generation"] > prev_gen)
    print(f"[PASS] PointerButton click mutated DOM: {click_state}, new {new_frame['type']} gen={new_frame['generation']} ops={len(frame_op_types(new_frame))}")

    # 7. Keyboard text input, Backspace, Space, Key+TextInput dedup, and IndexedDB access
    client.send({
        "type": "LoadHtml",
        "page_id": 1,
        "html": '<!doctype html><html><body style="margin:0"><input id="q" style="position:fixed;left:10px;top:10px;width:300px;height:40px;font-size:20px" /></body></html>',
        "base_url": "https://example.test/input",
    })
    client.wait_for(lambda m: m["type"] == "NavigationFinished" and m["url"] == "https://example.test/input")
    # Verify static page stops spinning idle repaints
    time.sleep(0.05)
    while True:
        try:
            client.recv(timeout=0.05)
        except TimeoutError:
            break
    frames_before_idle = len([e for e in client.events if is_commit_frame(e)])
    t_idle = time.monotonic()
    while time.monotonic() - t_idle < 0.35:
        try:
            client.recv(timeout=0.05)
        except TimeoutError:
            pass
    idle_frames = len([e for e in client.events if is_commit_frame(e)]) - frames_before_idle
    assert idle_frames <= 1, f"Static page kept spinning idle repaints: {idle_frames}"

    client.send({"type": "PointerButton", "page_id": 1, "x": 80.0, "y": 30.0, "button": "Primary", "pressed": True, "click_count": 1})
    client.send({"type": "PointerButton", "page_id": 1, "x": 80.0, "y": 30.0, "button": "Primary", "pressed": False, "click_count": 1})
    for key, code, paired_text in [
        ("h", "KeyH", "h"),
        ("i", "KeyI", "i"),
        ("Backspace", "Backspace", None),
        ("o", "KeyO", "o"),
        ("Space", "Space", " "),
        ("w", "KeyW", None),
    ]:
        client.send({"type": "Key", "page_id": 1, "key": key, "code": code, "pressed": True, "modifiers": 0})
        if paired_text is not None:
            client.send({"type": "TextInput", "page_id": 1, "text": paired_text})
        client.send({"type": "Key", "page_id": 1, "key": key, "code": code, "pressed": False, "modifiers": 0})
    client.send({"type": "TextInput", "page_id": 1, "text": "!"})
    client.send({"type": "EvalJs", "page_id": 1, "request_id": 1035, "script": "JSON.stringify({value: document.getElementById('q').value, idb: Boolean(window.indexedDB)})"})
    js_input = client.wait_for(lambda m: m["type"] == "JsResult" and m["request_id"] == 1035)
    assert js_input["ok"] is True, js_input
    input_state = json.loads(json.loads(js_input["value"]))
    assert input_state["value"] == "ho w!", f"Expected typed value 'ho w!', got {input_state}"
    assert input_state["idb"] is True, f"Expected window.indexedDB to be accessible without crashing: {input_state}"
    print(f"[PASS] Keyboard typing + dedup + IndexedDB + idle=0: {input_state} (idle_frames={idle_frames})")

    # 8. Network proxy over IPC: Navigate -> FetchRequest -> FetchResponseHead/Chunk/Complete
    check_interrupted_responses(client)
    client.send({"type": "Navigate", "page_id": 1, "url": "https://monel.test/proxied"})
    fetch_req = client.wait_for(lambda m: m["type"] == "FetchRequest")
    assert fetch_req["url"] == "https://monel.test/proxied"
    assert fetch_req["method"] == "GET"
    rid = fetch_req["request_id"]
    client.send({"type": "FetchResponseChunk", "request_id": rid, "data": [0, 256]})
    invalid = client.wait_for(lambda m: m["type"] == "Error")
    assert invalid["code"] == 1003 and "FetchResponseChunk data bytes" in invalid["message"], invalid
    proxied_html = b"<!doctype html><html><head><title>Proxied OK</title></head><body><h1>Fetched via IPC</h1></body></html>"
    client.send({
        "type": "FetchResponseHead",
        "request_id": rid,
        "status": 200,
        "final_url": "https://monel.test/proxied",
        "headers": [["content-type", "text/html; charset=utf-8"]],
        "mime_type": "text/html",
    })
    # Split the title over multiple reads of the reusable IPC frame buffer.
    middle = proxied_html.index(b"Proxied OK")
    end = middle + len(b"Proxied")
    for chunk in (proxied_html[:middle], proxied_html[middle:end], b"", proxied_html[end:]):
        client.send({"type": "FetchResponseChunk", "request_id": rid, "data": chunk})
    client.send({"type": "FetchResponseComplete", "request_id": rid})
    client.wait_for(lambda m: m["type"] == "NavigationFinished" and m["url"] == "https://monel.test/proxied")
    client.send({"type": "EvalJs", "page_id": 1, "request_id": 104, "script": "document.title"})
    js_proxied = client.wait_for(lambda m: m["type"] == "JsResult" and m["request_id"] == 104)
    assert js_proxied["ok"] is True and json.loads(js_proxied["value"]) == "Proxied OK", js_proxied
    print(f"[PASS] IPC Network Proxy Navigate -> FetchRequest(id={rid}) -> Title={js_proxied['value']}")

    # 9. Compositor-accelerated CSS animation export (transform + delay + playbackRate)
    anim_html = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    @keyframes roll {
      0% { transform: translateX(0px) translateZ(0px); }
      100% { transform: translateX(-800px) translateZ(0px); }
    }
    #dm {
      position: fixed;
      left: 800px;
      top: 24px;
      width: 240px;
      height: 36px;
      background: #111;
      color: #fff;
      will-change: transform;
      animation: 4s linear 1.5s forwards roll;
    }
  </style>
</head>
<body style="margin:0">
  <div id="dm">Danmaku 弹幕 テスト 테스트</div>
</body>
</html>"""
    client.send({
        "type": "LoadHtml",
        "page_id": 1,
        "html": anim_html,
        "base_url": "https://example.test/anim",
    })

    def extract_layer_animations(msg):
        if msg.get("type") != "CommitLayerTree":
            return []
        found = []
        for mut in msg.get("mutations", []):
            props = mut.get("properties")
            if isinstance(props, dict) and props.get("animations"):
                found.extend(props["animations"])
        return found

    _, anim_commit = client.wait_for_all(
        lambda m: m["type"] == "NavigationFinished" and m["url"] == "https://example.test/anim",
        lambda m: m.get("page_id") == 1 and bool(extract_layer_animations(m)),
    )
    exported_anims = extract_layer_animations(anim_commit)
    roll_anim = exported_anims[0]
    assert abs(roll_anim["duration_s"] - 4.0) < 0.05, f"Expected duration_s ~= 4.0, got {roll_anim}"
    # WebCore enters active phase after the 1.5s delay and passes timeOffset = currentTime - delay ~= 0.
    # Verify MonelGraphicsLayer does not double-subtract delay into ~ -1.5s.
    assert -0.1 <= roll_anim["elapsed_s"] <= 0.6, f"Expected elapsed_s near 0.0 after 1.5s delay (not -1.5), got {roll_anim}"
    assert len(roll_anim["keyframes"]) == 2, roll_anim
    assert abs(roll_anim["keyframes"][1]["value"]["tx"] - (-800.0)) < 1.0, roll_anim
    print(f"[PASS] Compositor CSS animation exported (positive delay): duration_s={roll_anim['duration_s']:.2f} elapsed_s={roll_anim['elapsed_s']:.2f}")

    # Verify positive playbackRate != 1.0 stays compositor-accelerated with scaled wall-clock duration.
    client.send({
        "type": "EvalJs",
        "page_id": 1,
        "request_id": 105,
        "script": "const a = document.getElementById('dm').getAnimations()[0]; a.playbackRate = 2.0; a.playbackRate;",
    })
    js_rate, rate_commit = client.wait_for_all(
        lambda m: m["type"] == "JsResult" and m["request_id"] == 105,
        lambda m: m.get("page_id") == 1 and any(abs(a["duration_s"] - 2.0) < 0.05 for a in extract_layer_animations(m)),
    )
    assert js_rate["ok"] is True, js_rate
    rate_anim = next(a for a in extract_layer_animations(rate_commit) if abs(a["duration_s"] - 2.0) < 0.05)
    print(f"[PASS] Compositor playbackRate=2.0 exported: duration_s={rate_anim['duration_s']:.2f} elapsed_s={rate_anim['elapsed_s']:.2f}")

    # Verify negative delay (-1.5s) exports elapsed_s near +1.5s (not double-added to +3.0s).
    neg_delay_html = anim_html.replace("animation: 4s linear 1.5s forwards roll;", "animation: 6s linear -1.5s forwards roll;")
    client.send({
        "type": "LoadHtml",
        "page_id": 1,
        "html": neg_delay_html,
        "base_url": "https://example.test/anim-neg-delay",
    })
    _, neg_commit = client.wait_for_all(
        lambda m: m["type"] == "NavigationFinished" and m["url"] == "https://example.test/anim-neg-delay",
        lambda m: m.get("page_id") == 1 and any(abs(a["duration_s"] - 6.0) < 0.05 for a in extract_layer_animations(m)),
    )
    neg_anim = next(a for a in extract_layer_animations(neg_commit) if abs(a["duration_s"] - 6.0) < 0.05)
    assert 1.3 <= neg_anim["elapsed_s"] <= 2.3, f"Expected elapsed_s near 1.5s for -1.5s delay (not 3.0s), got {neg_anim}"
    print(f"[PASS] Compositor CSS animation exported (negative delay): duration_s={neg_anim['duration_s']:.2f} elapsed_s={neg_anim['elapsed_s']:.2f}")

    # 10. Let the first load settle before requesting callbacks. The parser
    # can announce a title before its script runs, and the load itself can
    # cause both a display request and an immediate rendering update.
    client.send({"type": "CreatePage", "page_id": 2, "width": 320, "height": 200, "scale": 1.0})
    raf_html = (Path(__file__).parent / "fixtures" / "raf.html").read_text(encoding="ascii")
    client.send({"type": "LoadHtml", "page_id": 2, "html": raf_html, "base_url": "https://example.test/raf"})

    def page_two_demand(m):
        return m["type"] == "SetVsyncActive" and m["page_id"] == 2

    client.wait_for_all(
        lambda m: m["type"] == "TitleChanged" and m["page_id"] == 2 and m["title"] == "ready for frames",
        lambda m: page_two_demand(m) and m["active"],
    )
    fps = 60
    tick = {"type": "VsyncTick", "page_id": 2, "nominal_fps": fps}

    def drive_to_idle():
        # The monitor releases demand after 15 unscheduled refreshes.
        # Drive it at display cadence, including the last pending paint.
        state = next(m["active"] for m in reversed(client.events) if page_two_demand(m))
        deadline = time.monotonic() + 1.0
        while state:
            assert time.monotonic() < deadline, "page 2 never released display demand"
            client.send(tick)
            try:
                state = client.wait_for(page_two_demand, timeout=1 / fps)["active"]
            except TimeoutError:
                pass

    drive_to_idle()
    client.send({"type": "EvalJs", "page_id": 2, "request_id": 1060,
                 "script": "startFrames(); window.__frames"})
    initial, _ = client.wait_for_all(
        lambda m: m["type"] == "JsResult" and m["request_id"] == 1060,
        lambda m: page_two_demand(m) and m["active"],
    )
    assert initial["ok"] and json.loads(initial["value"]) == 0, initial
    print("[PASS] Page 2 display demand activates SetVsyncActive")

    def frame_title(m):
        return m["type"] == "TitleChanged" and m["page_id"] == 2 and m["title"].startswith("raf-")

    for frame in range(1, 4):
        # Send ticks no faster than the display. Pause after the first
        # callback to catch timers that would advance a suspended host.
        quiet = 0.75 if frame == 2 else 1 / fps
        try:
            early = client.wait_for(frame_title, timeout=quiet)
        except TimeoutError:
            pass
        else:
            raise AssertionError(f"rAF advanced without a VsyncTick: {early}")
        client.send(tick)
        title = client.wait_for(frame_title)
        assert title["title"] == f"raf-{frame}", title
    client.send({"type": "EvalJs", "page_id": 2, "request_id": 106, "script": "window.__frames"})
    js_frames = client.wait_for(lambda m: m["type"] == "JsResult" and m["request_id"] == 106)
    assert js_frames["ok"] and json.loads(js_frames["value"]) == 3, js_frames
    print("[PASS] rAF advanced only on controlled VsyncTicks (window.__frames=3)")
    drive_to_idle()
    print("[PASS] Idle page 2 releases display demand (SetVsyncActive=false)")
    # A successful close must not report an unknown page when the host
    # records the processed envelope. Only the second close is invalid.
    start = len(client.events)
    client.send({"type": "ClosePage", "page_id": 2})
    client.send({"type": "ClosePage", "page_id": 2})
    client.send({"type": "EvalJs", "page_id": 1, "request_id": 1061, "script": "true"})
    reply = client.wait_for(lambda m: m["type"] == "JsResult" and m["request_id"] == 1061)
    assert reply["ok"] and json.loads(reply["value"]) is True, reply
    errors = [m for m in client.events[start:] if m["type"] == "Error"]
    assert errors == [{"type": "Error", "code": 2002, "message": "unknown page_id in ClosePage"}], errors

    fixture = Path(__file__).parent / "fixtures" / "canvas-uploads.html"
    start = len(client.events)
    client.send({"type": "LoadHtml", "page_id": 1, "html": fixture.read_text(encoding="ascii"),
                 "base_url": "https://example.test/"})
    result = client.wait_for(lambda m: m["type"] == "TitleChanged" and m["title"].startswith("uploads "))
    writes = [m for m in client.events[start:] if m["type"] == "Canvas2DPutPixels" and m["page_id"] == 1]
    assert len(writes) == 2, [(m["x"], m["y"], m["width"], m["height"]) for m in writes]
    assert writes[0]["canvas_id"] == writes[1]["canvas_id"]
    assert [(m["x"], m["y"], m["width"], m["height"]) for m in writes] == [(0, 0, 3, 2), (1, 1, 2, 1)]
    assert all(m["premultiplied"] for m in writes), [m["format"] for m in writes]
    assert bytes(writes[0]["pixels"]) == bytes([255, 0, 0, 255] * 6)
    assert bytes(writes[1]["pixels"]) == bytes([0, 128, 0, 128, 0, 0, 255, 255])
    assert result["title"] == "uploads 255,0,0,255,0,255,0,128,0,0,255,255", result
    print("[PASS] Canvas pixel uploads preserve source bytes, clipping and alpha")

    # Page finalization must propagate changes inside local subframes.
    fixture = Path(__file__).parent / "fixtures" / "subframe-transform.html"
    client.send({"type": "LoadHtml", "page_id": 1, "html": fixture.read_text(encoding="ascii"),
                 "base_url": "https://example.test/subframe"})

    def translated_layers(msg, offset):
        if msg["type"] != "CommitLayerTree" or msg["page_id"] != 1:
            return []
        return [
            mutation["layer_id"] for mutation in msg["mutations"]
            if mutation.get("properties", {}).get("transform", {}).get("e") == offset
        ]

    # The first layer can be visible before the subframe has finished loading.
    initial, _ = client.wait_for_all(
        lambda m: translated_layers(m, 17),
        lambda m: m["type"] == "NavigationFinished" and m["page_id"] == 1
        and m["url"] == "https://example.test/subframe",
    )
    child_layer, = translated_layers(initial, 17)
    client.send({"type": "EvalJs", "page_id": 1, "request_id": 107,
                 "script": "frames[0].document.getElementById('box').style.transform = 'translateX(53px)'"})
    result, moved = client.wait_for_all(
        lambda m: m["type"] == "JsResult" and m["request_id"] == 107,
        lambda m: child_layer in translated_layers(m, 53),
    )
    assert result["ok"] and json.loads(result["value"]) == "translateX(53px)", result
    assert moved["generation"] > initial["generation"]
    client.wait_for(lambda m: m["type"] == "SetVsyncActive" and m["page_id"] == 1 and not m["active"])

    check_overflow_tiles(client, 1)

    # Only standalone open arcs and sectors can omit the general path.
    arcs = (Path(__file__).parent / "fixtures" / "circular-paths.html").read_text(encoding="ascii")
    client.send({"type": "LoadHtml", "page_id": 1, "html": arcs, "base_url": "https://example.test/"})
    canvas = client.wait_for(lambda m: m["type"] == "Canvas2DCommitOps" and m["page_id"] == 1)
    circles = []
    strokes = []
    types = decode_packed_op_types(canvas["packed_ops"], circles, strokes=strokes)
    expected = [
        (70, 60, 32, 5, math.tau - 4),
        (90, 90, 12, 0, -math.tau),
        (140, 80, 30, 1, 4 - math.tau),
        (65, 165, 24, 1, 3 * math.tau - 14),
        (125, 165, 24, 1, 13 - 3 * math.tau),
        (185, 165, 24, 1, 2 * math.tau - 12),
        (245, 165, 24, 1, 18 - 3 * math.tau),
    ]
    assert len(circles) == len(expected), circles
    for actual, target in zip(circles, expected):
        assert actual[:4] == target[:4] and math.isclose(actual[4], target[4]), actual
    geometry = [op for op in types if op in ("StrokeCircularArc", "FillCircularPie", "StrokePath", "FillPath")]
    assert geometry == [
        "StrokeCircularArc", "StrokeCircularArc", "FillCircularPie", "FillPath", "StrokePath",
        "StrokeCircularArc", "StrokeCircularArc", "FillCircularPie", "FillCircularPie", "StrokePath",
    ], geometry
    # The equal-angle arc on an empty path only establishes its current point.
    assert strokes[-1][0] == 1, strokes
    print("[PASS] Canvas circular arcs, sector, chord and connected stroke")

    check_glyph_outlines(client, 1)
    print("[PASS] Canvas glyph outline baseline, advance and translation")

    if sys.platform == "darwin":
        # PingFang uses CoreText bitmap runs. Translation can reuse a run,
        # but even a 1/32 px advance changes its raster input.
        fixture = Path(__file__).parent / "fixtures" / "glyph-runs.html"
        client.send({"type": "LoadHtml", "page_id": 1, "html": fixture.read_text(encoding="ascii"), "base_url": "https://example.test/"})
        frame = client.wait_for(lambda m: m["type"] == "CommitLayerTree" and frame_op_types(m).count("DrawImage") >= 5)
        images = []
        for mutation in frame["mutations"]:
            content = mutation.get("content") or {}
            if content.get("type") == "PicturePacked":
                decode_packed_op_types(content["packed_ops"], images=images)
        first, moved, spaced, colored, shadowed = images[:5]
        assert first == moved, images
        assert len({first[0], spaced[0], colored[0], shadowed[0]}) == 4, images

    check_layer_pictures(client, 1)
    print("[PASS] Independent retained pictures across buffer growth, clear and redraw")

    # A second document in the same page cannot reuse the first one's draws.
    check_canvas_readbacks(client, 1)
    check_canvas_readbacks(client, 1)
    print("[PASS] Canvas readback reuse, mutation, failure and navigation")
    check_canvas_copies(client, 1)
    print("[PASS] Canvas copies precede source writes and destruction")

    if sys.platform == "darwin":
        check_webgpu(client, 1)
        print("[PASS] WebGPU buffer usage, validation, resize and device teardown")

    check_navigation_cache(client, 1)
    print("[PASS] Navigation retains fresh images and refetches no-store images")

    # 11. ClosePage + Shutdown
    # Stop the pacer before ClosePage so no tick races the page teardown.
    vsync_stop.set()
    vsync_pacer.join()
    client.send({"type": "ClosePage", "page_id": 1})
    client.send({"type": "Shutdown"})
    rc, stderr_text = client.close()
    assert rc == 0, f"Expected exit code 0, got {rc}. stderr:\n{stderr_text}"
    print("[PASS] Clean ClosePage + Shutdown (exit=0)")
    print("MONEL_WEBCORE_SMOKE_OK")


if __name__ == "__main__":
    main()
