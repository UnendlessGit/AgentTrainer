#!/usr/bin/env python3
"""AgentTrainer RL data bar: check that a game draws it correctly, without AgentTrainer.

    rlbar.py decode SHOT.png [SHOT2.png ...]   find and decode the bar in screenshots
    rlbar.py vector                            the reference frame's bytes (test vector for ports)
    rlbar.py render OUT.png [--cell N]         draw the reference frame (to test a decoder)
    rlbar.py selftest                          encode -> draw -> find -> decode round trip

decode reads the same way AgentTrainer does (RLBar.swift): it scans up from the bottom for a
clock row (31+ alternating black/white cells, white first, odd count), reads the data rows right
below it, checks the CRC and prints the frame. Give it several screenshots taken a moment apart
and it also puts the input list (schema) together from the slices each frame carries.

No third-party packages needed (uses Pillow if installed, else macOS `sips`, else a slow
pure-Python PNG reader). Python 3.8+.
"""
import os
import struct
import subprocess
import sys
import tempfile
import zlib

VERSION = 1
HEADER = 46
CHUNK = 24
MIN_COLUMNS = 31
STATES = {0: "waiting", 1: "playing", 2: "ended"}
REASONS = {0: "", 1: "success", 2: "failure", 3: "timeout"}


# --------------------------------------------------------------------------- bytes

def crc16(data):
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, no xor out)."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def schema_bytes(inputs):
    """inputs: [(name, min, max)] -> the schema the bar sends in 24-byte slices."""
    out = bytearray(b"ATS1") + struct.pack("<H", len(inputs))
    for name, lo, hi in inputs:
        n = name.encode("utf-8")[:255]
        out += bytes([len(n)]) + n + struct.pack("<ff", lo, hi)
    return bytes(out)


def parse_schema(b):
    if len(b) < 6 or b[:4] != b"ATS1":
        return None
    n = struct.unpack_from("<H", b, 4)[0]
    p, out = 6, []
    for _ in range(n):
        if p >= len(b):
            return None
        ln = b[p]
        p += 1
        if p + ln + 8 > len(b):
            return None
        name = b[p:p + ln].decode("utf-8", "replace")
        p += ln
        lo, hi = struct.unpack_from("<ff", b, p)
        p += 8
        out.append((name, lo, hi))
    return out


def tenths(seconds):
    return 0xFFFF if seconds is None else max(0, min(65534, int(round(seconds * 10))))


def encode(state, reason, counter, episode, time_left, time_limit, reward, inputs, values):
    """One frame's bytes. state/reason as numbers, values in the inputs' own units."""
    schema = schema_bytes(inputs)
    chunk_count = max(1, -(-len(schema) // CHUNK))
    idx = counter % chunk_count
    chunk = schema[idx * CHUNK:(idx + 1) * CHUNK].ljust(CHUNK, b"\0")
    b = bytearray(HEADER)
    b[0] = 0xA0 | VERSION
    b[1] = (state << 6) | (reason << 4)
    struct.pack_into("<HHHH", b, 2, counter & 0xFFFF, episode & 0xFFFF, tenths(time_left), tenths(time_limit))
    struct.pack_into("<f", b, 10, reward)
    struct.pack_into("<HHHH", b, 14, len(inputs), crc16(schema), idx, chunk_count)
    b[22:46] = chunk
    for (name, lo, hi), v in zip(inputs, values):
        s = max(-1.0, min(1.0, (v - lo) / (hi - lo) * 2 - 1))
        b += struct.pack("<h", int(round(s * 32767)))
    b += struct.pack("<H", crc16(b))
    return bytes(b)


def decode(b):
    if len(b) < HEADER + 2 or b[0] >> 4 != 0xA or b[0] & 0xF != VERSION:
        return None
    n = struct.unpack_from("<H", b, 14)[0]
    total = HEADER + 2 * n + 2
    if n > 4096 or len(b) < total or crc16(b[:total - 2]) != struct.unpack_from("<H", b, total - 2)[0]:
        return None
    counter, episode, tl, lim = struct.unpack_from("<HHHH", b, 2)
    return {
        "state": STATES.get(b[1] >> 6, "?"), "reason": REASONS.get((b[1] >> 4) & 3, "?"),
        "frame": counter, "episode": episode,
        "time_left": None if tl == 0xFFFF else tl / 10, "time_limit": None if lim == 0xFFFF else lim / 10,
        "reward": struct.unpack_from("<f", b, 10)[0],
        "schema_hash": struct.unpack_from("<H", b, 16)[0],
        "chunk_index": struct.unpack_from("<H", b, 18)[0], "chunk_count": struct.unpack_from("<H", b, 20)[0],
        "chunk": bytes(b[22:46]),
        "values": [struct.unpack_from("<h", b, HEADER + 2 * i)[0] / 32767 for i in range(n)],
    }


def rows_for(columns, n_inputs):
    return -(-((HEADER + 2 * n_inputs + 2) * 8) // columns)


# --------------------------------------------------------------------------- images

class Gray:
    """8-bit luma image, row-major."""

    def __init__(self, w, h, data):
        self.w, self.h, self.data = w, h, data

    def white(self, x, y):
        return self.data[y * self.w + x] >= 128

    def cell_white(self, cx, cy):
        x, y = int(round(cx)), int(round(cy))
        s = n = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                px, py = x + dx, y + dy
                if 0 <= px < self.w and 0 <= py < self.h:
                    s += self.data[py * self.w + px]
                    n += 1
        return n > 0 and s // n >= 128


def _luma_rows(raw, w, h, channels):
    out = bytearray(w * h)
    if channels == 1:
        out[:] = raw[:w * h]
        return out
    for i in range(w * h):
        o = i * channels
        r, g, bl = raw[o], raw[o + 1], raw[o + 2]
        out[i] = (r * 299 + g * 587 + bl * 114) // 1000
    return out


def load(path):
    try:
        from PIL import Image  # type: ignore
        im = Image.open(path).convert("L")
        return Gray(im.width, im.height, bytearray(im.tobytes()))
    except ImportError:
        pass
    if sys.platform == "darwin":
        with tempfile.TemporaryDirectory() as d:
            bmp = os.path.join(d, "x.bmp")
            r = subprocess.run(["sips", "-s", "format", "bmp", path, "--out", bmp], capture_output=True)
            if r.returncode == 0 and os.path.exists(bmp):
                return _load_bmp(bmp)
    return _load_png(path)


def _load_bmp(path):
    b = open(path, "rb").read()
    off = struct.unpack_from("<I", b, 10)[0]
    w, h = struct.unpack_from("<ii", b, 18)
    bpp = struct.unpack_from("<H", b, 28)[0]
    ch = bpp // 8
    stride = (w * ch + 3) & ~3
    flip = h > 0
    h = abs(h)
    data = bytearray(w * h)
    for y in range(h):
        sy = h - 1 - y if flip else y
        row = b[off + sy * stride: off + sy * stride + w * ch]
        # BMP is BGR(A)
        bl, g, r = row[0::ch], row[1::ch], row[2::ch]
        data[y * w:(y + 1) * w] = bytes((rr * 299 + gg * 587 + bb * 114) // 1000 for rr, gg, bb in zip(r, g, bl))
    return Gray(w, h, data)


def _load_png(path):
    b = open(path, "rb").read()
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"{path}: not a PNG (install Pillow to read other formats)")
    p, idat = 8, bytearray()
    while p < len(b):
        ln, kind = struct.unpack_from(">I4s", b, p)
        body = b[p + 8:p + 8 + ln]
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
        p += 12 + ln
    if interlace or ctype == 3:
        raise SystemExit(f"{path}: interlaced or palette PNG; install Pillow (pip install pillow)")
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpp = ch * depth // 8
    stride = w * bpp
    raw = zlib.decompress(bytes(idat))
    out = bytearray(h * stride)
    prev = bytearray(stride)
    q = 0
    for y in range(h):
        f = raw[q]
        line = bytearray(raw[q + 1:q + 1 + stride])
        q += 1 + stride
        if f == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif f == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif f == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif f == 4:
            for i in range(stride):
                a = line[i - bpp] if i >= bpp else 0
                c = prev[i - bpp] if i >= bpp else 0
                bb = prev[i]
                pa, pb, pc = abs(bb - c), abs(a - c), abs(a + bb - 2 * c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else bb if pb <= pc else c)) & 0xFF
        out[y * stride:(y + 1) * stride] = line
        prev = line
    if depth == 16:
        out = out[0::2]
    return Gray(w, h, bytearray(out[0::2]) if ch == 2 else _luma_rows(out, w, h, ch))


def save_png(path, w, h, gray):
    raw = bytearray()
    for y in range(h):
        raw += b"\0" + gray[y * w:(y + 1) * w]

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


# --------------------------------------------------------------------------- finding the bar

def clock(img, y):
    """First stretch of MIN_COLUMNS+ near-equal alternating runs on row y, white first, ending
    white. Returns (x0, cell, columns) or None."""
    runs = []  # (start, length, white)
    x = 0
    while x < img.w:
        w0 = img.white(x, y)
        s = x
        while x < img.w and img.white(x, y) == w0:
            x += 1
        runs.append((s, x - s, w0))
    i = 0
    while i < len(runs):
        if not runs[i][2]:
            i += 1
            continue
        size = runs[i][1]
        j = i + 1
        while j < len(runs) and abs(runs[j][1] - size) <= max(1.0, size * 0.25):
            j += 1
        count = j - i
        if count % 2 == 0:
            count -= 1  # must end on white
        if count >= MIN_COLUMNS:
            start = runs[i][0]
            end = runs[i + count - 1][0] + runs[i + count - 1][1]
            return start, (end - start) / count, count
        i = j if j > i + 1 else i + 1
    return None


def read_at(img, x0, cell, columns, bottom):
    def rows(count, frm):
        bits = []
        for r in range(frm, frm + count):
            cy = bottom + cell * (0.5 + r)
            if cy + 1 >= img.h:
                return None
            bits += [img.cell_white(x0 + cell * (c + 0.5), cy) for c in range(columns)]
        return bits

    def to_bytes(bits):
        out = bytearray(len(bits) // 8)
        for i in range(len(out)):
            v = 0
            for k in range(8):
                v = (v << 1) | (1 if bits[i * 8 + k] else 0)
            out[i] = v
        return bytes(out)

    head_rows = -(-(HEADER * 8) // columns)
    bits = rows(head_rows, 0)
    if bits is None:
        return None
    head = to_bytes(bits[:HEADER * 8])
    if head[0] >> 4 != 0xA or head[0] & 0xF != VERSION:
        return None
    n = struct.unpack_from("<H", head, 14)[0]
    if n > 4096:
        return None
    total_rows = rows_for(columns, n)
    if total_rows > head_rows:
        more = rows(total_rows - head_rows, head_rows)
        if more is None:
            return None
        bits += more
    return decode(to_bytes(bits[:(HEADER + 2 * n + 2) * 8]))


def find(img):
    y = img.h - 2
    while y > 0:
        c = clock(img, y)
        if c:
            x0, cell, columns = c
            f = read_at(img, x0, cell, columns, y + 1)
            if f:
                f["geometry"] = {"x0": x0, "cell_px": round(cell, 2), "columns": columns, "clock_bottom_y": y + 1,
                                 "rows": rows_for(columns, len(f["values"]))}
                return f
        y -= 1
    return None


# --------------------------------------------------------------------------- reference frame

REF_INPUTS = [("speed", 0.0, 100.0), ("steer", -1.0, 1.0), ("track.ahead", -45.0, 45.0)]
REF_VALUES = [60.0, -1.0, 9.0]
REF = dict(state=1, reason=0, counter=7, episode=3, time_left=12.5, time_limit=30.0, reward=1.5,
           inputs=REF_INPUTS, values=REF_VALUES)


def render(frame_bytes, n_inputs, columns, cell, width):
    """Grayscale image: game-coloured background, the bar along the bottom like the Roblox module."""
    rows = rows_for(columns, n_inputs)
    height_bar = (rows + 4) * cell
    h = height_bar + 40
    img = bytearray([90]) * (width * h)  # grey "game"
    top = h - height_bar
    x0 = (width - columns * cell) // 2

    def fill(cx, cy, white):
        v = 255 if white else 0
        for py in range(cy, cy + cell):
            o = py * width
            img[o + cx:o + cx + cell] = bytes([v]) * cell

    for y in range(top, h):
        img[y * width:(y + 1) * width] = bytes(width)  # black bar background, full width
    for c in range(columns):
        fill(x0 + c * cell, top + cell, c % 2 == 0)
    for i in range(rows * columns):
        byte = i // 8
        on = byte < len(frame_bytes) and (frame_bytes[byte] >> (7 - i % 8)) & 1 == 1
        fill(x0 + (i % columns) * cell, top + (2 + i // columns) * cell, on)
    return width, h, img


# --------------------------------------------------------------------------- commands

def fmt(f):
    tl = "-" if f["time_left"] is None else f"{f['time_left']:.1f}"
    lim = "-" if f["time_limit"] is None else f"{f['time_limit']:.1f}"
    vals = " ".join(f"{v:+.3f}" for v in f["values"])
    return (f"  state {f['state']}{' (' + f['reason'] + ')' if f['reason'] else ''} · episode {f['episode']} · frame {f['frame']}"
            f" · reward so far {f['reward']:.3f} · time left {tl} / {lim} s\n"
            f"  schema {f['schema_hash']:04x}, slice {f['chunk_index'] + 1}/{f['chunk_count']} · {len(f['values'])} inputs (-1…1): {vals}")


def cmd_decode(paths):
    slices, ok = {}, 0
    for p in paths:
        img = load(p)
        f = find(img)
        if not f:
            print(f"{p} ({img.w}x{img.h}): NO BAR FOUND")
            continue
        ok += 1
        g = f["geometry"]
        print(f"{p} ({img.w}x{img.h}): bar found · {g['columns']} columns × {g['rows']} rows of {g['cell_px']} px · clock row bottom at y {g['clock_bottom_y']}")
        print(fmt(f))
        slices.setdefault((f["schema_hash"], f["chunk_count"]), {})[f["chunk_index"]] = f["chunk"]
        last = f
    for (h, count), parts in slices.items():
        if len(parts) == count:
            schema = parse_schema(b"".join(parts[i] for i in range(count)))
            if schema is None or crc16(schema_bytes(schema)) != h:
                print(f"schema {h:04x}: slices don't add up (hash mismatch)")
            else:
                print(f"schema {h:04x}: {len(schema)} inputs")
                vals = last["values"] if last["schema_hash"] == h else []
                for i, (name, lo, hi) in enumerate(schema):
                    now = f" = {lo + (vals[i] + 1) / 2 * (hi - lo):.3f}" if i < len(vals) else ""
                    print(f"    {name}  [{lo:g} … {hi:g}]{now}")
        else:
            print(f"schema {h:04x}: have {len(parts)}/{count} slices (take more screenshots a few frames apart to see the input names)")
    return 0 if ok == len(paths) else 1


def cmd_vector():
    b = encode(**REF)
    print("Reference frame: playing, episode 3, frame 7, time left 12.5 of 30 s, reward 1.5,")
    print(f"inputs {REF_INPUTS} with values {REF_VALUES}")
    print(f"schema ({len(schema_bytes(REF_INPUTS))} bytes) {schema_bytes(REF_INPUTS).hex()}")
    print(f"schema hash {crc16(schema_bytes(REF_INPUTS)):04x}, slices {max(1, -(-len(schema_bytes(REF_INPUTS)) // CHUNK))}")
    print(f"frame bytes ({len(b)}):")
    print(b.hex())
    print("(values are rounded half away from zero; truncating instead changes only the last bit of an input,")
    print(" which AgentTrainer accepts as long as the CRC is computed over the bytes actually sent)")
    print("crc16('123456789') =", f"{crc16(b'123456789'):04x}", "(must be 29b1)")


def cmd_render(out, cell):
    b = encode(**REF)
    columns = 151
    w, h, img = render(b, len(REF_INPUTS), columns, cell, columns * cell + 2 * cell + 60)
    save_png(out, w, h, img)
    print(f"wrote {out} ({w}x{h}), cell {cell} px")


def cmd_selftest():
    assert crc16(b"123456789") == 0x29B1
    for cell in (6, 8, 13):
        b = encode(**REF)
        w, h, img = render(b, len(REF_INPUTS), 121, cell, 121 * cell + 4 * cell)
        f = find(Gray(w, h, img))
        assert f, f"cell {cell}: not found"
        assert f["state"] == "playing" and f["episode"] == 3 and abs(f["reward"] - 1.5) < 1e-6, f
        assert abs(f["values"][0] - 0.2) < 1e-3 and abs(f["values"][1] + 1) < 1e-3, f["values"]
    # schema round trip through slices
    s = schema_bytes(REF_INPUTS)
    assert parse_schema(s) == [(n, struct.unpack("<f", struct.pack("<f", lo))[0], struct.unpack("<f", struct.pack("<f", hi))[0]) for n, lo, hi in REF_INPUTS]
    print("selftest ok")


def main(argv):
    if len(argv) >= 2 and argv[0] == "decode":
        return cmd_decode(argv[1:])
    if argv[:1] == ["vector"]:
        return cmd_vector()
    if len(argv) >= 2 and argv[0] == "render":
        cell = int(argv[argv.index("--cell") + 1]) if "--cell" in argv else 8
        return cmd_render(argv[1], cell)
    if argv[:1] == ["selftest"]:
        return cmd_selftest()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
