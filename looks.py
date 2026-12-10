"""Build the replay "look" files from the crunched day files (crunch.py output), not from NOAA again.

Input: a folder laid out as R2 has it, <in>/v1/<side>/<year>/<day>.glmd|.dens|.json (side east, west).
Output, under <out>/looks/v1/ (uploaded to the same bucket):

A. Month packs, a/YYYY-MM.bin: each day's flashes per 0.1-degree cell, both sides added, for a timelapse.
   Little-endian: b"GLMA", u8 version 1, u8 days in month, u16 year, u8 month, 3 pad,
   u16 cols 741, u16 rows 391, i16 south row lat*10 (170), i16 west col lon*10 (-1320),
   per day (days in month times): u32 flashes, u8 flags (1 = no east day file, 2 = no west day file), 3 pad,
   then (days + 1) x u32 byte offsets of the day blocks from the start of the file (the last is the file end),
   then one gzip block per day: u32 n, n x u32 cell deltas (cell = row * 741 + col, rows from the south, ascending,
   the first delta from 0), n x u16 counts (a count over 65,535 is stored as 65,535; the build reports how many).
   The cell grid is crunch.py's .dens cells: row = round(lat*10) - 170, col = round(lon*10) + 1320.

C. Place tiles, c/YYYY/<tile>.glmp: every flash of a year sorted by 0.25-degree block, for "since 2018 near you".
   A tile is 2 x 2 degrees (8 x 8 blocks), named by its south-west corner: n34w086 = 34-36 N, 86-84 W.
   Little-endian: b"GLMP", u8 version 1, u8 8, u16 year, i16 south lat, i16 west lon, u32 flashes,
   65 x u32 byte offsets of the 64 block gzips from the start of the file (block b = row*8 + col, rows from the south,
   cols from the west; an empty block has no bytes), then the blocks, each gzip of:
   u32 n, then columns in time order: n x u32 seconds (the first since Jan 1 00:00 UTC of the year, then since the
   previous flash), n x u8 lat hundredths into the block (0-24), n x u8 lon hundredths into the block (0-24).
   A browser reads one block with a range read, as with the day files. c/YYYY/index.json lists each tile's total.

D. Long exposure, d/YYYY.grid.gz and d/all.grid.gz: flashes per 0.05-degree cell (gzip of u32, rows from the south
   from 17.0 N, 780 rows x 1480 cols from 132.0 W), and d/YYYY.png, d/all.png: the same painted on a transparent
   Albers map (the page's projection: parallels 29.5 and 45.5 N, origin 23 N 96 W) with one color scale for every image,
   flashes a square km a year. d/meta.json gives the image's projected extent and the scale.

Usage: python looks.py year --in r2 --year 2020 --out out     (A and C for that year, D's year grid)
       python looks.py paint --grids out/looks/v1/d --out out   (D's images and all-years grid, after every year)
       python looks.py index --stats stats --last-day 2026-12-09 --out out   (only looks/v1/index.json; the daily run)
"""
import argparse, calendar, datetime as dt, gzip, json, math, os, struct, sys, time
from collections import defaultdict

import numpy as np

SIDES = ("east", "west")
# A: crunch.py's 0.1-degree cells inside its box (17-56 N, 132-58 W)
A_ROW0, A_COL0, A_ROWS, A_COLS = 170, -1320, 391, 741
# C: 0.25-degree blocks (25 hundredths) in 2-degree tiles (200 hundredths)
BLK, TILE = 25, 200
# D: 0.05-degree grid over the box
D_S, D_W, D_RES, D_ROWS, D_COLS = 17.0, -132.0, 0.05, 780, 1480
# The page's Albers (docs/mockups/lightning-all-years/index.html alb())
P1, P2, P0, L0 = 29.5, 45.5, 23.0, -96.0
VIEW = (22.0, 51.0, -127.0, -64.0)  # the painted image covers this lat/lon box's projected extent
IMG_W = 2400
VMIN, ALPHA_GAMMA = 1.0, 0.8  # D starts at 1 flash a sq km a year (about the 30th percentile of cells)


def log(*a): print(*a, file=sys.stderr, flush=True)


# ---------- reading crunch.py files ----------

def read_dens(path):
    """(cell, count) arrays of a .dens file; cell = (round(lat*10)+900)*4000 + round(lon*10)+1800."""
    b = open(path, "rb").read()
    if not b: return np.zeros(0, np.int64), np.zeros(0, np.int64)
    a = np.frombuffer(gzip.decompress(b), "<u4").reshape(-1, 2)
    return a[:, 0].astype(np.int64), a[:, 1].astype(np.int64)


def read_glmd(path):
    """(lat100 i16, lon100 i16, tenths of a second since 00:00 UTC i64) of every flash in a day file."""
    b = open(path, "rb").read()
    assert b[:4] == b"GLMD" and b[4] == 1, path
    total = struct.unpack_from("<I", b, 18)[0]
    offs = struct.unpack_from("<25I", b, 22)
    LA, LO, T = [], [], []
    for h in range(24):
        if offs[h + 1] == offs[h]: continue
        r = gzip.decompress(b[offs[h]:offs[h + 1]])
        n = struct.unpack_from("<I", r, 0)[0]
        if not n: continue
        p = 4
        la = np.frombuffer(r, "<i2", n, p); p += 2 * n
        lo = np.frombuffer(r, "<i2", n, p); p += 2 * n
        dl = np.frombuffer(r, "<u2", n, p)
        LA.append(la); LO.append(lo); T.append(h * 36000 + np.cumsum(dl, dtype=np.int64))
    if not LA: return np.zeros(0, np.int16), np.zeros(0, np.int16), np.zeros(0, np.int64)
    la, lo, t = np.concatenate(LA), np.concatenate(LO), np.concatenate(T)
    assert len(la) == total, (path, len(la), total)
    return la, lo, t


def day_path(root, side, day, ext):
    return os.path.join(root, "v1", side, str(day.year), f"{day}.{ext}")


# ---------- A ----------

def month_pack(root, year, month):
    nd = calendar.monthrange(year, month)[1]
    heads, blocks, clamped, maxc = [], [], 0, 0
    for d in range(1, nd + 1):
        day = dt.date(year, month, d)
        acc, flags, n_tot = defaultdict(int), 0, 0
        cells, counts = [], []
        for i, side in enumerate(SIDES):
            p = day_path(root, side, day, "dens")
            if not os.path.exists(p) or not os.path.exists(day_path(root, side, day, "json")):
                flags |= 1 << i; continue
            c, k = read_dens(p)
            r = c // 4000 - 900 - A_ROW0
            q = c % 4000 - 1800 - A_COL0
            ok = (r >= 0) & (r < A_ROWS) & (q >= 0) & (q < A_COLS)
            assert ok.all(), f"{day} {side}: dens cell outside the box"
            cells.append(r * A_COLS + q); counts.append(k)
        if cells:
            c = np.concatenate(cells); k = np.concatenate(counts)
            u, inv = np.unique(c, return_inverse=True)
            s = np.bincount(inv, weights=k).astype(np.int64)
        else:
            u, s = np.zeros(0, np.int64), np.zeros(0, np.int64)
        n_tot = int(s.sum())
        if len(s): maxc = max(maxc, int(s.max()))
        clamped += int((s > 65535).sum())
        raw = struct.pack("<I", len(u)) + np.diff(np.concatenate([[0], u])).astype("<u4").tobytes() \
            + np.minimum(s, 65535).astype("<u2").tobytes()
        blocks.append(gzip.compress(raw, 9, mtime=0))
        heads.append((n_tot, flags))
    hdr = b"GLMA" + struct.pack("<BBHB3x", 1, nd, year, month) + struct.pack("<HHhh", A_COLS, A_ROWS, A_ROW0, A_COL0)
    hdr += b"".join(struct.pack("<IB3x", n, f) for n, f in heads)
    pos = len(hdr) + 4 * (nd + 1)
    offs = []
    for bl in blocks: offs.append(pos); pos += len(bl)
    offs.append(pos)
    data = hdr + struct.pack(f"<{nd + 1}I", *offs) + b"".join(blocks)
    return data, heads, clamped, maxc


# ---------- C and D ----------

def year_flashes(root, year):
    """Every flash of the year, both sides: lat100, lon100 (i16), seconds since Jan 1 00:00 UTC (u32)."""
    LA, LO, T, per_day = [], [], [], {}
    d0, d1 = dt.date(year, 1, 1), dt.date(year, 12, 31)
    for i in range((d1 - d0).days + 1):
        day = d0 + dt.timedelta(days=i)
        n = 0
        for side in SIDES:
            p = day_path(root, side, day, "glmd")
            if not os.path.exists(p) or not os.path.exists(day_path(root, side, day, "json")): continue
            la, lo, t = read_glmd(p)
            LA.append(la); LO.append(lo); T.append((i * 86400 + t // 10).astype(np.uint32)); n += len(la)
        if n: per_day[str(day)] = n
    cat = lambda xs, ty: np.concatenate(xs) if xs else np.zeros(0, ty)
    return cat(LA, np.int16), cat(LO, np.int16), cat(T, np.uint32), per_day


def tile_name(tr, tc):
    lat, lon = tr * 2, tc * 2
    return f"{'n' if lat >= 0 else 's'}{abs(lat):02d}{'w' if lon < 0 else 'e'}{abs(lon):03d}"


def write_tiles(la, lo, t, year, outdir):
    la, lo = la.astype(np.int32), lo.astype(np.int32)
    tr, tc = la // TILE, lo // TILE           # floor division: south-west corner in 2-degree steps
    br, bc = (la - tr * TILE) // BLK, (lo - tc * TILE) // BLK
    tile = (tr + 90) * 1000 + (tc + 180)
    blk = br * 8 + bc
    o = np.lexsort((t, blk, tile))
    tile, blk, t = tile[o], blk[o], t[o]
    dla = (la[o] - (tr[o] * TILE + br[o] * BLK)).astype(np.uint8)
    dlo = (lo[o] - (tc[o] * TILE + bc[o] * BLK)).astype(np.uint8)
    assert dla.max(initial=0) < BLK and dlo.max(initial=0) < BLK
    os.makedirs(outdir, exist_ok=True)
    index, nbytes = {}, 0
    ut, starts = np.unique(tile, return_index=True)
    ends = np.append(starts[1:], len(tile))
    for u, a, z in zip(ut, starts, ends):
        trr, tcc = int(u) // 1000 - 90, int(u) % 1000 - 180
        bb = blk[a:z]
        bounds = np.searchsorted(bb, np.arange(65))
        blocks = []
        for b in range(64):
            i, j = a + bounds[b], a + bounds[b + 1]
            if i == j: blocks.append(b""); continue
            tt = t[i:j].astype(np.int64)
            raw = struct.pack("<I", j - i) + np.diff(np.concatenate([[0], tt])).astype("<u4").tobytes() \
                + dla[i:j].tobytes() + dlo[i:j].tobytes()
            blocks.append(gzip.compress(raw, 9, mtime=0))
        hdr = b"GLMP" + struct.pack("<BBHhhI", 1, 8, year, trr * 2, tcc * 2, int(z - a))
        pos, offs = len(hdr) + 65 * 4, []
        for bl in blocks: offs.append(pos); pos += len(bl)
        offs.append(pos)
        data = hdr + struct.pack("<65I", *offs) + b"".join(blocks)
        name = tile_name(trr, tcc)
        with open(os.path.join(outdir, name + ".glmp"), "wb") as fh: fh.write(data)
        index[name] = int(z - a); nbytes += len(data)
    with open(os.path.join(outdir, "index.json"), "w") as fh:
        json.dump({"year": year, "block_deg": 0.25, "tile_deg": 2, "flashes": int(len(t)), "tiles": index}, fh,
                  separators=(",", ":"))
    return index, nbytes


def d_grid(la, lo):
    r = np.floor((la.astype(np.float64) / 100 - D_S) / D_RES + 1e-9).astype(np.int64)
    c = np.floor((lo.astype(np.float64) / 100 - D_W) / D_RES + 1e-9).astype(np.int64)
    r, c = np.clip(r, 0, D_ROWS - 1), np.clip(c, 0, D_COLS - 1)  # flashes on the box's north and east edges
    return np.bincount(r * D_COLS + c, minlength=D_ROWS * D_COLS).astype(np.uint32)


def cmd_year(a):
    y, root = a.year, a.inp
    out = os.path.join(a.out, "looks", "v1")
    os.makedirs(os.path.join(out, "a"), exist_ok=True); os.makedirs(os.path.join(out, "d"), exist_ok=True)
    stats = {"year": y, "months": {}, "a_bytes": 0, "a_clamped": 0, "a_max_cell": 0}
    t0 = time.time()
    a_days = {}
    have = set()
    for s in SIDES:
        dd = os.path.join(root, "v1", s, str(y))
        have |= {f[:7] for f in os.listdir(dd) if f.endswith(".json")} if os.path.isdir(dd) else set()
    for m in range(1, 13):
        if f"{y}-{m:02d}" not in have: continue
        data, heads, cl, mx = month_pack(root, y, m)
        with open(os.path.join(out, "a", f"{y}-{m:02d}.bin"), "wb") as fh: fh.write(data)
        stats["months"][f"{y}-{m:02d}"] = {"flashes": sum(h[0] for h in heads), "bytes": len(data)}
        stats["a_bytes"] += len(data); stats["a_clamped"] += cl; stats["a_max_cell"] = max(stats["a_max_cell"], mx)
        for d, (n, f) in enumerate(heads, 1): a_days[f"{y}-{m:02d}-{d:02d}"] = (n, f)
    log(f"{y} A: {len(stats['months'])} months, {stats['a_bytes']/1e6:.1f} MB, {time.time()-t0:.0f} s")
    t1 = time.time()
    la, lo, t, per_day = year_flashes(root, y)
    log(f"{y}: {len(t):,} flashes read, {time.time()-t1:.0f} s")
    # the day files' own stats must agree with A (the .dens) and with the flashes read
    js = {}
    for side in SIDES:
        dd = os.path.join(root, "v1", side, str(y))
        for f in (os.listdir(dd) if os.path.isdir(dd) else []):
            if f.endswith(".json"):
                s = json.load(open(os.path.join(dd, f)))
                js[s["day"]] = js.get(s["day"], 0) + s["flashes"]
    mism = [d for d in sorted(set(js) | set(a_days) | set(per_day))
            if js.get(d, 0) != a_days.get(d, (0, 0))[0] or js.get(d, 0) != per_day.get(d, 0)]
    stats["json_flashes"] = sum(js.values()); stats["a_flashes"] = sum(v[0] for v in a_days.values())
    stats["flashes"] = int(len(t)); stats["mismatch_days"] = mism[:20]; stats["mismatch_n"] = len(mism)
    t2 = time.time()
    index, cb = write_tiles(la, lo, t, y, os.path.join(out, "c", str(y)))
    stats["c_tiles"], stats["c_bytes"], stats["c_flashes"] = len(index), cb, sum(index.values())
    log(f"{y} C: {len(index)} tiles, {cb/1e6:.1f} MB, {time.time()-t2:.0f} s")
    g = d_grid(la, lo)
    with open(os.path.join(out, "d", f"{y}.grid.gz"), "wb") as fh: fh.write(gzip.compress(g.astype("<u4").tobytes(), 9, mtime=0))
    stats["d_flashes"] = int(g.sum())
    stats["days_with_data"] = len(per_day)
    stats["seconds"] = round(time.time() - t0)
    os.makedirs(os.path.join(a.out, "stats"), exist_ok=True)
    json.dump(stats, open(os.path.join(a.out, "stats", f"{y}.json"), "w"))
    log(json.dumps({k: v for k, v in stats.items() if k != "months"}))
    if mism:
        log(f"{y}: {len(mism)} days where the .json, .dens and .glmd totals differ: {mism[:10]}"); sys.exit(1)


# ---------- D paint ----------

def albers(lat, lon):
    r = math.radians
    n = (math.sin(r(P1)) + math.sin(r(P2))) / 2
    C = math.cos(r(P1)) ** 2 + 2 * n * math.sin(r(P1))
    r0 = math.sqrt(C - 2 * n * math.sin(r(P0))) / n
    rho = np.sqrt(C - 2 * n * np.sin(np.radians(lat))) / n
    th = n * (np.radians(lon) - r(L0))
    return rho * np.sin(th), r0 - rho * np.cos(th)


def albers_inv(x, y):
    r = math.radians
    n = (math.sin(r(P1)) + math.sin(r(P2))) / 2
    C = math.cos(r(P1)) ** 2 + 2 * n * math.sin(r(P1))
    r0 = math.sqrt(C - 2 * n * math.sin(r(P0))) / n
    rho = np.sqrt(x ** 2 + (r0 - y) ** 2)
    th = np.arctan2(x, r0 - y)
    lat = np.degrees(np.arcsin(np.clip((C - (rho * n) ** 2) / (2 * n), -1, 1)))
    lon = L0 + np.degrees(th / n)
    return lat, lon


def extent():
    s, n, w, e = VIEW
    la = np.concatenate([np.full(200, s), np.full(200, n), np.linspace(s, n, 200), np.linspace(s, n, 200)])
    lo = np.concatenate([np.linspace(w, e, 200), np.linspace(w, e, 200), np.full(200, w), np.full(200, e)])
    x, y = albers(la, lo)
    return float(x.min()), float(x.max()), float(y.min()), float(y.max())


# black-body-ish ramp to the mockup's flash colors: deep red-brown, orange, gold, near-white
RAMP = [(0.00, (90, 30, 10)), (0.35, (200, 80, 30)), (0.65, (255, 150, 60)), (0.85, (255, 214, 107)), (1.0, (255, 255, 240))]


def ramp(v):
    xs = [p for p, _ in RAMP]
    return np.stack([np.interp(v, xs, [c[i] for _, c in RAMP]) for i in range(3)], -1)


def cmd_paint(a):
    from PIL import Image
    years = sorted(int(f[:4]) for f in os.listdir(a.grids) if f[:4].isdigit() and f.endswith(".grid.gz"))
    grids = {y: np.frombuffer(gzip.decompress(open(os.path.join(a.grids, f"{y}.grid.gz"), "rb").read()), "<u4")
             .reshape(D_ROWS, D_COLS).astype(np.float64) for y in years}
    tot = sum(grids.values())
    out = os.path.join(a.out, "looks", "v1", "d"); os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "all.grid.gz"), "wb") as fh:
        fh.write(gzip.compress(tot.astype("<u4").tobytes(), 9, mtime=0))
    # cell area (km2) by row and years of data in each grid (2018 and the current year are part years)
    lat_c = D_S + (np.arange(D_ROWS) + 0.5) * D_RES
    area = (111.32 * D_RES) * (111.32 * D_RES * np.cos(np.radians(lat_c)))
    first, last = dt.date(2018, 2, 13), dt.date.fromisoformat(a.last_day)
    span = {y: ((min(last, dt.date(y, 12, 31)) - max(first, dt.date(y, 1, 1))).days + 1) / 365.25 for y in years}
    dens = {y: grids[y] / area[:, None] / span[y] for y in years}
    dens["all"] = tot / area[:, None] / sum(span.values())
    land = dens["all"][dens["all"] > 0]
    vmin, vmax = VMIN, float(np.percentile(land, 99.9))
    x0, x1, y0, y1 = extent()
    H = int(round(IMG_W * (y1 - y0) / (x1 - x0)))
    px = x0 + (np.arange(IMG_W) + 0.5) / IMG_W * (x1 - x0)
    py = y1 - (np.arange(H) + 0.5) / H * (y1 - y0)
    X, Y = np.meshgrid(px, py)
    lat, lon = albers_inv(X, Y)
    r = np.floor((lat - D_S) / D_RES).astype(np.int64); c = np.floor((lon - D_W) / D_RES).astype(np.int64)
    inside = (r >= 0) & (r < D_ROWS) & (c >= 0) & (c < D_COLS)
    r, c = np.clip(r, 0, D_ROWS - 1), np.clip(c, 0, D_COLS - 1)
    sizes = {}
    for key, g in dens.items():
        v = np.where(inside, g[r, c], 0)
        f = np.clip((np.log10(np.maximum(v, 1e-9)) - math.log10(vmin)) / (math.log10(vmax) - math.log10(vmin)), 0, 1)
        f = np.where(v > 0, f, 0)
        rgb = ramp(f)
        alpha = np.where(v >= vmin, np.clip(f, 0, 1) ** ALPHA_GAMMA, 0)
        img = np.dstack([rgb, alpha[..., None] * 255]).astype(np.uint8)
        p = os.path.join(out, f"{key}.png")
        Image.fromarray(img, "RGBA").save(p, optimize=True)
        sizes[key] = os.path.getsize(p)
        # a preview on the page's dark ground, for checking by eye (not uploaded)
        bg = np.array([14, 16, 19], np.float64)
        pv = (rgb * alpha[..., None] + bg * (1 - alpha[..., None])).astype(np.uint8)
        os.makedirs(os.path.join(a.out, "preview"), exist_ok=True)
        Image.fromarray(pv, "RGB").save(os.path.join(a.out, "preview", f"{key}.jpg"), quality=88)
    # the 106 W seam: flashes per 0.05-degree column over 25-49 N, all years
    rows = slice(int((25 - D_S) / D_RES), int((49 - D_S) / D_RES))
    seam = {f"{D_W + (k + 0.5) * D_RES:.3f}": int(tot[rows, k].sum()) for k in range(int((-107 - D_W) / D_RES), int((-105 - D_W) / D_RES))}
    meta = {"projection": {"type": "albers", "parallels": [P1, P2], "origin": [P0, L0], "sphere": "unit"},
            "view": VIEW, "extent": {"x0": x0, "x1": x1, "y0": y0, "y1": y1}, "width": IMG_W, "height": H,
            "scale": {"unit": "flashes per square km per year", "log10": True, "min": vmin, "max": round(vmax, 2),
                      "ramp": RAMP},
            "grid": {"south": D_S, "west": D_W, "deg": D_RES, "rows": D_ROWS, "cols": D_COLS, "order": "rows from the south, u32"},
            "years": {str(y): {"flashes": int(grids[y].sum()), "years_of_data": round(span[y], 3)} for y in years},
            "all": {"flashes": int(tot.sum()), "first_day": str(first), "last_day": str(last)},
            "png_bytes": sizes}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    json.dump(seam, open(os.path.join(a.out, "seam.json"), "w"), indent=1)
    if a.stats: write_index(a.stats, first, last, a.out)
    log(json.dumps({k: meta[k] for k in ("scale", "all", "png_bytes")}))


def write_index(stats_dir, first, last, out):
    """looks/v1/index.json, the page's list of what the look files hold, from every year run's stats/YYYY.json."""
    st = [json.load(open(os.path.join(stats_dir, f))) for f in sorted(os.listdir(stats_dir)) if f.endswith(".json")]
    idx = {"built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "first_day": str(first),
           "last_day": str(last), "flashes": sum(s["flashes"] for s in st),
           "years": {str(s["year"]): {"flashes": s["flashes"], "days_with_data": s["days_with_data"],
                                      "months": {m: v["flashes"] for m, v in s["months"].items()},
                                      "tiles": s["c_tiles"], "a_bytes": s["a_bytes"], "c_bytes": s["c_bytes"]}
                     for s in st},
           "files": {"a": "a/YYYY-MM.bin", "c": "c/YYYY/<tile>.glmp, c/YYYY/index.json",
                     "d": "d/YYYY.png, d/all.png, d/YYYY.grid.gz, d/all.grid.gz, d/meta.json"}}
    os.makedirs(os.path.join(out, "looks", "v1"), exist_ok=True)
    json.dump(idx, open(os.path.join(out, "looks", "v1", "index.json"), "w"), separators=(",", ":"))
    log(f"index: {idx['flashes']:,} flashes to {last}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    y = sp.add_parser("year"); y.add_argument("--in", dest="inp", required=True); y.add_argument("--year", type=int, required=True)
    y.add_argument("--out", default="out")
    p = sp.add_parser("paint"); p.add_argument("--grids", required=True); p.add_argument("--out", default="out")
    p.add_argument("--last-day", required=True, help="the last day in the archive (YYYY-MM-DD)")
    p.add_argument("--stats", help="folder of the year runs' stats/*.json, for looks/v1/index.json")
    i = sp.add_parser("index", help="only looks/v1/index.json (the daily run; D's images stay as they are)")
    i.add_argument("--stats", required=True); i.add_argument("--last-day", required=True); i.add_argument("--out", default="out")
    a = ap.parse_args()
    if a.cmd == "year": cmd_year(a)
    elif a.cmd == "paint": cmd_paint(a)
    else: write_index(a.stats, dt.date(2018, 2, 13), dt.date.fromisoformat(a.last_day), a.out)


if __name__ == "__main__":
    main()
