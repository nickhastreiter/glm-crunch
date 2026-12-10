"""Pack every GOES GLM lightning flash over the US and nearby waters into one small binary file per UTC day.

Source: NOAA GOES-R GLM Level 2 LCFA (Lightning Cluster-Filter Algorithm), the 20-second netCDF files on the NOAA Open
Data Dissemination buckets on AWS (noaa-goes16/17/18/19, public). East: GOES-16 until 2025-04-06, GOES-19 from
2025-04-07. West: GOES-17 until 2023-01-03, GOES-18 after; before 2019-02-07, GOES-East's slanted view of the West
(GOES-17 was in post-launch tests at 89.5 W until late 2018, then drifting; operational at 137.2 W from 2019-02-12).
East keeps flashes at or east of 106 W, West keeps those west of it. Flashes with flash_quality_flag != 0 are dropped.

Day file (little-endian), <out>/<side>/YYYY-MM-DD.glmd:
  b"GLMD", u8 version (1), 3 pad bytes, 10-byte ASCII date, u32 total flashes,
  25 x u32 byte offsets of the 24 hour blocks from the start of the file (the 25th is the file end),
  then 24 hour blocks, each gzip of:
    u32 n, then columns of n values in time order:
    i16 lat * 100, i16 lon * 100, u16 tenths of a second since the previous flash in the hour (the first: since the hour),
    u8 area bucket (round(2 * log2(flash area km2)), clamped 0..255).
A browser reads one hour with an HTTP range request and DecompressionStream('gzip').

Also per day: <out>/<side>/YYYY-MM-DD.json with counts, sizes (raw, gzip blocks, brotli of the raw day), timing and
files_hour (NOAA files listed per UTC hour: 0 = no data that hour, never zero lightning; from Dec 2026, LA7),
and <out>/<side>/YYYY-MM-DD.dens (gzip of u32 cell, u32 count pairs; cell = (round(lat*10)+900)*4000+round(lon*10)+1800).

Usage: python crunch.py --side east --from 2020-07-01 --to 2020-07-07 --out out [--jobs 24]
"""
import argparse, datetime as dt, gzip, json, math, os, random, re, struct, subprocess, sys, tempfile, time, urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

UA = "glm-crunch/0.1 (+https://github.com/nickhastreiter/glm-crunch)"
BOX = (17.0, 56.0, -132.0, -58.0)  # s, n, w, e: the lower 48, the Gulf, the near Atlantic and Pacific, border strips
SPLIT = -106.0
G19_FROM, G18_FROM = dt.date(2025, 4, 7), dt.date(2023, 1, 4)
WEST_FROM = dt.date(2019, 2, 7)  # the first GOES-17 day kept; the West reads GOES-East before it
KEY_RE = re.compile(r"<Key>([^<]+)</Key>")
NEXT_RE = re.compile(r"<NextContinuationToken>([^<]+)</NextContinuationToken>")
START_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)")


def log(*a): print(*a, file=sys.stderr, flush=True)


def curl(url, out=None, tries=7):
    """Body bytes (or True when written to out); None on 403/404. 5xx (S3 SlowDown) and network errors retry with a
    growing, jittered wait."""
    cmd = ["curl", "-s", "-L", "-m", "120", "-A", UA, "-w", "\n%{http_code}", "-o", out or "-", url]
    for attempt in range(tries):
        p = subprocess.run(cmd, capture_output=True)
        body, _, code = p.stdout.rpartition(b"\n")
        code = int(code) if code.strip().isdigit() else 0
        if p.returncode == 0 and code == 200: return True if out else body
        if code in (403, 404): return None
        time.sleep(min(40, 2 ** attempt) * (0.5 + random.random()))
    return None


def buckets(side, day):
    if side == "west" and day < WEST_FROM: side = "east"
    if side == "west": return ("noaa-goes18", "noaa-goes17") if day >= G18_FROM else ("noaa-goes17", "noaa-goes18")
    return ("noaa-goes19", "noaa-goes16") if day >= G19_FROM else ("noaa-goes16", "noaa-goes19")


def list_day(bucket, day):
    keys, doy = [], day.timetuple().tm_yday
    for hr in range(24):
        tok = None
        while True:
            url = f"https://{bucket}.s3.amazonaws.com/?list-type=2&prefix=GLM-L2-LCFA/{day.year}/{doy:03d}/{hr:02d}/"
            if tok: url += "&continuation-token=" + urllib.parse.quote(tok)
            b = curl(url)
            if b is None: break
            s = b.decode()
            keys += KEY_RE.findall(s)
            m = NEXT_RE.search(s)
            if not m: break
            tok = m.group(1)
    return [k for k in keys if k.endswith(".nc")]


def file_start(key):
    y, doy, H, M, S, t = map(int, START_RE.search(key).groups())
    return dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=doy - 1, hours=H, minutes=M, seconds=S + t / 10)


def read_flashes(path, side):
    """(lat, lon, seconds after the file start, area km2) for good flashes in the box on this satellite's side."""
    import h5py
    with h5py.File(path, "r") as f:
        if f["flash_lat"].shape[0] == 0: return (np.zeros(0),) * 4

        def var(name):
            v = f[name]; x = v[:].astype(np.float64)
            fill = v.attrs.get("_FillValue")
            sf, ao = v.attrs.get("scale_factor"), v.attrs.get("add_offset")
            bad = (v[:] == np.ravel(fill)[0]) if fill is not None else None
            if sf is not None: x = x * float(np.ravel(sf)[0])
            if ao is not None: x = x + float(np.ravel(ao)[0])
            if bad is not None: x[bad] = np.nan
            return x
        lat, lon, off = var("flash_lat"), var("flash_lon"), var("flash_time_offset_of_first_event")
        area = var("flash_area") if "flash_area" in f else np.full(lat.shape, np.nan)
        q = f["flash_quality_flag"][:]
    s, n, w, e = BOX
    ok = (q == 0) & (lat > s) & (lat < n) & (lon > w) & (lon < e)
    ok &= (lon < SPLIT) if side == "west" else (lon >= SPLIT)
    return lat[ok], lon[ok], off[ok], area[ok]


def pack_day(day, lat, lon, t, area):
    """The day file bytes and per-hour counts. t = seconds since 00:00 UTC."""
    o = np.argsort(t, kind="stable")
    lat, lon, t, area = lat[o], lon[o], t[o], area[o]
    ds = np.floor(t * 10).astype(np.int64)  # tenths of a second in the day
    hour = ds // 36000
    km2 = area / 1e6 if len(area) and np.nanmax(np.nan_to_num(area, nan=0)) > 1e4 else area  # m2 in the files; guard if km2
    ab = np.where(np.isfinite(km2) & (km2 > 0), np.clip(np.round(2 * np.log2(np.maximum(km2, 1))), 0, 255), 0).astype(np.uint8)
    head = 4 + 4 + 10 + 4 + 25 * 4
    blocks, counts = [], []
    for h in range(24):
        m = hour == h
        n = int(m.sum()); counts.append(n)
        hds = ds[m] - h * 36000
        dlt = np.diff(np.concatenate([[0], hds])).astype(np.uint16)
        raw = struct.pack("<I", n) + np.round(lat[m] * 100).astype("<i2").tobytes() + np.round(lon[m] * 100).astype("<i2").tobytes() \
            + dlt.astype("<u2").tobytes() + ab[m].tobytes()
        blocks.append(gzip.compress(raw, 9, mtime=0))
    offs, pos = [], head
    for b in blocks: offs.append(pos); pos += len(b)
    offs.append(pos)
    hdr = b"GLMD" + bytes([1, 0, 0, 0]) + str(day).encode() + struct.pack("<I", len(t)) + struct.pack("<25I", *offs)
    return hdr + b"".join(blocks), counts, len(t) * 7


def density(lat, lon):
    cell = (np.floor(lat * 10 + 0.5).astype(np.int64) + 900) * 4000 + (np.floor(lon * 10 + 0.5).astype(np.int64) + 1800)
    u, c = np.unique(cell, return_counts=True)
    return gzip.compress(np.stack([u.astype("<u4"), c.astype("<u4")], 1).tobytes(), 9, mtime=0), len(u)


def do_day(day, side, out, jobs):
    t_start = time.time()
    b1, b2 = buckets(side, day)
    keys, bucket = list_day(b1, day), b1
    if not keys: keys, bucket = list_day(b2, day), b2
    if not keys:
        log(f"{day} {side}: no files"); return None
    t0 = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc)
    files_hour = [0] * 24
    for k in keys: files_hour[int(k.split("/")[3])] += 1  # GLM-L2-LCFA/YYYY/DDD/HH/name.nc
    tmp = tempfile.mkdtemp(prefix="glm")

    def one(key):
        local = os.path.join(tmp, os.path.basename(key))
        if not curl(f"https://{bucket}.s3.amazonaws.com/{key}", out=local): return key, None, 0
        size = os.path.getsize(local)
        try: return key, read_flashes(local, side), size
        except Exception as e: log(f"  bad file {key}: {e}"); return key, None, size
        finally:
            try: os.remove(local)
            except OSError: pass

    L, O, T, A, bad, nbytes, empty = [], [], [], [], 0, 0, 0
    with ThreadPoolExecutor(jobs) as ex:
        for key, r, size in ex.map(one, keys):
            nbytes += size
            if r is None:
                if size == 0: bad += 1
                else: empty += 1
                continue
            la, lo, off, ar = r
            if not len(la): continue
            base = (file_start(key) - t0).total_seconds()
            tt = base + off
            k = (tt >= 0) & (tt < 86400)
            L.append(la[k]); O.append(lo[k]); T.append(tt[k]); A.append(ar[k])
    os.rmdir(tmp)
    if bad > len(keys) * 0.02:
        log(f"{day} {side}: {bad} of {len(keys)} files failed to download; not written (a rerun fills it)")
        return None
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)
    lat, lon, t, area = cat(L), cat(O), cat(T), cat(A)
    data, counts, raw_bytes = pack_day(day, lat, lon, t, area)
    dens, cells = density(lat, lon) if len(lat) else (b"", 0)
    d = os.path.join(out, side); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{day}.glmd"), "wb") as fh: fh.write(data)
    with open(os.path.join(d, f"{day}.dens"), "wb") as fh: fh.write(dens)
    br = None
    try:
        import brotli
        rawday = np.round(lat * 100).astype("<i2").tobytes() + np.round(lon * 100).astype("<i2").tobytes() + np.diff(np.concatenate([[0], np.sort(np.floor(t * 10))])).astype("<u4").tobytes()
        br = len(brotli.compress(rawday, quality=9))
    except ImportError: pass
    st = {"day": str(day), "side": side, "bucket": bucket, "files": len(keys), "failed": bad, "unreadable": empty,
          "read_mb": round(nbytes / 1e6, 1), "flashes": int(len(t)), "per_hour": counts, "raw_bytes": raw_bytes,
          "file_bytes": len(data), "brotli_bytes_approx": br, "dens_bytes": len(dens), "dens_cells": cells,
          "files_hour": files_hour, "seconds": round(time.time() - t_start, 1)}
    with open(os.path.join(d, f"{day}.json"), "w") as fh: json.dump(st, fh)
    log(f"{day} {side}: {bucket} {len(keys)} files ({bad} failed), {st['read_mb']} MB read, {len(t):,} flashes, "
        f"{len(data)/1e6:.2f} MB file, {st['seconds']} s")
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", choices=["east", "west"], required=True)
    ap.add_argument("--from", dest="frm", required=True)
    ap.add_argument("--to", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--skip", help="file of YYYY-MM-DD days already done")
    a = ap.parse_args()
    have = set(open(a.skip).read().split()) if a.skip and os.path.exists(a.skip) else set()
    d0, d1 = dt.date.fromisoformat(a.frm), dt.date.fromisoformat(a.to)
    for i in range((d1 - d0).days + 1):
        day = d0 + dt.timedelta(days=i)
        if str(day) in have: log(f"{day} {a.side}: already done"); continue
        do_day(day, a.side, a.out, a.jobs)


if __name__ == "__main__":
    main()
