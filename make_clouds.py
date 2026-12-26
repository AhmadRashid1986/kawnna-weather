"""Hourly real cloud images for Kawnna.com.

Sources (both free, public):
  * NOAA/NESDIS Global Mosaic of Geostationary Satellite Imagery (GMGSI), longwave infrared, hourly, ~60°N–60°S,
    (also published as it is, ir_latest.webp, for the website's Earth "Infrared" view),
    from the NOAA Open Data Dissemination bucket on AWS (s3://noaa-gmgsi-pds, no account needed).
  * NASA GIBS (Global Imagery Browse Services), polar-orbiter infrared brightness temperature, for the polar caps
    the geostationary satellites cannot see well.

Output (published by GitHub Pages from the gh-pages branch, rebuilt each run with no history):
  frames/YYYYMMDDHH.webp   1024×512 cloud cover for the last 24 hours (weather loop)
  latest.webp              2048×1024 cloud cover of the newest hour
  manifest.json            list of frames (UTC times), the newest time, credits
  meta.json                diagnostics (file structure, which polar layers worked) for maintenance

Cloud cover images: equirectangular (longitude −180…180 left→right, latitude 90…−90 top→bottom),
grey = cloud amount (0 clear … 255 thick cloud), alpha = 255 where real data exists, 0 where there is none
(the website then falls back to its own generated clouds there).
"""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import re
import sys
import traceback
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

BUCKET = "https://noaa-gmgsi-pds.s3.amazonaws.com"
OUT = sys.argv[1] if len(sys.argv) > 1 else "site"
HOURS = 24
W_LOOP, H_LOOP = 1024, 512
W_BIG, H_BIG = 2048, 1024
UA = {"User-Agent": "kawnna-weather/1.0 (+https://github.com/AhmadRashid1986/kawnna-weather)"}
meta: dict = {"run": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "notes": []}


def get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------------------------------------------------------------------------------------------------------------
# NOAA GMGSI: list and read the hourly files
def list_hours(now: dt.datetime) -> list[tuple[dt.datetime, str]]:
    keys: list[tuple[dt.datetime, str]] = []
    for back in range(0, 3):  # today and the two days before (covers 24 h even soon after midnight)
        day = (now - dt.timedelta(days=back)).strftime("%Y/%m/%d")
        xml = get(f"{BUCKET}/?list-type=2&prefix=GMGSI_LW/{day}/").decode()
        for k in re.findall(r"<Key>([^<]+\.nc)</Key>", xml):
            m = re.search(r"_s(\d{10})", k)
            if m:
                keys.append((dt.datetime.strptime(m.group(1), "%Y%m%d%H").replace(tzinfo=dt.timezone.utc), k))
    keys.sort()
    return keys[-HOURS:]


def read_nc(raw: bytes) -> dict[str, tuple[np.ndarray, dict]]:
    """All variables of a NetCDF file (NetCDF-4/HDF5 via h5py, or classic NetCDF-3 via scipy)."""
    out: dict[str, tuple[np.ndarray, dict]] = {}
    try:
        import h5py
        with h5py.File(io.BytesIO(raw), "r") as f:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.ndim >= 1:
                    attrs = {k: (v.decode() if isinstance(v, bytes) else v.tolist() if hasattr(v, "tolist") else v) for k, v in obj.attrs.items()
                             if k not in ("DIMENSION_LIST", "REFERENCE_LIST")}
                    out[name] = (np.asarray(obj[()]), attrs)
            f.visititems(visit)
        return out
    except Exception as e:  # noqa: BLE001
        meta["notes"].append(f"h5py could not read the file ({e}); trying NetCDF-3")
    from scipy.io import netcdf_file
    with netcdf_file(io.BytesIO(raw), "r", mmap=False) as f:
        for name, v in f.variables.items():
            out[name] = (np.array(v.data), {k: (v2.decode() if isinstance(v2, bytes) else v2) for k, v2 in v._attributes.items()})
    return out


def describe(vars_: dict) -> dict:
    d = {}
    for name, (a, attrs) in vars_.items():
        info = {"shape": list(a.shape), "dtype": str(a.dtype), "attrs": {k: str(v)[:120] for k, v in attrs.items()}}
        if a.size and np.issubdtype(a.dtype, np.number):
            fa = a.astype(np.float64)
            info["min"], info["max"] = float(np.nanmin(fa)), float(np.nanmax(fa))
        d[name] = info
    return d


def physical(a: np.ndarray, attrs: dict) -> np.ndarray:
    a = a.astype(np.float32)
    fill = attrs.get("_FillValue", attrs.get("missing_value"))
    if fill is not None:
        a[a == np.float32(np.asarray(fill).ravel()[0])] = np.nan
    a = a * float(np.asarray(attrs.get("scale_factor", 1.0)).ravel()[0]) + float(np.asarray(attrs.get("add_offset", 0.0)).ravel()[0])
    for k in ("valid_min", "valid_max"):
        if k in attrs:
            v = float(np.asarray(attrs[k]).ravel()[0])
            a[(a < v) if k == "valid_min" else (a > v)] = np.nan
    return a


def pick(vars_: dict):
    """The image variable and its latitude/longitude (by name and shape)."""
    lat = lon = None
    for name, (a, attrs) in vars_.items():
        n = name.lower().split("/")[-1]
        if lat is None and (n in ("lat", "latitude") or str(attrs.get("standard_name", "")).lower() == "latitude"):
            lat = physical(a, attrs)
        elif lon is None and (n in ("lon", "longitude") or str(attrs.get("standard_name", "")).lower() == "longitude"):
            lon = physical(a, attrs)
    best = None
    for name, (a, attrs) in vars_.items():
        s = np.squeeze(a)
        n = name.lower().split("/")[-1]
        if s.ndim != 2 or n in ("lat", "latitude", "lon", "longitude"):
            continue
        if best is None or s.size > best[1].size:
            best = (name, s, attrs)
    if best is None or lat is None or lon is None:
        raise RuntimeError("could not find image/lat/lon variables")
    return best[0], physical(best[1], best[2]), best[2], np.squeeze(lat), np.squeeze(lon)


def to_equirect(img: np.ndarray, lat: np.ndarray, lon: np.ndarray, W: int, H: int) -> np.ndarray:
    """Nearest-neighbour resample onto a regular latitude/longitude grid (any separable source grid: regular,
    Mercator, 1-D or 2-D coordinate arrays). Outside the source: NaN."""
    if lat.ndim == 2:
        lat1 = np.nanmean(lat, axis=1) if np.nanstd(lat, axis=1).mean() < np.nanstd(lat, axis=0).mean() else np.nanmean(lat, axis=0)
        lat_is_rows = np.nanstd(lat, axis=1).mean() < np.nanstd(lat, axis=0).mean()
    else:
        lat1, lat_is_rows = lat, (lat.size == img.shape[0])
    lon1 = (np.nanmean(lon, axis=0) if lat_is_rows else np.nanmean(lon, axis=1)) if lon.ndim == 2 else lon
    if not lat_is_rows:
        img = img.T
    lon1 = ((lon1 + 180.0) % 360.0) - 180.0
    oy = 90.0 - (np.arange(H) + 0.5) * 180.0 / H
    ox = -180.0 + (np.arange(W) + 0.5) * 360.0 / W
    # rows: nearest source latitude (works for increasing or decreasing order)
    order = np.argsort(lat1)
    ls = lat1[order]
    iy = np.clip(np.searchsorted(ls, oy), 1, len(ls) - 1)
    iy = np.where(np.abs(ls[iy - 1] - oy) < np.abs(ls[iy] - oy), iy - 1, iy)
    rows = order[iy]
    ok_y = (oy >= np.nanmin(lat1) - 0.5) & (oy <= np.nanmax(lat1) + 0.5)
    ordx = np.argsort(lon1)
    xs = lon1[ordx]
    ix = np.clip(np.searchsorted(xs, ox), 1, len(xs) - 1)
    ix = np.where(np.abs(xs[ix - 1] - ox) < np.abs(xs[ix] - ox), ix - 1, ix)
    cols = ordx[ix]
    out = img[rows][:, cols]
    out[~ok_y, :] = np.nan
    return out


def grid_check(lat: np.ndarray, lon: np.ndarray) -> dict:
    out = {}
    if lat.ndim == 2:
        out["lat_std_along_rows_max"] = float(np.nanmax(np.nanstd(lat, axis=1)))
        out["lon_std_along_cols_max"] = float(np.nanmax(np.nanstd(lon, axis=0)))
        l1 = np.nanmean(lat, axis=1)
        out["lat_row_monotonic_breaks"] = int((np.diff(np.sign(np.diff(l1))) != 0).sum())
        bad = np.where(np.nanstd(lat, axis=1) > 0.05)[0]
        out["rows_not_constant_lat"] = [int(bad.min()), int(bad.max()), int(bad.size)] if bad.size else []
    return out


def max_filter(a: np.ndarray, r: int) -> np.ndarray:
    """Running maximum over a (2r+1)² window (NaN ignored), separable, wrapping in longitude."""
    b = np.where(np.isfinite(a), a, -np.inf)
    o = b.copy()
    for k in range(1, r + 1):
        o = np.maximum(o, np.maximum(np.roll(b, k, 1), np.roll(b, -k, 1)))
    p = o.copy()
    for k in range(1, r + 1):
        p[k:] = np.maximum(p[k:], o[:-k]); p[:-k] = np.maximum(p[:-k], o[k:])
    p[~np.isfinite(p)] = np.nan
    return p


def cover_from_ir(t: np.ndarray, kelvin: bool, clear: np.ndarray | None = None) -> np.ndarray:
    """Cloud amount 0…1 from infrared: clouds are colder than the ground under them. The clear-sky reference is
    the warm end of each latitude band (95th percentile), so cold winter land or high plateaus are not cloud."""
    v = t if kelvin else -t  # counts: brighter = colder, so flip to "warmer = larger"
    H = v.shape[0]
    ref = np.full(H, np.nan, np.float32)
    band = max(4, H // 90)
    for y in range(H):
        s = v[max(0, y - band): y + band + 1]
        s = s[np.isfinite(s)]
        if s.size > 50:
            ref[y] = np.percentile(s, 95)
    span = 40.0 if kelvin else 0.16 * float(np.nanmax(t) - np.nanmin(t))
    lo = 6.0 if kelvin else span * 0.15
    refm = np.broadcast_to(ref[:, None], v.shape)
    if clear is not None:
        # The warmest this place has been in the last 24 hours (with its neighbourhood) is its clear-sky
        # temperature: cold winter land (Siberia, Canada, high plateaus) is then not taken for cloud.
        refm = np.where(np.isfinite(clear), np.minimum(refm, clear + 2.0), refm)
    d = refm - v
    c = np.clip((d - lo) / span, 0.0, 1.0)
    c = c * c * (3 - 2 * c)
    c[~np.isfinite(v)] = np.nan
    return c


# ---------------------------------------------------------------------------------------------------------------
# NASA GIBS: polar caps from polar-orbiting satellites (several passes a day)
GIBS_LAYERS = [  # combined in this order (NASA MODIS infrared, band 31 ≈ 11 µm)
    "MODIS_Terra_Brightness_Temp_Band31_Night", "MODIS_Terra_Brightness_Temp_Band31_Day",
    "MODIS_Aqua_Brightness_Temp_Band31_Night", "MODIS_Aqua_Brightness_Temp_Band31_Day",
]


_CAPS: str | None = None


def colormap_url(layer: str) -> str | None:
    """The colormap link GIBS gives for a layer (in its WMTS capabilities document)."""
    global _CAPS
    if _CAPS is None:
        try:
            _CAPS = get("https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/1.0.0/WMTSCapabilities.xml", 180).decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            meta["notes"].append(f"GIBS capabilities: {e}")
            _CAPS = ""
    i = _CAPS.find(f"<ows:Identifier>{layer}</ows:Identifier>")
    if i < 0:
        meta["notes"].append(f"GIBS layer not listed: {layer}")
        return None
    start = _CAPS.rfind("<Layer>", 0, i)
    end = _CAPS.find("</Layer>", i)
    block = _CAPS[start:end]
    hrefs = re.findall(r'xlink:href="([^"]+)"', block)
    # diagnostics for maintenance: every link the layer lists (colormap, legend, …) and its metadata roles
    hrefs += re.findall(r"xlink:href='([^']+)'", block) + re.findall(r'(https?://[^"\'<> ]*colormap[^"\'<> ]*)', block, re.I)
    meta.setdefault("gibs_links", {})[layer] = {"hrefs": hrefs[:12], "block_len": len(block),
                                                "block_head": re.sub(r"\s+", " ", block[:900])}
    links = [u for u in hrefs if "colormap" in u.lower()]
    best = sorted(links, key=lambda u: (not u.endswith(".xml"), "v1.3" not in u, "v1.2" not in u, u))
    return best[0] if best else None


def gibs_colormap(layer: str) -> list[tuple[tuple[int, int, int], float]] | None:
    x = None
    url = colormap_url(layer)
    meta.setdefault("colormaps", {})[layer] = url
    if not url:
        return None
    try:
        x = ET.fromstring(get(url, 60))
    except Exception as e:  # noqa: BLE001
        meta["notes"].append(f"colormap {url}: {e}")
        return None
    out = []
    for e in x.iter():
        if e.tag.endswith("ColorMapEntry") and e.get("rgb") and e.get("value") and e.get("transparent", "false") != "true":
            nums = re.findall(r"-?\d+\.?\d*", e.get("value"))
            if nums:
                rgb = tuple(int(c) for c in e.get("rgb").split(","))
                out.append((rgb, float(np.mean([float(n) for n in nums[:2]]))))
    return out or None


def polar_caps(day: dt.date) -> tuple[np.ndarray, np.ndarray] | None:
    """Brightness temperature (K) for the whole globe from the polar orbiters (NaN = no data), combining the
    layers that work. Data from today if available, else yesterday."""
    acc = np.full((H_BIG, W_BIG), np.nan, np.float32)
    used = []
    for d in (day, day - dt.timedelta(days=1)):
        for layer in GIBS_LAYERS:
            cmap = gibs_colormap(layer)
            if not cmap:
                continue
            url = ("https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0"
                   f"&LAYERS={layer}&STYLES=&CRS=EPSG:4326&BBOX=-90,-180,90,180&WIDTH={W_BIG}&HEIGHT={H_BIG}"
                   f"&FORMAT=image/png&TRANSPARENT=TRUE&TIME={d.isoformat()}")
            try:
                im = np.asarray(Image.open(io.BytesIO(get(url, 180))).convert("RGBA")).astype(np.int32)
            except Exception as e:  # noqa: BLE001
                meta["notes"].append(f"GIBS {layer} {d}: {e}")
                continue
            ok = im[..., 3] > 0
            if ok.sum() < 1000:
                meta["notes"].append(f"GIBS {layer} {d}: empty")
                continue
            cols = np.array([c for c, _ in cmap], np.int32)
            vals = np.array([v for _, v in cmap], np.float32)
            px = im[..., :3][ok]
            # nearest colour in the palette → temperature
            best = np.zeros(len(px), np.int32)
            bestd = np.full(len(px), 1 << 30, np.int64)
            for i, c in enumerate(cols):
                dd = ((px - c) ** 2).sum(axis=1)
                m = dd < bestd
                best[m], bestd[m] = i, dd[m]
            t = np.full((H_BIG, W_BIG), np.nan, np.float32)
            t[ok] = vals[best]
            if np.nanmax(t) < 150:  # palette in °C
                t += 273.15
            fillm = np.isnan(acc) & np.isfinite(t)
            acc[fillm] = t[fillm]
            used.append(f"{layer}@{d}")
        if used:
            break
    meta["gibs_used"] = used
    if not used:
        return None
    return acc, np.isfinite(acc)


# ---------------------------------------------------------------------------------------------------------------
EDGE = None  # weight of the geostationary data by latitude (set in main)
USE_POLAR = False


def save(cover: np.ndarray, path: str, W: int, H: int, weight: np.ndarray | None = None) -> None:
    alpha = np.where(np.isfinite(cover), 255.0, 0.0)
    w = weight if weight is not None else EDGE
    if w is not None and w.shape[0] == cover.shape[0]:
        alpha = alpha * w  # soft hand-over to the website's own clouds where there is no real data
    img = Image.fromarray(np.stack([
        np.nan_to_num(cover * 255, nan=0).astype(np.uint8),
        alpha.astype(np.uint8)], -1), "LA").resize((W, H), Image.BILINEAR)
    img.convert("RGBA").save(path, "WEBP", quality=82, method=6)


def save_ir(t_k: np.ndarray, path: str) -> None:
    """(Dec 26, Kawnna's Earth "Infrared" view) the newest hour's real infrared picture itself: brightness temperature
    from 330 K (hot ground, black) to 180 K (the coldest cloud tops, white), 8 bits (0.6 K a step); alpha = real data
    (the geostationary view ends near 70° N/S). The website colours it."""
    with np.errstate(all="ignore"):
        v = np.clip((330.0 - t_k) / 150.0, 0.0, 1.0)
    ok = np.isfinite(t_k)
    alpha = np.where(ok, 255.0, 0.0) * (EDGE if EDGE is not None and EDGE.shape[0] == t_k.shape[0] else 1.0)
    img = Image.fromarray(np.stack([np.nan_to_num(v * 255, nan=0).astype(np.uint8), alpha.astype(np.uint8)], -1), "LA")
    img.convert("RGBA").save(path, "WEBP", quality=92, method=6)


def main() -> None:
    os.makedirs(f"{OUT}/frames", exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    hours = list_hours(now)
    meta["hours_found"] = len(hours)
    polar = None
    try:
        # Off (Dec 10): NASA's daily polar composite works (from this date) but is a patchwork of satellite passes
        # taken hours apart, which shows as rectangular seams near the poles; the website's own clouds look better
        # there. Set USE_POLAR = True to bring it back.
        if USE_POLAR:
            polar = polar_caps(now.date())
    except Exception:  # noqa: BLE001
        meta["notes"].append("polar: " + traceback.format_exc()[-400:])
    lat_out = 90.0 - (np.arange(H_BIG) + 0.5) * 180.0 / H_BIG
    pw = np.clip((np.abs(lat_out) - 55.0) / 10.0, 0.0, 1.0)[:, None]  # polar orbiters take over from 55° to 65°
    # The geostationary view ends near 72°, with blocky edges: fade its weight out from 66° to 71°.
    global EDGE
    EDGE = np.clip((71.0 - np.abs(lat_out)) / 5.0, 0.0, 1.0)[:, None]
    weight = None
    if polar is not None:
        # Polar ice is colder than open sea at the same latitude: compare each place with the warmest spot around
        # it (about 4°) instead, so the ice sheets of Antarctica and Greenland are not taken for cloud.
        with np.errstate(all="ignore"):
            pclear = max_filter(polar[0], 24)
        pcov = cover_from_ir(polar[0], True, pclear)
        # Full weight wherever the polar orbiters have data; elsewhere the geostationary fade (EDGE).
        weight = np.where(np.isfinite(pcov), 1.0, np.broadcast_to(EDGE, pcov.shape))
        meta["polar_share"] = float(np.isfinite(pcov)[np.abs(lat_out) > 71].mean())
    frames = []
    temps: list[tuple[dt.datetime, np.ndarray]] = []
    for i, (t, key) in enumerate(hours):
        try:
            vars_ = read_nc(get(f"{BUCKET}/{key}", 300))
            if i == len(hours) - 1:
                meta["nc_structure"] = describe(vars_)
            vname, img, attrs, lat, lon = pick(vars_)
            if i == len(hours) - 1:
                meta["grid"] = grid_check(lat, lon)
            units = str(attrs.get("units", "")).lower()
            if "0-255" in str(attrs.get("long_name", "")) or np.nanmax(img) <= 255.5:
                # 255 (and 0) mark gaps between the satellites' views in this product, not cloud: no data there.
                img = np.where((img >= 254.5) | (img <= 0.5), np.nan, img)
                if "dqf" in vars_ and i == len(hours) - 1:
                    q = np.squeeze(vars_["dqf"][0])
                    u, c = np.unique(q, return_counts=True)
                    meta["dqf_counts"] = {str(int(a)): int(b) for a, b in zip(u, c)}
                # GMGSI stores infrared as a 0–255 picture scale ("BRIT", brighter = colder), not kelvin:
                # T = 418 − B (B ≤ 176, T ≥ 242 K); T = 330 − B/2 (B > 176). Convert to kelvin.
                img = np.where(img <= 176, 418.0 - img, 330.0 - img / 2.0).astype(np.float32)
                kelvin = True
            else:
                kelvin = units in ("k", "kelvin") or (np.nanmedian(img) > 150 and np.nanmax(img) < 350)
            temps.append((t, to_equirect(img, lat, lon, W_BIG, H_BIG)))
            meta["image_variable"] = vname
            meta["kelvin"] = bool(kelvin)
        except Exception:  # noqa: BLE001
            meta["notes"].append(f"{key}: " + traceback.format_exc()[-600:])
    stack = np.stack([e for _, e in temps]) if temps else None
    for i, (t, eq) in enumerate(temps):
        name = t.strftime("%Y%m%d%H")
        try:
            # Clear-sky temperature here and now: the warmest of the hours around this one (±4 h, so deserts that
            # cool at night are compared with night-time ground, not with the afternoon), and of ~2° around.
            with np.errstate(all="ignore"):
                warm = np.nanmax(stack[max(0, i - 4): i + 5], axis=0)
            clear = max_filter(warm, 12)
            cov = cover_from_ir(eq, True, clear)
            cov = np.where(EDGE > 0.0, cov, np.nan)
            if polar is not None:
                both = np.isfinite(cov) & np.isfinite(pcov)
                mix = np.where(both, cov * (1 - pw) + pcov * pw, np.where(np.isfinite(cov), cov, pcov))
                cov = np.where(np.isfinite(cov) | np.isfinite(pcov), mix, np.nan)
            save(cov, f"{OUT}/frames/{name}.webp", W_LOOP, H_LOOP, weight)
            frames.append({"t": t.strftime("%Y-%m-%dT%H:00Z"), "file": f"frames/{name}.webp"})
            if i == len(temps) - 1:
                save(cov, f"{OUT}/latest.webp", W_BIG, H_BIG, weight)
        except Exception:  # noqa: BLE001
            meta["notes"].append(f"{name}: " + traceback.format_exc()[-600:])
    ir = None
    if temps:
        try:
            save_ir(temps[-1][1], f"{OUT}/ir_latest.webp")
            ir = {"t": temps[-1][0].strftime("%Y-%m-%dT%H:00Z"), "file": "ir_latest.webp", "kelvin": [330, 180]}
        except Exception:  # noqa: BLE001
            meta["notes"].append("ir: " + traceback.format_exc()[-600:])
    manifest = {
        "updated": meta["run"],
        "latest": frames[-1]["t"] if frames else None,
        "frames": frames,
        "ir": ir,
        "credit": "Clouds: NOAA/NESDIS GMGSI (NOAA Open Data Dissemination)" + ("; polar caps: NASA GIBS, part of EOSDIS." if meta.get("gibs_used") else "."),
    }
    with open(f"{OUT}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    with open(f"{OUT}/meta.json", "w") as f:
        json.dump(meta, f, indent=1, default=str)
    print(json.dumps({"frames": len(frames), "notes": meta["notes"][:5]}, indent=1))


if __name__ == "__main__":
    main()
