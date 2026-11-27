from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import threading
import uuid
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
DEFAULT_DATA_ROOT = os.path.join(PROJECT_ROOT, "data_unpacked")
DEFAULT_RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
DEFAULT_ANNOTATIONS = os.path.join(HERE, "data", "annotations.csv")
DEFAULT_CACHE_DIR = os.path.join(HERE, "data", "cache")
DEFAULT_EXPORT_DIR = os.path.join(HERE, "exports")

TEAM_DIRNAME = "team_19076_2026-03_2026-05_classes"
GLOBAL_DIRNAME = "classes_final_global"
REFERENCE_SUBDIR = ("Przygotowane_zbiory", "hit-images")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}

FRAME_RGB = (255, 200, 200)
FRAME_MIN_PX = 20  # ten sam próg co w infer_credo.py
# progi reżimów jak na rys. 05 w raporcie
FAINT_MAX = 40
BRIGHT_MEAN = 50

LABELS_4 = ["dots", "tracks", "worms", "artefacts"]
LABEL_SIGNAL = "signal"
LABEL_UNCERTAIN = "uncertain"
ALL_LABELS = LABELS_4 + [LABEL_SIGNAL, LABEL_UNCERTAIN]
SIGNAL_LABELS = {"dots", "tracks", "worms", LABEL_SIGNAL}
TASK_MODES = OrderedDict([
    ("4class", set(LABELS_4) | {LABEL_UNCERTAIN}),
    ("binary", {"artefacts", LABEL_SIGNAL, LABEL_UNCERTAIN}),
])
LABEL_TITLES = OrderedDict([
    ("dots", "Dot"), ("tracks", "Track"), ("worms", "Worm"), ("artefacts", "Artefakt"),
    ("signal", "Sygnał (bez podtypu)"), ("uncertain", "Niepewny / pominięty"),
])
TAGS = OrderedDict([
    ("ui_frame", "ramka UI"), ("bright_bg", "jasne tło"),
    ("very_faint", "bardzo słaby"), ("multi_track", "wielokrotny ślad"),
])
VIEWS = OrderedDict([
    ("orig", "Oryginał"), ("stretch", "Auto-kontrast"), ("log", "Skala log"), ("neg", "Negatyw"),
])
REGIMES = OrderedDict([
    ("all", "wszystkie"),
    ("faint", "bardzo słabe (max < 40)"),
    ("bright", "jasne tło (średnia > 50)"),
    ("typical", "typowe"),
    ("frame", "z wykrytą ramką UI"),
])
PRED_CLASSES = ["artefacts", "dots", "tracks", "worms"]

STATS_VERSION = 1
STATS_FIELDS = ["width", "height", "img_mode", "gray_min", "gray_median", "gray_max", "gray_mean", "frame_px"]


def binary_of(label: str) -> str:
    if label == "artefacts":
        return "artefact"
    if label in SIGNAL_LABELS:
        return "signal"
    return "uncertain"


def regime_of(gray_max, gray_mean) -> str:
    if gray_max is None:
        return "unknown"
    if gray_max < FAINT_MAX:
        return "faint"
    if gray_mean > BRIGHT_MEAN:
        return "bright"
    return "typical"


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _posix(p: str) -> str:
    return p.replace("\\", "/")


def _seed_int(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


_ANNOTATOR_RE = re.compile(r"^[\w.\- ]{1,40}$", re.UNICODE)


def clean_annotator(name) -> str:
    if not isinstance(name, str):
        return ""
    name = " ".join(name.strip().split())
    return name if _ANNOTATOR_RE.match(name) else ""


def pil_to_rgb(im: Image.Image) -> np.ndarray:
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        black = Image.new("RGBA", im.size, (0, 0, 0, 255))
        im = Image.alpha_composite(black, im)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_rgb(path: str):
    with Image.open(path) as im:
        im.load()
        mode = im.mode
        rgb = pil_to_rgb(im)
    return rgb, mode


def gray_of(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(rgb, "RGB").convert("L"))


def frame_mask(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0] == FRAME_RGB[0]) & (rgb[..., 1] == FRAME_RGB[1]) & (rgb[..., 2] == FRAME_RGB[2])


def compute_image_stats(path: str):
    try:
        rgb, mode = load_rgb(path)
        g = gray_of(rgb)
        h, w = g.shape
        return [int(w), int(h), mode, int(g.min()), float(np.median(g)), int(g.max()),
                round(float(g.mean()), 4), int(frame_mask(rgb).sum())]
    except Exception:
        return None


def fill_masked(img: np.ndarray, mask: np.ndarray, max_iter: int = 128) -> np.ndarray:
    out = img.astype(np.float32).copy()
    known = ~mask
    if known.all():
        return out
    if not known.any():
        out[:] = 0
        return out
    h, w = mask.shape
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)]
    for _ in range(max_iter):
        if known.all():
            break
        kf = known.astype(np.float32)
        pv = np.pad(out * kf[..., None], ((1, 1), (1, 1), (0, 0)))
        pk = np.pad(kf, 1)
        s = np.zeros_like(out)
        c = np.zeros((h, w), np.float32)
        for dy, dx in shifts:
            s += pv[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            c += pk[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        new = (~known) & (c > 0)
        if not new.any():
            break
        out[new] = s[new] / c[new][:, None]
        known = known | new
    return out


def render_preview(rgb: np.ndarray, view: str = "orig", hide_frame: bool = False) -> np.ndarray:
    if view not in VIEWS:
        raise ValueError(f"nieznany tryb podglądu: {view}")
    mask = frame_mask(rgb)
    has_frame = bool(mask.any())
    work = rgb.astype(np.float32)
    if hide_frame and has_frame:
        work = fill_masked(work, mask)
    if view == "orig":
        out = work
    else:
        # min/max liczone bez pikseli ramki
        valid = ~mask if (has_frame and not hide_frame) else np.ones(mask.shape, bool)
        vals = work[valid] if valid.any() else work.reshape(-1, 3)
        lo, hi = float(vals.min()), float(vals.max())
        span = max(hi - lo, 1.0)
        if view == "log":
            out = np.log1p(np.clip(work - lo, 0, None)) / math.log1p(span) * 255.0
        else:
            out = (work - lo) / span * 255.0
        out = np.clip(out, 0, 255)
        if view == "neg":
            out = 255.0 - out
        if has_frame and not hide_frame:
            out[mask] = FRAME_RGB
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(buf, "PNG", optimize=False)
    return buf.getvalue()


def scan_images(root: str):
    out = []
    stack = [root]
    while stack:
        d = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if e.name.startswith("."):
                continue
            try:
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
                elif e.is_file(follow_symlinks=False) and os.path.splitext(e.name)[1].lower() in IMAGE_EXTS:
                    st = e.stat()
                    out.append((_posix(os.path.relpath(e.path, root)), e.path, st.st_size, st.st_mtime_ns))
            except OSError:
                continue
    out.sort()
    return out


class Source:
    def __init__(self, key, title, root, kind, description=""):
        self.key = key
        self.title = title
        self.root = os.path.abspath(root)
        self.kind = kind
        self.description = description
        self.items = []
        self.by_id = {}
        self.broken = []
        self.meta_csv = {}

    def folders(self):
        return sorted(Counter(it["folder"] for it in self.items).items())

    def years(self):
        return sorted(Counter(it["year"] for it in self.items if it["year"]).items())

    def regimes(self):
        c = Counter(it["regime"] for it in self.items)
        out = [{"key": "all", "label": REGIMES["all"], "n": len(self.items)}]
        for k in ("faint", "bright", "typical"):
            out.append({"key": k, "label": REGIMES[k], "n": c.get(k, 0)})
        out.append({"key": "frame", "label": REGIMES["frame"], "n": sum(1 for it in self.items if it["has_frame"])})
        return out


class Catalog:
    def __init__(self, data_root=DEFAULT_DATA_ROOT, extra_dirs=(), results_dir=DEFAULT_RESULTS_DIR,
                 cache_dir=DEFAULT_CACHE_DIR, include_builtin=True, workers=None, log=print):
        self.data_root = os.path.abspath(data_root) if data_root else None
        self.extra_dirs = [os.path.abspath(d) for d in extra_dirs]
        self.results_dir = results_dir
        self.cache_dir = cache_dir
        self.include_builtin = include_builtin
        self.workers = workers if workers is not None else min(8, os.cpu_count() or 1)
        self.log = log or (lambda *a, **k: None)
        self.sources = OrderedDict()
        self.by_id = {}
        self.predictions = {}
        self.prediction_files = []
        self.reference = OrderedDict()
        self.ref_by_id = {}
        self._lock = threading.Lock()
        self._order_cache = OrderedDict()
        self._rank_cache = OrderedDict()
        self._filter_cache = OrderedDict()
        self._preview_cache = OrderedDict()

    def build(self):
        if self.include_builtin and self.data_root and os.path.isdir(self.data_root):
            team = os.path.join(self.data_root, TEAM_DIRNAME)
            if os.path.isdir(team):
                self._add_source(Source("team_19076", "credo_edu · team_19076", team, "team",
                                        "Nowa aplikacja credo_edu (marzec–maj 2026), 64×64, bez etykiet ML. Foldery class_* to grupy z "
                                        "aplikacji, nie klasy fizyczne."))
            glob_root = os.path.join(self.data_root, GLOBAL_DIRNAME)
            if os.path.isdir(glob_root):
                src = Source("global", "classes_final_global (2018–2026)", glob_root, "global",
                             "Paczka wieloletnia; rok z final_assignments.csv (source_year). Foldery = final_class "
                             "z klasteryzacji, nie etykiety ML.")
                src.meta_csv = self._read_final_assignments(glob_root)
                self._add_source(src)
        used = set(self.sources)
        for d in self.extra_dirs:
            if not os.path.isdir(d):
                raise FileNotFoundError(f"--dir: katalog nie istnieje: {d}")
            base = re.sub(r"[^\w.-]+", "_", os.path.basename(d.rstrip("\\/")) or "dir")
            key = f"dir_{base}"
            i = 2
            while key in used:
                key = f"dir_{base}_{i}"
                i += 1
            used.add(key)
            self._add_source(Source(key, f"Katalog: {os.path.basename(d) or d}", d, "custom", d))
        for src in self.sources.values():
            self._index(src)
        self._load_predictions()
        self._load_reference()
        return self

    def _add_source(self, src):
        self.sources[src.key] = src

    @staticmethod
    def _read_final_assignments(root):
        p = os.path.join(root, "final_assignments.csv")
        if not os.path.exists(p):
            return {}
        out = {}
        with open(p, newline="", encoding="utf-8-sig") as f:
            sample = f.read(4096)
            f.seek(0)
            delim = ";" if sample.count(";") >= sample.count(",") else ","
            for r in csv.DictReader(f, delimiter=delim):
                si = r.get("source_image") or r.get("filename") or ""
                fn = si.replace("\\", "/").split("/")[-1]
                if fn:
                    out[fn] = r
        return out

    def _cache_path(self, src):
        h = hashlib.sha1(src.root.lower().encode("utf-8")).hexdigest()[:10]
        return os.path.join(self.cache_dir, f"stats_{src.key}_{h}.json")

    def _index(self, src):
        files = scan_images(src.root)
        cache = {}
        cp = self._cache_path(src) if self.cache_dir else None
        if cp and os.path.exists(cp):
            try:
                with open(cp, encoding="utf-8") as f:
                    c = json.load(f)
                if c.get("version") == STATS_VERSION:
                    cache = c.get("files", {})
            except (OSError, ValueError):
                cache = {}
        stats, todo = {}, []
        for rel, full, size, mtime in files:
            hit = cache.get(rel)
            if hit and hit[0] == size and hit[1] == mtime:
                stats[rel] = hit[2]
            else:
                todo.append((rel, full, size, mtime))
        if todo:
            self.log(f"[CREDO Zoo] {src.key}: liczę statystyki jasności dla {len(todo)} z {len(files)} obrazów…")
            paths = [t[1] for t in todo]
            res = None
            if len(paths) >= 400 and self.workers > 1 and _can_spawn_workers():
                try:
                    with ProcessPoolExecutor(max_workers=self.workers) as ex:
                        res = list(ex.map(compute_image_stats, paths, chunksize=128))
                except Exception as e:
                    self.log(f"[CREDO Zoo] pula procesów niedostępna ({e.__class__.__name__}) - liczę sekwencyjnie")
                    res = None
            if res is None:
                res = [compute_image_stats(p) for p in paths]
            for (rel, full, size, mtime), r in zip(todo, res):
                stats[rel] = r
                cache[rel] = [size, mtime, r]
            if cp:
                live = {rel for rel, *_ in files}
                cache = {k: v for k, v in cache.items() if k in live}
                try:
                    os.makedirs(os.path.dirname(cp), exist_ok=True)
                    tmp = cp + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump({"version": STATS_VERSION, "root": src.root, "files": cache}, f)
                    os.replace(tmp, cp)
                except OSError as e:
                    self.log(f"[CREDO Zoo] nie udało się zapisać cache ({e}) - działam dalej bez cache")
        src.items, src.by_id, src.broken = [], {}, []
        for rel, full, size, mtime in files:
            st = stats.get(rel)
            if st is None:
                src.broken.append(rel)
                continue
            it = self._make_item(src, rel, full, st)
            src.items.append(it)
            src.by_id[it["id"]] = it
            self.by_id[it["id"]] = it
        self.log(f"[CREDO Zoo] {src.key}: {len(src.items)} obrazów"
                 + (f", {len(src.broken)} nieczytelnych pominięto" if src.broken else ""))

    def _make_item(self, src, rel, full, st):
        parts = rel.split("/")
        folder = "/".join(parts[:-1]) if len(parts) > 1 else "."
        filename = parts[-1]
        meta = src.meta_csv.get(filename, {}) if src.meta_csv else {}
        w, h, mode, gmin, gmed, gmax, gmean, fpx = st
        data_rel = ""
        if self.data_root:
            try:
                r = os.path.relpath(full, self.data_root)
                if not r.startswith(".."):
                    data_rel = _posix(r)
            except ValueError:
                data_rel = ""
        return {
            "id": f"{src.key}/{rel}", "source": src.key, "relpath": rel, "path": full,
            "data_rel": data_rel, "folder": folder, "filename": filename,
            "year": str(meta.get("source_year", "") or ""), "final_class": str(meta.get("final_class", "") or ""),
            "signal_kind": str(meta.get("signal_kind", "") or ""),
            "width": w, "height": h, "img_mode": mode,
            "gray_min": gmin, "gray_median": gmed, "gray_max": gmax, "gray_mean": gmean,
            "frame_px": fpx, "has_frame": fpx >= FRAME_MIN_PX, "regime": regime_of(gmax, gmean),
        }

    def _load_predictions(self):
        self.predictions, self.prediction_files = {}, []
        d = self.results_dir
        if not d or not os.path.isdir(d):
            return
        for fn in sorted(os.listdir(d)):
            if not (fn.startswith("pred_") and fn.endswith(".csv")):
                continue
            p = os.path.join(d, fn)
            n = 0
            try:
                with open(p, newline="", encoding="utf-8-sig") as f:
                    rd = csv.DictReader(f)
                    if not rd.fieldnames or "relpath" not in rd.fieldnames or "pred_center_crop" not in rd.fieldnames:
                        continue
                    for r in rd:
                        rec = {"pred": r.get("pred_center_crop", ""), "file": fn}
                        for k_src, k_dst in (("conf_center_crop", "conf"), ("p_signal_center_crop", "p_signal"),
                                             ("pred_noframe", "pred_noframe"), ("conf_noframe", "conf_noframe"),
                                             ("p_signal_noframe", "p_signal_noframe")):
                            v = r.get(k_src)
                            if v not in (None, ""):
                                rec[k_dst] = v if k_dst == "pred_noframe" else _to_float(v)
                        probs = {c: _to_float(r.get(f"p_{c}_center_crop")) for c in PRED_CLASSES
                                 if r.get(f"p_{c}_center_crop") not in (None, "")}
                        if probs:
                            rec["probs"] = probs
                        self.predictions[_posix(r["relpath"])] = rec
                        n += 1
            except (OSError, csv.Error, KeyError) as e:
                self.log(f"[CREDO Zoo] pominięto {fn}: {e}")
                continue
            if n:
                self.prediction_files.append({"file": fn, "n": n})

    def _load_reference(self):
        self.reference, self.ref_by_id = OrderedDict(), {}
        if not self.data_root:
            return
        root = os.path.join(self.data_root, *REFERENCE_SUBDIR)
        if not os.path.isdir(root):
            return
        for cls in LABELS_4:
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                continue
            files = sorted(f for f in os.listdir(d) if f.lower().endswith(".png"))
            self.reference[cls] = files
            for f in files:
                self.ref_by_id[f"ref/{cls}/{f}"] = os.path.join(d, f)

    def get(self, image_id):
        return self.by_id.get(image_id)

    def path_of(self, image_id):
        it = self.by_id.get(image_id)
        if it:
            return it["path"]
        return self.ref_by_id.get(image_id)

    def prediction_for(self, image_id):
        it = self.by_id.get(image_id)
        if not it or not it["data_rel"]:
            return None
        return self.predictions.get(it["data_rel"])

    def n_predictions(self, source_key):
        src = self.sources.get(source_key)
        if not src:
            return 0
        return sum(1 for it in src.items if it["data_rel"] in self.predictions)

    @staticmethod
    def _norm_filters(folder="", regime="all", year=""):
        return (folder or "", regime if regime in REGIMES else "all", str(year or ""))

    def filtered_ids(self, source, folder="", regime="all", year=""):
        src = self.sources[source]
        folder, regime, year = self._norm_filters(folder, regime, year)
        key = (source, folder, regime, year)
        with self._lock:
            hit = self._filter_cache.get(key)
            if hit is not None:
                self._filter_cache.move_to_end(key)
                return hit
        out = []
        for it in src.items:
            if folder and it["folder"] != folder:
                continue
            if year and it["year"] != year:
                continue
            if regime == "frame":
                if not it["has_frame"]:
                    continue
            elif regime != "all" and it["regime"] != regime:
                continue
            out.append(it["id"])
        with self._lock:
            self._filter_cache[key] = out
            while len(self._filter_cache) > 64:
                self._filter_cache.popitem(last=False)
        return out

    def _ranks(self, source, seed):
        key = (source, seed)
        with self._lock:
            hit = self._rank_cache.get(key)
            if hit is not None:
                return hit
        ids = [it["id"] for it in self.sources[source].items]
        rng = random.Random(_seed_int("credo-zoo", source, seed))
        rng.shuffle(ids)
        ranks = {i: k for k, i in enumerate(ids)}
        with self._lock:
            self._rank_cache[key] = ranks
            while len(self._rank_cache) > 16:
                self._rank_cache.popitem(last=False)
        return ranks

    def ordered_ids(self, source, folder="", regime="all", year="", order="random", seed="credo"):
        folder, regime, year = self._norm_filters(folder, regime, year)
        order = "sequential" if order == "sequential" else "random"
        seed = str(seed)
        key = (source, folder, regime, year, order, seed if order == "random" else "")
        with self._lock:
            hit = self._order_cache.get(key)
            if hit is not None:
                self._order_cache.move_to_end(key)
                return hit
        ids = self.filtered_ids(source, folder, regime, year)
        if order == "random":
            ranks = self._ranks(source, seed)
            ids = sorted(ids, key=ranks.__getitem__)
        with self._lock:
            self._order_cache[key] = ids
            while len(self._order_cache) > 32:
                self._order_cache.popitem(last=False)
        return ids

    def next_items(self, source, labeled: set, folder="", regime="all", year="", order="random", seed="credo",
                   count=1, exclude=()):
        ids = self.ordered_ids(source, folder, regime, year, order, seed)
        excl = set(exclude)
        out = []
        done = 0
        for pos, i in enumerate(ids):
            if i in labeled:
                done += 1
                continue
            if len(out) < count and i not in excl:
                out.append((pos + 1, i))
        return {"items": [dict(self.public_info(self.by_id[i]), position=p) for p, i in out],
                "total": len(ids), "done": done, "remaining": len(ids) - done}

    def public_info(self, it):
        keys = ("id", "source", "relpath", "folder", "filename", "year", "final_class", "signal_kind",
                "width", "height", "img_mode", "gray_min", "gray_median", "gray_max", "gray_mean",
                "frame_px", "has_frame", "regime")
        d = {k: it[k] for k in keys}
        d["regime_label"] = REGIMES.get(it["regime"], it["regime"])
        d["source_title"] = self.sources[it["source"]].title
        d["has_prediction"] = bool(it["data_rel"] and it["data_rel"] in self.predictions)
        return d

    def preview_png(self, image_id, view="orig", hide_frame=False):
        key = (image_id, view, bool(hide_frame))
        with self._lock:
            hit = self._preview_cache.get(key)
            if hit is not None:
                self._preview_cache.move_to_end(key)
                return hit
        path = self.path_of(image_id)
        if path is None:
            raise KeyError(image_id)
        rgb, _ = load_rgb(path)
        data = png_bytes(render_preview(rgb, view, hide_frame))
        with self._lock:
            self._preview_cache[key] = data
            while len(self._preview_cache) > 4096:
                self._preview_cache.popitem(last=False)
        return data

    def examples(self, n=6, seed=0):
        out = OrderedDict()
        for cls, files in self.reference.items():
            rng = random.Random(_seed_int("examples", cls, seed))
            pick = rng.sample(files, min(n, len(files)))
            out[cls] = [f"ref/{cls}/{f}" for f in pick]
        return out

    def config(self):
        srcs = []
        for s in self.sources.values():
            srcs.append({
                "key": s.key, "title": s.title, "kind": s.kind, "description": s.description, "root": s.root,
                "n": len(s.items), "n_broken": len(s.broken),
                "folders": [{"name": f, "n": n} for f, n in s.folders()],
                "years": [{"year": y, "n": n} for y, n in s.years()],
                "regimes": s.regimes(), "n_predictions": self.n_predictions(s.key),
            })
        return {
            "sources": srcs,
            "labels": [{"key": k, "title": v} for k, v in LABEL_TITLES.items()],
            "task_modes": {k: sorted(v) for k, v in TASK_MODES.items()},
            "tags": [{"key": k, "title": v} for k, v in TAGS.items()],
            "views": [{"key": k, "title": v} for k, v in VIEWS.items()],
            "regimes": [{"key": k, "title": v} for k, v in REGIMES.items()],
            "prediction_files": self.prediction_files,
            "reference_available": bool(self.reference),
            "thresholds": {"faint_max": FAINT_MAX, "bright_mean": BRIGHT_MEAN, "frame_rgb": FRAME_RGB,
                           "frame_min_px": FRAME_MIN_PX},
        }


def _can_spawn_workers() -> bool:
    import sys
    main = sys.modules.get("__main__")
    f = getattr(main, "__file__", None)
    return bool(f) and os.path.isfile(f)


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


ANNOTATION_FIELDS = [
    "annotation_id", "timestamp", "annotator", "session", "source", "image_id", "path", "folder", "year",
    "label", "binary_label", "task_mode", "tags", "view", "hide_frame", "ai_revealed", "order", "seed",
    "width", "height", "img_mode", "gray_min", "gray_median", "gray_max", "gray_mean", "frame_px", "regime",
]


class AnnotationWriteError(RuntimeError):
    pass


def read_annotations(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{k: (r.get(k) or "") for k in ANNOTATION_FIELDS} for r in csv.DictReader(f)]


def portable_path(full, project_root=PROJECT_ROOT):
    try:
        r = os.path.relpath(full, project_root)
        if not r.startswith(".."):
            return _posix(r)
    except ValueError:
        pass
    return _posix(os.path.abspath(full))


def resolve_path(p, project_root=PROJECT_ROOT):
    return p if os.path.isabs(p) else os.path.join(project_root, *p.split("/"))


class AnnotationStore:
    def __init__(self, path=DEFAULT_ANNOTATIONS):
        self.path = os.path.abspath(path)
        self._lock = threading.RLock()
        self.rows = []
        self._load()

    def _load(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.exists(self.path) or os.path.getsize(self.path) == 0:
            self._write_all([])
            self.rows = []
            return
        with open(self.path, newline="", encoding="utf-8-sig") as f:
            rd = csv.DictReader(f)
            header = rd.fieldnames or []
            rows = [{k: (r.get(k) or "") for k in ANNOTATION_FIELDS} for r in rd]
        if header != ANNOTATION_FIELDS:
            stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            shutil.copy2(self.path, self.path + f".bak-{stamp}")
            self._write_all(rows)
        self.rows = rows

    def _write_all(self, rows):
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, ANNOTATION_FIELDS)
                w.writeheader()
                w.writerows(rows)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except OSError as e:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise AnnotationWriteError(
                f"Nie można zapisać {self.path} ({e}). Czy plik jest otwarty w innym programie (np. Excel)?") from e

    def _append(self, row):
        try:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, ANNOTATION_FIELDS).writerow(row)
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:
            raise AnnotationWriteError(
                f"Nie można dopisać do {self.path} ({e}). Czy plik jest otwarty w innym programie (np. Excel)?") from e

    def add(self, row):
        row = {k: ("" if row.get(k) is None else str(row.get(k))) for k in ANNOTATION_FIELDS}
        with self._lock:
            idx = next((i for i, r in enumerate(self.rows)
                        if r["annotator"] == row["annotator"] and r["image_id"] == row["image_id"]), None)
            if idx is None:
                self._append(row)
                self.rows.append(row)
                return row, False
            new_rows = self.rows[:idx] + self.rows[idx + 1:] + [row]
            self._write_all(new_rows)
            self.rows = new_rows
            return row, True

    def undo(self, annotator):
        with self._lock:
            idx = next((i for i in range(len(self.rows) - 1, -1, -1) if self.rows[i]["annotator"] == annotator), None)
            if idx is None:
                return None
            removed = self.rows[idx]
            new_rows = self.rows[:idx] + self.rows[idx + 1:]
            self._write_all(new_rows)
            self.rows = new_rows
            return removed

    def purge(self, annotator):
        with self._lock:
            keep = [r for r in self.rows if r["annotator"] != annotator]
            n = len(self.rows) - len(keep)
            if n:
                self._write_all(keep)
                self.rows = keep
            return n

    def recent(self, annotator, n=5):
        with self._lock:
            out = [r for r in reversed(self.rows) if r["annotator"] == annotator]
        return out[:n]

    def labeled_ids(self, annotator):
        with self._lock:
            return {r["image_id"] for r in self.rows if r["annotator"] == annotator}

    def snapshot(self):
        with self._lock:
            return list(self.rows)

    def annotators(self):
        with self._lock:
            return sorted(Counter(r["annotator"] for r in self.rows).items())


def make_annotation_row(item, annotator, label, task_mode, tags=(), view="orig", hide_frame=False,
                        ai_revealed=False, order="", seed="", session="", project_root=PROJECT_ROOT):
    if task_mode not in TASK_MODES:
        raise ValueError(f"nieznany tryb zadania: {task_mode}")
    if label not in TASK_MODES[task_mode]:
        raise ValueError(f"etykieta '{label}' niedozwolona w trybie {task_mode}")
    tags = [t for t in tags if t in TAGS]
    return {
        "annotation_id": uuid.uuid4().hex[:12], "timestamp": now_iso(), "annotator": annotator,
        "session": session, "source": item["source"], "image_id": item["id"],
        "path": portable_path(item["path"], project_root), "folder": item["folder"], "year": item["year"],
        "label": label, "binary_label": binary_of(label), "task_mode": task_mode, "tags": ";".join(tags),
        "view": view if view in VIEWS else "orig", "hide_frame": int(bool(hide_frame)),
        "ai_revealed": int(bool(ai_revealed)), "order": order, "seed": seed,
        "width": item["width"], "height": item["height"], "img_mode": item["img_mode"],
        "gray_min": item["gray_min"], "gray_median": item["gray_median"], "gray_max": item["gray_max"],
        "gray_mean": item["gray_mean"], "frame_px": item["frame_px"], "regime": item["regime"],
    }


def wilson(k, n, z=1.96):
    if n <= 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def summarize(rows):
    counts = Counter(r["label"] for r in rows)
    decisive = sum(v for k, v in counts.items() if k != LABEL_UNCERTAIN)
    art = counts.get("artefacts", 0)
    lo, hi = wilson(art, decisive)
    return {
        "n": len(rows), "n_images": len({r["image_id"] for r in rows}),
        "counts": {k: counts.get(k, 0) for k in ALL_LABELS},
        "decisive": decisive, "artefacts": art, "signal": decisive - art,
        "artefact_frac": (art / decisive) if decisive else None, "ci95": [lo, hi],
        "annotators": len({r["annotator"] for r in rows}),
    }


def ai_compare(rows, catalog):
    n = agree = ai_art = hum_art = n4 = agree4 = revealed = 0
    for r in rows:
        if r["label"] == LABEL_UNCERTAIN:
            continue
        p = catalog.prediction_for(r["image_id"])
        if not p or not p.get("pred"):
            continue
        n += 1
        h_bin = binary_of(r["label"])
        a_bin = "artefact" if p["pred"] == "artefacts" else "signal"
        agree += h_bin == a_bin
        ai_art += a_bin == "artefact"
        hum_art += h_bin == "artefact"
        revealed += r.get("ai_revealed") in ("1", 1, True)
        if r["label"] in LABELS_4:
            n4 += 1
            agree4 += r["label"] == p["pred"]
    return {
        "n": n, "agree_binary": (agree / n) if n else None,
        "n4": n4, "agree_4class": (agree4 / n4) if n4 else None,
        "ai_artefact_frac": (ai_art / n) if n else None, "human_artefact_frac": (hum_art / n) if n else None,
        "n_ai_revealed": revealed,
    }


EXPORT_LAYOUTS = {
    "4class": ["artefacts", "dots", "tracks", "worms"],
    "binary": ["artefact", "signal"],
}


def _map_vote(label, layout):
    if label == LABEL_UNCERTAIN:
        return None
    if layout == "binary":
        return binary_of(label)
    return label if label in LABELS_4 else None


def _safe_name(s):
    return re.sub(r"[^\w.-]+", "_", s).strip("_") or "x"


def default_export_dir(layout, min_agree, root=DEFAULT_EXPORT_DIR, suffix=""):
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return os.path.join(root, f"{stamp}_{layout}_K{min_agree}{('_' + _safe_name(suffix)) if suffix else ''}")


def export_dataset(annotations_path=DEFAULT_ANNOTATIONS, out_dir=None, layout="4class", min_agree=1,
                   unanimous=False, sources=None, annotators=None, project_root=PROJECT_ROOT,
                   dry_run=False, overwrite=False, rows=None):
    if layout not in EXPORT_LAYOUTS:
        raise ValueError(f"layout musi być jednym z {list(EXPORT_LAYOUTS)}")
    min_agree = max(1, int(min_agree))
    if rows is None:
        rows = read_annotations(annotations_path)
    if sources:
        rows = [r for r in rows if r["source"] in set(sources)]
    if annotators:
        rows = [r for r in rows if r["annotator"] in set(annotators)]
    by_img = OrderedDict()
    for r in rows:
        by_img.setdefault(r["image_id"], OrderedDict())[r["annotator"]] = r
    if out_dir is None:
        out_dir = default_export_dir(layout, min_agree)
    out_dir = os.path.abspath(out_dir)
    if not dry_run:
        if os.path.isdir(out_dir) and os.listdir(out_dir) and not overwrite:
            raise FileExistsError(f"Katalog eksportu nie jest pusty: {out_dir}")
        for c in EXPORT_LAYOUTS[layout]:
            os.makedirs(os.path.join(out_dir, c), exist_ok=True)

    skipped = Counter()
    per_class = Counter()
    meta_rows = []
    used_names = set()
    for image_id, votes_by in by_img.items():
        votes = list(votes_by.values())
        mapped = [(_map_vote(v["label"], layout), v) for v in votes]
        decisive = [m for m, _ in mapped if m]
        if not decisive:
            only_signal = layout == "4class" and any(v["label"] == LABEL_SIGNAL for v in votes)
            skipped["only_binary_signal_votes" if only_signal else "only_uncertain"] += 1
            continue
        c = Counter(decisive).most_common()
        top, ntop = c[0]
        if len(c) > 1 and c[1][1] == ntop:
            skipped["tie"] += 1
            continue
        if unanimous and len(c) > 1:
            skipped["not_unanimous"] += 1
            continue
        if ntop < min_agree:
            skipped["below_min_agree"] += 1
            continue
        ref = votes[-1]
        src_path = resolve_path(ref["path"], project_root)
        if not os.path.exists(src_path):
            skipped["missing_file"] += 1
            continue
        rel = image_id.split("/", 1)[1] if "/" in image_id else os.path.basename(src_path)
        name = _safe_name(f"{ref['source']}__{rel.replace('/', '__')}")
        root, ext = os.path.splitext(name)
        if not ext:
            ext = os.path.splitext(src_path)[1]
        name = root + ext
        if (top, name) in used_names:
            name = f"{root}__{hashlib.sha1(image_id.encode()).hexdigest()[:8]}{ext}"
        used_names.add((top, name))
        dst_rel = f"{top}/{name}"
        if not dry_run:
            shutil.copy2(src_path, os.path.join(out_dir, top, name))
        per_class[top] += 1
        tags = sorted({t for v in votes for t in v["tags"].split(";") if t})
        meta_rows.append({
            "export_path": dst_rel, "label": top, "n_votes": len(votes), "n_decisive": len(decisive),
            "n_agree": ntop, "agree_frac": round(ntop / len(decisive), 4),
            "votes": ";".join(f"{v['annotator']}:{v['label']}" for v in votes),
            "annotators": ";".join(v["annotator"] for v in votes), "tags": ";".join(tags),
            "any_ai_revealed": int(any(v["ai_revealed"] == "1" for v in votes)),
            "source": ref["source"], "image_id": image_id, "original_path": ref["path"],
            "folder": ref["folder"], "year": ref["year"], "width": ref["width"], "height": ref["height"],
            "img_mode": ref["img_mode"], "gray_min": ref["gray_min"], "gray_median": ref["gray_median"],
            "gray_max": ref["gray_max"], "gray_mean": ref["gray_mean"], "frame_px": ref["frame_px"],
            "regime": ref["regime"], "first_timestamp": min(v["timestamp"] for v in votes),
            "last_timestamp": max(v["timestamp"] for v in votes),
        })
    summary = {
        "out_dir": out_dir, "layout": layout, "classes": EXPORT_LAYOUTS[layout], "min_agree": min_agree,
        "unanimous": bool(unanimous), "sources": sorted(sources) if sources else "all",
        "annotators": sorted(annotators) if annotators else "all", "n_annotation_rows": len(rows),
        "n_images_annotated": len(by_img), "n_exported": len(meta_rows),
        "per_class": {c: per_class.get(c, 0) for c in EXPORT_LAYOUTS[layout]},
        "skipped": dict(skipped), "created": now_iso(), "dry_run": bool(dry_run),
    }
    if not dry_run:
        meta_fields = ["export_path", "label", "n_votes", "n_decisive", "n_agree", "agree_frac", "votes",
                       "annotators", "tags", "any_ai_revealed", "source", "image_id", "original_path", "folder",
                       "year", "width", "height", "img_mode", "gray_min", "gray_median", "gray_max", "gray_mean",
                       "frame_px", "regime", "first_timestamp", "last_timestamp"]
        with open(os.path.join(out_dir, "metadata.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, meta_fields)
            w.writeheader()
            w.writerows(meta_rows)
        with open(os.path.join(out_dir, "export_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary
