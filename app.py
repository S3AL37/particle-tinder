from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import zoo_core as zc

STATIC_DIR = os.path.join(HERE, "static")
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon",
}
_STATIC_NAME = re.compile(r"^[\w.-]+$")
VERSION = "1.0"


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


def _q1(q, key, default=""):
    v = q.get(key)
    return v[0] if v else default


def _int(v, default, lo=None, hi=None):
    try:
        x = int(v)
    except (TypeError, ValueError):
        x = default
    if lo is not None:
        x = max(lo, x)
    if hi is not None:
        x = min(hi, x)
    return x


def _truthy(v):
    return str(v).lower() in ("1", "true", "yes", "on")


class ZooApp:
    def __init__(self, catalog: zc.Catalog, store: zc.AnnotationStore, export_root=zc.DEFAULT_EXPORT_DIR,
                 verbose=False):
        self.catalog = catalog
        self.store = store
        self.export_root = export_root
        self.verbose = verbose
        self.started = zc.now_iso()

    def _source(self, key):
        if key not in self.catalog.sources:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"nieznane źródło: {key!r}")
        return key

    def _item(self, image_id):
        it = self.catalog.get(image_id)
        if it is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "nieznany obraz")
        return it

    @staticmethod
    def _annotator(name, required=True):
        a = zc.clean_annotator(name or "")
        if required and not a:
            raise ApiError(HTTPStatus.BAD_REQUEST,
                           "Podaj poprawną nazwę klasyfikującego (litery, cyfry, _ . - spacja; maks. 40 znaków).")
        return a

    def _filters(self, q):
        return {"folder": _q1(q, "folder"), "regime": _q1(q, "regime", "all") or "all", "year": _q1(q, "year")}

    def _seed(self, q, annotator):
        s = _q1(q, "seed").strip()
        return s or annotator or "credo"

    def _recent(self, annotator, n=5):
        out = []
        for r in self.store.recent(annotator, n):
            it = self.catalog.get(r["image_id"])
            out.append({"annotation_id": r["annotation_id"], "timestamp": r["timestamp"], "image_id": r["image_id"],
                        "label": r["label"], "binary_label": r["binary_label"], "task_mode": r["task_mode"],
                        "tags": [t for t in r["tags"].split(";") if t], "source": r["source"],
                        "filename": it["filename"] if it else r["image_id"].split("/")[-1],
                        "available": it is not None})
        return out

    def api_config(self, q):
        cfg = self.catalog.config()
        cfg.update({"app": "CREDO Zoo", "version": VERSION, "started": self.started,
                    "annotations_path": self.store.path, "n_annotations": len(self.store.rows),
                    "annotators": [{"name": a, "n": n} for a, n in self.store.annotators()],
                    "export_root": os.path.abspath(self.export_root)})
        return cfg

    def api_next(self, q):
        source = self._source(_q1(q, "source"))
        annotator = self._annotator(_q1(q, "annotator"), required=False)
        f = self._filters(q)
        order = "sequential" if _q1(q, "order") == "sequential" else "random"
        seed = self._seed(q, annotator)
        count = _int(_q1(q, "count"), 1, 1, 20)
        labeled = self.store.labeled_ids(annotator) if annotator else set()
        res = self.catalog.next_items(source, labeled, f["folder"], f["regime"], f["year"], order, seed,
                                      count, q.get("exclude", []))
        res.update({"order": order, "seed": seed, "filters": f, "source": source})
        return res

    def api_info(self, q):
        return {"item": self.catalog.public_info(self._item(_q1(q, "id")))}

    def api_prediction(self, q):
        it = self._item(_q1(q, "id"))
        p = self.catalog.prediction_for(it["id"])
        if not p:
            return {"available": False}
        return dict(p, available=True,
                    model="best_credo_model.pt (B_D4, RGB per-image, center-crop 64→60)",
                    note="Model trenowany na starych danych CREDO; na credo_edu przesunięcie domeny zawyża artefakty.")

    def api_stats(self, q):
        source = self._source(_q1(q, "source"))
        annotator = self._annotator(_q1(q, "annotator"), required=False)
        scope = "source" if _q1(q, "scope") == "source" else "filter"
        f = self._filters(q)
        rows = [r for r in self.store.snapshot() if r["source"] == source]
        total = len(self.catalog.sources[source].items)
        if scope == "filter":
            ids = set(self.catalog.filtered_ids(source, f["folder"], f["regime"], f["year"]))
            rows = [r for r in rows if r["image_id"] in ids]
            total = len(ids)
        mine = [r for r in rows if annotator and r["annotator"] == annotator]
        out = {"source": source, "scope": scope, "filters": f, "total_images": total,
               "me": zc.summarize(mine), "team": zc.summarize(rows),
               "is_representative": scope == "source" or (f["folder"] == "" and f["regime"] == "all" and f["year"] == "")}
        if _truthy(_q1(q, "compare")):
            out["ai_me"] = zc.ai_compare(mine, self.catalog)
            out["ai_team"] = zc.ai_compare(rows, self.catalog)
        return out

    def api_recent(self, q):
        annotator = self._annotator(_q1(q, "annotator"), required=False)
        return {"items": self._recent(annotator, _int(_q1(q, "n"), 5, 1, 50)) if annotator else []}

    def api_examples(self, q):
        return {"available": bool(self.catalog.reference),
                "classes": self.catalog.examples(_int(_q1(q, "n"), 6, 1, 24), _int(_q1(q, "seed"), 0))}

    def api_health(self, q):
        return {"ok": True, "app": "CREDO Zoo", "version": VERSION, "n_annotations": len(self.store.rows)}

    def api_annotate(self, body):
        annotator = self._annotator(body.get("annotator"))
        it = self._item(body.get("image_id", ""))
        try:
            row = zc.make_annotation_row(
                it, annotator, body.get("label", ""), body.get("task_mode", "4class"),
                tags=body.get("tags") or [], view=body.get("view", "orig"), hide_frame=body.get("hide_frame"),
                ai_revealed=body.get("ai_revealed"), order=str(body.get("order", ""))[:20],
                seed=str(body.get("seed", ""))[:60], session=str(body.get("session", ""))[:40])
        except ValueError as e:
            raise ApiError(HTTPStatus.BAD_REQUEST, str(e))
        try:
            row, replaced = self.store.add(row)
        except zc.AnnotationWriteError as e:
            raise ApiError(HTTPStatus.CONFLICT, str(e))
        return {"ok": True, "annotation": row, "replaced": replaced, "recent": self._recent(annotator),
                "n_annotations": len(self.store.rows)}

    def api_undo(self, body):
        annotator = self._annotator(body.get("annotator"))
        try:
            removed = self.store.undo(annotator)
        except zc.AnnotationWriteError as e:
            raise ApiError(HTTPStatus.CONFLICT, str(e))
        item = None
        if removed:
            it = self.catalog.get(removed["image_id"])
            item = self.catalog.public_info(it) if it else None
        return {"ok": True, "removed": removed, "item": item, "recent": self._recent(annotator),
                "n_annotations": len(self.store.rows)}

    def api_export(self, body):
        layout = body.get("layout", "4class")
        if layout not in zc.EXPORT_LAYOUTS:
            raise ApiError(HTTPStatus.BAD_REQUEST, "layout: 4class albo binary")
        k = _int(body.get("min_agree"), 1, 1, 50)
        sources = [s for s in (body.get("sources") or []) if s in self.catalog.sources] or None
        annotators = [a for a in (zc.clean_annotator(x) for x in (body.get("annotators") or [])) if a] or None
        suffix = sources[0] if sources and len(sources) == 1 else ""
        out_dir = zc.default_export_dir(layout, k, self.export_root, suffix)
        try:
            summary = zc.export_dataset(self.store.path, out_dir, layout=layout, min_agree=k,
                                        unanimous=bool(body.get("unanimous")), sources=sources,
                                        annotators=annotators, rows=self.store.snapshot())
        except (OSError, ValueError) as e:
            raise ApiError(HTTPStatus.INTERNAL_SERVER_ERROR, f"Eksport nie powiódł się: {e}")
        return {"ok": True, "summary": summary}

    GET_ROUTES = {
        "/api/config": "api_config", "/api/next": "api_next", "/api/info": "api_info",
        "/api/prediction": "api_prediction", "/api/stats": "api_stats", "/api/recent": "api_recent",
        "/api/examples": "api_examples", "/api/health": "api_health",
    }
    POST_ROUTES = {"/api/annotate": "api_annotate", "/api/undo": "api_undo", "/api/export": "api_export"}


def make_handler(app: ZooApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"CREDOZoo/{VERSION}"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if app.verbose:
                super().log_message(fmt, *args)

        def _send(self, status, body: bytes, ctype, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8", {"Cache-Control": "no-store"})

        def _error(self, status, message):
            self._json({"ok": False, "error": message}, status)

        def do_GET(self):
            try:
                url = urllib.parse.urlsplit(self.path)
                path = url.path
                q = urllib.parse.parse_qs(url.query, keep_blank_values=True)
                if path in ("/", "/index.html"):
                    return self._static("index.html")
                if path == "/favicon.ico":
                    return self._static("favicon.svg")
                if path.startswith("/static/"):
                    return self._static(path[len("/static/"):])
                if path == "/api/image":
                    return self._image(q)
                name = ZooApp.GET_ROUTES.get(path)
                if not name:
                    return self._error(HTTPStatus.NOT_FOUND, "nie ma takiej ścieżki")
                return self._json(getattr(app, name)(q))
            except ApiError as e:
                return self._error(e.status, e.message)
            except Exception as e:
                traceback.print_exc()
                return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"błąd serwera: {e}")

        do_HEAD = do_GET

        def _static(self, name):
            name = urllib.parse.unquote(name)
            if not _STATIC_NAME.match(name):
                return self._error(HTTPStatus.NOT_FOUND, "nie ma takiego pliku")
            full = os.path.join(STATIC_DIR, name)
            ext = os.path.splitext(name)[1].lower()
            if ext not in STATIC_TYPES or not os.path.isfile(full):
                return self._error(HTTPStatus.NOT_FOUND, "nie ma takiego pliku")
            with open(full, "rb") as f:
                body = f.read()
            self._send(HTTPStatus.OK, body, STATIC_TYPES[ext], {"Cache-Control": "no-cache"})

        def _image(self, q):
            image_id = _q1(q, "id")
            view = _q1(q, "view", "orig") or "orig"
            if view not in zc.VIEWS:
                raise ApiError(HTTPStatus.BAD_REQUEST, "view: orig|stretch|log|neg")
            if app.catalog.path_of(image_id) is None:
                raise ApiError(HTTPStatus.NOT_FOUND, "nieznany obraz")
            try:
                data = app.catalog.preview_png(image_id, view, _truthy(_q1(q, "hide_frame", "0")))
            except (OSError, ValueError) as e:
                raise ApiError(HTTPStatus.INTERNAL_SERVER_ERROR, f"nie można odczytać obrazu: {e}")
            self._send(HTTPStatus.OK, data, "image/png", {"Cache-Control": "private, max-age=3600"})

        def do_POST(self):
            try:
                url = urllib.parse.urlsplit(self.path)
                name = ZooApp.POST_ROUTES.get(url.path)
                if not name:
                    return self._error(HTTPStatus.NOT_FOUND, "nie ma takiej ścieżki")
                origin = self.headers.get("Origin")
                if origin and urllib.parse.urlsplit(origin).netloc != self.headers.get("Host", ""):
                    return self._error(HTTPStatus.FORBIDDEN, "żądanie z obcej strony odrzucone")
                n = _int(self.headers.get("Content-Length"), 0, 0, 1_000_000)
                raw = self.rfile.read(n) if n else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, ValueError):
                    return self._error(HTTPStatus.BAD_REQUEST, "niepoprawny JSON")
                if not isinstance(body, dict):
                    return self._error(HTTPStatus.BAD_REQUEST, "oczekiwano obiektu JSON")
                return self._json(getattr(app, name)(body))
            except ApiError as e:
                return self._error(e.status, e.message)
            except Exception as e:
                traceback.print_exc()
                return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"błąd serwera: {e}")

    return Handler


def make_server(app: ZooApp, host="127.0.0.1", port=8765) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    srv.daemon_threads = True
    return srv


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="CREDO Zoo - ręczna klasyfikacja detekcji CREDO.")
    p.add_argument("--host", default="127.0.0.1", help="adres nasłuchu (domyślnie tylko ten komputer)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--data-root", default=zc.DEFAULT_DATA_ROOT, help="katalog z rozpakowanymi paczkami")
    p.add_argument("--dir", action="append", default=[], metavar="KATALOG",
                   help="dodatkowy katalog z obrazami jako osobne źródło (można podać wiele razy)")
    p.add_argument("--only-dirs", action="store_true", help="pokaż tylko katalogi z --dir (bez paczek wbudowanych)")
    p.add_argument("--annotations", default=zc.DEFAULT_ANNOTATIONS, help="plik CSV z decyzjami")
    p.add_argument("--results-dir", default=zc.DEFAULT_RESULTS_DIR, help="katalog z pred_*.csv starego modelu")
    p.add_argument("--cache-dir", default=zc.DEFAULT_CACHE_DIR)
    p.add_argument("--export-dir", default=zc.DEFAULT_EXPORT_DIR)
    p.add_argument("--workers", type=int, default=None, help="procesy do liczenia statystyk przy 1. uruchomieniu")
    p.add_argument("--no-browser", action="store_true", help="nie otwieraj przeglądarki automatycznie")
    p.add_argument("--verbose", action="store_true", help="loguj każde żądanie HTTP")
    p.add_argument("--purge-annotator", metavar="NAZWA",
                   help="usuń wszystkie wpisy tej osoby z pliku adnotacji (z kopią zapasową) i zakończ")
    return p.parse_args(argv)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass
    args = parse_args(argv)
    if args.purge_annotator:
        store = zc.AnnotationStore(args.annotations)
        backup = store.path + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
        import shutil
        shutil.copy2(store.path, backup)
        n = store.purge(args.purge_annotator)
        print(f"Usunięto {n} wpisów osoby {args.purge_annotator!r} z {store.path} (kopia: {backup})")
        return 0

    t0 = time.time()
    print("[CREDO Zoo] indeksuję źródła…")
    catalog = zc.Catalog(args.data_root, args.dir, args.results_dir, args.cache_dir,
                         include_builtin=not args.only_dirs, workers=args.workers).build()
    if not catalog.sources:
        print("[CREDO Zoo] Nie znaleziono żadnych obrazów. Sprawdź --data-root lub podaj --dir KATALOG.")
        return 2
    store = zc.AnnotationStore(args.annotations)
    app = ZooApp(catalog, store, args.export_dir, args.verbose)
    try:
        srv = make_server(app, args.host, args.port)
    except OSError as e:
        print(f"[CREDO Zoo] Nie mogę otworzyć portu {args.port} ({e}). Użyj np. --port 8766.")
        return 3
    host = "127.0.0.1" if args.host in ("0.0.0.0", "") else args.host
    url = f"http://{host}:{srv.server_address[1]}/"
    npred = sum(f["n"] for f in catalog.prediction_files)
    print(f"[CREDO Zoo] gotowe w {time.time() - t0:.1f} s · źródła: "
          + ", ".join(f"{s.key}={len(s.items)}" for s in catalog.sources.values()))
    print(f"[CREDO Zoo] adnotacje: {store.path} ({len(store.rows)} wpisów) · predykcje do audytu: {npred}")
    if args.host not in ("127.0.0.1", "localhost"):
        print("[CREDO Zoo] UWAGA: serwer dostępny w sieci lokalnej bez logowania - używaj tylko w zaufanej sieci.")
    print(f"[CREDO Zoo] otwórz {url}   (Ctrl+C kończy)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        print("\n[CREDO Zoo] zamykam serwer.")
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
