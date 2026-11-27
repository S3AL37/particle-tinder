from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import zoo_core as zc
import app as zoo_app
import export_dataset

FR = zc.FRAME_RGB


def _png(path, arr, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), mode).save(path)


def make_fixture(root):
    data = os.path.join(root, "data_unpacked")
    team = os.path.join(data, zc.TEAM_DIRNAME)
    faint = np.zeros((64, 64), np.uint8)
    faint[10, 10] = 30
    faint[20:22, 5] = 12
    _png(os.path.join(team, "class_00001", "00001_faint.png"), faint, "L")
    track = np.zeros((64, 64, 3), np.uint8)
    track[30, 10:40] = (200, 180, 160)
    _png(os.path.join(team, "class_00001", "00002_track.png"), track, "RGB")
    bright = np.zeros((60, 60, 4), np.uint8)
    bright[..., :3] = 90
    bright[..., 3] = 255
    _png(os.path.join(team, "class_00001", "00003_bright.png"), bright, "RGBA")
    with open(os.path.join(team, "class_00001", "00004_broken.png"), "wb") as f:
        f.write(b"to nie jest PNG")
    with open(os.path.join(team, "class_00001", "notes.txt"), "w") as f:
        f.write("ignoruj")
    framed = np.zeros((64, 64, 3), np.uint8)
    framed[:2, :] = FR
    framed[-2:, :] = FR
    framed[:, :2] = FR
    framed[:, -2:] = FR
    framed[30:33, 20:40] = (18, 15, 12)
    _png(os.path.join(team, "class_00055", "00005_frame.png"), framed, "RGB")

    glob_root = os.path.join(data, zc.GLOBAL_DIRNAME)
    g = np.zeros((60, 60, 3), np.uint8)
    g[5:8, 5:8] = 150
    _png(os.path.join(glob_root, "class_00001", "111.png"), g, "RGB")
    _png(os.path.join(glob_root, "class_00001", "222.png"), g[::-1], "RGB")
    _png(os.path.join(glob_root, "unclassified", "333.png"), g[:, ::-1], "RGB")
    with open(os.path.join(glob_root, "final_assignments.csv"), "w", newline="", encoding="utf-8-sig") as f:
        f.write("source_image;final_class;source_year;source_class;signal_kind\n"
                "classes/2018/class_00002/111.png;1;2018;class_00002;clear_signal_trace\n"
                "classes/2019/class_00007/222.png;1;2019;class_00007;clear_signal_trace\n"
                "classes/2026/class_00003/333.png;unclassified;2026;class_00003;unclassified\n")

    ref = os.path.join(data, *zc.REFERENCE_SUBDIR)
    for cls in zc.LABELS_4:
        for i in range(3):
            a = np.zeros((60, 60, 3), np.uint8)
            a[20 + i, 20:30] = 120
            _png(os.path.join(ref, cls, f"r{i}.png"), a, "RGB")

    custom = os.path.join(root, "custom_dir")
    rng = np.random.default_rng(0)
    for i in range(30):
        sub = "sub" if i % 3 == 0 else ""
        _png(os.path.join(custom, sub, f"img_{i:02d}.png"), rng.integers(0, 80, (32, 32), dtype=np.uint8), "L")

    res = os.path.join(root, "results")
    os.makedirs(res, exist_ok=True)
    preds = {
        "00001_faint.png": ("class_00001", "artefacts", "worms"),
        "00002_track.png": ("class_00001", "tracks", "tracks"),
        "00003_bright.png": ("class_00001", "artefacts", "artefacts"),
        "00005_frame.png": ("class_00055", "worms", "artefacts"),
    }
    with open(os.path.join(res, "pred_team19076.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relpath", "folder", "pred_center_crop", "conf_center_crop", "p_signal_center_crop",
                    "p_artefacts_center_crop", "p_dots_center_crop", "p_tracks_center_crop", "p_worms_center_crop",
                    "pred_noframe", "conf_noframe", "p_signal_noframe"])
        for fn, (folder, pred, pnf) in preds.items():
            p_art = 0.9 if pred == "artefacts" else 0.05
            w.writerow([f"{zc.TEAM_DIRNAME}/{folder}/{fn}", folder, pred, 0.9, 1 - p_art, p_art, 0.02, 0.03,
                        0.9 if pred == "worms" else 0.0, pnf, 0.8, 0.2])
    return {"data": data, "custom": custom, "results": res}


class FixtureMixin:
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="credo_zoo_test_")
        cls.fx = make_fixture(cls.tmp)
        cls.logs = []
        cls.catalog = zc.Catalog(cls.fx["data"], [cls.fx["custom"]], cls.fx["results"],
                                 os.path.join(cls.tmp, "cache"), workers=1, log=cls.logs.append).build()
        cls.team_ids = {it["filename"]: it["id"] for it in cls.catalog.sources["team_19076"].items}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def new_store(self, name="ann.csv"):
        d = tempfile.mkdtemp(dir=self.tmp)
        return zc.AnnotationStore(os.path.join(d, name))

    def row(self, filename, annotator, label, mode="4class", **kw):
        it = self.catalog.get(self.team_ids[filename])
        return zc.make_annotation_row(it, annotator, label, mode, project_root=self.tmp, **kw)


class TestSources(FixtureMixin, unittest.TestCase):
    def test_sources_counts_and_broken(self):
        c = self.catalog
        self.assertEqual(list(c.sources), ["team_19076", "global", "dir_custom_dir"])
        self.assertEqual(len(c.sources["team_19076"].items), 4)
        self.assertEqual(c.sources["team_19076"].broken, ["class_00001/00004_broken.png"])
        self.assertEqual(len(c.sources["global"].items), 3)
        self.assertEqual(len(c.sources["dir_custom_dir"].items), 30)
        self.assertNotIn("notes.txt", {it["filename"] for it in c.sources["team_19076"].items})

    def test_regimes_and_frame_detection(self):
        by = {it["filename"]: it for it in self.catalog.sources["team_19076"].items}
        self.assertEqual(by["00001_faint.png"]["regime"], "faint")
        self.assertEqual(by["00001_faint.png"]["img_mode"], "L")
        self.assertEqual(by["00003_bright.png"]["regime"], "bright")
        self.assertEqual((by["00003_bright.png"]["width"], by["00003_bright.png"]["img_mode"]), (60, "RGBA"))
        self.assertEqual(by["00002_track.png"]["regime"], "typical")
        self.assertTrue(by["00005_frame.png"]["has_frame"])
        self.assertGreaterEqual(by["00005_frame.png"]["frame_px"], zc.FRAME_MIN_PX)
        self.assertFalse(by["00002_track.png"]["has_frame"])
        self.assertEqual(by["00001_faint.png"]["gray_max"], 30)
        regs = {r["key"]: r["n"] for r in self.catalog.sources["team_19076"].regimes()}
        self.assertEqual(regs, {"all": 4, "faint": 1, "bright": 1, "typical": 2, "frame": 1})

    def test_filters(self):
        c, ids = self.catalog, self.team_ids
        self.assertEqual(c.filtered_ids("team_19076", regime="faint"), [ids["00001_faint.png"]])
        self.assertEqual(c.filtered_ids("team_19076", regime="bright"), [ids["00003_bright.png"]])
        self.assertEqual(c.filtered_ids("team_19076", regime="frame"), [ids["00005_frame.png"]])
        self.assertEqual(set(c.filtered_ids("team_19076", regime="typical")),
                         {ids["00002_track.png"], ids["00005_frame.png"]})
        self.assertEqual(c.filtered_ids("team_19076", folder="class_00055"), [ids["00005_frame.png"]])
        self.assertEqual(len(c.filtered_ids("team_19076", regime="nonsense")), 4)

    def test_global_years_folders(self):
        g = self.catalog.sources["global"]
        self.assertEqual([y for y, _ in g.years()], ["2018", "2019", "2026"])
        self.assertEqual({f for f, _ in g.folders()}, {"class_00001", "unclassified"})
        self.assertEqual(len(self.catalog.filtered_ids("global", year="2026")), 1)
        it = self.catalog.get("global/unclassified/333.png")
        self.assertEqual((it["year"], it["signal_kind"]), ("2026", "unclassified"))

    def test_random_order_deterministic_and_filter_is_subsequence(self):
        c = self.catalog
        a1 = c.ordered_ids("dir_custom_dir", order="random", seed="ania")
        a2 = c.ordered_ids("dir_custom_dir", order="random", seed="ania")
        b = c.ordered_ids("dir_custom_dir", order="random", seed="bartek")
        seq = c.ordered_ids("dir_custom_dir", order="sequential")
        self.assertEqual(a1, a2)
        self.assertNotEqual(a1, b)
        self.assertEqual(sorted(a1), sorted(seq))
        self.assertEqual(seq, sorted(seq))
        sub = c.ordered_ids("dir_custom_dir", folder="sub", order="random", seed="ania")
        self.assertEqual(sub, [i for i in a1 if "/sub/" in i])

    def test_next_skips_labeled_and_excluded(self):
        c = self.catalog
        order = c.ordered_ids("dir_custom_dir", order="random", seed="s")
        res = c.next_items("dir_custom_dir", {order[0]}, order="random", seed="s", count=2, exclude=[order[1]])
        self.assertEqual([x["id"] for x in res["items"]], [order[2], order[3]])
        self.assertEqual((res["total"], res["done"], res["remaining"]), (30, 1, 29))
        self.assertEqual(res["items"][0]["position"], 3)

    def test_stats_cache_reused(self):
        logs = []
        zc.Catalog(self.fx["data"], [self.fx["custom"]], self.fx["results"], os.path.join(self.tmp, "cache"),
                   workers=1, log=logs.append).build()
        self.assertFalse(any("liczę" in m for m in logs), logs)

    def test_predictions_join_but_blind_info(self):
        c = self.catalog
        fid = self.team_ids["00005_frame.png"]
        p = c.prediction_for(fid)
        self.assertEqual((p["pred"], p["pred_noframe"]), ("worms", "artefacts"))
        info = c.public_info(c.get(fid))
        self.assertTrue(info["has_prediction"])
        self.assertFalse({"pred", "conf", "p_signal", "probs"} & set(info))
        self.assertIsNone(c.prediction_for("dir_custom_dir/img_00.png"))

    def test_path_safety(self):
        self.assertIsNone(self.catalog.path_of("team_19076/../../app.py"))
        self.assertIsNone(self.catalog.path_of("C:/Windows/win.ini"))


class TestPreview(unittest.TestCase):
    def setUp(self):
        a = np.full((16, 16, 3), 10, np.uint8)
        a[8, 2:14] = 60
        a[4, 4] = 20
        self.img = a

    def test_stretch_minmax(self):
        out = zc.render_preview(self.img, "stretch")
        self.assertEqual((int(out.min()), int(out.max())), (0, 255))
        self.assertEqual(int(out[4, 4, 0]), round((20 - 10) / 50 * 255))

    def test_log_amplifies_faint_and_keeps_order(self):
        lin = zc.render_preview(self.img, "stretch")[..., 0].astype(int)
        log = zc.render_preview(self.img, "log")[..., 0].astype(int)
        self.assertEqual((log.min(), log.max()), (0, 255))
        self.assertGreater(log[4, 4], lin[4, 4])
        order = np.argsort(self.img[..., 0].ravel(), kind="stable")
        self.assertTrue(np.all(np.diff(log.ravel()[order]) >= 0))

    def test_negative(self):
        st = zc.render_preview(self.img, "stretch").astype(int)
        ng = zc.render_preview(self.img, "neg").astype(int)
        np.testing.assert_array_equal(ng, 255 - st)

    def test_orig_identity_and_bad_view(self):
        np.testing.assert_array_equal(zc.render_preview(self.img, "orig"), self.img)
        with self.assertRaises(ValueError):
            zc.render_preview(self.img, "sepia")

    def test_flat_image_no_division_by_zero(self):
        flat = np.full((8, 8, 3), 7, np.uint8)
        for v in zc.VIEWS:
            out = zc.render_preview(flat, v)
            self.assertTrue(np.isfinite(out).all())

    def test_frame_hidden_and_ignored_by_stretch(self):
        a = np.zeros((20, 20, 3), np.uint8)
        a[:2, :] = FR
        a[:, :2] = FR
        a[10, 5:15] = 20
        mask = zc.frame_mask(a)
        st = zc.render_preview(a, "stretch")
        self.assertEqual(int(st[10, 10, 0]), 255)
        self.assertTrue(zc.frame_mask(st).sum() == mask.sum())
        hid = zc.render_preview(a, "orig", hide_frame=True)
        self.assertEqual(int(zc.frame_mask(hid).sum()), 0)
        self.assertLess(int(hid[mask].max()), 30)
        np.testing.assert_array_equal(hid[~mask], a[~mask])
        st_h = zc.render_preview(a, "stretch", hide_frame=True)
        self.assertEqual(int(zc.frame_mask(st_h).sum()), 0)

    def test_rgba_composited_on_black(self):
        im = Image.fromarray(np.dstack([np.full((4, 4, 3), 200, np.uint8), np.full((4, 4), 0, np.uint8)]), "RGBA")
        self.assertEqual(int(zc.pil_to_rgb(im).max()), 0)


class TestAnnotations(FixtureMixin, unittest.TestCase):
    def test_persist_reload_and_bom_header(self):
        st = self.new_store()
        st.add(self.row("00001_faint.png", "ania", "artefacts", tags=["very_faint", "zly_tag"]))
        st.add(self.row("00002_track.png", "ania", "tracks"))
        st2 = zc.AnnotationStore(st.path)
        self.assertEqual([r["label"] for r in st2.rows], ["artefacts", "tracks"])
        self.assertEqual(st2.rows[0]["tags"], "very_faint")
        self.assertEqual(st2.rows[0]["binary_label"], "artefact")
        self.assertEqual(st2.rows[0]["regime"], "faint")
        with open(st.path, "rb") as f:
            self.assertTrue(f.read(3) == b"\xef\xbb\xbf")
        with open(st.path, newline="", encoding="utf-8-sig") as f:
            self.assertEqual(next(csv.reader(f)), zc.ANNOTATION_FIELDS)

    def test_replace_same_annotator_same_image(self):
        st = self.new_store()
        st.add(self.row("00002_track.png", "ania", "dots"))
        st.add(self.row("00002_track.png", "bartek", "tracks"))
        _, replaced = st.add(self.row("00002_track.png", "ania", "tracks"))
        self.assertTrue(replaced)
        self.assertEqual(len(st.rows), 2)
        self.assertEqual(st.rows[-1]["annotator"], "ania")
        self.assertEqual(len(zc.AnnotationStore(st.path).rows), 2)

    def test_undo_only_own_last(self):
        st = self.new_store()
        st.add(self.row("00001_faint.png", "ania", "artefacts"))
        st.add(self.row("00002_track.png", "ania", "tracks"))
        st.add(self.row("00003_bright.png", "bartek", "artefacts"))
        removed = st.undo("ania")
        self.assertEqual(removed["image_id"], self.team_ids["00002_track.png"])
        self.assertEqual([r["annotator"] for r in zc.AnnotationStore(st.path).rows], ["ania", "bartek"])
        self.assertIsNone(st.undo("nikt"))
        self.assertEqual(st.labeled_ids("ania"), {self.team_ids["00001_faint.png"]})

    def test_recent_and_purge(self):
        st = self.new_store()
        for fn in ("00001_faint.png", "00002_track.png", "00003_bright.png", "00005_frame.png"):
            st.add(self.row(fn, "ania", "artefacts"))
        st.add(self.row("00001_faint.png", "test", "uncertain"))
        self.assertEqual([r["image_id"].split("/")[-1] for r in st.recent("ania", 2)], ["00005_frame.png", "00003_bright.png"])
        self.assertEqual(st.purge("test"), 1)
        self.assertEqual(len(zc.AnnotationStore(st.path).rows), 4)

    def test_label_validation_per_mode(self):
        with self.assertRaises(ValueError):
            self.row("00001_faint.png", "ania", "dots", mode="binary")
        with self.assertRaises(ValueError):
            self.row("00001_faint.png", "ania", "signal", mode="4class")
        with self.assertRaises(ValueError):
            self.row("00001_faint.png", "ania", "dots", mode="5class")
        self.assertEqual(self.row("00001_faint.png", "ania", "signal", mode="binary")["binary_label"], "signal")

    def test_clean_annotator(self):
        self.assertEqual(zc.clean_annotator("  student_1 "), "student_1")
        self.assertEqual(zc.clean_annotator("Łukasz  Ż."), "Łukasz Ż.")
        for bad in ("", "a,b", "x" * 41, "<script>", None):
            self.assertEqual(zc.clean_annotator(bad), "")

    def test_summarize_and_wilson(self):
        rows = [{"label": l, "image_id": str(i), "annotator": "a"} for i, l in
                enumerate(["artefacts", "dots", "tracks", "signal", "uncertain"])]
        s = zc.summarize(rows)
        self.assertEqual((s["n"], s["decisive"], s["artefacts"], s["signal"]), (5, 4, 1, 3))
        self.assertAlmostEqual(s["artefact_frac"], 0.25)
        lo, hi = s["ci95"]
        self.assertTrue(0 < lo < 0.25 < hi < 1)
        self.assertIsNone(zc.summarize([])["artefact_frac"])

    def test_ai_compare(self):
        rows = [self.row("00001_faint.png", "a", "artefacts"),
                self.row("00002_track.png", "a", "dots"),
                self.row("00005_frame.png", "a", "artefacts", ai_revealed=True),
                self.row("00003_bright.png", "a", "uncertain")]
        rows = [{k: str(v) for k, v in r.items()} for r in rows]
        a = zc.ai_compare(rows, self.catalog)
        self.assertEqual((a["n"], a["n4"], a["n_ai_revealed"]), (3, 3, 1))
        self.assertAlmostEqual(a["agree_binary"], 2 / 3)
        self.assertAlmostEqual(a["agree_4class"], 1 / 3)
        self.assertAlmostEqual(a["human_artefact_frac"], 2 / 3)
        self.assertAlmostEqual(a["ai_artefact_frac"], 1 / 3)


class TestExport(FixtureMixin, unittest.TestCase):
    def build_store(self):
        st = self.new_store()
        add = lambda fn, who, lab, mode="4class": st.add(self.row(fn, who, lab, mode))
        add("00001_faint.png", "ania", "artefacts")
        add("00001_faint.png", "bartek", "artefacts")
        add("00002_track.png", "ania", "tracks")
        add("00002_track.png", "bartek", "worms")
        add("00003_bright.png", "ania", "uncertain")
        add("00005_frame.png", "ania", "signal", "binary")
        add("00005_frame.png", "bartek", "worms")
        return st

    def test_export_4class_k1(self):
        st = self.build_store()
        out = os.path.join(self.tmp, "exp_4k1")
        s = zc.export_dataset(st.path, out, "4class", 1, project_root=self.tmp)
        self.assertEqual(s["per_class"], {"artefacts": 1, "dots": 0, "tracks": 0, "worms": 1})
        self.assertEqual(s["skipped"], {"tie": 1, "only_uncertain": 1})
        for c in ("artefacts", "dots", "tracks", "worms"):
            self.assertTrue(os.path.isdir(os.path.join(out, c)))
        files = sorted(os.listdir(os.path.join(out, "artefacts")))
        self.assertEqual(files, ["team_19076__class_00001__00001_faint.png"])
        with open(os.path.join(out, "metadata.csv"), newline="", encoding="utf-8-sig") as f:
            meta = {r["image_id"].split("/")[-1]: r for r in csv.DictReader(f)}
        self.assertEqual(meta["00001_faint.png"]["n_agree"], "2")
        self.assertEqual(meta["00005_frame.png"]["votes"], "ania:signal;bartek:worms")
        self.assertEqual(meta["00005_frame.png"]["n_decisive"], "1")
        with open(os.path.join(out, "export_summary.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["n_exported"], 2)
        a = np.asarray(Image.open(os.path.join(out, "artefacts", files[0])))
        b = np.asarray(Image.open(self.catalog.get(self.team_ids["00001_faint.png"])["path"]))
        np.testing.assert_array_equal(a, b)

    def test_export_consensus_k2_and_binary(self):
        st = self.build_store()
        s2 = zc.export_dataset(st.path, os.path.join(self.tmp, "exp_k2"), "4class", 2, project_root=self.tmp)
        self.assertEqual(s2["n_exported"], 1)
        self.assertEqual(s2["skipped"].get("below_min_agree"), 1)
        sb = zc.export_dataset(st.path, os.path.join(self.tmp, "exp_bin"), "binary", 2, project_root=self.tmp)
        self.assertEqual(sb["per_class"], {"artefact": 1, "signal": 2})
        self.assertTrue(os.path.isdir(os.path.join(self.tmp, "exp_bin", "signal")))
        su = zc.export_dataset(st.path, os.path.join(self.tmp, "exp_un"), "4class", 1, unanimous=True,
                               annotators=["bartek"], project_root=self.tmp)
        self.assertEqual(su["per_class"]["worms"], 2)

    def test_export_refuses_nonempty_dir_and_dry_run(self):
        st = self.build_store()
        out = os.path.join(self.tmp, "exp_busy")
        os.makedirs(out)
        open(os.path.join(out, "x.txt"), "w").close()
        with self.assertRaises(FileExistsError):
            zc.export_dataset(st.path, out, project_root=self.tmp)
        s = zc.export_dataset(st.path, os.path.join(self.tmp, "exp_dry"), dry_run=True, project_root=self.tmp)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "exp_dry")))
        self.assertEqual(s["n_exported"], 2)

    def test_cli(self):
        st = self.build_store()
        rows = zc.read_annotations(st.path)
        for r in rows:
            r["path"] = zc.resolve_path(r["path"], self.tmp)
        with open(st.path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, zc.ANNOTATION_FIELDS)
            w.writeheader()
            w.writerows(rows)
        out = os.path.join(self.tmp, "exp_cli")
        buf = io.StringIO()
        old, sys.stdout = sys.stdout, buf
        try:
            code = export_dataset.main(["--annotations", st.path, "--out", out, "--layout", "binary"])
        finally:
            sys.stdout = old
        self.assertEqual(code, 0)
        self.assertEqual(sorted(os.listdir(out)), ["artefact", "export_summary.json", "metadata.csv", "signal"])


class TestHTTP(FixtureMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.store = zc.AnnotationStore(os.path.join(cls.tmp, "http", "annotations.csv"))
        cls.app = zoo_app.ZooApp(cls.catalog, cls.store, os.path.join(cls.tmp, "http_exports"))
        cls.srv = zoo_app.make_server(cls.app, "127.0.0.1", 0)
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        cls.th.start()
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        super().tearDownClass()

    def req(self, method, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else None
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method, headers=h)
        try:
            with self.opener.open(r, timeout=10) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def get_json(self, path, **params):
        q = urllib.parse.urlencode(params, doseq=True)
        code, _, body = self.req("GET", f"{path}?{q}" if q else path)
        return code, json.loads(body)

    def test_static_and_traversal(self):
        code, h, body = self.req("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn("text/html", h["Content-Type"])
        self.assertIn(b"CREDO Zoo", body)
        for f in ("app.js", "style.css", "favicon.svg", "selftest.js"):
            self.assertEqual(self.req("GET", f"/static/{f}")[0], 200, f)
        for bad in ("/static/../zoo_core.py", "/static/%2e%2e%2fzoo_core.py", "/static/..%5Capp.py", "/nope"):
            self.assertEqual(self.req("GET", bad)[0], 404, bad)

    def test_config(self):
        code, cfg = self.get_json("/api/config")
        self.assertEqual(code, 200)
        team = next(s for s in cfg["sources"] if s["key"] == "team_19076")
        self.assertEqual((team["n"], team["n_broken"], team["n_predictions"]), (4, 1, 4))
        self.assertEqual({r["key"]: r["n"] for r in team["regimes"]}["frame"], 1)
        glob = next(s for s in cfg["sources"] if s["key"] == "global")
        self.assertEqual([y["year"] for y in glob["years"]], ["2018", "2019", "2026"])
        self.assertTrue(cfg["reference_available"])

    def test_next_is_blind_and_filters(self):
        code, res = self.get_json("/api/next", source="team_19076", regime="faint", annotator="http_a", count=5)
        self.assertEqual(code, 200)
        self.assertEqual([x["filename"] for x in res["items"]], ["00001_faint.png"])
        self.assertFalse({"pred", "conf", "probs"} & set(res["items"][0]))
        code, res = self.get_json("/api/next", source="global", year="2019", count=5)
        self.assertEqual([x["filename"] for x in res["items"]], ["222.png"])
        self.assertEqual(self.get_json("/api/next", source="nope")[0], 400)

    def test_image_endpoint(self):
        fid = self.team_ids["00005_frame.png"]
        for view in zc.VIEWS:
            code, h, body = self.req("GET", f"/api/image?id={urllib.parse.quote(fid)}&view={view}&hide_frame=1")
            self.assertEqual((code, h["Content-Type"]), (200, "image/png"))
            a = np.asarray(Image.open(io.BytesIO(body)).convert("RGB"))
            self.assertEqual(a.shape, (64, 64, 3))
            self.assertEqual(int(zc.frame_mask(a).sum()), 0)
        code, _, body = self.req("GET", f"/api/image?id={urllib.parse.quote(fid)}&view=orig&hide_frame=0")
        self.assertGreater(int(zc.frame_mask(np.asarray(Image.open(io.BytesIO(body)).convert("RGB"))).sum()), 0)
        self.assertEqual(self.req("GET", f"/api/image?id={urllib.parse.quote(fid)}&view=bogus")[0], 400)
        self.assertEqual(self.req("GET", "/api/image?id=team_19076/nie_ma.png")[0], 404)
        self.assertEqual(self.req("GET", "/api/image?id=" + urllib.parse.quote("team_19076/../../app.py"))[0], 404)
        ref_id = self.catalog.examples(1)["dots"][0]
        self.assertEqual(self.req("GET", f"/api/image?id={urllib.parse.quote(ref_id)}&view=stretch")[0], 200)

    def test_annotate_stats_recent_undo_flow(self):
        who = "http_flow"
        code, res = self.get_json("/api/next", source="team_19076", annotator=who, count=10, order="sequential")
        first = res["items"][0]["id"]
        self.assertEqual(res["done"], 0)
        code, _, body = self.req("POST", "/api/annotate", {"annotator": who, "image_id": first, "label": "artefacts",
                                                           "task_mode": "4class", "tags": ["very_faint"], "view": "log",
                                                           "hide_frame": True, "ai_revealed": False})
        self.assertEqual(code, 200, body)
        ann = json.loads(body)["annotation"]
        self.assertEqual((ann["label"], ann["view"], ann["hide_frame"], ann["tags"]), ("artefacts", "log", "1", "very_faint"))
        code, res = self.get_json("/api/next", source="team_19076", annotator=who, count=10, order="sequential")
        self.assertNotIn(first, [x["id"] for x in res["items"]])
        self.assertEqual((res["done"], res["remaining"]), (1, 3))
        second = res["items"][0]["id"]
        self.req("POST", "/api/annotate", {"annotator": who, "image_id": second, "label": "signal", "task_mode": "binary"})
        code, st = self.get_json("/api/stats", source="team_19076", annotator=who, scope="filter", compare=1)
        self.assertEqual(code, 200)
        self.assertEqual((st["me"]["n"], st["me"]["artefacts"], st["me"]["decisive"]), (2, 1, 2))
        self.assertAlmostEqual(st["me"]["artefact_frac"], 0.5)
        self.assertTrue(st["is_representative"])
        self.assertEqual(st["ai_me"]["n"], 2)
        code, st = self.get_json("/api/stats", source="team_19076", annotator=who, regime="faint")
        self.assertFalse(st["is_representative"])
        code, rec = self.get_json("/api/recent", annotator=who)
        self.assertEqual([r["image_id"] for r in rec["items"]], [second, first])
        code, _, body = self.req("POST", "/api/undo", {"annotator": who})
        u = json.loads(body)
        self.assertEqual((code, u["removed"]["image_id"], u["item"]["id"]), (200, second, second))
        self.assertEqual([r["image_id"] for r in u["recent"]], [first])
        on_disk = [r for r in zc.read_annotations(self.store.path) if r["annotator"] == who]
        self.assertEqual([r["image_id"] for r in on_disk], [first])

    def test_annotate_validation_and_csrf(self):
        fid = self.team_ids["00002_track.png"]
        base = {"annotator": "val", "image_id": fid, "task_mode": "4class"}
        self.assertEqual(self.req("POST", "/api/annotate", dict(base, label="signal"))[0], 400)
        self.assertEqual(self.req("POST", "/api/annotate", dict(base, label="dots", annotator=""))[0], 400)
        self.assertEqual(self.req("POST", "/api/annotate", dict(base, label="dots", image_id="x/y.png"))[0], 404)
        self.assertEqual(self.req("POST", "/api/annotate", dict(base, label="dots"),
                                  headers={"Origin": "http://evil.example"})[0], 403)
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/annotate", data=b"{nie json", method="POST")
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.opener.open(r, timeout=5)
        self.assertEqual(cm.exception.code, 400)
        self.assertEqual(self.req("POST", "/api/undo", {"annotator": "nikt_taki"})[0], 200)

    def test_prediction_endpoint(self):
        code, p = self.get_json("/api/prediction", id=self.team_ids["00005_frame.png"])
        self.assertEqual((code, p["available"], p["pred"], p["pred_noframe"]), (200, True, "worms", "artefacts"))
        code, p = self.get_json("/api/prediction", id="dir_custom_dir/img_01.png")
        self.assertEqual((code, p["available"]), (200, False))

    def test_export_endpoint_and_examples(self):
        who = "http_exp"
        self.req("POST", "/api/annotate", {"annotator": who, "image_id": self.team_ids["00003_bright.png"],
                                           "label": "artefacts", "task_mode": "4class"})
        code, _, body = self.req("POST", "/api/export", {"layout": "binary", "min_agree": 1, "sources": ["team_19076"],
                                                         "annotators": [who]})
        self.assertEqual(code, 200, body)
        s = json.loads(body)["summary"]
        self.assertEqual(s["per_class"], {"artefact": 1, "signal": 0})
        self.assertTrue(os.path.isfile(os.path.join(s["out_dir"], "metadata.csv")))
        self.assertTrue(s["out_dir"].startswith(os.path.join(self.tmp, "http_exports")))
        self.assertEqual(self.req("POST", "/api/export", {"layout": "zle"})[0], 400)
        code, ex = self.get_json("/api/examples", n=2)
        self.assertEqual({k: len(v) for k, v in ex["classes"].items()}, {c: 2 for c in zc.LABELS_4})


REAL_DATA = os.path.join(zc.DEFAULT_DATA_ROOT, zc.TEAM_DIRNAME)


@unittest.skipUnless(os.path.isdir(REAL_DATA), "brak data_unpacked/ - pomijam testy na prawdziwych danych")
class TestRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = zc.Catalog(log=None).build()

    def test_counts_match_neural_network_analysis(self):
        team = self.catalog.sources["team_19076"]
        self.assertEqual(len(team.items), 10000)
        self.assertEqual(len(self.catalog.sources["global"].items), 41093)
        self.assertEqual(sum(n for _, n in self.catalog.sources["global"].years()), 41093)
        regs = {r["key"]: r["n"] for r in team.regimes()}
        p = os.path.join(zc.DEFAULT_RESULTS_DIR, "team19076_brightness_regimes.csv")
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8", errors="replace") as f:
                ns = [int(r["n"]) for r in csv.DictReader(f)]
            self.assertEqual([regs["faint"], regs["typical"], regs["bright"]], ns)
        p = os.path.join(zc.DEFAULT_RESULTS_DIR, "pred_team19076.csv")
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8") as f:
                n_frame = sum(r["has_frame"] == "True" for r in csv.DictReader(f))
            self.assertEqual(regs["frame"], n_frame)
            self.assertEqual(self.catalog.n_predictions("team_19076"), 10000)

    def test_real_frame_preview(self):
        fid = self.catalog.filtered_ids("team_19076", folder="class_00055", regime="frame")[0]
        a = np.asarray(Image.open(io.BytesIO(self.catalog.preview_png(fid, "stretch", True))).convert("RGB"))
        self.assertEqual(int(zc.frame_mask(a).sum()), 0)
        self.assertEqual(a.shape[:2], (64, 64))


if __name__ == "__main__":
    unittest.main(verbosity=2)
