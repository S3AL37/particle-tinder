from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import zoo_core as zc


def main(argv=None):
    p = argparse.ArgumentParser(description="Eksport oznaczeń CREDO Zoo do struktury folderów klas.")
    p.add_argument("--annotations", default=zc.DEFAULT_ANNOTATIONS, help="plik CSV z decyzjami")
    p.add_argument("--out", default=None, help="katalog wyjściowy (domyślnie credo_zoo/exports/<data>_<układ>_K<k>)")
    p.add_argument("--layout", choices=sorted(zc.EXPORT_LAYOUTS), default="4class",
                   help="4class: artefacts/dots/tracks/worms · binary: artefact/signal")
    p.add_argument("--min-agree", type=int, default=1, help="minimalna liczba osób zgodnych co do etykiety (K)")
    p.add_argument("--unanimous", action="store_true", help="wymagaj zgodności wszystkich rozstrzygających głosów")
    p.add_argument("--source", action="append", default=[], help="tylko to źródło (np. team_19076, global); można powtarzać")
    p.add_argument("--annotator", action="append", default=[], help="tylko głosy tej osoby; można powtarzać")
    p.add_argument("--dry-run", action="store_true", help="policz, ale nie kopiuj plików")
    p.add_argument("--overwrite", action="store_true", help="pozwól pisać do niepustego katalogu")
    a = p.parse_args(argv)

    if not os.path.exists(a.annotations):
        print(f"Brak pliku adnotacji: {a.annotations}")
        return 2
    out = a.out or zc.default_export_dir(a.layout, a.min_agree, suffix=a.source[0] if len(a.source) == 1 else "")
    try:
        s = zc.export_dataset(a.annotations, out, layout=a.layout, min_agree=a.min_agree, unanimous=a.unanimous,
                              sources=a.source or None, annotators=a.annotator or None, dry_run=a.dry_run,
                              overwrite=a.overwrite)
    except (FileExistsError, ValueError) as e:
        print(f"Błąd: {e}")
        return 1
    print(json.dumps(s, ensure_ascii=False, indent=2))
    if not a.dry_run:
        print(f"\nWyeksportowano {s['n_exported']} zdjęć do {s['out_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
