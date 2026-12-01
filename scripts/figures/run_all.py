"""Run the figure scripts, each in its own Python process.

    python scripts/figures/run_all.py                      # every script
    python scripts/figures/run_all.py figure_3             # one figure folder
    python scripts/figures/run_all.py denovo_umap bleed    # scripts whose path contains any of these
    python scripts/figures/run_all.py --list

Each script can also be run on its own (`python scripts/figures/figure_3/denovo_umap_linghua.py`)
or cell by cell in VS Code / Jupyter. The deposit is read from $EBBF_DEPOSIT. A separate
process per script keeps one script's rcParams and globals out of the next. A failing
script is reported and the rest still run; the exit status is 1 if any failed. At the
end, the source-data workbooks are rebuilt from every panel's recorded tables
(figures.output.build_source_data), listing the panels that have none.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="run the scripts whose path (e.g. figure_3/denovo_umap_linghua) "
                                            "contains any of these")
    ap.add_argument("--list", action="store_true", help="list the selected scripts and exit")
    ap.add_argument("--stop-on-error", action="store_true", help="stop at the first failing script")
    args = ap.parse_args()

    scripts = {p.relative_to(HERE).with_suffix("").as_posix(): p for p in sorted(HERE.glob("*/*.py"))}
    selected = [name for name in scripts if not args.only or any(s in name for s in args.only)]
    if not selected:
        ap.error(f"no figure script matches {args.only}")
    if args.list:
        print("\n".join(selected))
        return 0

    env = {**os.environ, "MPLBACKEND": "Agg"}
    results = []
    for name in selected:
        print(f"\n=== {name}", flush=True)
        t0 = time.time()
        rc = subprocess.run([sys.executable, str(scripts[name])], env=env).returncode
        results.append((name, rc, time.time() - t0))
        if rc and args.stop_on_error:
            break

    print("\n=== summary")
    for name, rc, dt in results:
        print(f"  {'ok  ' if rc == 0 else 'FAIL'}  {dt:7.1f}s  {name}")
    n_failed = sum(rc != 0 for _, rc, _ in results)
    print(f"  {len(results) - n_failed} ok, {n_failed} failed")

    print("\n=== source data")
    from ebbf_analysis.figures import build_source_data
    build_source_data()
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
