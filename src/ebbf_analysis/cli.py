"""Command-line entry point: `ebbf-analysis [--deposit D] <command> ...`.

The commands, by pipeline stage:

    0    prepare-sample, prepare-references,    the public inputs and the Proseg and Segger
         prepare-baselines, compare-inputs      runs, rebuilt from the original downloads
    1-2  prepare-training, prepare-inference   inputs and run tables for ebbf
    3    adapt, references, contamination, ...  the analyses (cached)
    5    package                                one archive per stage
         check-inputs                           which inputs the deposit holds

Every analysis command takes --n-workers / --worker-id so it can be sharded across
a SLURM array; each worker takes a contiguous slice of the task list.
"""
from __future__ import annotations

import argparse
import os
import sys

from ebbf_analysis import adapters
from ebbf_analysis import registry as reg
from ebbf_analysis.config import configure


def shard(tasks: list, n_workers: int, worker_id: int) -> list:
    k, r = divmod(len(tasks), n_workers)
    start = worker_id * k + min(worker_id, r)
    return tasks[start:start + k + (1 if worker_id < r else 0)]


def _run_adapt(args) -> int:
    tasks = [(c, m) for c in args.samples for m in args.methods]
    tasks = shard(tasks, args.n_workers, args.worker_id)
    n_done = n_skipped = n_failed = 0
    for cancer, method in tasks:
        try:
            path = adapters.adapt(cancer, method, recompute=args.recompute)
            print(f"[ok] {method} {cancer} -> {path}", file=sys.stderr)
            n_done += 1
        except FileNotFoundError as e:
            print(f"[skip] {method} {cancer}: missing input ({e})", file=sys.stderr)
            n_skipped += 1
        except Exception as e:
            if args.strict:
                raise
            print(f"[fail] {method} {cancer}: {type(e).__name__}: {e}", file=sys.stderr)
            n_failed += 1
    print(f"done: built={n_done} skipped={n_skipped} failed={n_failed}", file=sys.stderr)
    return 1 if n_failed else 0


def _run_references(args) -> int:
    from ebbf_analysis.references import build_references
    samples = shard(list(args.samples), args.n_workers, args.worker_id)
    failures = build_references(samples, force_rebuild=args.force)
    print(f"done: {len(samples) - len(failures)} ok, {len(failures)} failed", file=sys.stderr)
    return 1 if failures else 0


def _run_tasks(label, tasks, fn, strict: bool) -> int:
    n_ok = n_failed = 0
    for task in tasks:
        try:
            fn(*task)
            n_ok += 1
        except Exception as e:
            if strict:
                raise
            print(f"[fail] {label} {task}: {type(e).__name__}: {e}", file=sys.stderr)
            n_failed += 1
    print(f"done: {n_ok} ok, {n_failed} failed", file=sys.stderr)
    return 1 if n_failed else 0


def _run_contamination(args) -> int:
    from ebbf_analysis.analyses import contamination as ca
    tasks = [t for t in ca.tasks(args.task_source) if t[0] in set(args.samples)]
    tasks = shard(tasks, args.n_workers, args.worker_id)
    print(f"[contamination] {len(tasks)} (cancer, version, method) tasks on this worker",
          file=sys.stderr)

    def run(cancer, version, method):
        print(f"[contamination] {cancer} / {method} / {version}", file=sys.stderr)
        ca.compute_all_metrics(cancer=cancer, method=method, version=version,
                               recompute=args.recompute)
        if not args.skip_null and method == ca.NULL_METHOD:
            ca.bleed_null_comparison(cancer=cancer, method=method, version=version,
                                     n_null_draws=args.n_null_draws, recompute=args.recompute)
    return _run_tasks("contamination", tasks, run, args.strict)


def _run_bleed_attribution(args) -> int:
    from ebbf_analysis.analyses import bleed_attribution as ba
    samples = shard(list(args.samples), args.n_workers, args.worker_id)
    return _run_tasks("bleed-attribution", [(c,) for c in samples],
                      lambda c: ba.dataset_summaries(c, recompute=args.recompute),
                      args.strict)


def _ebbf_cohort(samples) -> list:
    """(cancer,) for samples with an EBB&Flow output."""
    from ebbf_analysis import io
    have = [c for c in samples if io.check_adata_exists(c, reg.EBBF, reg.RELEASE)]
    missing = sorted(set(samples) - set(have))
    if missing:
        print(f"skipping {len(missing)} sample(s) with no EBB&Flow output: "
              f"{missing}", file=sys.stderr)
    return [(c,) for c in have]


def _split_command(module: str, fn: str, **fixed):
    """Run analyses.<module>.<fn>(cancer, method='EBB&Flow', version) per sample."""
    def run(args) -> int:
        import importlib
        mod = importlib.import_module(f"ebbf_analysis.analyses.{module}")
        samples = list(args.samples)
        if args.include_linghua:
            samples += [c for c in reg.LINGHUA_CANCERS if c not in samples]
        tasks = shard(_ebbf_cohort(samples), args.n_workers, args.worker_id)
        extra = {k: getattr(args, k) for k in fixed}
        variants = (mod._TYPING_SOURCES if extra.get("typing_source") == "both"
                    else [extra.get("typing_source")]) if "typing_source" in extra else [None]

        def one(cancer):
            for variant in variants:
                kw = {} if variant is None else {"typing_source": variant}
                print(f"[{module}] {cancer} {variant or ''}", file=sys.stderr)
                getattr(mod, fn)(cancer=cancer, method=reg.EBBF, version=reg.RELEASE,
                                 recompute=args.recompute, **kw)
        return _run_tasks(module, tasks, one, args.strict)
    return run


def _per_sample_command(label, fn):
    """Run fn(cancer, args) for each requested sample that has an EBB&Flow
    output (sharded across workers)."""
    def run(args) -> int:
        tasks = _ebbf_cohort(list(args.samples))
        return _run_tasks(label, shard(tasks, args.n_workers, args.worker_id),
                          lambda c: fn(c, args), args.strict)
    return run


def _run_denovo(cancer, args):
    from ebbf_analysis.analyses import denovo_cell
    denovo_cell.denovo_cell_loads(cancer, reg.RELEASE, recompute=args.recompute)
    denovo_cell.denovo_quality_comparator_table(cancer, reg.RELEASE, recompute=args.recompute)


def _run_denovo_size(cancer, args):
    from ebbf_analysis.analyses import denovo_size
    denovo_size.compute_all(cancer, reg.RELEASE, recompute=args.recompute)


def _run_orphan(cancer, args):
    from ebbf_analysis.analyses import orphan_recovery
    orphan_recovery.orphan_recovery(cancer=cancer, version=reg.RELEASE, recompute=args.recompute)


def _run_denovo_umap(cancer, args):
    from ebbf_analysis.analyses import denovo_umap
    for profile in denovo_umap.PROFILES:
        denovo_umap.run_sample(cancer, profile, recompute=args.recompute, version=reg.RELEASE)


def _run_vessel_wall(args) -> int:
    from ebbf_analysis.analyses import vessel_wall
    if args.status:
        print(vessel_wall.cache_status().to_string(index=False))
        return 0
    if not (args.build or args.merge):
        print("nothing to do: pass --build, --merge or --status", file=sys.stderr)
        return 2
    if args.build:
        vessel_wall.build(quantities=args.quantities, n_workers=args.n_workers,
                          worker_id=args.worker_id, recompute=args.recompute)
    if args.merge:
        vessel_wall.merge(quantities=args.quantities)
    return 0


def _run_nuclear_ablation(args) -> int:
    from ebbf_analysis.analyses import nuclear_ablation as na
    if not (args.build or args.status):
        print("nothing to do: pass --build or --status", file=sys.stderr)
        return 2
    if args.all_pairs:
        pairs = shard(na.linghua_pairs(), args.n_workers, args.worker_id)
        # `example` is a single-pair artifact (fixed seed cell); never part of a sweep.
        want = [a for a in (args.artifacts or na._SWEEP_ARTIFACTS) if a != "example"]
    else:
        if bool(args.model_cancer) != bool(args.data_cancer):
            print("--model-cancer and --data-cancer go together", file=sys.stderr)
            return 2
        pairs = [(args.model_cancer or na.MODEL_CANCER, args.data_cancer or na.DATA_CANCER)]
        want = args.artifacts

    if args.status:
        for model_c, data_c in pairs:
            na.configure_pair(model_c, data_c)
            print(f"{model_c} -> {data_c}")
            print(na.cache_status().to_string(index=False))
        return 0

    def run(model_c, data_c):
        na.configure_pair(model_c, data_c)
        print(f"[nuclear-ablation] {model_c} -> {data_c}", file=sys.stderr)
        na.build(artifacts=want, recompute=args.recompute)
    return _run_tasks("nuclear-ablation", pairs, run, args.strict)


def _run_example_search(args) -> int:
    from ebbf_analysis.analyses import nuclear_ablation_example_search as es
    if not (args.search or args.rank):
        print("pass --search and/or --rank", file=sys.stderr)
        return 2
    if args.search:
        es.search(args.n_workers, args.worker_id, args.n_candidates)
    if args.rank:
        es.rank(args.top_k)
    return 0


def _run_check_inputs(args) -> int:
    from ebbf_analysis import inputs
    df = inputs.check(args.samples, sizes=args.sizes)
    print(inputs.report(df, max_missing=args.show))
    n_missing = int((~df["exists"]).sum())
    total = f", {inputs.human(df['bytes'].fillna(0).sum())} on disk" if args.sizes else ""
    print(f"\n{len(df) - n_missing}/{len(df)} inputs present{total}")
    return 1 if n_missing else 0


def _run_prepare_training(args) -> int:
    from ebbf_analysis import runs
    runs.write_table(runs.training_runs(args.samples), args.table)
    return 0


def _run_prepare_inference(args) -> int:
    from ebbf_analysis import runs
    runs.write_table(runs.inference_runs(args.samples, args.kind), args.table)
    return 0


def _downloads(args) -> str:
    d = args.downloads or os.environ.get("EBBF_DOWNLOADS")
    if not d:
        raise SystemExit("set --downloads or $EBBF_DOWNLOADS to the downloads folder "
                         "(docs/PUBLIC_DATA.md)")
    return os.path.abspath(os.path.expanduser(d))


def _run_prepare_sample(args) -> int:
    from ebbf_analysis.prepare.bundle import prepare_sample
    for sample in args.samples:
        prepare_sample(sample, _downloads(args), overwrite=args.overwrite)
    return 0


def _run_prepare_references(args) -> int:
    from ebbf_analysis.prepare.references import prepare_references
    return 1 if prepare_references(_downloads(args)) else 0


def _run_prepare_baselines(args) -> int:
    from ebbf_analysis import runs
    from ebbf_analysis.prepare import baselines
    runs.write_table(baselines.runs(_downloads(args), args.samples), args.table)
    return 0


def _run_compare_inputs(args) -> int:
    from ebbf_analysis.prepare.compare import compare
    n = sum(compare(sample, args.against) for sample in args.samples)
    return 1 if n else 0


def _run_package(args) -> int:
    from ebbf_analysis import package
    from ebbf_analysis.inputs import human
    plan = package.plan(args.stages)
    for stage, (n, size) in package.summarize(plan).items():
        print(f"{stage:12s} {n:8d} files  {human(size)}")
    if args.dry_run:
        return 0
    package.write(plan, args.dest, checksums=not args.no_checksums)
    return 0


def _add_common(p, samples_default):
    p.add_argument("--samples", nargs="+", default=list(samples_default),
                   choices=list(reg.ALL_CANCERS), metavar="SAMPLE")
    p.add_argument("--recompute", action="store_true", help="ignore cached results")
    p.add_argument("--strict", action="store_true",
                   help="re-raise errors instead of logging and moving on")
    p.add_argument("--n-workers", type=int, default=1)
    p.add_argument("--worker-id", type=int, default=0)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ebbf-analysis")
    p.add_argument("--deposit", help="the deposit folder (default: $EBBF_DEPOSIT)")
    p.add_argument("--output", help="where the analyses and figures write (default: "
                                    "$EBBF_OUTPUT, else the deposit)")
    sub = p.add_subparsers(dest="stage", required=True)

    ci = sub.add_parser("check-inputs", help="report which input files are present / missing")
    ci.add_argument("--samples", nargs="+", default=list(reg.ALL_CANCERS),
                    choices=list(reg.ALL_CANCERS), metavar="SAMPLE")
    ci.add_argument("--show", type=int, default=10, help="missing paths listed per group")
    ci.add_argument("--sizes", action="store_true", help="also total the size of each group")
    ci.set_defaults(func=_run_check_inputs)

    from ebbf_analysis.prepare import SOURCES
    public = sorted(SOURCES)

    def downloads_arg(sp):
        sp.add_argument("--downloads", help="the downloads folder (default: $EBBF_DOWNLOADS)")

    ps = sub.add_parser("prepare-sample",
                        help="stage 0: build public samples' bundles from the downloads")
    ps.add_argument("samples", nargs="+", choices=public, metavar="SAMPLE")
    ps.add_argument("--overwrite", action="store_true", help="rebuild an existing bundle")
    downloads_arg(ps)
    ps.set_defaults(func=_run_prepare_sample)

    pr = sub.add_parser("prepare-references",
                        help="stage 0: set up the scRNAseq references from the downloads")
    downloads_arg(pr)
    pr.set_defaults(func=_run_prepare_references)

    pb = sub.add_parser("prepare-baselines",
                        help="stage 0: write the Proseg and Segger run table")
    pb.add_argument("--samples", nargs="+", default=None, choices=public, metavar="SAMPLE")
    pb.add_argument("--table", required=True, help="run table to write (TSV)")
    downloads_arg(pb)
    pb.set_defaults(func=_run_prepare_baselines)

    pc = sub.add_parser("compare-inputs",
                        help="check rebuilt bundles against the same samples in another deposit")
    pc.add_argument("samples", nargs="+", choices=public, metavar="SAMPLE")
    pc.add_argument("--against", required=True, help="the other deposit")
    pc.set_defaults(func=_run_compare_inputs)

    pt = sub.add_parser("prepare-training",
                        help="stage 1: write the training configs and the training run table")
    pt.add_argument("--samples", nargs="+", default=list(reg.ALL_CANCERS),
                    choices=list(reg.ALL_CANCERS), metavar="SAMPLE")
    pt.add_argument("--table", required=True, help="run table to write (TSV)")
    pt.set_defaults(func=_run_prepare_training)

    pi = sub.add_parser("prepare-inference",
                        help="stage 2: write the inference inputs and the inference run table")
    pi.add_argument("--samples", nargs="+", default=list(reg.ALL_CANCERS),
                    choices=list(reg.ALL_CANCERS), metavar="SAMPLE",
                    help="target samples (default: all)")
    pi.add_argument("--kind", choices=["diagonal", "cross", "all"], default="all",
                    help="diagonal: each model on its own sample; cross: on the other samples "
                         "of its cohort")
    pi.add_argument("--table", required=True, help="run table to write (TSV)")
    pi.set_defaults(func=_run_prepare_inference)

    pk = sub.add_parser("package", help="stage 5: write one archive per pipeline stage")
    pk.add_argument("--dest", required=True, help="folder for the archives (outside the deposit)")
    pk.add_argument("--stages", nargs="+", default=None, metavar="STAGE",
                    help="stages to archive (default: all)")
    pk.add_argument("--no-checksums", action="store_true", help="skip sha256 in the manifests")
    pk.add_argument("--dry-run", action="store_true", help="list what each archive would hold")
    pk.set_defaults(func=_run_package)

    a = sub.add_parser("adapt", help="convert baseline outputs to canonical adata.h5ad")
    a.add_argument("--methods", nargs="+", default=list(adapters.ADAPTERS),
                   choices=list(adapters.ADAPTERS))
    a.add_argument("--samples", nargs="+", default=list(reg.ALL_CANCERS),
                   choices=list(reg.ALL_CANCERS), metavar="SAMPLE")
    a.add_argument("--recompute", action="store_true")
    a.add_argument("--strict", action="store_true",
                   help="re-raise unexpected errors instead of skipping")
    a.add_argument("--n-workers", type=int, default=1)
    a.add_argument("--worker-id", type=int, default=0)
    a.set_defaults(func=_run_adapt)

    r = sub.add_parser("references", help="build the cached scRNAseq references "
                                          "(run once before the analyses)")
    r.add_argument("--samples", nargs="+", default=list(reg.ALL_CANCERS),
                   choices=list(reg.ALL_CANCERS), metavar="SAMPLE")
    r.add_argument("--force", action="store_true", help="rebuild even if cached")
    r.add_argument("--n-workers", type=int, default=1)
    r.add_argument("--worker-id", type=int, default=0)
    r.set_defaults(func=_run_references)

    c = sub.add_parser("contamination", help="Fig 1 metrics, bleed and the bleed null")
    _add_common(c, reg.ALL_CANCERS)
    c.add_argument("--task-source", choices=["benchmark", "cross", "both"], default="both",
                   help="benchmark: MM / Proseg / Segger / EBB&Flow per sample; "
                        "cross: EBB&Flow (cross) model-transfer grid")
    c.add_argument("--skip-null", action="store_true", help="skip the bleed null")
    c.add_argument("--n-null-draws", type=int, default=5)
    c.set_defaults(func=_run_contamination)

    from ebbf_analysis.analyses.bleed_attribution import DATASETS
    b = sub.add_parser("bleed-attribution", help="supplementary bleed attribution")
    _add_common(b, DATASETS)
    b.set_defaults(func=_run_bleed_attribution)

    # Fig. 3: split cells. Cohort = every sample outside the lung cohort (add --include-linghua).
    non_linghua = [c for c in reg.ALL_CANCERS if c not in reg.LINGHUA_CANCERS]
    for name, module, fn, help_ in (
            ("split-cells", "split_cell", "compute_all_split_metrics",
             "split families, entropy, permutation tests and geometry"),
            ("split-discriminant", "split_discriminant", "compute_all_split_discriminant",
             "daughter-vs-singlet discriminant statistics"),
            ("split-embedding", "split_embedding", "compute_all_split_embedding",
             "daughter / parent embeddings and kNN statistics"),
            ("split-neighborhood", "split_neighborhood", "compute_all_split_neighborhood",
             "split-family neighbourhood composition")):
        sp = sub.add_parser(name, help=help_)
        _add_common(sp, non_linghua)
        sp.add_argument("--include-linghua", action="store_true")
        fixed = {}
        if module == "split_neighborhood":
            sp.add_argument("--typing-source", dest="typing_source", default="both",
                            choices=["mm", "ebbflow_anchored", "both"])
            fixed["typing_source"] = None
        sp.set_defaults(func=_split_command(module, fn, **fixed))

    # Fig. 4: de novo cells, size, nucleus-free-cell recovery, joint embedding, vessel wall.
    for name, help_, pool, fn in (
            ("denovo", "per-cell transcript budget and the cross-method quality comparator",
             reg.LINGHUA_CANCERS, _run_denovo),
            ("denovo-size", "de novo vs anchored cell size", reg.ALL_CANCERS, _run_denovo_size),
            ("orphan-recovery", "orphan-recovery null", reg.LINGHUA_CANCERS, _run_orphan),
            ("denovo-umap", "joint de novo / anchored embedding and mixing (Fig 3h)",
             reg.LINGHUA_CANCERS, _run_denovo_umap)):
        sp = sub.add_parser(name, help=help_)
        _add_common(sp, pool)
        sp.set_defaults(func=_per_sample_command(name, fn))

    vw = sub.add_parser("vessel-wall", help="vessel-wall ordering, permutation null and aSMA")
    vw.add_argument("--build", action="store_true", help="build per-(quantity, sample) shards")
    vw.add_argument("--merge", action="store_true", help="merge shards (once, after --build)")
    vw.add_argument("--status", action="store_true", help="show which quantities are cached")
    vw.add_argument("--quantities", nargs="*", default=None,
                    choices=["ordering", "permnull", "asma"])
    vw.add_argument("--recompute", action="store_true")
    vw.add_argument("--n-workers", type=int, default=1)
    vw.add_argument("--worker-id", type=int, default=0)
    vw.set_defaults(func=_run_vessel_wall)

    # Supplement: nucleus ablation (the paired inference needs the [gpu] extra).
    na = sub.add_parser("nuclear-ablation",
                        help="cross-inference nucleus ablation (GPU for the inference stages)")
    na.add_argument("--build", action="store_true")
    na.add_argument("--status", action="store_true")
    na.add_argument("--artifacts", nargs="*", default=None,
                    choices=["manifest", "transcripts", "clusters", "ablation", "recovery",
                             "example"])
    na.add_argument("--model-cancer", default=None, help="sample the model was trained on")
    na.add_argument("--data-cancer", default=None, help="held-out sample it is applied to")
    na.add_argument("--all-pairs", action="store_true",
                    help="every ordered pair of Linghua samples (shard with --n-workers)")
    na.add_argument("--recompute", action="store_true")
    na.add_argument("--strict", action="store_true")
    na.add_argument("--n-workers", type=int, default=1)
    na.add_argument("--worker-id", type=int, default=0)
    na.set_defaults(func=_run_nuclear_ablation)

    es = sub.add_parser("nuclear-ablation-example-search",
                        help="search for the qualitative example's seed cell (GPU) / rank hits")
    es.add_argument("--search", action="store_true")
    es.add_argument("--rank", action="store_true")
    es.add_argument("--n-candidates", type=int, default=400)
    es.add_argument("--top-k", type=int, default=24)
    es.add_argument("--n-workers", type=int, default=1)
    es.add_argument("--worker-id", type=int, default=0)
    es.set_defaults(func=_run_example_search)
    return p


def main(argv=None) -> int:
    from ebbf_analysis.config import ConfigError
    from ebbf_analysis.package import PackageError
    from ebbf_analysis.prepare import PrepareError
    args = _parser().parse_args(argv)
    if args.deposit or args.output:
        configure(args.deposit, args.output)
    try:
        return args.func(args)
    except (ConfigError, PackageError, PrepareError) as e:
        print(f"ebbf-analysis: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
