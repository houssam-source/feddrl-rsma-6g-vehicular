"""One-command entry point for the FedDRL-RSMA simulation and WSDM-style experiments.

Usage:
    python main.py --config config.yaml            # full 5-seed experiment suite
    python main.py --quick --workers 4             # fast end-to-end smoke run
    python main.py --plots-only                    # rebuild summary/tables/figures/report
    python main.py --workers 64 --skip-verify      # server run with 64 workers
"""

import argparse
import sys
import time
from pathlib import Path

import yaml


def main():
    p = argparse.ArgumentParser(description="FedDRL-RSMA 6G vehicular simulation & experiments")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true", help="Fast smoke run (12 rounds, 1 seed)")
    p.add_argument("--plots-only", action="store_true", help="Only rebuild summary, tables, figures, report")
    p.add_argument("--skip-verify", action="store_true", help="Skip equation/constraint verification")
    p.add_argument("--workers", type=int, default=None, help="Parallel worker processes")
    p.add_argument("--max-runs", type=int, default=None, help="Limit number of training runs")
    p.add_argument("--force", action="store_true", help="Ignore cached per-run JSONs")
    p.add_argument("--pdf", action="store_true", help="Also compile the WSDM-style PDF report")
    args = p.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.quick:
        cfg["training"]["rounds"] = 12
        cfg["training"]["val_episodes"] = 2
        cfg["training"]["test_episodes"] = 3
        cfg["training"]["steps_per_episode"] = 16
        cfg["training"]["eval_every_rounds"] = 4
        cfg["seed_list"] = [42]

    if not args.plots_only and not args.skip_verify:
        from experiments.verify import main as verify_main
        rc = verify_main()
        if rc != 0:
            print("[main] verification failed; aborting.", file=sys.stderr)
            return rc

    if not args.plots_only:
        from experiments.runner import execute_suite
        execute_suite(
            cfg,
            out_root=args.out,
            quick=args.quick,
            max_runs=args.max_runs,
            force=args.force,
            num_workers=args.workers,
        )

    from experiments.evaluate import build_summary
    summary = build_summary(cfg, args.out)
    print(f"[main] summary built from {summary['n_runs']} runs across {len(summary['groups'])} groups")

    from experiments.tables import generate_tables
    tables = generate_tables(cfg, args.out)
    print(f"[main] wrote {len(tables)} table files")

    from experiments.plotting import generate_all_figures
    figs = generate_all_figures(cfg, args.out)
    print(f"[main] wrote {len(figs)} figure files")

    from experiments.report import write_results_report
    rep = write_results_report(cfg, args.out)
    print(f"[main] wrote results report -> {rep}")

    if args.pdf:
        from experiments.build_pdf import build_pdf
        pdf_path = build_pdf(cfg, args.out)
        print(f"[main] wrote PDF report -> {pdf_path}")

    print(f"[main] all done in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
