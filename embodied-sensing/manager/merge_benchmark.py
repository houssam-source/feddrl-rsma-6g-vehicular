"""Merge results/manager_eval.json into results/benchmark.json as method 'ours_qwen',
then regenerate RESULTS_BENCHMARK.md."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
bench_path = ROOT / "results" / "benchmark.json"
mgr_path = ROOT / "results" / "manager_eval.json"

bench = json.loads(bench_path.read_text())
mgr = json.loads(mgr_path.read_text())

added = 0
for scen, rec in mgr["results"].items():
    if scen in bench["results"]:
        bench["results"][scen]["ours_qwen"] = rec
        added += 1
if "ours_qwen" not in bench["methods"]:
    bench["methods"].append("ours_qwen")
bench["manager_agreement"] = mgr["agreement"]
bench_path.write_text(json.dumps(bench, indent=2), encoding="utf-8")
print(f"merged ours_qwen into {added} scenarios; agreement = "
      f"{mgr['agreement']['accuracy']:.3f} (n={mgr['agreement']['n_val']})")

# regenerate the markdown (same generator, now with the extra method)
import subprocess, sys
subprocess.run([sys.executable, str(ROOT / "sim" / "build_benchmark_md.py")], check=True)
