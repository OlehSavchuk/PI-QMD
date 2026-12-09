#!/usr/bin/env python3
"""
High-Statistics Option 2 Benchmark Suite (CUDA RTX 3060 + 12-Thread CPU):
  1. Central 40Ca+40Ca FOPI Excitation Scan (0.25 .. 1.93 A GeV, 96 events/energy)
  2. Central 40Ca+40Ca Fixed-Spatial-Width Option 2 control (0.40, 1.00, 1.93 A GeV, 64 events/energy)
  3. Central 197Au+197Au 400 A MeV (b = 2.0 fm, 32 events = 2 x 16) light-nuclei hierarchy & freeze-out
"""
import concurrent.futures
import os
import queue
import re
import subprocess
import threading
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build_cuda", "pi-qmd")
OUT_DIR = os.path.join(ROOT, "data", "option2_benchmark")
A_PART_CENTRAL_CACA = 68.5

ENERGIES = [
    (0.25, 220),
    (0.40, 196),
    (0.60, 180),
    (1.00, 164),
    (1.50, 160),
    (1.93, 144),
]


def parse_stdout(txt):
    m_var = re.search(r"Stopping var_xz\s*=\s*([0-9.eE+-]+)", txt)
    m_pi = re.search(r"<pi \+ Delta>\s*=\s*([0-9.eE+-]+)", txt)
    return {
        "var_xz": float(m_var.group(1)) if m_var else 0.0,
        "pi_plus_delta": float(m_pi.group(1)) if m_pi else 0.0,
    }


def merge_and_summarize_yields(paths, merged_out=None):
    rows = []
    header = None
    ev_id = 0
    for p in paths:
        with open(p, "r") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            continue
        if header is None:
            header = lines[0]
        for ln in lines[1:]:
            parts = ln.split(",")
            parts[0] = str(ev_id)
            rows.append(",".join(parts))
            ev_id += 1
    target = merged_out if merged_out else paths[0]
    if merged_out:
        with open(merged_out, "w") as f:
            f.write(header + "\n")
            for r in rows:
                f.write(r + "\n")
    arr = np.genfromtxt(target, delimiter=",", names=True)
    n = len(np.atleast_1d(arr["p"]))
    res = {"n_ev": n}
    for col in ("p", "n", "d", "t", "He3", "He4"):
        v = np.atleast_1d(arr[col]).astype(float)
        res[col] = float(np.mean(v))
        res[f"{col}_err"] = float(np.std(v, ddof=1) / np.sqrt(max(1, n)))
    pm, pe = res["p"], res["p_err"]
    dm, de = res["d"], res["d_err"]
    tm, te = res["t"], res["t_err"]
    dp = dm / max(pm, 1e-9)
    dp_e = dp * np.sqrt((de / max(dm, 1e-9)) ** 2 + (pe / max(pm, 1e-9)) ** 2) if dm > 0 else 0.0
    tp = tm / max(pm, 1e-9)
    tp_e = tp * np.sqrt((te / max(tm, 1e-9)) ** 2 + (pe / max(pm, 1e-9)) ** 2) if tm > 0 else 0.0
    res["dp_ratio"] = dp
    res["dp_err"] = dp_e
    res["tp_ratio"] = tp
    res["tp_err"] = tp_e
    return res


def concat_csvs(paths, out_path):
    header = None
    with open(out_path, "w") as out_f:
        for p in paths:
            if not os.path.exists(p):
                continue
            with open(p, "r") as in_f:
                for idx, ln in enumerate(in_f):
                    if idx == 0:
                        if header is None:
                            header = ln
                            out_f.write(header)
                    else:
                        out_f.write(ln)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = []

    # 1. Option 2 Full Dynamic FOPI Ca+Ca scan (96 events/energy)
    for e_idx, (elab, steps) in enumerate(ENERGIES):
        seed = 20261208 + e_idx * 1009
        tag = f"opt2_full_e{elab:.2f}"
        y_csv = os.path.join(OUT_DIR, f"{tag}_yields.csv")
        args = [
            "--events", 96, "--A1", 40, "--Z1", 20, "--A2", 40, "--Z2", 20,
            "--elab", elab, "--b", 1.8, "--dt", 0.25, "--steps", steps,
            "--no-strange", "--seed", seed, "--event-yields-csv", y_csv,
        ]
        fo_csv = None
        if abs(elab - 0.40) < 1e-6:
            fo_csv = os.path.join(OUT_DIR, "opt2_freezeout_caca400.csv")
            args += ["--freezeout-csv", fo_csv]
        jobs.append(("caca_full", elab, tag, args, y_csv, fo_csv))

    # 2. Option 2 Fixed-Spatial control (64 events/energy)
    for e_idx, (elab, steps) in enumerate(ENERGIES):
        seed = 20261208 + e_idx * 1009
        tag = f"opt2_fixsp_e{elab:.2f}"
        y_csv = os.path.join(OUT_DIR, f"{tag}_yields.csv")
        args = [
            "--events", 64, "--A1", 40, "--Z1", 20, "--A2", 40, "--Z2", 20,
            "--elab", elab, "--b", 1.8, "--dt", 0.25, "--steps", steps,
            "--no-strange", "--fixed-spatial-w", "--seed", seed,
            "--event-yields-csv", y_csv,
        ]
        jobs.append(("caca_fixsp", elab, tag, args, y_csv, None))

    # 3. Central 197Au+197Au 400 A MeV (2 chunks x 20 events = 40 events across GPU + CPU!)
    for chunk in range(2):
        seed = 20261290 + chunk * 10007
        tag = f"opt2_auau400_c{chunk}"
        y_csv = os.path.join(OUT_DIR, f"{tag}_yields.csv")
        fo_csv = os.path.join(OUT_DIR, f"{tag}_fo.csv")
        args = [
            "--events", 20, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
            "--elab", 0.40, "--b", 2.0, "--dt", 0.25, "--steps", 260,
            "--no-strange", "--seed", seed,
            "--event-yields-csv", y_csv, "--freezeout-csv", fo_csv,
        ]
        jobs.append(("auau_cent", chunk, tag, args, y_csv, fo_csv))

    backends = queue.Queue()
    backends.put(("CUDA-GPU", []))
    backends.put(("CPU-12T", ["--cpu", "--threads", "12"]))

    results = {}
    lock = threading.Lock()
    t0 = time.time()

    def worker(jb):
        kind, key, tag, args, y_csv, fo_csv = jb
        b_name, b_flags = backends.get()
        try:
            txt = subprocess.check_output([BIN] + b_flags + [str(a) for a in args], text=True)
            with open(os.path.join(OUT_DIR, f"{tag}.log"), "w") as f:
                f.write(txt)
            m = parse_stdout(txt)
            y = merge_and_summarize_yields([y_csv])
            m.update(y)
            m["y_csv"] = y_csv
            m["fo_csv"] = fo_csv
            with lock:
                results[(kind, key)] = m
                print(
                    f"[{time.time()-t0:5.1f}s | {b_name:8s}] {tag:22s} -> "
                    f"<p>={m['p']:.2f}, <d>={m['d']:.2f} (d/p={m['dp_ratio']:.3f}), "
                    f"<t>={m['t']:.2f} (t/p={m['tp_ratio']:.4f}), <3He>={m['He3']:.2f}, <4He>={m['He4']:.2f}",
                    flush=True,
                )
        finally:
            backends.put((b_name, b_flags))

    print(f"Launching {len(jobs)} Option 2 benchmark jobs across [CUDA RTX 3060 + 12-thread CPU]...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(worker, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    cols = [
        "elab", "p", "p_err", "d", "d_err", "t", "t_err", "He3", "He3_err", "He4", "He4_err",
        "dp_ratio", "dp_err", "tp_ratio", "tp_err", "pi_plus_delta", "mpi_apart", "var_xz"
    ]
    for kind, fname in [("caca_full", "opt2_fopi_scan_full_dyn.csv"), ("caca_fixsp", "opt2_fopi_scan_fixed_spatial.csv")]:
        with open(os.path.join(OUT_DIR, fname), "w") as f:
            f.write(",".join(cols) + "\n")
            for elab, _ in ENERGIES:
                m = results[(kind, elab)]
                mpi = m["pi_plus_delta"] / A_PART_CENTRAL_CACA
                f.write(
                    f"{elab:.2f},{m['p']:.4f},{m['p_err']:.4f},{m['d']:.4f},{m['d_err']:.4f},"
                    f"{m['t']:.4f},{m['t_err']:.4f},{m['He3']:.4f},{m['He3_err']:.4f},"
                    f"{m['He4']:.4f},{m['He4_err']:.4f},{m['dp_ratio']:.5f},{m['dp_err']:.5f},"
                    f"{m['tp_ratio']:.5f},{m['tp_err']:.5f},{m['pi_plus_delta']:.4f},{mpi:.5f},{m['var_xz']:.4f}\n"
                )

    au_y_paths = [results[("auau_cent", c)]["y_csv"] for c in range(2)]
    au_fo_paths = [results[("auau_cent", c)]["fo_csv"] for c in range(2)]
    au_sum = merge_and_summarize_yields(au_y_paths, os.path.join(OUT_DIR, "opt2_auau400_central_yields.csv"))
    concat_csvs(au_fo_paths, os.path.join(OUT_DIR, "opt2_freezeout_auau400.csv"))
    print(
        f"\n[Option 2 Central Au+Au 400 AMeV ({au_sum['n_ev']} ev)]: "
        f"<p>={au_sum['p']:.2f}+/-{au_sum['p_err']:.2f}, "
        f"<d>={au_sum['d']:.2f}+/-{au_sum['d_err']:.2f}, "
        f"<t>={au_sum['t']:.2f}+/-{au_sum['t_err']:.2f}, "
        f"<3He>={au_sum['He3']:.2f}+/-{au_sum['He3_err']:.2f}, "
        f"<4He>={au_sum['He4']:.2f}+/-{au_sum['He4_err']:.2f} "
        f"(FOPI: p=86.0+/-6.5, d=42.1+/-3.8, t=10.8+/-1.2, 3He=6.0+/-0.7, 4He=2.4+/-0.45)",
        flush=True,
    )
    print(f"Completed Option 2 benchmark in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
