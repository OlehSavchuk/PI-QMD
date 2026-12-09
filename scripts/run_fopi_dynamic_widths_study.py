#!/usr/bin/env python3
"""
FOPI 40Ca+40Ca Energy Scan & Dynamic-Width Physics Study (CUDA GPU + Multi-Core CPU).

Compares three wave-packet width regimes across E_lab = 0.25 .. 1.93 A GeV:
  1. full_dyn      : Dynamic 3x3 spatial widths (Ar, Ai, dv_disp) + dynamic off-shell energy widths (Z_E)
  2. fixed_spatial : Frozen spatial packets (--fixed-spatial-w) + dynamic off-shell energy widths (Z_E)
  3. fixed_both    : Frozen spatial & energy widths (--fixed-w, strictly on-shell fixed Gaussian QMD)

Also runs semi-central (b = 3.8 fm) collective flow v1(y0), v2(y0) at 0.40 and 1.50 A GeV,
and exports real-time .obs.csv evolution of packet widths, density, pions, and light clusters.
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
OUT_DIR = os.path.join(ROOT, "data", "dynamic_widths_fopi_study")

ENERGIES = [
    (0.25, 220),
    (0.40, 196),
    (0.60, 180),
    (1.00, 164),
    (1.50, 160),
    (1.93, 144),
]

REGIMES = [
    ("full_dyn", []),
    ("fixed_spatial", ["--fixed-spatial-w"]),
    ("fixed_both", ["--fixed-w"]),
]

# Geometric participant nucleon number for central 40Ca+40Ca at b = 1.8 fm (FOPI ERAT central cut ~ 68.5)
A_PART_CENTRAL_CACA = 68.5


def parse_stdout_metrics(txt):
    m_var = re.search(r"Stopping var_xz\s*=\s*([0-9.eE+-]+)", txt)
    m_pi = re.search(r"<pi \+ Delta>\s*=\s*([0-9.eE+-]+)", txt)
    m_wall = re.search(r"Wall time:\s*([0-9.eE+-]+)\s*s", txt)
    m_sl = re.search(r"Midrapidity slope dv1/dy0\s*=\s*([0-9.eE+-]+)", txt)
    m_v2 = re.search(r"Midrapidity v2\(\|y0\|<0\.45\)\s*=\s*([0-9.eE+-]+)", txt)

    # Parse last table row for final sig_T and sig_L
    sig_T, sig_L = 0.85, 0.85
    for line in reversed(txt.splitlines()):
        parts = line.split()
        if len(parts) == 9:
            try:
                float(parts[0])
                sig_T = float(parts[7])
                sig_L = float(parts[8])
                break
            except ValueError:
                continue

    return {
        "var_xz": float(m_var.group(1)) if m_var else 0.0,
        "pi_plus_delta": float(m_pi.group(1)) if m_pi else 0.0,
        "wall_s": float(m_wall.group(1)) if m_wall else 0.0,
        "dv1_dy0": float(m_sl.group(1)) if m_sl else 0.0,
        "v2_mid": float(m_v2.group(1)) if m_v2 else 0.0,
        "sig_T_final": sig_T,
        "sig_L_final": sig_L,
    }


def summarize_yields(csv_path):
    arr = np.genfromtxt(csv_path, delimiter=",", names=True)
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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs = []

    # 1. Central FOPI Excitation Scan (6 energies x 3 width regimes, 64 events each)
    for e_idx, (elab, steps) in enumerate(ENERGIES):
        seed = 20261208 + e_idx * 1009
        for r_name, r_flags in REGIMES:
            tag = f"scan_{r_name}_e{elab:.2f}"
            y_csv = os.path.join(OUT_DIR, f"{tag}_yields.csv")
            args = [
                "--events", 64, "--A1", 40, "--Z1", 20, "--A2", 40, "--Z2", 20,
                "--elab", elab, "--b", 1.8, "--dt", 0.25, "--steps", steps,
                "--no-strange", "--seed", seed, "--event-yields-csv", y_csv,
            ] + r_flags
            traj_tmp = None
            if abs(elab - 0.40) < 1e-6 or abs(elab - 1.50) < 1e-6:
                traj_tmp = os.path.join(OUT_DIR, f"{tag}_traj.csv")
                args += ["--dump-traj", traj_tmp, "--dump-every", 2]
            jobs.append(("scan", r_name, elab, tag, args, y_csv, traj_tmp))

    # 2. Semi-central Flow Comparison (b = 3.8 fm, 0.40 & 1.50 A GeV, 96 events each)
    for e_idx, (elab, steps) in enumerate([(0.40, 196), (1.50, 160)]):
        seed = 20261250 + e_idx * 1009
        for r_name, r_flags in REGIMES:
            tag = f"flow_{r_name}_e{elab:.2f}"
            y_csv = os.path.join(OUT_DIR, f"{tag}_yields.csv")
            fl_csv = os.path.join(OUT_DIR, f"{tag}_all.csv")
            cl_csv = os.path.join(OUT_DIR, f"{tag}_clusters_fopi.csv")
            args = [
                "--events", 96, "--A1", 40, "--Z1", 20, "--A2", 40, "--Z2", 20,
                "--elab", elab, "--b", 3.8, "--dt", 0.25, "--steps", steps,
                "--no-strange", "--seed", seed,
                "--event-yields-csv", y_csv,
                "--flow-csv", fl_csv,
                "--cluster-flow-fopi-csv", cl_csv,
            ] + r_flags
            jobs.append(("flow", r_name, elab, tag, args, y_csv, None))

    # Heterogeneous worker pool: slot 0 = CUDA GPU, slot 1 = 12-thread CPU
    backends = queue.Queue()
    backends.put(("CUDA-GPU", []))
    backends.put(("CPU-12T", ["--cpu", "--threads", "12"]))

    results = {}
    lock = threading.Lock()
    t0 = time.time()

    def run_job(job):
        jtype, r_name, elab, tag, args, y_csv, traj_tmp = job
        b_label, b_flags = backends.get()
        try:
            cmd = [BIN] + b_flags + [str(a) for a in args]
            txt = subprocess.check_output(cmd, text=True)
            with open(os.path.join(OUT_DIR, f"{tag}.log"), "w") as f:
                f.write(txt)
            if traj_tmp and os.path.exists(traj_tmp):
                os.remove(traj_tmp)  # retain lightweight .traj.csv.obs.csv
            m = parse_stdout_metrics(txt)
            y = summarize_yields(y_csv)
            m.update(y)
            m["backend"] = b_label
            with lock:
                results[(jtype, r_name, elab)] = m
                elapsed = time.time() - t0
                print(
                    f"[{elapsed:5.1f}s | {b_label:8s}] {tag:28s} -> "
                    f"d/p={m['dp_ratio']:.3f}+/-{m['dp_err']:.3f}, "
                    f"<pi+D>={m['pi_plus_delta']:.2f}, var_xz={m['var_xz']:.3f}, "
                    f"sigT={m['sig_T_final']:.2f} fm",
                    flush=True,
                )
        finally:
            backends.put((b_label, b_flags))

    print(f"Launching {len(jobs)} jobs across heterogeneous [CUDA RTX 3060 + 12-thread CPU]...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_job, jb) for jb in jobs]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    # Write consolidated scan summary CSVs per regime
    cols = [
        "elab", "p", "p_err", "d", "d_err", "t", "t_err", "He3", "He3_err", "He4", "He4_err",
        "dp_ratio", "dp_err", "tp_ratio", "tp_err", "pi_plus_delta", "mpi_apart",
        "var_xz", "sig_T_final", "sig_L_final"
    ]
    for r_name, _ in REGIMES:
        out_csv = os.path.join(OUT_DIR, f"fopi_scan_{r_name}.csv")
        with open(out_csv, "w") as f:
            f.write(",".join(cols) + "\n")
            for elab, _ in ENERGIES:
                m = results[("scan", r_name, elab)]
                mpi_ap = m["pi_plus_delta"] / A_PART_CENTRAL_CACA
                row = [
                    f"{elab:.2f}",
                    f"{m['p']:.4f}", f"{m['p_err']:.4f}",
                    f"{m['d']:.4f}", f"{m['d_err']:.4f}",
                    f"{m['t']:.4f}", f"{m['t_err']:.4f}",
                    f"{m['He3']:.4f}", f"{m['He3_err']:.4f}",
                    f"{m['He4']:.4f}", f"{m['He4_err']:.4f}",
                    f"{m['dp_ratio']:.5f}", f"{m['dp_err']:.5f}",
                    f"{m['tp_ratio']:.5f}", f"{m['tp_err']:.5f}",
                    f"{m['pi_plus_delta']:.4f}", f"{mpi_ap:.5f}",
                    f"{m['var_xz']:.4f}",
                    f"{m['sig_T_final']:.4f}", f"{m['sig_L_final']:.4f}",
                ]
                f.write(",".join(row) + "\n")

    # Write flow summary CSV
    flow_summary = os.path.join(OUT_DIR, "fopi_flow_summary.csv")
    with open(flow_summary, "w") as f:
        f.write("regime,elab,dv1_dy0,v2_mid,dp_ratio,dp_err,var_xz\n")
        for elab in (0.40, 1.50):
            for r_name, _ in REGIMES:
                m = results[("flow", r_name, elab)]
                f.write(
                    f"{r_name},{elab:.2f},{m['dv1_dy0']:.5f},{m['v2_mid']:.5f},"
                    f"{m['dp_ratio']:.5f},{m['dp_err']:.5f},{m['var_xz']:.4f}\n"
                )

    print(f"\nCompleted entire FOPI dynamic-widths study in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
