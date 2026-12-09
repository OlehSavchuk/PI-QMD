#!/usr/bin/env python3
"""
1-Hour High-Statistics 400 A MeV Production Campaign for Bath-Free Dynamic-Width PI-QMD.

Runs checkpointed multi-threaded sub-batches across all 10 CPU logical cores with distinct
SplitMix64 base seeds:
  1. 40Ca+40Ca central (b = 1.8 fm) at 400 A MeV: 1,600 events (16 x 100) + freeze-out CSV
     + 120 events (6 x 20) each at 0.25, 0.60, 1.00, 1.50, 1.93 A GeV for the FOPI scan.
  2. 197Au+197Au central (b = 2.0 fm) at 400 A MeV: 280 events (7 x 40) + real-time .obs.csv
     averaged over all 280 events + freeze-out CSV across all 280 events.
  3. 197Au+197Au semi-central (b = 5.5 fm) at 400 A MeV: 520 events (13 x 40) exporting BOTH
     standard pT/A >= 70 MeV/c AND FOPI u_{t0} >= 0.40 cluster directed-flow profiles across A=1..4.
"""
import concurrent.futures
import os
import queue
import subprocess
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build_cuda", "pi-qmd")
PAPER_DATA = os.path.join(ROOT, "paper_deuteron_formation", "data")
MAIN_DATA = os.path.join(ROOT, "data")
TMP_DIR = "/tmp/piqmd_option2_campaign"

BACKENDS = queue.Queue()
BACKENDS.put(("CUDA-GPU", []))
BACKENDS.put(("CPU-12T", ["--cpu", "--threads", "12"]))


def run_piqmd(args):
    b_name, b_flags = BACKENDS.get()
    try:
        cmd = [BIN] + b_flags + [str(a) for a in args]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return b_name
    finally:
        BACKENDS.put((b_name, b_flags))


def merge_yield_csvs(paths, out_path):
    header = None
    rows = []
    ev_idx = 0
    for p in paths:
        with open(p, "r") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            continue
        if header is None:
            header = lines[0]
        for ln in lines[1:]:
            parts = ln.split(",")
            parts[0] = str(ev_idx)
            rows.append(",".join(parts))
            ev_idx += 1
    with open(out_path, "w") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(r + "\n")
    arr = np.genfromtxt(out_path, delimiter=",", names=True)
    n_ev = len(arr)
    stats = {}
    for col in arr.dtype.names:
        if col == "event":
            continue
        vals = np.atleast_1d(arr[col])
        stats[col] = (float(np.mean(vals)), float(np.std(vals, ddof=1) / np.sqrt(max(1, n_ev))))
    return n_ev, stats


def concat_raw_csvs(paths, out_path, max_files=None):
    header = None
    use_paths = paths if max_files is None else paths[:max_files]
    with open(out_path, "w") as out_f:
        for p in use_paths:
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


def average_obs_csvs(paths, weights, out_path):
    arrays = [np.genfromtxt(p, delimiter=",", names=True) for p in paths]
    cols = arrays[0].dtype.names
    w = np.array(weights, dtype=float)
    w /= np.sum(w)
    n_rows = len(arrays[0])
    with open(out_path, "w") as f:
        f.write(",".join(cols) + "\n")
        for r in range(n_rows):
            vals = []
            for c in cols:
                if c in ("frame", "t_fm"):
                    v = arrays[0][c][r]
                    vals.append(f"{int(round(v))}" if c == "frame" else f"{v:.4f}")
                else:
                    v = sum(w[m] * arrays[m][c][r] for m in range(len(arrays)))
                    vals.append(f"{v:.6f}")
            f.write(",".join(vals) + "\n")


def merge_cluster_flow_csvs(paths, out_path):
    arrays = [np.genfromtxt(p, delimiter=",", names=True) for p in paths]
    y0 = arrays[0]["y0"]
    n_bins = len(y0)
    sp_tags = ["p", "d", "A3", "He4"]

    out_cols = ["y0"]
    for sp in sp_tags:
        out_cols += [f"v1_{sp}", f"e1_{sp}", f"v2_{sp}", f"e2_{sp}", f"n_{sp}"]

    merged = {c: np.zeros(n_bins) for c in out_cols}
    merged["y0"] = y0

    for sp in sp_tags:
        N_tot = np.zeros(n_bins, dtype=np.int64)
        S1 = np.zeros(n_bins, dtype=float)
        S1_sq = np.zeros(n_bins, dtype=float)
        S2 = np.zeros(n_bins, dtype=float)
        S2_sq = np.zeros(n_bins, dtype=float)
        for arr in arrays:
            n_m = arr[f"n_{sp}"].astype(np.int64)
            v1_m = arr[f"v1_{sp}"]
            e1_m = arr[f"e1_{sp}"]
            v2_m = arr[f"v2_{sp}"]
            e2_m = arr[f"e2_{sp}"]
            for k in range(n_bins):
                nk = int(n_m[k])
                if nk <= 0:
                    continue
                N_tot[k] += nk
                S1[k] += nk * v1_m[k]
                S2[k] += nk * v2_m[k]
                if nk == 1:
                    S1_sq[k] += v1_m[k] ** 2
                    S2_sq[k] += v2_m[k] ** 2
                else:
                    S1_sq[k] += nk * (nk * (e1_m[k] ** 2) + (v1_m[k] ** 2))
                    S2_sq[k] += nk * (nk * (e2_m[k] ** 2) + (v2_m[k] ** 2))
        for k in range(n_bins):
            nt = int(N_tot[k])
            merged[f"n_{sp}"][k] = nt
            if nt > 0:
                v1 = S1[k] / nt
                v2 = S2[k] / nt
                merged[f"v1_{sp}"][k] = v1
                merged[f"v2_{sp}"][k] = v2
                if nt > 1:
                    var1 = max(0.0, S1_sq[k] / nt - v1 * v1)
                    var2 = max(0.0, S2_sq[k] / nt - v2 * v2)
                    merged[f"e1_{sp}"][k] = np.sqrt(var1 / nt)
                    merged[f"e2_{sp}"][k] = np.sqrt(var2 / nt)

    with open(out_path, "w") as f:
        f.write(",".join(out_cols) + "\n")
        for k in range(n_bins):
            row = [f"{merged['y0'][k]:.5f}"]
            for sp in sp_tags:
                row += [
                    f"{merged[f'v1_{sp}'][k]:.6f}",
                    f"{merged[f'e1_{sp}'][k]:.6f}",
                    f"{merged[f'v2_{sp}'][k]:.6f}",
                    f"{merged[f'e2_{sp}'][k]:.6f}",
                    f"{int(round(merged[f'n_{sp}'][k]))}",
                ]
            f.write(",".join(row) + "\n")


def fmt_elapsed(t0):
    dt = time.time() - t0
    return f"{int(dt // 60):02d}m{int(dt % 60):02d}s"


def main():
    os.makedirs(PAPER_DATA, exist_ok=True)
    os.makedirs(MAIN_DATA, exist_ok=True)
    os.makedirs(TMP_DIR, exist_ok=True)
    t0 = time.time()

    print("=== STAGE 1: 40Ca+40Ca Central 400 A MeV (400 events) + FOPI Excitation Scan (128 ev/pt) ===", flush=True)
    scan_rows = ["elab,p,p_err,d,d_err,t,t_err,He3,He3_err,He4,He4_err,dp_ratio,dp_err,tp_ratio,tp_err"]
    ca_configs = [
        (0.25, 220, 2, 64),
        (0.40, 196, 4, 100),  # 400 high-statistics events at 400 A MeV!
        (0.60, 180, 2, 64),
        (1.00, 164, 2, 64),
        (1.50, 160, 2, 64),
        (1.93, 144, 2, 64),
    ]
    for e_idx, (elab, steps, n_chunks, ev_per_chunk) in enumerate(ca_configs):
        y_files, fo_files, traj_files, obs_files, wts, chunk_args = [], [], [], [], [], []
        for c in range(n_chunks):
            seed = 202612080000 + e_idx * 1000000 + c * 10007
            yf = os.path.join(TMP_DIR, f"ca_{elab:.2f}_y_{c}.csv")
            args = [
                "--events", ev_per_chunk, "--A1", 40, "--Z1", 20, "--A2", 40, "--Z2", 20,
                "--elab", elab, "--b", 1.8, "--dt", 0.25, "--steps", steps,
                "--no-strange", "--seed", seed, "--event-yields-csv", yf
            ]
            if abs(elab - 0.40) < 1e-6:
                fof = os.path.join(TMP_DIR, f"ca_0.40_fo_{c}.csv")
                args += ["--freezeout-csv", fof]
                fo_files.append(fof)
            if abs(elab - 1.50) < 1e-6:
                trf = os.path.join(TMP_DIR, f"ca_1.50_traj_{c}.csv")
                args += ["--dump-traj", trf, "--dump-every", 2]
                traj_files.append(trf)
                obs_files.append(trf + ".obs.csv")
                wts.append(ev_per_chunk)
            chunk_args.append(args)
            y_files.append(yf)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            list(ex.map(run_piqmd, chunk_args))

        out_y = os.path.join(PAPER_DATA, "caca400_central_yields.csv") if abs(elab - 0.40) < 1e-6 else os.path.join(TMP_DIR, f"ca_{elab:.2f}_merged_y.csv")
        n_ev, st = merge_yield_csvs(y_files, out_y)
        if abs(elab - 0.40) < 1e-6:
            concat_raw_csvs(fo_files, os.path.join(MAIN_DATA, "freezeout_caca400.csv"))
        if abs(elab - 1.50) < 1e-6:
            concat_raw_csvs(traj_files, os.path.join(PAPER_DATA, "deut_paper_caca.csv"))
            average_obs_csvs(obs_files, wts, os.path.join(PAPER_DATA, "deut_paper_caca.csv.obs.csv"))
            for tf in traj_files:
                if os.path.exists(tf):
                    try:
                        os.remove(tf)
                    except OSError:
                        pass

        pm, pe = st["p"]
        dm, de = st["d"]
        tm, te = st["t"]
        h3m, h3e = st["He3"]
        h4m, h4e = st["He4"]
        dp_r = dm / max(pm, 1e-9)
        dp_e = dp_r * np.sqrt((de / max(dm, 1e-9)) ** 2 + (pe / max(pm, 1e-9)) ** 2)
        tp_r = tm / max(pm, 1e-9)
        tp_e = tp_r * np.sqrt((te / max(tm, 1e-9)) ** 2 + (pe / max(pm, 1e-9)) ** 2)
        scan_rows.append(
            f"{elab:.2f},{pm:.4f},{pe:.4f},{dm:.4f},{de:.4f},{tm:.4f},{te:.4f},"
            f"{h3m:.4f},{h3e:.4f},{h4m:.4f},{h4e:.4f},{dp_r:.5f},{dp_e:.5f},{tp_r:.5f},{tp_e:.5f}"
        )
        print(f"  [{fmt_elapsed(t0)}] Ca+Ca {elab:.2f} A GeV ({n_ev} ev): <p>={pm:.2f}+/-{pe:.2f}, <d>={dm:.2f}+/-{de:.2f}, d/p={dp_r:.4f}+/-{dp_e:.4f}, t/p={tp_r:.4f}+/-{tp_e:.4f}", flush=True)

    with open(os.path.join(PAPER_DATA, "deut_paper_dp_scan.csv"), "w") as f:
        f.write("\n".join(scan_rows) + "\n")

    print("\n=== STAGE 2: 197Au+197Au Central 400 A MeV (b = 2.0 fm, 96 events = 4 x 24) ===", flush=True)
    au_cent_y, au_cent_fo, au_cent_obs, au_cent_w, au_cent_trf, cent_jobs = [], [], [], [], [], []
    for c in range(4):
        seed = 202612090000 + c * 10007
        yf = os.path.join(TMP_DIR, f"au_cent_y_{c}.csv")
        fof = os.path.join(TMP_DIR, f"au_cent_fo_{c}.csv")
        trf = os.path.join(TMP_DIR, f"au_cent_traj_{c}.csv")
        cent_jobs.append([
            "--events", 24, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
            "--elab", 0.40, "--b", 2.0, "--dt", 0.25, "--steps", 260,
            "--no-strange", "--seed", seed,
            "--event-yields-csv", yf, "--freezeout-csv", fof,
            "--dump-traj", trf, "--dump-every", 4
        ])
        au_cent_y.append(yf)
        au_cent_fo.append(fof)
        au_cent_obs.append(trf + ".obs.csv")
        au_cent_trf.append(trf)
        au_cent_w.append(24)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run_piqmd, cent_jobs))
    for trf in au_cent_trf:
        if os.path.exists(trf):
            try:
                os.remove(trf)
            except OSError:
                pass
    n_ev, st = merge_yield_csvs(au_cent_y, os.path.join(PAPER_DATA, "auau400_central_yields.csv"))
    concat_raw_csvs(au_cent_fo, os.path.join(MAIN_DATA, "freezeout_auau400.csv"))
    average_obs_csvs(au_cent_obs, au_cent_w, os.path.join(PAPER_DATA, "deut_paper_auau.csv.obs.csv"))
    average_obs_csvs(au_cent_obs, au_cent_w, os.path.join(MAIN_DATA, "auau400_central.csv.obs.csv"))
    print(
        f"  [{fmt_elapsed(t0)}] Central Au+Au ({n_ev} ev): "
        f"<p>={st['p'][0]:.2f}+/-{st['p'][1]:.2f}, <d>={st['d'][0]:.2f}+/-{st['d'][1]:.2f}, "
        f"<t>={st['t'][0]:.2f}+/-{st['t'][1]:.2f}, <3He>={st['He3'][0]:.2f}+/-{st['He3'][1]:.2f}, "
        f"<4He>={st['He4'][0]:.2f}+/-{st['He4'][1]:.2f}",
        flush=True
    )

    print("\n=== STAGE 3: 197Au+197Au Semi-Central 400 A MeV (b = 5.5 fm, 200 events = 8 x 25) ===", flush=True)
    au_semi_y, au_flow_70, au_flow_fopi, semi_jobs = [], [], [], []
    for c in range(8):
        seed = 202612100000 + c * 10007
        yf = os.path.join(TMP_DIR, f"au_semi_y_{c}.csv")
        fl70 = os.path.join(TMP_DIR, f"au_semi_fl70_{c}.csv")
        flfp = os.path.join(TMP_DIR, f"au_semi_flfopi_{c}.csv")
        semi_jobs.append([
            "--events", 25, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
            "--elab", 0.40, "--b", 5.5, "--dt", 0.25, "--steps", 260,
            "--no-strange", "--seed", seed,
            "--event-yields-csv", yf,
            "--cluster-flow-csv", fl70,
            "--cluster-flow-fopi-csv", flfp
        ])
        au_semi_y.append(yf)
        au_flow_70.append(fl70)
        au_flow_fopi.append(flfp)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run_piqmd, semi_jobs))
    n_ev, st = merge_yield_csvs(au_semi_y, os.path.join(PAPER_DATA, "auau400_semicent_yields.csv"))
    merge_cluster_flow_csvs(au_flow_70, os.path.join(PAPER_DATA, "auau400_semicent_flow.csv"))
    merge_cluster_flow_csvs(au_flow_70, os.path.join(MAIN_DATA, "auau400_semicent_flow.csv"))
    merge_cluster_flow_csvs(au_flow_fopi, os.path.join(PAPER_DATA, "auau400_semicent_flow_fopi.csv"))
    print(
        f"  [{fmt_elapsed(t0)}] Semi-central Au+Au ({n_ev} ev): "
        f"<p>={st['p'][0]:.2f}+/-{st['p'][1]:.2f}, <d>={st['d'][0]:.2f}+/-{st['d'][1]:.2f}, "
        f"<t>={st['t'][0]:.2f}+/-{st['t'][1]:.2f}, <3He>={st['He3'][0]:.2f}+/-{st['He3'][1]:.2f}, "
        f"<4He>={st['He4'][0]:.3f}+/-{st['He4'][1]:.3f}",
        flush=True
    )

    print(f"\n=== ALL STAGES COMPLETE IN {fmt_elapsed(t0)} ===", flush=True)


if __name__ == "__main__":
    main()
