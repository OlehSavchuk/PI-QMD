#!/usr/bin/env python3
"""Recalculate 3D PI-QMD deuteron & light-cluster benchmarks with dynamical 3x3 widths,
in-medium nucleon energy-width smearing, and exact microcanonical 3->2 Kallen neighbor recoil."""
import os
import re
import subprocess
import time

ROOT = "/Users/olehsavchuk/Documents/SWE/PI-QMD"
BIN = os.path.join(ROOT, "build", "pi-qmd")
DATA = os.path.join(ROOT, "paper_deuteron_formation", "data")


def run_cmd(tag, args):
    t0 = time.time()
    print(f"[{tag}] running: {' '.join(str(a) for a in args)}", flush=True)
    out = subprocess.check_output([BIN] + [str(a) for a in args], text=True)
    dt = time.time() - t0
    print(f"[{tag}] finished in {dt:.1f}s", flush=True)
    return out


def parse_yields(txt):
    """Extract post-decay yields from pi-qmd summary output, or fall back to event-yields CSV."""
    res = {}
    for line in txt.splitlines():
        if "Post-decay" in line or "Final" in line or "<p>" in line:
            for k in ["p", "n", "d", "t", "3He", "He3", "4He", "He4", "A*"]:
                m = re.search(rf"<{re.escape(k)}>\s*=\s*([0-9.]+)", line)
                if m:
                    res[k] = float(m.group(1))
    return res


def mean_from_yields_csv(csv_path):
    import numpy as np
    arr = np.genfromtxt(csv_path, delimiter=",", names=True)
    cols = arr.dtype.names
    out = {}
    for c in cols:
        out[c] = float(np.mean(arr[c]))
    return out


def main():
    os.makedirs(DATA, exist_ok=True)
    tmp_dir = "/tmp/piqmd_recalc"
    os.makedirs(tmp_dir, exist_ok=True)

    # 1. Ca+Ca FOPI excitation scan (0.25 .. 1.93 A GeV, 32 events each) + 1.50 A GeV trajectory dump
    scan_rows = ["elab,p,d,t,He3,He4,dp_ratio,tp_ratio"]
    ca400_yields = None
    for elab, steps in [(0.25, 220), (0.40, 196), (0.60, 180), (1.00, 164), (1.50, 160), (1.93, 144)]:
        y_csv = os.path.join(tmp_dir, f"caca_y_{elab:.2f}.csv")
        extra = ["--event-yields-csv", y_csv, "--no-strange"]
        if abs(elab - 1.50) < 1e-6:
            extra += ["--dump-traj", os.path.join(DATA, "deut_paper_caca.csv"), "--dump-every", 2]
        txt = run_cmd(f"CaCa_{elab:.2f}", [
            "--events", 32, "--A1", 40, "--Z1", 20, "--A2", 40, "--Z2", 20,
            "--elab", elab, "--b", 1.8, "--dt", 0.25, "--steps", steps
        ] + extra)
        yd = mean_from_yields_csv(y_csv)
        print(f"  Ca+Ca {elab:.2f} A GeV columns:", yd, flush=True)
        p_v = yd.get("p_post", yd.get("p", 1.0))
        d_v = yd.get("d_post", yd.get("d", 0.0))
        t_v = yd.get("t_post", yd.get("t", 0.0))
        h3_v = yd.get("He3_post", yd.get("He3", 0.0))
        h4_v = yd.get("He4_post", yd.get("He4", 0.0))
        dp_r = d_v / max(p_v, 1e-6)
        tp_r = t_v / max(p_v, 1e-6)
        scan_rows.append(f"{elab},{p_v:.3f},{d_v:.3f},{t_v:.3f},{h3_v:.3f},{h4_v:.3f},{dp_r:.4f},{tp_r:.4f}")
        if abs(elab - 0.40) < 1e-6:
            ca400_yields = (p_v, d_v, t_v, h3_v, h4_v)

    with open(os.path.join(DATA, "deut_paper_dp_scan.csv"), "w") as f:
        f.write("\n".join(scan_rows) + "\n")
    print("Saved updated deut_paper_dp_scan.csv!")

    # 2. Central Au+Au 0.40 A GeV (16 events)
    au_y_csv = os.path.join(tmp_dir, "auau400_central_y.csv")
    au_traj = os.path.join(DATA, "deut_paper_auau.csv")
    run_cmd("AuAu_0.40_central", [
        "--events", 16, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
        "--elab", 0.40, "--b", 2.0, "--dt", 0.25, "--steps", 260, "--no-strange",
        "--dump-traj", au_traj, "--dump-every", 4,
        "--event-yields-csv", au_y_csv
    ])
    if os.path.exists(au_traj):
        os.remove(au_traj)  # keep .obs.csv only
    au_yd = mean_from_yields_csv(au_y_csv)
    print("  Au+Au 0.40 central yields:", au_yd, flush=True)

    # 3. Semi-central Au+Au 0.40 A GeV directed flow (32 events, b = 5.5 fm)
    au_semi_csv = os.path.join(tmp_dir, "auau400_semi_y.csv")
    run_cmd("AuAu_0.40_semicentral", [
        "--events", 32, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
        "--elab", 0.40, "--b", 5.5, "--dt", 0.25, "--steps", 260, "--no-strange",
        "--cluster-flow-csv", os.path.join(DATA, "auau400_semicent_flow.csv"),
        "--event-yields-csv", au_semi_csv
    ])
    au_semi_yd = mean_from_yields_csv(au_semi_csv)
    print("  Au+Au 0.40 semi-central yields:", au_semi_yd, flush=True)


if __name__ == "__main__":
    main()
