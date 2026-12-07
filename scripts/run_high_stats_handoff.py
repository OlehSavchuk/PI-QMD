#!/usr/bin/env python3
"""Turnkey high-statistics & referee-sensitivity suite for PI-QMD (CPU or CUDA GPU)."""
import math
import os
import re
import shutil
import subprocess
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build_handoff")
BIN = os.path.join(BUILD, "pi-qmd")
OUT = os.path.join(ROOT, "handoff_results")

def build_binary():
    os.makedirs(BUILD, exist_ok=True)
    has_nvcc = shutil.which("nvcc") is not None
    cmake_cmd = ["cmake", "-S", ROOT, "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release",
                 f"-DPIQMD_ENABLE_CUDA={'ON' if has_nvcc else 'OFF'}"]
    print(f"[Build] Configuring PI-QMD (CUDA={'ON' if has_nvcc else 'OFF'})...", flush=True)
    subprocess.check_call(cmake_cmd)
    subprocess.check_call(["cmake", "--build", BUILD, "-j"])
    subprocess.check_call(["ctest", "--test-dir", BUILD, "--output-on-failure"])

def run_pi(tag, args):
    print(f"[Run] {tag}: {' '.join(str(a) for a in args)}", flush=True)
    txt = subprocess.check_output([BIN] + [str(a) for a in args], text=True)
    with open(os.path.join(OUT, f"{tag}.log"), "w") as f:
        f.write(txt)
    return txt

def sqrt_s_nn(elab):
    m = 0.938918
    return math.sqrt(2 * m * m + 2 * m * (m + elab))

def main():
    os.makedirs(OUT, exist_ok=True)
    build_binary()

    # 1. Smooth real-time central density & cluster evolution (Fig. 2 / Fig. 7) + 120 fm/c conservation check
    run_pi("caca1500_central_400ev", [
        "--events", 400, "--A1", 40, "--Z1", 20, "--A2", 40, "--Z2", 20,
        "--elab", 1.50, "--b", 1.8, "--dt", 0.25, "--steps", 160, "--no-strange",
        "--dump-traj", os.path.join(OUT, "deut_paper_caca.csv"), "--dump-every", 2,
        "--event-yields-csv", os.path.join(OUT, "yields_caca1500.csv")])
    if os.path.exists(os.path.join(OUT, "deut_paper_caca.csv")):
        os.remove(os.path.join(OUT, "deut_paper_caca.csv"))  # keep compact .obs.csv

    run_pi("auau400_central_300ev", [
        "--events", 300, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
        "--elab", 0.40, "--b", 2.0, "--dt", 0.25, "--steps", 260, "--no-strange",
        "--dump-traj", os.path.join(OUT, "deut_paper_auau.csv"), "--dump-every", 4,
        "--freezeout-csv", os.path.join(OUT, "freezeout_auau400.csv"),
        "--event-yields-csv", os.path.join(OUT, "yields_auau400_central.csv")])
    if os.path.exists(os.path.join(OUT, "deut_paper_auau.csv")):
        os.remove(os.path.join(OUT, "deut_paper_auau.csv"))

    run_pi("auau400_central_late120fm_128ev", [
        "--events", 128, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
        "--elab", 0.40, "--b", 2.0, "--dt", 0.25, "--steps", 480, "--no-strange",
        "--dump-traj", os.path.join(OUT, "auau400_late120.csv"), "--dump-every", 8])
    if os.path.exists(os.path.join(OUT, "auau400_late120.csv")):
        os.remove(os.path.join(OUT, "auau400_late120.csv"))

    # 2. Semi-central Au+Au 400 A MeV (400 events): BOTH pT/A>=70 and exact FOPI u_t0>=0.40 across A=1..4!
    run_pi("auau400_semicent_flow_400ev", [
        "--events", 400, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
        "--elab", 0.40, "--b", 5.5, "--dt", 0.25, "--steps", 260, "--no-strange",
        "--cluster-flow-csv", os.path.join(OUT, "auau400_semicent_flow_pt70.csv"),
        "--cluster-flow-fopi-csv", os.path.join(OUT, "auau400_semicent_flow_ut040.csv"),
        "--event-yields-csv", os.path.join(OUT, "yields_auau400_semicent.csv")])

    # 3. Ca+Ca 400 A MeV freeze-out + FOPI excitation scan (400 events/pt) + +/-20% bath sensitivity
    for elab, steps in [(0.25, 220), (0.40, 196), (0.60, 180), (0.80, 170), (1.00, 164), (1.50, 152), (1.93, 144)]:
        extra = ["--freezeout-csv", os.path.join(OUT, "freezeout_caca400.csv")] if abs(elab - 0.40) < 1e-6 else []
        run_pi(f"caca_scan_e{elab:.2f}", [
            "--events", 400, "--A1", 40, "--Z1", 20, "--A2", 40, "--Z2", 20,
            "--elab", elab, "--b", 1.8, "--dt", 0.25, "--steps", steps, "--no-strange",
            "--event-yields-csv", os.path.join(OUT, f"yields_caca_e{elab:.2f}.csv")] + extra)

    sens_variants = [
        ("g0_lo", ["--gamma0", 0.20]), ("g0_hi", ["--gamma0", 0.30]),
        ("wc_lo", ["--omega-c0", 22.4]), ("wc_hi", ["--omega-c0", 33.6]),
        ("ap_lo", ["--alpha-pauli", 0.68]), ("ap_hi", ["--alpha-pauli", 1.02]),
    ]
    for vtag, vflags in sens_variants:
        for elab, steps in [(0.40, 196), (1.00, 164), (1.93, 144)]:
            run_pi(f"sens_{vtag}_caca_e{elab:.2f}", [
                "--events", 200, "--A1", 40, "--Z1", 20, "--A2", 40, "--Z2", 20,
                "--elab", elab, "--b", 1.8, "--dt", 0.25, "--steps", steps, "--no-strange",
                "--event-yields-csv", os.path.join(OUT, f"sens_{vtag}_caca_e{elab:.2f}.csv")] + vflags)
        run_pi(f"sens_{vtag}_auau400", [
            "--events", 128, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
            "--elab", 0.40, "--b", 2.0, "--dt", 0.25, "--steps", 260, "--no-strange",
            "--event-yields-csv", os.path.join(OUT, f"sens_{vtag}_auau400.csv")] + vflags)

    # 4. High-statistics HADES & STAR strangeness, hypernuclei, and Lambda polarization (Fig. 8)
    for elab, steps, ms in [(1.23, 136, 220), (1.58, 128, 55), (2.00, 120, 28), (2.91, 112, 20), (4.00, 104, 14)]:
        run_pi(f"hyp_central_auau_e{elab:.2f}", [
            "--events", 160, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
            "--elab", elab, "--b", 3.3, "--dt", 0.25, "--steps", steps, "--strange-oversample", ms,
            "--event-yields-csv", os.path.join(OUT, f"yields_hyp_auau_e{elab:.2f}.csv")])

    pol_configs = [
        ("AuAu", 197, 79, 1.23, 7.4, 124, 180, 128),
        ("AgAg", 108, 47, 1.58, 6.0, 108, 90,  160),
        ("AuAu", 197, 79, 2.00, 7.5, 114, 35,  128),
        ("AuAu", 197, 79, 2.91, 7.6, 108, 22,  160),
        ("AuAu", 197, 79, 4.00, 7.6, 100, 16,  128),
        ("AuAu", 197, 79, 6.00, 7.6, 92,  12,  128),
        ("AuAu_b2", 197, 79, 2.91, 2.0, 112, 14, 128),
        ("AuAu_b5", 197, 79, 2.91, 5.0, 110, 16, 128),
        ("AuAu_b9", 197, 79, 2.91, 9.5, 104, 28, 128),
    ]
    for sname, A, Z, elab, bfm, steps, ms, ev in pol_configs:
        run_pi(f"pol_{sname}_e{elab:.2f}_b{bfm:.1f}", [
            "--events", ev, "--A1", A, "--Z1", Z, "--A2", A, "--Z2", Z,
            "--elab", elab, "--b", bfm, "--dt", 0.25, "--steps", steps, "--strange-oversample", ms])

    # Unpolarized-birth control test at sqrt(s_NN) = 2.55 GeV (Ag+Ag) & 3.00 GeV (Au+Au)
    run_pi("pol_unpolbirth_AgAg_e1.58", [
        "--events", 128, "--A1", 108, "--Z1", 47, "--A2", 108, "--Z2", 47,
        "--elab", 1.58, "--b", 6.0, "--dt", 0.25, "--steps", 108, "--strange-oversample", 90, "--unpol-lambda-birth"])
    run_pi("pol_unpolbirth_AuAu_e2.91", [
        "--events", 128, "--A1", 197, "--Z1", 79, "--A2", 197, "--Z2", 79,
        "--elab", 2.91, "--b", 7.6, "--dt", 0.25, "--steps", 108, "--strange-oversample", 22, "--unpol-lambda-birth"])

    tar_out = os.path.join(ROOT, "PI-QMD_high_stats_results.tar.gz")
    with tarfile.open(tar_out, "w:gz") as tf:
        tf.add(OUT, arcname="handoff_results")
    print(f"\n[Done] Packaged all high-statistics CSVs and logs into: {tar_out}", flush=True)

if __name__ == "__main__":
    main()
