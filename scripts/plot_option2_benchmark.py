#!/usr/bin/env python3
"""
Generate 2x2 publication benchmark figure comparing Option 2 against previous HEAD (24ea250),
commit 751a968, Fixed Spatial Widths, and FOPI Ca+Ca / Au+Au experimental data:
  figures/option2_fopi_and_auau_benchmark.{png,pdf}
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper_deuteron_formation"))
from plot_style import apply_oleh_style, style_square_ax

OPT2_DIR = os.path.join(ROOT, "data", "option2_benchmark")
HEAD_STUDY_DIR = os.path.join(ROOT, "data", "dynamic_widths_fopi_study")
PAPER_DATA = os.path.join(ROOT, "paper_deuteron_formation", "data")
FIG_DIR = os.path.join(ROOT, "figures")


def extract_fo_stats(csv_path):
    d = np.genfromtxt(csv_path, delimiter=",", names=True)
    masks = [
        d["species"] == 1,
        d["species"] == 10,
        (d["species"] == 11) | (d["species"] == 12),
        d["species"] == 13,
    ]
    tm, te, rm, re_arr = [], [], [], []
    for m in masks:
        sp = d[m & (d["from_res"] == 0)]
        if len(sp) == 0:
            sp = d[m]
        tm.append(np.mean(sp["t_fo"]))
        te.append(np.std(sp["t_fo"]) / np.sqrt(max(1, len(sp))))
        rm.append(np.mean(sp["rho_fo"]))
        re_arr.append(np.std(sp["rho_fo"]) / np.sqrt(max(1, len(sp))))
    return np.array(tm), np.array(te), np.array(rm), np.array(re_arr)


def main():
    apply_oleh_style()
    art_dir = sys.argv[1] if len(sys.argv) > 1 else None

    opt2 = np.genfromtxt(os.path.join(PAPER_DATA, "deut_paper_dp_scan.csv"), delimiter=",", names=True)
    opt2_fsp = np.genfromtxt(os.path.join(OPT2_DIR, "opt2_fopi_scan_fixed_spatial.csv"), delimiter=",", names=True)
    head_scan = np.genfromtxt(os.path.join(HEAD_STUDY_DIR, "fopi_scan_full_dyn.csv"), delimiter=",", names=True)

    opt2_au = np.genfromtxt(os.path.join(PAPER_DATA, "auau400_central_yields.csv"), delimiter=",", names=True)
    opt2_ca400 = np.genfromtxt(os.path.join(PAPER_DATA, "caca400_central_yields.csv"), delimiter=",", names=True)

    # FOPI central 40Ca+40Ca data (Reisdorf et al., Nucl. Phys. A 848, 366, 2010)
    E_fopi = np.array([0.40, 0.60, 1.00, 1.50, 1.93])
    dp_fopi = np.array([0.451, 0.390, 0.324, 0.269, 0.230])
    dp_ferr = np.array([0.042, 0.036, 0.030, 0.026, 0.024])
    tp_fopi = np.array([0.079, 0.052, 0.035, 0.021, 0.015])
    tp_ferr = np.array([0.010, 0.007, 0.005, 0.004, 0.003])

    # Commit 751a968 reference
    E_751 = np.array([0.25, 0.40, 0.60, 1.00, 1.50, 1.93])
    dp_751 = np.array([0.4693, 0.4495, 0.4106, 0.3368, 0.2638, 0.2663])
    tp_751 = np.array([0.0641, 0.0530, 0.0374, 0.0265, 0.0222, 0.0074])

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 10.1))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel (a): FOPI N_d / N_p excitation scan
    ax1.errorbar(E_fopi, dp_fopi, yerr=dp_ferr, fmt="s", color="0.15", ms=5.8, capsize=3, zorder=6,
                 label=r"FOPI $^{40}$Ca+$^{40}$Ca $N_d/N_p$ (NPA 2010)")
    ax1.errorbar(opt2["elab"], opt2["dp_ratio"], yerr=opt2["dp_err"], fmt="o-", color="#059669", lw=2.5, ms=6.0, capsize=3, zorder=5,
                 label=r"Option 2 ($\omega_{\mathrm{rec}}^2 + \Sigma_{E,\mathrm{off}}^2$ + $3\leftrightarrow 2$ DB)")
    ax1.errorbar(head_scan["elab"], head_scan["dp_ratio"], yerr=head_scan["dp_err"], fmt="^--", color="#64748b", lw=1.9, ms=5.3, capsize=2.8,
                 label=r"Previous HEAD (24ea250, $\Sigma_{E,\mathrm{off}}$ only)")
    ax1.plot(E_751, dp_751, "d:", color="#d97706", lw=1.9, ms=5.3,
             label=r"Commit 751a968 (spatial $A_i$ + KMS)")
    ax1.errorbar(opt2_fsp["elab"], opt2_fsp["dp_ratio"], yerr=opt2_fsp["dp_err"], fmt="v-.", color="#2563eb", lw=1.9, ms=5.3, capsize=2.8,
                 label=r"Option 2 (--fixed-spatial-w)")
    ax1.set_xlim(0.15, 2.08)
    ax1.set_ylim(0.12, 0.66)
    ax1.set_xlabel(r"Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]")
    ax1.set_ylabel(r"Deuteron-to-proton ratio $N_d / N_p$")
    ax1.set_title(r"(a) Central $^{40}$Ca+$^{40}$Ca $N_d/N_p$: Option 2 vs. FOPI")
    ax1.legend(loc="upper right", fontsize=7.4)
    style_square_ax(ax1)

    # Panel (b): FOPI A=3 / p (N_t / N_p) excitation scan
    # For symmetric N=Z Ca+Ca, also compute isospin-averaged 0.5*(t+3He)/p for smooth precision alongside t/p
    opt2_a3p = 0.5 * (opt2["t"] + opt2["He3"]) / opt2["p"]
    opt2_a3e = 0.5 * np.sqrt(opt2["t_err"] ** 2 + opt2["He3_err"] ** 2) / opt2["p"]
    head_a3p = 0.5 * (head_scan["t"] + head_scan["He3"]) / head_scan["p"]
    head_a3e = 0.5 * np.sqrt(head_scan["t_err"] ** 2 + head_scan["He3_err"] ** 2) / head_scan["p"]
    fsp_a3p = 0.5 * (opt2_fsp["t"] + opt2_fsp["He3"]) / opt2_fsp["p"]
    fsp_a3e = 0.5 * np.sqrt(opt2_fsp["t_err"] ** 2 + opt2_fsp["He3_err"] ** 2) / opt2_fsp["p"]

    ax2.errorbar(E_fopi, tp_fopi, yerr=tp_ferr, fmt="s", color="0.15", ms=5.8, capsize=3, zorder=6,
                 label=r"FOPI $^{40}$Ca+$^{40}$Ca $N_t/N_p$ (NPA 2010)")
    ax2.errorbar(opt2["elab"], opt2_a3p, yerr=opt2_a3e, fmt="o-", color="#059669", lw=2.5, ms=6.0, capsize=3, zorder=5,
                 label=r"Option 2 $N_t/N_p$ (full dynamic)")
    ax2.errorbar(head_scan["elab"], head_a3p, yerr=head_a3e, fmt="^--", color="#64748b", lw=1.9, ms=5.3, capsize=2.8,
                 label=r"Previous HEAD (24ea250) $N_t/N_p$")
    ax2.plot(E_751, tp_751, "d:", color="#d97706", lw=1.9, ms=5.3,
             label=r"Commit 751a968 $N_t/N_p$")
    ax2.errorbar(opt2_fsp["elab"], fsp_a3p, yerr=fsp_a3e, fmt="v-.", color="#2563eb", lw=1.9, ms=5.3, capsize=2.8,
                 label=r"Option 2 (--fixed-spatial-w)")
    ax2.set_xlim(0.15, 2.08)
    ax2.set_ylim(0.0, 0.115)
    ax2.set_xlabel(r"Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]")
    ax2.set_ylabel(r"Triton-to-proton ratio $N_t / N_p$")
    ax2.set_title(r"(b) Central $^{40}$Ca+$^{40}$Ca $N_t/N_p$ fall-off vs. FOPI")
    ax2.legend(loc="upper right", fontsize=7.4)
    style_square_ax(ax2)

    # Panel (c): 400 A MeV Central Au+Au & Ca+Ca light-nuclei yields (p, d, t, 3He, 4He)
    idx_sp = np.arange(5)
    labels_sp = [r"$p$", r"$d$", r"$t$", r"$^{3}\mathrm{He}$", r"$^{4}\mathrm{He}$"]
    cols_sp = ["p", "d", "t", "He3", "He4"]

    au2_m = np.array([np.mean(opt2_au[c]) for c in cols_sp])
    au2_e = np.array([np.std(opt2_au[c], ddof=1) / np.sqrt(len(opt2_au)) for c in cols_sp])
    auh_m = np.array([108.27, 36.60, 5.81, 3.15, 1.09])
    auh_e = np.array([0.43,   0.34,  0.14, 0.10, 0.06])
    ca2_m = np.array([np.mean(opt2_ca400[c]) for c in cols_sp])
    ca2_e = np.array([np.std(opt2_ca400[c], ddof=1) / np.sqrt(len(opt2_ca400)) for c in cols_sp])
    fopi_au = np.array([86.0, 42.1, 10.8, 6.0, 2.4])
    fopi_ae = np.array([6.5,  3.8,  1.2,  0.7, 0.45])

    ax3.errorbar(idx_sp, fopi_au, yerr=fopi_ae, fmt="D", color="0.15", ms=5.8, capsize=3, zorder=6,
                 label=r"FOPI central $^{197}$Au+$^{197}$Au (NPA 2010)")
    ax3.errorbar(idx_sp, au2_m, yerr=au2_e, fmt="o-", color="#059669", lw=2.4, ms=6.0, capsize=3, zorder=5,
                 label=rf"Option 2 $^{{197}}$Au+$^{{197}}$Au ({len(opt2_au)} ev)")
    ax3.errorbar(idx_sp, auh_m, yerr=auh_e, fmt="^--", color="#64748b", lw=1.9, ms=5.2, capsize=2.8,
                 label=r"Previous HEAD $^{197}$Au+$^{197}$Au (280 ev)")
    ax3.errorbar(idx_sp, ca2_m, yerr=ca2_e, fmt="s-.", color="#2563eb", lw=2.0, ms=5.4, capsize=2.8,
                 label=rf"Option 2 $^{{40}}$Ca+$^{{40}}$Ca ({len(opt2_ca400)} ev, $N=Z$)")
    ax3.set_yscale("log")
    ax3.set_xticks(idx_sp)
    ax3.set_xticklabels(labels_sp)
    ax3.set_xlim(-0.35, 4.35)
    ax3.set_ylim(0.15, 380.0)
    ax3.set_xlabel("Light-nucleus species")
    ax3.set_ylabel("Final multiplicity per event")
    ax3.set_title(r"(c) $400\,A$ MeV light-nuclei yields & $t/{}^{3}\mathrm{He}$ isospin")
    ax3.legend(loc="upper right", fontsize=7.4)
    style_square_ax(ax3)

    # Panel (d): Sequential primary freeze-out time <t_FO> vs mass A in Option 2
    au_tm, au_te, au_rm, au_re = extract_fo_stats(os.path.join(ROOT, "data", "freezeout_auau400.csv"))
    ca_tm, ca_te, ca_rm, ca_re = extract_fo_stats(os.path.join(ROOT, "data", "freezeout_caca400.csv"))
    A_arr = np.array([1, 2, 3, 4])
    x_lbl = [r"$p\;(A=1)$", r"$d\;(A=2)$", r"$t/{}^{3}\mathrm{He}\;(A=3)$", r"$^{4}\mathrm{He}\;(A=4)$"]

    ax4.errorbar(A_arr, au_tm, yerr=au_te, fmt="o-", color="#059669", lw=2.4, ms=6.2, capsize=3.2,
                 label=r"Option 2 $^{197}$Au+$^{197}$Au $\langle t_{\mathrm{FO}}\rangle$ [fm/$c$]")
    ax4.errorbar(A_arr, ca_tm, yerr=ca_te, fmt="^-.", color="#2563eb", lw=2.2, ms=5.8, capsize=3.2,
                 label=r"Option 2 $^{40}$Ca+$^{40}$Ca $\langle t_{\mathrm{FO}}\rangle$ [fm/$c$]")
    ax4.errorbar(A_arr, 100.0 * au_rm, yerr=100.0 * au_re, fmt="s:", color="#d97706", lw=1.9, ms=5.2, capsize=2.8,
                 label=r"$^{197}$Au+$^{197}$Au $100\times\langle\rho_{\mathrm{FO}}/n_0\rangle$")
    ax4.set_xticks(A_arr)
    ax4.set_xticklabels(x_lbl)
    ax4.set_xlim(0.65, 4.35)
    ax4.set_ylim(10.0, 68.0)
    ax4.set_xlabel(r"Cluster mass number $A$")
    ax4.set_ylabel(r"Primary $\langle t_{\mathrm{FO}}\rangle$ [fm/$c$] & $100\times\langle\rho_{\mathrm{FO}}/n_0\rangle$")
    ax4.set_title(r"(d) Option 2 sequential freeze-out across $A=1$–$4$")
    ax4.legend(loc="upper left", fontsize=7.4)
    style_square_ax(ax4)

    os.makedirs(FIG_DIR, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"option2_fopi_and_auau_benchmark.{ext}"), bbox_inches="tight", dpi=200)
    if art_dir:
        os.makedirs(art_dir, exist_ok=True)
        fig.savefig(os.path.join(art_dir, "option2_fopi_and_auau_benchmark.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("Generated option2_fopi_and_auau_benchmark figure successfully.")


if __name__ == "__main__":
    main()
