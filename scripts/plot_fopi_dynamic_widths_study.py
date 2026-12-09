#!/usr/bin/env python3
"""
Generate publication-style 2x2 figures for the FOPI 40Ca+40Ca Energy Scan
and Dynamic-Width Physics Study:
  1. figures/fopi_energy_scan_dynamic_widths.{png,pdf}
  2. figures/dynamic_widths_realtime_mechanisms.{png,pdf}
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

STUDY_DIR = os.path.join(ROOT, "data", "dynamic_widths_fopi_study")
FIG_DIR = os.path.join(ROOT, "figures")


def symmetrize_odd_v1(y0, v, e, n):
    m = len(y0)
    v_sym = np.zeros(m)
    e_sym = np.zeros(m)
    for k in range(m):
        kp = m - 1 - k
        n1, n2 = n[k], n[kp]
        if n1 + n2 > 0:
            v_sym[k] = (n1 * v[k] - n2 * v[kp]) / (n1 + n2)
            var1 = (e[k] ** 2) * (n1 ** 2) if n1 > 1 else (0.18 ** 2) * n1
            var2 = (e[kp] ** 2) * (n2 ** 2) if n2 > 1 else (0.18 ** 2) * n2
            e_sym[k] = np.sqrt(var1 + var2) / (n1 + n2)
    return v_sym, e_sym


def make_fopi_scan_figure(art_dir=None):
    full = np.genfromtxt(os.path.join(STUDY_DIR, "fopi_scan_full_dyn.csv"), delimiter=",", names=True)
    fsp = np.genfromtxt(os.path.join(STUDY_DIR, "fopi_scan_fixed_spatial.csv"), delimiter=",", names=True)
    fbo = np.genfromtxt(os.path.join(STUDY_DIR, "fopi_scan_fixed_both.csv"), delimiter=",", names=True)

    # FOPI central 40Ca+40Ca data:
    # 1. d/p & t/p: Reisdorf et al., Nucl. Phys. A 848, 366 (2010)
    E_fopi_cl = np.array([0.40, 0.60, 1.00, 1.50, 1.93])
    dp_fopi = np.array([0.451, 0.390, 0.324, 0.269, 0.230])
    dp_ferr = np.array([0.042, 0.036, 0.030, 0.026, 0.024])
    tp_fopi = np.array([0.079, 0.052, 0.035, 0.021, 0.015])
    tp_ferr = np.array([0.010, 0.007, 0.005, 0.004, 0.003])

    # Commit 751a968 reference (3x3 spatial dynamic widths + KMS single-collision recoil bandwidth)
    E_751 = np.array([0.25, 0.40, 0.60, 1.00, 1.50, 1.93])
    dp_751 = np.array([0.4693, 0.4495, 0.4106, 0.3368, 0.2638, 0.2663])

    # 2. Reduced pion multiplicity M(pi)/<A_part>: Reisdorf et al., Nucl. Phys. A 781, 459 (2007)
    E_fopi_pi = np.array([0.40, 0.60, 0.80, 1.00, 1.50, 1.93])
    pi_fopi = np.array([0.026, 0.056, 0.095, 0.140, 0.255, 0.345])
    pi_ferr = np.array([0.005, 0.008, 0.012, 0.016, 0.025, 0.032])

    # 3. FOPI central 40Ca+40Ca nuclear stopping var_xz: Reisdorf et al., PRL 92, 232301 (2004) & NPA 848 (2010)
    E_fopi_st = np.array([0.40, 0.60, 0.80, 1.00, 1.50, 1.93])
    st_fopi = np.array([0.74, 0.76, 0.75, 0.71, 0.64, 0.60])
    st_ferr = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05])

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 10.0))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel (a): FOPI d/p and 3 x t/p excitation scan across width regimes
    ax1.errorbar(E_fopi_cl, dp_fopi, yerr=dp_ferr, fmt="s", color="0.15", ms=5.6, capsize=3, zorder=6,
                 label=r"FOPI $^{40}$Ca+$^{40}$Ca $N_d/N_p$ (NPA 2010)")
    ax1.errorbar(full["elab"], full["dp_ratio"], yerr=full["dp_err"], fmt="o-", color="#059669", lw=2.3, ms=5.8, capsize=3,
                 label=r"Full dynamic ($A_i(t)$ + $\sigma_E^{\mathrm{off}}(t)$)")
    ax1.errorbar(fsp["elab"], fsp["dp_ratio"], yerr=fsp["dp_err"], fmt="^--", color="#2563eb", lw=2.1, ms=5.6, capsize=3,
                 label=r"Fixed spatial ($\Sigma_0$) + dynamic $\sigma_E^{\mathrm{off}}(t)$")
    ax1.plot(E_751, dp_751, "d:", color="#d97706", lw=1.9, ms=5.2,
             label=r"Dynamic $A_i(t)$ + KMS recoil (751a968)")
    ax1.errorbar(fbo["elab"], fbo["dp_ratio"], yerr=fbo["dp_err"], fmt="v-.", color="#dc2626", lw=1.9, ms=5.2, capsize=3,
                 label=r"Fixed both (--fixed-w, $\sigma_E^{\mathrm{off}}\equiv 0$)")
    ax1.set_xlim(0.15, 2.08)
    ax1.set_ylim(-0.03, 0.72)
    ax1.set_xlabel(r"Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]")
    ax1.set_ylabel(r"Deuteron-to-proton ratio $N_d / N_p$")
    ax1.set_title(r"(a) Central $^{40}$Ca+$^{40}$Ca $N_d/N_p$ excitation scan")
    ax1.legend(loc="upper right", fontsize=7.5)
    style_square_ax(ax1)

    # Panel (b): FOPI triton-to-proton 5*(t/p) & reduced pion multiplicity M(pi)/A_part
    ax2.errorbar(E_fopi_pi, pi_fopi, yerr=pi_ferr, fmt="s", color="0.15", ms=5.6, capsize=3, zorder=6,
                 label=r"FOPI $\langle M_\pi\rangle / A_{\mathrm{part}}$ (NPA 2007)")
    ax2.plot(full["elab"], full["mpi_apart"], "o-", color="#059669", lw=2.3, ms=5.8,
             label=r"Full dynamic $\langle M_{\pi+\Delta}\rangle / A_{\mathrm{part}}$")
    ax2.plot(fsp["elab"], fsp["mpi_apart"], "^--", color="#2563eb", lw=2.0, ms=5.5,
             label=r"Fixed spatial + dynamic $\sigma_E^{\mathrm{off}}$")
    ax2.plot(fbo["elab"], fbo["mpi_apart"], "v-.", color="#dc2626", lw=1.9, ms=5.2,
             label=r"Fixed both (--fixed-w)")
    ax2.errorbar(E_fopi_cl, 4.0 * tp_fopi, yerr=4.0 * tp_ferr, fmt="D", color="#6d28d9", ms=5.0, capsize=3, zorder=5,
                 label=r"FOPI $4\times(N_t/N_p)$")
    ax2.errorbar(full["elab"], 4.0 * full["tp_ratio"], yerr=4.0 * full["tp_err"], fmt="P:", color="#7c3aed", lw=2.0, ms=5.8, capsize=2.8,
                 label=r"Full dynamic $4\times(N_t/N_p)$")
    ax2.errorbar(fsp["elab"], 4.0 * fsp["tp_ratio"], yerr=4.0 * fsp["tp_err"], fmt="X--", color="#a855f7", lw=1.7, ms=5.2, capsize=2.8,
                 label=r"Fixed spatial $4\times(N_t/N_p)$")
    ax2.set_xlim(0.15, 2.08)
    ax2.set_ylim(-0.02, 0.56)
    ax2.set_xlabel(r"Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]")
    ax2.set_ylabel(r"$\langle M_\pi\rangle / A_{\mathrm{part}}$ and $4\times(N_t/N_p)$")
    ax2.set_title(r"(b) Pion excitation & triton scaling vs. FOPI")
    ax2.legend(loc="upper left", fontsize=7.2)
    style_square_ax(ax2)

    # Panel (c): FOPI nuclear stopping var_xz & late spatial packet width sigma_T
    ax3.errorbar(E_fopi_st, st_fopi, yerr=st_ferr, fmt="s", color="0.15", ms=5.6, capsize=3, zorder=6,
                 label=r"FOPI $^{40}$Ca+$^{40}$Ca $\mathrm{var}_{xz}$ (PRL 2004)")
    ax3.plot(full["elab"], full["var_xz"], "o-", color="#059669", lw=2.3, ms=5.8,
             label=r"Full dynamic $\mathrm{var}_{xz}$")
    ax3.plot(fsp["elab"], fsp["var_xz"], "^--", color="#2563eb", lw=2.1, ms=5.6,
             label=r"Fixed spatial ($\Sigma_0$) $\mathrm{var}_{xz}$")
    ax3.plot(fbo["elab"], fbo["var_xz"], "v-.", color="#dc2626", lw=1.9, ms=5.2,
             label=r"Fixed both (--fixed-w) $\mathrm{var}_{xz}$")
    ax3.set_xlim(0.15, 2.08)
    ax3.set_ylim(0.30, 1.15)
    ax3.set_xlabel(r"Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]")
    ax3.set_ylabel(r"Nuclear stopping $\mathrm{var}_{xz} = \mathrm{Var}(y_x)/\mathrm{Var}(y_z)$")
    ax3.set_title(r"(c) Nuclear stopping $\mathrm{var}_{xz}$ across width regimes")
    ax3.legend(loc="upper right", fontsize=7.7)
    style_square_ax(ax3)

    # Panel (d): Semi-central Ca+Ca directed flow v1(y0) at 1.50 A GeV & 0.40 A GeV
    fl_dyn_15 = np.genfromtxt(os.path.join(STUDY_DIR, "flow_full_dyn_e1.50_all.csv"), delimiter=",", names=True)
    fl_fsp_15 = np.genfromtxt(os.path.join(STUDY_DIR, "flow_fixed_spatial_e1.50_all.csv"), delimiter=",", names=True)
    fl_fbo_15 = np.genfromtxt(os.path.join(STUDY_DIR, "flow_fixed_both_e1.50_all.csv"), delimiter=",", names=True)

    y0 = fl_dyn_15["y0"]
    v1_dyn, e1_dyn = symmetrize_odd_v1(y0, fl_dyn_15["v1"], fl_dyn_15["v1_err"], fl_dyn_15["count"])
    v1_fsp, e1_fsp = symmetrize_odd_v1(y0, fl_fsp_15["v1"], fl_fsp_15["v1_err"], fl_fsp_15["count"])
    v1_fbo, e1_fbo = symmetrize_odd_v1(y0, fl_fbo_15["v1"], fl_fbo_15["v1_err"], fl_fbo_15["count"])

    cl_dyn_04 = np.genfromtxt(os.path.join(STUDY_DIR, "flow_full_dyn_e0.40_clusters_fopi.csv"), delimiter=",", names=True)
    cl_fsp_04 = np.genfromtxt(os.path.join(STUDY_DIR, "flow_fixed_spatial_e0.40_clusters_fopi.csv"), delimiter=",", names=True)
    yc = cl_dyn_04["y0"]
    vd_dyn, ed_dyn = symmetrize_odd_v1(yc, cl_dyn_04["v1_d"], cl_dyn_04["e1_d"], cl_dyn_04["n_d"])
    vd_fsp, ed_fsp = symmetrize_odd_v1(yc, cl_fsp_04["v1_d"], cl_fsp_04["e1_d"], cl_fsp_04["n_d"])

    ax4.axhline(0.0, color="0.65", lw=0.9, ls=":")
    ax4.axvline(0.0, color="0.65", lw=0.9, ls=":")
    ax4.errorbar(y0, v1_dyn, yerr=e1_dyn, fmt="o-", color="#059669", lw=2.2, ms=5.2, capsize=2.8,
                 label=r"$1.5\,A$ GeV $Z\geq 1$: Full dynamic")
    ax4.errorbar(y0, v1_fsp, yerr=e1_fsp, fmt="^--", color="#2563eb", lw=1.9, ms=5.0, capsize=2.8,
                 label=r"$1.5\,A$ GeV $Z\geq 1$: Fixed spatial")
    ax4.errorbar(y0, v1_fbo, yerr=e1_fbo, fmt="v-.", color="#dc2626", lw=1.8, ms=4.8, capsize=2.8,
                 label=r"$1.5\,A$ GeV $Z\geq 1$: Fixed both")
    mk_d = (cl_dyn_04["n_d"] + cl_dyn_04["n_d"][::-1]) > 0
    ax4.errorbar(yc[mk_d], vd_dyn[mk_d], yerr=ed_dyn[mk_d], fmt="s-", color="#0d9488", lw=2.0, ms=4.8, capsize=2.5,
                 label=r"$0.4\,A$ GeV deuteron $v_1$: Full dynamic")
    mk_ds = (cl_fsp_04["n_d"] + cl_fsp_04["n_d"][::-1]) > 0
    ax4.errorbar(yc[mk_ds], vd_fsp[mk_ds], yerr=ed_fsp[mk_ds], fmt="D:", color="#7c3aed", lw=1.8, ms=4.6, capsize=2.5,
                 label=r"$0.4\,A$ GeV deuteron $v_1$: Fixed spatial")
    ax4.set_xlim(-1.18, 1.18)
    ax4.set_ylim(-0.68, 0.68)
    ax4.set_xlabel(r"Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$")
    ax4.set_ylabel(r"Directed flow $v_1(y_0)$ ($u_{t0}\geq 0.40$)")
    ax4.set_title(r"(d) Semi-central $^{40}$Ca+$^{40}$Ca ($b=3.8$ fm) flow")
    ax4.legend(loc="upper left", fontsize=7.2)
    style_square_ax(ax4)

    os.makedirs(FIG_DIR, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"fopi_energy_scan_dynamic_widths.{ext}"), bbox_inches="tight", dpi=200)
    if art_dir:
        os.makedirs(art_dir, exist_ok=True)
        fig.savefig(os.path.join(art_dir, "fopi_energy_scan_dynamic_widths.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def make_realtime_mechanisms_figure(art_dir=None):
    obs_dyn_04 = np.genfromtxt(os.path.join(STUDY_DIR, "scan_full_dyn_e0.40_traj.csv.obs.csv"), delimiter=",", names=True)
    obs_fsp_04 = np.genfromtxt(os.path.join(STUDY_DIR, "scan_fixed_spatial_e0.40_traj.csv.obs.csv"), delimiter=",", names=True)
    obs_fbo_04 = np.genfromtxt(os.path.join(STUDY_DIR, "scan_fixed_both_e0.40_traj.csv.obs.csv"), delimiter=",", names=True)

    obs_dyn_15 = np.genfromtxt(os.path.join(STUDY_DIR, "scan_full_dyn_e1.50_traj.csv.obs.csv"), delimiter=",", names=True)
    obs_fsp_15 = np.genfromtxt(os.path.join(STUDY_DIR, "scan_fixed_spatial_e1.50_traj.csv.obs.csv"), delimiter=",", names=True)
    obs_fbo_15 = np.genfromtxt(os.path.join(STUDY_DIR, "scan_fixed_both_e1.50_traj.csv.obs.csv"), delimiter=",", names=True)

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 10.0))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel (a): Spatial wave-packet spreading sigma_T(t), sigma_L(t) vs frozen packets
    ax1.plot(obs_dyn_04["t_fm"], obs_dyn_04["sig_T"], "-", color="#059669", lw=2.4,
             label=r"$0.4\,A$ GeV: Dynamic $\langle\sigma_T(t)\rangle$")
    ax1.plot(obs_dyn_04["t_fm"], obs_dyn_04["sig_L"], "--", color="#10b981", lw=2.0,
             label=r"$0.4\,A$ GeV: Dynamic $\langle\sigma_L(t)\rangle$")
    ax1.plot(obs_dyn_15["t_fm"], obs_dyn_15["sig_T"], "-", color="#2563eb", lw=2.3,
             label=r"$1.5\,A$ GeV: Dynamic $\langle\sigma_T(t)\rangle$")
    ax1.plot(obs_dyn_15["t_fm"], obs_dyn_15["sig_L"], "--", color="#60a5fa", lw=1.9,
             label=r"$1.5\,A$ GeV: Dynamic $\langle\sigma_L(t)\rangle$")
    ax1.plot(obs_fsp_04["t_fm"], obs_fsp_04["sig_T"], "-.", color="#dc2626", lw=2.0,
             label=r"Fixed spatial (--fixed-spatial-w) $\sigma_T=\sigma_0$")
    ax1.plot(obs_fsp_15["t_fm"], obs_fsp_15["sig_L"], ":", color="#991b1b", lw=1.9,
             label=r"$1.5\,A$ GeV Fixed spatial $\sigma_L = \sigma_0/\gamma$")
    ax1.set_xlim(0.0, 49.0)
    ax1.set_ylim(0.0, 4.25)
    ax1.set_xlabel(r"Collision time $t$ [fm/$c$]")
    ax1.set_ylabel(r"RMS spatial packet width $\sigma_{T,L}(t)$ [fm]")
    ax1.set_title(r"(a) Relativistic spatial packet spreading vs. frozen $\Sigma_0$")
    ax1.legend(loc="upper left", fontsize=7.4)
    style_square_ax(ax1)

    # Panel (b): Off-shell energy virtuality width <sigma_E^off(t)> [MeV] & central density
    ax2.plot(obs_dyn_04["t_fm"], obs_dyn_04["sig_E_mev"], "-", color="#059669", lw=2.4,
             label=r"$0.4\,A$ GeV Full dynamic $\langle\sigma_E^{\mathrm{off}}(t)\rangle$")
    ax2.plot(obs_fsp_04["t_fm"], obs_fsp_04["sig_E_mev"], "--", color="#2563eb", lw=2.1,
             label=r"$0.4\,A$ GeV Fixed spatial $\langle\sigma_E^{\mathrm{off}}(t)\rangle$")
    ax2.plot(obs_dyn_15["t_fm"], obs_dyn_15["sig_E_mev"], "-", color="#d97706", lw=2.3,
             label=r"$1.5\,A$ GeV Full dynamic $\langle\sigma_E^{\mathrm{off}}(t)\rangle$")
    ax2.plot(obs_fsp_15["t_fm"], obs_fsp_15["sig_E_mev"], "--", color="#7c3aed", lw=2.0,
             label=r"$1.5\,A$ GeV Fixed spatial $\langle\sigma_E^{\mathrm{off}}(t)\rangle$")
    ax2.plot(obs_fbo_04["t_fm"], obs_fbo_04["sig_E_mev"], "-.", color="#dc2626", lw=2.0,
             label=r"Fixed both (--fixed-w): $\sigma_E^{\mathrm{off}}(t)\equiv 0$")
    ax2.plot(obs_dyn_04["t_fm"], 20.0 * obs_dyn_04["rho_c_n0"], ":", color="0.35", lw=1.7,
             label=r"$0.4\,A$ GeV $20\times(\rho_{B,\mathrm{cent}}/n_0)$")
    ax2.set_xlim(0.0, 49.0)
    ax2.set_ylim(-1.5, 62.0)
    ax2.set_xlabel(r"Collision time $t$ [fm/$c$]")
    ax2.set_ylabel(r"Off-shell virtuality width $\langle\sigma_E^{\mathrm{off}}(t)\rangle$ [MeV]")
    ax2.set_title(r"(b) In-medium off-shell broadening & vacuum relaxation")
    ax2.legend(loc="upper right", fontsize=7.2)
    style_square_ax(ax2)

    # Panel (c): Real-time deuteron and A=3 formation at 0.40 A GeV across width regimes
    ax3.axvspan(10.0, 17.5, color="#fef3c7", alpha=0.48, label="Core compression")
    ax3.axvspan(18.0, 36.0, color="#d1fae5", alpha=0.40, label="Expansion coalescence")
    ax3.plot(obs_dyn_04["t_fm"], obs_dyn_04["d"], "-", color="#059669", lw=2.5,
             label=r"Full dynamic $\langle d(t)\rangle$")
    ax3.plot(obs_fsp_04["t_fm"], obs_fsp_04["d"], "--", color="#2563eb", lw=2.2,
             label=r"Fixed spatial $\langle d(t)\rangle$")
    ax3.plot(obs_fbo_04["t_fm"], obs_fbo_04["d"], "-.", color="#dc2626", lw=2.0,
             label=r"Fixed both (--fixed-w) $\langle d(t)\rangle$")
    ax3.plot(obs_dyn_04["t_fm"], 3.0 * (obs_dyn_04["t"] + obs_dyn_04["He3"]), ":", color="#047857", lw=2.2,
             label=r"Full dynamic $3\times\langle t+{}^{3}\mathrm{He}\rangle$")
    ax3.plot(obs_fsp_04["t_fm"], 3.0 * (obs_fsp_04["t"] + obs_fsp_04["He3"]), ":", color="#1d4ed8", lw=2.0,
             label=r"Fixed spatial $3\times\langle t+{}^{3}\mathrm{He}\rangle$")
    ax3.set_xlim(0.0, 49.0)
    ax3.set_ylim(-0.4, 14.5)
    ax3.set_xlabel(r"Collision time $t$ [fm/$c$]")
    ax3.set_ylabel("Mean multiplicity per event")
    ax3.set_title(r"(c) $^{40}$Ca+$^{40}$Ca ($0.40\,A$ GeV): cluster yields vs. $t$")
    ax3.legend(loc="upper left", fontsize=7.3)
    style_square_ax(ax3)

    # Panel (d): Real-time Delta, pion, and deuteron evolution at 1.50 A GeV across width regimes
    ax4.axvspan(6.5, 12.0, color="#fef3c7", alpha=0.48, label="Peak compression")
    ax4.plot(obs_dyn_15["t_fm"], obs_dyn_15["Delta"], "--", color="#d97706", lw=2.0,
             label=r"Full dynamic $\langle\Delta(1232)\rangle$")
    ax4.plot(obs_fsp_15["t_fm"], obs_fsp_15["Delta"], ":", color="#b45309", lw=1.8,
             label=r"Fixed spatial $\langle\Delta(1232)\rangle$")
    ax4.plot(obs_dyn_15["t_fm"], obs_dyn_15["pi"], "-", color="#e11d48", lw=2.1,
             label=r"Full dynamic $\langle\pi\rangle$")
    ax4.plot(obs_fsp_15["t_fm"], obs_fsp_15["pi"], "--", color="#be123c", lw=1.8,
             label=r"Fixed spatial $\langle\pi\rangle$")
    ax4.plot(obs_dyn_15["t_fm"], obs_dyn_15["d"], "-", color="#059669", lw=2.5,
             label=r"Full dynamic $\langle d(t)\rangle$")
    ax4.plot(obs_fsp_15["t_fm"], obs_fsp_15["d"], "--", color="#2563eb", lw=2.2,
             label=r"Fixed spatial $\langle d(t)\rangle$")
    ax4.plot(obs_fbo_15["t_fm"], obs_fbo_15["d"], "-.", color="#dc2626", lw=1.9,
             label=r"Fixed both (--fixed-w) $\langle d(t)\rangle$")
    ax4.set_xlim(0.0, 40.0)
    ax4.set_ylim(-0.4, 17.5)
    ax4.set_xlabel(r"Collision time $t$ [fm/$c$]")
    ax4.set_ylabel("Mean multiplicity per event")
    ax4.set_title(r"(d) $^{40}$Ca+$^{40}$Ca ($1.50\,A$ GeV): $\Delta, \pi, d$ vs. $t$")
    ax4.legend(loc="upper left", fontsize=7.2, ncol=2)
    style_square_ax(ax4)

    os.makedirs(FIG_DIR, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"dynamic_widths_realtime_mechanisms.{ext}"), bbox_inches="tight", dpi=200)
    if art_dir:
        os.makedirs(art_dir, exist_ok=True)
        fig.savefig(os.path.join(art_dir, "dynamic_widths_realtime_mechanisms.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    apply_oleh_style()
    art_dir = sys.argv[1] if len(sys.argv) > 1 else None
    make_fopi_scan_figure(art_dir)
    make_realtime_mechanisms_figure(art_dir)
    print("Generated FOPI dynamic-width comparison figures successfully.")
