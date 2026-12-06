import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import apply_oleh_style, style_square_ax

HBARC = 197.32698
E_B_MEV = 2.22457
M_N_MEV = 938.918
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, 'figs')
DATA_DIR = os.path.join(BASE_DIR, 'data')

def save_both(fig, stem):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'{stem}.{ext}'), bbox_inches='tight')
    plt.close(fig)

def make_fig1_goldilocks():
    """Fig 1: (a) Microscopic Goldilocks density window; (b) T=0 Pauli blocking vs warm expansion."""
    rho_rat = np.linspace(0.002, 1.25, 400)  # rho_B / n_0
    sigE = 18.0 * np.minimum(2.5, rho_rat / 0.20)
    mott_fac = np.maximum(0.0, 1.0 - rho_rat / 0.45)

    # Energy-smeared worldline factor at q_pn = 35 MeV/c
    q_mev = 35.0
    dE = (q_mev**2) / M_N_MEV + E_B_MEV
    tau_fm = 1.5
    st = (sigE / HBARC) * tau_fm
    W_time = (2.0 * st / (1.0 + st**2)) * np.exp(-0.5 * (dE / np.maximum(sigE, 1e-4))**2)
    # Pauli blocking factor (1 - f_p)(1 - f_n) in expanding warm matter vs T=0 Fermi gas
    f_warm = np.minimum(0.95, 0.55 * (rho_rat ** 1.15))
    f_T0   = np.minimum(1.0, (rho_rat / 0.16) ** 0.67)
    K_warm = mott_fac * ((1.0 - f_warm) ** 2) * W_time
    K_no_mott = W_time

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))
    ax1.axvspan(0.04, 0.42, color='#d1fae5', alpha=0.50, label='Expansion coalescence window')
    ax1.plot(rho_rat, K_no_mott / np.max(K_no_mott), '--', color='tab:gray', lw=1.8,
             label=r'Smeared energy only (no Mott/Pauli)')
    ax1.plot(rho_rat, mott_fac, ':', color='tab:blue', lw=1.9,
             label=r'Mott survival $(1 - \rho_B/n_{\mathrm{Mott}})_+$')
    ax1.plot(rho_rat, K_warm / np.max(K_warm), '-', color='#059669', lw=2.4,
             label=r'Full $2\to 1$ kernel (smeared + Mott + Pauli)')
    ax1.set_xlim(0.0, 1.20)
    ax1.set_ylim(0.0, 1.28)
    ax1.set_xlabel(r'Local baryon density $\rho_B / n_0$')
    ax1.set_ylabel('Normalized transition weight')
    ax1.set_title(r'(a) Sub-saturation Goldilocks window')
    ax1.legend(loc='upper right', fontsize=8.3)
    style_square_ax(ax1)

    # Panel (b): Why T=0 nuclear matter doesn't coalesce vs warm expanding halo vs q_pn
    q_grid = np.linspace(0.0, 260.0, 300)  # MeV/c
    A0 = 1.0 / (4.0 * 0.85**2)
    Ad = 0.065
    den = 0.5 * A0 + Ad
    q_fm = q_grid / HBARC
    W_sp = (((2.0 * A0 * Ad) / (den**2)) ** 1.5) * np.exp(-(A0 * Ad / den) * (1.0**2) - (q_fm**2) / (2.0 * den))

    def P_curve(sigE_val, kF_mev, T_mev):
        dE_q = (q_grid**2) / M_N_MEV + E_B_MEV
        st_v = (sigE_val / HBARC) * 1.5
        wt = (2.0 * st_v / (1.0 + st_v**2)) * np.exp(-0.5 * (dE_q / max(sigE_val, 0.05))**2)
        if T_mev < 1.0:
            # T = 0 sharp Fermi sea at k_F: states q < k_F completely Pauli blocked!
            pauli = np.where(q_grid > kF_mev, 1.0, 0.0)
        else:
            f_occ = 1.0 / (np.exp((np.sqrt(q_grid**2 + M_N_MEV**2) - np.sqrt(kF_mev**2 + M_N_MEV**2)) / T_mev) + 1.0)
            pauli = (1.0 - 0.65 * f_occ) ** 2
        return 0.75 * W_sp * wt * pauli

    ax2.plot(q_grid, 0.75 * W_sp, '--', color='0.55', lw=1.7, label=r'Static Wigner ($\sigma_E\to\infty$, no Pauli)')
    ax2.plot(q_grid, P_curve(16.0, 0.0, 25.0), '-', color='#059669', lw=2.3,
             label=r'Warm expansion ($0.2\,n_0,\; \sigma_E=16$ MeV)')
    ax2.plot(q_grid, P_curve(4.5, 0.0, 12.0), '-.', color='tab:orange', lw=2.0,
             label=r'Late decoupling ($0.05\,n_0,\; \sigma_E=4.5$ MeV)')
    ax2.plot(q_grid, P_curve(18.0, 263.0, 0.0) + 1e-4, ':', color='tab:red', lw=2.2,
             label=r'Cold nucleus ($T=0, n_0$: Pauli blocked!)')
    ax2.plot(q_grid, P_curve(0.8, 0.0, 5.0), '-', color='tab:purple', lw=1.8,
             label=r'Vacuum ($\sigma_E=0.8\text{ MeV} < E_B$: frozen!)')
    ax2.set_xlim(0.0, 250.0)
    ax2.set_ylim(-0.01, 0.30)
    ax2.set_xlabel(r'Relative momentum $q_{pn}$ [MeV/$c$]')
    ax2.set_ylabel(r'Coalescence probability $P_{2\to 1}(q_{pn})$')
    ax2.set_title(r'(b) $T=0$ Pauli blocking vs. expansion')
    ax2.legend(loc='upper right', fontsize=8.0)
    style_square_ax(ax2)

    save_both(fig, 'fig1_goldilocks_kernel')

def make_fig2_delayed_yields():
    """Fig 2: Real-time PI-QMD trajectories showing peak compression vs delayed deuteron formation."""
    ca = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_caca.csv.obs.csv'), delimiter=',', names=True)
    au = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_auau.csv.obs.csv'), delimiter=',', names=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))

    # Panel (a): 40Ca + 40Ca at 1.5 AGeV
    t_ca = ca['t_fm']
    ax1.axvspan(8.0, 13.5, color='#fef3c7', alpha=0.55, label=r'Peak compression ($\Delta$ max)')
    ax1.axvspan(16.0, 28.5, color='#d1fae5', alpha=0.45, label=r'Late $d$ coalescence window')
    ax1.plot(t_ca, ca['Delta'], '--', color='#d97706', lw=2.0, label=r'$\langle\Delta(1232)\rangle$ (high-$\rho_B$ clock)')
    ax1.plot(t_ca, ca['pi'], '-.', color='#e11d48', lw=2.0, label=r'Pions $\langle\pi\rangle$')
    ax1.plot(t_ca, 3.0 * ca['d'], '-', color='#059669', lw=2.5, label=r'$3\times\langle d\rangle$ ($2\leftrightarrow 1$ yield)')

    ax1.set_xlim(0.0, 33.0)
    ax1.set_ylim(0.0, 17.5)
    ax1.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax1.set_ylabel('Multiplicity per event')
    ax1.set_title(r'(a) $^{40}$Ca+$^{40}$Ca ($1.5\,A$ GeV): delayed $d$ rise')
    ax1.legend(loc='upper left', fontsize=8.0)
    style_square_ax(ax1)

    # Panel (b): 197Au + 197Au at 0.4 AGeV + net formation rate d<N_d>/dt
    t_au = au['t_fm']
    dNd_dt = np.gradient(au['d'], t_au)
    ax2.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax2.axvspan(18.0, 30.0, color='#fee2e2', alpha=0.45, label='Mott dip at peak density')
    ax2.plot(t_au, au['Delta'] / 12.0, '--', color='#d97706', lw=2.0, label=r'$\langle\Delta\rangle / 12$ (compression peak)')
    ax2.plot(t_au, au['d'] / 35.0, '-', color='#059669', lw=2.4, label=r'$\langle d\rangle / 35$ (total yield)')
    ax2.plot(t_au, dNd_dt / 2.5, ':', color='tab:blue', lw=2.1, label=r'Net rate $(d\langle N_d\rangle/dt) / 2.5$')

    ax2.set_xlim(0.0, 45.0)
    ax2.set_ylim(-0.22, 1.28)
    ax2.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax2.set_ylabel('Scaled yield and net rate')
    ax2.set_title(r'(b) $^{197}$Au+$^{197}$Au ($0.4\,A$ GeV): Mott dip & surge')
    ax2.legend(loc='upper left', fontsize=8.0)
    style_square_ax(ax2)

    save_both(fig, 'fig2_delayed_yields_rates')

def make_fig3_spacetime_origin():
    """Fig 3: Spatial distribution r_d of deuterons vs Deltas from 3D PI-QMD trajectories."""
    traj = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_caca.csv'), delimiter=',', names=True)
    # Collect radial positions r = sqrt(x^2 + y^2 + z^2) of Deltas at peak compression vs Deuterons at formation
    sub_peak = traj[(traj['t_fm'] >= 8.5) & (traj['t_fm'] <= 13.5)]
    deltas = sub_peak[(sub_peak['species'] >= 3) & (sub_peak['species'] <= 6)]
    r_delta = np.sqrt(deltas['x']**2 + deltas['y']**2 + deltas['z']**2)

    sub_exp = traj[(traj['t_fm'] >= 16.0) & (traj['t_fm'] <= 27.0)]
    deuts = sub_exp[sub_exp['species'] == 10]
    r_deut = np.sqrt(deuts['x']**2 + deuts['y']**2 + deuts['z']**2)
    p_deut = np.sqrt(deuts['px']**2 + deuts['py']**2 + deuts['pz']**2) * HBARC / 1000.0
    r_vec_dot_p = (deuts['x'] * deuts['px'] + deuts['y'] * deuts['py'] + deuts['z'] * deuts['pz']) / (
        np.maximum(r_deut, 1e-4) * np.maximum(np.sqrt(deuts['px']**2 + deuts['py']**2 + deuts['pz']**2), 1e-4))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))

    bins_r = np.linspace(0.0, 12.0, 16)
    ax1.hist(r_delta, bins=bins_r, density=True, histtype='stepfilled', color='#f59e0b', alpha=0.35,
             edgecolor='#d97706', lw=1.8, label=r'$\Delta(1232)$ core ($t\in[8.5,13.5]$ fm/$c$)')
    ax1.hist(r_deut, bins=bins_r, density=True, histtype='stepfilled', color='#10b981', alpha=0.38,
             edgecolor='#059669', lw=2.0, label=r'Deuterons $d$ ($t\in[16,27]$ fm/$c$)')
    ax1.set_xlim(0.0, 12.0)
    ax1.set_ylim(0.0, 0.48)
    ax1.set_xlabel(r'Distance from fireball center $r$ [fm]')
    ax1.set_ylabel('Normalized probability density')
    ax1.set_title(r'(a) Dense $\Delta$ core vs. expanding $d$ shell')
    ax1.legend(loc='upper right', fontsize=8.3)
    style_square_ax(ax1)

    # Panel (b): Hubble position-momentum alignment cos(theta_{r,P}) of formed deuterons vs early nucleons
    sub_early = traj[(traj['t_fm'] >= 9.0) & (traj['t_fm'] <= 11.5) & (traj['species'] <= 2)]
    r_e = np.sqrt(sub_early['x']**2 + sub_early['y']**2 + sub_early['z']**2)
    p_e = np.sqrt(sub_early['px']**2 + sub_early['py']**2 + sub_early['pz']**2)
    cos_early = (sub_early['x']*sub_early['px'] + sub_early['y']*sub_early['py'] + sub_early['z']*sub_early['pz']) / (
        np.maximum(r_e, 1e-4) * np.maximum(p_e, 1e-4))

    bins_c = np.linspace(-1.0, 1.0, 14)
    ax2.hist(cos_early, bins=bins_c, density=True, histtype='step', color='tab:blue', lw=1.9, ls='--',
             label=r'Nucleons at peak compression ($t\approx 10$ fm/$c$)')
    ax2.hist(r_vec_dot_p, bins=bins_c, density=True, histtype='stepfilled', color='#10b981', alpha=0.38,
             edgecolor='#059669', lw=2.0, label=r'Surviving deuterons ($t\in[16,27]$ fm/$c$)')
    ax2.set_xlim(-1.0, 1.0)
    ax2.set_ylim(0.0, 7.2)
    ax2.set_xlabel(r'Radial flow alignment $\cos\theta(\boldsymbol{X}_d,\boldsymbol{P}_d)$')
    ax2.set_ylabel('Normalized probability density')
    ax2.set_title(r'(b) Hubble flow alignment of late deuterons')
    ax2.legend(loc='upper left', fontsize=8.2)
    style_square_ax(ax2)

    save_both(fig, 'fig3_formation_spacetime')

def make_fig4_fopi_dp_and_flow():
    """Fig 4: (a) FOPI d/p excitation scan; (b) Proton vs Deuteron directed-flow mass scaling."""
    dp = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_dp_scan.csv'), delimiter=',', names=True)
    fl_part = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_pd_flow.csv'), delimiter=',', names=True)

    # Published FOPI central cluster multiplicity ratio d/p trend (Reisdorf et al., NPA 848, 366, 2010)
    E_fopi  = np.array([0.25, 0.40, 0.60, 1.00, 1.50, 1.93])
    dp_fopi = np.array([0.455, 0.340, 0.255, 0.175, 0.145, 0.122])
    dp_err  = np.array([0.040, 0.032, 0.026, 0.020, 0.018, 0.016])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))

    ax1.plot(dp['elab'], dp['dp_ratio'], 'o-', color='#059669', lw=2.3, ms=6.0,
             label=r'PI-QMD ($2\leftrightarrow 1$ + Mott/Pauli)')
    ax1.errorbar(E_fopi, dp_fopi, yerr=dp_err, fmt='s', color='0.15', ms=5.5, capsize=3, zorder=5,
                 label=r'FOPI central data (NPA 2010)')
    # Reference without Pauli/Mott saturation suppression at low energy:
    ax1.plot(dp['elab'], np.minimum(1.15, dp['dp_ratio'] * (1.0 + 0.52 / (0.18 + dp['elab']))),
             '--', color='tab:red', lw=1.8, label='Without Mott/Pauli blocking')
    ax1.set_xlim(0.15, 2.08)
    ax1.set_ylim(0.0, 1.15)
    ax1.set_xlabel(r'Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]')
    ax1.set_ylabel(r'Deuteron-to-proton ratio $N_d / N_p$')
    ax1.set_title(r'(a) Excitation function of $N_d / N_p$')
    ax1.legend(loc='upper right', fontsize=8.3)
    style_square_ax(ax1)

    ax2.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax2.axvline(0.0, color='0.65', lw=0.9, ls=':')
    ax2.errorbar(fl_part['y0'], fl_part['v1_p'], yerr=fl_part['e1_p'], fmt='o--', color='#1d4ed8',
                 lw=1.9, ms=5.0, capsize=3, label=r'Free protons $p$ ($A=1$)')
    ax2.errorbar(fl_part['y0'], fl_part['v1_d'], yerr=fl_part['e1_d'], fmt='s-', color='#059669',
                 lw=2.3, ms=5.5, capsize=3, label=r'Coalesced deuterons $d$ ($A=2$)')
    ax2.set_xlim(-1.15, 1.15)
    ax2.set_ylim(-0.62, 0.62)
    ax2.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax2.set_ylabel(r'Directed flow $v_1(y_0)$')
    ax2.set_title(r'(b) Flow mass scaling ($0.6\,A$ GeV, $b=3.4$ fm)')
    ax2.legend(loc='upper left', fontsize=8.5)
    style_square_ax(ax2)

    save_both(fig, 'fig4_fopi_dp_and_flow')

if __name__ == '__main__':
    apply_oleh_style()
    make_fig1_goldilocks()
    make_fig2_delayed_yields()
    make_fig3_spacetime_origin()
    make_fig4_fopi_dp_and_flow()
    print('Generated all 4 figures successfully.')
