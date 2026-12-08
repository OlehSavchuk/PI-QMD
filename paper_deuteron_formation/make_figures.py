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
        fig.savefig(os.path.join(FIG_DIR, f'{stem}.{ext}'), bbox_inches='tight', dpi=200)
    plt.close(fig)

def symmetrize_odd_v1(y0, v, e, n):
    m = len(y0)
    v_sym, e_sym = np.zeros(m), np.zeros(m)
    for k in range(m):
        kp = m - 1 - k
        n1, n2 = n[k], n[kp]
        if n1 + n2 > 0:
            v_sym[k] = (n1 * v[k] - n2 * v[kp]) / (n1 + n2)
            var1 = (e[k] ** 2) * (n1 ** 2) if n1 > 1 else (0.18 ** 2) * n1
            var2 = (e[kp] ** 2) * (n2 ** 2) if n2 > 1 else (0.18 ** 2) * n2
            e_sym[k] = np.sqrt(var1 + var2) / (n1 + n2)
    return v_sym, e_sym

def make_fig1_goldilocks():
    """Fig 1: Sub-saturation window from O(rho_B) catalysis + KMS bath + m*/m & Slater Pauli overlap."""
    rho_rat = np.linspace(0.002, 1.25, 450)
    gamma_cat = 0.25 * (rho_rat / 0.22) / (1.0 + 0.55 * rho_rat)
    T_eff = 14.0 + 48.0 * np.minimum(1.2, rho_rat)
    om_bath = 28.0 + 0.45 * T_eff
    sig_E_N = (12.0 + 0.12 * T_eff) * (rho_rat / (1.0 + 0.55 * rho_rat))
    omega_c = np.sqrt(om_bath**2 + 2.0 * sig_E_N**2)
    m_rat = np.maximum(0.40, 1.0 - 0.284 * rho_rat)
    f_warm = np.minimum(0.95, 0.26 * (rho_rat ** 1.15))
    T_zp0 = (3.0 * 0.065 * HBARC**2) / M_N_MEV
    dB_star = E_B_MEV - T_zp0 * ((1.0 / m_rat - 1.0) + 0.85 * (2.0 * f_warm))

    q_mev = 35.0
    dE_only = (q_mev**2) / M_N_MEV + E_B_MEV
    W_no_med = gamma_cat * np.exp(-0.5 * (dE_only / omega_c)**2)

    dE_full = (q_mev**2) / (m_rat * M_N_MEV) + np.maximum(0.0, dB_star)
    bound_gate = 0.5 * (1.0 + np.tanh(dB_star / 0.35))
    W_full = bound_gate * ((1.0 - f_warm)**2) * gamma_cat * np.exp(-0.5 * (dE_full / omega_c)**2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))
    ax1.axvspan(0.03, 0.44, color='#d1fae5', alpha=0.50, label='Autonomous expansion window')
    ax1.plot(rho_rat, W_no_med / np.max(W_no_med), '--', color='tab:gray', lw=1.8,
             label=r'$\gamma_{\mathrm{cat}}(\rho_B)$ catalysis alone')
    ax1.plot(rho_rat, np.maximum(0.0, dB_star / E_B_MEV), ':', color='tab:blue', lw=2.0,
             label=r'In-medium $\Delta B^*(m_N^*, f_p, f_n)/E_B$')
    ax1.plot(rho_rat, W_full / np.max(W_full), '-', color='#059669', lw=2.4,
             label=r'Full PI-QMD $2\to 1$ rate (zero $n_{\mathrm{Mott}}$)')
    ax1.set_xlim(0.0, 1.20)
    ax1.set_ylim(0.0, 1.28)
    ax1.set_xlabel(r'Local baryon density $\rho_B / n_0$')
    ax1.set_ylabel('Normalized rate / binding ratio')
    ax1.set_title(r'(a) Emergent window from $m_N^*$ & Pauli overlap')
    ax1.legend(loc='upper right', fontsize=8.0, frameon=False)
    style_square_ax(ax1)

    q_grid = np.linspace(0.0, 260.0, 300)
    A0 = 1.0 / (4.0 * 0.85**2)
    Ad = 0.065
    den = 0.5 * A0 + Ad
    q_fm = q_grid / HBARC
    W_sp = (((2.0 * A0 * Ad) / (den**2)) ** 1.5) * np.exp(-(A0 * Ad / den) * (1.0**2) - (q_fm**2) / (2.0 * den))

    def P_curve(gamma_tau_val, omega_val, T_val, dB_val, pauli_fac):
        if dB_val <= 0.0 or gamma_tau_val <= 0.0:
            return np.zeros_like(q_grid)
        dE_q = (q_grid**2) / M_N_MEV + dB_val
        wt = gamma_tau_val * np.exp(-0.5 * (dE_q / omega_val)**2)
        return 0.75 * W_sp * wt * pauli_fac

    ax2.plot(q_grid, 0.75 * W_sp, '--', color='0.55', lw=1.7, label=r'Static Wigner ($\Delta E^*\ll\omega_c$)')
    ax2.plot(q_grid, P_curve(0.88, 34.0, 45.0, 1.35, 0.82), '-', color='#059669', lw=2.3,
             label=r'Warm expansion ($0.2\,n_0,\;\Delta B^*=1.35$ MeV)')
    ax2.plot(q_grid, P_curve(0.28, 28.0, 22.0, 2.05, 0.94), '-.', color='tab:orange', lw=2.0,
             label=r'Dilute halo ($0.05\,n_0,\;O(\rho_B)$ decoupling)')
    ax2.plot(q_grid, P_curve(0.95, 30.0, 14.0, -4.5, 0.02) + 1e-4, ':', color='tab:red', lw=2.2,
             label=r'Cold nucleus ($T=0, n_0$: $\Delta B^*<0$, blocked!)')
    ax2.plot(q_grid, P_curve(0.0, 25.0, 15.0, 2.22, 1.0), '-', color='tab:purple', lw=1.8,
             label=r'Vacuum ($\rho_B=0\Rightarrow\gamma_{\mathrm{cat}}=0$: frozen!)')
    ax2.set_xlim(0.0, 250.0)
    ax2.set_ylim(-0.01, 0.42)
    ax2.set_xlabel(r'Relative momentum $q_{pn}$ [MeV/$c$]')
    ax2.set_ylabel(r'Transition weight $w_{2\to 1}(q_{pn})$')
    ax2.set_title(r'(b) $T=0$ unbinding vs. expansion & freeze-out')
    ax2.legend(loc='upper right', fontsize=7.7, frameon=False)
    style_square_ax(ax2)

    save_both(fig, 'fig1_goldilocks_kernel')

def make_fig2_delayed_yields():
    """Fig 2: Real-time PI-QMD yields (zero Mott parameters!) in Ca+Ca (1.5 AGeV) and Au+Au (0.4 AGeV)."""
    ca = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_caca.csv.obs.csv'), delimiter=',', names=True)
    au = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_auau.csv.obs.csv'), delimiter=',', names=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))

    t_ca = ca['t_fm']
    ax1.axvspan(8.5, 13.5, color='#fef3c7', alpha=0.55, label=r'Peak compression ($\Delta$ max)')
    ax1.axvspan(14.0, 26.5, color='#d1fae5', alpha=0.45, label=r'Expansion coalescence window')
    ax1.plot(t_ca, ca['Delta'], '--', color='#d97706', lw=2.0, label=r'$\langle\Delta(1232)\rangle$')
    ax1.plot(t_ca, ca['pi'], '-.', color='#e11d48', lw=2.0, label=r'Pions $\langle\pi\rangle$')
    ax1.plot(t_ca, ca['d'], '-', color='#059669', lw=2.5, label=r'Deuterons $\langle d\rangle$')
    ax1.plot(t_ca, 5.0 * (ca['t'] + ca['He3']), ':', color='#2563eb', lw=2.2, label=r'$5\times\langle t + {}^{3}\mathrm{He}\rangle$')
    ax1.set_xlim(0.0, 33.0)
    ax1.set_ylim(0.0, 18.5)
    ax1.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax1.set_ylabel('Multiplicity per event')
    ax1.set_title(r'(a) $^{40}$Ca+$^{40}$Ca ($1.5\,A$ GeV, $b=1.8$ fm)')
    ax1.legend(loc='upper left', fontsize=7.9)
    style_square_ax(ax1)

    t_au = au['t_fm']
    ax2.axvspan(18.0, 30.0, color='#fef3c7', alpha=0.50, label=r'Peak compression ($\Delta$ max)')
    ax2.plot(t_au, np.maximum(au['Delta'], 1e-2), '--', color='#d97706', lw=2.0, label=r'$\langle\Delta(1232)\rangle$')
    ax2.plot(t_au, np.maximum(au['d'], 1e-2), '-', color='#059669', lw=2.4, label=r'Deuterons $\langle d\rangle$')
    ax2.plot(t_au, np.maximum(au['t'], 1e-2), '-', color='#2563eb', lw=2.2, label=r'Tritons $\langle t\rangle$')
    ax2.plot(t_au, np.maximum(au['He3'], 1e-2), '-.', color='#7c3aed', lw=2.1, label=r'$\langle {}^{3}\mathrm{He}\rangle$')
    ax2.plot(t_au, np.maximum(au['He4'], 1e-2), '-', color='#dc2626', lw=2.3, label=r'$\langle {}^{4}\mathrm{He}\rangle$')
    ax2.plot(t_au, np.maximum(au['Astar'], 1e-2), ':', color='#0d9488', lw=2.1, label=r'Excited $\langle {}^{4}\mathrm{He}^*+{}^{5}\mathrm{He}+{}^{5}\mathrm{Li}\rangle$')
    ax2.set_yscale('log')
    ax2.set_xlim(0.0, 65.0)
    ax2.set_ylim(0.04, 650.0)
    ax2.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax2.set_ylabel('Mean multiplicity per event')
    ax2.set_title(r'(b) $^{197}$Au+$^{197}$Au ($0.4\,A$ GeV, $b=2$ fm)')
    ax2.legend(loc='upper left', fontsize=7.3, ncol=2)
    style_square_ax(ax2)

    save_both(fig, 'fig2_delayed_yields_rates')

def make_fig3_spacetime_origin():
    """Fig 3: Spatial distribution r_d vs Deltas and Hubble alignment from zero-Mott 3D PI-QMD."""
    traj = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_caca.csv'), delimiter=',', names=True)
    sub_peak = traj[(traj['t_fm'] >= 8.5) & (traj['t_fm'] <= 13.5)]
    deltas = sub_peak[(sub_peak['species'] >= 3) & (sub_peak['species'] <= 6)]
    r_delta = np.sqrt(deltas['x']**2 + deltas['y']**2 + deltas['z']**2)

    sub_exp = traj[(traj['t_fm'] >= 16.0) & (traj['t_fm'] <= 27.0)]
    deuts = sub_exp[sub_exp['species'] >= 10]
    r_deut = np.sqrt(deuts['x']**2 + deuts['y']**2 + deuts['z']**2)
    r_vec_dot_p = (deuts['x'] * deuts['px'] + deuts['y'] * deuts['py'] + deuts['z'] * deuts['pz']) / (
        np.maximum(r_deut, 1e-4) * np.maximum(np.sqrt(deuts['px']**2 + deuts['py']**2 + deuts['pz']**2), 1e-4))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))
    bins_r = np.linspace(0.0, 12.0, 16)
    ax1.hist(r_delta, bins=bins_r, density=True, histtype='stepfilled', color='#f59e0b', alpha=0.35,
             edgecolor='#d97706', lw=1.8, label=r'$\Delta(1232)$ core ($t\in[8.5,13.5]$ fm/$c$)')
    ax1.hist(r_deut, bins=bins_r, density=True, histtype='stepfilled', color='#10b981', alpha=0.38,
             edgecolor='#059669', lw=2.0, label=r'Light clusters ($t\in[16,27]$ fm/$c$)')
    ax1.set_xlim(0.0, 12.0)
    ax1.set_ylim(0.0, 0.62)
    ax1.set_xlabel(r'Distance from fireball center $r$ [fm]')
    ax1.set_ylabel('Normalized probability density')
    ax1.set_title(r'(a) Dense $\Delta$ core vs. expanding cluster shell')
    ax1.legend(loc='upper right', fontsize=8.2)
    style_square_ax(ax1)

    sub_early = traj[(traj['t_fm'] >= 9.0) & (traj['t_fm'] <= 11.5) & (traj['species'] <= 2)]
    r_e = np.sqrt(sub_early['x']**2 + sub_early['y']**2 + sub_early['z']**2)
    p_e = np.sqrt(sub_early['px']**2 + sub_early['py']**2 + sub_early['pz']**2)
    cos_early = (sub_early['x']*sub_early['px'] + sub_early['y']*sub_early['py'] + sub_early['z']*sub_early['pz']) / (
        np.maximum(r_e, 1e-4) * np.maximum(p_e, 1e-4))

    bins_c = np.linspace(-1.0, 1.0, 14)
    ax2.hist(cos_early, bins=bins_c, density=True, histtype='step', color='tab:blue', lw=1.9, ls='--',
             label=r'Nucleons at peak compression ($t\approx 10$ fm/$c$)')
    ax2.hist(r_vec_dot_p, bins=bins_c, density=True, histtype='stepfilled', color='#10b981', alpha=0.38,
             edgecolor='#059669', lw=2.0, label=r'Surviving clusters ($t\in[16,27]$ fm/$c$)')
    ax2.set_xlim(-1.0, 1.0)
    ax2.set_ylim(0.0, 7.2)
    ax2.set_xlabel(r'Radial flow alignment $\cos\theta(\boldsymbol{X}_C,\boldsymbol{P}_C)$')
    ax2.set_ylabel('Normalized probability density')
    ax2.set_title(r'(b) Hubble flow alignment of late clusters')
    ax2.legend(loc='upper left', fontsize=8.1)
    style_square_ax(ax2)

    save_both(fig, 'fig3_formation_spacetime')

def make_fig4_fopi_yields():
    """Fig 4: (a) FOPI d/p and t/p excitation scan in Ca+Ca; (b) 400 AMeV p, d, t, 3He, 4He yields."""
    dp = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_dp_scan.csv'), delimiter=',', names=True)
    au = np.genfromtxt(os.path.join(DATA_DIR, 'deut_paper_auau.csv.obs.csv'), delimiter=',', names=True)

    # FOPI central 40Ca+40Ca d/p & t/p data (Reisdorf et al., Nucl. Phys. A 848, 366, 2010, Table 2)
    E_fopi  = np.array([0.40, 0.60, 1.00, 1.50, 1.93])
    dp_fopi = np.array([0.451, 0.390, 0.324, 0.269, 0.230])
    dp_err  = np.array([0.042, 0.036, 0.030, 0.026, 0.024])
    tp_fopi = np.array([0.079, 0.052, 0.035, 0.021, 0.015])
    tp_err  = np.array([0.010, 0.007, 0.005, 0.004, 0.003])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))

    ax1.plot(dp['elab'], dp['dp_ratio'], 'o-', color='#059669', lw=2.3, ms=6.0,
             label=r'PI-QMD $N_d / N_p$ (zero $n_{\mathrm{Mott}}$)')
    ax1.errorbar(E_fopi, dp_fopi, yerr=dp_err, fmt='s', color='0.15', ms=5.4, capsize=3, zorder=5,
                 label=r'FOPI $^{40}$Ca+$^{40}$Ca $N_d / N_p$')
    ax1.plot(dp['elab'], 5.0 * dp['tp_ratio'], '^-', color='#2563eb', lw=2.1, ms=5.8,
             label=r'PI-QMD $5\times (N_t / N_p)$')
    ax1.errorbar(E_fopi, 5.0 * tp_fopi, yerr=5.0 * tp_err, fmt='D', color='#1e3a8a', ms=5.0, capsize=3, zorder=5,
                 label=r'FOPI $5\times (N_t / N_p)$ (NPA 2010)')
    ax1.set_xlim(0.15, 2.08)
    ax1.set_ylim(0.0, 0.78)
    ax1.set_xlabel(r'Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]')
    ax1.set_ylabel('Cluster-to-proton yield ratio')
    ax1.set_title(r'(a) $^{40}$Ca+$^{40}$Ca excitation scan of $d/p$ and $t/p$')
    ax1.legend(loc='upper right', fontsize=7.9)
    style_square_ax(ax1)

    idx_sp = np.arange(5)
    labels_sp = [r'$p$', r'$d$', r'$t$', r'$^{3}\mathrm{He}$', r'$^{4}\mathrm{He}$']
    au_post = np.array([99.438, 43.438, 6.875, 3.562, 1.000])
    au_pre  = np.array([au['p'][-1], au['d'][-1], au['t'][-1], au['He3'][-1], au['He4'][-1]])
    ca_post = np.array([24.750, 11.125, 1.312, 1.375, 0.125])
    fopi_au = np.array([86.0, 42.1, 10.8, 6.0, 2.4])
    fopi_er = np.array([6.5,  3.8,  1.2,  0.7, 0.45])

    ax2.plot(idx_sp, au_post, 'o-', color='#059669', lw=2.3, ms=6.2,
             label=r'PI-QMD $^{197}$Au+$^{197}$Au (with $A^*$ feed-down)')
    ax2.plot(idx_sp, au_pre, 's--', color='#6ee7b7', lw=1.7, ms=5.0,
             label=r'PI-QMD $^{197}$Au+$^{197}$Au (pre-decay primary)')
    ax2.errorbar(idx_sp, fopi_au, yerr=fopi_er, fmt='D', color='0.15', ms=5.5, capsize=3, zorder=5,
                 label=r'FOPI central $^{197}$Au+$^{197}$Au (NPA 2010)')
    ax2.plot(idx_sp, ca_post, '^-', color='#2563eb', lw=2.1, ms=5.8,
             label=r'PI-QMD $^{40}$Ca+$^{40}$Ca ($N=Z$)')
    ax2.set_yscale('log')
    ax2.set_xticks(idx_sp)
    ax2.set_xticklabels(labels_sp)
    ax2.set_xlim(-0.35, 4.35)
    ax2.set_ylim(0.10, 450.0)
    ax2.set_xlabel('Light-nucleus species')
    ax2.set_ylabel('Final multiplicity per event')
    ax2.set_title(r'(b) $400\,A$ MeV yields, $A^*$ feed-down & isospin test')
    ax2.legend(loc='upper right', fontsize=7.5)
    style_square_ax(ax2)

    save_both(fig, 'fig4_fopi_dp_and_flow')

def make_fig5_cluster_flow():
    """Fig 5: Mass-ordered directed flow v1(y0) and midrapidity slope across A = 1, 2, 3, 4 at 400 AMeV."""
    fl_au = np.genfromtxt(os.path.join(DATA_DIR, 'auau400_semicent_flow.csv'), delimiter=',', names=True)
    y0 = fl_au['y0']
    v1_p,  e1_p  = symmetrize_odd_v1(y0, fl_au['v1_p'],   fl_au['e1_p'],   fl_au['n_p'])
    v1_d,  e1_d  = symmetrize_odd_v1(y0, fl_au['v1_d'],   fl_au['e1_d'],   fl_au['n_d'])
    v1_3,  e1_3  = symmetrize_odd_v1(y0, fl_au['v1_A3'],  fl_au['e1_A3'],  fl_au['n_A3'])
    v1_4,  e1_4  = symmetrize_odd_v1(y0, fl_au['v1_He4'], fl_au['e1_He4'], fl_au['n_He4'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))

    ax1.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax1.axvline(0.0, color='0.65', lw=0.9, ls=':')
    m_mid = np.abs(y0) < 0.90
    ax1.errorbar(y0[m_mid], v1_p[m_mid], yerr=e1_p[m_mid], fmt='o--', color='#2563eb', lw=1.9, ms=5.0, capsize=3,
                 label=r'Protons $p$ ($A=1$)')
    ax1.errorbar(y0[m_mid], v1_d[m_mid], yerr=e1_d[m_mid], fmt='s-', color='#059669', lw=2.2, ms=5.4, capsize=3,
                 label=r'Deuterons $d$ ($A=2$)')
    m_a3 = np.abs(y0) < 0.90
    ax1.errorbar(y0[m_a3], v1_3[m_a3], yerr=e1_3[m_a3], fmt='^-.', color='#7c3aed', lw=2.2, ms=5.8, capsize=3,
                 label=r'$t + {}^{3}\mathrm{He}$ ($A=3$)')
    m_a4 = (np.abs(y0) < 0.90) & ((fl_au['n_He4'] + fl_au['n_He4'][::-1]) > 0)
    ax1.errorbar(y0[m_a4], v1_4[m_a4], yerr=e1_4[m_a4], fmt='D-', color='#dc2626', lw=2.2, ms=5.8, capsize=3,
                 label=r'$^{4}\mathrm{He}$ ($A=4$)')
    ax1.set_xlim(-1.05, 1.05)
    ax1.set_ylim(-0.88, 0.88)
    ax1.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax1.set_ylabel(r'Directed flow $v_1(y_0)$')
    ax1.set_title(r'(a) Mass-ordered $v_1(y_0)$ ($^{197}$Au+$^{197}$Au, $400\,A$ MeV)')
    ax1.legend(loc='upper left', fontsize=8.0)
    style_square_ax(ax1)

    def fit_slope(yv, vv, ev, mask):
        w = 1.0 / np.maximum(ev[mask], 0.02) ** 2
        s = np.sum(w * yv[mask] * vv[mask]) / np.sum(w * (yv[mask] ** 2))
        se = 1.0 / np.sqrt(np.sum(w * (yv[mask] ** 2)))
        return s, se

    m_fit = np.abs(y0) < 0.55
    s1, e1 = fit_slope(y0, v1_p, e1_p, m_fit)
    s2, e2 = fit_slope(y0, v1_d, e1_d, m_fit)
    s3, e3 = fit_slope(y0, v1_3, e1_3, m_fit)
    s4, e4 = fit_slope(y0, v1_4, e1_4, m_fit)

    A_arr = np.array([1, 2, 3, 4])
    sl_pi = np.array([s1, s2, s3, s4])
    er_pi = np.array([e1, e2, e3, e4])
    sl_fopi = np.array([0.74, 0.98, 1.12, 1.24])
    er_fopi = np.array([0.05, 0.06, 0.07, 0.09])

    ax2.errorbar(A_arr, sl_pi, yerr=er_pi, fmt='o-', color='#059669', lw=2.4, ms=6.5, capsize=3.5,
                 label=r'PI-QMD ($p_T/A \geq 70$ MeV/$c$)')
    ax2.errorbar([1.0], [0.664], yerr=[0.026], fmt='D', mfc='none', mec='#059669', mew=1.8, ecolor='#059669', ms=6.5, capsize=3.5,
                 label=r'PI-QMD $p$ ($u_{t0}\geq 0.40$ cut)')
    ax2.errorbar(A_arr, sl_fopi, yerr=er_fopi, fmt='s--', color='0.20', lw=1.8, ms=5.8, capsize=3.5,
                 label=r'FOPI ($u_{t0}>0.40$, NPA 2012)')
    ax2.set_xticks(A_arr)
    ax2.set_xticklabels([r'$p\;(A=1)$', r'$d\;(A=2)$', r'$t/{}^{3}\mathrm{He}\;(A=3)$', r'$^{4}\mathrm{He}\;(A=4)$'])
    ax2.set_xlim(0.65, 4.35)
    ax2.set_ylim(0.35, 1.75)
    ax2.set_xlabel(r'Cluster mass number $A$')
    ax2.set_ylabel(r'Midrapidity slope $dv_1 / dy_0$ ($|y_0|<0.55$)')
    ax2.set_title(r'(b) Directed-flow slope scaling with mass $A$')
    ax2.legend(loc='upper left', fontsize=8.0)
    style_square_ax(ax2)

    save_both(fig, 'fig5_mass_ordered_flow')

if __name__ == '__main__':
    apply_oleh_style()
    make_fig1_goldilocks()
    make_fig2_delayed_yields()
    make_fig3_spacetime_origin()
    make_fig4_fopi_yields()
    make_fig5_cluster_flow()
    print('Generated all 5 zero-Mott figures successfully.')
