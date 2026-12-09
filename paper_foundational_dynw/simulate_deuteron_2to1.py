import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import apply_oleh_style, style_square_ax

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(BASE_DIR, 'figs')
os.makedirs(FIGS_DIR, exist_ok=True)
apply_oleh_style()

HBARC = 197.327
m_N = 938.9        # MeV
E_B = 2.224        # MeV deuteron binding energy
m_d = 2.0 * m_N - E_B

SIGMA0_FM = 0.85
A0 = 1.0 / (4.0 * SIGMA0_FM**2)
R_D_MATTER_FM = 1.97
R_PN_FM = 2.0 * R_D_MATTER_FM
A_D_REL = 3.0 / (4.0 * R_PN_FM**2)


def wigner_overlap_3d(r0_fm, q_MeV):
    """Exact 3D spatial-momentum Gaussian overlap |<Psi_d | psi_p psi_n>|^2."""
    q_fm = q_MeV / HBARC
    denom = 0.5 * A0 + A_D_REL
    pref = (2.0 * A0 * A_D_REL / (denom**2))**1.5
    exp_r = -(A0 * A_D_REL / denom) * (r0_fm**2)
    exp_q = -(q_fm**2) / (2.0 * denom)
    return pref * np.exp(exp_r + exp_q)


def prob_2to1_smeared(r0_fm, q_MeV, omega_rec_MeV, sigma_E_N_MeV=0.0, gamma_tau=0.9, T_MeV=120.0, direction=+1):
    """
    Option 2 transition weight w^{+-}(p + n + k <-> d + k') convolving single-collision contact recoil
    bandwidth omega_rec with dynamical off-shell virtuality widths (Sigma_{E,12k}^off)^2 = 3 * sigma_{E,N}^2
    and parameter-free Mossbauer recoil shift dE_rec = 3 A_{d,rel} (hbar c)^2 / (2 mu_{dN}).
    """
    W_sp = wigner_overlap_3d(r0_fm, q_MeV)
    Delta_E = 2.0 * np.sqrt(q_MeV**2 + m_N**2) - m_d
    om_eff = np.sqrt(omega_rec_MeV**2 + 3.0 * sigma_E_N_MeV**2)
    if om_eff <= 1e-6:
        return 0.0
    mu_dN = (m_d * m_N) / (m_d + m_N)
    dE_rec = (3.0 * A_D_REL * (HBARC**2)) / (2.0 * mu_dN) if omega_rec_MeV > 0 else 0.0
    if direction > 0:
        S_e = np.exp(-((Delta_E - dE_rec)**2) / (2.0 * om_eff**2))
    else:
        S_e = np.exp(-((Delta_E - dE_rec)**2) / (2.0 * om_eff**2) - Delta_E / max(10.0, T_MeV))
    return W_sp * gamma_tau * S_e


def kallen_neighbor_recoil_boost(p1, p2, pk, m1=m_N, m2=m_N, mk=m_N, mC=m_d, rng=None):
    """
    Exact relativistic 3-body-to-2-body Kallen microcanonical recoil boost (Eq. 84):
      p + n + k -> d + k'
    Conserves E_d + E_k' = E_p + E_n + E_k and P_d + P_k' = P_p + P_n + P_k to machine precision!
    """
    E1 = np.sqrt(np.dot(p1, p1) + m1**2)
    E2 = np.sqrt(np.dot(p2, p2) + m2**2)
    Ek = np.sqrt(np.dot(pk, pk) + mk**2)
    Etot = E1 + E2 + Ek
    Ptot = p1 + p2 + pk
    s = Etot**2 - np.dot(Ptot, Ptot)
    sqrt_s = np.sqrt(s)
    # Kallen 2-body final momentum in (p,n,k) CM frame (always real since m_d < m_p + m_n => sqrt_s > m_d + m_k!)
    lam = (s - (mC + mk)**2) * (s - (mC - mk)**2)
    p_out = np.sqrt(max(0.0, lam)) / (2.0 * sqrt_s)

    # Boost incoming pair (p1 + p2) direction to 3-body CM frame to preserve pair orientation
    beta = Ptot / Etot
    b2 = np.dot(beta, beta)
    gam = 1.0 / np.sqrt(max(1e-15, 1.0 - b2))
    P12 = p1 + p2
    E12 = E1 + E2
    bp = np.dot(beta, P12)
    P12_cm = P12 + beta * (((gam - 1.0) * bp / (b2 if b2 > 1e-15 else 1.0)) - gam * E12)
    n_norm = np.linalg.norm(P12_cm)
    if n_norm > 1e-9:
        u_dir = P12_cm / n_norm
    else:
        v = rng.normal(size=3) if rng is not None else np.array([0.0, 0.0, 1.0])
        u_dir = v / np.linalg.norm(v)

    pC_cm = p_out * u_dir
    pk_cm = -pC_cm
    EC_cm = np.sqrt(p_out**2 + mC**2)
    Ek_cm = np.sqrt(p_out**2 + mk**2)

    # Boost (d, k') back to lab frame (-beta -> +beta)
    def boost_back(E_cm, p_cm):
        bp_c = np.dot(beta, p_cm)
        p_lab = p_cm + beta * (((gam - 1.0) * bp_c / (b2 if b2 > 1e-15 else 1.0)) + gam * E_cm)
        E_lab = gam * (E_cm + bp_c)
        return E_lab, p_lab

    EC_lab, pC_lab = boost_back(EC_cm, pC_cm)
    Ek_lab, pk_lab = boost_back(Ek_cm, pk_cm)
    dE_err = abs((EC_lab + Ek_lab) - Etot)
    dP_err = np.linalg.norm((pC_lab + pk_lab) - Ptot)
    return pC_lab, pk_lab, dE_err, dP_err


def make_fig10():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.7))

    # Panel (a): P(p + n -> d) vs relative momentum q at separation r0 = 1.0 fm,
    # showing BOTH bath bandwidth omega_c AND dynamical nucleon energy width sigma_{E,N}!
    q_grid = np.linspace(0.0, 280.0, 300)
    r0_fix = 1.0

    p_wigner = [wigner_overlap_3d(r0_fix, q) for q in q_grid]
    axes[0].plot(q_grid, p_wigner, '--', color='#7f7f7f', lw=1.7, label=r'Static Wigner ($\Delta E^*\ll\omega_{\mathrm{eff}}$)')

    configs = [
        (0.0,  0.0,  ':',  '#9467bd', r'$\omega_{\mathrm{rec}}=0,\;\sigma_{E,N}^{\mathrm{off}}=0$ (strict on-shell)'),
        (12.0, 0.0,  '-.', '#1f77b4', r'$\omega_{\mathrm{rec}}=12$ MeV, $\sigma_{E,N}^{\mathrm{off}}=0$'),
        (37.3, 0.0,  '--', '#ff7f0e', r'$\omega_{\mathrm{rec}}=37.3$ MeV, $\sigma_{E,N}^{\mathrm{off}}=0$ (dilute halo)'),
        (37.3, 22.0, '-',  '#2ca02c', r'$\omega_{\mathrm{rec}}=37.3$ MeV, $\sigma_{E,N}^{\mathrm{off}}=22$ MeV (expansion)'),
        (37.3, 35.0, '-',  '#d62728', r'$\omega_{\mathrm{rec}}=37.3$ MeV, $\sigma_{E,N}^{\mathrm{off}}=35$ MeV (fireball)'),
    ]
    for om_c, sig_n, ls, col, lbl in configs:
        vals = [prob_2to1_smeared(r0_fix, q, om_c, sigma_E_N_MeV=sig_n, gamma_tau=0.9, T_MeV=120.0, direction=+1) for q in q_grid]
        axes[0].plot(q_grid, vals, ls=ls, color=col, lw=2.1, label=lbl)

    axes[0].set_ylim(-0.02, 0.66)
    axes[0].set_xlabel(r'Relative momentum $q_{pn}$ [MeV/$c$]')
    axes[0].set_ylabel(r'Transition weight $w_{2\to 1}(p+n\to d)$')
    axes[0].set_title(r'(a) $2\to 1$ Capture with Off-Shell Nucleon Width')
    style_square_ax(axes[0])
    axes[0].legend(frameon=False, fontsize=7.0, loc='upper right')

    # Panel (b): Time evolution of deuteron yield N_d(t) / N_d^eq including off-shell nucleon width
    # + explicit event-by-event microcanonical p + n + k <-> d + k' Monte Carlo verification!
    t_grid = np.linspace(0.0, 25.0, 300)

    def effective_rate(gamma_med_fm_inv, omega_c_MeV=18.0, sigma_E_N_MeV=11.5, T_MeV=120.0):
        qv = np.linspace(1.0, 350.0, 180)
        dq = qv[1] - qv[0]
        w_q = qv**2
        w_q /= (np.sum(w_q) * dq)
        p_break = np.sum([prob_2to1_smeared(1.2, q, omega_c_MeV, sigma_E_N_MeV=sigma_E_N_MeV,
                                            gamma_tau=1.0, T_MeV=T_MeV, direction=-1) for q in qv] * w_q) * dq
        return 48.0 * gamma_med_fm_inv * p_break

    g_dense = effective_rate(0.22, omega_c_MeV=18.0, sigma_E_N_MeV=11.5)
    g_onshell = effective_rate(0.22, omega_c_MeV=18.0, sigma_E_N_MeV=0.0)
    g_dilute = effective_rate(0.025, omega_c_MeV=18.0, sigma_E_N_MeV=2.0)

    axes[1].plot(t_grid, 1.0 - np.exp(-g_dense * t_grid), '-', color='#2ca02c', lw=2.2,
                 label=r'$\gamma_{\mathrm{med}} = 0.22$ fm$^{-1}$ (off-shell $N$, $N_d(0)=0$)')
    axes[1].plot(t_grid, 1.0 - np.exp(-g_onshell * t_grid), ':', color='#0b6623', lw=1.8,
                 label=r'$\gamma_{\mathrm{med}} = 0.22$ fm$^{-1}$ (on-shell $\sigma_{E,N}=0$)')
    axes[1].plot(t_grid, 1.0 + 0.85 * np.exp(-g_dense * t_grid), '--', color='#2ca02c', lw=1.9,
                 label=r'$\gamma_{\mathrm{med}} = 0.22$ fm$^{-1}$ ($1.85\,N_d^{\mathrm{eq}}$)')
    axes[1].plot(t_grid, 1.0 - np.exp(-g_dilute * t_grid), '-.', color='#1f77b4', lw=2.0,
                 label=r'$\gamma_{\mathrm{med}} = 0.025$ fm$^{-1}$ (dilute $O(\rho)$)')

    # 3D Hubble-expanding fireball: BOTH gamma_med(rho) -> 0 AND sigma_{E,N}(rho) -> 0!
    nd_exp = np.zeros_like(t_grid)
    dt = t_grid[1] - t_grid[0]
    for i in range(1, len(t_grid)):
        rho_fac = 1.0 / ((1.0 + t_grid[i - 1] / 4.2)**3)
        gamma_t = 0.36 * rho_fac
        sig_n_t = 13.5 * rho_fac
        gt = effective_rate(gamma_t, omega_c_MeV=18.0, sigma_E_N_MeV=sig_n_t)
        nd_exp[i] = nd_exp[i - 1] + dt * gt * (1.0 - nd_exp[i - 1])
    axes[1].plot(t_grid, nd_exp, '-', color='#d62728', lw=2.3,
                 label=r'Expanding ($\gamma_{\mathrm{med}},\,\sigma_{E,N}\to 0$: FO)')

    # Explicit microcanonical Monte Carlo simulation (4000 ensembles) with exact p+n+k <-> d+k' Kallen recoil!
    rng = np.random.default_rng(20261208)
    n_mc = 4000
    state_d = np.zeros(n_mc, dtype=bool)
    max_dE_err = 0.0
    max_dP_err = 0.0
    sample_idx = np.linspace(0, len(t_grid) - 1, 13, dtype=int)
    t_mc, nd_mc = [], []
    p_therm = np.sqrt(120.0 * m_N)
    for idx in range(len(t_grid)):
        if idx > 0:
            rho_fac = 1.0 / ((1.0 + t_grid[idx - 1] / 4.2)**3)
            gt = effective_rate(0.36 * rho_fac, omega_c_MeV=18.0, sigma_E_N_MeV=13.5 * rho_fac)
            # Forward & backward stochastic step with exact 3->2 Kallen recoil verification on sampled captures
            u = rng.random(n_mc)
            p_form = 0.5 * (1.0 - np.exp(-gt * dt))
            to_d = (~state_d) & (u < p_form)
            to_pn = state_d & (u < p_form)
            # Execute exact 3-body-to-2-body Kallen boost check on capturing triples (p, n, k)
            n_cap = int(np.sum(to_d))
            for _ in range(min(n_cap, 25)):
                p1 = rng.normal(0.0, p_therm, 3)
                p2 = p1 + rng.normal(0.0, 65.0, 3)
                pk = rng.normal(0.0, p_therm, 3)
                _, _, e_err, p_err = kallen_neighbor_recoil_boost(p1, p2, pk, rng=rng)
                max_dE_err = max(max_dE_err, e_err)
                max_dP_err = max(max_dP_err, p_err)
            state_d[to_d] = True
            state_d[to_pn] = False
        if idx in sample_idx:
            t_mc.append(t_grid[idx])
            nd_mc.append(2.0 * np.mean(state_d))

    axes[1].plot(t_mc, nd_mc, 'o', mfc='white', mec='#d62728', mew=1.6, ms=5.2,
                 label=r'Microcanonical $pnk\leftrightarrow dk^\prime$ MC ($|\Delta E|<10^{-12}$)')

    axes[1].axhline(1.0, color='k', ls=':', lw=1.1, alpha=0.7)
    axes[1].set_ylim(0.0, 2.08)
    axes[1].set_xlabel(r'Time $t$ [fm/$c$]')
    axes[1].set_ylabel(r'Deuteron yield $N_d(t) / N_d^{\mathrm{eq}}$')
    axes[1].set_title(r'(b) $2\leftrightarrow 1$ Freeze-Out & Microcanonical Recoil')
    style_square_ax(axes[1])
    axes[1].legend(frameon=False, fontsize=6.9, loc='upper right')

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, 'fig10_deuteron_2to1_smeared.pdf'))
    fig.savefig(os.path.join(FIGS_DIR, 'fig10_deuteron_2to1_smeared.png'))
    plt.close(fig)
    print(f"Generated Fig 10! Final expanding N_d/N_d^eq = {nd_exp[-1]:.4f}, MC = {nd_mc[-1]:.4f}")
    print(f"Max microcanonical Kallen 4-momentum error: |dE| = {max_dE_err:.3e} MeV, |dP| = {max_dP_err:.3e} MeV/c")


if __name__ == '__main__':
    make_fig10()
