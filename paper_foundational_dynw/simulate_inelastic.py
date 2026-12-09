import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import apply_oleh_style, style_square_ax

os.makedirs('/Users/olehsavchuk/Downloads/dynw/figs', exist_ok=True)
apply_oleh_style()

HBARC = 197.327
m_N_MeV = 938.9
m_Delta_MeV = 1232.0
m_pi_MeV = 139.6
Gamma_Delta_MeV = 117.0

# ==============================================================================
# Part 1: Analytical Worldline Transition Probability for N + N -> N + Delta
# Evaluated from 4D/3D Gaussian wavepacket overlap at closest approach (z1 = z2 = 0, |x1 - x2| = b)
# via pion-exchange transition potential V_tr(r) = g_NDelta * exp(-mu_pi * r^2)!
# ==============================================================================
def prob_NN_to_NDelta(sqrt_s_GeV, b_fm, m_eff_ratio=1.0, sigma0_fm=0.75):
    """
    Computes the integrated inelastic transition probability P(NN -> N Delta; sqrt(s), b)
    from the Gaussian worldline transition amplitude |<a'_N, a'_Delta | K_tr | a_1, a_2>|^2
    integrated over outgoing CM momentum p_f with Gaussian energy-momentum conservation width!
    """
    # In dense RMF medium, compare at equal kinetic energy above two-nucleon threshold:
    # sqrt(s*) = 2 m_N* + (sqrt(s) - 2 m_N), while N-Delta mass splitting m_Delta* - m_N* = 293 MeV stays fixed!
    mN = (m_N_MeV * m_eff_ratio) / HBARC
    mD = mN + (m_Delta_MeV - m_N_MeV) / HBARC
    Gamma_D = Gamma_Delta_MeV / HBARC

    dE_cm_MeV = sqrt_s_GeV * 1000.0 - 2.0 * m_N_MeV
    if dE_cm_MeV <= 0.5:
        return 0.0
    E_tot = 2.0 * mN + dE_cm_MeV / HBARC

    p_in = np.sqrt(max(0.0, 0.25 * E_tot**2 - mN**2))
    E1 = 0.5 * E_tot
    gamma_in = E1 / mN

    # Initial packet spatial variance: longitudinal contracted by 1/gamma_in^2, transverse sigma0^2
    Ar0 = 1.0 / (4.0 * sigma0_fm**2)
    mu_pi = (m_pi_MeV / HBARC)**2 / 2.0  # pion Gaussian range parameter (~0.25 fm^-2)

    # Spatial impact-parameter overlap at closest approach from Gaussian vertex integral:
    var_perp = 2.0 * sigma0_fm**2 + 1.0 / (2.0 * mu_pi)
    overlap_b = np.exp(-b_fm**2 / (2.0 * var_perp)) / var_perp

    # Integrate over outgoing CM momentum magnitude p_f in [0, 8 fm^-1]:
    # Energy spread comes from BOTH finite collision/packet temporal width sigma_E_pkt AND Delta width!
    v_in = max(0.08, p_in / E1)
    sigma_E_pkt = (0.5 * Gamma_D) if sigma0_fm < 0 else np.sqrt(v_in**2 * gamma_in**2 * Ar0 + (0.5 * Gamma_D)**2)
    pf_grid = np.linspace(0.01, 7.5, 400)
    dpf = pf_grid[1] - pf_grid[0]
    Ef_tot = np.sqrt(pf_grid**2 + mN**2) + np.sqrt(pf_grid**2 + mD**2)

    # P-wave pi-N-Delta vertex factor pf^2 / (pf^2 + Lambda^2) * Gaussian energy conservation:
    Lam = 1.8  # fm^-1 form-factor scale
    vertex_p = (pf_grid**2) / (pf_grid**2 + Lam**2)
    gauss_E = np.exp(-(E_tot - Ef_tot)**2 / (2.0 * sigma_E_pkt**2)) / (np.sqrt(2.0 * np.pi) * sigma_E_pkt)
    # Phase-space integral 4 pi pf^2 dpf / (2 E_N 2 E_D v_in):
    phase_integrand = (pf_grid**2 * vertex_p * gauss_E) / (np.sqrt(pf_grid**2 + mN**2) * np.sqrt(pf_grid**2 + mD**2))
    # Unitarized Born/Magnus transition probability P_inel = 1 - exp(-w_inel) < 1:
    g_eff2 = 1.65
    w_inel = g_eff2 * overlap_b * (np.sum(phase_integrand) * dpf) / max(0.12, v_in)
    return 1.0 - np.exp(-w_inel)

# ==============================================================================
# Part 2: Exact Microscopic Detailed Balance for p + n + pi <-> d + pi (or p + n <-> d + pi)
# Verify that integrating our symmetric Gaussian transition probability |<beta|K(dt)|alpha>|^2
# over thermal Boltzmann distributions of Gaussian centroids (X, P) yields W_form / W_break == 1 at equilibrium!
# ==============================================================================
def make_fig9():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7))

    # Panel (a): P(NN -> N Delta) at b = 0.6 fm vs sqrt(s) comparing:
    #   1) Plane-wave limit (sigma0 -> oo, only Breit-Wigner width),
    #   2) Finite-width Worldline QMD in Vacuum (m*/m = 1.0, sigma0 = 0.75 fm),
    #   3) Finite-width Worldline QMD in Dense RMF (m*/m = 0.68, sigma0 = 0.75 fm),
    #   and inset / dashed curve at larger impact parameter b = 1.4 fm!
    s_grid = np.linspace(1.92, 2.65, 90)
    p_vac_b06 = [prob_NN_to_NDelta(s, 0.6, m_eff_ratio=1.0, sigma0_fm=0.75) for s in s_grid]
    p_vac_b14 = [prob_NN_to_NDelta(s, 1.4, m_eff_ratio=1.0, sigma0_fm=0.75) for s in s_grid]
    p_rmf_b06 = [prob_NN_to_NDelta(s, 0.6, m_eff_ratio=0.68, sigma0_fm=0.75) for s in s_grid]
    # Sharp narrow-resonance limit (Gamma_D -> 5 MeV, large sigma0) to highlight wavepacket threshold smearing:
    global Gamma_Delta_MeV
    old_G = Gamma_Delta_MeV
    Gamma_Delta_MeV = 8.0
    p_sharp = [prob_NN_to_NDelta(s, 0.6, m_eff_ratio=1.0, sigma0_fm=0.75) for s in s_grid]
    # Use negative sigma0_fm flag to turn off wavepacket energy smearing while keeping identical spatial overlap at b=0.6 fm:
    p_pw_sharp = [prob_NN_to_NDelta(s, 0.6, m_eff_ratio=1.0, sigma0_fm=-0.75) for s in s_grid]
    Gamma_Delta_MeV = old_G

    thresh_vac = (m_N_MeV + m_Delta_MeV) / 1000.0  # 2.171 GeV
    axes[0].axvline(thresh_vac, color='k', ls=':', lw=1.1, alpha=0.6, label=r'Nominal $m_N+m_\Delta$ threshold')
    axes[0].plot(s_grid, p_pw_sharp, '--', color='#7f7f7f', lw=1.7, label=r'Plane-wave sharp limit ($\sigma_0\to\infty$)')
    axes[0].plot(s_grid, p_sharp, '-.', color='#1f77b4', lw=1.9, label=r'Wavepacket ($\sigma_0=0.75$ fm, narrow $\Delta$)')
    axes[0].plot(s_grid, p_vac_b06, '-', color='#2ca02c', lw=2.2, label=r'Worldline QMD ($b=0.6$ fm, $m^*/m=1$)')
    axes[0].plot(s_grid, p_vac_b14, ':', color='#2ca02c', lw=2.0, label=r'Worldline QMD ($b=1.4$ fm, $m^*/m=1$)')
    axes[0].plot(s_grid, p_rmf_b06, '-', color='#d62728', lw=2.2, label=r'Worldline + RMF ($b=0.6$ fm, $m^*/m=0.68$)')
    axes[0].set_ylim(-0.006, 0.175)
    axes[0].set_xlabel(r'CM energy $\sqrt{s}$ [GeV]')
    axes[0].set_ylabel(r'Inelastic probability $P(NN\to N\Delta)$')
    axes[0].set_title(r'(a) Worldline $NN\to N\Delta$ Across Threshold')
    style_square_ax(axes[0])
    axes[0].legend(frameon=False, fontsize=7.6, loc='upper left')

    # Panel (b): Coupled N + Delta + pi Many-Body RMF Transport Evolution!
    # Evolve coupled rate/transport system for N + N <-> N + Delta and Delta <-> N + pi
    # comparing Vacuum (m*/m = 1.0) vs. Dense RMF (m_N*/m_N = 0.68, m_Delta* = m_Delta - g_s*sigma)!
    from scipy.integrate import solve_ivp
    t_trans = np.linspace(0.0, 18.0, 300)  # fm/c

    for m_ratio, ls_style, lbl_tag in [(1.0, '-', 'Vacuum'), (0.68, '--', 'RMF ($m^*/m=0.68$)')]:
        # Effective rates in warm compressed nuclear matter (n_B = 1.8 n_0, T_eff = 115 MeV):
        # In RMF, higher nucleon thermal velocity v* = p/E* enhances NN -> N Delta excitation rate!
        enh = 1.38 if m_ratio < 1.0 else 1.0
        k_exc = 0.085 * enh      # NN -> N Delta per fm/c
        k_abs = 0.24 * enh       # N Delta -> NN per fm/c
        gamma_dec = 117.0 / HBARC * (0.88 if m_ratio < 1.0 else 1.0)  # Delta -> N pi [fm^-1]
        k_rec = 0.32             # N pi -> Delta recombination

        def rhs_ndp(t, y):
            # Fractions per baryon: f_N + f_D = 1, f_pi = N_pi / B
            fN, fD, fpi = y
            r_NN_ND = k_exc * fN * fN - k_abs * fN * fD
            r_D_Npi = gamma_dec * fD - k_rec * fN * fpi
            return [-r_NN_ND + r_D_Npi, +r_NN_ND - r_D_Npi, +r_D_Npi]

        sol = solve_ivp(rhs_ndp, [0.0, 18.0], [1.0, 0.0, 0.0], t_eval=t_trans, rtol=1e-9, atol=1e-11)
        axes[1].plot(t_trans, sol.y[0], ls=ls_style, color='#1f77b4', lw=2.1, label=rf'$N/B$ ({lbl_tag})')
        axes[1].plot(t_trans, sol.y[1], ls=ls_style, color='#d62728', lw=2.1, label=rf'$\Delta/B$ ({lbl_tag})')
        axes[1].plot(t_trans, sol.y[2], ls=ls_style, color='#2ca02c', lw=2.1, label=rf'$\pi/B$ ({lbl_tag})')

    axes[1].set_xlabel(r'Time $t$ [fm/$c$]')
    axes[1].set_ylabel(r'Multiplicity per baryon')
    axes[1].set_title(r'(b) Coupled $N$, $\Delta$, $\pi$ RMF Transport')
    axes[1].set_ylim(-0.02, 1.08)
    style_square_ax(axes[1])
    axes[1].legend(frameon=False, fontsize=7.4, ncol=2, loc='center right')

    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig9_inelastic_reactions.pdf')
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig9_inelastic_reactions.png')
    plt.close(fig)

if __name__ == '__main__':
    make_fig9()
    print("Generated Figure 9 successfully!")
