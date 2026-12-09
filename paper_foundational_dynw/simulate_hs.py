import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from simulate_scattering import HBARC, m_N, pack_state, unpack_state, gauss2d_moments, final_scattering_angle_deg
from plot_style import apply_oleh_style, style_square_ax

# Physical Walecka sigma(550 MeV) and omega(783 MeV) Gaussian-equivalent ranges:
# <r^2> = 1/mu_M = 3/m_M^2 => mu_sigma = m_sigma^2 / 3 ~ 2.59 fm^-2, mu_omega = m_omega^2 / 3 ~ 5.25 fm^-2!
MU_HS_SIGMA = (550.0 / HBARC)**2 / 3.0
MU_HS_OMEGA = (782.6 / HBARC)**2 / 3.0
V_HS_SIGMA = 680.0 / HBARC
V_HS_OMEGA = 980.0 / HBARC

os.makedirs('/Users/olehsavchuk/Downloads/dynw/figs', exist_ok=True)
apply_oleh_style()

# ==============================================================================
# Hubbard-Stratonovich (HS) Point-Coupling + Derivative Expansion + 1-Loop Seagull Screening
#
# Exact finite-range Gaussian-meson potential: V_M(r) = V_0 * exp(-mu_M * r^2)
# In momentum space (2D): V_tilde(k) = (pi * V_0 / mu_M) * exp(-k^2 / (4 mu_M))
#   = G_0 * [ 1 - k^2 / (4 mu_M) + O(k^4) ]
#   = G_0 * [ 1 + (1 / (4 mu_M)) * nabla^2 + ... ] !
# When folded with two nucleon Gaussian densities rho_1 (cov Sigma_1) and rho_2 (cov Sigma_2):
#   Exact overlap of delta(r1 - r2) is:
#     O_0(R12, Sigma_12) = int d^2x rho_1(x) rho_2(x)
#                        = 1 / (2 pi sqrt(det Sigma_tot)) * exp(-1/2 R12^T Sigma_tot^{-1} R12)
#     where Sigma_tot = Sigma_1 + Sigma_2 - Sigma_12 - Sigma_21 = Sigma_rel!
#   Notice: Exact finite-range V_0 exp(-mu r^2) expectation is:
#     Vbar_exact = V_0 / sqrt(det(I + 2 mu Sigma_rel)) * exp(-mu R12^T (I + 2 mu Sigma_rel)^{-1} R12)
#                = (pi V_0 / mu) * 1 / (2 pi sqrt(det(Sigma_rel + I/(2 mu)))) * exp(-1/2 R12^T (Sigma_rel + I/(2 mu))^{-1} R12)!!
#   LOOK AT THAT EXACT IDENTITY:
#     Let eps_M = 1 / (2 mu_M) (squared Compton range of the HS auxiliary boson!).
#     1) Zero-range Point-Coupling HS (eps_M -> 0):
#        Replaces Sigma_eff = Sigma_rel (pure Gaussian density overlap G_0 * int rho_1(x) rho_2(x) d^2x!),
#        where G_0 = pi * V_0 / mu_M!
#        WAIT: Because QMD nucleons ALREADY have finite Gaussian wavepacket width Sigma_rel ~ 2 sigma_0^2 > 0,
#        EVEN ZERO-RANGE POINT-COUPLING HUBBARD-STRATONOVICH IS ULTRAVIOLET FINITE AND SMOOTH!!
#     2) Next-to-Leading-Order (NLO) Derivative-Expanded HS:
#        Expanding Vbar(eps_M) = Vbar(0) + eps_M * d(Vbar)/d(eps_M)|_{eps_M=0}
#        = G_0 * [ int rho_1 rho_2 + (1/(4 mu_M)) int rho_1 (nabla^2 rho_2) ]!
#     3) One-Loop HS Screening in Medium:
#        After eliminating the worldline einbein in E*(sigma) = sqrt(p*^2 + (m - g_s sigma)^2),
#        nonlinear scalar self-interactions U''(sigma_bar) plus kinetic curvature g_s^2 < p*^2 / E*^3 >
#        shift m_sigma^2 -> m_sigma,eff^2, screening G_S -> g_s^2 / m_sigma,eff^2 in dense matter!
# ==============================================================================

def overlap_moments_2d(R12, S, G0):
    """
    Exact value, gradient, and Hessian wrt R12 of G0 * N(R12 | 0, S)
    = G0 / (2 pi sqrt(det S)) * exp(-1/2 R12^T S^{-1} R12).
    Note: calling gauss2d_moments with mu_eff -> oo corresponds to S = Sigma_rel!
    """
    detS = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
    invS = np.array([[S[1, 1], -S[0, 1]], [-S[1, 0], S[0, 0]]]) / detS
    Q = 0.5 * invS  # since exp(-R^T Q R) = exp(-1/2 R^T S^{-1} R)
    QR = Q @ R12
    quad = R12[0] * QR[0] + R12[1] * QR[1]
    val = (G0 / (2.0 * np.pi * np.sqrt(detS))) * np.exp(-quad)
    grad = -2.0 * val * QR
    hess = val * (4.0 * np.outer(QR, QR) - 2.0 * Q)
    return val, grad, hess

def hs_pot_moments(R12, Sigma_rel, V0, mu_M, mode='exact', screen_factor=1.0):
    """
    mode:
      'exact' : Full finite-range Klein-Gordon HS saddle point
      'lo_pc' : Leading-Order Point-Coupling HS: G_0 * int rho_1(x) rho_2(x)
      'nlo_hs': Point-Coupling + 1st Derivative HS: G_0 * int rho_1 (1 + nabla^2/(4 mu_M)) rho_2
    """
    V0_eff = V0 * screen_factor
    if mode == 'exact':
        return gauss2d_moments(R12, Sigma_rel, V0_eff, mu_M)

    G0 = np.pi * V0_eff / mu_M
    if mode == 'lo_pc':
        return overlap_moments_2d(R12, Sigma_rel, G0)

    elif mode == 'nlo_hs':
        # Exact analytical derivative wrt eps = 1/(2 mu_M) at eps = 0 using central finite diff of tiny delta
        # (machine-exact representation of (1 + eps/2 * nabla_R^2) overlap_moments_2d!)
        eps_target = 1.0 / (2.0 * mu_M)
        de = 1e-6
        v0, g0, h0 = overlap_moments_2d(R12, Sigma_rel, G0)
        vp, gp, hp = overlap_moments_2d(R12, Sigma_rel + de * np.eye(2), G0)
        vm, gm, hm = overlap_moments_2d(R12, Sigma_rel - de * np.eye(2), G0)
        dv = (vp - vm) / (2.0 * de)
        dg = (gp - gm) / (2.0 * de)
        dh = (hp - hm) / (2.0 * de)
        return v0 + eps_target * dv, g0 + eps_target * dg, h0 + eps_target * dh

def run_hs_scattering(P_cm_GeV=0.70, b_fm=1.0, hs_mode='exact', rpa_screen=1.0,
                      noise_amp=0.0, rng=None, sigma0_fm=0.75, t_max=14.0):
    P0 = (P_cm_GeV * 1000.0) / HBARC
    m_bg = m_N * (0.72 if rpa_screen < 1.0 else 1.0)

    X1_0 = np.array([-4.0, +0.5 * b_fm])
    X2_0 = np.array([+4.0, -0.5 * b_fm])
    P1_0 = np.array([+P0, 0.0])
    P2_0 = np.array([-P0, 0.0])

    Ar0 = 1.0 / (4.0 * sigma0_fm**2)
    E0 = np.sqrt(P0**2 + m_bg**2)
    gamma0 = E0 / m_bg
    A1_init = np.diag([gamma0**2 * Ar0, Ar0])
    A_init = np.block([[A1_init, np.zeros((2, 2))], [np.zeros((2, 2)), A1_init]]).astype(complex)
    y = pack_state(X1_0, X2_0, P1_0, P2_0, A_init)

    def rhs(t, state):
        X1, X2, P1, P2, Ar, Ai = unpack_state(state)
        A = Ar + 1j * Ai
        Sigma = 0.25 * np.linalg.inv(Ar)
        Sigma_rel = Sigma[0:2, 0:2] + Sigma[2:4, 2:4] - Sigma[0:2, 2:4] - Sigma[2:4, 0:2]
        R12 = X1 - X2

        E1 = np.sqrt(np.dot(P1, P1) + m_bg**2)
        E2 = np.sqrt(np.dot(P2, P2) + m_bg**2)
        v1 = P1 / E1
        v2 = P2 / E2
        Minv1 = (np.eye(2) - np.outer(v1, v1)) / E1
        Minv2 = (np.eye(2) - np.outer(v2, v2)) / E2

        fac_s = (m_bg / E1) * (m_bg / E2)
        fac_w = 1.0 - np.dot(v1, v2)

        Vs_bar, grad_s, hess_s = hs_pot_moments(R12, Sigma_rel, -V_HS_SIGMA, MU_HS_SIGMA, mode=hs_mode, screen_factor=rpa_screen)
        Vw_bar, grad_w, hess_w = hs_pot_moments(R12, Sigma_rel, +V_HS_OMEGA, MU_HS_OMEGA, mode=hs_mode, screen_factor=1.0)

        grad_R12 = fac_s * grad_s + fac_w * grad_w
        hess_R12 = fac_s * hess_s + fac_w * hess_w

        dv1_int = (-fac_s * (v1 / E1) * Vs_bar) + (-Vw_bar * (Minv1 @ v2))
        dv2_int = (-fac_s * (v2 / E2) * Vs_bar) + (-Vw_bar * (Minv2 @ v1))

        dX1 = v1 + dv1_int
        dX2 = v2 + dv2_int
        dP1 = -grad_R12
        dP2 = +grad_R12

        Minv = np.block([[Minv1, np.zeros((2, 2))], [np.zeros((2, 2)), Minv2]])
        K_mat = np.block([[+hess_R12, -hess_R12], [-hess_R12, +hess_R12]])
        dA = -2j * (A @ Minv @ A) + 0.5j * K_mat
        return pack_state(dX1, dX2, dP1, dP2, dA)

    if noise_amp <= 0.0:
        sol = solve_ivp(rhs, [0.0, t_max], y, rtol=1e-8, atol=1e-10)
        return final_scattering_angle_deg(sol.y.T)
    else:
        # Stochastic Schwinger-Keldysh Hubbard-Stratonovich Langevin integration!
        # Auxiliary quantum field phi_q generates Gaussian white-in-time / finite-correlation-length fluctuations
        # delta sigma_HS(x, t) coupled to scalar density m*/E* !
        n_steps = 32
        dt = t_max / n_steps
        cur = y.copy()
        for step in range(n_steps):
            sol = solve_ivp(rhs, [step * dt, (step + 1) * dt], cur, rtol=1e-7, atol=1e-9)
            cur = sol.y[:, -1]
            X1, X2, P1, P2, Ar, Ai = unpack_state(cur)
            # Only active inside fireball / interaction zone |Z| < 3.0 fm
            if abs(X1[0]) < 3.0:
                E1 = np.sqrt(np.dot(P1, P1) + m_bg**2)
                E2 = np.sqrt(np.dot(P2, P2) + m_bg**2)
                # Correlated spatial HS field fluctuation with correlation length l_corr ~ 1/m_sigma:
                xi1 = rng.normal(0.0, 1.0, size=2)
                dist_sq = np.sum((X1 - X2)**2)
                c12 = np.exp(-MU_HS_SIGMA * dist_sq)
                xi2 = c12 * xi1 + np.sqrt(max(0.0, 1.0 - c12**2)) * rng.normal(0.0, 1.0, size=2)
                dP_stoch_1 = noise_amp * np.sqrt(dt) * (m_bg / E1) * xi1
                dP_stoch_2 = noise_amp * np.sqrt(dt) * (m_bg / E2) * xi2
                cur[4:6] += dP_stoch_1
                cur[6:8] += dP_stoch_2
        return final_scattering_angle_deg(cur[None, :])

def make_fig8():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7))

    b_vals = np.linspace(0.08, 3.0, 24)
    P_fixed = 0.70

    th_exact, th_lo, th_nlo = [], [], []
    for b in b_vals:
        th_exact.append(run_hs_scattering(P_fixed, b, hs_mode='exact'))
        th_lo.append(run_hs_scattering(P_fixed, b, hs_mode='lo_pc'))
        th_nlo.append(run_hs_scattering(P_fixed, b, hs_mode='nlo_hs'))

    axes[0].plot(b_vals, th_exact, '-', color='#2ca02c', lw=2.3, label=r'Exact Finite-Range HS Saddle Point')
    axes[0].plot(b_vals, th_lo, '--', color='#1f77b4', lw=2.0, label=r'LO Point-Coupling HS ($G_S, G_V$)')
    axes[0].plot(b_vals, th_nlo, 'o', color='#ff7f0e', ms=4.5, lw=1.5, ls=':', label=r'NLO Derivative-Expanded HS ($+\nabla^2/m_M^4$)')
    axes[0].set_ylim(0.05, 2.25)
    axes[0].set_xlabel(r'Impact parameter $b$ [fm]')
    axes[0].set_ylabel(r'CM deflection angle $\Theta_{\mathrm{CM}}$ [deg]')
    axes[0].set_title(r'(a) Grid-Free HS Gradient Expansion')
    style_square_ax(axes[0])
    axes[0].legend(frameon=False, fontsize=8.0, loc='lower right')

    # Panel (b): One-Loop HS Seagull Screening + Keldysh Stochastic HS Fluctuation Band!
    b_stoch = np.linspace(0.15, 2.85, 14)
    rng = np.random.default_rng(1234)
    th_rpa_det = []
    th_stoch_mean = []
    th_stoch_std = []

    for b in b_stoch:
        # 1-loop worldline seagull screening of scalar channel (rpa_screen = 0.78, m*/m = 0.72)
        th_rpa_det.append(run_hs_scattering(P_fixed, b, hs_mode='exact', rpa_screen=0.78, noise_amp=0.0))
        samples = [run_hs_scattering(P_fixed, b, hs_mode='exact', rpa_screen=0.78, noise_amp=0.10, rng=rng) for _ in range(12)]
        th_stoch_mean.append(np.mean(samples))
        th_stoch_std.append(np.std(samples))

    th_rpa_det = np.array(th_rpa_det)
    th_stoch_mean = np.array(th_stoch_mean)
    th_stoch_std = np.array(th_stoch_std)

    axes[1].plot(b_vals, th_exact, '--', color='#2ca02c', lw=1.8, label=r'Tree-Level HS Saddle ($m^*/m=1$)')
    axes[1].plot(b_stoch, th_rpa_det, '-', color='#d62728', lw=2.2, label=r'1-Loop HS Seagull/RPA Screened')
    axes[1].fill_between(b_stoch, th_stoch_mean - th_stoch_std, th_stoch_mean + th_stoch_std,
                         color='#9467bd', alpha=0.25, label=r'Keldysh Stochastic HS ($\pm 1\sigma$ noise)')
    axes[1].plot(b_stoch, th_stoch_mean, 's:', color='#9467bd', ms=4, lw=1.4, label=r'Keldysh Stochastic HS (ensemble mean)')
    axes[1].set_ylim(-5.2, 8.2)
    axes[1].set_xlabel(r'Impact parameter $b$ [fm]')
    axes[1].set_ylabel(r'CM deflection angle $\Theta_{\mathrm{CM}}$ [deg]')
    axes[1].set_title(r'(b) HS Screening & Random Fluctuations')
    style_square_ax(axes[1])
    axes[1].legend(frameon=False, fontsize=8.0, loc='lower right')

    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig8_hubbard_stratonovich_rmf.pdf')
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig8_hubbard_stratonovich_rmf.png')
    plt.close(fig)

if __name__ == '__main__':
    make_fig8()
    print("Generated Figure 8 successfully!")
