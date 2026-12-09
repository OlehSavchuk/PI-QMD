import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from plot_style import apply_oleh_style, style_square_ax

os.makedirs('/Users/olehsavchuk/Downloads/dynw/figs', exist_ok=True)
apply_oleh_style()

HBARC = 197.327
m_N = 938.9 / HBARC  # ~ 4.758 fm^-1

# Meson-exchange 2-body Gaussian parameters (attractive sigma + short-range repulsive omega):
# Chosen with realistic nuclear ranges (~1.8 fm scalar attraction, ~0.85 fm vector core)
V_SIGMA = 145.0 / HBARC  # fm^-1
MU_SIGMA = 0.30          # fm^-2
V_OMEGA = 210.0 / HBARC  # fm^-1
MU_OMEGA = 0.72          # fm^-2

def gauss2d_moments(R12, Sigma_rel, V0, mu):
    """
    Exact expectation, gradient, and 2x2 Hessian of V(r) = V0 * exp(-mu * |r|^2)
    for r ~ N(R12, Sigma_rel) in 2D (z, x).
    """
    M = np.eye(2) + 2.0 * mu * Sigma_rel
    detM = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    invM = np.array([[M[1, 1], -M[0, 1]], [-M[1, 0], M[0, 0]]]) / detM
    Q = mu * invM
    QR = Q @ R12
    quad = R12[0] * QR[0] + R12[1] * QR[1]
    Vbar = (V0 / np.sqrt(detM)) * np.exp(-quad)
    grad = -2.0 * Vbar * QR
    hess = Vbar * (4.0 * np.outer(QR, QR) - 2.0 * Q)
    return Vbar, grad, hess

def pack_state(X1, X2, P1, P2, A):
    idx_u = np.triu_indices(4)
    return np.concatenate([X1, X2, P1, P2, A[idx_u].real, A[idx_u].imag])

def unpack_state(y):
    X1 = y[0:2]
    X2 = y[2:4]
    P1 = y[4:6]
    P2 = y[6:8]
    Ar = np.zeros((4, 4))
    Ai = np.zeros((4, 4))
    idx_u = np.triu_indices(4)
    Ar[idx_u] = y[8:18]
    Ar = Ar + Ar.T - np.diag(np.diag(Ar))
    Ai[idx_u] = y[18:28]
    Ai = Ai + Ai.T - np.diag(np.diag(Ai))
    return X1, X2, P1, P2, Ar, Ai

def run_2x2_scattering(
    P_cm_GeV=0.80,
    b_fm=1.0,
    relativistic=True,
    dynamic_width=True,
    m_eff_ratio=1.0,
    B_omega=0.0,       # gw * d(omega_z)/dx [fm^-2] -> vortical vector shear field!
    sigma0_fm=0.75,
    z0_fm=4.0,
    t_max=13.0,
    n_eval=260
):
    """
    Simulate 2 -> 2 nucleon-nucleon scattering in the (z, x) reaction plane.
    Coordinates: q = (z1, x1, z2, x2).
    """
    P0 = (P_cm_GeV * 1000.0) / HBARC  # fm^-1
    m_bg = m_N * m_eff_ratio

    X1_0 = np.array([-z0_fm, +0.5 * b_fm])
    X2_0 = np.array([+z0_fm, -0.5 * b_fm])

    # Canonical momenta: P_a = p*_a + gw * omega(X_a), where gw * omega = (B_omega * x, 0)
    p1_kin_0 = np.array([+P0, 0.0])
    p2_kin_0 = np.array([-P0, 0.0])
    P1_0 = p1_kin_0 + np.array([B_omega * X1_0[1], 0.0])
    P2_0 = p2_kin_0 + np.array([B_omega * X2_0[1], 0.0])

    Ar0 = 1.0 / (4.0 * sigma0_fm**2)
    if relativistic:
        E0 = np.sqrt(P0**2 + m_bg**2)
        gamma0 = E0 / m_bg
        A1_init = np.diag([gamma0**2 * Ar0, Ar0])
        A2_init = np.diag([gamma0**2 * Ar0, Ar0])
    else:
        A1_init = np.diag([Ar0, Ar0])
        A2_init = np.diag([Ar0, Ar0])

    A_init = np.block([
        [A1_init, np.zeros((2, 2))],
        [np.zeros((2, 2)), A2_init]
    ]).astype(complex)

    y0 = pack_state(X1_0, X2_0, P1_0, P2_0, A_init)
    t_eval = np.linspace(0.0, t_max, n_eval)

    def rhs(t, y):
        X1, X2, P1, P2, Ar, Ai = unpack_state(y)
        A = Ar + 1j * Ai

        # Covariance Sigma = <dq dq^T> = 1/4 Ar^{-1}
        Sigma = 0.25 * np.linalg.inv(Ar)
        Sigma_rel = Sigma[0:2, 0:2] + Sigma[2:4, 2:4] - Sigma[0:2, 2:4] - Sigma[2:4, 0:2]
        R12 = X1 - X2

        # Kinetic momenta p*_a = P_a - gw * omega(X_a), with gw * omega(z, x) = (B_omega * x, 0)
        p1s = np.array([P1[0] - B_omega * X1[1], P1[1]])
        p2s = np.array([P2[0] - B_omega * X2[1], P2[1]])

        if relativistic:
            E1 = np.sqrt(np.dot(p1s, p1s) + m_bg**2)
            E2 = np.sqrt(np.dot(p2s, p2s) + m_bg**2)
            v1 = p1s / E1
            v2 = p2s / E2
            # Relativistic anisotropic inverse mass tensors M_a^{-1} = (I - v_a v_a^T) / E_a
            Minv1 = (np.eye(2) - np.outer(v1, v1)) / E1
            Minv2 = (np.eye(2) - np.outer(v2, v2)) / E2

            # Worldline scalar factor (m*/E_1)(m*/E_2) and vector current factor (1 - v1 . v2)
            fac_s = (m_bg / E1) * (m_bg / E2)
            fac_w = 1.0 - np.dot(v1, v2)
        else:
            v1 = p1s / m_bg
            v2 = p2s / m_bg
            Minv1 = np.eye(2) / m_bg
            Minv2 = np.eye(2) / m_bg
            fac_s = 1.0
            fac_w = 1.0

        Vs_bar, grad_s, hess_s = gauss2d_moments(R12, Sigma_rel, -V_SIGMA, MU_SIGMA)
        Vw_bar, grad_w, hess_w = gauss2d_moments(R12, Sigma_rel, +V_OMEGA, MU_OMEGA)

        # Effective interaction energy V_int = fac_s * Vs_bar + fac_w * Vw_bar
        grad_R12 = fac_s * grad_s + fac_w * grad_w
        hess_R12 = fac_s * hess_s + fac_w * hess_w

        # Velocity corrections from momentum dependence of fac_s and fac_w in relativistic case:
        if relativistic:
            # d(fac_s)/dP1 = -(m_bg^2 / (E1^3 E2)) p1s = -(fac_s / E1^2) p1s? Wait: d(1/E1)/dp1 = -p1/E1^3 = -v1/(E1^2)? No: -v1/E1!
            # Check: d(E1^-1)/dp1 = -E1^-2 * (p1/E1) = -v1 / E1^2? NO: E1^2 * p1/E1 = E1*p1, wait: d(1/E)/dp = -p / E^3 = -(p/E) / E^2 = -v / E^2?
            # Wait: [v / E] has units fm, [Vs_bar] has units fm^-1, so [Vs_bar * v / E] is dimensionless! Let's check units:
            # E has units fm^-1. p has units fm^-1. d(1/E)/dp has units fm. Multiplied by E2^-1 * m^2 (dimensionless) * Vs_bar (fm^-1) -> dimensionless velocity! YES!
            dv1_int = (-fac_s * (v1 / E1) * Vs_bar) + (-Vw_bar * (Minv1 @ v2))
            dv2_int = (-fac_s * (v2 / E2) * Vs_bar) + (-Vw_bar * (Minv2 @ v1))
        else:
            dv1_int = np.zeros(2)
            dv2_int = np.zeros(2)

        dX1 = v1 + dv1_int
        dX2 = v2 + dv2_int

        # Canonical force dP_a/dt = -d<H>/dX_a:
        # Note background vector shear gw * omega_z = B_omega * x => d<H>/dx_a += d<H>/dp*_{az} * (-B_omega) = -B_omega * dX_{az}!
        F_bg_1 = np.array([0.0, +B_omega * dX1[0]])
        F_bg_2 = np.array([0.0, +B_omega * dX2[0]])

        dP1 = -grad_R12 + F_bg_1
        dP2 = +grad_R12 + F_bg_2

        if dynamic_width:
            Minv = np.block([
                [Minv1, np.zeros((2, 2))],
                [np.zeros((2, 2)), Minv2]
            ])
            K_mat = np.block([
                [+hess_R12, -hess_R12],
                [-hess_R12, +hess_R12]
            ])
            # Mixed position-momentum shear matrix C_{ij} = d^2 H / (dX_i dP_j):
            # Since p*_{az} = P_{az} - B_omega * X_{ax}, d^2 H / (dX_{ax} dP_{az}) = -B_omega * Minv_{a, z j}!
            C1 = np.zeros((2, 2))
            C2 = np.zeros((2, 2))
            if B_omega != 0.0:
                C1[1, :] = -B_omega * Minv1[0, :]
                C2[1, :] = -B_omega * Minv2[0, :]
            C_mat = np.block([
                [C1, np.zeros((2, 2))],
                [np.zeros((2, 2)), C2]
            ])
            # Add background quadratic vector stiffness d^2 H / dX_{ax}^2 = B_omega^2 * Minv_{a, zz}
            if B_omega != 0.0:
                K_mat[1, 1] += B_omega**2 * Minv1[0, 0]
                K_mat[3, 3] += B_omega**2 * Minv2[0, 0]

            dA = -2j * (A @ Minv @ A) - (C_mat @ A + A @ C_mat.T) + 0.5j * K_mat
        else:
            dA = np.zeros((4, 4), dtype=complex)

        return pack_state(dX1, dX2, dP1, dP2, dA)

    sol = solve_ivp(rhs, [0.0, t_max], y0, t_eval=t_eval, rtol=1e-8, atol=1e-10)
    return sol.t, sol.y.T

def final_scattering_angle_deg(traj, B_omega=0.0):
    X1, X2, P1, P2, _, _ = unpack_state(traj[-1])
    p1s = np.array([P1[0] - B_omega * X1[1], P1[1]])
    # Deflection angle in (z, x): positive if scattered toward +x (repulsive for x1(0) > 0), negative if attractive (-x)
    return np.degrees(np.arctan2(p1s[1], p1s[0]))

def add_cov_ellipse(ax, center, cov2x2, color, alpha=0.22, lw=1.2):
    vals, vecs = np.linalg.eigh(cov2x2)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2.0 * np.sqrt(np.maximum(vals, 1e-12))  # 2*sigma diameter (= +/- 1 sigma)
    ell = Ellipse(xy=center, width=width, height=height, angle=angle,
                  edgecolor=color, facecolor=color, alpha=alpha, lw=lw)
    ax.add_patch(ell)
    ell_edge = Ellipse(xy=center, width=width, height=height, angle=angle,
                       edgecolor=color, facecolor='none', lw=lw)
    ax.add_patch(ell_edge)

# ==============================================================================
# FIGURE 5: 2->2 Scattering Trajectories & Lorentz-Contracted Wavepacket Ellipses
# ==============================================================================
def make_fig5():
    P_GeV = 0.78
    b_fm = 1.05

    t_nr, tr_nr = run_2x2_scattering(P_GeV, b_fm, relativistic=False, dynamic_width=True, m_eff_ratio=1.0)
    t_rel, tr_rel = run_2x2_scattering(P_GeV, b_fm, relativistic=True, dynamic_width=True, m_eff_ratio=1.0)
    t_rmf, tr_rmf = run_2x2_scattering(P_GeV, b_fm, relativistic=True, dynamic_width=True, m_eff_ratio=0.62)
    t_vor, tr_vor = run_2x2_scattering(P_GeV, b_fm, relativistic=True, dynamic_width=True, m_eff_ratio=0.75, B_omega=0.045)

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6))

    # Panel (a): Centroid trajectories in reaction plane (z, x)
    cases = [
        (tr_nr,  '#1f77b4', '--', r'Non-Relativistic QMD'),
        (tr_rel, '#2ca02c', '-',  r'Relativistic Vacuum ($m_{\mathrm{bg}}^*/m=1$)'),
        (tr_rmf, '#d62728', '-',  r'Relativistic + RMF ($m_{\mathrm{bg}}^*/m=0.62$)'),
        (tr_vor, '#9467bd', '-.', r'Relativistic + Vortical $\nabla\times\boldsymbol{\omega}$'),
    ]
    for tr, col, ls, lbl in cases:
        axes[0].plot(tr[:, 0], tr[:, 1], color=col, ls=ls, lw=2.1, label=lbl)
        axes[0].plot(tr[:, 2], tr[:, 3], color=col, ls=ls, lw=1.5, alpha=0.65)

    axes[0].axhline(0.0, color='k', lw=0.6, alpha=0.3)
    axes[0].set_xlim(-4.2, 4.2)
    axes[0].set_ylim(-1.65, 1.55)
    axes[0].set_xlabel(r'Beam coordinate $z$ [fm]')
    axes[0].set_ylabel(r'Impact coordinate $x$ [fm]')
    axes[0].set_title(r'(a) $2\to 2$ Trajectories ($0.78$ GeV/$c$)')
    style_square_ax(axes[0])
    axes[0].legend(loc='lower left', fontsize=7.6, frameon=False)

    # Panel (b): Non-Relativistic 1-sigma wavepacket ellipses along trajectory (equal 1:1 square limits!)
    axes[1].plot(tr_nr[:, 0], tr_nr[:, 1], color='#1f77b4', lw=1.8, label='Nucleon 1')
    axes[1].plot(tr_nr[:, 2], tr_nr[:, 3], color='#ff7f0e', lw=1.8, label='Nucleon 2')
    snap_idx = [15, 65, 112, 162, 210]
    for idx in snap_idx:
        X1, X2, _, _, Ar, _ = unpack_state(tr_nr[idx])
        Sigma = 0.25 * np.linalg.inv(Ar)
        add_cov_ellipse(axes[1], X1, Sigma[0:2, 0:2], '#1f77b4', alpha=0.16)
        add_cov_ellipse(axes[1], X2, Sigma[2:4, 2:4], '#ff7f0e', alpha=0.16)
    axes[1].set_xlim(-3.8, 3.8)
    axes[1].set_ylim(-3.8, 3.8)
    axes[1].set_xlabel(r'$z$ [fm]')
    axes[1].set_ylabel(r'$x$ [fm]')
    axes[1].set_title(r'(b) Non-Relativistic Wavepackets')
    style_square_ax(axes[1])
    axes[1].legend(loc='upper right', fontsize=8.5, frameon=False)

    # Panel (c): Relativistic Worldline 1-sigma wavepacket ellipses (equal 1:1 square limits!)
    axes[2].plot(tr_rel[:, 0], tr_rel[:, 1], color='#2ca02c', lw=1.8, label='Nucleon 1')
    axes[2].plot(tr_rel[:, 2], tr_rel[:, 3], color='#d62728', lw=1.8, label='Nucleon 2')
    snap_idx_rel = [20, 70, 120, 172, 225]
    for idx in snap_idx_rel:
        X1, X2, _, _, Ar, _ = unpack_state(tr_rel[idx])
        Sigma = 0.25 * np.linalg.inv(Ar)
        add_cov_ellipse(axes[2], X1, Sigma[0:2, 0:2], '#2ca02c', alpha=0.18)
        add_cov_ellipse(axes[2], X2, Sigma[2:4, 2:4], '#d62728', alpha=0.18)
    axes[2].set_xlim(-3.8, 3.8)
    axes[2].set_ylim(-3.8, 3.8)
    axes[2].set_xlabel(r'$z$ [fm]')
    axes[2].set_ylabel(r'$x$ [fm]')
    axes[2].set_title(r'(c) Relativistic (Lorentz Contracted)')
    style_square_ax(axes[2])
    axes[2].legend(loc='upper right', fontsize=8.5, frameon=False)

    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig5_2x2_trajectories_ellipses.pdf')
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig5_2x2_trajectories_ellipses.png')
    plt.close(fig)

# ==============================================================================
# FIGURE 6: Deflection Function Theta(b) and Beam-Momentum Scan Theta(P_CM)
# ==============================================================================
def make_fig6():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7))

    # Panel (a): Impact-parameter scan at P_CM = 0.70 GeV/c
    b_vals = np.linspace(0.05, 3.0, 26)
    P_fixed = 0.70

    th_nr_dyn, th_rel_fix, th_rel_dyn, th_rmf_dyn = [], [], [], []
    for b in b_vals:
        _, tr1 = run_2x2_scattering(P_fixed, b, relativistic=False, dynamic_width=True, m_eff_ratio=1.0, t_max=14.0, n_eval=40)
        _, tr2 = run_2x2_scattering(P_fixed, b, relativistic=True, dynamic_width=False, m_eff_ratio=1.0, t_max=14.0, n_eval=40)
        _, tr3 = run_2x2_scattering(P_fixed, b, relativistic=True, dynamic_width=True, m_eff_ratio=1.0, t_max=14.0, n_eval=40)
        _, tr4 = run_2x2_scattering(P_fixed, b, relativistic=True, dynamic_width=True, m_eff_ratio=0.62, t_max=14.0, n_eval=40)
        th_nr_dyn.append(final_scattering_angle_deg(tr1))
        th_rel_fix.append(final_scattering_angle_deg(tr2))
        th_rel_dyn.append(final_scattering_angle_deg(tr3))
        th_rmf_dyn.append(final_scattering_angle_deg(tr4))

    axes[0].plot(b_vals, th_nr_dyn, '--', color='#1f77b4', lw=2.0, label=r'Non-Relativistic (Dynamic Width)')
    axes[0].plot(b_vals, th_rel_fix, ':', color='#ff7f0e', lw=2.0, label=r'Relativistic (Fixed Width)')
    axes[0].plot(b_vals, th_rel_dyn, '-', color='#2ca02c', lw=2.2, label=r'Relativistic Vacuum ($m_{\mathrm{bg}}^*/m=1$)')
    axes[0].plot(b_vals, th_rmf_dyn, '-', color='#d62728', lw=2.2, label=r'Relativistic + RMF ($m_{\mathrm{bg}}^*/m=0.62$)')
    axes[0].axhline(0.0, color='k', lw=0.8, alpha=0.4)
    axes[0].set_ylim(-1.8, 6.8)
    axes[0].set_xlabel(r'Impact parameter $b$ [fm]')
    axes[0].set_ylabel(r'CM deflection angle $\Theta_{\mathrm{CM}}$ [deg]')
    axes[0].set_title(r'(a) $\Theta_{\mathrm{CM}}(b)$ at $P_{\mathrm{CM}}=0.70$ GeV/$c$')
    style_square_ax(axes[0])
    axes[0].legend(frameon=False, fontsize=8.0, loc='upper right')

    # Panel (b): Beam-momentum scan P_CM in [0.18, 1.6] GeV/c at b = 1.0 fm
    P_vals = np.linspace(0.18, 1.60, 24)
    b_scan = 1.0
    thP_nr, thP_rel, thP_rmf = [], [], []
    for P_val in P_vals:
        # Scale t_max inversely with velocity so particles always start well separated and exit interaction zone
        v_est = P_val / np.sqrt(P_val**2 + 0.939**2)
        tmax = min(32.0, max(10.0, 10.5 / v_est))
        _, tr_a = run_2x2_scattering(P_val, b_scan, relativistic=False, dynamic_width=True, m_eff_ratio=1.0, t_max=tmax, n_eval=40)
        _, tr_b = run_2x2_scattering(P_val, b_scan, relativistic=True, dynamic_width=True, m_eff_ratio=1.0, t_max=tmax, n_eval=40)
        _, tr_c = run_2x2_scattering(P_val, b_scan, relativistic=True, dynamic_width=True, m_eff_ratio=0.62, t_max=tmax, n_eval=40)
        thP_nr.append(final_scattering_angle_deg(tr_a))
        thP_rel.append(final_scattering_angle_deg(tr_b))
        thP_rmf.append(final_scattering_angle_deg(tr_c))

    axes[1].plot(P_vals, thP_nr, '--', color='#1f77b4', lw=2.0, label=r'Non-Relativistic QMD')
    axes[1].plot(P_vals, thP_rel, '-', color='#2ca02c', lw=2.2, label=r'Relativistic Vacuum ($m_{\mathrm{bg}}^*/m=1$)')
    axes[1].plot(P_vals, thP_rmf, '-', color='#d62728', lw=2.2, label=r'Relativistic + RMF ($m_{\mathrm{bg}}^*/m=0.62$)')
    axes[1].axhline(0.0, color='k', lw=0.8, alpha=0.4)
    axes[1].set_ylim(-2.4, 4.3)
    axes[1].set_xlabel(r'CM momentum $P_{\mathrm{CM}}$ [GeV/$c$]')
    axes[1].set_ylabel(r'CM deflection angle $\Theta_{\mathrm{CM}}$ [deg]')
    axes[1].set_title(r'(b) Attractive-to-Repulsive ($b = 1.0$ fm)')
    style_square_ax(axes[1])
    axes[1].legend(frameon=False, fontsize=8.2, loc='lower right')

    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig6_deflection_angle_scans.pdf')
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig6_deflection_angle_scans.png')
    plt.close(fig)

# ==============================================================================
# FIGURE 7: Dynamic Width Evolution & Two-Particle Quantum Correlation in 2->2
# ==============================================================================
def make_fig7():
    P_GeV = 0.78
    b_fm = 0.95

    t_nr, tr_nr = run_2x2_scattering(P_GeV, b_fm, relativistic=False, dynamic_width=True, m_eff_ratio=1.0)
    t_rel, tr_rel = run_2x2_scattering(P_GeV, b_fm, relativistic=True, dynamic_width=True, m_eff_ratio=1.0)
    t_rmf, tr_rmf = run_2x2_scattering(P_GeV, b_fm, relativistic=True, dynamic_width=True, m_eff_ratio=0.62)

    def extract_widths_and_corr(tr):
        sig_z, sig_x, corr12 = [], [], []
        for row in tr:
            _, _, _, _, Ar, _ = unpack_state(row)
            Sigma = 0.25 * np.linalg.inv(Ar)
            S11 = Sigma[0:2, 0:2]
            S22 = Sigma[2:4, 2:4]
            S12 = Sigma[0:2, 2:4]
            sig_z.append(np.sqrt(S11[0, 0]))
            sig_x.append(np.sqrt(S11[1, 1]))
            c = np.linalg.norm(S12, 'fro') / np.sqrt(np.linalg.norm(S11, 'fro') * np.linalg.norm(S22, 'fro'))
            corr12.append(c)
        return np.array(sig_z), np.array(sig_x), np.array(corr12)

    sz_nr, sx_nr, c_nr = extract_widths_and_corr(tr_nr)
    sz_rel, sx_rel, c_rel = extract_widths_and_corr(tr_rel)
    sz_rmf, sx_rmf, c_rmf = extract_widths_and_corr(tr_rmf)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7))

    axes[0].plot(t_nr, sz_nr, '--', color='#1f77b4', lw=1.9, label=r'Non-Rel: $\sigma_z$')
    axes[0].plot(t_nr, sx_nr, ':', color='#1f77b4', lw=1.9, label=r'Non-Rel: $\sigma_x$')
    axes[0].plot(t_rel, sz_rel, '-', color='#2ca02c', lw=2.1, label=r'Rel ($m_{\mathrm{bg}}^*/m=1$): $\sigma_z$')
    axes[0].plot(t_rel, sx_rel, '-.', color='#2ca02c', lw=2.1, label=r'Rel ($m_{\mathrm{bg}}^*/m=1$): $\sigma_x$')
    axes[0].plot(t_rmf, sz_rmf, '-', color='#d62728', lw=2.1, label=r'Rel RMF: $\sigma_z$')
    axes[0].plot(t_rmf, sx_rmf, '-.', color='#d62728', lw=2.1, label=r'Rel RMF: $\sigma_x$')
    axes[0].set_ylim(0.35, 2.55)
    axes[0].set_xlabel(r'Time $t$ [fm/$c$]')
    axes[0].set_ylabel(r'Single-nucleon RMS width [fm]')
    axes[0].set_title(r'(a) Longitudinal vs. Transverse Widths')
    style_square_ax(axes[0])
    axes[0].legend(frameon=False, fontsize=7.8, ncol=2, loc='upper left')

    axes[1].plot(t_nr, c_nr, '--', color='#1f77b4', lw=2.0, label=r'Non-Relativistic QMD')
    axes[1].plot(t_rel, c_rel, '-', color='#2ca02c', lw=2.2, label=r'Relativistic Vacuum ($m_{\mathrm{bg}}^*/m=1$)')
    axes[1].plot(t_rmf, c_rmf, '-', color='#d62728', lw=2.2, label=r'Relativistic + RMF ($m_{\mathrm{bg}}^*/m=0.62$)')
    axes[1].set_ylim(-0.01, 0.25)
    axes[1].set_xlabel(r'Time $t$ [fm/$c$]')
    axes[1].set_ylabel(r'Correlation $\|\Sigma_{12}\|_F / \sqrt{\|\Sigma_{11}\|_F \|\Sigma_{22}\|_F}$')
    axes[1].set_title(r'(b) Collision-Induced $NN$ Correlation')
    style_square_ax(axes[1])
    axes[1].legend(frameon=False, fontsize=8.2, loc='upper left')

    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig7_2x2_widths_entanglement.pdf')
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig7_2x2_widths_entanglement.png')
    plt.close(fig)

if __name__ == '__main__':
    make_fig5()
    make_fig6()
    make_fig7()
    print("Generated Figures 5, 6, and 7 successfully!")
