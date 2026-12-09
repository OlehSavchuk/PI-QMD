import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import apply_oleh_style, style_square_ax
from simulate_scattering import HBARC, m_N, V_SIGMA, MU_SIGMA, V_OMEGA, MU_OMEGA, pack_state, unpack_state, gauss2d_moments, final_scattering_angle_deg
from simulate_deuteron_2to1 import prob_2to1_smeared

os.makedirs('/Users/olehsavchuk/Downloads/dynw/figs', exist_ok=True)
apply_oleh_style()

# ==============================================================================
# Relativistic 2 -> 2 Scattering INCLUDING Coherent (sigma + omega) Spin-Orbit Force!
# In the (z, x) reaction plane with beam along +z and impact parameter along +x:
# Orbital angular momentum L_y = z p_x - x p_z (note for z < 0, x = +b/2 > 0, p_z = +P0 > 0:
#   r12 x p1 has y-component z12 p1x - x12 p1z = -b P0 < 0!).
# Relativistic Dirac/worldline spin-orbit Hamiltonian for nucleon 1 + 2 (with spin s_y = zeta_y / 2):
#   H_SO = - sum_{a=1,2} [ 1 / (2 E_a* (E_a* + m*)) ] * (s_a x p_a*) . nabla_a (V_S_pos + V_W_pos)
# Notice V_SIGMA > 0 and V_OMEGA > 0 ADD COHERENTLY inside H_SO (same sign!), whereas in central potential
# they subtract (-V_SIGMA + V_OMEGA)!
# In 2D (z, x) with spin along y (s_a = (0, s_ay, 0), p = (pz, px, 0)):
#   (s_a x p)_z = +s_ay * px,   (s_a x p)_x = -s_ay * pz? Check right-hand rule (x, y, z):
#   s = s_y y_hat, p = px x_hat + pz z_hat => s x p = s_y (y_hat x x_hat) px + s_y (y_hat x z_hat) pz
#   = -s_y px z_hat + s_y pz x_hat!
#   So (s_a x p_a) . grad_a U_SO = s_ay * (pz * dU_SO/dx_a - px * dU_SO/dz_a)!
# ==============================================================================
def run_spin_orbit_scattering(P_cm_GeV=0.70, b_fm=1.0, zeta_y=0.0, m_eff_ratio=1.0, sigma0_fm=0.75, t_max=14.0):
    P0 = (P_cm_GeV * 1000.0) / HBARC
    m_bg = m_N * m_eff_ratio
    X1_0 = np.array([-4.0, +0.5 * b_fm])
    X2_0 = np.array([+4.0, -0.5 * b_fm])
    P1_0 = np.array([+P0, 0.0])
    P2_0 = np.array([-P0, 0.0])

    Ar0 = 1.0 / (4.0 * sigma0_fm**2)
    E0 = np.sqrt(P0**2 + m_bg**2)
    gamma0 = E0 / m_bg
    A1_init = np.diag([gamma0**2 * Ar0, Ar0])
    A_init = np.block([[A1_init, np.zeros((2, 2))], [np.zeros((2, 2)), A1_init]]).astype(complex)
    y0 = pack_state(X1_0, X2_0, P1_0, P2_0, A_init)
    s_y = 0.5 * zeta_y  # spin expectation s_y in [-1/2, +1/2]

    def rhs(t, state):
        X1, X2, P1, P2, Ar, Ai = unpack_state(state)
        A = Ar + 1j * Ai
        Sigma = 0.25 * np.linalg.inv(Ar)
        Sigma_rel = Sigma[0:2, 0:2] + Sigma[2:4, 2:4] - Sigma[0:2, 2:4] - Sigma[2:4, 0:2]
        R12 = X1 - X2  # (Z1 - Z2, X1 - X2)

        E1 = np.sqrt(np.dot(P1, P1) + m_bg**2)
        E2 = np.sqrt(np.dot(P2, P2) + m_bg**2)
        v1 = P1 / E1
        v2 = P2 / E2
        Minv1 = (np.eye(2) - np.outer(v1, v1)) / E1
        Minv2 = (np.eye(2) - np.outer(v2, v2)) / E2

        fac_s = (m_bg / E1) * (m_bg / E2)
        fac_w = 1.0 - np.dot(v1, v2)
        Vs_bar, grad_s, hess_s = gauss2d_moments(R12, Sigma_rel, -V_SIGMA, MU_SIGMA)
        Vw_bar, grad_w, hess_w = gauss2d_moments(R12, Sigma_rel, +V_OMEGA, MU_OMEGA)

        # Positive sum U_SO = |Vs_bar| + Vw_bar for coherent spin-orbit potential:
        grad_USO = -grad_s + grad_w
        hess_USO = -hess_s + hess_w

        # Spin-orbit coupling H_SO = - alpha_SO * s_y * [(P1z - P2z)/2 * grad_USO_x - (P1x - P2x)/2 * grad_USO_z] * 2
        # For symmetric polarized pair (s_1y = s_2y = s_y), relative L_y * S_y = (Z12 P_rel,x - X12 P_rel,z) * (2 s_y):
        alpha_SO = 1.0 / (E1 * (E1 + m_bg))
        Prel = 0.5 * (P1 - P2)
        # H_SO = -2 * s_y * alpha_SO * (Prel[0] * grad_USO[1] - Prel[1] * grad_USO[0])
        # dH_SO / dR12 = -2 * s_y * alpha_SO * (Prel[0] * hess_USO[:, 1] - Prel[1] * hess_USO[:, 0])
        # dH_SO / dP1  = -s_y * alpha_SO * np.array([grad_USO[1], -grad_USO[0]])
        F_SO_12 = +2.0 * s_y * alpha_SO * (Prel[0] * hess_USO[:, 1] - Prel[1] * hess_USO[:, 0])
        dv_SO_1 = -s_y * alpha_SO * np.array([grad_USO[1], -grad_USO[0]])

        grad_R12 = fac_s * grad_s + fac_w * grad_w
        hess_R12 = fac_s * hess_s + fac_w * hess_w

        dv1_int = (-fac_s * (v1 / E1) * Vs_bar) + (-Vw_bar * (Minv1 @ v2)) + dv_SO_1
        dv2_int = (-fac_s * (v2 / E2) * Vs_bar) + (-Vw_bar * (Minv2 @ v1)) - dv_SO_1

        dX1 = v1 + dv1_int
        dX2 = v2 + dv2_int
        dP1 = -grad_R12 + F_SO_12
        dP2 = +grad_R12 - F_SO_12

        Minv = np.block([[Minv1, np.zeros((2, 2))], [np.zeros((2, 2)), Minv2]])
        K_mat = np.block([[+hess_R12, -hess_R12], [-hess_R12, +hess_R12]])
        dA = -2j * (A @ Minv @ A) + 0.5j * K_mat
        return pack_state(dX1, dX2, dP1, dP2, dA)

    sol = solve_ivp(rhs, [0.0, t_max], y0, rtol=1e-8, atol=1e-10)
    return final_scattering_angle_deg(sol.y.T)

def make_fig11():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7))

    # Panel (a): Relativistic Spin-Orbit Splitting in 2 -> 2 Scattering Theta_CM(b)
    b_vals = np.linspace(0.08, 3.0, 24)
    P_fixed = 0.70

    th_unpol = [run_spin_orbit_scattering(P_fixed, b, zeta_y=0.0, m_eff_ratio=1.0) for b in b_vals]
    th_up    = [run_spin_orbit_scattering(P_fixed, b, zeta_y=+1.0, m_eff_ratio=1.0) for b in b_vals]
    th_down  = [run_spin_orbit_scattering(P_fixed, b, zeta_y=-1.0, m_eff_ratio=1.0) for b in b_vals]
    th_rmf_u = [run_spin_orbit_scattering(P_fixed, b, zeta_y=+1.0, m_eff_ratio=0.62) for b in b_vals]
    th_rmf_d = [run_spin_orbit_scattering(P_fixed, b, zeta_y=-1.0, m_eff_ratio=0.62) for b in b_vals]

    axes[0].plot(b_vals, th_unpol, '--', color='#2ca02c', lw=1.9, label=r'Unpolarized ($\zeta_y=0$, Vacuum)')
    axes[0].plot(b_vals, th_up,    '-',  color='#1f77b4', lw=2.2, label=r'Spin up ($\zeta_y=+1$, Vacuum)')
    axes[0].plot(b_vals, th_down,  '-.', color='#1f77b4', lw=2.0, label=r'Spin down ($\zeta_y=-1$, Vacuum)')
    axes[0].plot(b_vals, th_rmf_u, '-',  color='#d62728', lw=2.2, label=r'Spin up ($\zeta_y=+1$, RMF $0.62$)')
    axes[0].plot(b_vals, th_rmf_d, '-.', color='#d62728', lw=2.0, label=r'Spin down ($\zeta_y=-1$, RMF $0.62$)')
    axes[0].axhline(0.0, color='k', lw=0.7, alpha=0.35)
    axes[0].set_ylim(-0.6, 6.2)
    axes[0].set_xlabel(r'Impact parameter $b$ [fm]')
    axes[0].set_ylabel(r'CM deflection angle $\Theta_{\mathrm{CM}}$ [deg]')
    axes[0].set_title(r'(a) Spin-Orbit Splitting in $2\to 2$ Scattering')
    style_square_ax(axes[0])
    axes[0].legend(frameon=False, fontsize=7.6, loc='upper right')

    # Panel (b): Spin-Triplet (S=1) Deuteron 2->1 Coalescence W_spin = (3 + zeta_p . zeta_n)/4
    q_grid = np.linspace(0.0, 250.0, 260)
    p_base = np.array([prob_2to1_smeared(1.0, q, omega_c_MeV=18.0, gamma_tau=0.9) for q in q_grid])

    axes[1].plot(q_grid, 1.00 * p_base, '-',  color='#d62728', lw=2.2, label=r'Aligned ($\boldsymbol{\zeta}_p=\boldsymbol{\zeta}_n$, $W_{\mathrm{spin}}=1$)')
    axes[1].plot(q_grid, 0.75 * p_base, '-',  color='#2ca02c', lw=2.2, label=r'Unpolarized ($W_{\mathrm{spin}}=3/4$)')
    axes[1].plot(q_grid, 0.50 * p_base, '-.', color='#1f77b4', lw=2.0, label=r'Opposite ($\boldsymbol{\zeta}_p=-\boldsymbol{\zeta}_n$, $W_{\mathrm{spin}}=1/2$)')
    axes[1].plot(q_grid, 0.00 * p_base, ':',  color='#9467bd', lw=2.2, label=r'Entangled singlet ($S=0$, $W_{\mathrm{spin}}=0$)')
    axes[1].set_ylim(-0.02, 0.60)
    axes[1].set_xlabel(r'Relative momentum $q_{pn}$ [MeV/$c$]')
    axes[1].set_ylabel(r'Spin-weighted $w_{2\to 1}(p+n\to d)$')
    axes[1].set_title(r'(b) Spin-Triplet ($S=1$) Deuteron Coalescence')
    style_square_ax(axes[1])
    axes[1].legend(frameon=False, fontsize=7.5, loc='upper right')

    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig11_spin_dynamics.pdf')
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig11_spin_dynamics.png')
    plt.close(fig)

if __name__ == '__main__':
    make_fig11()
    print("Generated Figure 11 successfully!")
