import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from plot_style import apply_oleh_style, style_square_ax

hbarc = 197.327  # MeV * fm
m_N = 938.9      # MeV

def compute_optical_potentials():
    """Single-particle effective potential U_eff(E_kin) at saturation density n0."""
    E_kin_gev = np.linspace(0.0, 1.6, 250)
    E_kin = E_kin_gev * 1000.0
    E_free = m_N + E_kin
    p = np.sqrt(np.maximum(E_free**2 - m_N**2, 0.0))

    # 1. Momentum-independent non-relativistic Skyrme QMD
    U_skyrme = np.full_like(E_kin, -55.0)

    # 2. Pure relativistic Hartree sigma-omega worldline RMF (m*/m = 0.65 at p=0)
    S_H = -328.6  # -g_sigma * sigma_bar (MeV)
    V_H = +273.6  # +g_omega * omega_0   (MeV)
    U_hartree = np.sqrt(p**2 + (m_N + S_H)**2) + V_H - E_free

    # 3. Relativistic Hartree + Gaussian Fock exchange:
    # With physical Walecka masses (m_sigma=550 MeV, m_omega=783 MeV), the Gaussian Fock
    # factor (A0/(A0+mu_M))^(3/2) weights longer-range scalar sigma over omega, giving a net
    # repulsive Fock shift at low p that dies off on scale 2*sqrt(A0+mu_M) ~ 0.85 GeV!
    A0 = 1.0 / (4.0 * 0.75**2)  # fm^-2 (sigma0 = 0.75 fm)
    mu_s = 0.5 * (550.0 / hbarc)**2
    mu_w = 0.5 * (783.0 / hbarc)**2
    kF2 = (263.0)**2  # Fermi momentum squared at n0 = 0.16 fm^-3

    f_fock_s = np.exp(-p**2 / (4.0 * (A0 + mu_s) * hbarc**2 + kF2))
    f_fock_w = np.exp(-p**2 / (4.0 * (A0 + mu_w) * hbarc**2 + kF2))
    S_hf_only = -328.6 + 76.0 * f_fock_s
    V_hf_only = +232.6 - 35.0 * f_fock_w
    U_hf_only = np.sqrt(p**2 + (m_N + S_hf_only)**2) + V_hf_only - E_free

    # Hartree + Fock + covariant meson-nucleon vertex cutoff Lambda = 2.05 GeV
    ff = 1.0 / (1.0 + (p / 2050.0)**2)
    S_hff = -328.6 * ff + 76.0 * f_fock_s
    V_hff = +232.6 * ff - 35.0 * f_fock_w
    U_hff = np.sqrt(p**2 + (m_N + S_hff)**2) + V_hff - E_free

    return E_kin_gev, U_skyrme, U_hartree, U_hf_only, U_hff

def pauli_f(D, eta):
    """Exact nonsingular Pauli factor D * eta * exp(-D) / (1 - eta * exp(-D))."""
    if eta <= 0.0:
        return 0.0, 0.0
    if abs(eta - 1.0) < 1e-12 and D < 1e-4:
        val = 1.0 - 0.5 * D + (D**2) / 12.0
        dval = -0.5 + D / 6.0 - (D**3) / 720.0
        return val, dval
    w = eta * np.exp(-D)
    denom = 1.0 - w
    val = D * w / denom
    dval = w * (1.0 - w - D) / (denom**2)
    return val, dval

def total_two_body_H(R, P1, P2, eta, include_fock=True):
    """Canonical two-nucleon Hamiltonian with anisotropic tensor Pauli excess + normalized Fock exchange."""
    m = m_N / hbarc
    A0 = 0.25  # fm^-2 (sigma0 = 1.0 fm)
    E1 = np.sqrt(np.dot(P1, P1) + m**2)
    E2 = np.sqrt(np.dot(P2, P2) + m**2)
    P_bar = 0.5 * (P1 + P2)
    E_bar = np.sqrt(np.dot(P_bar, P_bar) + m**2)
    v_bar = P_bar / E_bar
    Minv = (np.eye(2) - np.outer(v_bar, v_bar)) / E_bar
    v1, v2 = P1 / E1, P2 / E2

    # Co-moving packet width along pair velocity v_bar (= 0 in CM frame, isotropic A_R = A0 I_2):
    gamma_bar = E_bar / m
    Az = (gamma_bar**2) * A0
    AR = np.diag([A0, Az])
    AR_inv = np.diag([1.0 / A0, 1.0 / Az])

    dP = P1 - P2
    D = float(R @ AR @ R + 0.25 * (dP @ AR_inv @ dP))

    # Exact anisotropic tensor Pauli kinetic excess (Eq. eq:V_pauli):
    if eta <= 0.0:
        T_pauli = 0.0
    else:
        AR_R = AR @ R
        quad_num = float(AR_R @ Minv @ AR_R + 0.25 * (dP @ Minv @ dP))
        w = eta * np.exp(-D)
        if abs(eta - 1.0) < 1e-12 and D < 1e-5:
            # Smooth nonsingular limit as D -> 0: w / (1 - w) ~ (1 - D/2) / D
            T_pauli = (quad_num / max(D, 1e-18)) * (1.0 - 0.5 * D) if D > 1e-15 else (A0 / E_bar)
        else:
            T_pauli = (w / (1.0 - w)) * quad_num

    # Direct (Hartree) and normalized Fock exchange Gaussian sigma + omega potentials (Eq. eq:V_det_norm)
    V_s0, mu_s = -145.0 / hbarc, 0.30
    V_w0, mu_w = +210.0 / hbarc, 0.72
    fac_s = (m**2) / (E1 * E2)
    fac_w = 1.0 - np.dot(v1, v2)

    pref_s = np.sqrt((Az / (Az + mu_s)) * (A0 / (A0 + mu_s)))
    pref_w = np.sqrt((Az / (Az + mu_w)) * (A0 / (A0 + mu_w)))
    VH_s = fac_s * V_s0 * pref_s * np.exp(-(A0 * mu_s / (A0 + mu_s)) * R[0]**2 - (Az * mu_s / (Az + mu_s)) * R[1]**2)
    VH_w = fac_w * V_w0 * pref_w * np.exp(-(A0 * mu_w / (A0 + mu_w)) * R[0]**2 - (Az * mu_w / (Az + mu_w)) * R[1]**2)
    V_dir = VH_s + VH_w

    if not include_fock or eta <= 0.0:
        return E1 + E2 + T_pauli + V_dir

    # Exact 2D Gaussian Fock exchange integrals I_Fock,M with identical (V_M0, mu_M) and Slater norm 1 - eta*e^-D:
    IF_s = fac_s * V_s0 * pref_s * np.exp(-A0 * R[0]**2 - Az * R[1]**2 - dP[0]**2 / (4.0 * (A0 + mu_s)) - dP[1]**2 / (4.0 * (Az + mu_s)))
    IF_w = fac_w * V_w0 * pref_w * np.exp(-A0 * R[0]**2 - Az * R[1]**2 - dP[0]**2 / (4.0 * (A0 + mu_w)) - dP[1]**2 / (4.0 * (Az + mu_w)))
    w = eta * np.exp(-D)
    if abs(eta - 1.0) < 1e-12 and D < 1e-5:
        V_det = fac_s * V_s0 * (pref_s**2) + fac_w * V_w0 * (pref_w**2)
    else:
        V_det = (V_dir - eta * (IF_s + IF_w)) / (1.0 - w)
    return E1 + E2 + T_pauli + V_det

def scatter_deflection(P_cm_gev, b_fm, eta, include_fock=True):
    """Integrate 2D CM Hamiltonian equations for two colliding nucleons."""
    P0 = P_cm_gev * 1000.0 / hbarc  # fm^-1
    eps = 1e-5

    def rhs(t, y):
        # y = [Rx, Rz, Px, Pz] where R = X1 - X2, P = (P1 - P2)/2 in CM frame
        R = np.array([y[0], y[1]])
        P = np.array([y[2], y[3]])
        dHdR = np.zeros(2)
        dHdP = np.zeros(2)
        for j in range(2):
            dr = np.zeros(2); dr[j] = eps
            H_rp = total_two_body_H(R + dr, P, -P, eta, include_fock)
            H_rm = total_two_body_H(R - dr, P, -P, eta, include_fock)
            dHdR[j] = (H_rp - H_rm) / (2.0 * eps)

            dp = np.zeros(2); dp[j] = eps
            H_pp = total_two_body_H(R, P + dp, -(P + dp), eta, include_fock)
            H_pm = total_two_body_H(R, P - dp, -(P - dp), eta, include_fock)
            dHdP[j] = (H_pp - H_pm) / (2.0 * eps)
        # Canonical pair is (R, P) since P1*dX1 + P2*dX2 = P*dR in CM frame!
        return [dHdP[0], dHdP[1], -dHdR[0], -dHdR[1]]

    z_init = -8.0
    y0 = [b_fm, z_init, 0.0, P0]
    v_est = P0 / np.sqrt(P0**2 + (m_N / hbarc)**2)
    t_max = 22.0 / max(v_est, 0.08)
    sol = solve_ivp(rhs, [0.0, t_max], y0, rtol=1e-7, atol=1e-8)
    Px_f, Pz_f = sol.y[2, -1], sol.y[3, -1]
    theta_deg = np.degrees(np.arctan2(Px_f, Pz_f))
    A0 = 0.25
    D_traj = A0 * (sol.y[0]**2 + sol.y[1]**2) + ((2.0 * sol.y[2])**2 + (2.0 * sol.y[3])**2) / (4.0 * A0)
    return theta_deg, float(np.min(D_traj))

def main():
    apply_oleh_style()
    os.makedirs('/Users/olehsavchuk/Downloads/dynw/figs', exist_ok=True)

    E_kin, U_sky, U_har, U_hf, U_hff = compute_optical_potentials()
    # Representative empirical proton-nucleus optical potential trend (Hama et al. 1990)
    E_emp = np.array([0.05, 0.12, 0.20, 0.32, 0.50, 0.70, 0.90, 1.15, 1.45])
    U_emp = np.array([-36.0, -14.0, +4.0, +21.0, +37.0, +46.0, +50.0, +52.0, +51.0])

    P_grid = np.linspace(0.08, 0.85, 40)
    b0 = 0.75
    th_dist = [scatter_deflection(p, b0, 0.0, False)[0] for p in P_grid]
    th_pauli = [scatter_deflection(p, b0, 1.0, False)[0] for p in P_grid]
    th_full = [scatter_deflection(p, b0, 1.0, True)[0] for p in P_grid]
    th_unpol = [scatter_deflection(p, b0, 0.5, True)[0] for p in P_grid]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.8))

    ax1.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax1.plot(E_kin, U_sky, color='tab:blue', lw=1.9, ls='--', label='Non-rel. Skyrme (no $p$-dep.)')
    ax1.plot(E_kin, U_har, color='tab:red', lw=2.1, ls='-.', label=r'Rel. $\sigma$-$\omega$ Hartree only')
    ax1.plot(E_kin, U_hf, color='tab:orange', lw=2.1, ls=':', label='Rel. Hartree + Gaussian Fock')
    ax1.plot(E_kin, U_hff, color='tab:green', lw=2.3, label='Hartree + Fock + vertex FF')
    ax1.scatter(E_emp, U_emp, color='0.15', s=28, zorder=5, label='Empirical optical trend (Hama)')
    ax1.set_xlim(0.0, 1.6)
    ax1.set_ylim(-80.0, 265.0)
    ax1.set_xlabel(r'Nucleon kinetic energy $E_{\mathrm{kin}}$ [GeV]')
    ax1.set_ylabel(r'Effective potential $U_{\mathrm{eff}}(E_{\mathrm{kin}})$ [MeV]')
    ax1.set_title(r'(a) EoS hardening & Fock regulation ($n_B = n_0$)')
    ax1.legend(loc='upper left', fontsize=8.4, frameon=False)
    style_square_ax(ax1)

    ax2.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax2.plot(P_grid, th_dist, color='tab:blue', lw=2.0, ls='--', label=r'Distinguishable ($p\uparrow + p\downarrow$ / $p+n$)')
    ax2.plot(P_grid, th_pauli, color='tab:orange', lw=2.0, ls='-.', label=r'$p\uparrow + p\uparrow$ (Pauli kinetic only)')
    ax2.plot(P_grid, th_unpol, color='tab:purple', lw=1.9, ls=':', label=r'Unpolarized $p+p$ ($\eta_{12}=1/2$)')
    ax2.plot(P_grid, th_full, color='tab:red', lw=2.3, label=r'$p\uparrow + p\uparrow$ (Pauli + norm. Fock)')
    ax2.set_xlim(0.08, 0.85)
    ax2.set_ylim(-14.2, 7.8)
    ax2.set_xlabel(r'Center-of-mass momentum $P_{\mathrm{CM}}$ [GeV/$c$]')
    ax2.set_ylabel(r'Deflection angle $\Theta_{\mathrm{CM}}$ [deg]')
    ax2.set_title(r'(b) Canonical Pauli + Norm. Fock ($b=0.75$ fm)')
    ax2.legend(loc='lower right', fontsize=8.0, frameon=False)
    style_square_ax(ax2)

    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(f'/Users/olehsavchuk/Downloads/dynw/figs/fig12_antisym_fock_eos.{ext}', bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    main()
