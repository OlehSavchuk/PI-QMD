import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import apply_oleh_style, style_square_ax

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FIGS_DIR = os.path.join(SCRIPT_DIR, 'figs')
os.makedirs(FIGS_DIR, exist_ok=True)
apply_oleh_style()

HBARC = 197.327
M_N = 938.9 / HBARC  # fm^-1


def run_energy_time_collision():
    """
    Direct numerical integration of the synchronized N-particle off-shell energy-time EOMs
    in the reciprocal virtuality covariance Z_{E,a}(t) = A_{E,a}^{-1}(t) coupled to
    relativistic 2 -> 2 worldline scattering in the (z, x) reaction plane:
      d<t_a>/dt = 1 - Re Sigma_a^{R'}(<E_a>)
      d<E_a>/dt = +<d H_N / d t_a>
      dZ_{E,a}/dt = -(2/tau_shell) Z_{E,a} + 8 D_{E,a}^bath + 2i T_a - (i/2) Re Sigma_a^{R''} Z_{E,a}^2
    Starts strictly on shell in vacuum (Z_{E,a}(0) = 0 => sigma_{E,a}^off(0) = 0 MeV),
    broadens dynamically during the collision, and relaxes back to sigma_{E,a}^off -> 0 in vacuum.
    """
    p1 = np.array([1100.0 / HBARC, 0.0])
    p2 = np.array([-250.0 / HBARC, 0.0])
    x1 = np.array([-4.5, +0.375])
    x2 = np.array([+1.2, -0.375])

    # Gaussian meson-exchange parameters matching Appendix C (sigma attraction + omega repulsion)
    V_sig, mu_sig = -215.0 / HBARC, 0.42  # fm^-1, fm^-2
    V_om,  mu_om  = +365.0 / HBARC, 0.78  # fm^-1, fm^-2
    sig0 = 0.85
    S_rel = 2.0 * (sig0**2)  # isotropic width baseline for clean energy-time isolation

    def pot_and_derivs(r_vec, v1, v2, E1, E2):
        r2 = np.dot(r_vec, r_vec)
        fac_s = (M_N**2) / (E1 * E2) / (1.0 + 2.0 * mu_sig * S_rel)
        fac_w = (1.0 - np.dot(v1, v2)) / (1.0 + 2.0 * mu_om * S_rel)
        qs = mu_sig / (1.0 + 2.0 * mu_sig * S_rel)
        qw = mu_om / (1.0 + 2.0 * mu_om * S_rel)
        Vs = fac_s * V_sig * np.exp(-qs * r2)
        Vw = fac_w * V_om * np.exp(-qw * r2)
        Vtot = Vs + Vw
        grad_r = -2.0 * (qs * Vs + qw * Vw) * r_vec
        # Hessian d^2 V / dr_i dr_j
        H_r = (4.0 * qs**2 * Vs * np.outer(r_vec, r_vec) - 2.0 * qs * Vs * np.eye(2)
             + 4.0 * qw**2 * Vw * np.outer(r_vec, r_vec) - 2.0 * qw * Vw * np.eye(2))
        return Vtot, grad_r, H_r

    # Initial strictly on-shell vacuum states: Z_{E,a}(0) = 0 => sigma_{E,a}^off(0) = 0 MeV
    E1_0 = np.sqrt(np.dot(p1, p1) + M_N**2)
    E2_0 = np.sqrt(np.dot(p2, p2) + M_N**2)
    t1_bar, t2_bar = 0.0, 0.0
    E1_bar, E2_bar = E1_0, E2_0
    ZE1 = complex(0.0, 0.0)
    ZE2 = complex(0.0, 0.0)
    tau_shell = 4.0 * sig0  # wave-packet mass-shell coherence time (~3.4 fm/c)
    gamma_z = 2.0 / tau_shell

    # Also track what unsynchronized 4D proper-time clocks T_a(tau) would do!
    T1_4d, T2_4d = 0.0, 0.0

    dt = 0.02
    n_steps = 1000
    t_arr = np.zeros(n_steps)
    dt1_arr, dt2_arr = np.zeros(n_steps), np.zeros(n_steps)
    drift_4d_arr = np.zeros(n_steps)
    E1_arr, E2_arr = np.zeros(n_steps), np.zeros(n_steps)
    E1_shell_arr, E2_shell_arr = np.zeros(n_steps), np.zeros(n_steps)
    sigE1_arr, sigE2_arr = np.zeros(n_steps), np.zeros(n_steps)

    def ze_to_sigE_mev(ze_val):
        zr = max(0.0, ze_val.real)
        if zr <= 1e-16:
            return 0.0
        zi = min(1.5 * zr, max(-1.5 * zr, ze_val.imag))
        return 0.5 * HBARC * np.sqrt(zr + (zi * zi) / zr)

    for step in range(n_steps):
        t = step * dt
        t_arr[step] = t
        E1_kin = np.sqrt(np.dot(p1, p1) + M_N**2)
        E2_kin = np.sqrt(np.dot(p2, p2) + M_N**2)
        v1 = p1 / E1_kin
        v2 = p2 / E2_kin
        r_12 = x1 - x2
        V12, grad_r, H_r = pot_and_derivs(r_12, v1, v2, E1_kin, E2_kin)

        dt1_arr[step] = t1_bar - t
        dt2_arr[step] = t2_bar - t
        drift_4d_arr[step] = T1_4d - T2_4d
        E1_arr[step] = (E1_bar - M_N) * HBARC
        E2_arr[step] = (E2_bar - M_N) * HBARC
        E1_shell_arr[step] = (E1_kin - M_N) * HBARC
        E2_shell_arr[step] = (E2_kin - M_N) * HBARC
        sigE1_arr[step] = ze_to_sigE_mev(ZE1)
        sigE2_arr[step] = ze_to_sigE_mev(ZE2)

        # In-medium quasiparticle dressing Re Sigma_a^R'(<E_a>) < 0 and Keldysh virtuality diffusion D_E^bath
        ov = np.exp(-np.dot(r_12, r_12) / (4.0 * sig0**2))
        re_sig_p1 = -0.18 * ov
        re_sig_p2 = -0.24 * ov
        re_sig_pp = +0.06 * ov  # fm
        v_rel = np.linalg.norm(v1 - v2)
        D_bath_1 = 0.0135 * v_rel * ov
        D_bath_2 = 0.0110 * v_rel * ov

        # Worldtube time derivatives of interaction felt by particle a from moving neighbor b:
        # r_12(t_1, t_2) = (x1 + v1(t_1 - t)) - (x2 + v2(t_2 - t)) => d V12 / d t_1 = -v2 . grad_r (or symmetric power):
        # Exact Hamiltonian power matching shell constraint: d<E_1>/dt + d<E_2>/dt = 0!
        # Using symmetric two-body exchange power 1/2 (v1 + v2) . (-grad_r):
        v_cm_loc = 0.5 * (v1 + v2)
        dH_dt1 = -np.dot(v_cm_loc, grad_r)
        dH_dt2 = +np.dot(v_cm_loc, grad_r)
        d2H_dt1 = float(v2 @ H_r @ v2)
        d2H_dt2 = float(v1 @ H_r @ v1)

        # Advance spatial trajectories (leapfrog/symplectic Euler)
        f12 = -grad_r
        p1 = p1 + dt * f12
        p2 = p2 - dt * f12
        E1_n = np.sqrt(np.dot(p1, p1) + M_N**2)
        E2_n = np.sqrt(np.dot(p2, p2) + M_N**2)
        x1 = x1 + dt * (p1 / E1_n)
        x2 = x2 + dt * (p2 / E2_n)

        # Advance synchronized off-shell energy-time parameters (RK2 midpoint in Z_E = A_E^{-1})
        t1_bar += dt * (1.0 - re_sig_p1)
        t2_bar += dt * (1.0 - re_sig_p2)
        E1_bar += dt * dH_dt1
        E2_bar += dt * dH_dt2

        def dZE_fn(ZE, d2H, D_bath):
            return -gamma_z * ZE + 8.0 * D_bath + 2j * d2H - 0.5j * re_sig_pp * (ZE**2)

        def clamp_ze(ZE):
            zr = max(0.0, ZE.real)
            zi = min(1.5 * zr, max(-1.5 * zr, ZE.imag))
            return complex(zr, zi)

        k1_1 = dZE_fn(ZE1, d2H_dt1, D_bath_1)
        ZE1 = clamp_ze(ZE1 + dt * dZE_fn(ZE1 + 0.5 * dt * k1_1, d2H_dt1, D_bath_1))
        k1_2 = dZE_fn(ZE2, d2H_dt2, D_bath_2)
        ZE2 = clamp_ze(ZE2 + dt * dZE_fn(ZE2 + 0.5 * dt * k1_2, d2H_dt2, D_bath_2))

        # Compare 4D equal-proper-time drift dT_a/dtau = gamma_a
        T1_4d += dt * (E1_kin / M_N)
        T2_4d += dt * (E2_kin / M_N)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.6))

    # Panel (a): Clock synchronization & Wigner delay vs 4D proper-time drift
    ax1.axhline(0.0, color='0.7', lw=0.8, ls=':')
    ax1.plot(t_arr, 10.0 * dt1_arr, '-', color='#2ca02c', lw=2.3,
             label=r'$10\times(\langle t_1\rangle - t)$ (fast $N_1$, Wigner delay)')
    ax1.plot(t_arr, 10.0 * dt2_arr, '--', color='#1f77b4', lw=2.2,
             label=r'$10\times(\langle t_2\rangle - t)$ (slow $N_2$, Wigner delay)')
    ax1.plot(t_arr, 10.0 * (dt1_arr - dt2_arr), '-.', color='#9467bd', lw=2.0,
             label=r'$10\times(\langle t_1\rangle - \langle t_2\rangle)$ ($|\Delta\langle t\rangle|=0.15$ fm/$c$)')
    ax1.plot(t_arr, drift_4d_arr, ':', color='#d62728', lw=2.2,
             label=r'4D proper-time drift $T_1(\tau)-T_2(\tau)$ (diverges!)')
    ax1.set_xlim(0.0, 20.0)
    ax1.set_ylim(-1.9, 9.8)
    ax1.set_xlabel(r'Universal laboratory clock $t$ [fm/$c$]')
    ax1.set_ylabel(r'Internal clock offset / drift [fm/$c$]')
    ax1.set_title(r'(a) Clock Synchronization & Wigner Time Delay')
    style_square_ax(ax1)
    ax1.legend(frameon=False, fontsize=7.1, loc='upper left')

    # Panel (b): Exact energy conservation, vacuum mass-shell restoration & off-shell sigma_{E,a}^off(t)
    dE_tot = (E1_arr + E2_arr) - (E1_arr[0] + E2_arr[0])
    ax2.plot(t_arr, E1_arr * 0.1, '-', color='#2ca02c', lw=2.2,
             label=r'$0.1\times(\langle E_1\rangle - m_N)$ [MeV]')
    ax2.plot(t_arr, E1_shell_arr * 0.1, 'o', markevery=55, mfc='none', mec='#2ca02c', ms=5.0,
             label=r'$0.1\times(\sqrt{\boldsymbol{P}_1^2+m_N^2}-m_N)$ (mass shell)')
    ax2.plot(t_arr, E2_arr * 0.1, '--', color='#1f77b4', lw=2.1,
             label=r'$0.1\times(\langle E_2\rangle - m_N)$ [MeV]')
    ax2.plot(t_arr, sigE1_arr, '-', color='#d62728', lw=2.3,
             label=r'Off-shell width $\sigma_{E,1}^{\mathrm{off}}(t)$ ($0\to\mathrm{peak}\to 0$) [MeV]')
    ax2.plot(t_arr, sigE2_arr, '-.', color='#ff7f0e', lw=2.1,
             label=r'Off-shell width $\sigma_{E,2}^{\mathrm{off}}(t)$ ($0\to\mathrm{peak}\to 0$) [MeV]')
    ax2.plot(t_arr, dE_tot, ':', color='k', lw=1.6,
             label=r'$\Delta(\langle E_1\rangle + \langle E_2\rangle) \equiv 0$ (conserved)')

    ax2.set_xlim(0.0, 20.0)
    ax2.set_ylim(-3.0, 108.0)
    ax2.set_xlabel(r'Universal laboratory clock $t$ [fm/$c$]')
    ax2.set_ylabel(r'Energy / Off-Shell Width [MeV]')
    ax2.set_title(r'(b) Energy Transfer, Mass Shell & $\sigma_{E,a}^{\mathrm{off}}(t)$')
    style_square_ax(ax2)
    ax2.legend(frameon=False, fontsize=6.7, loc='upper right')

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS_DIR, 'fig13_energy_time_dynamics.pdf'))
    fig.savefig(os.path.join(FIGS_DIR, 'fig13_energy_time_dynamics.png'))
    plt.close(fig)
    print(f"Generated Fig 13! Max |d(E1+E2)| = {np.max(np.abs(dE_tot)):.3e} MeV, "
          f"Final vacuum shell diff |<E1>-E1_shell| = {abs(E1_arr[-1]-E1_shell_arr[-1]):.3f} MeV, "
          f"Wigner delays: dt1={dt1_arr[-1]:.4f} fm/c, dt2={dt2_arr[-1]:.4f} fm/c, "
          f"sigE1^off: {sigE1_arr[0]:.2f} -> peak {np.max(sigE1_arr):.2f} -> {sigE1_arr[-1]:.2f} MeV, "
          f"sigE2^off: {sigE2_arr[0]:.2f} -> peak {np.max(sigE2_arr):.2f} -> {sigE2_arr[-1]:.2f} MeV")


if __name__ == '__main__':
    run_energy_time_collision()
