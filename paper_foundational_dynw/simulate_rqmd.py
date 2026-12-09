import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import apply_oleh_style, style_square_ax

os.makedirs('/Users/olehsavchuk/Downloads/dynw/figs', exist_ok=True)
apply_oleh_style()

# Physical units: hbar*c = 197.327 MeV*fm. Work in fm (time in fm/c, mass in fm^-1).
HBARC = 197.327
m_N = 938.9 / HBARC  # ~ 4.758 fm^-1

# ==============================================================================
# FIGURE 1: Relativistic Anisotropic Wavepacket Spreading from Worldline QMD
# dA/dt = -2i A M_rel^{-1}(P) A
# Longitudinal M_rel^{-1}_{||} = 1 / (gamma^3 m), Transverse M_rel^{-1}_{perp} = 1 / (gamma m)
# ==============================================================================
def make_fig1():
    t_grid = np.linspace(0, 12.0, 400)  # fm/c
    sigma0 = 1.0  # fm rest-frame RMS width: <dx^2>_0 = sigma0^2 => Ar0 = 1 / (4 sigma0^2)
    Ar0 = 1.0 / (4.0 * sigma0**2)

    betas = [0.0, 0.6, 0.85, 0.96]
    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7))

    for beta, col in zip(betas, colors):
        gamma = 1.0 / np.sqrt(1.0 - beta**2)
        P = gamma * m_N * beta
        E = gamma * m_N

        # Initial Lorentz-contracted Gaussian packet: Ar_par(0) = gamma^2 Ar0, Ar_perp(0) = Ar0
        Minv_par = 1.0 / (gamma**3 * m_N)
        Minv_perp = 1.0 / (gamma * m_N)

        def rhs(t, y):
            # y = [Ar_par, Ai_par, Ar_perp, Ai_perp]
            Ar_p, Ai_p, Ar_t, Ai_t = y
            A_p = Ar_p + 1j * Ai_p
            A_t = Ar_t + 1j * Ai_t
            dA_p = -2j * Minv_par * A_p**2
            dA_t = -2j * Minv_perp * A_t**2
            return [dA_p.real, dA_p.imag, dA_t.real, dA_t.imag]

        sol = solve_ivp(rhs, [t_grid[0], t_grid[-1]], [gamma**2 * Ar0, 0.0, Ar0, 0.0],
                        t_eval=t_grid, rtol=1e-10, atol=1e-12)
        sigma_par = 1.0 / np.sqrt(4.0 * sol.y[0])
        sigma_perp = 1.0 / np.sqrt(4.0 * sol.y[2])

        lbl = rf'$\beta={beta:.2f}\ (\gamma={gamma:.2f})$'
        axes[0].plot(t_grid, sigma_par, color=col, lw=2.0, label=lbl)
        axes[1].plot(t_grid, sigma_perp, color=col, lw=2.0, label=lbl)

        # Analytical check: sigma_par(t) = (sigma0/gamma) * sqrt(1 + (t / (2 m_N sigma0^2 gamma))^2)
        sig_par_exact = (sigma0 / gamma) * np.sqrt(1.0 + (t_grid / (2.0 * m_N * sigma0**2 * gamma))**2)
        axes[0].plot(t_grid[::40], sig_par_exact[::40], 'o', color=col, ms=4, alpha=0.7)

    axes[0].set_xlabel(r'Lab time $t$ [fm/$c$]')
    axes[0].set_ylabel(r'Longitudinal RMS width $\sigma_\parallel(t)$ [fm]')
    axes[0].set_title(r'(a) Longitudinal Width ($M_\parallel^{-1} = (\gamma^3 m)^{-1}$)')
    axes[0].set_ylim(0.15, 1.85)
    style_square_ax(axes[0])
    axes[0].legend(frameon=False, loc='upper left')

    axes[1].set_xlabel(r'Lab time $t$ [fm/$c$]')
    axes[1].set_ylabel(r'Transverse RMS width $\sigma_\perp(t)$ [fm]')
    axes[1].set_title(r'(b) Transverse Width ($M_\perp^{-1} = (\gamma m)^{-1}$)')
    axes[1].set_ylim(0.95, 1.72)
    style_square_ax(axes[1])
    axes[1].legend(frameon=False, loc='upper left')

    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig1_relativistic_spreading.pdf')
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig1_relativistic_spreading.png')
    plt.close(fig)

# ==============================================================================
# FIGURE 2: Relativistic Bound Wavepacket Lorentz Contraction & Breathing Modes
# Completes Section IV.B / Page 3 ("By solving ODE: add plots") of 2022 draft!
# ==============================================================================
def make_fig2():
    omega0 = 0.45  # fm^-1 (~ 89 MeV oscillator scale)
    Ar0_eq = 0.5 * m_N * omega0  # rest-frame stationary Re(A)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7))

    # Panel (a): Stationary relativistic density profiles |psi(dx_||)|^2 at different gamma
    dx = np.linspace(-2.5, 2.5, 500)
    gammas = [1.0, 1.5, 2.5, 4.0]
    cols = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728']
    for g, col in zip(gammas, cols):
        Ar_g = g**2 * Ar0_eq
        rho = np.sqrt(2.0 * Ar_g / np.pi) * np.exp(-2.0 * Ar_g * dx**2)
        axes[0].plot(dx, rho, color=col, lw=2.0, label=rf'$\gamma = {g:.1f}\ (\sigma_\parallel = \sigma_0/{g:.1f})$')

    axes[0].set_xlabel(r'Co-moving coordinate $x_\parallel - v t$ [fm]')
    axes[0].set_ylabel(r'Density $|\psi(x_\parallel, t)|^2$ [fm$^{-1}$]')
    axes[0].set_title(r'(a) Stationary Bound Lorentz Contraction')
    axes[0].set_ylim(-0.1, 3.85)
    style_square_ax(axes[0])
    axes[0].legend(frameon=False, loc='upper right', fontsize=8.8)

    # Panel (b): Dynamic breathing oscillations when squeezed away from equilibrium (Ar(0) = 0.55 * Ar_eq)
    t_grid = np.linspace(0, 28.0, 600)
    for g, col in zip([1.0, 1.8, 3.0], ['#1f77b4', '#ff7f0e', '#d62728']):
        Minv_par = 1.0 / (g**3 * m_N)
        K_par = g * m_N * omega0**2  # boosted scalar stiffness k_lab,|| = gamma m omega0^2
        Minv_perp = 1.0 / (g * m_N)
        K_perp = m_N * omega0**2 / g  # transverse scalar stiffness k_lab,perp = m omega0^2 / gamma

        def rhs_breath(t, y):
            Ar_p, Ai_p, Ar_t, Ai_t = y
            dA_p = -2j * Minv_par * (Ar_p + 1j * Ai_p)**2 + 0.5j * K_par
            dA_t = -2j * Minv_perp * (Ar_t + 1j * Ai_t)**2 + 0.5j * K_perp
            return [dA_p.real, dA_p.imag, dA_t.real, dA_t.imag]

        y0 = [0.55 * g**2 * Ar0_eq, 0.0, 0.55 * Ar0_eq, 0.0]
        sol = solve_ivp(rhs_breath, [t_grid[0], t_grid[-1]], y0, t_eval=t_grid, rtol=1e-10, atol=1e-12)
        # Plot normalized Re(A_||)/(gamma^2 Ar0_eq) and Re(A_perp)/Ar0_eq -> identical universal curve!
        axes[1].plot(t_grid, sol.y[0] / (g**2 * Ar0_eq), color=col, lw=2.0,
                     label=rf'$\gamma={g:.1f}$: $\mathrm{{Re}}A_\parallel / (\gamma^2 A_0)$')
        axes[1].plot(t_grid[::18], sol.y[2][::18] / Ar0_eq, 'x', color=col, ms=5,
                     label=rf'$\gamma={g:.1f}$: $\mathrm{{Re}}A_\perp / A_0$')

    axes[1].axhline(1.0, color='k', ls='--', lw=0.9, alpha=0.5)
    axes[1].set_xlabel(r'Lab time $t$ [fm/$c$]')
    axes[1].set_ylabel(r'Normalized inverse width $\mathrm{Re}A / \mathrm{Re}A_{\mathrm{eq}}$')
    axes[1].set_title(r'(b) Breathing Modes ($\Omega = 2\omega_0/\gamma$)')
    axes[1].set_ylim(0.45, 2.35)
    style_square_ax(axes[1])
    axes[1].legend(frameon=False, ncol=1, fontsize=8.0, loc='upper right')

    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig2_lorentz_contraction_breathing.pdf')
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig2_lorentz_contraction_breathing.png')
    plt.close(fig)

# ==============================================================================
# FIGURE 3 & 4: Two-Nucleon (Deuteron) Correlated Gaussian in RMF Medium + Kicks
# Full 2x2 complex symmetric covariance matrix A(t) for (x_p, x_n) in 1D/3D!
# Nuclear potential via Gaussian meson-exchange / RMF pocket:
# V_NN(r) = V_omega * exp(-mu_w * r^2) - V_sigma * exp(-mu_s * r^2), r = x_p - x_n
# Plus in-medium effective mass m* = m - g_sigma * sigma_bar and stochastic HRG kicks!
# ==============================================================================
def gaussian_pot_curvature_1d(dx_mean, var_r, V0, mu):
    """
    Exact Gaussian expectation of V(r) = V0 * exp(-mu * r^2) where r = x1 - x2 ~ N(dx_mean, var_r):
    <V> = V0 / sqrt(1 + 2 mu var_r) * exp(-mu dx_mean^2 / (1 + 2 mu var_r))
    Returns <V>, d<V>/d(dx_mean), d^2<V>/d(dx_mean)^2 (= <V''(r)>!)
    """
    denom = 1.0 + 2.0 * mu * var_r
    pref = V0 / np.sqrt(denom)
    arg = -mu * dx_mean**2 / denom
    E_V = pref * np.exp(arg)
    d1 = E_V * (-2.0 * mu * dx_mean / denom)
    d2 = E_V * ((-2.0 * mu / denom) + (-2.0 * mu * dx_mean / denom)**2)
    return E_V, d1, d2

def simulate_deuteron(m_eff_ratio=1.0, kick_strength=0.0, seed=42):
    rng = np.random.default_rng(seed)
    m_eff = m_N * m_eff_ratio

    # Effective NN Gaussian meson-exchange parameters (attractive sigma + short-range repulsive omega)
    # Tuned so vacuum (m*/m = 1.0) has a genuine bound state (oscillating around r_rms ~ 2 fm),
    # while reduced Dirac mass m*/m = 0.65 crosses the Mott dissociation threshold!
    V_s = 96.0 / HBARC   # fm^-1 shallow deuteron-like attractive sigma depth (E_B ~ few MeV)
    mu_s = 0.25          # fm^-2 (~ 2.0 fm range)
    V_w = 110.0 / HBARC  # fm^-1 short-range omega repulsion
    mu_w = 1.35          # fm^-2 (~ 0.86 fm core)

    # Initial correlated 2-nucleon Gaussian state: X = [-0.85, +0.85], P = [0, 0]
    A_CM_0 = 0.22
    A_rel_0 = 0.22
    A11_0 = 0.25 * A_CM_0 + A_rel_0
    A12_0 = 0.25 * A_CM_0 - A_rel_0

    y = np.array([
        -0.85, 0.85,       # X1, X2
        0.0, 0.0,          # P1, P2
        A11_0, A12_0, A11_0,  # Re A11, Re A12, Re A22
        0.0, 0.0, 0.0         # Im A11, Im A12, Im A22
    ], dtype=float)

    def rhs(t, state):
        X1, X2, P1, P2, r11, r12, r22, i11, i12, i22 = state
        Ar = np.array([[r11, r12], [r12, r22]])
        Ai = np.array([[i11, i12], [i12, i22]])
        A = Ar + 1j * Ai

        # Covariance matrix Sigma = <dx dx^T> = 1/4 Ar^{-1}
        Sigma = 0.25 * np.linalg.inv(Ar)
        var_r = Sigma[0, 0] + Sigma[1, 1] - 2.0 * Sigma[0, 1]  # <(dx1 - dx2)^2>
        dx_mean = X1 - X2

        _, dV_s, d2V_s = gaussian_pot_curvature_1d(dx_mean, var_r, -V_s, mu_s)
        _, dV_w, d2V_w = gaussian_pot_curvature_1d(dx_mean, var_r, +V_w, mu_w)
        dV_dr = dV_s + dV_w
        d2V_dr2 = d2V_s + d2V_w

        # Relativistic kinetic inverse mass for each nucleon (in medium m* = m_eff):
        E1 = np.sqrt(P1**2 + m_eff**2)
        E2 = np.sqrt(P2**2 + m_eff**2)
        Minv = np.diag([m_eff**2 / E1**3, m_eff**2 / E2**3])

        dX1 = P1 / E1
        dX2 = P2 / E2
        dP1 = -dV_dr
        dP2 = +dV_dr

        # Hessian of V(x1 - x2) is d2V_dr2 * [[1, -1], [-1, 1]]
        K_mat = d2V_dr2 * np.array([[1.0, -1.0], [-1.0, 1.0]])
        dA = -2j * (A @ Minv @ A) + 0.5j * K_mat

        return [
            dX1, dX2, dP1, dP2,
            dA[0, 0].real, dA[0, 1].real, dA[1, 1].real,
            dA[0, 0].imag, dA[0, 1].imag, dA[1, 1].imag
        ]

    t_total = 30.0
    dt_step = 0.1
    n_steps = int(t_total / dt_step)
    times = np.linspace(0, t_total, n_steps + 1)
    traj = np.zeros((n_steps + 1, len(y)))
    traj[0] = y

    # Stochastic hadronic collisions (Section IV of 2022 PDF: V_med = sum_k g delta(t - t_k) exp(-mu_m (x - x_k)^2))
    kick_times = set(rng.choice(range(15, n_steps - 10), size=12, replace=False)) if kick_strength > 0 else set()
    mu_m = 0.8  # pion/meson range^-2

    cur = y.copy()
    for step in range(n_steps):
        t0, t1 = times[step], times[step + 1]
        sol = solve_ivp(rhs, [t0, t1], cur, rtol=1e-9, atol=1e-11)
        cur = sol.y[:, -1]

        if step in kick_times:
            # Localized meson kick at random x_k near pair!
            xk = rng.normal(0.5 * (cur[0] + cur[1]), 1.2)
            sign_g = rng.choice([-1.0, 1.0]) * kick_strength
            r11, r12, r22 = cur[4], cur[5], cur[6]
            Ar = np.array([[r11, r12], [r12, r22]])
            Sigma = 0.25 * np.linalg.inv(Ar)
            # Impulsive change from delta(t - t_k) V_kick(x):
            # Delta P_a = -<d_a V_kick>, Delta Im A_aa = +1/2 <d_a^2 V_kick>
            for idx_x, idx_p, idx_i in [(0, 2, 7), (1, 3, 9)]:
                _, d1, d2 = gaussian_pot_curvature_1d(cur[idx_x] - xk, Sigma[idx_x, idx_x], sign_g, mu_m)
                cur[idx_p] -= d1
                cur[idx_i] += 0.5 * d2

        traj[step + 1] = cur

    return times, traj

def make_fig3_and_fig4():
    t_vac, tr_vac = simulate_deuteron(m_eff_ratio=1.0, kick_strength=0.0)
    t_rmf, tr_rmf = simulate_deuteron(m_eff_ratio=0.52, kick_strength=0.0)
    t_hrg, tr_hrg = simulate_deuteron(m_eff_ratio=0.78, kick_strength=2.2, seed=11)

    def extract_rel_rms_and_corr(tr):
        rms_r = []
        corr = []
        for s in tr:
            X1, X2 = s[0], s[1]
            Ar = np.array([[s[4], s[5]], [s[5], s[6]]])
            Sigma = 0.25 * np.linalg.inv(Ar)
            var_r = Sigma[0, 0] + Sigma[1, 1] - 2.0 * Sigma[0, 1]
            rms_r.append(np.sqrt((X1 - X2)**2 + var_r))
            corr.append(Sigma[0, 1] / np.sqrt(Sigma[0, 0] * Sigma[1, 1]))
        return np.array(rms_r), np.array(corr)

    rms_vac, corr_vac = extract_rel_rms_and_corr(tr_vac)
    rms_rmf, corr_rmf = extract_rel_rms_and_corr(tr_rmf)
    rms_hrg, corr_hrg = extract_rel_rms_and_corr(tr_hrg)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.7))
    axes[0].plot(t_vac, rms_vac, lw=2.0, color='#1f77b4', label=r'Vacuum bound ($m^*/m = 1.0$)')
    axes[0].plot(t_rmf, rms_rmf, lw=2.0, color='#2ca02c', ls='--', label=r'Dense RMF ($m^*/m = 0.52$, Mott)')
    axes[0].plot(t_hrg, rms_hrg, lw=2.0, color='#d62728', label=r'HRG ($m^*/m = 0.78$ + kicks)')
    axes[0].set_xlabel(r'Time $t$ [fm/$c$]')
    axes[0].set_ylabel(r'RMS separation $\sqrt{\langle (x_p - x_n)^2 \rangle}$ [fm]')
    axes[0].set_title(r'(a) In-Medium Deuteron Survival vs. Breakup')
    axes[0].set_ylim(0, 9.5)
    style_square_ax(axes[0])
    axes[0].legend(frameon=False, loc='upper left', fontsize=8.8)

    axes[1].plot(t_vac, corr_vac, lw=2.0, color='#1f77b4', label=r'Vacuum bound ($m^*/m = 1.0$)')
    axes[1].plot(t_rmf, corr_rmf, lw=2.0, color='#2ca02c', ls='--', label=r'Dense RMF ($m^*/m = 0.52$)')
    axes[1].plot(t_hrg, corr_hrg, lw=2.0, color='#d62728', label=r'HRG medium + kicks')
    axes[1].set_xlabel(r'Time $t$ [fm/$c$]')
    axes[1].set_ylabel(r'Correlation $\rho_{pn} = \Sigma_{pn}/\sqrt{\Sigma_{pp}\Sigma_{nn}}$')
    axes[1].set_title(r'(b) Dynamic $p$-$n$ Correlation Evolution')
    axes[1].set_ylim(-0.08, 0.78)
    style_square_ax(axes[1])
    axes[1].legend(frameon=False, loc='upper right', fontsize=8.8)

    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig3_in_medium_deuteron.pdf')
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig3_in_medium_deuteron.png')
    plt.close(fig)

    # Figure 4: 2D Joint density |psi(x_p, x_n, t)|^2 snapshots (Vacuum Bound Oscillation vs Medium Dissociation)
    grid = np.linspace(-6.0, 6.0, 220)
    XP, XN = np.meshgrid(grid, grid)

    snap_indices = [0, 60, 150, 280]  # t = 0, 6, 15, 28 fm/c
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4), sharex=True, sharey=True)

    for col_idx, idx in enumerate(snap_indices):
        for row_idx, (tr, row_lbl) in enumerate([(tr_vac, 'Vacuum Bound'), (tr_hrg, 'HRG Medium')]):
            s = tr[idx]
            X1, X2 = s[0], s[1]
            Ar = np.array([[s[4], s[5]], [s[5], s[6]]])
            det_Ar = np.linalg.det(Ar)
            dx1 = XP - X1
            dx2 = XN - X2
            quad = Ar[0, 0] * dx1**2 + 2.0 * Ar[0, 1] * dx1 * dx2 + Ar[1, 1] * dx2**2
            rho2d = (2.0 / np.pi) * np.sqrt(det_Ar) * np.exp(-2.0 * quad)

            ax = axes[row_idx, col_idx]
            im = ax.pcolormesh(grid, grid, rho2d, shading='auto', cmap='viridis', rasterized=True)
            style_square_ax(ax)
            ax.tick_params(which='both', color='white')
            if row_idx == 0:
                ax.set_title(rf'$t = {t_vac[idx]:.0f}$ fm/$c$')
            if col_idx == 0:
                ax.set_ylabel(f'{row_lbl}\n' + r'$x_n$ [fm]')
            if row_idx == 1:
                ax.set_xlabel(r'$x_p$ [fm]')

    fig.suptitle(r'Two-Nucleon Joint Density $|\psi(x_p, x_n, t)|^2$: Correlated Bound Oscillation vs. In-Medium Breakup', y=0.99)
    fig.tight_layout()
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig4_joint_density_2d.pdf', dpi=300)
    fig.savefig('/Users/olehsavchuk/Downloads/dynw/figs/fig4_joint_density_2d.png')
    plt.close(fig)

if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3_and_fig4()
    print("Generated all 4 figures successfully!")
