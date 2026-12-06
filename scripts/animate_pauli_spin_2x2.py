import os
import sys
import tempfile
import subprocess
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from PIL import Image

HBARC = 197.327
M_N   = 938.918 / HBARC

def apply_style():
    plt.rcParams.update({
        'font.size': 11.0,
        'axes.labelsize': 12.0,
        'axes.titlesize': 11.2,
        'axes.linewidth': 1.1,
        'axes.grid': False,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'xtick.bottom': True,
        'ytick.left': True, 'ytick.right': True,
        'xtick.minor.visible': True, 'ytick.minor.visible': True,
        'xtick.major.size': 5.0, 'ytick.major.size': 5.0,
        'xtick.minor.size': 2.8, 'ytick.minor.size': 2.8,
        'legend.frameon': False,
        'legend.fontsize': 8.6,
    })

def style_sq(ax):
    ax.grid(False)
    ax.set_box_aspect(1)
    ax.tick_params(which='both', direction='in', top=True, bottom=True, left=True, right=True)
    ax.minorticks_on()

def solve_pair(eta_pauli):
    """Integrate relativistic dynamic-width 2->2 collision in (z, x) with Pauli+Fock & spin."""
    A0 = 0.34
    P0 = 105.0 / HBARC
    b0 = 0.50
    Vs0, mus = -145.0 / HBARC, 0.30
    Vw0, muw = +210.0 / HBARC, 0.72

    def H_pair(R, P, Ar_diag):
        E = np.sqrt(np.dot(P, P) + M_N * M_N)
        v = P / E
        dP = 2.0 * P
        Az, Ax = Ar_diag[0], Ar_diag[1]
        D = Az * R[0]**2 + Ax * R[1]**2 + (dP[0]**2) / (4.0 * Az) + (dP[1]**2) / (4.0 * Ax)
        T_p = 0.0
        if eta_pauli > 0.0 and D < 50.0:
            w = eta_pauli * np.exp(-D)
            T_p = (A0 / E) * (D * w / max(1.0 - w, 1e-6))
        fac_s = (M_N / E) ** 2
        fac_w = 1.0 + np.dot(v, v)
        ps = np.sqrt((Az / (Az + mus)) * (Ax / (Ax + mus)))
        pw = np.sqrt((Az / (Az + muw)) * (Ax / (Ax + muw)))
        V_dir = (fac_s * Vs0 * ps * np.exp(-(Az * mus / (Az + mus)) * R[0]**2 - (Ax * mus / (Ax + mus)) * R[1]**2)
               + fac_w * Vw0 * pw * np.exp(-(Az * muw / (Az + muw)) * R[0]**2 - (Ax * muw / (Ax + muw)) * R[1]**2))
        V_ex = 0.0
        if eta_pauli > 0.0:
            V_ex = -eta_pauli * fac_s * Vs0 * ps * np.exp(-Az * R[0]**2 - Ax * R[1]**2 - dP[0]**2 / (4.0 * (Az + mus)) - dP[1]**2 / (4.0 * (Ax + mus)))
        return 2.0 * E + T_p + V_dir + V_ex

    def rhs(t, y):
        # y = [Rz, Rx, Pz, Px, Ar_z, Ar_x, Ai_z, Ai_x]
        R, P, Ar, Ai = y[0:2], y[2:4], np.maximum(y[4:6], 0.08), y[6:8]
        eps = 1e-5
        dHdR = np.array([(H_pair(R + [eps, 0], P, Ar) - H_pair(R - [eps, 0], P, Ar)) / (2 * eps),
                         (H_pair(R + [0, eps], P, Ar) - H_pair(R - [0, eps], P, Ar)) / (2 * eps)])
        dHdP = np.array([(H_pair(R, P + [eps, 0], Ar) - H_pair(R, P - [eps, 0], Ar)) / (2 * eps),
                         (H_pair(R, P + [0, eps], Ar) - H_pair(R, P - [0, eps], Ar)) / (2 * eps)])
        E = np.sqrt(np.dot(P, P) + M_N**2)
        vz = P[0] / E
        Minv = np.array([(1.0 - vz * vz) / E, 1.0 / E])
        # Restoring curvature confining free over-spreading smoothly during encounter
        K_eff = 2.0 * (A0 * A0) * Minv * np.exp(-0.08 * np.dot(R, R))
        dAr = 4.0 * Ar * Minv * Ai
        dAi = 2.0 * (Ai * Ai - Ar * Ar) * Minv + K_eff
        return [dHdP[0], dHdP[1], -dHdR[0], -dHdR[1], dAr[0], dAr[1], dAi[0], dAi[1]]

    E0 = np.sqrt(P0**2 + M_N**2)
    g0 = E0 / M_N
    y0 = [-4.2, b0, P0, 0.0, (g0**2) * A0, A0, 0.0, 0.0]
    t_eval = np.linspace(0.0, 42.0, 62)
    return solve_ivp(rhs, [0.0, 42.0], y0, t_eval=t_eval, rtol=1e-6, atol=1e-7)

def main():
    out_gif = sys.argv[1] if len(sys.argv) > 1 else 'figures/anim_pauli_2x2_packets.gif'
    sol_pn = solve_pair(0.0)
    sol_pp = solve_pair(1.0)
    t_arr = sol_pp.t
    A0 = 0.34

    def phase_D(sol):
        Rz, Rx, Pz, Px = sol.y[0], sol.y[1], sol.y[2], sol.y[3]
        return A0 * (Rz**2 + Rx**2) + ((2.0 * Pz)**2 + (2.0 * Px)**2) / (4.0 * A0)

    D_pn, D_pp = phase_D(sol_pn), phase_D(sol_pp)

    apply_style()
    zg = np.linspace(-4.2, 4.2, 110)
    xg = np.linspace(-4.2, 4.2, 110)
    ZG, XG = np.meshgrid(zg, xg)
    tmp_dir = tempfile.mkdtemp(prefix='piqmd_2x2_', dir='/tmp')
    pil_frames = []

    for k in range(len(t_arr)):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.5), dpi=125)

        z1_pp, x1_pp = 0.5 * sol_pp.y[0, k], 0.5 * sol_pp.y[1, k]
        z2_pp, x2_pp = -z1_pp, -x1_pp
        Az, Ax = max(0.08, sol_pp.y[4, k]), max(0.08, sol_pp.y[5, k])
        sig_z, sig_x = 1.0 / np.sqrt(4.0 * Az), 1.0 / np.sqrt(4.0 * Ax)

        rho = (np.exp(-2.0 * Az * (ZG - z1_pp)**2 - 2.0 * Ax * (XG - x1_pp)**2)
             + np.exp(-2.0 * Az * (ZG - z2_pp)**2 - 2.0 * Ax * (XG - x2_pp)**2))
        ax1.pcolormesh(ZG, XG, rho, cmap='Reds', vmin=0.0, vmax=1.25, shading='auto', alpha=0.45, zorder=0)

        # Full dashed reference trajectory of distinguishable p+n vs live p_up + p_up
        ax1.plot(0.5 * sol_pn.y[0, :k+1], 0.5 * sol_pn.y[1, :k+1], '--', color='tab:blue', lw=1.9, label=r'Distinguishable $p+n$')
        ax1.plot(-0.5 * sol_pn.y[0, :k+1], -0.5 * sol_pn.y[1, :k+1], '--', color='tab:blue', lw=1.9)
        ax1.plot(0.5 * sol_pn.y[0, k], 0.5 * sol_pn.y[1, k], 'o', color='tab:blue', ms=5.5)
        ax1.plot(-0.5 * sol_pn.y[0, k], -0.5 * sol_pn.y[1, k], 'o', color='tab:blue', ms=5.5)

        ax1.plot(0.5 * sol_pp.y[0, :k+1], 0.5 * sol_pp.y[1, :k+1], '-', color='#dc2626', lw=2.2, label=r'Identical $p\uparrow + p\uparrow$ (Pauli+Fock)')
        ax1.plot(-0.5 * sol_pp.y[0, :k+1], -0.5 * sol_pp.y[1, :k+1], '-', color='#dc2626', lw=2.2)

        for (zc, xc) in [(z1_pp, x1_pp), (z2_pp, x2_pp)]:
            el = Ellipse((zc, xc), width=2.0 * sig_z, height=2.0 * sig_x,
                         facecolor='none', edgecolor='#dc2626', lw=1.8, zorder=5)
            ax1.add_patch(el)
            ax1.plot(zc, xc, 'o', color='#991b1b', ms=5.0, zorder=6)

        ax1.set_xlim(-4.2, 4.2)
        ax1.set_ylim(-4.2, 4.2)
        ax1.set_xlabel(r'Beam coordinate $z$ [fm]')
        ax1.set_ylabel(r'Transverse coordinate $x$ [fm]')
        ax1.set_title(rf'(a) $2\to 2$ wave packets ($t = {t_arr[k]:4.1f}$ fm/$c$)')
        ax1.legend(loc='upper right', fontsize=8.3)
        style_sq(ax1)

        # Panel (b): Phase-space distance D_12(t) showing Pauli exclusion barrier
        ax2.axhspan(0.0, 0.75, color='#fee2e2', alpha=0.55, label='Pauli forbidden core ($D_{12} \\lesssim 1$)')
        ax2.plot(t_arr, D_pn, '--', color='tab:blue', lw=1.0, alpha=0.25)
        ax2.plot(t_arr, D_pp, '-', color='#dc2626', lw=1.0, alpha=0.25)

        ax2.plot(t_arr[:k+1], D_pn[:k+1], '--', color='tab:blue', lw=2.0, label=r'$D_{12}(t)$: distinguishable $p+n$')
        ax2.plot(t_arr[:k+1], D_pp[:k+1], '-', color='#dc2626', lw=2.2, label=r'$D_{12}(t)$: identical $p\uparrow + p\uparrow$')
        ax2.axvline(t_arr[k], color='0.45', lw=1.0, ls='--')

        ax2.set_xlim(0.0, float(t_arr[-1]))
        ax2.set_ylim(0.0, 4.8)
        ax2.set_xlabel(r'Collision time $t$ [fm/$c$]')
        ax2.set_ylabel(r'Phase-space distance $D_{12}(t)$')
        ax2.set_title(r'(b) Pauli-Fock phase-space exclusion')
        ax2.legend(loc='upper right', fontsize=8.2)
        style_sq(ax2)

        fig.tight_layout()
        fpath = os.path.join(tmp_dir, f'frame_{k:04d}.png')
        fig.savefig(fpath)
        plt.close(fig)
        pil_frames.append(Image.open(fpath).convert('P', palette=Image.ADAPTIVE, colors=192))

    os.makedirs(os.path.dirname(os.path.abspath(out_gif)), exist_ok=True)
    durations = [70] * len(pil_frames)
    durations[-1] = 850
    pil_frames[0].save(out_gif, save_all=True, append_images=pil_frames[1:],
                       duration=durations, loop=0, optimize=True)

    out_mp4 = os.path.splitext(out_gif)[0] + '.mp4'
    subprocess.run([
        'ffmpeg', '-y', '-framerate', '15', '-i', os.path.join(tmp_dir, 'frame_%04d.png'),
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '20', out_mp4
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f'Saved {out_gif} and {out_mp4}')

if __name__ == '__main__':
    main()
