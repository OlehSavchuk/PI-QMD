import os
import sys
import tempfile
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from PIL import Image

def apply_oleh_style():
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
        'legend.fontsize': 8.8,
    })

def style_sq(ax):
    ax.grid(False)
    ax.set_box_aspect(1)
    ax.tick_params(which='both', direction='in', top=True, bottom=True, left=True, right=True)
    ax.minorticks_on()

def cov2d_to_ellipse(szz, sxz, sxx):
    """Eigen-decomposition of 2x2 covariance [[szz, sxz],[sxz, sxx]] -> (width_z, height_x, angle_deg)."""
    tr = szz + sxx
    det = max(1e-8, szz * sxx - sxz * sxz)
    disc = np.sqrt(max(0.0, 0.25 * tr * tr - det))
    lam1 = max(0.04, 0.5 * tr + disc)
    lam2 = max(0.04, 0.5 * tr - disc)
    ang = np.degrees(0.5 * np.arctan2(2.0 * sxz, szz - sxx))
    # Clamp visual 1-sigma ellipse radius at 1.45 fm so escaping free packets stay crisp
    w = min(2.9, 2.0 * np.sqrt(lam1))
    h = min(2.9, 2.0 * np.sqrt(lam2))
    return w, h, ang

def species_style(sp_code):
    # 1=p, 2=n, 3..6=Delta, 7..9=pi, 10=d
    if sp_code == 1:
        return '#1d4ed8', 0.34, 1.1, 3   # Proton: royal blue
    if sp_code == 2:
        return '#0f766e', 0.30, 1.0, 2   # Neutron: deep teal
    if 3 <= sp_code <= 6:
        return '#f59e0b', 0.58, 1.5, 5   # Delta(1232): glowing amber
    if 7 <= sp_code <= 9:
        return '#e11d48', 0.65, 1.4, 6   # Pion: bright crimson
    if sp_code == 10:
        return '#10b981', 0.68, 1.8, 7   # Deuteron: bold emerald
    return '0.5', 0.2, 0.8, 1

def compute_density_grid(sub, zg, xg):
    rho = np.zeros_like(zg)
    bary = sub[(sub['species'] <= 6) | (sub['species'] == 10)]
    for row in bary:
        B = 2.0 if row['species'] == 10 else 1.0
        sz2 = min(1.8, max(0.18, row['szz']))
        sx2 = min(1.8, max(0.18, row['sxx']))
        sy2 = 0.5 * (sz2 + sx2)
        dz = zg - row['z']
        dx = xg - row['x']
        arg = 0.5 * (dz * dz / sz2 + dx * dx / sx2 + (row['y'] ** 2) / sy2)
        norm = B / (((2.0 * np.pi) ** 1.5) * np.sqrt(sz2 * sx2 * sy2))
        rho += norm * np.exp(-np.minimum(arg, 30.0))
    return rho / 0.16  # Normalized to saturation density n0 = 0.16 fm^-3

def main():
    traj_csv = sys.argv[1] if len(sys.argv) > 1 else '/tmp/ca_ca_traj.csv'
    out_gif  = sys.argv[2] if len(sys.argv) > 2 else 'figures/anim_caca_collision.gif'
    obs_csv  = traj_csv + '.obs.csv'

    traj = np.genfromtxt(traj_csv, delimiter=',', names=True)
    obs  = np.genfromtxt(obs_csv,  delimiter=',', names=True)
    frames = np.unique(obs['frame']).astype(int)

    apply_oleh_style()
    z_lin = np.linspace(-11.5, 11.5, 110)
    x_lin = np.linspace(-11.5, 11.5, 110)
    ZG, XG = np.meshgrid(z_lin, x_lin)

    tmp_dir = tempfile.mkdtemp(prefix='piqmd_hi_', dir='/tmp')
    pil_frames = []

    for idx_f, fno in enumerate(frames):
        sub = traj[traj['frame'] == fno]
        o_row = obs[obs['frame'] == fno][0]
        t_cur = o_row['t_fm']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.5), dpi=125)

        rho_n0 = compute_density_grid(sub, ZG, XG)
        ax1.pcolormesh(ZG, XG, np.clip(rho_n0, 0.0, 2.4), cmap='YlOrBr',
                       vmin=0.0, vmax=2.4, shading='auto', alpha=0.52, zorder=0)

        for row in sub:
            if abs(row['y']) > 3.8:
                continue
            sp = int(row['species'])
            col, alp, lw, zord = species_style(sp)
            if 7 <= sp <= 9:
                ax1.plot(row['z'], row['x'], 'o', color=col, ms=4.8, alpha=0.88, zorder=zord)
            else:
                w, h, ang = cov2d_to_ellipse(row['szz'], row['sxz'], row['sxx'])
                el = Ellipse((row['z'], row['x']), width=w, height=h, angle=ang,
                             facecolor=col, alpha=alp, edgecolor=col, lw=lw, zorder=zord)
                ax1.add_patch(el)

        # Clean legend proxies
        for lbl, col in [('Proton $p$', '#1d4ed8'), ('Neutron $n$', '#0f766e'),
                         (r'$\Delta(1232)$', '#f59e0b'), (r'Pion $\pi$', '#e11d48'),
                         ('Deuteron $d$', '#10b981')]:
            ax1.plot([], [], 'o', color=col, ms=5.5, label=lbl)
        ax1.set_xlim(-11.5, 11.5)
        ax1.set_ylim(-11.5, 11.5)
        ax1.set_xlabel(r'Beam axis $z$ [fm]')
        ax1.set_ylabel(r'Reaction plane $x$ [fm]')
        ax1.set_title(rf'(a) $^{{40}}$Ca+$^{{40}}$Ca wave packets ($t = {t_cur:4.1f}$ fm/$c$)')
        ax1.legend(loc='upper right', ncol=2, columnspacing=0.8, handletextpad=0.3, fontsize=8.0)
        style_sq(ax1)

        # Panel (b): Live synchronized multiplicities
        mask_t = obs['frame'] <= fno
        t_hist = obs['t_fm'][mask_t]
        ax2.plot(obs['t_fm'], obs['N'], color='#1d4ed8', lw=1.0, alpha=0.22)
        ax2.plot(obs['t_fm'], 3.0 * obs['Delta'], color='#f59e0b', lw=1.0, alpha=0.22)
        ax2.plot(obs['t_fm'], 3.0 * obs['pi'], color='#e11d48', lw=1.0, alpha=0.22)
        ax2.plot(obs['t_fm'], 10.0 * obs['d'], color='#10b981', lw=1.0, alpha=0.22)

        ax2.plot(t_hist, obs['N'][mask_t], color='#1d4ed8', lw=2.1, label=r'Nucleons $\langle N\rangle$')
        ax2.plot(t_hist, 3.0 * obs['Delta'][mask_t], color='#f59e0b', lw=2.1, label=r'$3\times\langle\Delta(1232)\rangle$')
        ax2.plot(t_hist, 3.0 * obs['pi'][mask_t], color='#e11d48', lw=2.1, label=r'$3\times\langle\pi\rangle$')
        ax2.plot(t_hist, 10.0 * obs['d'][mask_t], color='#10b981', lw=2.2, label=r'$10\times\langle d\rangle$ ($2\leftrightarrow 1$)')
        ax2.axvline(t_cur, color='0.45', lw=1.0, ls='--')

        ax2.set_xlim(0.0, float(obs['t_fm'][-1]))
        ax2.set_ylim(0.0, 92.0)
        ax2.set_xlabel(r'Collision time $t$ [fm/$c$]')
        ax2.set_ylabel('Hadron / cluster yield')
        ax2.set_title(r'(b) Coupled $N$-$\Delta$-$\pi$ & $2\leftrightarrow 1$ deuteron yields')
        ax2.legend(loc='upper right', fontsize=8.3)
        style_sq(ax2)

        fig.tight_layout()
        fpath = os.path.join(tmp_dir, f'frame_{idx_f:04d}.png')
        fig.savefig(fpath)
        plt.close(fig)
        pil_frames.append(Image.open(fpath).convert('P', palette=Image.ADAPTIVE, colors=192))

    os.makedirs(os.path.dirname(os.path.abspath(out_gif)), exist_ok=True)
    durations = [75] * len(pil_frames)
    durations[-1] = 900  # Pause briefly on final freeze-out frame
    pil_frames[0].save(out_gif, save_all=True, append_images=pil_frames[1:],
                       duration=durations, loop=0, optimize=True)

    out_mp4 = os.path.splitext(out_gif)[0] + '.mp4'
    subprocess.run([
        'ffmpeg', '-y', '-framerate', '14', '-i', os.path.join(tmp_dir, 'frame_%04d.png'),
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-crf', '20', out_mp4
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f'Saved {out_gif} and {out_mp4}')

if __name__ == '__main__':
    main()
