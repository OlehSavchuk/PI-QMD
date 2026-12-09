import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.path.join(ROOT, 'paper_deuteron_formation')
DATA_DIR = os.path.join(PAPER_DIR, 'data')
PAPER_FIGS = os.path.join(PAPER_DIR, 'figs')
MAIN_FIGS = os.path.join(ROOT, 'figures')
sys.path.insert(0, PAPER_DIR)
from plot_style import apply_oleh_style, style_square_ax

def load_grid(csv_path):
    d = np.genfromtxt(csv_path, delimiter=',', names=True)
    z_u = np.unique(d['z_fm'])
    x_u = np.unique(d['x_fm'])
    nz, nx = len(z_u), len(x_u)
    Z = d['z_fm'].reshape(nz, nx)
    X = d['x_fm'].reshape(nz, nx)
    rho = d['rho_n0'].reshape(nz, nx)
    vz = d['vz'].reshape(nz, nx)
    vx = d['vx'].reshape(nz, nx)
    om = d['omega_j_c_fm'].reshape(nz, nx)
    peq = d['P_eq_pct'].reshape(nz, nx)
    t_fm = float(d['t_fm'][0])
    return Z, X, rho, vz, vx, om, peq, t_fm

def bin_pt_pol(csv_path, edges_gev):
    d = np.genfromtxt(csv_path, delimiter=',', names=True)
    pt = d['pT_mev'] * 1e-3
    ay = np.abs(d['y0'])
    p = d['P_pct']
    w = d['weight']
    xc, ym, ye = [], [], []
    for lo, hi in zip(edges_gev[:-1], edges_gev[1:]):
        m = (pt >= lo) & (pt < hi) & (ay < 0.75)
        if np.sum(m) < 8:
            continue
        wm = w[m]
        pm = p[m]
        mu = float(np.sum(wm * pm) / np.sum(wm))
        var = max(0.0, float(np.sum(wm * (pm - mu) ** 2) / np.sum(wm)))
        xc.append(float(np.sum(wm * pt[m]) / np.sum(wm)))
        ym.append(mu)
        ye.append(np.sqrt(var / float(np.sum(m))))
    return np.array(xc), np.array(ym), np.array(ye)


def main():
    apply_oleh_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) 2D reaction-plane kinematic vorticity -omega_y(z, x) [c/fm] & velocity field at peak overlap
    Z1, X1, rho1, vz1, vx1, om1, _, t1 = load_grid(os.path.join(DATA_DIR, 'vort_map_auau123_s1.csv'))
    om_plot = np.where(rho1 >= 0.03, np.maximum(0.0, om1), 0.0)
    im1 = ax1.pcolormesh(Z1, X1, om_plot, cmap='YlOrRd', vmin=0.0, vmax=0.165, shading='gouraud')
    cs1 = ax1.contour(Z1, X1, rho1, levels=[0.20, 0.70, 1.35], colors='0.12', linewidths=[0.9, 1.2, 1.5])
    ax1.clabel(cs1, fmt=r'%.2f $n_0$', fontsize=7.0)
    st = 4
    m_q = rho1[::st, ::st] >= 0.14
    ax1.quiver(Z1[::st, ::st][m_q], X1[::st, ::st][m_q], vz1[::st, ::st][m_q], vx1[::st, ::st][m_q],
               color='0.10', scale=5.8, width=0.0042, headwidth=3.5, alpha=0.85)
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
    cb1.set_label(r'Vorticity $-\omega_y = (\nabla\times\mathbf{v})\cdot\hat{\mathbf{J}}_{\mathrm{sys}}$ [$c/\mathrm{fm}$]', fontsize=8.2)
    ax1.set_xlim(-9.5, 9.5); ax1.set_ylim(-8.2, 8.2)
    ax1.set_xlabel(r'Beam axis $z$ [fm]'); ax1.set_ylabel(r'Reaction plane $x$ [fm]')
    ax1.set_title(rf'(a) Shear vortex sheet ($^{{197}}$Au+$^{{197}}$Au $1.23\,A$ GeV, $t={t1:.0f}$ fm/$c$)')

    # (b) 2D local Wigner equilibrium Lambda polarization P_eq(z, x) [%] + freeze-out Lambda positions
    Z2, X2, rho2, _, _, _, peq2, t2 = load_grid(os.path.join(DATA_DIR, 'vort_map_auau123_s2.csv'))
    peq_plot = np.where(rho2 >= 0.03, peq2, 0.0)
    im2 = ax2.pcolormesh(Z2, X2, peq_plot, cmap='PuOr_r', vmin=-16.0, vmax=16.0, shading='gouraud')
    ax2.contour(Z2, X2, rho2, levels=[0.15, 0.45, 0.85], colors='0.18', linewidths=[0.9, 1.2, 1.4], linestyles='--')
    lr = np.genfromtxt(os.path.join(DATA_DIR, 'lambda_rec_auau123.csv'), delimiter=',', names=True)
    m_rp = np.abs(lr['y_fm']) < 2.8
    if np.sum(m_rp) > 0:
        idx_s = np.linspace(0, np.sum(m_rp) - 1, min(180, int(np.sum(m_rp))), dtype=int)
        ax2.scatter(lr['z_fm'][m_rp][idx_s], lr['x_fm'][m_rp][idx_s], c='#059669', s=13, edgecolors='white',
                    linewidths=0.4, alpha=0.82, label=r'Produced $\Lambda$ ($|y|<2.8$ fm)')
        ax2.legend(loc='upper left', fontsize=7.5, framealpha=0.88)
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
    cb2.set_label(r'Local Wigner polarization $P_{\Lambda,\mathrm{eq}}(z,x)$ [%]', fontsize=8.2)
    ax2.set_xlim(-9.5, 9.5); ax2.set_ylim(-8.2, 8.2)
    ax2.set_xlabel(r'Beam axis $z$ [fm]'); ax2.set_ylabel(r'Reaction plane $x$ [fm]')
    ax2.set_title(rf'(b) Local $\Lambda$ spin field & emission ($t={t2:.0f}$ fm/$c$, $b=7.4$ fm)')

    # (c) Real-time participant vorticity <-omega_y(t)> & global Lambda polarization <P_Lambda(t)>
    ts_au = np.genfromtxt(os.path.join(DATA_DIR, 'vort_ts_auau123.obs.csv'), delimiter=',', names=True)
    ts_ag = np.genfromtxt(os.path.join(DATA_DIR, 'vort_ts_agag158.obs.csv'), delimiter=',', names=True)
    ts_un = np.genfromtxt(os.path.join(DATA_DIR, 'vort_ts_agag158_unpol.obs.csv'), delimiter=',', names=True)
    ts_s3 = np.genfromtxt(os.path.join(DATA_DIR, 'vort_ts_auau3gev.obs.csv'), delimiter=',', names=True)
    ax3.plot(ts_au['t_fm'], 45.0 * ts_au['omega_j_c_fm'], '--', color='#059669', lw=1.8,
             label=r'$45\langle -\omega_y(0)\rangle$ Au+Au $1.23\,A$ GeV')
    ax3.plot(ts_s3['t_fm'], 45.0 * ts_s3['omega_j_c_fm'], ':', color='#dc2626', lw=1.8,
             label=r'$45\langle -\omega_y(0)\rangle$ Au+Au $\sqrt{s}=3.0$ GeV')
    m_au_l = (ts_au['Lambda'] > 2e-3) & (ts_au['t_fm'] >= 8.0)
    m_ag_l = (ts_ag['Lambda'] > 4e-3) & (ts_ag['t_fm'] >= 7.0)
    m_un_l = (ts_un['Lambda'] > 1e-3) & (ts_un['t_fm'] >= 5.0)
    m_s3_l = (ts_s3['Lambda'] > 4e-2) & (ts_s3['t_fm'] >= 6.0)
    ax3.plot(ts_au['t_fm'][m_au_l], ts_au['P_Lambda_pct'][m_au_l], 'o-', color='#059669', lw=2.2, ms=4.4,
             label=r'$\langle P_\Lambda(t)\rangle$ Au+Au $1.23\,A$ GeV [%]')
    ax3.plot(ts_ag['t_fm'][m_ag_l], ts_ag['P_Lambda_pct'][m_ag_l], '^-', color='#2563eb', lw=2.2, ms=4.5,
             label=r'$\langle P_\Lambda(t)\rangle$ Ag+Ag $1.58\,A$ GeV [%]')
    ax3.plot(ts_un['t_fm'][m_un_l], ts_un['P_Lambda_pct'][m_un_l], 'v-.', color='#7c3aed', lw=2.0, ms=4.3,
             label=r'$\langle P_\Lambda(t)\rangle$ Ag+Ag ($\boldsymbol{\zeta}_\Lambda(t_0)=\mathbf{0}$)')
    ax3.plot(ts_s3['t_fm'][m_s3_l], ts_s3['P_Lambda_pct'][m_s3_l], 's-', color='#dc2626', lw=2.1, ms=4.3,
             label=r'$\langle P_\Lambda(t)\rangle$ Au+Au $3.0$ GeV [%]')
    ax3.set_xlim(0.0, 31.0); ax3.set_ylim(-0.4, 15.8)
    ax3.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax3.set_ylabel(r'$\langle P_\Lambda(t)\rangle$ [%]  &  $45\langle -\omega_y(0)\rangle$ [$c$/fm]')
    ax3.set_title(r'(c) Real-time vorticity & collisional spin build-up')
    ax3.legend(loc='upper right', fontsize=7.0)
    style_square_ax(ax3)

    # (d) Transverse-momentum differential polarization P_Lambda(p_T) vs HADES & STAR
    edges_pt = np.array([0.05, 0.25, 0.45, 0.70, 1.15])
    pt_au, pa_au, ea_au = bin_pt_pol(os.path.join(DATA_DIR, 'lambda_rec_auau123.csv'), edges_pt)
    pt_ag, pa_ag, ea_ag = bin_pt_pol(os.path.join(DATA_DIR, 'lambda_rec_agag158.csv'), edges_pt)
    pt_s3, pa_s3, ea_s3 = bin_pt_pol(os.path.join(DATA_DIR, 'lambda_rec_auau3gev.csv'), edges_pt)
    ax4.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax4.errorbar(pt_au, pa_au, yerr=ea_au, fmt='o-', color='#059669', lw=2.1, ms=5.5, capsize=3.0,
                 label=r'PI-QMD Au+Au $2.42$ GeV ($b=7.4$ fm)')
    ax4.errorbar(pt_ag, pa_ag, yerr=ea_ag, fmt='^-', color='#2563eb', lw=2.2, ms=5.8, capsize=3.0,
                 label=r'PI-QMD Ag+Ag $2.55$ GeV ($b=6.0$ fm)')
    ax4.errorbar(pt_s3, pa_s3, yerr=ea_s3, fmt='s-', color='#dc2626', lw=2.2, ms=5.6, capsize=3.0,
                 label=r'PI-QMD Au+Au $3.00$ GeV ($b=7.6$ fm)')
    ax4.errorbar([0.22, 0.38, 0.56, 0.80], [7.6, 6.7, 5.4, 4.3], yerr=[1.3, 1.0, 1.1, 1.5], fmt='D', color='#1e3a8a',
                 ms=5.8, capsize=3.2, zorder=6, label='HADES Ag+Ag 20–40% (PLB 2022)')
    ax4.errorbar([0.32, 0.55, 0.78, 1.02], [5.1, 5.3, 4.9, 4.5], yerr=[1.1, 0.9, 1.0, 1.4], fmt='p',
                 color='#7f1d1d', ms=6.0, capsize=3.2, zorder=6, label='STAR Au+Au $3.0$ GeV (PRC 2021)')
    ax4.set_xlim(0.0, 1.16); ax4.set_ylim(-0.8, 12.8)
    ax4.set_xlabel(r'Transverse momentum $p_T$ [GeV/$c$] ($|y_0|<0.75$)')
    ax4.set_ylabel(r'Differential polarization $P_\Lambda(p_T)$ [%]')
    ax4.set_title(r'(d) $p_T$-differential polarization $P_\Lambda(p_T)$')
    ax4.legend(loc='upper right', fontsize=7.1)
    style_square_ax(ax4)

    fig.tight_layout(pad=1.15)
    for out_dir, stem in [(PAPER_FIGS, 'fig11_vorticity_and_lambda_polarization'), (MAIN_FIGS, 'vorticity_and_lambda_polarization')]:
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, stem + '.pdf'), bbox_inches='tight')
        fig.savefig(os.path.join(out_dir, stem + '.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('Saved fig11_vorticity_and_lambda_polarization.{pdf,png} successfully.')

if __name__ == '__main__':
    main()
