import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation')
from plot_style import apply_oleh_style, style_square_ax

EPS0_GEV = 0.938918 * 0.16  # m_N * n_0 = 0.15023 GeV/fm^3 (150.2 MeV/fm^3)
DATA_P = '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation/data'
OUT_PATHS = [
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/figures/central_density_and_clusters.png',
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/figures/central_density_and_clusters.pdf',
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation/figs/fig7_central_density_clusters.png',
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation/figs/fig7_central_density_clusters.pdf',
    '/Users/olehsavchuk/.gemini/antigravity/brain/ecbad0a2-1260-4a79-9a07-0e81eb271170/central_density_and_clusters.png',
]

def main():
    apply_oleh_style()
    ca = np.genfromtxt(os.path.join(DATA_P, 'deut_paper_caca.csv.obs.csv'), delimiter=',', names=True)
    au = np.genfromtxt(os.path.join(DATA_P, 'deut_paper_auau.csv.obs.csv'), delimiter=',', names=True)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 9.8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) Central density & energy density in 40Ca+40Ca (1.50 A GeV, b = 1.8 fm)
    t_ca = ca['t_fm']
    eps_rat_ca = ca['eps_c_gev'] / EPS0_GEV
    ex_rat_ca  = (ca['eps_ex_mev'] * 1e-3) / EPS0_GEV
    ax1.axvspan(6.0, 11.5, color='#fef3c7', alpha=0.50, label='Core compression')
    ax1.axvspan(12.5, 26.5, color='#d1fae5', alpha=0.42, label=r'Sub-saturation window ($\rho_B < 0.44\,n_0$)')
    ax1.axhline(0.44, color='0.45', lw=1.1, ls=':')
    ax1.plot(t_ca, eps_rat_ca, '-', color='#dc2626', lw=2.4,
             label=r'Energy density $\varepsilon_{\mathrm{cent}} / \varepsilon_0$')
    ax1.plot(t_ca, ca['rho_c_n0'], '--', color='#2563eb', lw=2.2,
             label=r'Baryon density $\rho_{B,\mathrm{cent}} / n_0$')
    ax1.plot(t_ca, 3.0 * np.maximum(0.0, ex_rat_ca), '-.', color='#d97706', lw=1.9,
             label=r'$3\times \varepsilon_{\mathrm{ex,cent}} / \varepsilon_0$')
    if 'sig_E_mev' in ca.dtype.names:
        ax1.plot(t_ca, ca['sig_E_mev'] / 20.0, ':', color='#059669', lw=2.1,
                 label=r'Off-shell width $\langle\sigma_E^{\mathrm{off}}(t)\rangle / (20\;\mathrm{MeV})$')
    ax1.set_xlim(0.0, 33.0)
    ax1.set_ylim(0.0, 3.30)
    ax1.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax1.set_ylabel(r'Normalized density / energy width')
    ax1.set_title(r'(a) $^{40}$Ca+$^{40}$Ca ($1.5\,A$ GeV): $\rho_B$, $\varepsilon$ & $\langle\sigma_E^{\mathrm{off}}\rangle$')
    ax1.legend(loc='upper right', fontsize=7.3)
    style_square_ax(ax1)

    # (b) Central density & energy density in 197Au+197Au (0.40 A GeV, b = 2.0 fm)
    t_au = au['t_fm']
    eps_rat_au = au['eps_c_gev'] / EPS0_GEV
    ex_rat_au  = (au['eps_ex_mev'] * 1e-3) / EPS0_GEV
    ax2.axvspan(17.0, 31.0, color='#fef3c7', alpha=0.50, label='Core compression')
    ax2.axvspan(32.0, 63.0, color='#d1fae5', alpha=0.42, label='Shell coalescence window')
    ax2.axhline(0.44, color='0.45', lw=1.1, ls=':')
    ax2.plot(t_au, eps_rat_au, '-', color='#dc2626', lw=2.4,
             label=r'Energy density $\varepsilon_{\mathrm{cent}} / \varepsilon_0$')
    ax2.plot(t_au, au['rho_c_n0'], '--', color='#2563eb', lw=2.2,
             label=r'Baryon density $\rho_{B,\mathrm{cent}} / n_0$')
    ax2.plot(t_au, 5.0 * np.maximum(0.0, ex_rat_au), '-.', color='#d97706', lw=1.9,
             label=r'$5\times \varepsilon_{\mathrm{ex,cent}} / \varepsilon_0$')
    if 'sig_E_mev' in au.dtype.names:
        ax2.plot(t_au, au['sig_E_mev'] / 20.0, ':', color='#059669', lw=2.1,
                 label=r'Off-shell width $\langle\sigma_E^{\mathrm{off}}(t)\rangle / (20\;\mathrm{MeV})$')
    ax2.set_xlim(0.0, 65.0)
    ax2.set_ylim(0.0, 3.65)
    ax2.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax2.set_ylabel(r'Normalized density / energy width')
    ax2.set_title(r'(b) $^{197}$Au+$^{197}$Au ($0.4\,A$ GeV): $\rho_B$, $\varepsilon$ & $\langle\sigma_E^{\mathrm{off}}\rangle$')
    ax2.legend(loc='upper right', fontsize=7.3)
    style_square_ax(ax2)

    # (c) Real-time cluster yields vs t in 40Ca+40Ca (1.50 A GeV) aligned below panel (a)
    ax3.axvspan(6.0, 11.5, color='#fef3c7', alpha=0.50)
    ax3.axvspan(12.5, 26.5, color='#d1fae5', alpha=0.42)
    ax3.plot(t_ca, ca['Delta'], '--', color='#d97706', lw=2.0, label=r'$\langle\Delta(1232)\rangle$')
    ax3.plot(t_ca, ca['pi'], '-.', color='#e11d48', lw=1.9, label=r'Pions $\langle\pi\rangle$')
    ax3.plot(t_ca, ca['d'], '-', color='#059669', lw=2.5, label=r'Deuterons $\langle d\rangle$')
    ax3.plot(t_ca, 5.0 * (ca['t'] + ca['He3']), ':', color='#2563eb', lw=2.2, label=r'$5\times\langle t + {}^{3}\mathrm{He}\rangle$')
    ax3.plot(t_ca, 20.0 * (ca['He4'] + ca['Astar']), '-', color='#7c3aed', lw=1.9, label=r'$20\times\langle {}^{4}\mathrm{He} + A^*\rangle$')
    ax3.set_xlim(0.0, 33.0)
    ax3.set_ylim(0.0, 14.5)
    ax3.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax3.set_ylabel('Mean multiplicity per event')
    ax3.set_title(r'(c) $^{40}$Ca+$^{40}$Ca ($1.5\,A$ GeV): cluster yields vs. $t$')
    ax3.legend(loc='upper left', fontsize=7.7)
    style_square_ax(ax3)

    # (d) Real-time cluster yields vs t in 197Au+197Au (0.40 A GeV) aligned below panel (b)
    ax4.axvspan(17.0, 31.0, color='#fef3c7', alpha=0.50)
    ax4.axvspan(32.0, 63.0, color='#d1fae5', alpha=0.42)
    ax4.plot(t_au, np.maximum(au['Delta'], 1e-2), '--', color='#d97706', lw=2.0, label=r'$\langle\Delta(1232)\rangle$')
    ax4.plot(t_au, np.maximum(au['d'], 1e-2), '-', color='#059669', lw=2.4, label=r'Deuterons $\langle d\rangle$')
    ax4.plot(t_au, np.maximum(au['t'], 1e-2), '-', color='#2563eb', lw=2.2, label=r'Tritons $\langle t\rangle$')
    ax4.plot(t_au, np.maximum(au['He3'], 1e-2), '-.', color='#7c3aed', lw=2.1, label=r'$\langle {}^{3}\mathrm{He}\rangle$')
    ax4.plot(t_au, np.maximum(au['He4'], 1e-2), '-', color='#dc2626', lw=2.3, label=r'$\langle {}^{4}\mathrm{He}\rangle$')
    ax4.plot(t_au, np.maximum(au['Astar'], 1e-2), ':', color='#0d9488', lw=2.1, label=r'Excited $\langle A^*\rangle$')
    ax4.set_yscale('log')
    ax4.set_xlim(0.0, 65.0)
    ax4.set_ylim(0.04, 320.0)
    ax4.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax4.set_ylabel('Mean multiplicity per event')
    ax4.set_title(r'(d) $^{197}$Au+$^{197}$Au ($0.4\,A$ GeV): cluster yields vs. $t$')
    ax4.legend(loc='upper left', fontsize=7.5, ncol=2)
    style_square_ax(ax4)

    fig.tight_layout()
    for p in OUT_PATHS:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, bbox_inches='tight', dpi=200)
    plt.close(fig)
    print('Saved central_density_and_clusters figure successfully.')

if __name__ == '__main__':
    main()
