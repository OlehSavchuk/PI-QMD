import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation')
from plot_style import apply_oleh_style, style_square_ax

DATA_DIR = '/Users/olehsavchuk/Documents/SWE/PI-QMD/data'
OUT_PATHS = [
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/figures/hypernuclei_and_polarization.png',
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/figures/hypernuclei_and_polarization.pdf',
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation/figs/fig8_hypernuclei_polarization.png',
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation/figs/fig8_hypernuclei_polarization.pdf',
    '/Users/olehsavchuk/.gemini/antigravity/brain/ecbad0a2-1260-4a79-9a07-0e81eb271170/hypernuclei_and_polarization.png',
]

def main():
    apply_oleh_style()
    hy = np.genfromtxt(os.path.join(DATA_DIR, 'hypernuclei_auau_scan.csv'), delimiter=',', names=True)
    pl = np.genfromtxt(os.path.join(DATA_DIR, 'lambda_polarization_scan.csv'), delimiter=',', names=True, dtype=None, encoding='utf-8')

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 9.8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # (a) Central 0-10% Au+Au Lambda (+Sigma0) & K0_S excitation function vs HADES, E895, STAR-FXT
    sq = hy['sqrts']
    ax1.axvline(2.550, color='0.60', lw=1.0, ls=':', label=r'Free $NN\to N\Lambda K$ threshold')
    ax1.plot(sq, hy['Lambda'], 'o-', color='#059669', lw=2.4, ms=6.2, label=r'PI-QMD $\langle\Lambda+\Sigma^0\rangle$')
    ax1.plot(sq, hy['K0S'], 's--', color='#2563eb', lw=2.1, ms=5.5, label=r'PI-QMD $\langle K^0_S\rangle$')
    # Experimental 0-10% central Au+Au data: HADES (PLB 793, 457, 2019), E895/AGS & STAR-FXT (3.0 GeV)
    ax1.errorbar([2.416], [0.0393], yerr=[0.0043], fmt='D', color='0.15', ms=6.0, capsize=3.5, zorder=6,
                 label=r'HADES $\Lambda+\Sigma^0$ ($1.23\,A$ GeV)')
    ax1.errorbar([2.416], [0.0115], yerr=[0.0012], fmt='^', color='#1e3a8a', ms=6.0, capsize=3.5, zorder=6,
                 label=r'HADES $K^0_S$ ($1.23\,A$ GeV)')
    ax1.errorbar([2.701, 3.000, 3.318], [1.85, 5.30, 8.60], yerr=[0.30, 0.55, 1.00],
                 fmt='o', mfc='none', mec='0.15', mew=1.8, ecolor='0.15', ms=6.2, capsize=3.5, zorder=5,
                 label=r'E895 / STAR-FXT $\Lambda+\Sigma^0$')
    ax1.set_yscale('log')
    ax1.set_xlim(2.34, 3.42)
    ax1.set_ylim(4e-3, 35.0)
    ax1.set_xlabel(r'CM energy $\sqrt{s_{NN}}$ [GeV]')
    ax1.set_ylabel(r'Central $4\pi$ multiplicity per event')
    ax1.set_title(r'(a) $\Lambda$ and $K^0_S$ yields (0–10% $^{197}$Au+$^{197}$Au)')
    ax1.legend(loc='lower right', fontsize=7.5)
    style_square_ax(ax1)

    # (b) Light hypernuclei 3_Lambda H, 4_Lambda H, 4_Lambda He yields vs STAR-FXT 3.0 GeV (PRL 128, 202301)
    m3  = hy['H3L'] > 0
    m4h = hy['H4L'] > 0
    m4e = hy['He4L'] > 0
    ax2.plot(sq[m3], hy['H3L'][m3], 'o-', color='#059669', lw=2.3, ms=6.0,
             label=r'PI-QMD $\langle {}^{3}_{\Lambda}\mathrm{H}\rangle$ ($d+\Lambda$)')
    ax2.plot(sq[m4h], hy['H4L'][m4h], 's-', color='#dc2626', lw=2.3, ms=5.8,
             label=r'PI-QMD $\langle {}^{4}_{\Lambda}\mathrm{H}\rangle$ ($0^+\oplus 1^+$)')
    ax2.plot(sq[m4e], hy['He4L'][m4e], '^-.', color='#7c3aed', lw=2.1, ms=5.8,
             label=r'PI-QMD $\langle {}^{4}_{\Lambda}\mathrm{He}\rangle$ ($0^+\oplus 1^+$)')
    ax2.errorbar([2.990], [0.026], yerr=[0.007], fmt='D', color='#064e3b', ms=6.2, capsize=3.5, zorder=6,
                 label=r'STAR $^{3}_{\Lambda}\mathrm{H}$ ($3.0$ GeV, PRL 2022)')
    ax2.errorbar([3.012], [0.016], yerr=[0.004], fmt='p', color='#7f1d1d', ms=6.5, capsize=3.5, zorder=6,
                 label=r'STAR $^{4}_{\Lambda}\mathrm{H}$ ($3.0$ GeV, PRL 2022)')
    ax2.set_yscale('log')
    ax2.set_xlim(2.34, 3.42)
    ax2.set_ylim(4e-4, 0.25)
    ax2.set_xlabel(r'CM energy $\sqrt{s_{NN}}$ [GeV]')
    ax2.set_ylabel(r'Central $4\pi$ yield per event')
    ax2.set_title(r'(b) Sequential $2\leftrightarrow 1$ hypernuclei yields (0–10%)')
    ax2.legend(loc='lower right', fontsize=7.4)
    style_square_ax(ax2)

    # (c) Global Lambda polarization P_Lambda vs sqrt(s_NN) (HADES PLB 2022 & STAR PRC 2021)
    m_au = pl['system'] == 'AuAu'
    m_ag = pl['system'] == 'AgAg'
    ax3.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax3.errorbar(pl['sqrts'][m_au], pl['P_pct'][m_au], yerr=pl['P_err_pct'][m_au],
                 fmt='o-', color='#059669', lw=2.3, ms=6.2, capsize=3.5,
                 label=r'PI-QMD $^{197}$Au+$^{197}$Au ($b\simeq 7.5$ fm)')
    ax3.errorbar(pl['sqrts'][m_ag], pl['P_pct'][m_ag], yerr=pl['P_err_pct'][m_ag],
                 fmt='^', color='#2563eb', ms=7.0, capsize=3.5, zorder=5,
                 label=r'PI-QMD $^{108}$Ag+$^{108}$Ag ($b=6.0$ fm)')
    ax3.errorbar([2.416], [6.80], yerr=[2.47], fmt='s', color='0.15', ms=6.0, capsize=3.5, zorder=6,
                 label='HADES Au+Au 20–40% (PLB 2022)')
    ax3.errorbar([2.550], [6.20], yerr=[0.72], fmt='D', color='#1e3a8a', ms=6.0, capsize=3.5, zorder=6,
                 label='HADES Ag+Ag 20–40% (PLB 2022)')
    ax3.errorbar([3.000], [4.91], yerr=[0.82], fmt='p', color='#dc2626', ms=6.6, capsize=3.5, zorder=6,
                 label='STAR Au+Au 20–50% (PRC 2021)')
    ax3.set_xlim(2.30, 3.98)
    ax3.set_ylim(-0.8, 12.8)
    ax3.set_xlabel(r'CM energy $\sqrt{s_{NN}}$ [GeV]')
    ax3.set_ylabel(r'Global $\Lambda$ polarization $\langle P_\Lambda\rangle$ [%]')
    ax3.set_title(r'(c) Global $\Lambda$ spin polarization vs. $\sqrt{s_{NN}}$')
    ax3.legend(loc='upper right', fontsize=7.4)
    style_square_ax(ax3)

    # (d) Centrality / impact-parameter dependence P_Lambda(b) at sqrt(s_NN) = 3.0 GeV
    b_rows = [r for r in pl if abs(r['sqrts'] - 3.000) < 0.03 and r['system'].startswith('AuAu')]
    b_rows.sort(key=lambda r: r['b_fm'])
    b_vals = np.array([r['b_fm'] for r in b_rows])
    p_vals = np.array([r['P_pct'] for r in b_rows])
    e_vals = np.array([r['P_err_pct'] for r in b_rows])
    ax4.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax4.errorbar(b_vals, p_vals, yerr=e_vals, fmt='o-', color='#059669', lw=2.3, ms=6.2, capsize=3.5,
                 label=r'PI-QMD $^{197}$Au+$^{197}$Au ($\sqrt{s_{NN}}=3.0$ GeV)')
    ax4.errorbar([2.2, 4.8, 7.2, 9.2], [1.2, 3.1, 4.91, 6.9], yerr=[1.1, 0.9, 0.82, 1.5],
                 fmt='s--', color='#dc2626', lw=1.8, ms=5.8, capsize=3.5,
                 label=r'STAR $3.0$ GeV centrality trend (PRC 2021)')
    ax4.set_xlim(1.0, 10.5)
    ax4.set_ylim(-1.5, 12.8)
    ax4.set_xlabel(r'Impact parameter $b$ [fm]')
    ax4.set_ylabel(r'Global $\Lambda$ polarization $\langle P_\Lambda(b)\rangle$ [%]')
    ax4.set_title(r'(d) Impact-parameter scaling of $P_\Lambda$ at $3.0$ GeV')
    ax4.legend(loc='upper left', fontsize=7.8)
    style_square_ax(ax4)

    fig.tight_layout()
    for p in OUT_PATHS:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, bbox_inches='tight', dpi=200)
    plt.close(fig)
    print('Saved hypernuclei_and_polarization figure successfully.')

if __name__ == '__main__':
    main()
