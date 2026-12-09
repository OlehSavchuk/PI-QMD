import os
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_DIR = os.path.join(ROOT, 'paper_deuteron_formation')
DATA_DIR = os.path.join(PAPER_DIR, 'data')
PAPER_FIGS = os.path.join(PAPER_DIR, 'figs')
MAIN_FIGS = os.path.join(ROOT, 'figures')
sys.path.insert(0, PAPER_DIR)
from plot_style import apply_oleh_style, style_square_ax

def sym_odd(v, e, n):
    nr, vr, er = n[::-1], -v[::-1], e[::-1]
    nt = n + nr
    vs = np.where(nt > 0, (n * v + nr * vr) / np.maximum(nt, 1), 0.0)
    es = np.where(nt > 0, np.sqrt((n * e) ** 2 + (nr * er) ** 2) / np.maximum(nt, 1), 1.0)
    return vs, es, nt

def sym_even(v, e, n):
    nr, vr, er = n[::-1], v[::-1], e[::-1]
    nt = n + nr
    vs = np.where(nt > 0, (n * v + nr * vr) / np.maximum(nt, 1), 0.0)
    es = np.where(nt > 0, np.sqrt((n * e) ** 2 + (nr * er) ** 2) / np.maximum(nt, 1), 1.0)
    return vs, es, nt

def main():
    apply_oleh_style()
    ca = np.genfromtxt(os.path.join(DATA_DIR, 'pion_scan_caca.csv'), delimiter=',', names=True)
    ca_fx = np.genfromtxt(os.path.join(DATA_DIR, 'pion_scan_caca_fixedsp.csv'), delimiter=',', names=True)
    au = np.genfromtxt(os.path.join(DATA_DIR, 'pion_scan_auau.csv'), delimiter=',', names=True)
    au_fx_p = os.path.join(DATA_DIR, 'pion_scan_auau_fixedsp.csv')
    au_fx = np.atleast_1d(np.genfromtxt(au_fx_p, delimiter=',', names=True)) if os.path.exists(au_fx_p) else None
    pf = np.genfromtxt(os.path.join(DATA_DIR, 'auau1200_pion_flow.csv'), delimiter=',', names=True)
    cf = np.genfromtxt(os.path.join(DATA_DIR, 'auau1200_semicent_flow.csv'), delimiter=',', names=True)

    E_fopi = np.array([0.40, 0.60, 0.80, 1.00, 1.50, 1.93])
    pi_fopi = np.array([0.026, 0.056, 0.095, 0.140, 0.255, 0.345])
    pi_ferr = np.array([0.005, 0.008, 0.012, 0.016, 0.025, 0.032])

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 9.2))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) Reduced pion multiplicity <M_pi>/A_part excitation scan
    ax1.axvline(1.32, color='0.55', lw=1.0, ls=':', label=r'$NN\to\Delta\Delta / NN^*$ $2\pi$ regime')
    ax1.errorbar(E_fopi, pi_fopi, yerr=pi_ferr, fmt='s', color='0.15', ms=5.6, capsize=3, zorder=6,
                 label=r'FOPI $\langle M_\pi\rangle / A_{\mathrm{part}}$ (NPA 2007)')
    ax1.errorbar(ca['elab'], ca['mpi_apart'], yerr=ca['mpi_apart_err'], fmt='o-', color='#059669', lw=2.3, ms=5.6, capsize=2.8,
                 label=r'PI-QMD $^{40}$Ca+$^{40}$Ca (dynamic widths)')
    ax1.errorbar(au['elab'], au['mpi_apart'], yerr=au['mpi_apart_err'], fmt='D-', color='#dc2626', lw=2.1, ms=5.3, capsize=2.8,
                 label=r'PI-QMD $^{197}$Au+$^{197}$Au (dynamic widths)')
    ax1.errorbar(ca_fx['elab'], ca_fx['mpi_apart'], yerr=ca_fx['mpi_apart_err'], fmt='^--', color='#d97706', lw=1.9, ms=5.2, capsize=2.8,
                 label=r'PI-QMD $^{40}$Ca+$^{40}$Ca (fixed spatial)')
    if au_fx is not None:
        ax1.errorbar(au_fx['elab'], au_fx['mpi_apart'], yerr=au_fx['mpi_apart_err'], fmt='P', color='#b45309', ms=6.8, capsize=3, zorder=5,
                     label=r'PI-QMD $^{197}$Au+$^{197}$Au (fixed spatial)')
    ax1.set_xlim(0.15, 2.08); ax1.set_ylim(-0.01, 0.56)
    ax1.set_xlabel(r'Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]')
    ax1.set_ylabel(r'Reduced pion yield $\langle M_\pi\rangle / A_{\mathrm{part}}$')
    ax1.set_title(r'(a) Multi-resonance pion excitation function')
    ax1.legend(loc='upper left', fontsize=7.6)
    style_square_ax(ax1)

    # (b) Charged-pion isospin ratio pi- / pi+ in Au+Au (N/Z = 1.49) vs Ca+Ca (N = Z)
    ax2.axhline(1.948, color='#dc2626', lw=1.1, ls=':', label=r'Isobar $(5N^2+NZ)/(5Z^2+NZ) = 1.95$ (Au)')
    ax2.axhline(1.000, color='#2563eb', lw=1.1, ls=':', label=r'Symmetric $N = Z$ limit ($\pi^-/\pi^+ = 1.00$)')
    ax2.errorbar(au['elab'], au['pim_pip'], yerr=au['pim_pip_err'], fmt='D-', color='#dc2626', lw=2.3, ms=5.8, capsize=3.0,
                 label=r'PI-QMD $^{197}$Au+$^{197}$Au ($N/Z = 1.49$)')
    m_ca = ca['elab'] >= 0.38
    ax2.errorbar(ca['elab'][m_ca], ca['pim_pip'][m_ca], yerr=ca['pim_pip_err'][m_ca], fmt='o-', color='#2563eb', lw=2.1, ms=5.5, capsize=2.8,
                 label=r'PI-QMD $^{40}$Ca+$^{40}$Ca ($N/Z = 1.00$)')
    ax2.set_xlim(0.30, 2.05); ax2.set_ylim(0.55, 2.85)
    ax2.set_xlabel(r'Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]')
    ax2.set_ylabel(r'Charged-pion yield ratio $\langle\pi^-\rangle / \langle\pi^+\rangle$')
    ax2.set_title(r'(b) Isospin asymmetry $\pi^- / \pi^+$ (Au+Au vs. Ca+Ca)')
    ax2.legend(loc='upper right', fontsize=7.6)
    style_square_ax(ax2)

    # (c) Pion directed flow / spectator shadowing v1(y0) vs protons at 1.20 A GeV
    y0 = pf['y0']
    m_all = np.abs(y0) < 1.15
    ax3.axhline(0.0, color='0.65', lw=0.9, ls=':'); ax3.axvline(0.0, color='0.65', lw=0.9, ls=':')
    vp, ep, _ = sym_odd(cf['v1_p'], cf['e1_p'], cf['n_p'])
    v_pi, e_pi, _ = sym_odd(pf['v1_pi'], pf['e1_pi'], pf['n_pi'])
    v_pip, e_pip, _ = sym_odd(pf['v1_pip'], pf['e1_pip'], pf['n_pip'])
    v_pim, e_pim, _ = sym_odd(pf['v1_pim'], pf['e1_pim'], pf['n_pim'])
    ax3.errorbar(y0[m_all], 0.35 * vp[m_all], yerr=0.35 * ep[m_all], fmt='o--', color='0.35', lw=1.7, ms=4.8, capsize=2.5,
                 label=r'$0.35 \times v_1^p(y_0)$ (proton reference)')
    ax3.errorbar(y0[m_all], v_pip[m_all], yerr=e_pip[m_all], fmt='^-', color='#2563eb', lw=2.1, ms=5.4, capsize=2.8, label=r'$\pi^+$ ($p_T\geq 50$ MeV/$c$)')
    ax3.errorbar(y0[m_all], v_pim[m_all], yerr=e_pim[m_all], fmt='v-.', color='#dc2626', lw=2.1, ms=5.4, capsize=2.8, label=r'$\pi^-$ ($p_T\geq 50$ MeV/$c$)')
    ax3.errorbar(y0[m_all], v_pi[m_all], yerr=e_pi[m_all], fmt='s-', color='#059669', lw=2.2, ms=5.2, capsize=2.8, label=r'All $\pi^\pm$ ($1.20\,A$ GeV)')
    ax3.set_xlim(-1.18, 1.18); ax3.set_ylim(-0.24, 0.24)
    ax3.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax3.set_ylabel(r'Pion directed flow $v_1^\pi(y_0)$')
    ax3.set_title(r'(c) Pion directed flow & shadowing ($1.20\,A$ GeV)')
    ax3.legend(loc='upper left', fontsize=7.6)
    style_square_ax(ax3)

    # (d) Pion out-of-plane elliptic shadowing v2(y0) at 1.20 A GeV
    ax4.axhline(0.0, color='0.65', lw=0.9, ls=':'); ax4.axvline(0.0, color='0.65', lw=0.9, ls=':')
    v2_pi, e2_pi, _ = sym_even(pf['v2_pi'], pf['e2_pi'], pf['n_pi'])
    v2_pip, e2_pip, _ = sym_even(pf['v2_pip'], pf['e2_pip'], pf['n_pip'])
    v2_pim, e2_pim, _ = sym_even(pf['v2_pim'], pf['e2_pim'], pf['n_pim'])
    ax4.errorbar(y0[m_all], v2_pip[m_all], yerr=e2_pip[m_all], fmt='^--', color='#2563eb', lw=2.0, ms=5.3, capsize=2.8, label=r'$\pi^+$ ($p_T\geq 50$ MeV/$c$)')
    ax4.errorbar(y0[m_all], v2_pim[m_all], yerr=e2_pim[m_all], fmt='v-.', color='#dc2626', lw=2.0, ms=5.3, capsize=2.8, label=r'$\pi^-$ ($p_T\geq 50$ MeV/$c$)')
    ax4.errorbar(y0[m_all], v2_pi[m_all], yerr=e2_pi[m_all], fmt='s-', color='#059669', lw=2.3, ms=5.5, capsize=2.8, label=r'All $\pi^\pm$ ($1.20\,A$ GeV, 768 ev)')
    ax4.set_xlim(-1.18, 1.18); ax4.set_ylim(-0.19, 0.16)
    ax4.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax4.set_ylabel(r'Pion elliptic flow $v_2^\pi(y_0)$')
    ax4.set_title(r'(d) Pion elliptic shadowing $v_2^\pi(y_0)$ ($1.20\,A$ GeV)')
    ax4.legend(loc='upper center', fontsize=7.6)
    style_square_ax(ax4)

    fig.tight_layout(pad=1.15)
    for out_dir, stem in [(PAPER_FIGS, 'fig10_pion_production_and_flow'), (MAIN_FIGS, 'pion_production_and_flow')]:
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, stem + '.pdf'), bbox_inches='tight')
        fig.savefig(os.path.join(out_dir, stem + '.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('Saved fig10_pion_production_and_flow.{pdf,png} successfully.')

if __name__ == '__main__':
    main()
