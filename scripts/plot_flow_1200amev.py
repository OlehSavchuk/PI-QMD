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

def sym_odd(y0, v, e, n):
    nr, vr, er = n[::-1], -v[::-1], e[::-1]
    nt = n + nr
    vs = np.where(nt > 0, (n * v + nr * vr) / np.maximum(nt, 1), 0.0)
    es = np.where(nt > 0, np.sqrt((n * e) ** 2 + (nr * er) ** 2) / np.maximum(nt, 1), 1.0)
    return vs, es, nt

def sym_even(y0, v, e, n):
    nr, vr, er = n[::-1], v[::-1], e[::-1]
    nt = n + nr
    vs = np.where(nt > 0, (n * v + nr * vr) / np.maximum(nt, 1), 0.0)
    es = np.where(nt > 0, np.sqrt((n * e) ** 2 + (nr * er) ** 2) / np.maximum(nt, 1), 1.0)
    return vs, es, nt

def get_slopes_and_v20(tbl):
    y0 = tbl['y0']
    sl, se, v20, e20 = [], [], [], []
    for sp in ('p', 'd', 'A3', 'He4'):
        v1s, e1s, nt = sym_odd(y0, tbl[f'v1_{sp}'], tbl[f'e1_{sp}'], tbl[f'n_{sp}'])
        v2s, e2s, _  = sym_even(y0, tbl[f'v2_{sp}'], tbl[f'e2_{sp}'], tbl[f'n_{sp}'])
        mk = (np.abs(y0) < 0.55) & (nt > 0)
        w = 1.0 / np.maximum(e1s[mk], 0.005) ** 2
        sl.append(np.sum(w * y0[mk] * v1s[mk]) / np.sum(w * (y0[mk] ** 2)))
        se.append(1.0 / np.sqrt(np.sum(w * (y0[mk] ** 2))))
        v20.append(-v2s[4])
        e20.append(e2s[4])
    return np.array(sl), np.array(se), np.array(v20), np.array(e20)

def main():
    apply_oleh_style()
    f12 = np.genfromtxt(os.path.join(DATA_DIR, 'auau1200_semicent_flow_fopi.csv'), delimiter=',', names=True)
    f12_fx = np.genfromtxt(os.path.join(DATA_DIR, 'auau1200_fixedsp_flow_fopi.csv'), delimiter=',', names=True)
    f04 = np.genfromtxt(os.path.join(DATA_DIR, 'auau400_semicent_flow_fopi.csv'), delimiter=',', names=True)
    y0 = f12['y0']
    m_all = np.abs(y0) < 1.15

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 9.2))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) Mass-ordered directed flow v1(y0) at 1.20 A GeV
    ax1.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax1.axvline(0.0, color='0.65', lw=0.9, ls=':')
    specs = [('p', r'Protons $p$ ($A=1$)', 'o--', '#2563eb'),
             ('d', r'Deuterons $d$ ($A=2$)', 's-', '#059669'),
             ('A3', r'$t + {}^{3}\mathrm{He}$ ($A=3$)', '^-.', '#7c3aed'),
             ('He4', r'$^{4}\mathrm{He}$ ($A=4$)', 'D-', '#dc2626')]
    for sp, lbl, fmt, col in specs:
        vs, es, nt = sym_odd(y0, f12[f'v1_{sp}'], f12[f'e1_{sp}'], f12[f'n_{sp}'])
        mk = m_all & (nt > 0)
        ax1.errorbar(y0[mk], vs[mk], yerr=es[mk], fmt=fmt, color=col, lw=2.1, ms=5.3, capsize=2.8, label=lbl)
    ax1.set_xlim(-1.18, 1.18); ax1.set_ylim(-0.92, 0.92)
    ax1.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax1.set_ylabel(r'Directed flow $v_1(y_0)$ ($u_{t0}\geq 0.40$)')
    ax1.set_title(r'(a) Mass-ordered $v_1(y_0)$ ($1.20\,A$ GeV, 640 GPU ev)')
    ax1.legend(loc='upper left', fontsize=8.0)
    style_square_ax(ax1)

    # (b) Directed-flow slope dv1/dy0 scaling across 0.40 vs 1.20 A GeV & fixed vs dynamic widths
    A_arr = np.array([1, 2, 3, 4])
    sl12, se12, v20_12, e20_12 = get_slopes_and_v20(f12)
    sl12f, se12f, v20_12f, e20_12f = get_slopes_and_v20(f12_fx)
    sl04, se04, v20_04, e20_04 = get_slopes_and_v20(f04)
    ax2.errorbar(A_arr, sl12, yerr=se12, fmt='o-', color='#dc2626', lw=2.3, ms=6.2, capsize=3.2,
                 label=r'$1.20\,A$ GeV Dynamic widths (640 ev)')
    ax2.errorbar(A_arr, sl12f, yerr=se12f, fmt='s--', color='#d97706', lw=1.9, ms=5.5, capsize=3.0,
                 label=r'$1.20\,A$ GeV Fixed spatial widths (256 ev)')
    ax2.errorbar(A_arr, sl04, yerr=se04, fmt='^-.', color='#059669', lw=2.1, ms=5.8, capsize=3.0,
                 label=r'$0.40\,A$ GeV Dynamic widths (1024 ev)')
    ax2.set_xticks(A_arr)
    ax2.set_xticklabels([r'$p\;(A=1)$', r'$d\;(A=2)$', r'$t/{}^{3}\mathrm{He}\;(A=3)$', r'$^{4}\mathrm{He}\;(A=4)$'])
    ax2.set_xlim(0.65, 4.35); ax2.set_ylim(0.45, 1.78)
    ax2.set_xlabel(r'Cluster mass number $A$')
    ax2.set_ylabel(r'Midrapidity slope $dv_1 / dy_0$ ($|y_0|<0.55$)')
    ax2.set_title(r'(b) Energy & dynamic-width scaling of $dv_1/dy_0$')
    ax2.legend(loc='upper left', fontsize=7.8)
    style_square_ax(ax2)

    # (c) Elliptic squeeze-out parabola v2(y0) at 1.20 A GeV across p, d, A=3 + fixed-width d
    ax3.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax3.axvline(0.0, color='0.65', lw=0.9, ls=':')
    for sp, lbl, fmt, col in specs[:3]:
        v2s, e2s, nt = sym_even(y0, f12[f'v2_{sp}'], f12[f'e2_{sp}'], f12[f'n_{sp}'])
        mk = m_all & (nt > 10)
        ax3.errorbar(y0[mk], v2s[mk], yerr=e2s[mk], fmt=fmt, color=col, lw=2.1, ms=5.3, capsize=2.8, label=lbl)
    v2d_fx, e2d_fx, ntd_fx = sym_even(y0, f12_fx['v2_d'], f12_fx['e2_d'], f12_fx['n_d'])
    ax3.errorbar(y0[m_all], v2d_fx[m_all], yerr=e2d_fx[m_all], fmt='x:', color='#d97706', lw=1.9, ms=6.0, capsize=2.6,
                 label=r'$d$ Fixed spatial widths ($1.20\,A$ GeV)')
    ax3.set_xlim(-1.18, 1.18); ax3.set_ylim(-0.33, 0.48)
    ax3.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax3.set_ylabel(r'Elliptic flow $v_2(y_0)$ ($u_{t0}\geq 0.40$)')
    ax3.set_title(r'(c) Out-of-plane squeeze-out $v_2(y_0)$ ($1.20\,A$ GeV)')
    ax3.legend(loc='upper center', fontsize=7.6)
    style_square_ax(ax3)

    # (d) Midrapidity squeeze-out magnitude -v2(|y0|=0.16) across mass A (0.40 vs 1.20 A GeV & fixed widths)
    ax4.errorbar(A_arr, v20_12, yerr=e20_12, fmt='o-', color='#dc2626', lw=2.3, ms=6.2, capsize=3.2,
                 label=r'$1.20\,A$ GeV Dynamic widths (640 ev)')
    ax4.errorbar(A_arr, v20_12f, yerr=e20_12f, fmt='s--', color='#d97706', lw=1.9, ms=5.5, capsize=3.0,
                 label=r'$1.20\,A$ GeV Fixed spatial widths (256 ev)')
    ax4.errorbar(A_arr, v20_04, yerr=e20_04, fmt='^-.', color='#059669', lw=2.1, ms=5.8, capsize=3.0,
                 label=r'$0.40\,A$ GeV Dynamic widths (1024 ev)')
    ax4.set_xticks(A_arr)
    ax4.set_xticklabels([r'$p\;(A=1)$', r'$d\;(A=2)$', r'$t/{}^{3}\mathrm{He}\;(A=3)$', r'$^{4}\mathrm{He}\;(A=4)$'])
    ax4.set_xlim(0.65, 4.35); ax4.set_ylim(-0.04, 0.56)
    ax4.set_xlabel(r'Cluster mass number $A$')
    ax4.set_ylabel(r'Midrapidity squeeze-out $-v_2(|y_0|<0.31)$')
    ax4.set_title(r'(d) Squeeze-out mass ordering & width softening')
    ax4.legend(loc='upper left', fontsize=7.8)
    style_square_ax(ax4)

    fig.tight_layout(pad=1.15)
    for out_dir, stem in [(PAPER_FIGS, 'fig9_flow_1200amev'), (MAIN_FIGS, 'flow_1200amev')]:
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, stem + '.pdf'), bbox_inches='tight')
        fig.savefig(os.path.join(out_dir, stem + '.png'), dpi=220, bbox_inches='tight')
    plt.close(fig)
    print('Saved fig9_flow_1200amev.{pdf,png} successfully.')

if __name__ == '__main__':
    main()
