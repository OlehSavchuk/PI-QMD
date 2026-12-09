import math
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, 'build_cuda', 'pi-qmd')
if not os.path.exists(BIN):
    BIN = os.path.join(ROOT, 'build', 'pi-qmd')
DATA_DIR = os.path.join(ROOT, 'paper_deuteron_formation', 'data')

def sqrts_nn(elab):
    m = 0.938918
    return math.sqrt(2.0 * m * m + 2.0 * m * (m + elab))

def run_cmd(args, tmp_traj=None):
    res = subprocess.run([BIN] + [str(a) for a in args], check=True, capture_output=True, text=True)
    if 'Backend: CUDA GPU' not in res.stdout:
        raise RuntimeError('CUDA GPU device not accessible in current environment')
    if tmp_traj and os.path.exists(tmp_traj):
        os.remove(tmp_traj)
    return res.stdout

def main():
    chk = subprocess.run([BIN, '--events', '1', '--A1', '16', '--Z1', '8', '--A2', '16', '--Z2', '8', '--steps', '1'],
                         check=True, capture_output=True, text=True)
    if 'Backend: CUDA GPU' not in chk.stdout:
        raise RuntimeError('CUDA GPU device not accessible in current environment')
    pol_cfgs = [
        ('AuAu',    197, 79, 1.23, 7.4, 124, 180, 128, 'auau123',  52, 88),
        ('AgAg',    108, 47, 1.58, 6.0, 108,  90, 160, 'agag158',  44, 76),
        ('AuAu',    197, 79, 2.00, 7.5, 114,  35, 128, None,       -1, -1),
        ('AuAu',    197, 79, 2.91, 7.6, 108,  22, 160, 'auau3gev', 42, 72),
        ('AuAu',    197, 79, 4.00, 7.6, 100,  16, 128, None,       -1, -1),
        ('AuAu',    197, 79, 6.00, 7.6,  92,  12, 128, None,       -1, -1),
        ('AuAu_b2', 197, 79, 2.91, 2.0, 112,  14, 128, None,       -1, -1),
        ('AuAu_b5', 197, 79, 2.91, 5.0, 110,  16, 128, None,       -1, -1),
        ('AuAu_b9', 197, 79, 2.91, 9.5, 104,  28, 128, None,       -1, -1),
    ]
    pol_rows = ['system,elab,sqrts,b_fm,Lambda,P_pct,P_err_pct']
    for idx, (sn, A, Z, el, bf, st, ms, ev, tag, s1, s2) in enumerate(pol_cfgs):
        args = ['--events', ev, '--A1', A, '--Z1', Z, '--A2', A, '--Z2', Z,
                '--elab', el, '--b', bf, '--dt', 0.25, '--steps', st,
                '--strange-oversample', ms, '--seed', 81000 + idx * 173]
        t_tmp = None
        if tag:
            t_tmp = os.path.join(DATA_DIR, f'vort_ts_{tag}')
            args += ['--dump-traj', t_tmp, '--dump-every', 4,
                     '--vorticity-map-prefix', os.path.join(DATA_DIR, f'vort_map_{tag}'),
                     '--vorticity-step1', s1, '--vorticity-step2', s2,
                     '--lambda-csv', os.path.join(DATA_DIR, f'lambda_rec_{tag}.csv')]
        out = run_cmd(args, t_tmp)
        mL = float(re.search(r'<Lambda>=([\d.eE+-]+)', out).group(1))
        mP = re.search(r'P_Lambda=([+-]?[\d.]+)\+/-([\d.]+)%', out)
        p_val, p_err = float(mP.group(1)), float(mP.group(2))
        pol_rows.append(f'{sn},{el},{sqrts_nn(el):.3f},{bf},{mL:.5f},{p_val:.3f},{p_err:.3f}')
        print(f'[Pol] {sn} E={el} (sqrt_s={sqrts_nn(el):.3f} GeV, b={bf}): <L>={mL:.4f}, P_L={p_val:.2f}+-{p_err:.2f}%', flush=True)
    with open(os.path.join(DATA_DIR, 'lambda_polarization_scan.csv'), 'w') as f:
        f.write('\n'.join(pol_rows) + '\n')

    t_unp = os.path.join(DATA_DIR, 'vort_ts_agag158_unpol')
    out_u = run_cmd(['--events', 160, '--A1', 108, '--Z1', 47, '--A2', 108, '--Z2', 47,
                     '--elab', 1.58, '--b', 6.0, '--dt', 0.25, '--steps', 108,
                     '--strange-oversample', 90, '--unpol-lambda-birth', '--seed', 89999,
                     '--dump-traj', t_unp, '--dump-every', 4], t_unp)
    mPu = re.search(r'P_Lambda=([+-]?[\d.]+)\+/-([\d.]+)%', out_u)
    print(f'[Unpol Birth Ag+Ag 1.58] P_L={mPu.group(1)}+-{mPu.group(2)}%', flush=True)

    hyp_rows = ['elab,sqrts,p,d,t,He3,He4,Lambda,K0S,H3L,H4L,He4L,S3']
    for idx, (el, st, ms) in enumerate([(1.23, 136, 220), (1.58, 128, 55), (2.00, 120, 28), (2.91, 112, 20), (4.00, 104, 14)]):
        out_h = run_cmd(['--events', 128, '--A1', 197, '--Z1', 79, '--A2', 197, '--Z2', 79,
                         '--elab', el, '--b', 3.3, '--dt', 0.25, '--steps', st,
                         '--strange-oversample', ms, '--seed', 85000 + idx * 191])
        mp = re.search(r'<p>=([\d.]+)\s+<n>=([\d.]+)\s+<d>=([\d.]+)\s+<t>=([\d.]+)\s+<3He>=([\d.]+)\s+<4He>=([\d.]+)', out_h)
        ms_m = re.search(r'<Lambda>=([\d.eE+-]+)\s+<K0S>=([\d.eE+-]+)\s+<3LH>=([\d.eE+-]+)\s+<4LH>=([\d.eE+-]+)\s+<4LHe>=([\d.eE+-]+)', out_h)
        p, _, d, t_y, he3, he4 = [float(x) for x in mp.groups()]
        lam, k0s, h3l, h4l, he4l = [float(x) for x in ms_m.groups()]
        s3 = (h3l / max(he3, 1e-9)) / max(lam / max(p, 1e-9), 1e-9)
        hyp_rows.append(f'{el},{sqrts_nn(el):.3f},{p:.3f},{d:.3f},{t_y:.3f},{he3:.3f},{he4:.3f},{lam:.5f},{k0s:.5f},{h3l:.5f},{h4l:.5f},{he4l:.5f},{s3:.3f}')
        print(f'[Hyp 0-10%] E={el}: <L>={lam:.4f}, <K0S>={k0s:.4f}, <3LH>={h3l:.5f}, <4LH>={h4l:.5f}', flush=True)
    with open(os.path.join(DATA_DIR, 'hypernuclei_auau_scan.csv'), 'w') as f:
        f.write('\n'.join(hyp_rows) + '\n')
    print('All vorticity, polarization, and hypernuclei runs complete!', flush=True)

if __name__ == '__main__':
    main()
