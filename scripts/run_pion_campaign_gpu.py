import os
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, 'build_cuda', 'pi-qmd')
if not os.path.exists(BIN):
    BIN = os.path.join(ROOT, 'build', 'pi-qmd')
DATA_DIR = os.path.join(ROOT, 'paper_deuteron_formation', 'data')

def run_scan(out_csv, A, Z, b_imp, apart, energies, events, fixed_sp=False, seed_base=91000):
    rows = ['elab,events,apart,mpi,mpi_err,mpi_apart,mpi_apart_err,pim,pim_err,pi0,pi0_err,pip,pip_err,pim_pip,pim_pip_err']
    tmp_y = os.path.join('/tmp', f'piqmd_y_{A}_{int(fixed_sp)}.csv')
    for idx, e in enumerate(energies):
        dt = 0.25 if e <= 1.00 else 0.20
        tmax = 65.0 if e <= 0.60 else 55.0
        steps = int(round(tmax / dt))
        cmd = [BIN, '--events', str(events), '--A1', str(A), '--Z1', str(Z), '--A2', str(A), '--Z2', str(Z),
               '--elab', f'{e:.2f}', '--b', f'{b_imp:.2f}', '--dt', f'{dt:.2f}', '--steps', str(steps),
               '--no-strangeness', '--seed', str(seed_base + idx * 137), '--event-yields-csv', tmp_y]
        if fixed_sp:
            cmd.append('--fixed-widths')
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if idx == 0:
            for ln in res.stdout.splitlines():
                if 'Backend:' in ln:
                    print(ln.strip(), flush=True)
        d = np.genfromtxt(tmp_y, delimiter=',', names=True)
        pim, pi0, pip = d['pim'], d['pi0'], d['pip']
        mpi = pim + pi0 + pip
        n = float(len(mpi))
        m_pi, e_pi = float(np.mean(mpi)), float(np.std(mpi, ddof=1) / np.sqrt(n))
        m_m, e_m = float(np.mean(pim)), float(np.std(pim, ddof=1) / np.sqrt(n))
        m_0, e_0 = float(np.mean(pi0)), float(np.std(pi0, ddof=1) / np.sqrt(n))
        m_p, e_p = float(np.mean(pip)), float(np.std(pip, ddof=1) / np.sqrt(n))
        rat = m_m / max(m_p, 1e-9)
        rat_e = rat * np.sqrt((e_m / max(m_m, 1e-9)) ** 2 + (e_p / max(m_p, 1e-9)) ** 2)
        rows.append(','.join(f'{v:.18e}' for v in [
            e, n, apart, m_pi, e_pi, m_pi / apart, e_pi / apart, m_m, e_m, m_0, e_0, m_p, e_p, rat, rat_e]))
        print(f'[A={A} fix={int(fixed_sp)}] E={e:.2f}: <M_pi>/A_part={m_pi/apart:.4f}+-{e_pi/apart:.4f}, pi-/pi+={rat:.3f}+-{rat_e:.3f}', flush=True)
    with open(os.path.join(DATA_DIR, out_csv), 'w') as f:
        f.write('\n'.join(rows) + '\n')

def main():
    import sys
    ca_e = [0.25, 0.40, 0.60, 0.80, 1.00, 1.20, 1.50, 1.93]
    if '--resume' not in sys.argv or not os.path.exists(os.path.join(DATA_DIR, 'pion_scan_caca.csv')):
        run_scan('pion_scan_caca.csv', 40, 20, 0.80, 72.0, ca_e, 256, False, 91000)
    run_scan('pion_scan_caca_fixedsp.csv', 40, 20, 0.80, 72.0, [0.25, 0.40, 0.60, 1.00, 1.50, 1.93], 256, True, 92000)
    run_scan('pion_scan_auau.csv', 197, 79, 2.00, 362.0, [0.40, 0.60, 0.80, 1.00, 1.23, 1.50], 128, False, 93000)
    run_scan('pion_scan_auau_fixedsp.csv', 197, 79, 2.00, 362.0, [1.23], 128, True, 94000)
    flow_cmd = [BIN, '--events', '768', '--A1', '197', '--Z1', '79', '--A2', '197', '--Z2', '79',
                '--elab', '1.20', '--b', '5.50', '--dt', '0.20', '--steps', '250', '--no-strangeness', '--seed', '95000',
                '--pion-flow-csv', os.path.join(DATA_DIR, 'auau1200_pion_flow.csv'),
                '--cluster-flow-csv', os.path.join(DATA_DIR, 'auau1200_semicent_flow.csv'),
                '--cluster-flow-fopi-csv', os.path.join(DATA_DIR, 'auau1200_semicent_flow_fopi.csv'),
                '--event-yields-csv', os.path.join(DATA_DIR, 'auau1200_semicent_yields.csv')]
    print('Running 768-event 1.20 A GeV Au+Au flow + pion shadowing ensemble...', flush=True)
    subprocess.run(flow_cmd, check=True, stdout=subprocess.DEVNULL)
    print('All pure-GPU pion & 1.20 A GeV flow runs complete!', flush=True)

if __name__ == '__main__':
    main()
