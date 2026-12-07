# PI-QMD High-Statistics & Referee-Sensitivity Handoff Package

This archive contains the complete C++17 / CUDA `PI-QMD` transport engine, unit tests, and turnkey high-statistics runner (`scripts/run_high_stats_handoff.py`) addressing all referee requests:
1. **Smooth real-time central density & cluster evolution (Fig. 2 / Fig. 7)**: `400` events of central `Ca+Ca` ($1.50\,A~\mathrm{GeV}$), `300` events of central `Au+Au` ($0.40\,A~\mathrm{GeV}$), plus a `128`-event extended $t \in [0, 120]~\mathrm{fm}/c$ late-time expansion & baryon-conservation check.
2. **Exact FOPI $u_{t0} \ge 0.40$ directed & elliptic flow across all $A=1\text{--}4$ (Fig. 5)**: `400` events of semi-central `Au+Au` ($0.40\,A~\mathrm{GeV}$, $b=5.5~\mathrm{fm}$), outputting both `p_T/A >= 70 MeV/c` (`auau400_semicent_flow_pt70.csv`) and FOPI's exact `u_t0 >= 0.40` cut (`auau400_semicent_flow_ut040.csv`).
3. **FOPI excitation scan (`400` events/point) & $\pm 20\%$ sensitivity bands (Fig. 4)**: Independent $\pm 20\%$ variations of `gamma0` (`0.20, 0.25, 0.30 fm^-1`), `omega_c0` (`22.4, 28.0, 33.6 MeV`), and `alpha_pauli` (`0.68, 0.85, 1.02`) with event-by-event yield CSVs for statistical error bars.
4. **High-statistics HADES & STAR strangeness, hypernuclei, and $\Lambda$ polarization (Fig. 8)**: `128–160` events per point (with weighted strangeness oversampling `M_s`), plus `--unpol-lambda-birth` control runs comparing $\bm{\zeta}_\Lambda(t_0) = \bm{0}$ against $\bm{\zeta}_{\mathrm{eq}}(t_0)$.

## How to Run on the Remote Machine (CUDA GPU or Multi-Core CPU)

Requirements: `cmake >= 3.18`, a C++17 compiler (`g++` or `clang++`), `python3`, and optionally CUDA Toolkit (`nvcc`) if an NVIDIA GPU is present (`run_high_stats_handoff.py` auto-detects `nvcc` and enables `-DPIQMD_ENABLE_CUDA=ON` automatically).

```bash
tar -xzf PI-QMD_high_stats_handoff.tar.gz
cd PI-QMD
python3 -u scripts/run_high_stats_handoff.py 2>&1 | tee handoff_master.log
```

## Returning the Results via Google Drive

When the script finishes, it creates a single self-contained results archive:
```
PI-QMD/PI-QMD_high_stats_results.tar.gz
```
Upload `PI-QMD_high_stats_results.tar.gz` back into this same Google Drive folder, then tell Antigravity on your primary machine to pull it from Google Drive and regenerate all paper figures and `main.pdf`.
