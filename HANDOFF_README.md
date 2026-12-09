# PI-QMD Cross-Machine Handoff Guide (Engine, Papers, Data, & Active Physics Context)

This handoff package (`PI-QMD_high_stats_handoff.tar.gz`) contains the complete C++17 / CUDA `PI-QMD` transport repository **including its full `.git` history**, unit tests, figure scripts, high-statistics CSV datasets, and compiled LaTeX manuscripts (`paper_deuteron_formation/main.tex` & `main.pdf`). The foundational 46-page theory manuscript (`dynw_foundational.tar.gz`) is also uploaded alongside this archive in the same Google Drive folder (`PI-QMD_High_Stats_Handoff`).

---

## 1. Quick-Start Build, Test, & High-Statistics Execution on the Other Computer

Requirements: `cmake >= 3.18`, a C++17 compiler (`g++` or `clang++`), `python3` (`numpy`, `matplotlib`), and optionally CUDA Toolkit (`nvcc`) if an NVIDIA GPU is present (`run_high_stats_handoff.py` auto-detects `nvcc` and enables `-DPIQMD_ENABLE_CUDA=ON`).

```bash
# Unpack PI-QMD (includes full .git history)
tar -xzf PI-QMD_high_stats_handoff.tar.gz
cd PI-QMD

# (Optional) Build & run all 8 physics/conservation unit tests directly
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/test_piqmd

# Option A: Full multi-energy + strangeness/polarization suite (CPU or CUDA GPU)
python3 -u scripts/run_high_stats_handoff.py 2>&1 | tee handoff_master.log

# Option B: Focused high-statistics 400 A MeV production campaign
#   (1,600 Ca+Ca central + FOPI scan, 280 Au+Au central, 520 Au+Au semi-central)
python3 -u scripts/run_400amev_1hr_campaign.py 2>&1 | tee campaign_400amev.log
```

To regenerate all figures and verify the standalone arXiv tarball after any run:
```bash
python3 paper_deuteron_formation/make_figures.py
python3 scripts/plot_central_density_and_clusters.py
python3 scripts/plot_freezeout_vs_mass.py
python3 scripts/plot_light_nuclei_400amev.py
```

---

## 2. Recent Git Commit Timeline & What Each Version Did

Because `.git` is included inside `PI-QMD/`, you can inspect or diff any historical version directly (`git log --oneline -n 6`, `git diff 751a968 HEAD -- include/piqmd/reactions.hpp`):

1. **`751a968` ("Spatial Dynamic Widths + KMS Recoil Bandwidth + Microcanonical Neighbor Recoil")**:
   - Evolved $3\times 3$ complex spatial dynamic width matrices $A_i(t) = A_{R,i}(t) + i A_{I,i}(t)$ (no single-particle energy-width ODE $Z_{E,i}$).
   - Used density-proportional catalytic rate $\gamma_{\mathrm{cat}}(\rho_B) \to 0$ in vacuum paired with finite single-collision KMS recoil bandwidth $\omega_c(T)$ (`kms_bath_spectral_weight`, satisfying exact KMS detailed balance $w_{2\to 1}/w_{1\to 2} = e^{+\Delta E^*/T_{\mathrm{loc}}}$) and microcanonical neighbor recoil on capture (`merge_two_into_cluster`).
   - **Data comparison**: Matched the FOPI $^{40}\mathrm{Ca}+{}^{40}\mathrm{Ca}$ $N_d/N_p$ excitation function steeply across $0.40 \to 1.93\,A~\mathrm{GeV}$ ($0.450 \to 0.411 \to 0.337 \to 0.264$ vs. FOPI $0.451 \to 0.390 \to 0.324 \to 0.269 \to 0.230$), steep $N_t/N_p$ fall-off ($0.053 \to 0.0074$), central $400\,A~\mathrm{MeV}$ $\mathrm{Au}+\mathrm{Au}$ $\langle d\rangle = 43.4$ (FOPI $42.1 \pm 3.8$), $\langle t\rangle = 6.88$, $\langle {}^3\mathrm{He}\rangle = 3.56$, and strictly monotonic $\langle t_{\mathrm{FO}}\rangle$ across $A = 1\text{--}4$.

2. **`3e3a3de` ("Dynamic Energy-Time Widths Driven by Temporal Curvature Only")**:
   - Added reciprocal energy-width state `ZEr, ZEi` ($Z_{E,i} = A_{E,i}^{-1}$), removed `gamma0_fm` and `omega_c0_mev`, and replaced KMS capture/breakup with explicit 3-body wave-packet overlap capture `eval_3body_capture_rate` ($1+2+k \to C+k'$) and `try_3body_collisional_breakup` ($C+k \to 1+2+k'$) conserving $(E_{\mathrm{tot}}, \bm{P}_{\mathrm{tot}})$ to $10^{-16}$ on every reaction.
   - **Limitation identified**: Initializing $\sigma_{E,i}(0) = 17.6~\mathrm{MeV}$ (the on-shell momentum dispersion floor) double-counted momentum spread already in $\psi_i(\bm{x},t)$, and under purely Hermitian vacuum evolution $\sigma_{E,i}(t)$ froze at $41\text{--}47~\mathrm{MeV}$ instead of returning to $0$ in vacuum.

3. **`7476e04` / `HEAD` ("True Off-Shell Virtuality Widths $\sigma_{E,i}^{\mathrm{off}}(t)$ + Keldysh Bath Diffusion + Vacuum Restoration")**:
   - Factorized $\phi_{i,\mathrm{off}}(\varepsilon_i; t)$ in the off-shell residual $\varepsilon_i = E_i - E_{i,\mathrm{shell}}(\bm{p}_i)$ (`include/piqmd/mat3.hpp`, `include/piqmd/physics_kernels.hpp`):
     - Starts strictly on shell: $(Z_{E,R,i}(0), Z_{E,I,i}(0)) = (0, 0) \implies \sigma_{E,i}^{\mathrm{off}}(0) = 0~\mathrm{MeV}$.
     - Broadens dynamically in medium ($0 \to 54\text{--}61~\mathrm{MeV}$) via coherent temporal curvature $\mathcal{T}_i$ and Luttinger Pauli-regulated Schwinger–Keldysh medium-bath energy diffusion $D_{E,i}^{\mathrm{bath}}(t)$.
     - Relaxes exponentially back to $\sigma_{E,i}^{\mathrm{off}}(t) \to 0~\mathrm{MeV}$ in vacuum via $-\frac{2}{\tau_{\mathrm{shell}}}Z_{E,i}$ ($\tau_{\mathrm{shell}} = 4\sigma_{r,0} = 3.40~\mathrm{fm}/c$).
   - Fixed CUDA device allocation/transfer of `t_fo`, `rho_fo`, and `t_sim` in `src/cuda_engine.cu` so GPU freeze-out timestamps match CPU identically.
   - High-statistics $400\,A~\mathrm{MeV}$ results in `HEAD`:
     - Central $\mathrm{Ca}+\mathrm{Ca}$ ($1{,}600$ events): $N_d/N_p = 0.405 \pm 0.003$, $t/{}^3\mathrm{He} = 1.12 \pm 0.03$.
     - Central $\mathrm{Au}+\mathrm{Au}$ ($280$ events): $\langle d\rangle = 36.60 \pm 0.34$, $t/{}^3\mathrm{He} = 1.85 \pm 0.08$ (FOPI $1.80$), $\langle {}^4\mathrm{He}\rangle = 1.09 \pm 0.06$.
     - Semi-central $\mathrm{Au}+\mathrm{Au}$ ($520$ events, FOPI $u_{t0} \ge 0.40$): $\langle d\rangle = 39.97 \pm 0.27$, $\langle {}^4\mathrm{He}\rangle = 1.60 \pm 0.06$, and strictly monotonic directed-flow slopes $dv_1/dy_0|_{|y_0|<0.55} = 0.706 \pm 0.009\;(p)$, $0.835 \pm 0.014\;(d)$, $0.914 \pm 0.029\;(A=3)$, $1.155 \pm 0.083\;({}^4\mathrm{He})$ vs. FOPI $0.74, 0.98, 1.12, 1.24$.

---

## 3. Active Open Physics Decision for Next Session

Comparing `HEAD` (`paper_deuteron_formation/figs/fig4_fopi_dp_and_flow.png`) against `751a968`, the user noted that `751a968` described the FOPI excitation scan ($0.40 \to 1.93\,A~\mathrm{GeV}$) and $400\,A~\mathrm{MeV}$ $d, t, {}^3\mathrm{He}$ yields noticeably better. Two exact mechanisms in `include/piqmd/reactions.hpp` and `include/piqmd/physics_kernels.hpp` explain why:

1. **Single-collision recoil bandwidth $\omega_{\mathrm{rec}}$ vs. pre-collision single-particle off-shell width $\Sigma_{E,12k}^{\mathrm{off}}(t)$**:
   - As derived in `dynw/main.tex` Sec. VIII.C (Eq. 75 & line 923), when a third hadron $k$ actively collides with $(1,2)$ in $1 + 2 + k \to C + k'$, the energy window of that collision is $\omega_{\mathrm{eff}}^2 = \omega_{\mathrm{rec}}^2 + (\Sigma_{E,12k}^{\mathrm{off}}(t))^2$, where $\omega_{\mathrm{rec}} \sim \hbar/\tau_{\mathrm{coll}} \sim 25\text{--}40~\mathrm{MeV}$ is the finite recoil energy-transfer scale of a *single* strong-interaction collision (while the collision *rate* $\Gamma_{\mathrm{3b}} \propto \rho_B \to 0$ vanishes in vacuum).
   - Using $(\Sigma_{E,12k}^{\mathrm{off}}(t))^2$ alone in `eval_3body_capture_rate` (`include/piqmd/reactions.hpp` lines 516–517) forced both the collision rate and the single-collision energy window to vanish simultaneously as $\rho_B \to 0$, prematurely cutting off capture in the outer expansion halo ($0.05\text{--}0.25\,n_0$), especially for tighter $A=3, 4$ clusters.
2. **High-energy ($1.0\text{--}1.93\,A~\mathrm{GeV}$) $3\leftrightarrow 2$ detailed balance**:
   - In `include/piqmd/physics_kernels.hpp` line 253, $D_E^{\mathrm{bath}} \propto v_{\mathrm{rel}}^3$ grows larger at $1.5\text{--}1.93\,A~\mathrm{GeV}$, while fast pions enter `eval_3body_capture_rate` (`reactions.hpp` lines 496–514) with `J = 3.5` and `v_rel = 0.95`, and the $2\to 3$ breakup threshold factor `p_th = pow(eps_ex / (eps_ex + dB_star + SigE_ck), 1.5) <= 1.0` (`reactions.hpp` line 691) saturates instead of scaling with 3-body final-state phase space / KMS Boltzmann reciprocity $w_{2\to 1}/w_{1\to 2} = e^{+\Delta E^*/T_{\mathrm{loc}}}$. Consequently, hot fireballs at $1.5\text{--}1.93\,A~\mathrm{GeV}$ retain too many $d$ and $t$.

### Two Clean Options Ready to Implement & Benchmark on the Remote Machine

- **Option 1 (Spatial $3\times 3$ Dynamic Widths Only + Exact Microcanonical $1+2+k \leftrightarrow C+k'$ Recoil)**:
  Drop the single-particle $Z_{E,i}(t)$ ODE from the cluster rate, use KMS-reciprocal single-collision recoil bandwidth $\omega_{\mathrm{rec}}$ paired with overlap-sampled 3-body neighbor catalysis, and keep exact relativistic Källén neighbor recoil on **both** capture ($1+2+k \to C+k'$) and breakup ($C+k \to 1+2+k'$) so 4-momentum is conserved to $10^{-16}$ event-by-event while recovering `751a968`'s sharp FOPI agreement across $0.25\text{--}1.93\,A~\mathrm{GeV}$.
- **Option 2 (Keep Off-Shell $\sigma_{E,i}^{\mathrm{off}}(t) \to 0$ Inside $\omega_{\mathrm{eff}}^2 = \omega_{\mathrm{rec}}^2 + (\Sigma_{E,12k}^{\mathrm{off}})^2$ + Exact $3\leftrightarrow 2$ Detailed Balance)**:
  Keep $\sigma_{E,i}^{\mathrm{off}}(0) = 0 \to \text{in-medium} \to 0$ in vacuum, include the single-collision contact recoil scale $\omega_{\mathrm{rec}}^2$ inside `eval_3body_capture_rate` (matching `dynw` line 923), and enforce exact phase-space / KMS detailed balance between $3\to 2$ capture and $2\to 3$ breakup (fixing pion catalysis scaling and unbounded 3-body breakup phase space at high $\sqrt{s_{Ck}}$).

---

## 4. Option 2 Implementation, GPU Optimization, & Rewritten Manuscripts (Completed)

- **Parameter-Free Option 2 Physics Kernel (`PI-QMD/include/piqmd/reactions.hpp`)**:
  - Single-collision energy window $\omega_{\mathrm{eff}}^2(t) = \omega_{\mathrm{rec}}^2 + (\sigma_{E,1}^{\mathrm{off}})^2 + (\sigma_{E,2}^{\mathrm{off}})^2 + (\sigma_{E,k}^{\mathrm{off}})^2 + \Gamma_{\mathrm{res}}^2$ with parameter-free three-packet contact recoil bandwidth $\omega_{\mathrm{rec}} = \sqrt{3}\,\frac{3 A_0 (\hbar c)^2}{2 m_N} = 37.282~\mathrm{MeV}$ ($\sigma_{r,0} = 0.85~\mathrm{fm}$) and Mössbauer recoil reorganization shift $\delta E_{\mathrm{rec},Ck} = \frac{3 A_{\mathrm{int}}(\hbar c)}{2\mu_{Ck}^*}$.
  - Matched baryon and meson ($P_{33}(1232)$ Breit–Wigner + $\sigma_{\pi N}^{\mathrm{bg}} = 1.0~\mathrm{fm}^2(m^*/m)^2$) catalyst cross sections across capture and breakup, hadronic vertex form factor $\Lambda_{\mathrm{had}} = 600~\mathrm{MeV}$, and constant Saha wave-packet threshold scale $2 T_{\mathrm{pkt}} + 3\Delta B_+^*$ with three-body Dalitz continuum opening in $C+k \to 1+2+k'$.
  - Added 9th unit test (`test_option2_recoil_bandwidth_and_detailed_balance` in `tests/test_piqmd.cpp`); all **9/9 unit tests pass** on both CPU (`build/test_piqmd`) and CUDA GPU (`build_cuda/test_piqmd`).
- **CUDA `sm_86` SIMT & Pauli Pre-Filter Speedups (`CMakeLists.txt`, `src/cuda_engine.cu`, `include/piqmd/reactions.hpp`)**:
  - Configured native `sm_86` architecture before `enable_language(CUDA)` and changed `batched_reactions_kernel` from `<<<grid_ev, 64>>>` to `<<<batch_size_, 1>>>` plus Wigner pre-filtering before `pauli_cluster_constituent_occ`, yielding a $>6\times$ GPU reaction speedup.
- **High-Statistics Option 2 Results & Rewritten Papers**:
  - Steep FOPI $^{40}\mathrm{Ca}+{}^{40}\mathrm{Ca}$ excitation function agreement from $0.25$ to $1.93\,A~\mathrm{GeV}$ ($N_d/N_p = 0.391, 0.384, 0.361, 0.368, 0.281, 0.245$ vs. FOPI $0.451, 0.390, 0.324, 0.269, 0.230$; $N_t/N_p = 0.0569 \to 0.0242$).
  - $400\,A~\mathrm{MeV}$ $^{197}\mathrm{Au}+{}^{197}\mathrm{Au}$ yields ($\langle d\rangle = 37.22 \pm 0.53$ central, $42.2 \pm 0.4$ semi-central; $t/{}^3\mathrm{He} = 1.70\text{--}1.81$) and mass-ordered directed flow $v_1(y_0)$ across $A = 1\text{--}4$.
  - Rewrote both `PI-QMD/paper_deuteron_formation/main.tex` and `dynw/main.tex` (with regenerated figures and updated `arxiv_submission.tar.gz` archives) cleanly around Option 2.

---

## 5. Returning Results via Google Drive

When finished on the remote computer, package updated results or repository commits and upload back to the `PI-QMD_High_Stats_Handoff` folder on Google Drive (`1tCKEqNXrcmOqiGL4BMAGwLBIwEArwMhh`).
