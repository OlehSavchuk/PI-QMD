# PI-QMD

**Batched CPU & FP32/FP64 Mixed-Precision CUDA Relativistic Dynamic-Width Worldline Quantum Molecular Dynamics**

`PI-QMD` is a parameter-free C++17 / CUDA implementation of Relativistic Quantum Molecular Dynamics with **time-dependent $3\times 3$ complex symmetric spatial Gaussian widths** and **off-shell energy-time virtuality widths $\sigma_{E,i}^{\mathrm{off}}(t)$**, derived from Kleinert's worldline path integral by maximizing the short-time transition probability $|\langle\psi(t+dt)|U(t+dt,t)|\psi(t)\rangle|^2$ up to $O(dt^2)$.

## Papers & Compiled PDFs Included in This Repository

| Manuscript | Compiled PDF | LaTeX Source | Scope |
| :--- | :--- | :--- | :--- |
| **Foundational Worldline Theory** | [**`paper_foundational_dynw/main.pdf`**](paper_foundational_dynw/main.pdf) | [`main.tex`](paper_foundational_dynw/main.tex) | 46-page derivation of $3\times 3$ complex spatial widths, off-shell energy-time virtuality $\sigma_{E,i}^{\mathrm{off}}(t)$, Pauli/Fock exchange, spin precession, and parameter-free $3\leftrightarrow 2$ catalysis |
| **Light-Cluster Formation, Flow & Pions** | [**`paper_deuteron_formation/main.pdf`**](paper_deuteron_formation/main.pdf) | [`main.tex`](paper_deuteron_formation/main.tex) | Delayed $d, t, {}^3\mathrm{He}, {}^4\mathrm{He}$ catalysis across FOPI ($0.25\text{--}1.93\,A~\mathrm{GeV}$), mass-ordered $v_1, v_2$ flow at $0.40$ & $1.20\,A~\mathrm{GeV}$, and $\pi^\pm$ yields, $\pi^-/\pi^+$, and shadowing flow |
| **Path-Integral Kadanoff–Baym Bridge** | [**`paper_path_integral_kb/main.pdf`**](paper_path_integral_kb/main.pdf) | [`main.tex`](paper_path_integral_kb/main.tex) | Schwinger–Keldysh / Kadanoff–Baym off-shell spectral transport connection |
| **Hubbard–Stratonovich & Medium Noise** | [**`draft_eli12_hs_and_medium_noise/main.pdf`**](draft_eli12_hs_and_medium_noise/main.pdf) | [`main.tex`](draft_eli12_hs_and_medium_noise/main.tex) | Exact grid-free Hubbard–Stratonovich meson elimination and medium fluctuations |

`PI-QMD` stores `B` independent heavy-ion collision events in a contiguous **Batched Structure-of-Arrays (SoA)** layout and compiles shared `__host__ __device__` physics kernels for:
- **Multi-threaded CPU execution** (`std::thread` parallel event batching on Linux / macOS), and
- **FP32/FP64 Mixed-Precision CUDA GPU execution** (`37x` faster than 12-thread CPU, `~180x` vs. 1 CPU core on a single laptop RTX 3060 GPU, conserving event-by-event 4-momentum to $10^{-16}$ via FP64 Källén commits).

### Relativistic $^{40}\mathrm{Ca} + {}^{40}\mathrm{Ca}$ Wave-Packet Collision ($E_{\mathrm{lab}} = 1.5\,A\,\mathrm{GeV}$)

![Ca+Ca Multi-Species Wave-Packet Collision](figures/anim_caca_collision.gif)

*Left*: Live $1\sigma$ $(z,x)$ covariance ellipses exported directly from `./build/pi-qmd` overlaid on the continuous baryon density $\rho_B/n_0$, showing incoming Lorentz-contracted protons (`blue`) and neutrons (`teal`), midrapidity $\Delta(1232)$ excitation (`amber`), radiated pions (`crimson`), and $2\leftrightarrow 1$ coalesced deuterons (`emerald`) freezing out during expansion. *Right*: Synchronized ensemble-averaged hadron and deuteron yields.

### Microscopic $2\to 2$ Wave-Packet Scattering & Pauli–Fock Phase-Space Exclusion

![Microscopic 2->2 Wave-Packet Pauli-Fock Exclusion](figures/anim_pauli_2x2_packets.gif)

*Left*: Low-momentum $2\to 2$ encounter comparing distinguishable $p+n$ (`blue dashed`, passing through the attractive pocket) against identical spin-aligned $p\uparrow + p\uparrow$ (`red solid` $1\sigma$ ellipses + probability density), which bounce off the repulsive Pauli kinetic + Fock exchange barrier. *Right*: Dimensionless phase-space separation $D_{12}(t) = A_0\mathbf{R}_{12}^2 + \Delta\mathbf{P}_{12}^2/(4A_0)$.

---

## Key Physics Features

1. **Relativistic Worldline Kinematics & $3\times 3$ Tensor Widths (`mat3.hpp`, `physics_kernels.hpp`)**
   - Strictly conserves baryon number ($B$) and electric charge ($Q$) with subluminal group velocities $|\dot{\mathbf{X}}_i| < c$.
   - Evolves the 6-component real and imaginary symmetric width matrices $(A_{R,i}, A_{I,i})$ under the relativistic anisotropic inverse-mass tensor $\mathcal{M}_{\mathrm{rel},i}^{*-1} = \frac{1}{E_i^*}(\mathbf{I}_3 - \mathbf{v}_i\mathbf{v}_i^T)$, preserving the Lorentz-contracted aspect ratio $\sigma_\parallel/\sigma_\perp = 1/\gamma$ in vacuum and capturing dynamical relaxation during nuclear stopping.
   - Computes the $O(dt^2)$ pair-correlation probability-leakage monitor $\Gamma_{\mathrm{leak},i}$ at every step.

2. **Grid-Free Hubbard–Stratonovich RMF (`physics_kernels.hpp`)**
   - Evaluates attractive scalar ($\sigma$) and repulsive vector ($\omega_\mu$) interactions analytically over dynamic 3D Gaussian overlaps (including NLO $-\nabla^2/m_M^2$ finite-range corrections and a covariant vertex form factor $\Lambda$), eliminating 3D Eulerian meson PDE grids.

3. **Fermionic Antisymmetrization: Nonsingular Pauli Core + 3D Gaussian Fock Exchange (`physics_kernels.hpp`)**
   - Includes the exact two-fermion phase-space Pauli kinetic potential $V_{\mathrm{Pauli}}(D_{ij}) = \frac{A_0}{m_{\mathrm{eff}}^*}\frac{D_{ij}\eta_{ij}e^{-D_{ij}}}{1-\eta_{ij}e^{-D_{ij}}}$ and closed-form 3D Gaussian Fock exchange $I_{\mathrm{Fock},M}(\mathbf{R}_{ij},\Delta\mathbf{P}_{ij})$, regulating high-energy EoS hardening.

4. **Parameter-Free Off-Shell Virtuality & Three-Body Cluster Catalysis (`physics_kernels.hpp`, `reactions.hpp`)**
   - Evolves off-shell energy-time virtuality widths $\sigma_{E,i}^{\mathrm{off}}(t)$ ($0~\mathrm{MeV}$ in vacuum $\to 55\text{--}62~\mathrm{MeV}$ in dense matter $\to 0~\mathrm{MeV}$ asymptotically) driven by coherent temporal curvature $\mathcal{T}_i$ and Pauli-regulated Schwinger–Keldysh collisional energy diffusion $D_{E,i}^{\mathrm{bath}}(t)$.
   - Catalyzes light nuclei ($d, t, {}^3\mathrm{He}, {}^4\mathrm{He}$) and unstable continuum resonances (${}^4\mathrm{He}^*, {}^5\mathrm{He}, {}^5\mathrm{Li}$) via exact relativistic three-body recoiling transitions $1 + 2 + k \leftrightarrow C + k'$ with single-collision energy window $\omega_{\mathrm{eff}}^2(t) = \omega_{\mathrm{rec}}^2 + (\Sigma_{E,12k}^{\mathrm{off}}(t))^2 + \Gamma_{\mathrm{res}}^2$, parameter-free contact recoil bandwidth $\omega_{\mathrm{rec}} = \sqrt{3}\,\frac{3 A_0(\hbar c)^2}{2 m_N} = 37.282~\mathrm{MeV}$, Mössbauer recoil shift $\delta E_{\mathrm{rec},Ck} = \frac{3 A_{\mathrm{int}}(\hbar c)}{2\mu_{Ck}^*}$, **zero Mott density cutoffs**, and **zero phenomenological heat-bath parameters**.
   - Couples exact SU(2) Clebsch–Gordan isospin-reciprocal $N + N \leftrightarrow N + \Delta(1232)$, $\Delta \leftrightarrow N + \pi^{+,0,-}$ (including asymptotic vacuum $\Delta$ decay), strangeness ($K^{+,0}, \Lambda, \Sigma$), and spin-projected ($W_{\mathrm{spin}} = \frac{1}{4}[3 + \boldsymbol{\zeta}_p\cdot\boldsymbol{\zeta}_n]$) spin–orbit / vortical precession.

---

## Repository Structure

```text
PI-QMD/
├── CMakeLists.txt                       # Auto-detects CUDA (native arch); builds libpiqmd, CLI, and 10-test suite
├── include/piqmd/
│   ├── config.hpp                       # Host/device macros, hadron/cluster species, physical constants
│   ├── mat3.hpp                         # Unrolled 6-component 3x3 symmetric matrix & complex width operations
│   ├── state.hpp                        # Batched Structure-of-Arrays (BatchView & HostBatchState)
│   ├── physics_kernels.hpp              # Shared __host__ __device__ RMF, spatial/energy width ODEs, Pauli & Fock
│   ├── fp32_kernels.cuh                 # FP32/FP64 mixed-precision tiled GPU mean-field & RK4 RHS pair math
│   ├── fp32_reactions.cuh               # Cooperative 64-thread chunked GPU reaction kernel with FP64 Kallen commits
│   ├── reactions.hpp                    # Parameter-free 3<->2 cluster catalysis & SU(2) NN<->NDelta, Delta<->Npi
│   ├── cpu_engine.hpp                   # Multi-threaded CPU batched RK4 engine & heavy-ion initializer
│   └── cuda_engine.cuh                  # Shared-memory tiled 2D-grid CUDA batched engine interface
├── src/                                 # cpu_engine.cpp, cuda_engine.cu, main.cpp CLI driver
├── tests/test_piqmd.cpp                 # 10 physics, detailed-balance, conservation & mixed-precision unit tests
├── paper_foundational_dynw/             # 46-page foundational theory manuscript + compiled main.pdf + scripts
├── paper_deuteron_formation/            # Cluster formation, 0.4 & 1.2 A GeV flow, and pion paper + main.pdf + data
├── paper_path_integral_kb/              # Path-integral Kadanoff-Baym bridge paper + compiled main.pdf
└── scripts/                             # Reproducible GPU production runners and publication plotting scripts
```

---

## Build & Run

CMake automatically enables the CUDA GPU backend if `nvcc` is found, and falls back cleanly to the multi-threaded CPU backend on macOS/Linux machines without CUDA:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -V
```

To force CPU-only or specify a GPU architecture explicitly on a cluster (native architecture is auto-detected by default):

```bash
cmake -S . -B build_cuda -DCMAKE_BUILD_TYPE=Release -DPIQMD_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build_cuda -j
./build_cuda/test_piqmd
```

### FP32/FP64 Mixed-Precision CUDA GPU Speedup (RTX 3060 Laptop GPU vs. 12-Thread CPU)

`PI-QMD` evaluates the $O(B N^2)$ mean-field, Pauli/Fock, and 16-row chunked cooperative 64-thread stochastic reaction scans in fast native FP32 (`--mixed-gpu`, default `true`) while retaining **FP64 SoA global state, RK4 accumulation, and relativistic Källén reaction commits** (`--fp64-gpu` selects pure FP64 throughout):

| System ($E_{\mathrm{lab}} = 0.40\,A~\mathrm{GeV}$, $65~\mathrm{fm}/c$) | 1 CPU Core | 12-Thread CPU | Pure FP64 CUDA GPU | **Mixed FP32/FP64 CUDA GPU** | Speedup vs. 12T CPU (1 Core) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Central $^{40}\mathrm{Ca}+{}^{40}\mathrm{Ca}$** | `0.51 ev/s` | `2.41 ev/s` | `18.18 ev/s` | **`89.78 ev/s`** | **`37.3x`** (**`176x`**) |
| **Semi-Central $^{197}\mathrm{Au}+{}^{197}\mathrm{Au}$** | `0.015 ev/s` | `0.077 ev/s` | `1.19 ev/s` | **`2.83 ev/s`** | **`36.8x`** (**`185x`**) |

### Example Batched $^{40}\mathrm{Ca} + {}^{40}\mathrm{Ca}$ Simulation

```bash
./build/pi-qmd --events 16 --A1 40 --Z1 20 --A2 40 --Z2 20 --elab 1.60 --b 1.5 --steps 150
```

```text
====================================================================
 PI-QMD: Batched Relativistic Dynamic-Width Worldline QMD
 System : (40,20) + (40,20) at E_lab = 1.6 GeV/A, b = 1.5 fm
 Batch  : 16 events | Steps: 150 (dt = 0.1 fm/c)
 Backend: CPU (10 threads)
====================================================================
   t[fm/c]       <B>       <Q>       <N>   <Delta>      <pi>       <d>   sig_T[fm]   sig_L[fm]
      0.00     80.00     40.00     80.00      0.00      0.00      0.00       0.850       0.625
      5.00     80.00     40.00     80.00      0.00      0.00      0.00       0.893       0.669
     10.00     80.00     40.00     57.75      9.88      5.38      6.19       0.973       0.735
     15.00     80.00     40.00     61.12      4.88     25.31      7.00       1.285       0.920
```

---

## Collective Flow Benchmark: $^{197}\mathrm{Au} + {}^{197}\mathrm{Au}$ at $250\,A\,\mathrm{MeV}$

Running semicentral $^{197}\mathrm{Au} + {}^{197}\mathrm{Au}$ ($b = 5.8\text{ fm}$) with the FOPI scaled transverse 4-velocity cut ($u_{t0} > 0.4$):

```bash
./build/pi-qmd --events 32 --A1 197 --Z1 79 --A2 197 --Z2 79 \
                   --elab 0.25 --b 5.8 --dt 0.35 --steps 125 --flow --flow-csv flow_250.csv
python3 scripts/plot_flow_250amev.py flow_250.csv figures/flow_auau_250amev.png
```

![Au+Au 250 AMeV Directed and Elliptic Flow](figures/flow_auau_250amev.png)

Both the repulsive S-shaped **directed flow $v_1(y_0)$** and the spectator-shadowed out-of-plane **midrapidity squeeze-out $v_2(y_0) < 0$** ($v_2(|y_0|<0.45) = -0.072$, crossing zero near $|y_0| \approx 0.7$ to positive in-plane spectator bounce) are reproduced.

---

## $^{40}\mathrm{Ca} + {}^{40}\mathrm{Ca}$ Flow, Pion Multiplicity, and Nuclear Stopping ($0.4\text{–}1.93\,A\,\mathrm{GeV}$)

![Ca+Ca Flow, Pion Yield, and Stopping Scan](figures/caca_fopi_benchmark.png)

- **Left**: Semicentral $^{40}\mathrm{Ca} + {}^{40}\mathrm{Ca}$ at $1.5\,A\,\mathrm{GeV}$ ($b = 2.8\text{ fm}$, $u_{t0} > 0.4$) directed flow $v_1(y_0)$ and elliptic squeeze-out $2\times v_2(y_0)$ ($v_2(|y_0|<0.45) = -0.059$).
- **Right**: Central $^{40}\mathrm{Ca} + {}^{40}\mathrm{Ca}$ ($b = 0.8\text{ fm}$) reduced pion yield $\langle M_\pi\rangle / A_{\mathrm{part}}$ compared against FOPI data (*Nucl. Phys. A* **781**, 459, 2007) alongside the FOPI nuclear stopping observable $\mathrm{var}_{xz} = \mathrm{Var}(y_x)/\mathrm{Var}(y_z)$ ($\mathrm{var}_{xz} = 0.626$ at $1.5\,A\,\mathrm{GeV}$, matching FOPI's $0.63 \pm 0.05$).


---

## Light Nuclei ($d, t, {}^{3}\mathrm{He}, {}^{4}\mathrm{He}$) & Excited Resonance ($^{4}\mathrm{He}^*, {}^{5}\mathrm{He}, {}^{5}\mathrm{Li}$) Yields and Flow at $400\,A\,\mathrm{MeV}$

![Light Nuclei Yields and Mass-Ordered Flow at 400 A MeV](figures/light_nuclei_400amev.png)

- **(a) Sequential real-time formation**: All clusters ($d, t, {}^{3}\mathrm{He}, {}^{4}\mathrm{He}$) suppress/dip during peak compression ($t \in [18, 32]\,\mathrm{fm}/c$) and form sequentially during sub-saturation expansion via $2\leftrightarrow 1$ Jacobi wave-packet overlaps.
- **(b) FOPI multiplicity hierarchy & $t/{}^{3}\mathrm{He}$ isospin test**: Central $^{197}\mathrm{Au}+{}^{197}\mathrm{Au}$ ($400\,A\,\mathrm{MeV}$, $b=2.0\,\mathrm{fm}$) reproduces FOPI yields across $p, d, t, {}^{3}\mathrm{He}, {}^{4}\mathrm{He}$ (*Nucl. Phys. A* **848**, 366, 2010), including feed-down from excited $^{4}\mathrm{He}^*/{}^{5}\mathrm{He}/{}^{5}\mathrm{Li}$ resonances and the neutron-excess shift $t/{}^{3}\mathrm{He} = 1.79$ in $\mathrm{Au}+\mathrm{Au}$ ($N/Z=1.49$) versus $t/{}^{3}\mathrm{He} = 1.03$ in symmetric $^{40}\mathrm{Ca}+{}^{40}\mathrm{Ca}$ ($N=Z$).
- **(c, d) Mass-ordered collective flow at $0.40\,A~\mathrm{GeV}$ ($1{,}024$ pure-GPU events)**: Semicentral $^{197}\mathrm{Au}+{}^{197}\mathrm{Au}$ ($b = 5.5\,\mathrm{fm}$, $u_{t0} > 0.40$) reproduces the FOPI midrapidity slope hierarchy $dv_1/dy_0|_{|y_0|<0.55} = 0.728 \pm 0.005\;(p) < 0.870 \pm 0.009\;(d) < 0.996 \pm 0.017\;(A=3) < 1.158 \pm 0.044\;({}^4\mathrm{He})$ (*Nucl. Phys. A* **876**, 1, 2012).

---

## Parameter-Free Option 2 FOPI Excitation Scan ($0.25\text{–}1.93\,A\,\mathrm{GeV}$) & Dynamic Widths

![Parameter-Free Option 2 FOPI Excitation Scan and Au+Au Yields](figures/option2_fopi_and_auau_benchmark.png)

- **Parameter-free three-body recoil bandwidth**: $\omega_{\mathrm{eff}}^2(t) = \omega_{\mathrm{rec}}^2 + (\Sigma_{E,12k}^{\mathrm{off}}(t))^2 + \Gamma_{\mathrm{res}}^2$ with $\omega_{\mathrm{rec}} = \sqrt{3}\,\frac{3 A_0(\hbar c)^2}{2 m_N} = 37.282~\mathrm{MeV}$ reproduces the steep FOPI $^{40}\mathrm{Ca}+{}^{40}\mathrm{Ca}$ $N_d/N_p$ ($0.391 \to 0.245$) and $N_t/N_p$ ($0.0569 \to 0.0242$) excitation functions and central $0.40\,A~\mathrm{GeV}$ $^{197}\mathrm{Au}+{}^{197}\mathrm{Au}$ $p, d, t, {}^3\mathrm{He}, {}^4\mathrm{He}$ yields with zero Mott cutoffs.

---

## High-Energy $1.20\,A\,\mathrm{GeV}$ $^{197}\mathrm{Au}+{}^{197}\mathrm{Au}$ Directed Flow & Elliptic Squeeze-Out

![1.20 A GeV Au+Au Mass-Ordered Flow and Dynamic-Width Softening](figures/flow_1200amev.png)

- **Steepened cluster $v_1$ scaling & mass-ordered out-of-plane squeeze-out ($768$ dynamic + $256$ fixed-width GPU events)**: At $1.20\,A~\mathrm{GeV}$ ($b = 5.5~\mathrm{fm}$), endothermic multi-resonance cooling softens the free-proton slope ($dv_1/dy_0|_{|y_0|<0.55} = 0.553 \pm 0.007$) while composite cluster slopes jump above $0.40\,A~\mathrm{GeV}$ ($1.018 \pm 0.012$ for $d$, $1.237 \pm 0.026$ for $A=3$ under $u_{t0} \ge 0.40$; strictly monotonic $0.528 < 0.921 < 1.133 < 1.321$ across $A=1\text{--}4$ for $p_T/A \ge 70~\mathrm{MeV}/c$), and spectator-shadowed elliptic squeeze-out orders strictly across mass: $v_2(|y_0|<0.31) = -0.114\;(p), -0.125\;(d), -0.177\;(A=3), -0.446\;({}^4\mathrm{He})$, matching FOPI (*Phys. Lett. B* **612**, 173, 2005; *Nucl. Phys. A* **876**, 1, 2012). Dynamic $3\times 3$ spatial widths soften the high-density effective EoS relative to frozen spatial packets ($dv_1^{(p)}/dy_0: 0.753 \to 0.553$, $v_2^{(d)}: -0.257 \to -0.125$).

---

## Multi-Resonance Pion Production ($\Delta + \Delta\Delta + N^*$), $\pi^-/\pi^+$, and $1.20\,A\,\mathrm{GeV}$ Shadowing Flow

![Pion Excitation Scan, Isospin Ratio, and 1.20 A GeV Pion Flow](figures/pion_production_and_flow.png)

- **Full FOPI excitation function & SU(2) isospin test ($5{,}248$ pure-GPU events)**: Coupling single-$\Delta(1232)$ ($NN \leftrightarrow N\Delta$) to double-$\Delta$ ($NN \leftrightarrow \Delta\Delta \to NN\pi\pi$) and $I=1/2$ $N^*(1440/1520)$ ($N^* \to N\pi, \Delta\pi \to N\pi\pi$) channels with additive RMF effective-mass continuity reproduces the entire FOPI $\langle M_\pi\rangle / A_{\mathrm{part}}$ excitation function across $^{197}\mathrm{Au}+{}^{197}\mathrm{Au}$ ($0.0215, 0.0540, 0.0931, 0.1403, 0.1988, 0.2477$ at $0.40\text{--}1.50\,A~\mathrm{GeV}$ vs. FOPI $0.026, 0.056, 0.095, 0.140, 0.255$) and $^{40}\mathrm{Ca}+{}^{40}\mathrm{Ca}$ ($0.0072 \to 0.3281$ across $0.25\text{--}1.93\,A~\mathrm{GeV}$ vs. FOPI $0.345 \pm 0.032$ at $1.93\,A~\mathrm{GeV}$), with flat $\pi^-/\pi^+ = 0.999 \pm 0.015$ in symmetric $\mathrm{Ca}+\mathrm{Ca}$ ($N=Z$) and smooth high-energy dilution $\pi^-/\pi^+ = 2.36 \to 1.56$ in neutron-rich $\mathrm{Au}+\mathrm{Au}$ ($N/Z=1.49$).
- **Spectator-shadowed pion flow ($768$ GPU events at $1.20\,A~\mathrm{GeV}$)**: Reabsorption on spectator matter ($\pi N \to \Delta/N^*$) shadows $>93\%$ of the proton directed flow ($dv_1^{\pi^\pm}/dy_0 = +0.038 \pm 0.013$ vs. $+0.553 \pm 0.007$ for $p$) alongside out-of-plane pion squeeze-out $v_2^{\pi^+}(|y_0|<0.45) = -0.031 \pm 0.015$ ($v_2^{\pi^\pm} = -0.017 \pm 0.009$).

---

## Reaction-Plane Shear Vorticity, Global & $p_T$-Differential $\Lambda$ Spin Polarization, and Hypernuclei

![Analytical 3D Gaussian Shear Vorticity and Lambda Spin Dynamics](figures/vorticity_and_lambda_polarization.png)

![HADES and STAR Strangeness, Hypernuclei, and Global Lambda Polarization](figures/hypernuclei_and_polarization.png)

- **Grid-free analytical 3D Gaussian shear vortex sheet**: Continuous worldline curl $-\omega_y(z,x) = (\nabla\times\mathbf{v})\cdot\hat{\mathbf{J}}_{\mathrm{sys}}$ reaches $0.16\,c/\mathrm{fm}$ ($4.8\times 10^{22}~\mathrm{s}^{-1}$; central peak $0.25\text{--}0.28\,c/\mathrm{fm}$) during nuclear overlap and polarizes $\Lambda$ hyperons dynamically ($82.5\%$ built purely via $\Lambda N$ collisional spin relaxation from $\boldsymbol{\zeta}_\Lambda(t_0)=\mathbf{0}$).
- **HADES & STAR global, impact-parameter, and $p_T$-differential $\Lambda$ polarization + hypernuclei**: Reproduces $\langle P_\Lambda\rangle = 5.64 \pm 0.14\%$ in $\mathrm{Au}+\mathrm{Au}$ at $\sqrt{s_{NN}}=2.42~\mathrm{GeV}$ (HADES $6.80 \pm 2.47\%$), $6.73 \pm 0.16\%$ in $\mathrm{Ag}+\mathrm{Ag}$ at $2.55~\mathrm{GeV}$ (HADES $6.20 \pm 0.72\%$), $5.28 \pm 0.06\%$ at $3.00~\mathrm{GeV}$ (STAR $4.91 \pm 0.82\%$), HADES falling vs. STAR flat $P_\Lambda(p_T)$, and STAR $3.0~\mathrm{GeV}$ ${}^3_\Lambda\mathrm{H}$ ($2.42\times 10^{-2}$ vs. $(2.6\pm 0.7)\times 10^{-2}$) and ${}^4_\Lambda\mathrm{H}$ ($2.03\times 10^{-2}$ vs. $(1.6\pm 0.4)\times 10^{-2}$).

---

## License

MIT License. Copyright (c) 2026 Oleh Savchuk.
