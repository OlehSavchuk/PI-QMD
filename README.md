# PI-QMD

**Batched CPU & CUDA Relativistic Dynamic-Width Worldline Quantum Molecular Dynamics**

`PI-QMD` is a C++17 / CUDA implementation of Relativistic Quantum Molecular Dynamics with **time-dependent $3\times 3$ complex symmetric Gaussian wave-packet widths**, derived from Kleinert's worldline path integral by maximizing the short-time transition probability $|\langle\psi(t+dt)|U(t+dt,t)|\psi(t)\rangle|^2$ up to $O(dt^2)$.

Inspired by event-batched GPU QMD architectures, `PI-QMD` stores `B` independent heavy-ion collision events in a contiguous **Batched Structure-of-Arrays (SoA)** layout and compiles the **exact same `__host__ __device__` physics kernels** for both:
- **Multi-threaded CPU execution** (`std::thread` parallel event batching on macOS / Linux), and
- **CUDA GPU execution** (`dim3((N_max + 63)/64, B_events)` 2D grid with `64`-particle `__shared__`-memory tile reduction for $O(N^2)$ mean-field, spin–orbit, Pauli, and Fock pair interactions).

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

4. **Spin Precession & Coupled Reactions (`reactions.hpp`)**
   - Evolves baryon spin vectors $\boldsymbol{\zeta}_i(t)$ under coherent $\sigma + \omega_0$ spin–orbit forces and vortical $\nabla\times\bar{\boldsymbol{\omega}}$ fields.
   - Couples $N + N \leftrightarrow N + \Delta(1232)$ and $\Delta \leftrightarrow N + \pi$ transport with spin-projected ($W_{\mathrm{spin}} = \frac{1}{4}[3 + \boldsymbol{\zeta}_p\cdot\boldsymbol{\zeta}_n]$) direct **$2\leftrightarrow 1$ deuteron coalescence** ($p + n \leftrightarrow d$) enabled by medium energy smearing $\sigma_E(t)$, with automatic dynamical freeze-out once $\sigma_E(t) < E_B = 2.224\text{ MeV}$.

---

## Repository Structure

```text
PI-QMD/
├── CMakeLists.txt                  # Auto-detects CUDA compiler; builds libpiqmd, CLI, and CTest suite
├── include/piqmd/
│   ├── config.hpp                  # Host/device macros, hadron/cluster species, physical parameters
│   ├── mat3.hpp                    # Unrolled 6-component 3x3 symmetric matrix & vector operations
│   ├── state.hpp                   # Batched Structure-of-Arrays (BatchView & HostBatchState)
│   ├── physics_kernels.hpp         # Shared __host__ __device__ RMF, width ODE, spin-orbit, Pauli & Fock
│   ├── reactions.hpp               # Stochastic NN<->NDelta, Delta<->Npi, and smeared-energy 2<->1 p+n<->d
│   ├── cpu_engine.hpp              # Multi-threaded CPU batched RK4 engine & heavy-ion initializer
│   └── cuda_engine.cuh             # Shared-memory tiled 2D-grid CUDA batched engine interface
├── src/
│   ├── cpu_engine.cpp              # CPU batched implementation
│   ├── cuda_engine.cu              # CUDA batched kernels & device memory management
│   └── main.cpp                    # CLI driver for batched nucleus-nucleus simulations
└── tests/
    └── test_piqmd.cpp             # Physics & conservation verification test suite
```

---

## Build & Run

CMake automatically enables the CUDA GPU backend if `nvcc` is found, and falls back cleanly to the multi-threaded CPU backend on macOS/Linux machines without CUDA:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure -V
```

To force CPU-only or specify a GPU architecture explicitly on a cluster:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPIQMD_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80
```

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

## License

MIT License. Copyright (c) 2026 Oleh Savchuk.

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
- **(c, d) Mass-ordered collective flow**: Semicentral $^{197}\mathrm{Au}+{}^{197}\mathrm{Au}$ ($b = 5.5\,\mathrm{fm}$) exhibits strict mass-number scaling $|v_1^{(p)}| < |v_1^{(d)}| < |v_1^{(t,{}^{3}\mathrm{He})}| < |v_1^{({}^{4}\mathrm{He})}|$, matching the FOPI midrapidity slope trend $dv_1/dy_0$ (*Nucl. Phys. A* **876**, 1, 2012).
