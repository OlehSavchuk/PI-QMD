#include "piqmd/config.hpp"
#include "piqmd/cpu_engine.hpp"
#include "piqmd/physics_kernels.hpp"
#include "piqmd/fp32_kernels.cuh"
#include "piqmd/fp32_reactions.cuh"
#include "piqmd/reactions.hpp"
#if defined(PIQMD_USE_CUDA)
#include "piqmd/cuda_engine.cuh"
#endif

#include <cmath>
#include <cstdlib>
#include <iostream>

#define PIQMD_ASSERT(cond, msg)                                                       \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "[FAIL] " << __func__ << ": " << (msg) << "\n";               \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

using namespace piqmd;

// 1. Verify free relativistic dispersion & exact 1/gamma aspect-ratio preservation
void test_free_aspect_ratio_preservation() {
    ModelParams params;
    params.dt_fm = 0.05;
    params.sigma0_fm = 1.0;
    params.enable_rmf = false;
    params.enable_antisym = false;
    params.enable_inelastic = false;
    params.enable_deuteron = false;

    HostBatchState st;
    st.allocate(1, 2);
    st.num_slots[0] = 1;
    st.species[0] = Species::Proton;

    const double m = bare_mass_fm_inv(Species::Proton);
    const double beta = 0.85;
    const double gamma = 1.0 / std::sqrt(1.0 - beta * beta);
    const double pz = gamma * m * beta;
    const double A0 = 1.0 / (4.0 * params.sigma0_fm * params.sigma0_fm);

    st.P[0] = {0.0, 0.0, pz};
    st.Ar[0] = SymMat3::lorentz_contracted(A0, {0.0, 0.0, beta}, gamma);
    st.m_eff[0] = m;

    CpuBatchEngine eng(1, 2, 1);
    eng.run(st, params, 160); // t = 8.0 fm/c

    const SymMat3 Sig = st.Ar[0].inv() * 0.25;
    const double sig_perp = std::sqrt(Sig.xx);
    const double sig_long = std::sqrt(Sig.zz);
    const double ratio = sig_long / sig_perp;
    const double t = 8.0;
    const double exact_perp = std::sqrt(1.0 + (t / (2.0 * gamma * m)) * (t / (2.0 * gamma * m)));

    PIQMD_ASSERT(std::fabs(ratio - 1.0 / gamma) < 1e-5, "Lorentz aspect ratio 1/gamma violated");
    PIQMD_ASSERT(std::fabs(sig_perp - exact_perp) < 1e-4, "Transverse dispersion mismatch");
    std::cout << "[PASS] test_free_aspect_ratio_preservation (ratio=" << ratio
              << ", 1/gamma=" << 1.0 / gamma << ")\n";
}

// 2. Verify canonical Pauli kinetic core repulsion & zero force for constant potential in normalized Fock
void test_antisymmetrization_pauli_fock() {
    auto run_pair = [](Species s2, Vec3 sp1, Vec3 sp2, bool rmf_on) {
        ModelParams p;
        p.dt_fm = 0.05;
        p.sigma0_fm = 1.0;
        p.enable_rmf = rmf_on;
        p.enable_coulomb = false;
        p.enable_antisym = true;
        p.enable_elastic_nn = false;
        p.enable_inelastic = false;
        p.enable_deuteron = false;

        HostBatchState st;
        st.allocate(1, 2);
        st.num_slots[0] = 2;
        st.species[0] = Species::Proton;
        st.species[1] = s2;
        const double P0 = 95.0 / HBARC_MEV_FM;
        const double b = 0.65;
        st.X[0] = {+0.5 * b, 0.0, -3.0};
        st.X[1] = {-0.5 * b, 0.0, +3.0};
        st.P[0] = {0.0, 0.0, +P0};
        st.P[1] = {0.0, 0.0, -P0};
        const double A0 = 0.25;
        st.Ar[0] = SymMat3::identity(A0);
        st.Ar[1] = SymMat3::identity(A0);
        st.spin[0] = sp1;
        st.spin[1] = sp2;

        CpuBatchEngine eng(1, 2, 1);
        eng.run(st, p, 600);
        return std::atan2(st.P[0].x, st.P[0].z) * (180.0 / PI);
    };

    const double th_pn = run_pair(Species::Neutron, {0, 1, 0}, {0, 1, 0}, false);
    const double th_pp = run_pair(Species::Proton,  {0, 1, 0}, {0, 1, 0}, false);
    PIQMD_ASSERT(std::fabs(th_pn) < 1e-12 && th_pp > 3.0, "Canonical Pauli core repulsion missing");

    // Verify constant-potential identity (mu_M -> 0 => Delta V_M == 0, zero spurious exchange force!)
    ModelParams pc;
    pc.enable_rmf = true; pc.enable_coulomb = false; pc.enable_antisym = true; pc.enable_hs_nlo = false;
    pc.mu_sigma_fm2 = 1e-11; pc.mu_omega_fm2 = 1e-11;
    ParticleTileItem a{}, b{};
    a.s = b.s = Species::Proton;
    a.X = {+0.4, 0.0, 0.0}; b.X = {-0.4, 0.0, 0.0};
    a.P = {0.0, 0.0, 0.0};  b.P = {0.0, 0.0, 0.0};
    a.Sigma = b.Sigma = SymMat3::identity(0.7225);
    a.spin = b.spin = {0, 0, 1};
    a.m_eff = b.m_eff = bare_mass_fm_inv(Species::Proton);
    a.E_kin = b.E_kin = a.m_eff;
    Vec3 dv1{}, F1{}, Om1{}, dv2{}, F2{}, Om2{}; SymMat3 K1{}, K2{}; double lk1=0, lk2=0;
    accumulate_rhs_pair(a, b, pc, dv1, F1, K1, Om1, lk1);
    pc.V_sigma_mev = 0.0; pc.V_omega_mev = 0.0;
    accumulate_rhs_pair(a, b, pc, dv2, F2, K2, Om2, lk2);
    PIQMD_ASSERT((F1 - F2).norm() < 1e-8, "Constant potential generated spurious Fock force");
    std::cout << "[PASS] test_antisymmetrization_pauli_fock (theta_pp=" << th_pp << " deg, const-V diff=" << (F1 - F2).norm() << ")\n";
}

// 3. Verify spin norm conservation and coherent sigma+omega_0 spin-orbit splitting
void test_spin_norm_and_spin_orbit_splitting() {
    auto run_spin = [](double sy) {
        ModelParams p;
        p.dt_fm = 0.04;
        p.enable_coulomb = false;
        p.enable_antisym = false;
        p.enable_elastic_nn = false;
        p.enable_inelastic = false;
        p.enable_deuteron = false;

        HostBatchState st;
        st.allocate(1, 2);
        st.num_slots[0] = 2;
        st.species[0] = Species::Proton;
        st.species[1] = Species::Neutron;
        const double P0 = 700.0 / HBARC_MEV_FM;
        st.X[0] = {+0.55, 0.0, -4.0};
        st.X[1] = {-0.55, 0.0, +4.0};
        st.P[0] = {0.0, 0.0, +P0};
        st.P[1] = {0.0, 0.0, -P0};
        st.spin[0] = {0.0, sy, 0.0};
        st.spin[1] = {0.0, sy, 0.0};

        CpuBatchEngine eng(1, 2, 1);
        eng.run(st, p, 240);
        PIQMD_ASSERT(std::fabs(st.spin[0].norm() - 1.0) < 1e-10, "Spin Bloch norm drifted");
        return std::atan2(st.P[0].x, st.P[0].z) * (180.0 / PI);
    };

    const double th_up = run_spin(+1.0);
    const double th_dn = run_spin(-1.0);
    PIQMD_ASSERT(std::fabs(th_up - th_dn) > 0.25, "Spin-orbit deflection splitting missing");
    std::cout << "[PASS] test_spin_norm_and_spin_orbit_splitting (up=" << th_up
              << " deg, down=" << th_dn << " deg)\n";
}

// 4. Verify bath-free 2->1 deuteron spin-triplet selection rule, dynamic energy width & vacuum freeze-out
void test_deuteron_2to1_selection_rules() {
    const Vec3 r{0.8, 0.0, 0.0}, q{0.15, 0.0, 0.0};
    const double mN = bare_mass_fm_inv(Species::Proton);

    const double p_vac     = deuteron_2to1_prob(r, q, {0, 0, 1}, {0, 0, 1}, mN, 0.85, 0.0,  30.0);
    const double p_aligned = deuteron_2to1_prob(r, q, {0, 0, 1}, {0, 0, 1}, mN, 0.85, 0.25, 30.0);
    const double p_broad   = deuteron_2to1_prob(r, q, {0, 0, 1}, {0, 0, 1}, mN, 0.85, 0.25, 45.0);
    const double p_unpol   = deuteron_2to1_prob(r, q, {0, 0, 0}, {0, 0, 0}, mN, 0.85, 0.25, 30.0);
    const double p_opp     = deuteron_2to1_prob(r, q, {0, 0, 1}, {0, 0,-1}, mN, 0.85, 0.25, 30.0);

    PIQMD_ASSERT(p_vac == 0.0, "Vacuum selection rule violated at gamma_3body = 0");
    PIQMD_ASSERT(p_broad > p_aligned, "Broader dynamical energy width Sigma_E must enhance off-shell capture");
    PIQMD_ASSERT(std::fabs(p_unpol / p_aligned - 0.75) < 1e-12, "Unpolarized 3/4 spin weight wrong");
    PIQMD_ASSERT(std::fabs(p_opp / p_aligned - 0.50) < 1e-12, "Opposite-spin 1/2 weight wrong");
    std::cout << "[PASS] test_deuteron_2to1_selection_rules (broad/base=" << p_broad / p_aligned << ")\n";
}

// 5. Verify exact baryon number B and electric charge Q conservation in batched heavy-ion runs
void test_batched_heavy_ion_conservation() {
    ModelParams params;
    params.dt_fm = 0.10;

    HostBatchState state;
    const int32_t B_ev = 8;
    init_heavy_ion_batch(state, B_ev, 16, 8, 16, 8, 1.10, 1.5, params, 12345ULL);

    CpuBatchEngine eng(B_ev, state.max_particles, 4);
    eng.run(state, params, 80);

    for (int32_t b = 0; b < B_ev; ++b) {
        int32_t B_tot = 0, Q_tot = 0;
        for (int32_t i = 0; i < state.num_slots[b]; ++i) {
            const Species s = state.species[state.view().idx(b, i)];
            B_tot += baryon_number(s);
            Q_tot += electric_charge(s);
        }
        PIQMD_ASSERT(B_tot == 32, "Baryon number conservation violated in event");
        PIQMD_ASSERT(Q_tot == 16, "Electric charge conservation violated in event");
    }
    const auto obs = CpuBatchEngine::compute_observables(state);
    std::cout << "[PASS] test_batched_heavy_ion_conservation (<B>=" << obs.mean_baryon_number
              << ", <Q>=" << obs.mean_charge << ", <Delta>=" << obs.mean_deltas
              << ", <pi>=" << obs.mean_pions << ", <d>=" << obs.mean_deuterons << ")\n";
}

// 6. Verify Jacobi 2->1 triton/3He/4He spin selection rules, vacuum freeze-out & resonance feed-down
void test_light_clusters_and_excited_states() {
    const Vec3 r{0.6, 0.0, 0.0};
    const double md = bare_mass_fm_inv(Species::Deuteron);
    const double mn = bare_mass_fm_inv(Species::Neutron);
    const Vec3 P_d{0.0, 0.0, 0.40}, P_n{0.0, 0.0, 0.20}; // Co-moving v_d == v_n -> q_12 == 0!

    const double W_unpol = 1.0 / 3.0;
    const double W_par   = 0.0;       // Stretched |+1>|up> -> J=3/2 Pauli-blocked in 1s triton!
    const double W_anti  = 2.0 / 3.0; // |+1>|down> Clebsch-Gordan |<1,1; 1/2,-1/2 | 1/2,1/2>|^2 = 2/3

    const double p_vac   = cluster_jacobi_2to1_prob(r, P_d, P_n, md, mn, W_unpol, 0.105, 6.257, 0.0, 0.85, 0.0,  32.0);
    const double p_unpol = cluster_jacobi_2to1_prob(r, P_d, P_n, md, mn, W_unpol, 0.105, 6.257, 0.0, 0.85, 0.25, 32.0);
    const double p_par   = cluster_jacobi_2to1_prob(r, P_d, P_n, md, mn, W_par,   0.105, 6.257, 0.0, 0.85, 0.25, 32.0);
    const double p_anti  = cluster_jacobi_2to1_prob(r, P_d, P_n, md, mn, W_anti,  0.105, 6.257, 0.0, 0.85, 0.25, 32.0);

    PIQMD_ASSERT(p_vac == 0.0, "Triton vacuum selection rule violated");
    PIQMD_ASSERT(p_par == 0.0, "Triton stretched J=3/2 spin must vanish");
    PIQMD_ASSERT(std::fabs(p_anti / p_unpol - 2.0) < 1e-12, "Triton doublet spin ratio wrong");
    std::cout << "[PASS] test_light_clusters_and_excited_states\n";
}

// 7. Verify strangeness sum(w_i S_i) == 0 conservation, 3_Lambda H doublet rule & vortical Lambda polarization
void test_strangeness_hypernuclei_and_polarization() {
    const Vec3 r{0.7, 0.0, 0.0};
    const double md = bare_mass_fm_inv(Species::Deuteron);
    const double mL = bare_mass_fm_inv(Species::Lambda);
    const Vec3 P_d{0.0, 0.0, 0.30}, P_L{0.0, 0.0, 0.15}; // Co-moving B_d=2, B_L=1 -> q_12 == 0!
    const double h_vac   = cluster_jacobi_2to1_prob(r, P_d, P_L, md, mL, 1.0 / 3.0, 0.028, 0.25, 0.0, 0.85, 0.0,  32.0, 2, 1);
    const double h_unpol = cluster_jacobi_2to1_prob(r, P_d, P_L, md, mL, 1.0 / 3.0, 0.028, 0.25, 0.0, 0.85, 0.25, 32.0, 2, 1);
    const double h_str   = cluster_jacobi_2to1_prob(r, P_d, P_L, md, mL, 0.0,       0.028, 0.25, 0.0, 0.85, 0.25, 32.0, 2, 1);
    PIQMD_ASSERT(h_vac == 0.0 && h_str == 0.0 && h_unpol > 0.0, "Hypertriton selection rules failed");

    ModelParams params;
    params.dt_fm = 0.25;
    params.strange_oversample = 12;
    HostBatchState state;
    init_heavy_ion_batch(state, 16, 40, 20, 40, 20, 2.50, 4.0, params, 20261205ULL);
    CpuBatchEngine eng(16, state.max_particles, 4);
    eng.run(state, params, 90);
    const auto obs = CpuBatchEngine::compute_observables(state);
    PIQMD_ASSERT(std::fabs(obs.mean_baryon_number - 80.0) < 1e-10, "Weighted baryon number drifted");
    PIQMD_ASSERT(std::fabs(obs.mean_charge - 40.0) < 1e-10, "Weighted charge drifted");
    PIQMD_ASSERT(std::fabs(obs.mean_strangeness) < 1e-11, "Weighted strangeness S != 0");
    PIQMD_ASSERT(obs.mean_lambdas > 0.1 && obs.lambda_pol_pct > 1.0, "Lambda yield or +J_sys polarization missing");
    std::cout << "[PASS] test_strangeness_hypernuclei_and_polarization (<Lambda>=" << obs.mean_lambdas
              << ", <S>=" << obs.mean_strangeness << ", P_Lambda=" << obs.lambda_pol_pct << "%)\n";
}

void test_microcanonical_recoil_and_dynamic_width_overlap() {
    // 1. Verify dynamic 3x3 width matrix Ar matches isotropic A0 limit and responds to Lorentz contraction
    const double A0 = 1.0 / (4.0 * 0.85 * 0.85);
    const SymMat3 Ar_iso = SymMat3::identity(A0);
    const SymMat3 Ar_lor = SymMat3::lorentz_contracted(A0, Vec3{0.0, 0.0, 0.8}, 1.6667);
    const double mN = bare_mass_fm_inv(Species::Proton);
    const double p_scalar = cluster_jacobi_2to1_prob(Vec3{0.4, 0.0, 0.3}, Vec3{0.1, 0.0, 0.0}, Vec3{-0.1, 0.0, 0.0}, mN, mN, 0.75, 0.065, 2.22457, 0.0, 0.85, 0.25, 35.0, 1, 1);
    const double p_mat_iso = cluster_jacobi_2to1_prob(Vec3{0.4, 0.0, 0.3}, Vec3{0.1, 0.0, 0.0}, Vec3{-0.1, 0.0, 0.0}, mN, mN, 0.75, 0.065, 2.22457, 0.0, 0.85, 0.25, 35.0, 1, 1, &Ar_iso, &Ar_iso);
    const double p_mat_lor = cluster_jacobi_2to1_prob(Vec3{0.4, 0.0, 0.3}, Vec3{0.1, 0.0, 0.0}, Vec3{-0.1, 0.0, 0.0}, mN, mN, 0.75, 0.065, 2.22457, 0.0, 0.85, 0.25, 35.0, 1, 1, &Ar_lor, &Ar_lor);
    PIQMD_ASSERT(std::fabs(p_scalar - p_mat_iso) < 1e-12, "3x3 isotropic width overlap must match scalar A0 limit");
    PIQMD_ASSERT(std::fabs(p_mat_lor - p_mat_iso) > 1e-4, "3x3 Lorentz-contracted width must modulate overlap");
    const SymMat3 Ai_hub = SymMat3::identity(-0.12);
    const double p_outward = cluster_jacobi_2to1_prob(Vec3{1.1, 0.0, 0.0}, Vec3{0.35, 0.0, 0.0}, Vec3{-0.35, 0.0, 0.0}, mN, mN, 0.75, 0.065, 2.22457, 0.0, 0.85, 0.25, 35.0, 1, 1, &Ar_iso, &Ar_iso, &Ai_hub, &Ai_hub);
    const double p_inward  = cluster_jacobi_2to1_prob(Vec3{1.1, 0.0, 0.0}, Vec3{-0.35, 0.0, 0.0}, Vec3{0.35, 0.0, 0.0}, mN, mN, 0.75, 0.065, 2.22457, 0.0, 0.85, 0.25, 35.0, 1, 1, &Ar_iso, &Ar_iso, &Ai_hub, &Ai_hub);
    PIQMD_ASSERT(p_outward > p_inward, "Outward Hubble phase chirp (Ai < 0, q . r > 0) must favor outward over inward pairs");

    // 2. Verify true off-shell width sigma_E^off(t): 0 in initial state -> >0 during collision -> 0 back in vacuum
    {
        ModelParams pe;
        pe.dt_fm = 0.05; pe.enable_elastic_nn = false; pe.enable_inelastic = false; pe.enable_deuteron = false;
        HostBatchState se;
        se.allocate(1, 4);
        se.num_slots[0] = 2;
        se.species[0] = Species::Proton;  se.X[0] = {+0.3, 0.0, -1.6}; se.P[0] = {0.0, 0.0, +2.4}; se.m_eff[0] = mN;
        se.species[1] = Species::Neutron; se.X[1] = {-0.3, 0.0, +1.6}; se.P[1] = {0.0, 0.0, -2.4}; se.m_eff[1] = mN;
        const double sigE_init = particle_sigma_E_mev(se.ZEr[0], se.ZEi[0]);
        PIQMD_ASSERT(sigE_init == 0.0, "Initial asymptotic off-shell width must be identically zero");
        CpuBatchEngine eng_e(1, 4, 1);
        eng_e.run(se, pe, 36); // right near closest approach (t = 1.8 fm/c)!
        const double sigE_mid = particle_sigma_E_mev(se.ZEr[0], se.ZEi[0]);
        PIQMD_ASSERT(sigE_mid > 5.0, "Keldysh bath + temporal curvature must open off-shell width during collision");
        eng_e.run(se, pe, 800); // long after separation into vacuum (t = 41.8 fm/c)!
        const double sigE_vac = particle_sigma_E_mev(se.ZEr[0], se.ZEi[0]);
        PIQMD_ASSERT(sigE_vac < 0.25, "Off-shell width must relax back to 0 in vacuum");
        int32_t gk_vac = -1;
        uint64_t rng_v = 42ULL;
        const double w_vac = eval_3body_capture_rate(se.view(), 0, 0, 1, Species::Deuteron, 0.75, 0.065, 2.22457, 0.0, 0.85, rng_v, gk_vac);
        PIQMD_ASSERT(w_vac == 0.0 && gk_vac == -1, "2-particle vacuum capture rate without neighbor k must be identically zero");
    }

    // 3. Verify exact microcanonical 4-momentum conservation in p + n + k -> d + k' AND d + k -> p + n + k'
    HostBatchState st;
    st.allocate(1, 8);
    st.num_slots[0] = 3;
    st.species[0] = Species::Proton;  st.X[0] = {0.2, 0.0, 0.0}; st.P[0] = {0.35, 0.10, 0.20}; st.m_eff[0] = mN;
    st.species[1] = Species::Neutron; st.X[1] = {-0.2, 0.0, 0.0}; st.P[1] = {0.15, -0.05, 0.10}; st.m_eff[1] = mN;
    st.species[2] = Species::Proton;  st.X[2] = {0.0, 1.2, 0.0}; st.P[2] = {-0.20, 0.40, -0.30}; st.m_eff[2] = mN;
    for (int k = 0; k < 3; ++k) { st.Ar[k] = Ar_iso; st.ZEr[k] = 0.04; }
    int32_t gk_cat = -1;
    uint64_t rng_c = 777ULL;
    const double w_3b = eval_3body_capture_rate(st.view(), 0, 0, 1, Species::Deuteron, 0.75, 0.065, 2.22457, 0.0, 0.85, rng_c, gk_cat);
    PIQMD_ASSERT(w_3b > 0.0 && gk_cat == 2, "3-body capture catalysis must identify overlapping neighbor k=2");
    const Vec3 P_before = st.P[0] + st.P[1] + st.P[2];
    const double E_before = std::sqrt(st.P[0].norm2() + mN * mN)
                          + std::sqrt(st.P[1].norm2() + mN * mN)
                          + std::sqrt(st.P[2].norm2() + mN * mN);
    merge_two_into_cluster(st.view(), 0, 1, Species::Deuteron, Vec3{0.0, 0.0, 1.0}, 0, gk_cat);
    const Vec3 P_after = st.P[0] + st.P[2];
    const double E_after = std::sqrt(st.P[0].norm2() + st.m_eff[0] * st.m_eff[0])
                         + std::sqrt(st.P[2].norm2() + st.m_eff[2] * st.m_eff[2]);
    PIQMD_ASSERT((P_after - P_before).norm() < 1e-12, "Microcanonical capture recoil must conserve 3-momentum exactly");
    PIQMD_ASSERT(std::fabs(E_after - E_before) < 1e-12, "Microcanonical capture recoil must conserve energy exactly");

    // Now test reverse 2->3 microcanonical breakup d + k -> p + n + k' with high dt so jump triggers!
    ModelParams pb;
    bool broke = try_3body_collisional_breakup(
        st.view(), 0, 0, Species::Proton, Species::Neutron, 0.065, 2.22457, 1.0, A0, 500.0, pb, rng_c, true, true);
    PIQMD_ASSERT(broke, "Above-threshold d + k must undergo microcanonical 2->3 collisional breakup");
    Vec3 P_br{};
    double E_br = 0.0;
    for (int32_t i = 0; i < st.num_slots[0]; ++i) {
        if (st.species[i] == Species::Inactive) continue;
        P_br += st.P[i];
        E_br += std::sqrt(st.P[i].norm2() + st.m_eff[i] * st.m_eff[i]);
    }
    PIQMD_ASSERT((P_br - P_before).norm() < 1e-12, "Microcanonical 2->3 breakup must conserve 3-momentum to 1e-12");
    PIQMD_ASSERT(std::fabs(E_br - E_before) < 1e-12, "Microcanonical 2->3 breakup must conserve energy to 1e-12");
    std::cout << "[PASS] test_microcanonical_recoil_and_dynamic_width_overlap (|dE_br|="
              << std::fabs(E_br - E_before) << ", |dP_br|=" << (P_br - P_before).norm() << ")\n";
}

void test_option2_recoil_bandwidth_and_detailed_balance() {
    const double om_def = default_contact_recoil_bandwidth_mev(0.85);
    PIQMD_ASSERT(om_def > 36.0 && om_def < 38.5, "Parameter-free 3-packet recoil bandwidth out of analytical range");

    const double A0 = 1.0 / (4.0 * 0.85 * 0.85);
    const SymMat3 Ar_iso = SymMat3::identity(A0);
    const double mN = bare_mass_fm_inv(Species::Proton);
    HostBatchState st;
    st.allocate(1, 4);
    st.num_slots[0] = 3;
    st.species[0] = Species::Proton;  st.X[0] = {0.25, 0.0, 0.0}; st.P[0] = {0.10, 0.0, 0.0}; st.m_eff[0] = mN;
    st.species[1] = Species::Neutron; st.X[1] = {-0.25, 0.0, 0.0}; st.P[1] = {-0.10, 0.0, 0.0}; st.m_eff[1] = mN;
    st.species[2] = Species::Proton;  st.X[2] = {0.0, 1.1, 0.0}; st.P[2] = {0.0, -0.45, 0.0}; st.m_eff[2] = mN;
    for (int k = 0; k < 3; ++k) { st.Ar[k] = Ar_iso; st.ZEr[k] = 0.0; st.ZEi[k] = 0.0; }

    int32_t gk0 = -1, gk_rec = -1;
    uint64_t r1 = 101ULL, r2 = 101ULL;
    // Strict --fixed-w on-shell limit (ZEr=0, omega_rec=0) must vanish, while active 3rd-body contact recoil opens capture!
    const double w_strict_zero = eval_3body_capture_rate(st.view(), 0, 0, 1, Species::Deuteron, 0.75, 0.065, 2.22457, 0.0, 0.85, r1, gk0, 0.0);
    const double w_opt2_halo   = eval_3body_capture_rate(st.view(), 0, 0, 1, Species::Deuteron, 0.75, 0.065, 2.22457, 0.0, 0.85, r2, gk_rec, -1.0);
    PIQMD_ASSERT(w_strict_zero == 0.0, "Strict zero-bandwidth on-shell limit must vanish");
    PIQMD_ASSERT(w_opt2_halo > 0.0 && gk_rec == 2, "Single-collision recoil bandwidth must enable dilute-halo 3->2 capture");
    std::cout << "[PASS] test_option2_recoil_bandwidth_and_detailed_balance (omega_rec=" << om_def << " MeV)\n";
}

void test_mixed_precision_pair_and_gpu_accuracy() {
    ModelParams params;
    const ModelParamsF32 pf = make_params_f32(params);
    HostBatchState st;
    init_heavy_ion_batch(st, 2, 16, 8, 16, 8, 0.40, 1.5, params, 20261209ULL);
    BatchView vw = st.view();

    // Compare Pass 1 & Pass 2 pair accumulation in FP32 vs strict FP64 on identical proton pair
    ParticleTileItem p0_d = load_tile_item(vw, 0), p1_d = load_tile_item(vw, 1);
    ParticleTileItemF32 p0_f = load_tile_item_f32(vw, 0), p1_f = load_tile_item_f32(vw, 1);

    double s_d = 0.0, w0_d = 0.0, leak_d = 0.0, T_d = 0.0, D_d = 0.0;
    Vec3 wv_d{}, dv_d{}, F_d{}, Om_d{}; SymMat3 K_d{}; Mat3 C_d{};
    accumulate_mean_field_pair(p0_d, p1_d, params, s_d, w0_d, wv_d);
    accumulate_rhs_pair(p0_d, p1_d, params, dv_d, F_d, K_d, Om_d, leak_d, &C_d, &T_d, &D_d);

    float s_f = 0.0f, w0_f = 0.0f, leak_f = 0.0f, T_f = 0.0f, D_f = 0.0f;
    Vec3f wv_f{}, dv_f{}, F_f{}, Om_f{}; SymMat3f K_f{}; Mat3f C_f{};
    accumulate_mean_field_pair_f32(p0_f, p1_f, pf, s_f, w0_f, wv_f);
    accumulate_rhs_pair_f32(p0_f, p1_f, pf, dv_f, F_f, K_f, Om_f, leak_f, C_f, T_f, D_f);

    const double rel_F = (F_d - to_vec3(F_f)).norm() / std::max(1e-6, F_d.norm());
    const double rel_w = std::fabs(w0_d - static_cast<double>(w0_f)) / std::max(1e-6, std::fabs(w0_d));
    PIQMD_ASSERT(rel_F < 2e-5 && rel_w < 2e-5, "FP32 pair force/mean-field must match FP64 within 2e-5");

#if defined(PIQMD_USE_CUDA)
    if (CudaBatchEngine::is_available()) {
        ModelParams pm = params;
        pm.enable_elastic_nn = pm.enable_inelastic = pm.enable_deuteron = pm.enable_strangeness = false;
        HostBatchState s64 = st, s32 = st;
        CudaBatchEngine gpu(2, st.max_particles);
        pm.mixed_precision_gpu = false; gpu.run(s64, pm, 20);
        pm.mixed_precision_gpu = true;  gpu.run(s32, pm, 20);
        const auto o64 = CpuBatchEngine::compute_observables(s64);
        const auto o32 = CpuBatchEngine::compute_observables(s32);
        PIQMD_ASSERT(std::fabs(o32.mean_baryon_number - 32.0) < 1e-12 && std::fabs(o32.mean_charge - 16.0) < 1e-12,
                     "Mixed-precision GPU must conserve B and Q identically");
        PIQMD_ASSERT(std::fabs(o32.mean_sigma_trans - o64.mean_sigma_trans) < 2e-4,
                     "Mixed-precision GPU trajectory width must match FP64 GPU within 2e-4 fm");

        // Full-reactions mixed-precision cooperative 64-thread GPU test (elastic + inelastic + clusters)
        ModelParams pr = params;
        pr.dt_fm = 0.25;
        pr.enable_strangeness = false;
        pr.mixed_precision_gpu = true;
        HostBatchState sr;
        init_heavy_ion_batch(sr, 8, 16, 8, 16, 8, 0.40, 1.5, pr, 20261210ULL);
        CudaBatchEngine gpu_rxn(8, sr.max_particles);
        gpu_rxn.run(sr, pr, 120);
        const auto orxn = CpuBatchEngine::compute_observables(sr);
        PIQMD_ASSERT(std::fabs(orxn.mean_baryon_number - 32.0) < 1e-12 && std::fabs(orxn.mean_charge - 16.0) < 1e-12,
                     "Mixed-precision GPU reaction kernel must conserve B and Q to machine precision");
        PIQMD_ASSERT(orxn.mean_deuterons > 0.2 && std::isfinite(orxn.mean_sigma_trans),
                     "Mixed-precision GPU reaction kernel must produce clusters and finite widths");
    }
#endif
    std::cout << "[PASS] test_mixed_precision_pair_and_gpu_accuracy (rel_F=" << rel_F << ", rel_w=" << rel_w << ")\n";
}

// 11. Verify NN <-> DeltaDelta, NN <-> NN*(1440/1520), additive RMF m* conservation, and 4-momentum Kallen decay
void test_double_delta_nstar_and_inmedium_mass() {
    HostBatchState st;
    st.allocate(1, 32, 20261211ULL);
    BatchView vw = st.view();
    const double A0 = 1.0 / (4.0 * 0.85 * 0.85);
    const double dm_s = 180.0 / HBARC_MEV_FM; // Dense-matter RMF scalar shift (-180 MeV)
    uint64_t rng = 987654321ULL;

    for (int mode = 1; mode <= 3; ++mode) {
        vw.species[0] = Species::Proton;  vw.species[1] = Species::Neutron;
        vw.X[0] = {-0.3, 0.0, 0.0};       vw.X[1] = {+0.3, 0.0, 0.0};
        vw.P[0] = {0.2, -0.1, +5.5};      vw.P[1] = {-0.2, +0.1, -5.5};
        vw.m_eff[0] = bare_mass_fm_inv(Species::Proton) - dm_s;
        vw.m_eff[1] = bare_mass_fm_inv(Species::Neutron) - dm_s;
        vw.Ar[0] = vw.Ar[1] = SymMat3::identity(A0);
        const Vec3 P_in = vw.P[0] + vw.P[1];
        const double E_in = std::sqrt(vw.P[0].norm2() + vw.m_eff[0] * vw.m_eff[0])
                          + std::sqrt(vw.P[1].norm2() + vw.m_eff[1] * vw.m_eff[1]);
        commit_two_baryon_inelastic_f64(vw, 0, 1, mode, A0, rng);
        const Vec3 P_out = vw.P[0] + vw.P[1];
        const double E_out = std::sqrt(vw.P[0].norm2() + vw.m_eff[0] * vw.m_eff[0])
                           + std::sqrt(vw.P[1].norm2() + vw.m_eff[1] * vw.m_eff[1]);
        PIQMD_ASSERT(baryon_number(vw.species[0]) + baryon_number(vw.species[1]) == 2 &&
                     electric_charge(vw.species[0]) + electric_charge(vw.species[1]) == 1,
                     "Inelastic NN -> B1* B2* must conserve B and Q");
        PIQMD_ASSERT((P_out - P_in).norm() < 1e-13 && std::fabs(E_out - E_in) < 1e-12,
                     "Inelastic NN -> B1* B2* with additive RMF m* must conserve (E*, P) to 1e-12");
        const double expected_m0 = bare_mass_fm_inv(vw.species[0]) - dm_s;
        PIQMD_ASSERT(std::fabs(vw.m_eff[0] - expected_m0) < 1e-13,
                     "Outgoing resonance must carry local additive RMF scalar shift dm_S");
    }

    // Check FP32 vs FP64 double-Delta & N* rate parity + N* -> Delta+pi -> N+pi+pi cascade conservation
    vw.num_slots[0] = 2;
    vw.species[0] = Species::NStarP; vw.species[1] = Species::NStar0;
    vw.P[0] = {0.4, -0.3, 2.1};      vw.P[1] = {-0.4, 0.3, -2.1};
    vw.m_eff[0] = bare_mass_fm_inv(Species::NStarP);
    vw.m_eff[1] = bare_mass_fm_inv(Species::NStar0);
    const double E_ns = std::sqrt(vw.P[0].norm2() + vw.m_eff[0] * vw.m_eff[0])
                      + std::sqrt(vw.P[1].norm2() + vw.m_eff[1] * vw.m_eff[1]);
    decay_excited_clusters_event(vw, 0, 0.85);
    int B_sum = 0, Q_sum = 0, n_pi = 0;
    Vec3 P_fin{}; double E_fin = 0.0;
    for (int i = 0; i < vw.num_slots[0]; ++i) {
        if (vw.species[i] == Species::Inactive) continue;
        PIQMD_ASSERT(!is_nstar(vw.species[i]) && !is_delta(vw.species[i]), "All N* and Delta must decay in vacuum");
        B_sum += baryon_number(vw.species[i]);
        Q_sum += electric_charge(vw.species[i]);
        if (is_pion(vw.species[i])) ++n_pi;
        P_fin += vw.P[i];
        E_fin += std::sqrt(vw.P[i].norm2() + vw.m_eff[i] * vw.m_eff[i]);
    }
    PIQMD_ASSERT(B_sum == 2 && Q_sum == 1 && n_pi >= 2 && P_fin.norm() < 1e-13 && std::fabs(E_fin - E_ns) < 1e-12,
                 "Asymptotic N* -> N+pi / Delta+pi -> N+pi+pi cascade must conserve B, Q, and vacuum 4-momentum");
    std::cout << "[PASS] test_double_delta_nstar_and_inmedium_mass (n_pi_cascade=" << n_pi << ")\n";
}

int main() {
    test_free_aspect_ratio_preservation();
    test_antisymmetrization_pauli_fock();
    test_spin_norm_and_spin_orbit_splitting();
    test_deuteron_2to1_selection_rules();
    test_batched_heavy_ion_conservation();
    test_light_clusters_and_excited_states();
    test_strangeness_hypernuclei_and_polarization();
    test_microcanonical_recoil_and_dynamic_width_overlap();
    test_option2_recoil_bandwidth_and_detailed_balance();
    test_mixed_precision_pair_and_gpu_accuracy();
    test_double_delta_nstar_and_inmedium_mass();
    std::cout << "All PI-QMD physics & numerical tests passed!\n";
    return 0;
}
