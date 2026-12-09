#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define PIQMD_HD __host__ __device__ __forceinline__
#define PIQMD_DEVICE __device__ __forceinline__
#else
#define PIQMD_HD inline
#define PIQMD_DEVICE inline
#endif

namespace piqmd {

constexpr double HBARC_MEV_FM = 197.3269804;
constexpr double PI = 3.14159265358979323846;

// Hadron and composite cluster worldline species
enum class Species : int32_t {
    Inactive = 0,
    Proton   = 1,
    Neutron  = 2,
    DeltaPP  = 3,
    DeltaP   = 4,
    Delta0   = 5,
    DeltaM   = 6,
    PionP    = 7,
    Pion0       = 8,
    PionM       = 9,
    Deuteron    = 10,
    Triton      = 11,
    Helium3     = 12,
    Helium4     = 13,
    Helium4Star = 14, // Excited 4He* (~21.0 MeV, Gamma=0.84 MeV -> t+p, 3He+n)
    Helium5     = 15, // Unbound 5He(3/2-) (+0.80 MeV above 4He+n, Gamma=0.65 MeV)
    Lithium5    = 16, // Unbound 5Li(3/2-) (+1.97 MeV above 4He+p, Gamma=1.23 MeV)
    Lambda      = 17, // Neutral hyperon Lambda (+ Sigma0 electromagnetic feed-down, S=-1)
    KaonP       = 18, // Associated K+ meson (S=+1, Q=+1)
    Kaon0       = 19, // Associated K0 meson (S=+1, Q=0; K0_S = 1/2 K0)
    Hypertriton = 20, // Bound 3_Lambda H = d + Lambda (J=1/2+, B_Lambda = 0.25 MeV)
    HyperH4     = 21, // Bound 4_Lambda H = t + Lambda (0+ & 1+ bound doublet, B_Lambda = 2.12 MeV)
    HyperHe4    = 22, // Bound 4_Lambda He = 3He + Lambda (0+ & 1+ bound doublet, B_Lambda = 2.39 MeV)
    NStarP      = 23, // Higher I=1/2 nucleon resonance N*(1440)+ (B=1, Q=+1, -> N+pi / Delta+pi)
    NStar0      = 24  // Higher I=1/2 nucleon resonance N*(1440)0 (B=1, Q=0,  -> N+pi / Delta+pi)
};

PIQMD_HD int32_t baryon_number(Species s) {
    switch (s) {
        case Species::Proton:
        case Species::Neutron:
        case Species::DeltaPP:
        case Species::DeltaP:
        case Species::Delta0:
        case Species::DeltaM:
        case Species::NStarP:
        case Species::NStar0:
        case Species::Lambda:
            return 1;
        case Species::Deuteron:
            return 2;
        case Species::Triton:
        case Species::Helium3:
        case Species::Hypertriton:
            return 3;
        case Species::Helium4:
        case Species::Helium4Star:
        case Species::HyperH4:
        case Species::HyperHe4:
            return 4;
        case Species::Helium5:
        case Species::Lithium5:
            return 5;
        default:
            return 0;
    }
}

PIQMD_HD int32_t electric_charge(Species s) {
    switch (s) {
        case Species::Lithium5:    return +3;
        case Species::DeltaPP:
        case Species::Helium3:
        case Species::Helium4:
        case Species::Helium4Star:
        case Species::Helium5:
        case Species::HyperHe4:    return +2;
        case Species::Proton:
        case Species::DeltaP:
        case Species::NStarP:
        case Species::PionP:
        case Species::KaonP:
        case Species::Deuteron:
        case Species::Triton:
        case Species::Hypertriton:
        case Species::HyperH4:     return +1;
        case Species::DeltaM:
        case Species::PionM:       return -1;
        default:                   return 0;
    }
}

PIQMD_HD double bare_mass_fm_inv(Species s) {
    switch (s) {
        case Species::Proton:
        case Species::Neutron:     return 938.918 / HBARC_MEV_FM;
        case Species::DeltaPP:
        case Species::DeltaP:
        case Species::Delta0:
        case Species::DeltaM:      return 1232.0 / HBARC_MEV_FM;
        case Species::NStarP:
        case Species::NStar0:      return 1480.0 / HBARC_MEV_FM; // Effective N*(1440/1520) I=1/2 doublet
        case Species::PionP:
        case Species::Pion0:
        case Species::PionM:       return 138.04 / HBARC_MEV_FM;
        case Species::Deuteron:    return (2.0 * 938.918 - 2.22457) / HBARC_MEV_FM;
        case Species::Triton:      return (3.0 * 938.918 - 8.4818) / HBARC_MEV_FM;
        case Species::Helium3:     return (3.0 * 938.918 - 7.7180) / HBARC_MEV_FM;
        case Species::Helium4:     return (4.0 * 938.918 - 28.2957) / HBARC_MEV_FM;
        case Species::Helium4Star: return (4.0 * 938.918 - 7.2860) / HBARC_MEV_FM;
        case Species::Helium5:     return (5.0 * 938.918 - 27.4980) / HBARC_MEV_FM;
        case Species::Lithium5:    return (5.0 * 938.918 - 26.3310) / HBARC_MEV_FM;
        case Species::Lambda:      return 1115.683 / HBARC_MEV_FM;
        case Species::KaonP:       return 493.677 / HBARC_MEV_FM;
        case Species::Kaon0:       return 497.611 / HBARC_MEV_FM;
        case Species::Hypertriton: return (2.0 * 938.918 - 2.22457 + 1115.683 - 0.25) / HBARC_MEV_FM;
        case Species::HyperH4:     return (3.0 * 938.918 - 8.4818 + 1115.683 - 2.12) / HBARC_MEV_FM;
        case Species::HyperHe4:    return (3.0 * 938.918 - 7.7180 + 1115.683 - 2.39) / HBARC_MEV_FM;
        default:                   return 938.918 / HBARC_MEV_FM;
    }
}

PIQMD_HD int32_t strangeness_number(Species s) {
    switch (s) {
        case Species::KaonP:
        case Species::Kaon0:       return +1;
        case Species::Lambda:
        case Species::Hypertriton:
        case Species::HyperH4:
        case Species::HyperHe4:    return -1;
        default:                   return 0;
    }
}

// SU(6) light-quark RMF coupling weight: 1 per nucleon (uud/udd), 2/3 per Lambda (uds -> U_Lambda(n0) ~ -30 MeV)
PIQMD_HD double rmf_coupling_weight(Species s) {
    const int32_t B = baryon_number(s);
    if (B <= 0) return 0.0;
    const int32_t S = strangeness_number(s);
    return (S < 0) ? (static_cast<double>(B) - 0.3333333333333333) : static_cast<double>(B);
}

struct ModelParams {
    double dt_fm          = 0.10;   // RK4 time step [fm/c]
    double sigma0_fm      = 0.85;   // Rest-frame nucleon RMS width [fm]
    double m_sigma_mev    = 550.0;  // Scalar sigma mass [MeV]
    double m_omega_mev    = 783.0;  // Vector omega mass [MeV]
    double V_sigma_mev    = 145.0;  // Two-body scalar coupling strength [MeV]
    double mu_sigma_fm2   = 0.30;   // Scalar Gaussian range [fm^-2]
    double V_omega_mev    = 210.0;  // Two-body vector coupling strength [MeV]
    double mu_omega_fm2   = 0.72;   // Vector Gaussian range [fm^-2]
    double lambda_ff_gev  = 2.05;   // Covariant meson-nucleon vertex cutoff [GeV]
    double c_screen_fm3   = 2.00;   // HS scalar screening calibrated to K0 ~ 230 MeV saturation EoS
    bool dynamic_widths   = true;   // Evolve 3x3 spatial width A_i(t) (Ar, Ai, dv_disp)
    bool dynamic_energy_widths = true; // Evolve off-shell energy-time width Z_{E,i}(t)
    double omega_rec_mev  = -1.0;   // Single-collision contact recoil bandwidth [MeV] (<0: parameter-free sqrt(3)*3*A0/(2*mN))
    bool enable_rmf       = true;   // Relativistic sigma-omega worldline interactions
    bool enable_coulomb   = true;   // Smeared Gaussian Coulomb repulsion between charged hadrons
    bool enable_hs_nlo    = true;   // Include -laplacian/m_M^2 Hubbard-Stratonovich NLO
    bool enable_antisym   = true;   // Include Pauli kinetic + Gaussian Fock exchange
    bool enable_spin      = true;   // Evolve spin precession + coherent sigma+omega_0 L.S
    bool enable_elastic_nn = true;  // Pauli-blocked short-range hard-core NN->NN scattering
    bool enable_inelastic = true;   // Enable NN<->NDelta and Delta<->Npi transitions
    bool enable_deuteron  = true;   // Enable bath-free dynamic-width 1+2+k <-> d+k' coalescence
    bool enable_light_clusters = true; // Enable t, 3He, 4He, and excited 4He*/5He/5Li channels
    bool enable_strangeness = true; // Enable BB/piN -> BYK, Lambda spin-vorticity, and 3_Lambda H / 4_Lambda H/He
    int32_t strange_oversample = 1; // Weighted worldline oversampling M_s >= 1 (conserves weighted B, Q, S = 0!)
    double alpha_pauli    = 0.85;   // Slater-determinant Pauli shift coefficient in in-medium binding
    bool unpolarized_lambda_birth = false; // Initialize Lambda Bloch vector at 0 to test pure relaxation
    bool mixed_precision_gpu = true; // Evaluate O(N^2) GPU tiled pair forces in FP32, accumulate & integrate in FP64
};

} // namespace piqmd
