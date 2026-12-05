#pragma once

#include "dynqmd/config.hpp"
#include "dynqmd/mat3.hpp"
#include "dynqmd/state.hpp"

namespace dynqmd {

// Deterministic SplitMix64 uniform PRNG on [0, 1) usable on both CPU and CUDA
DYNQMD_HD double rng_uniform(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

DYNQMD_HD Vec3 rng_isotropic_unit(uint64_t& state) {
    const double cos_th = 2.0 * rng_uniform(state) - 1.0;
    const double sin_th = std::sqrt(1.0 - cos_th * cos_th > 0.0 ? 1.0 - cos_th * cos_th : 0.0);
    const double phi = 2.0 * PI * rng_uniform(state);
    return {sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th};
}

DYNQMD_HD bool is_nucleon(Species s) {
    return s == Species::Proton || s == Species::Neutron;
}

DYNQMD_HD bool is_delta(Species s) {
    return s == Species::DeltaPP || s == Species::DeltaP ||
           s == Species::Delta0  || s == Species::DeltaM;
}

DYNQMD_HD bool is_pion(Species s) {
    return s == Species::PionP || s == Species::Pion0 || s == Species::PionM;
}

DYNQMD_HD int32_t find_free_slot(const BatchView& st, int32_t b) {
    int32_t n = st.num_slots[b];
    for (int32_t i = 0; i < n; ++i) {
        if (st.species[st.idx(b, i)] == Species::Inactive) return i;
    }
    if (n < st.max_particles) {
        st.num_slots[b] = n + 1;
        return n;
    }
    return -1;
}

// Compute spin-weighted 2->1 deuteron coalescence probability (Eqs. 76 & 82 of paper)
DYNQMD_HD double deuteron_2to1_prob(
    const Vec3& r_pn, const Vec3& q_pn,
    const Vec3& spin_p, const Vec3& spin_n,
    double m_eff_N, double sigma0_fm, double sigma_E_mev)
{
    if (sigma_E_mev <= 0.05) return 0.0;
    const double E_B_fm = 2.22457 / HBARC_MEV_FM;
    const double sigE_fm = sigma_E_mev / HBARC_MEV_FM;
    const double dE = (q_pn.norm2() / m_eff_N) + E_B_fm;
    const double e_arg = 0.5 * (dE * dE) / (sigE_fm * sigE_fm);
    if (e_arg > 55.0) return 0.0;

    // Spin-triplet S=1 projection factor W_spin = (3 + zeta_p . zeta_n) / 4
    double W_spin = 0.25 * (3.0 + spin_p.dot(spin_n));
    if (W_spin < 0.0) W_spin = 0.0;
    if (W_spin > 1.0) W_spin = 1.0;

    // Spatial-momentum Gaussian deuteron overlap (r_rms ~ 1.96 fm -> A_d,rel = 0.065 fm^-2)
    const double A0 = 1.0 / (4.0 * sigma0_fm * sigma0_fm);
    const double Ad_rel = 0.065;
    const double denom = 0.5 * A0 + Ad_rel;
    const double pref = std::pow((2.0 * A0 * Ad_rel) / (denom * denom), 1.5);
    const double sp_arg = (A0 * Ad_rel / denom) * r_pn.norm2() + q_pn.norm2() / (2.0 * denom);
    if (sp_arg > 55.0) return 0.0;

    const double W_sp = pref * std::exp(-sp_arg);
    const double tau_int = 1.5; // [fm/c] characteristic worldline interaction time
    const double st = sigE_fm * tau_int;
    const double W_time = (2.0 * st) / (1.0 + st * st);
    return W_spin * W_sp * W_time * std::exp(-e_arg);
}

// Per-event stochastic step: Delta <-> N+pi, NN <-> NDelta, and 2<->1 p+n <-> d
DYNQMD_HD void run_event_reactions(
    const BatchView& st, int32_t b, const ModelParams& params)
{
    uint64_t& rng = st.rng_state[b];
    const double dt = params.dt_fm;
    const double A0 = 1.0 / (4.0 * params.sigma0_fm * params.sigma0_fm);
    const int32_t n_cur = st.num_slots[b];

    // 1. Single-particle decays: Delta -> N + pi and medium-induced d -> p + n breakup
    for (int32_t i = 0; i < n_cur; ++i) {
        const int32_t gi = st.idx(b, i);
        const Species si = st.species[gi];
        if (params.enable_inelastic && is_delta(si)) {
            const double Gamma_delta = 118.0 / HBARC_MEV_FM;
            const double m_i = st.m_eff[gi];
            const double E_i = std::sqrt(st.P[gi].norm2() + m_i * m_i);
            const double p_dec = 1.0 - std::exp(-Gamma_delta * (m_i / E_i) * dt);
            if (rng_uniform(rng) < p_dec) {
                const int32_t slot_pi = find_free_slot(st, b);
                if (slot_pi >= 0) {
                    const int32_t gpi = st.idx(b, slot_pi);
                    Species sN = Species::Proton, sPi = Species::Pion0;
                    const int32_t Q = electric_charge(si);
                    if (Q == 2)      { sN = Species::Proton;  sPi = Species::PionP; }
                    else if (Q == 1) { if (rng_uniform(rng) < 0.667) { sN = Species::Proton; sPi = Species::Pion0; } else { sN = Species::Neutron; sPi = Species::PionP; } }
                    else if (Q == 0) { if (rng_uniform(rng) < 0.667) { sN = Species::Neutron; sPi = Species::Pion0; } else { sN = Species::Proton; sPi = Species::PionM; } }
                    else             { sN = Species::Neutron; sPi = Species::PionM; }

                    const Vec3 P_delta = st.P[gi];
                    const Vec3 q_dir = rng_isotropic_unit(rng) * (227.0 / HBARC_MEV_FM);
                    st.species[gi] = sN;
                    st.P[gi] = P_delta * 0.82 - q_dir;
                    st.m_eff[gi] = bare_mass_fm_inv(sN);

                    st.species[gpi] = sPi;
                    st.X[gpi] = st.X[gi];
                    st.P[gpi] = P_delta - st.P[gi];
                    st.Ar[gpi] = SymMat3::identity(A0);
                    st.Ai[gpi] = {};
                    st.spin[gpi] = {};
                    st.m_eff[gpi] = bare_mass_fm_inv(sPi);
                    st.omega0[gpi] = 0.0;
                    st.omega_vec[gpi] = {};
                }
            }
        } else if (params.enable_deuteron && si == Species::Deuteron && params.sigma_E_mev > 0.1) {
            // Detailed-balance reverse breakup d -> p + n governed by same exp(-E_B^2 / 2 sigma_E^2)!
            const double E_B_mev = 2.22457;
            const double sigE = params.sigma_E_mev;
            const double rate_br = (0.045 * sigE / HBARC_MEV_FM) * std::exp(-0.5 * (E_B_mev * E_B_mev) / (sigE * sigE));
            if (rng_uniform(rng) < (1.0 - std::exp(-rate_br * dt))) {
                const int32_t slot_n = find_free_slot(st, b);
                if (slot_n >= 0) {
                    const int32_t gn = st.idx(b, slot_n);
                    const Vec3 P_d = st.P[gi];
                    const Vec3 X_d = st.X[gi];
                    const Vec3 spin_d = st.spin[gi];
                    const Vec3 dr = rng_isotropic_unit(rng) * 0.95;
                    const Vec3 dq = rng_isotropic_unit(rng) * (0.35 * std::sqrt(sigE / HBARC_MEV_FM * bare_mass_fm_inv(Species::Proton)));

                    st.species[gi] = Species::Proton;
                    st.X[gi] = X_d + dr;
                    st.P[gi] = P_d * 0.5 + dq;
                    st.Ar[gi] = SymMat3::identity(A0);
                    st.Ai[gi] = {};
                    st.spin[gi] = spin_d;
                    st.m_eff[gi] = bare_mass_fm_inv(Species::Proton);

                    st.species[gn] = Species::Neutron;
                    st.X[gn] = X_d - dr;
                    st.P[gn] = P_d * 0.5 - dq;
                    st.Ar[gn] = SymMat3::identity(A0);
                    st.Ai[gn] = {};
                    st.spin[gn] = spin_d;
                    st.m_eff[gn] = bare_mass_fm_inv(Species::Neutron);
                }
            }
        }
    }

    // 2. Binary reactions: p + n -> d (2->1 smeared energy) and N + N <-> N + Delta
    const int32_t n_pairs = st.num_slots[b];
    for (int32_t i = 0; i < n_pairs; ++i) {
        const int32_t gi = st.idx(b, i);
        const Species si = st.species[gi];
        if (si == Species::Inactive) continue;

        for (int32_t j = i + 1; j < n_pairs; ++j) {
            const int32_t gj = st.idx(b, j);
            const Species sj = st.species[gj];
            if (sj == Species::Inactive) continue;

            const Vec3 R = st.X[gi] - st.X[gj];
            const double R2 = R.norm2();
            if (R2 > 14.0) continue;

            // (a) Spin-projected 2 -> 1 deuteron coalescence p + n -> d
            if (params.enable_deuteron &&
                ((si == Species::Proton && sj == Species::Neutron) ||
                 (si == Species::Neutron && sj == Species::Proton)))
            {
                const Vec3 q_rel = (st.P[gi] - st.P[gj]) * 0.5;
                const double m_avg = 0.5 * (st.m_eff[gi] + st.m_eff[gj]);
                const double prob = deuteron_2to1_prob(
                    R, q_rel, st.spin[gi], st.spin[gj], m_avg, params.sigma0_fm, params.sigma_E_mev);
                if (rng_uniform(rng) < prob * (dt / 1.0)) {
                    st.species[gi] = Species::Deuteron;
                    st.X[gi] = (st.X[gi] + st.X[gj]) * 0.5;
                    st.P[gi] = st.P[gi] + st.P[gj];
                    st.Ar[gi] = (st.Ar[gi] + st.Ar[gj]) * 0.5;
                    st.Ai[gi] = (st.Ai[gi] + st.Ai[gj]) * 0.5;
                    Vec3 s_sum = (st.spin[gi] + st.spin[gj]) * 0.5;
                    if (s_sum.norm2() > 1.0) s_sum = s_sum * (1.0 / s_sum.norm());
                    st.spin[gi] = s_sum;
                    st.m_eff[gi] = bare_mass_fm_inv(Species::Deuteron);
                    st.species[gj] = Species::Inactive;
                    break;
                }
            }

            // (b) Unitarized Gaussian wave-packet N + N -> N + Delta(1232)
            if (params.enable_inelastic && is_nucleon(si) && is_nucleon(sj)) {
                const double Ei = std::sqrt(st.P[gi].norm2() + st.m_eff[gi] * st.m_eff[gi]);
                const double Ej = std::sqrt(st.P[gj].norm2() + st.m_eff[gj] * st.m_eff[gj]);
                const Vec3 P_tot = st.P[gi] + st.P[gj];
                const double s_inv = (Ei + Ej) * (Ei + Ej) - P_tot.norm2();
                const double sqrt_s_mev = (s_inv > 0.0 ? std::sqrt(s_inv) : 0.0) * HBARC_MEV_FM;
                // Gaussian wave-packet smeared threshold (~2040 MeV vs sharp 2171 MeV)
                if (sqrt_s_mev > 2040.0) {
                    const double x_th = (sqrt_s_mev - 2040.0) / 180.0;
                    const double w_ov = std::exp(-0.5 * A0 * R2) * (x_th * x_th / (1.0 + x_th * x_th));
                    const double P_inel = (0.45 * w_ov) / (1.0 + 0.45 * w_ov);
                    if (rng_uniform(rng) < P_inel * (dt / 0.8)) {
                        const int32_t Qtot = electric_charge(si) + electric_charge(sj);
                        if (Qtot == 2)      { st.species[gi] = Species::Neutron; st.species[gj] = Species::DeltaPP; }
                        else if (Qtot == 1) { st.species[gi] = Species::Proton;  st.species[gj] = Species::Delta0; }
                        else                { st.species[gi] = Species::Proton;  st.species[gj] = Species::DeltaM; }
                        st.m_eff[gi] = bare_mass_fm_inv(st.species[gi]);
                        st.m_eff[gj] = bare_mass_fm_inv(st.species[gj]);
                        break;
                    }
                }
            }
        }
    }
}

} // namespace dynqmd
