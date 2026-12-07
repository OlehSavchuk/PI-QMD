#pragma once

#include "piqmd/config.hpp"
#include "piqmd/mat3.hpp"
#include "piqmd/state.hpp"

namespace piqmd {

// Deterministic SplitMix64 uniform PRNG on [0, 1) usable on both CPU and CUDA
PIQMD_HD double rng_uniform(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

PIQMD_HD Vec3 rng_isotropic_unit(uint64_t& state) {
    const double cos_th = 2.0 * rng_uniform(state) - 1.0;
    const double sin_th = std::sqrt(1.0 - cos_th * cos_th > 0.0 ? 1.0 - cos_th * cos_th : 0.0);
    const double phi = 2.0 * PI * rng_uniform(state);
    return {sin_th * std::cos(phi), sin_th * std::sin(phi), cos_th};
}

PIQMD_HD bool is_nucleon(Species s) {
    return s == Species::Proton || s == Species::Neutron;
}

PIQMD_HD bool is_delta(Species s) {
    return s == Species::DeltaPP || s == Species::DeltaP ||
           s == Species::Delta0  || s == Species::DeltaM;
}

PIQMD_HD bool is_pion(Species s) {
    return s == Species::PionP || s == Species::Pion0 || s == Species::PionM;
}

PIQMD_HD int32_t find_free_slot(const BatchView& st, int32_t b) {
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

// Estimate local co-moving kinetic temperature T_eff [MeV] of surrounding baryons around X_c
PIQMD_HD double local_medium_temperature_mev(
    const BatchView& st, int32_t b, const Vec3& X_c, double A0)
{
    const int32_t n = st.num_slots[b];
    double w_sum = 0.0;
    Vec3 v_mean{};
    for (int32_t k = 0; k < n; ++k) {
        const int32_t gk = st.idx(b, k);
        const int32_t Bk = baryon_number(st.species[gk]);
        if (Bk <= 0) continue;
        const double d2 = (X_c - st.X[gk]).norm2();
        if (d2 > 16.0) continue;
        const double w = static_cast<double>(Bk) * std::exp(-0.5 * A0 * d2);
        w_sum += w;
        v_mean += st.P[gk] * (w / static_cast<double>(Bk));
    }
    if (w_sum <= 1e-6) return 25.0;
    v_mean = v_mean * (1.0 / w_sum);

    double p2_var = 0.0;
    for (int32_t k = 0; k < n; ++k) {
        const int32_t gk = st.idx(b, k);
        const int32_t Bk = baryon_number(st.species[gk]);
        if (Bk <= 0) continue;
        const double d2 = (X_c - st.X[gk]).norm2();
        if (d2 > 16.0) continue;
        const double w = static_cast<double>(Bk) * std::exp(-0.5 * A0 * d2);
        const Vec3 dp = st.P[gk] * (1.0 / static_cast<double>(Bk)) - v_mean;
        p2_var += w * dp.norm2();
    }
    p2_var /= w_sum;
    const double T_kin_mev = (p2_var * HBARC_MEV_FM * HBARC_MEV_FM) / (3.0 * 938.918);
    // Subtract cold Fermi zero-point baseline (~13 MeV) and clamp to physical hadronic range
    return std::min(140.0, std::max(14.0, T_kin_mev - 10.0));
}

// Screened O(lambda^2 rho_B) medium catalysis rate [fm^-1]: linear in rho_B -> 0, strictly 0 in vacuum!
PIQMD_HD double medium_catalysis_rate_fm(double rho_ratio) {
    if (rho_ratio <= 1e-5) return 0.0;
    return 0.25 * (rho_ratio / 0.22) / (1.0 + 0.55 * rho_ratio);
}

// KMS bath spectral weight S_KMS^{+-}(dE_mev; omega_c_mev, T_mev):
//   direction = +1 (2->1 emission into bath), -1 (1->2 absorption from bath)
//   Symmetric recoil envelope exp(-dE^2 / 2 omega_c^2) * min(1, exp(+-dE / T)):
//   peaks at co-moving soft transfer dE -> 0 and obeys S^+ / S^- = exp(+dE / T) everywhere!
PIQMD_HD double kms_bath_spectral_weight(
    double dE_mev, double omega_c_mev, double T_mev, double direction = +1.0)
{
    if (omega_c_mev <= 0.05) return 0.0;
    const double T_safe = (T_mev > 4.0) ? T_mev : 4.0;
    const double sym_env = 0.5 * (dE_mev * dE_mev) / (omega_c_mev * omega_c_mev);
    const double boltz = (direction * dE_mev < 0.0) ? (-direction * dE_mev / T_safe) : 0.0;
    const double arg = sym_env + boltz;
    return (arg < 55.0) ? std::exp(-arg) : 0.0;
}

// Compute spin-weighted 2->1 deuteron coalescence rate [fm^-1] with separated gamma_cat & KMS omega_c
PIQMD_HD double deuteron_2to1_prob(
    const Vec3& r_pn, const Vec3& q_pn,
    const Vec3& spin_p, const Vec3& spin_n,
    double m_eff_N, double sigma0_fm, double gamma_cat_fm,
    double omega_c_mev = 18.0, double T_mev = 60.0, double direction = +1.0)
{
    if (gamma_cat_fm <= 1e-9 || omega_c_mev <= 0.05) return 0.0;
    const double dE_mev = ((q_pn.norm2() / m_eff_N) * HBARC_MEV_FM) + 2.22457;
    const double S_kms = kms_bath_spectral_weight(dE_mev, omega_c_mev, T_mev, direction);
    if (S_kms <= 1e-18) return 0.0;

    // Spin-triplet S=1 projection factor W_spin = (3 + zeta_p . zeta_n) / 4
    double W_spin = 0.25 * (3.0 + spin_p.dot(spin_n));
    if (W_spin < 0.0) W_spin = 0.0;
    if (W_spin > 1.0) W_spin = 1.0;

    // Spatial-momentum conversion vertex form factor (matter radius r_d ~ 1.96 fm, r_pn = 2 r_d, core Ad = 0.065 fm^-2)
    const double A0 = 1.0 / (4.0 * sigma0_fm * sigma0_fm);
    const double Ad_rel = 0.065;
    const double denom = 0.5 * A0 + Ad_rel;
    const double pref = std::pow((2.0 * A0 * Ad_rel) / (denom * denom), 1.5);
    const double sp_arg = (A0 * Ad_rel / denom) * r_pn.norm2() + q_pn.norm2() / (2.0 * denom);
    if (sp_arg > 55.0) return 0.0;

    return W_spin * (pref * std::exp(-sp_arg)) * gamma_cat_fm * S_kms;
}

// Generalized unequal-mass Jacobi 2->1 transition rate [fm^-1] for d, t, 3He, 4He & excited resonances:
//   Separates O(lambda^2 rho_B) catalysis rate gamma_cat_fm from KMS bath bandwidth omega_c_mev!
PIQMD_HD double cluster_jacobi_2to1_prob(
    const Vec3& r_12, const Vec3& P1, const Vec3& P2,
    double m1, double m2, double W_spin, double A_int_fm2,
    double delta_B_mev, double gamma_res_mev,
    double sigma0_fm, double gamma_cat_fm,
    double omega_c_mev = 18.0, double T_mev = 60.0,
    int32_t B1_in = 0, int32_t B2_in = 0)
{
    if (gamma_cat_fm <= 1e-9 || W_spin <= 0.0) return 0.0;
    const double om_tot_mev = (gamma_res_mev > 0.01)
        ? std::sqrt(gamma_res_mev * gamma_res_mev + 100.0)
        : omega_c_mev;
    if (om_tot_mev <= 0.05) return 0.0;

    const double A0 = 1.0 / (4.0 * sigma0_fm * sigma0_fm);
    const double B1_est = (B1_in > 0) ? static_cast<double>(B1_in) : std::max(1.0, std::round(m1 / (938.918 / HBARC_MEV_FM)));
    const double B2_est = (B2_in > 0) ? static_cast<double>(B2_in) : std::max(1.0, std::round(m2 / (938.918 / HBARC_MEV_FM)));
    const double m_sum = m1 + m2;
    const double mu_12 = (m1 * m2) / m_sum;
    // Baryon-weighted Jacobi relative momentum cancels vector field B_a * omega_vec identically!
    const Vec3 q_12 = (P1 * B2_est - P2 * B1_est) * (1.0 / (B1_est + B2_est));
    const double dE_mev = ((q_12.norm2() / (2.0 * mu_12)) * HBARC_MEV_FM) + delta_B_mev;
    const double S_kms = kms_bath_spectral_weight(dE_mev, om_tot_mev, T_mev, +1.0);
    if (S_kms <= 1e-18) return 0.0;
    const double A_pkt_rel = ((B1_est * B2_est) / (B1_est + B2_est)) * A0;
    const double denom = A_pkt_rel + A_int_fm2;
    const double pref = std::pow((4.0 * A_pkt_rel * A_int_fm2) / (denom * denom), 1.5);
    const double sp_arg = (2.0 * A_pkt_rel * A_int_fm2 / denom) * r_12.norm2() + q_12.norm2() / (2.0 * denom);
    if (sp_arg > 55.0) return 0.0;

    return W_spin * (pref * std::exp(-sp_arg)) * gamma_cat_fm * S_kms;
}

PIQMD_HD void split_cluster_two_body(
    const BatchView& st, int32_t b, int32_t gi, int32_t slot2,
    Species s1, Species s2, double q_cm_fm, double A0, uint64_t& rng)
{
    const int32_t g2 = st.idx(b, slot2);
    const Vec3 P_tot = st.P[gi];
    const Vec3 X_cm  = st.X[gi];
    const double B1 = static_cast<double>(baryon_number(s1));
    const double B2 = static_cast<double>(baryon_number(s2));
    const double f1 = B1 / (B1 + B2);
    const Vec3 dr = rng_isotropic_unit(rng) * 0.85;
    const Vec3 dq = rng_isotropic_unit(rng) * q_cm_fm;

    st.species[gi] = s1;
    st.X[gi] = X_cm + dr * (1.0 - f1);
    st.P[gi] = P_tot * f1 + dq;
    st.Ar[gi] = SymMat3::identity(A0);
    st.Ai[gi] = {};
    st.spin[gi] = (baryon_number(s1) == 4) ? Vec3{} : rng_isotropic_unit(rng);
    st.m_eff[gi] = bare_mass_fm_inv(s1);

    st.species[g2] = s2;
    st.X[g2] = X_cm - dr * f1;
    st.P[g2] = P_tot * (1.0 - f1) - dq;
    st.Ar[g2] = SymMat3::identity(A0);
    st.Ai[g2] = {};
    st.spin[g2] = rng_isotropic_unit(rng);
    st.m_eff[g2] = bare_mass_fm_inv(s2);
    st.omega0[g2] = st.omega0[gi];
    st.omega_vec[g2] = st.omega_vec[gi];
    if (st.t_fo) {
        const double rloc = (st.omega0[gi] / 3.392) / 0.16;
        st.t_fo[gi] = st.t_fo[g2] = st.t_sim;
        st.rho_fo[gi] = st.rho_fo[g2] = rloc;
        st.from_res[gi] = st.from_res[g2] = 0;
    }
}

// Path-integral 3D tensor-Gaussian vertex overlap for NN <-> NDelta (Eqs. 69-71 of paper)
// Replaces geometric black-disk cross sections with <a'_3 a'_4 | K_tr(dt) | a_1 a_2>:
//   Sigma_tr = Sigma_i + Sigma_j + (1 / 2 mu_pi) I_3
PIQMD_HD double nn_ndelta_path_integral_rate(
    const Vec3& R, const SymMat3& Ar_i, const SymMat3& Ar_j,
    const Vec3& P_i, const Vec3& P_j, double m_eff_i, double m_eff_j, bool forward_excitation)
{
    const SymMat3 Sig_i = Ar_i.inv() * 0.25;
    const SymMat3 Sig_j = Ar_j.inv() * 0.25;
    const double mu_pi = 0.50; // Pion-exchange transition range ~ (m_pi / hbarc)^2 [fm^-2]
    const SymMat3 Sig_tr = Sig_i + Sig_j + SymMat3::identity(1.0 / (2.0 * mu_pi));
    const double detS = Sig_tr.det();
    if (detS <= 1e-24) return 0.0;

    const SymMat3 invS = Sig_tr.inv();
    const double quad = 0.5 * R.dot(invS.mul_vec(R));
    if (quad > 50.0) return 0.0;

    // Normalized 3D Gaussian spatial overlap W_sp(R, Sigma_i, Sigma_j) [fm^-3]
    const double W_sp = std::exp(-quad) / (std::pow(2.0 * PI, 1.5) * std::sqrt(detS));

    // Resonance spectral width Gamma_Delta + medium broadening, with canonical (m_i m_j / E_i E_j) & hadronic form factor!
    const double Ei = std::sqrt(P_i.norm2() + m_eff_i * m_eff_i);
    const double Ej = std::sqrt(P_j.norm2() + m_eff_j * m_eff_j);
    const double gamma_half = 0.5 * (118.0 / HBARC_MEV_FM);
    const double gamma_med_fm = 25.0 / HBARC_MEV_FM;
    const double sigE_tot = std::sqrt(gamma_half * gamma_half + gamma_med_fm * gamma_med_fm);

    const double s_inv = (Ei + Ej) * (Ei + Ej) - (P_i + P_j).norm2();
    const double sqrt_s = (s_inv > 0.0) ? std::sqrt(s_inv) : 0.0;
    const double m_pi_fm = 138.04 / HBARC_MEV_FM;
    // Enforce absolute N + N + pi kinematic threshold for forward Delta(1232) excitation
    if (forward_excitation && sqrt_s < m_eff_i + m_eff_j + m_pi_fm) return 0.0;
    const double dm_ND = (1232.0 - 938.918) / HBARC_MEV_FM;
    const double thresh = forward_excitation ? (m_eff_i + m_eff_j + dm_ND) : (m_eff_i + m_eff_j);

    // Canonical relativistic normalization + finite-size hadronic vertex form factor F_Lambda^2 (Lambda = 0.85 GeV)
    const double rel_norm = (m_eff_i * m_eff_j) / (Ei * Ej);
    const double p2_cm = std::max(0.0, 0.25 * s_inv - 0.25 * (m_eff_i + m_eff_j) * (m_eff_i + m_eff_j));
    const double lam2_fm = (850.0 / HBARC_MEV_FM) * (850.0 / HBARC_MEV_FM);
    const double ff_had = (lam2_fm / (lam2_fm + p2_cm));

    // Smooth spectral integral across resonance width
    const double x = (sqrt_s - thresh) / (1.41421356 * sigE_tot);
    if (x < -4.0) return 0.0;
    const double S_energy = 0.5 * std::erfc(-x);
    const double g_tr2 = forward_excitation ? 5.2 : 1.73; // Spin-isospin 16:4 reciprocity ratio
    return g_tr2 * rel_norm * ff_had * W_sp * S_energy;
}

// Sample outgoing 3-momenta (P'_3, P'_4) from the path-integral vertex overlap:
//   |<3,4|V_tr|1,2>|^2 ~ exp[-|p*_in - p*_out|^2 / (2(A0 + mu_pi))] * exp[-(E_out - E_in)^2 / 2 sigE^2]
PIQMD_HD void sample_two_body_out_momenta(
    Vec3& P_i, Vec3& P_j, double m_in_i, double m_in_j,
    double m_out_i, double m_out_j, double A0, uint64_t& rng)
{
    const double Ei = std::sqrt(P_i.norm2() + m_in_i * m_in_i);
    const double Ej = std::sqrt(P_j.norm2() + m_in_j * m_in_j);
    const Vec3 P_tot = P_i + P_j;
    const double E_tot = Ei + Ej;
    const double s = E_tot * E_tot - P_tot.norm2();
    if (s <= 1e-8) return;
    const double sqrt_s = std::sqrt(s);

    // Kallen two-body CM momentum magnitude paying/releasing the N-Delta mass difference:
    // (Near subthreshold sqrt_s < m_out_i + m_out_j, p_out* -> soft wave-packet smearing ~ 0.15 fm^-1)
    const double sum_m = m_out_i + m_out_j;
    const double diff_m = m_out_i - m_out_j;
    double p_out_cm = 0.12;
    if (sqrt_s > sum_m) {
        p_out_cm = std::sqrt((s - sum_m * sum_m) * (s - diff_m * diff_m)) / (2.0 * sqrt_s);
    }

    // Boost P_i to pair CM frame to get incoming direction hat(p_in*):
    const Vec3 beta = P_tot * (1.0 / E_tot);
    const double b2 = beta.norm2();
    const double gamma = 1.0 / std::sqrt(1.0 - b2 > 1e-9 ? 1.0 - b2 : 1e-9);
    const double bp = beta.dot(P_i);
    const Vec3 p_in_cm = P_i + beta * (((gamma - 1.0) * bp / (b2 > 1e-12 ? b2 : 1.0)) - gamma * Ei);
    const Vec3 dir_in = (p_in_cm.norm() > 1e-9) ? (p_in_cm * (1.0 / p_in_cm.norm())) : rng_isotropic_unit(rng);

    Vec3 dir_out = rng_isotropic_unit(rng);
    if (A0 > 0.0) {
        // Forward-peaked scattering angle weighted by exp[-|p_in* - p_out*|^2 / 2(A0 + mu_pi)]
        const double q_width = std::sqrt(2.0 * (A0 + 0.50));
        const double mix = (q_width / (p_out_cm + q_width)) * rng_uniform(rng);
        dir_out = dir_in * (1.0 - mix) + dir_out * mix;
        dir_out = dir_out * (1.0 / (dir_out.norm() > 1e-12 ? dir_out.norm() : 1.0));
    }

    const Vec3 p3_cm = dir_out * p_out_cm;
    const double E3_cm = std::sqrt(p_out_cm * p_out_cm + m_out_i * m_out_i);
    const double bp3 = beta.dot(p3_cm);
    P_i = p3_cm + beta * (((gamma - 1.0) * bp3 / (b2 > 1e-12 ? b2 : 1.0)) + gamma * E3_cm);
    P_j = P_tot - P_i; // Exact 3-momentum conservation P'_3 + P'_4 = P_1 + P_2!
}

// Compute Gaussian phase-space occupancy f_a = sum_{k != i,j} |<phi'_a | phi_k>|^2 (Eq. 84)
PIQMD_HD double pauli_phase_space_occ(
    const BatchView& st, int32_t b, int32_t skip_i, int32_t skip_j,
    Species sa, const Vec3& Xa, const Vec3& Pa_cand, const Vec3& spin_a, double A0)
{
    double occ = 0.0;
    const int32_t n = st.num_slots[b];
    for (int32_t k = 0; k < n; ++k) {
        if (k == skip_i || k == skip_j) continue;
        const int32_t gk = st.idx(b, k);
        if (st.species[gk] != sa) continue;
        const double eta = 0.5 * (1.0 + spin_a.dot(st.spin[gk]));
        if (eta <= 1e-6) continue;
        const double D = A0 * (Xa - st.X[gk]).norm2() + (Pa_cand - st.P[gk]).norm2() / (4.0 * A0);
        if (D < 25.0) occ += eta * std::exp(-D);
    }
    return (occ < 1.0) ? occ : 1.0;
}

// Exact normalized Slater-determinant overlap |<psi_{C,a}(X_C, p_C; A_C) | psi_k(X_k, P_k; A0)>|^2 (Eq. 694)
PIQMD_HD double pauli_cluster_constituent_occ(
    const BatchView& st, int32_t b, int32_t skip_i, int32_t skip_j,
    Species s_nucleon, const Vec3& X_c, const Vec3& p_per_nuc, const Vec3& spin_a,
    double A_clust_nuc, double A0)
{
    double occ = 0.0;
    const double A_sum = A_clust_nuc + A0;
    const double pref = std::pow((4.0 * A_clust_nuc * A0) / (A_sum * A_sum), 1.5);
    const double r_coef = (2.0 * A_clust_nuc * A0) / A_sum;
    const double p_coef = 1.0 / (2.0 * A_sum);
    const int32_t n = st.num_slots[b];
    for (int32_t k = 0; k < n; ++k) {
        if (k == skip_i || k == skip_j) continue;
        const int32_t gk = st.idx(b, k);
        if (st.species[gk] != s_nucleon) continue;
        const double eta = 0.5 * (1.0 + spin_a.dot(st.spin[gk]));
        if (eta <= 1e-6) continue;
        const double arg = r_coef * (X_c - st.X[gk]).norm2() + p_coef * (p_per_nuc - st.P[gk]).norm2();
        if (arg < 25.0) occ += eta * pref * std::exp(-arg);
    }
    return (occ < 1.0) ? occ : 1.0;
}

// Pure path-integral in-medium binding shift from m*/m zero-point kinetic energy + Pauli shift (zero n_Mott parameters!)
PIQMD_HD double in_medium_binding_mev(double dB0_mev, double A_int_fm2, double mu0_mev, double m_star_ratio, double f_pauli_sum) {
    const double r_m = (m_star_ratio > 0.40) ? m_star_ratio : 0.40;
    const double T_zp0_mev = (3.0 * A_int_fm2 * HBARC_MEV_FM * HBARC_MEV_FM) / (2.0 * mu0_mev);
    return dB0_mev - T_zp0_mev * ((1.0 / r_m - 1.0) + 0.85 * f_pauli_sum);
}

PIQMD_HD void merge_two_into_cluster(
    const BatchView& st, int32_t gi, int32_t gj, Species s_out, const Vec3& spin_out)
{
    const double B1 = static_cast<double>(baryon_number(st.species[gi]));
    const double B2 = static_cast<double>(baryon_number(st.species[gj]));
    const double w1 = B1 / (B1 + B2);
    const double m_rat_in = (st.m_eff[gi] + st.m_eff[gj])
                          / (bare_mass_fm_inv(st.species[gi]) + bare_mass_fm_inv(st.species[gj]));
    st.species[gi] = s_out;
    st.X[gi] = st.X[gi] * w1 + st.X[gj] * (1.0 - w1);
    st.P[gi] = st.P[gi] + st.P[gj];
    st.Ar[gi] = (st.Ar[gi] + st.Ar[gj]) * 0.5;
    st.Ai[gi] = (st.Ai[gi] + st.Ai[gj]) * 0.5;
    st.spin[gi] = spin_out;
    st.m_eff[gi] = bare_mass_fm_inv(s_out) * m_rat_in;
    st.species[gj] = Species::Inactive;
    if (st.t_fo) {
        st.t_fo[gi] = st.t_sim;
        st.rho_fo[gi] = (0.5 * (st.omega0[gi] + st.omega0[gj]) / 3.392) / 0.16;
        st.from_res[gi] = 0;
    }
}

// Per-event stochastic step: Delta <-> N+pi, NN <-> NDelta, and 2<->1 p+n <-> d
PIQMD_HD void run_event_reactions(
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
                    if (st.t_fo) {
                        const double rloc = (st.omega0[gi] / 3.392) / 0.16;
                        st.t_fo[gi] = st.t_fo[gpi] = st.t_sim;
                        st.rho_fo[gi] = st.rho_fo[gpi] = rloc;
                    }
                }
            } else if (params.dynamic_widths) {
                // Conditional no-jump back-action (Eq. 74): faster Delta modes survive longer by Lorentz time dilation!
                const SymMat3 Sig_i = st.Ar[gi].inv() * 0.25;
                const SymMat3 C_mom_i = st.Ar[gi] + sym_sandwich(st.Ai[gi], Sig_i) * 4.0;
                st.P[gi] += C_mom_i.mul_vec(st.P[gi]) * ((Gamma_delta * m_i / (E_i * E_i * E_i)) * dt);
            }
        } else if (params.enable_deuteron && si == Species::Deuteron && params.sigma_E_mev > 0.1) {
            // KMS 1->2 breakup: zero-point unbinding when dB* <= 0, plus O(rho_B) KMS bath absorption when dB* > 0!
            const double rho_loc = (st.omega0[gi] / 3.392) / 0.16;
            const double gamma_cat = medium_catalysis_rate_fm(rho_loc);
            const double T_loc = local_medium_temperature_mev(st, b, st.X[gi], A0);
            const double omega_c = 28.0 + 0.45 * T_loc;
            const double m_rat = st.m_eff[gi] / bare_mass_fm_inv(si);
            const Vec3 p_nuc = st.P[gi] * 0.5;
            const double fp = pauli_cluster_constituent_occ(st, b, i, -1, Species::Proton,  st.X[gi], p_nuc, st.spin[gi], 0.130, A0);
            const double fn = pauli_cluster_constituent_occ(st, b, i, -1, Species::Neutron, st.X[gi], p_nuc, st.spin[gi], 0.130, A0);
            const double dB_star = in_medium_binding_mev(2.22457, 0.065, 0.5 * 938.918, m_rat, fp + fn);
            double rate_br = 0.0;
            if (dB_star <= 0.0) {
                rate_br = std::min(0.80, (-dB_star) / HBARC_MEV_FM);
            } else if (gamma_cat > 1e-6) {
                rate_br = 0.085 * gamma_cat * kms_bath_spectral_weight(dB_star, omega_c, T_loc, -1.0);
            }
            if (rate_br > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-rate_br * dt))) {
                const int32_t slot_n = find_free_slot(st, b);
                if (slot_n >= 0) {
                    const int32_t gn = st.idx(b, slot_n);
                    const Vec3 P_d = st.P[gi];
                    const Vec3 X_d = st.X[gi];
                    const Vec3 spin_d = st.spin[gi];
                    const Vec3 dr = rng_isotropic_unit(rng) * 0.95;
                    const Vec3 dq = rng_isotropic_unit(rng) * (0.35 * std::sqrt(T_loc / HBARC_MEV_FM * bare_mass_fm_inv(Species::Proton)));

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
                    if (st.t_fo) {
                        st.t_fo[gi] = st.t_fo[gn] = st.t_sim;
                        st.rho_fo[gi] = st.rho_fo[gn] = rho_loc;
                    }
                }
            }
        } else if (params.enable_deuteron && params.enable_light_clusters &&
                   (si == Species::Triton || si == Species::Helium3 || si == Species::Helium4))
        {
            // KMS 1->2 breakup for bound t, 3He, 4He (O(rho_B) catalysis + KMS bath absorption!)
            const double rho_loc = (st.omega0[gi] / 3.392) / 0.16;
            const double gamma_cat = medium_catalysis_rate_fm(rho_loc);
            const double T_loc = local_medium_temperature_mev(st, b, st.X[gi], A0);
            const double omega_c = 28.0 + 0.45 * T_loc;
            const double m_rat = st.m_eff[gi] / bare_mass_fm_inv(si);
            const Vec3 p_nuc = st.P[gi] * (1.0 / static_cast<double>(baryon_number(si)));
            const double A_cn = (si == Species::Helium4) ? 0.310 : 0.210;
            const double fp = pauli_cluster_constituent_occ(st, b, i, -1, Species::Proton,  st.X[gi], p_nuc, st.spin[gi], A_cn, A0);
            const double fn = pauli_cluster_constituent_occ(st, b, i, -1, Species::Neutron, st.X[gi], p_nuc, st.spin[gi], A_cn, A0);
            const double dB0  = (si == Species::Helium4) ? 19.814 : ((si == Species::Triton) ? 6.257 : 5.493);
            const double Aint = (si == Species::Helium4) ? 0.155  : 0.105;
            const double mu0  = ((si == Species::Helium4) ? 0.75 : (2.0 / 3.0)) * 938.918;
            const double dB_star = in_medium_binding_mev(dB0, Aint, mu0, m_rat, fp + fn);
            double rate_br = 0.0;
            if (dB_star <= 0.0) {
                rate_br = std::min(0.80, (-dB_star) / HBARC_MEV_FM);
            } else if (gamma_cat > 1e-6) {
                rate_br = 0.065 * gamma_cat * kms_bath_spectral_weight(dB_star, omega_c, T_loc, -1.0);
            }
            if (rate_br > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-rate_br * dt))) {
                const int32_t slot2 = find_free_slot(st, b);
                if (slot2 >= 0) {
                    const double q_th = 0.30 * std::sqrt(T_loc / HBARC_MEV_FM * bare_mass_fm_inv(Species::Proton));
                    if (si == Species::Triton) {
                        split_cluster_two_body(st, b, gi, slot2, Species::Deuteron, Species::Neutron, q_th, A0, rng);
                    } else if (si == Species::Helium3) {
                        split_cluster_two_body(st, b, gi, slot2, Species::Deuteron, Species::Proton, q_th, A0, rng);
                    } else {
                        if (rng_uniform(rng) < 0.5)
                            split_cluster_two_body(st, b, gi, slot2, Species::Triton, Species::Proton, q_th, A0, rng);
                        else
                            split_cluster_two_body(st, b, gi, slot2, Species::Helium3, Species::Neutron, q_th, A0, rng);
                    }
                }
            }
        } else if (params.enable_deuteron && params.enable_light_clusters &&
                   (si == Species::Helium4Star || si == Species::Helium5 || si == Species::Lithium5))
        {
            // Continuum excited light nuclei: Breit-Wigner decay + O(rho_B) collisional broadening
            const double rho_loc = (st.omega0[gi] / 3.392) / 0.16;
            const double gamma_mev = (si == Species::Helium4Star) ? 0.84 : ((si == Species::Helium5) ? 0.65 : 1.23);
            const double m_i = st.m_eff[gi];
            const double E_i = std::sqrt(st.P[gi].norm2() + m_i * m_i);
            const double rate_dec = ((gamma_mev / HBARC_MEV_FM) + 0.20 * medium_catalysis_rate_fm(rho_loc)) * (m_i / E_i);
            if (rng_uniform(rng) < (1.0 - std::exp(-rate_dec * dt))) {
                const int32_t slot2 = find_free_slot(st, b);
                if (slot2 >= 0) {
                    if (si == Species::Helium4Star) {
                        if (rng_uniform(rng) < 0.65)
                            split_cluster_two_body(st, b, gi, slot2, Species::Triton, Species::Proton, 42.3 / HBARC_MEV_FM, A0, rng);
                        else
                            split_cluster_two_body(st, b, gi, slot2, Species::Helium3, Species::Neutron, 25.4 / HBARC_MEV_FM, A0, rng);
                    } else if (si == Species::Helium5) {
                        split_cluster_two_body(st, b, gi, slot2, Species::Helium4, Species::Neutron, 34.6 / HBARC_MEV_FM, A0, rng);
                    } else {
                        split_cluster_two_body(st, b, gi, slot2, Species::Helium4, Species::Proton, 54.3 / HBARC_MEV_FM, A0, rng);
                    }
                }
            }
        }
    }

    // 2. Binary reactions: p + n -> d (2->1 smeared energy), NN <-> NDelta, and elastic NN -> NN
    const int32_t n_pairs = st.num_slots[b];
    bool used_slot[1024] = {false};
    for (int32_t i = 0; i < n_pairs && i < 1024; ++i) {
        if (used_slot[i]) continue;
        const int32_t gi = st.idx(b, i);
        const Species si = st.species[gi];
        if (si == Species::Inactive) continue;

        for (int32_t j = i + 1; j < n_pairs && j < 1024; ++j) {
            if (used_slot[j]) continue;
            const int32_t gj = st.idx(b, j);
            const Species sj = st.species[gj];
            if (sj == Species::Inactive) continue;

            const Vec3 R = st.X[gi] - st.X[gj];
            const double R2 = R.norm2();
            if (R2 > 14.0) continue;

            // (a) Pure path-integral 2 -> 1 deuteron coalescence p + n -> d (O(rho_B) catalysis + KMS bath!)
            if (params.enable_deuteron &&
                ((si == Species::Proton && sj == Species::Neutron) ||
                 (si == Species::Neutron && sj == Species::Proton)))
            {
                const double rho_ratio = (0.5 * (st.omega0[gi] + st.omega0[gj]) / 3.392) / 0.16;
                const double gamma_cat = medium_catalysis_rate_fm(rho_ratio);
                if (gamma_cat > 1e-6) {
                    const double m_rat = 0.5 * (st.m_eff[gi] + st.m_eff[gj]) / bare_mass_fm_inv(Species::Proton);
                    const Vec3 X_cm = (st.X[gi] + st.X[gj]) * 0.5;
                    const Vec3 p_nuc = (st.P[gi] + st.P[gj]) * 0.5;
                    Vec3 s_sum = (st.spin[gi] + st.spin[gj]) * 0.5;
                    if (s_sum.norm2() > 1.0) s_sum = s_sum * (1.0 / s_sum.norm());
                    const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, s_sum, 0.130, A0);
                    const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, s_sum, 0.130, A0);
                    const double dB_star = in_medium_binding_mev(2.22457, 0.065, 0.5 * 938.918, m_rat, fp + fn);
                    if (dB_star > 0.0) {
                        const double T_loc = local_medium_temperature_mev(st, b, X_cm, A0);
                        const double omega_c = 28.0 + 0.45 * T_loc;
                        const double W_spn_d = std::min(1.0, std::max(0.0, 0.25 * (3.0 + st.spin[gi].dot(st.spin[gj]))));
                        const double w_rate = (1.0 - fp) * (1.0 - fn) * cluster_jacobi_2to1_prob(
                            R, st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], W_spn_d, 0.065, dB_star, 0.0, params.sigma0_fm, gamma_cat, omega_c, T_loc, 1, 1);
                        if (rng_uniform(rng) < (1.0 - std::exp(-w_rate * dt))) {
                            merge_two_into_cluster(st, gi, gj, Species::Deuteron, s_sum);
                            used_slot[i] = used_slot[j] = true;
                            break;
                        }
                    }
                }
            }

            // (a2) Sequential 2->1 chain: t, 3He, 4He, and excited 4He*, 5He, 5Li (O(rho_B) catalysis + KMS bath!)
            if (params.enable_deuteron && params.enable_light_clusters) {
                const double rho_ratio = (0.5 * (st.omega0[gi] + st.omega0[gj]) / 3.392) / 0.16;
                const double gamma_cat = medium_catalysis_rate_fm(rho_ratio);
                if (gamma_cat > 1e-6) {
                    const double B_sum = static_cast<double>(baryon_number(si) + baryon_number(sj));
                    const Vec3 X_cm = (st.X[gi] * static_cast<double>(baryon_number(si)) + st.X[gj] * static_cast<double>(baryon_number(sj))) * (1.0 / B_sum);
                    const Vec3 p_nuc = (st.P[gi] + st.P[gj]) * (1.0 / B_sum);
                    const double m_rat = (st.m_eff[gi] + st.m_eff[gj]) / (bare_mass_fm_inv(si) + bare_mass_fm_inv(sj));
                    const double T_loc = local_medium_temperature_mev(st, b, X_cm, A0);
                    const double omega_c = 28.0 + 0.45 * T_loc;

                    // d + N -> t / 3He
                    if ((si == Species::Deuteron && is_nucleon(sj)) || (is_nucleon(si) && sj == Species::Deuteron)) {
                        const int32_t gN = is_nucleon(si) ? gi : gj;
                        const Species sN = st.species[gN];
                        const Species sOut = (sN == Species::Neutron) ? Species::Triton : Species::Helium3;
                        const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, st.spin[gN], 0.210, A0);
                        const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, st.spin[gN], 0.210, A0);
                        const double dB0 = (sOut == Species::Triton) ? 6.257 : (5.493 + 0.75);
                        const double dB_star = in_medium_binding_mev(dB0, 0.105, (2.0 / 3.0) * 938.918, m_rat, fp + fn);
                        if (dB_star > 0.0) {
                            const double W_spn = std::max(0.0, (1.0 - st.spin[gi].dot(st.spin[gj])) / 3.0);
                            const double p3 = (1.0 - fp) * (1.0 - fn) * cluster_jacobi_2to1_prob(
                                R, st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], W_spn, 0.105, dB_star, 0.0, params.sigma0_fm, gamma_cat, omega_c, T_loc, baryon_number(si), baryon_number(sj));
                            if (rng_uniform(rng) < (1.0 - std::exp(-p3 * dt))) {
                                merge_two_into_cluster(st, gi, gj, sOut, st.spin[gN] * (-1.0));
                                used_slot[i] = used_slot[j] = true;
                                break;
                            }
                        }
                    }
                    // t + p or 3He + n -> 4He (ground 0+) and 4He* (excited 21.0 MeV resonance)
                    else if ((si == Species::Triton && sj == Species::Proton) || (si == Species::Proton && sj == Species::Triton) ||
                             (si == Species::Helium3 && sj == Species::Neutron) || (si == Species::Neutron && sj == Species::Helium3))
                    {
                        const int32_t gN = is_nucleon(si) ? gi : gj;
                        const Species sN = st.species[gN];
                        const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, st.spin[gN], 0.310, A0);
                        const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, st.spin[gN], 0.310, A0);
                        const double dB0 = (sN == Species::Proton) ? 19.814 : 20.578;
                        const double dB_star = in_medium_binding_mev(dB0, 0.155, 0.75 * 938.918, m_rat, fp + fn);
                        double p_gs = 0.0;
                        if (dB_star > 0.0) {
                            const double W_s0 = std::max(0.0, 0.25 * (1.0 - st.spin[gi].dot(st.spin[gj])));
                            p_gs = (1.0 - fp) * (1.0 - fn) * cluster_jacobi_2to1_prob(
                                R, st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], W_s0, 0.155, dB_star, 0.0, params.sigma0_fm, gamma_cat, omega_c, T_loc, baryon_number(si), baryon_number(sj));
                        }
                        const double e_res = (sN == Species::Proton) ? -1.196 : -0.432;
                        const double p_ex = (1.0 - fp) * (1.0 - fn) * cluster_jacobi_2to1_prob(
                            R, st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], 0.25, 0.085, e_res, 0.84, params.sigma0_fm, gamma_cat, omega_c, T_loc, baryon_number(si), baryon_number(sj));
                        const double w_tot = (p_gs + p_ex) * dt;
                        const double p_any = (w_tot > 1e-12) ? (1.0 - std::exp(-w_tot)) : 0.0;
                        const double u_r = rng_uniform(rng);
                        if (u_r < p_any) {
                            const double p_gs_branch = p_any * (p_gs * dt / w_tot);
                            merge_two_into_cluster(st, gi, gj, (u_r < p_gs_branch) ? Species::Helium4 : Species::Helium4Star, Vec3{});
                            used_slot[i] = used_slot[j] = true;
                            break;
                        }
                    }
                    // d + d -> 4He (Bose-enhanced symmetric L=0, S=0 channel)
                    else if (si == Species::Deuteron && sj == Species::Deuteron) {
                        const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, st.spin[gi], 0.310, A0);
                        const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, st.spin[gi], 0.310, A0);
                        const double dB_star = in_medium_binding_mev(23.847, 0.145, 938.918, m_rat, fp + fn);
                        if (dB_star > 0.0) {
                            const double W_s0 = std::max(0.0, 2.0 * (1.0 - st.spin[gi].dot(st.spin[gj])) / 9.0);
                            const double p_dd = (1.0 - fp) * (1.0 - fn) * cluster_jacobi_2to1_prob(
                                R, st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], W_s0, 0.145, dB_star, 0.0, params.sigma0_fm, gamma_cat, omega_c, T_loc, 2, 2);
                            if (rng_uniform(rng) < (1.0 - std::exp(-p_dd * dt))) {
                                merge_two_into_cluster(st, gi, gj, Species::Helium4, Vec3{});
                                used_slot[i] = used_slot[j] = true;
                                break;
                            }
                        }
                    }
                    // 4He + N -> 5He(3/2-) / 5Li(3/2-) continuum p-wave resonances
                    else if ((si == Species::Helium4 && is_nucleon(sj)) || (is_nucleon(si) && sj == Species::Helium4)) {
                        const int32_t gN = is_nucleon(si) ? gi : gj;
                        const Species sN = st.species[gN];
                        const Species sOut = (sN == Species::Neutron) ? Species::Helium5 : Species::Lithium5;
                        const double e_res = (sOut == Species::Helium5) ? -0.798 : -1.965;
                        const double gam   = (sOut == Species::Helium5) ? 0.65 : 1.23;
                        const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, st.spin[gN], 0.250, A0);
                        const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, st.spin[gN], 0.250, A0);
                        const double p5 = (1.0 - fp) * (1.0 - fn) * cluster_jacobi_2to1_prob(
                            R, st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], 0.667, 0.085, e_res, gam, params.sigma0_fm, gamma_cat, omega_c, T_loc, baryon_number(si), baryon_number(sj));
                        if (rng_uniform(rng) < (1.0 - std::exp(-p5 * dt))) {
                            merge_two_into_cluster(st, gi, gj, sOut, st.spin[gN]);
                            used_slot[i] = used_slot[j] = true;
                            break;
                        }
                    }
                }
            }

            // (b) Path-integral worldline vertex for N + N <-> N + Delta and N + pi -> Delta
            if (params.enable_inelastic && is_nucleon(si) && is_nucleon(sj)) {
                const double w_rate = nn_ndelta_path_integral_rate(
                    R, st.Ar[gi], st.Ar[gj], st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], true);
                const double P_jump = 1.0 - std::exp(-w_rate * dt); // Exact unitarized channel jump
                if (P_jump > 1e-9 && rng_uniform(rng) < P_jump) {
                    const double m_in_i = st.m_eff[gi], m_in_j = st.m_eff[gj];
                    const int32_t Qtot = electric_charge(si) + electric_charge(sj);
                    if (Qtot == 2)      { st.species[gi] = Species::Neutron; st.species[gj] = Species::DeltaPP; }
                    else if (Qtot == 1) { st.species[gi] = Species::Proton;  st.species[gj] = Species::Delta0; }
                    else                { st.species[gi] = Species::Proton;  st.species[gj] = Species::DeltaM; }
                    st.m_eff[gi] = bare_mass_fm_inv(st.species[gi]);
                    st.m_eff[gj] = bare_mass_fm_inv(st.species[gj]);
                    sample_two_body_out_momenta(st.P[gi], st.P[gj], m_in_i, m_in_j, st.m_eff[gi], st.m_eff[gj], A0, rng);
                    const double Ei_new = std::sqrt(st.P[gi].norm2() + st.m_eff[gi] * st.m_eff[gi]);
                    const double Ej_new = std::sqrt(st.P[gj].norm2() + st.m_eff[gj] * st.m_eff[gj]);
                    st.Ar[gi] = SymMat3::lorentz_contracted(A0, st.P[gi] * (1.0 / Ei_new), Ei_new / st.m_eff[gi]);
                    st.Ar[gj] = SymMat3::lorentz_contracted(A0, st.P[gj] * (1.0 / Ej_new), Ej_new / st.m_eff[gj]);
                    if (st.t_fo) {
                        const double rloc = (0.5 * (st.omega0[gi] + st.omega0[gj]) / 3.392) / 0.16;
                        st.t_fo[gi] = st.t_fo[gj] = st.t_sim;
                        st.rho_fo[gi] = st.rho_fo[gj] = rloc;
                    }
                    break;
                }
            }

            // (c) Pauli-blocked short-range elastic NN -> NN hard-core scattering
            if (params.enable_elastic_nn && is_nucleon(si) && is_nucleon(sj)) {
                const double Ei = std::sqrt(st.P[gi].norm2() + st.m_eff[gi] * st.m_eff[gi]);
                const double Ej = std::sqrt(st.P[gj].norm2() + st.m_eff[gj] * st.m_eff[gj]);
                const Vec3 v_rel = st.P[gi] * (1.0 / Ei) - st.P[gj] * (1.0 / Ej);
                const double vr = v_rel.norm();
                const double rv = R.dot(v_rel);
                // Trigger once on incoming approach (-vr^2 * dt <= R . v_rel <= 0)
                if (vr > 0.08 && rv <= 0.0 && rv >= -vr * vr * dt) {
                    const double r_long = rv / vr;
                    const double b2_pair = R2 - r_long * r_long;
                    // Smooth unitarized Gaussian wave-packet overlap probability (no black-disk cutoff!):
                    // Integrates to Cugnon's sigma_NN(s) at large b while keeping P_el(b=0) < 1
                    const double s_pair = (Ei + Ej) * (Ei + Ej) - (st.P[gi] + st.P[gj]).norm2();
                    const double T_lab_gev = std::max(0.015, (s_pair * HBARC_MEV_FM * HBARC_MEV_FM * 1e-6 - 4.0 * 0.8815) / (2.0 * 0.9389));
                    const double sig_mb = (si == sj)
                        ? (22.0 + 1.8 / (0.045 + T_lab_gev))
                        : (31.0 + 5.2 / (0.040 + T_lab_gev));
                    const double sig_fm2 = 0.1 * std::min(sig_mb, 135.0);

                    const SymMat3 Sig_tot = (st.Ar[gi].inv() + st.Ar[gj].inv()) * 0.25;
                    const double sig_pair2 = std::min(1.80, (Sig_tot.trace() / 3.0) + 0.18);
                    if (b2_pair >= 0.0 && b2_pair < 9.0 * sig_pair2) {
                        const double opacity = (sig_fm2 / (2.0 * PI * sig_pair2))
                                             * std::exp(-b2_pair / (2.0 * sig_pair2));
                        const double P_el = 1.0 - std::exp(-opacity);
                        if (rng_uniform(rng) < P_el) {
                            Vec3 Pi_cand = st.P[gi], Pj_cand = st.P[gj];
                            sample_two_body_out_momenta(Pi_cand, Pj_cand, st.m_eff[gi], st.m_eff[gj],
                                                        st.m_eff[gi], st.m_eff[gj], -1.0, rng);
                            const double fi = pauli_phase_space_occ(st, b, i, j, si, st.X[gi], Pi_cand, st.spin[gi], A0);
                            const double fj = pauli_phase_space_occ(st, b, i, j, sj, st.X[gj], Pj_cand, st.spin[gj], A0);
                            if (rng_uniform(rng) < (1.0 - fi) * (1.0 - fj)) {
                                st.P[gi] = Pi_cand;
                                st.P[gj] = Pj_cand;
                                if (st.t_fo) {
                                    const double rloc = (0.5 * (st.omega0[gi] + st.omega0[gj]) / 3.392) / 0.16;
                                    st.t_fo[gi] = st.t_fo[gj] = st.t_sim;
                                    st.rho_fo[gi] = st.rho_fo[gj] = rloc;
                                }
                                used_slot[i] = true;
                                used_slot[j] = true;
                                break;
                            }
                        }
                    }
                }
            } else if (params.enable_inelastic &&
                       ((is_nucleon(si) && is_delta(sj)) || (is_delta(si) && is_nucleon(sj))))
            {
                // Detailed-balance inverse absorption N + Delta -> N + N via Hermitian adjoint K^\dagger!
                const int32_t Qtot = electric_charge(si) + electric_charge(sj);
                if (Qtot > 2 || Qtot < 0) continue; // Total isospin I=3/2 (Delta++ p or Delta- n) cannot -> NN (I<=1)
                const double w_abs = nn_ndelta_path_integral_rate(
                    R, st.Ar[gi], st.Ar[gj], st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], false);
                if (rng_uniform(rng) < (1.0 - std::exp(-w_abs * dt))) {
                    const double m_in_i = st.m_eff[gi], m_in_j = st.m_eff[gj];
                    if (Qtot == 2)      { st.species[gi] = Species::Proton;  st.species[gj] = Species::Proton; }
                    else if (Qtot == 1) { st.species[gi] = Species::Proton;  st.species[gj] = Species::Neutron; }
                    else                { st.species[gi] = Species::Neutron; st.species[gj] = Species::Neutron; }
                    st.m_eff[gi] = bare_mass_fm_inv(st.species[gi]);
                    st.m_eff[gj] = bare_mass_fm_inv(st.species[gj]);
                    sample_two_body_out_momenta(st.P[gi], st.P[gj], m_in_i, m_in_j, st.m_eff[gi], st.m_eff[gj], A0, rng);
                    break;
                }
            } else if (params.enable_inelastic &&
                       ((is_nucleon(si) && is_pion(sj)) || (is_pion(si) && is_nucleon(sj))))
            {
                // 2 -> 1 path-integral vertex overlap I_{2->1} for N + pi -> Delta (Eq. 69 of paper!)
                const Vec3 P_tot = st.P[gi] + st.P[gj];
                const double Ei = std::sqrt(st.P[gi].norm2() + st.m_eff[gi] * st.m_eff[gi]);
                const double Ej = std::sqrt(st.P[gj].norm2() + st.m_eff[gj] * st.m_eff[gj]);
                const double s_inv = (Ei + Ej) * (Ei + Ej) - P_tot.norm2();
                const double sqrt_s_mev = (s_inv > 0.0 ? std::sqrt(s_inv) : 0.0) * HBARC_MEV_FM;
                const double dE_mev = sqrt_s_mev - 1232.0;
                const double bw = (59.0 * 59.0) / (dE_mev * dE_mev + 59.0 * 59.0);
                const double w_cap = 0.85 * std::exp(-0.5 * A0 * R2) * bw;
                if (rng_uniform(rng) < (1.0 - std::exp(-w_cap * dt))) {
                    const int32_t Qtot = electric_charge(si) + electric_charge(sj);
                    Species sD = (Qtot == 2) ? Species::DeltaPP :
                                 (Qtot == 1) ? Species::DeltaP  :
                                 (Qtot == 0) ? Species::Delta0  : Species::DeltaM;
                    st.species[gi] = sD;
                    st.X[gi] = (st.X[gi] + st.X[gj]) * 0.5;
                    st.P[gi] = P_tot;
                    st.m_eff[gi] = bare_mass_fm_inv(sD);
                    const double ED = std::sqrt(P_tot.norm2() + st.m_eff[gi] * st.m_eff[gi]);
                    st.Ar[gi] = SymMat3::lorentz_contracted(A0, P_tot * (1.0 / ED), ED / st.m_eff[gi]);
                    st.species[gj] = Species::Inactive;
                    break;
                }
            }
        }
    }
}

// Complete asymptotic vacuum decays of unbound excited clusters (4He*, 5He, 5Li) into stable detectors
PIQMD_HD void decay_excited_clusters_event(const BatchView& st, int32_t b, double sigma0_fm) {
    uint64_t& rng = st.rng_state[b];
    const double A0 = 1.0 / (4.0 * sigma0_fm * sigma0_fm);
    const int32_t n_cur = st.num_slots[b];
    for (int32_t i = 0; i < n_cur; ++i) {
        const int32_t gi = st.idx(b, i);
        const Species si = st.species[gi];
        if (si != Species::Helium4Star && si != Species::Helium5 && si != Species::Lithium5) continue;
        const int32_t slot2 = find_free_slot(st, b);
        if (slot2 < 0) continue;
        const double gam_mev = (si == Species::Helium4Star) ? 0.84 : ((si == Species::Helium5) ? 0.65 : 1.23);
        const double m0 = bare_mass_fm_inv(si);
        const double E0 = std::sqrt(st.P[gi].norm2() + m0 * m0);
        const double dt_bw = -(HBARC_MEV_FM / gam_mev) * (E0 / m0) * std::log(std::max(1e-6, rng_uniform(rng)));
        const double t_dec = st.t_sim + dt_bw;
        if (si == Species::Helium4Star) {
            if (rng_uniform(rng) < 0.65)
                split_cluster_two_body(st, b, gi, slot2, Species::Triton, Species::Proton, 42.3 / HBARC_MEV_FM, A0, rng);
            else
                split_cluster_two_body(st, b, gi, slot2, Species::Helium3, Species::Neutron, 25.4 / HBARC_MEV_FM, A0, rng);
        } else if (si == Species::Helium5) {
            split_cluster_two_body(st, b, gi, slot2, Species::Helium4, Species::Neutron, 34.6 / HBARC_MEV_FM, A0, rng);
        } else {
            split_cluster_two_body(st, b, gi, slot2, Species::Helium4, Species::Proton, 54.3 / HBARC_MEV_FM, A0, rng);
        }
        if (st.t_fo) {
            const int32_t g2 = st.idx(b, slot2);
            st.t_fo[gi] = st.t_fo[g2] = t_dec;
            st.rho_fo[gi] = st.rho_fo[g2] = 0.0;
            st.from_res[gi] = st.from_res[g2] = 1;
        }
    }
}

} // namespace piqmd
