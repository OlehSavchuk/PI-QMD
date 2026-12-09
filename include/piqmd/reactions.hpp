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

PIQMD_HD bool is_nstar(Species s) {
    return s == Species::NStarP || s == Species::NStar0;
}

// Local additive RMF scalar self-energy shift per light-quark baryon [fm^-1], matching finalize_mean_field (m* = m0 - dm_S)
PIQMD_HD double pair_rmf_scalar_shift(Species si, double mi_eff, Species sj, double mj_eff) {
    const double dmi = std::max(0.0, bare_mass_fm_inv(si) - mi_eff);
    const double dmj = std::max(0.0, bare_mass_fm_inv(sj) - mj_eff);
    return 0.5 * (dmi + dmj);
}

PIQMD_HD double shifted_baryon_mass(Species s_out, double dm_scalar) {
    const double m0 = bare_mass_fm_inv(s_out);
    return std::max(0.40 * m0, m0 - dm_scalar);
}

PIQMD_HD bool is_pion(Species s) {
    return s == Species::PionP || s == Species::Pion0 || s == Species::PionM;
}

PIQMD_HD bool is_hypernucleus(Species s) {
    return s == Species::Hypertriton || s == Species::HyperH4 || s == Species::HyperHe4;
}

// Compute analytical local fluid curl(v_flow) + spin-orbit torque around X_c and sample unit Bloch spin |zeta|=1
PIQMD_HD Vec3 sample_lambda_vortical_spin(
    const BatchView& st, int32_t b, const Vec3& X_c, const Vec3& P_lam,
    double T_loc_mev, double A0, uint64_t& rng)
{
    (void)T_loc_mev;
    const double alpha_v = 0.26 * A0;
    const int32_t n = st.num_slots[b];
    double W_sum = 0.0;
    Vec3 v_mean{}, grad_rho{};
    for (int32_t k = 0; k < n; ++k) {
        const int32_t gk = st.idx(b, k);
        const Species sk = st.species[gk];
        const int32_t Bk = baryon_number(sk);
        if (Bk <= 0) continue;
        const Vec3 dX = st.X[gk] - X_c;
        const double r2 = dX.norm2();
        if (r2 > 36.0) continue;
        const double wk = static_cast<double>(Bk) * st.wt(gk) * std::exp(-alpha_v * r2);
        const Vec3 pk_st = st.P[gk] - st.omega_vec[gk] * rmf_coupling_weight(sk);
        const double Ek = std::sqrt(pk_st.norm2() + st.m_eff[gk] * st.m_eff[gk]);
        W_sum += wk;
        v_mean += pk_st * (wk / Ek);
        grad_rho += dX * (2.0 * alpha_v * wk);
    }
    (void)rng;
    if (W_sum <= 1e-8) return Vec3{};
    v_mean = v_mean * (1.0 / W_sum);

    Vec3 curl_v{};
    double pt2_var = 0.0;
    for (int32_t k = 0; k < n; ++k) {
        const int32_t gk = st.idx(b, k);
        const Species sk = st.species[gk];
        const int32_t Bk = baryon_number(sk);
        if (Bk <= 0) continue;
        const Vec3 dX = st.X[gk] - X_c;
        const double r2 = dX.norm2();
        if (r2 > 36.0) continue;
        const double wk = static_cast<double>(Bk) * st.wt(gk) * std::exp(-alpha_v * r2);
        const Vec3 pk_st = st.P[gk] - st.omega_vec[gk] * rmf_coupling_weight(sk);
        const double Ek = std::sqrt(pk_st.norm2() + st.m_eff[gk] * st.m_eff[gk]);
        const Vec3 dv = pk_st * (1.0 / Ek) - v_mean;
        curl_v += dX.cross(dv) * (2.0 * alpha_v * wk / W_sum);
        const Vec3 dp_n = pk_st * (1.0 / static_cast<double>(Bk)) - v_mean * (938.918 / HBARC_MEV_FM);
        pt2_var += wk * (dp_n.x * dp_n.x + dp_n.y * dp_n.y);
    }
    const double T_perp_mev = std::min(115.0, std::max(15.5, (pt2_var / W_sum) * (HBARC_MEV_FM * HBARC_MEV_FM) / (2.0 * 938.918) - 6.5));
    const double gamma_fl = 1.0 / std::sqrt(std::max(0.20, 1.0 - v_mean.norm2()));
    const double T_fm = T_perp_mev / HBARC_MEV_FM;
    // Rest-frame Wigner/Becattini-Karpenko spin-1/2 Bloch vector zeta = 2<S> = (1/2)(1-n_F) (m_L/E_L) gamma * curl(v)/T + spin-orbit
    const double mL = bare_mass_fm_inv(Species::Lambda);
    const double EL = std::sqrt(P_lam.norm2() + mL * mL);
    const Vec3 P_so = P_lam.cross(grad_rho * (0.280 / W_sum)) * (1.0 / (2.0 * EL * (EL + mL) * T_fm));
    const Vec3 P_eq = curl_v * (0.440 * (mL / EL) * gamma_fl / T_fm) + P_so;
    const double p_norm = P_eq.norm();
    // Exact spin-1/2 density-matrix Bloch vector zeta = Tr(rho_spin sigma) = tanh(|P_eq|) P_hat (zero coin-flip noise!)
    return (p_norm > 1e-9) ? (P_eq * (std::tanh(p_norm) / p_norm)) : Vec3{};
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

// Strong-interaction regulated 3x3 spatial covariance Sigma_a = 1/4 R_a^{-1} preserving full 3x3 anisotropy
PIQMD_HD SymMat3 regulated_spatial_cov(const SymMat3& Ar_in, double B_est = 1.0) {
    SymMat3 Sig = Ar_in.inv() * 0.25;
    const double b_use = (B_est > 0.5) ? B_est : 1.0;
    const double max_tr = (3.0 * 0.86 * 0.86) / b_use;
    const double tr = Sig.trace();
    if (tr > max_tr && tr > 1e-18) Sig = Sig * (max_tr / tr);
    return Sig;
}

// Normalized 3D Gaussian spatial wave-packet overlap density G(dX; Sigma_a + Sigma_b) [fm^-3]
PIQMD_HD double packet_spatial_overlap_density(const Vec3& dX, const SymMat3& Sig_sum) {
    const double detS = Sig_sum.det();
    if (detS <= 1e-24) return 0.0;
    const SymMat3 invS = Sig_sum.inv();
    const double quad = 0.5 * dX.dot(invS.mul_vec(dX));
    if (quad > 50.0) return 0.0;
    return std::exp(-quad) / (std::pow(2.0 * PI, 1.5) * std::sqrt(detS));
}

// Dynamic energy-time Gaussian overlap S_E(Delta E*; Sigma_{E,12k}(t)) = exp(-Delta E*^2 / 2 Sigma_E^2)
PIQMD_HD double energy_gaussian_overlap(double dE_mev, double Sigma_E_mev) {
    if (Sigma_E_mev <= 0.05) return 0.0;
    const double arg = 0.5 * (dE_mev * dE_mev) / (Sigma_E_mev * Sigma_E_mev);
    return (arg < 55.0) ? std::exp(-arg) : 0.0;
}

// Pure dynamic-width spin-weighted 2->1 deuteron transition rate [fm^-1] (zero heat-bath parameters)
PIQMD_HD double deuteron_2to1_prob(
    const Vec3& r_pn, const Vec3& q_pn,
    const Vec3& spin_p, const Vec3& spin_n,
    double m_eff_N, double sigma0_fm, double gamma_3body_fm,
    double Sigma_E_mev = 30.0)
{
    if (gamma_3body_fm <= 1e-9 || Sigma_E_mev <= 0.05) return 0.0;
    const double dE_mev = ((q_pn.norm2() / m_eff_N) * HBARC_MEV_FM) + 2.22457;
    const double S_E = energy_gaussian_overlap(dE_mev, Sigma_E_mev);
    if (S_E <= 1e-18) return 0.0;

    double W_spin = 0.25 * (3.0 + spin_p.dot(spin_n));
    if (W_spin < 0.0) W_spin = 0.0;
    if (W_spin > 1.0) W_spin = 1.0;

    const double A0 = 1.0 / (4.0 * sigma0_fm * sigma0_fm);
    const double Ad_rel = 0.065;
    const double denom = 0.5 * A0 + Ad_rel;
    const double pref = std::pow((2.0 * A0 * Ad_rel) / (denom * denom), 1.5);
    const double sp_arg = (A0 * Ad_rel / denom) * r_pn.norm2() + q_pn.norm2() / (2.0 * denom);
    if (sp_arg > 55.0) return 0.0;

    return W_spin * (pref * std::exp(-sp_arg)) * gamma_3body_fm * S_E;
}

// Exact 3x3 complex dynamic-width Jacobi Wigner projection |<Phi_C | psi_rel(A1, A2)>|^2
PIQMD_HD double cluster_jacobi_wigner_overlap(
    const Vec3& r_12, const Vec3& q_12,
    double B1_est, double B2_est, double A_int_fm2, double sigma0_fm,
    const SymMat3* Ar1 = nullptr, const SymMat3* Ar2 = nullptr,
    const SymMat3* Ai1 = nullptr, const SymMat3* Ai2 = nullptr)
{
    const double A0 = 1.0 / (4.0 * sigma0_fm * sigma0_fm);
    double pref = 0.0, sp_arg = 0.0;
    if (Ar1 && Ar2) {
        const SymMat3 zero_I{};
        SymMat3 R1 = *Ar1, R2 = *Ar2;
        SymMat3 I1 = Ai1 ? *Ai1 : zero_I;
        SymMat3 I2 = Ai2 ? *Ai2 : zero_I;
        const double max_tr1 = (3.0 * 0.86 * 0.86) / B1_est;
        const double tr1 = (R1.inv() * 0.25).trace();
        if (tr1 > max_tr1) { const double s1 = tr1 / max_tr1; R1 = R1 * s1; I1 = I1 * (1.0 / s1); }
        const double max_tr2 = (3.0 * 0.86 * 0.86) / B2_est;
        const double tr2 = (R2.inv() * 0.25).trace();
        if (tr2 > max_tr2) { const double s2 = tr2 / max_tr2; R2 = R2 * s2; I2 = I2 * (1.0 / s2); }

        const SymMat3 Ar1_inv = R1.inv();
        const SymMat3 Ar2_inv = R2.inv();
        const SymMat3 SR1 = (R1 + sym_sandwich(I1, Ar1_inv)).inv();
        const SymMat3 SR2 = (R2 + sym_sandwich(I2, Ar2_inv)).inv();
        const SymMat3 SI1 = sym_triple_sum(Ar1_inv, I1, SR1) * 0.5;
        const SymMat3 SI2 = sym_triple_sum(Ar2_inv, I2, SR2) * 0.5;
        const SymMat3 SR = SR1 + SR2;
        const SymMat3 SI = SI1 + SI2;
        const SymMat3 SR_inv = SR.inv();
        const SymMat3 Ar_rel = (SR + sym_sandwich(SI, SR_inv)).inv();
        const SymMat3 Ai_rel = sym_triple_sum(SR_inv, SI, Ar_rel) * 0.5;

        const SymMat3 M_R = Ar_rel + SymMat3::identity(A_int_fm2);
        const double det_rel = Ar_rel.det(), det_MR = M_R.det();
        if (det_rel <= 1e-24 || det_MR <= 1e-24) return 0.0;
        const SymMat3 M_R_inv = M_R.inv();
        const SymMat3 W_M = M_R + sym_sandwich(Ai_rel, M_R_inv);
        const double det_WM = W_M.det();
        if (det_WM <= 1e-24) return 0.0;

        pref = std::sqrt((det_rel * std::pow(4.0 * A_int_fm2, 3.0)) / (det_MR * det_WM));
        const Vec3 q_eff = q_12 + Ai_rel.mul_vec(M_R_inv.mul_vec(r_12)) * (2.0 * A_int_fm2);
        sp_arg = (2.0 * A_int_fm2) * r_12.dot(Ar_rel.mul_vec(M_R_inv.mul_vec(r_12)))
               + 0.5 * q_eff.dot(W_M.inv().mul_vec(q_eff));
    } else {
        const double A_pkt_rel = ((B1_est * B2_est) / (B1_est + B2_est)) * A0;
        const double denom = A_pkt_rel + A_int_fm2;
        pref = std::pow((4.0 * A_pkt_rel * A_int_fm2) / (denom * denom), 1.5);
        sp_arg = (2.0 * A_pkt_rel * A_int_fm2 / denom) * r_12.norm2() + q_12.norm2() / (2.0 * denom);
    }
    return (sp_arg <= 55.0) ? (pref * std::exp(-sp_arg)) : 0.0;
}

// Bath-free unequal-mass Jacobi 2->1 transition rate [fm^-1] driven strictly by 3-body catalysis & dynamic energy widths
PIQMD_HD double cluster_jacobi_2to1_prob(
    const Vec3& r_12, const Vec3& P1, const Vec3& P2,
    double m1, double m2, double W_spin, double A_int_fm2,
    double delta_B_mev, double gamma_res_mev,
    double sigma0_fm, double gamma_3body_fm,
    double Sigma_E_mev = 32.0,
    int32_t B1_in = 0, int32_t B2_in = 0,
    const SymMat3* Ar1 = nullptr, const SymMat3* Ar2 = nullptr,
    const SymMat3* Ai1 = nullptr, const SymMat3* Ai2 = nullptr)
{
    if (gamma_3body_fm <= 1e-9 || W_spin <= 0.0) return 0.0;
    const double sigE_tot = std::sqrt(Sigma_E_mev * Sigma_E_mev + gamma_res_mev * gamma_res_mev);
    if (sigE_tot <= 0.05) return 0.0;

    const double B1_est = (B1_in > 0) ? static_cast<double>(B1_in) : std::max(1.0, std::round(m1 / (938.918 / HBARC_MEV_FM)));
    const double B2_est = (B2_in > 0) ? static_cast<double>(B2_in) : std::max(1.0, std::round(m2 / (938.918 / HBARC_MEV_FM)));
    const double mu_12 = (m1 * m2) / (m1 + m2);
    const Vec3 q_12 = (P1 * B2_est - P2 * B1_est) * (1.0 / (B1_est + B2_est));
    const double dE_mev = ((q_12.norm2() / (2.0 * mu_12)) * HBARC_MEV_FM) + delta_B_mev;
    const double S_E = energy_gaussian_overlap(dE_mev, sigE_tot);
    if (S_E <= 1e-18) return 0.0;

    const double W_sp = cluster_jacobi_wigner_overlap(r_12, q_12, B1_est, B2_est, A_int_fm2, sigma0_fm, Ar1, Ar2, Ai1, Ai2);
    return W_spin * W_sp * gamma_3body_fm * S_E;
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

    const double m_rat_c = st.m_eff[gi] / bare_mass_fm_inv(st.species[gi]);
    const double ze0 = initial_ze_real(A0);

    st.species[gi] = s1;
    st.X[gi] = X_cm + dr * (1.0 - f1);
    st.P[gi] = P_tot * f1 + dq;
    st.Ar[gi] = SymMat3::identity(A0 * B1);
    st.Ai[gi] = {};
    if (st.ZEr && st.ZEi) { st.ZEr[gi] = ze0; st.ZEi[gi] = 0.0; }
    st.spin[gi] = (baryon_number(s1) == 4) ? Vec3{} : rng_isotropic_unit(rng);
    st.m_eff[gi] = bare_mass_fm_inv(s1) * m_rat_c;

    st.species[g2] = s2;
    st.X[g2] = X_cm - dr * f1;
    st.P[g2] = P_tot * (1.0 - f1) - dq;
    st.Ar[g2] = SymMat3::identity(A0 * B2);
    st.Ai[g2] = {};
    if (st.ZEr && st.ZEi) { st.ZEr[g2] = ze0; st.ZEi[g2] = 0.0; }
    st.spin[g2] = rng_isotropic_unit(rng);
    st.m_eff[g2] = bare_mass_fm_inv(s2) * m_rat_c;
    st.omega0[g2] = st.omega0[gi];
    st.omega_vec[g2] = st.omega_vec[gi];
    if (st.weight) st.weight[g2] = st.weight[gi];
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
    const double g_tr2 = forward_excitation ? 4.1 : 2.05; // Exact 2:1 spin ratio (isospin 3:2 is in f_iso_fwd/bwd!)
    return g_tr2 * rel_norm * ff_had * W_sp * S_energy;
}

// Path-integral 3D tensor-Gaussian rate for double-Delta N + N <-> Delta(1232) + Delta(1232) (two-pion channel)
PIQMD_HD double nn_double_delta_path_integral_rate(
    const Vec3& R, const SymMat3& Ar_i, const SymMat3& Ar_j,
    const Vec3& P_i, const Vec3& P_j, double m_eff_i, double m_eff_j, bool forward_excitation)
{
    const SymMat3 Sig_tr = (Ar_i.inv() + Ar_j.inv()) * 0.25 + SymMat3::identity(1.0);
    const double detS = Sig_tr.det();
    if (detS <= 1e-24) return 0.0;
    const double quad = 0.5 * R.dot(Sig_tr.inv().mul_vec(R));
    if (quad > 50.0) return 0.0;
    const double W_sp = std::exp(-quad) / (std::pow(2.0 * PI, 1.5) * std::sqrt(detS));

    const double Ei = std::sqrt(P_i.norm2() + m_eff_i * m_eff_i);
    const double Ej = std::sqrt(P_j.norm2() + m_eff_j * m_eff_j);
    const double s_inv = (Ei + Ej) * (Ei + Ej) - (P_i + P_j).norm2();
    const double sqrt_s = (s_inv > 0.0) ? std::sqrt(s_inv) : 0.0;
    const double m_sum = m_eff_i + m_eff_j;
    const double p2_cm = std::max(0.0, 0.25 * (s_inv - m_sum * m_sum));
    if (forward_excitation && p2_cm < 7.20) return 0.0; // Asymptotic 2-pion CM momentum threshold (p_cm >= 530 MeV/c)

    const double dm_2D = 2.0 * (1232.0 - 938.918) / HBARC_MEV_FM;
    const double thresh = forward_excitation ? (m_sum + dm_2D) : m_sum;
    const double sigE_dd = 85.0 / HBARC_MEV_FM;
    const double x = (sqrt_s - thresh) / (1.41421356 * sigE_dd);
    if (x < -4.0) return 0.0;
    const double rel_norm = (m_eff_i * m_eff_j) / (Ei * Ej);
    const double lam2 = (1200.0 / HBARC_MEV_FM) * (1200.0 / HBARC_MEV_FM);
    return (forward_excitation ? 3.8 : 0.95) * rel_norm * (lam2 / (lam2 + p2_cm)) * W_sp * (0.5 * std::erfc(-x));
}

// Path-integral 3D tensor-Gaussian rate for higher I=1/2 resonance N + N <-> N + N*(1440/1520)
PIQMD_HD double nn_nstar_path_integral_rate(
    const Vec3& R, const SymMat3& Ar_i, const SymMat3& Ar_j,
    const Vec3& P_i, const Vec3& P_j, double m_eff_i, double m_eff_j, bool forward_excitation)
{
    const SymMat3 Sig_tr = (Ar_i.inv() + Ar_j.inv()) * 0.25 + SymMat3::identity(1.0);
    const double detS = Sig_tr.det();
    if (detS <= 1e-24) return 0.0;
    const double quad = 0.5 * R.dot(Sig_tr.inv().mul_vec(R));
    if (quad > 50.0) return 0.0;
    const double W_sp = std::exp(-quad) / (std::pow(2.0 * PI, 1.5) * std::sqrt(detS));

    const double Ei = std::sqrt(P_i.norm2() + m_eff_i * m_eff_i);
    const double Ej = std::sqrt(P_j.norm2() + m_eff_j * m_eff_j);
    const double s_inv = (Ei + Ej) * (Ei + Ej) - (P_i + P_j).norm2();
    const double sqrt_s = (s_inv > 0.0) ? std::sqrt(s_inv) : 0.0;
    const double m_sum = m_eff_i + m_eff_j;
    const double p2_cm = std::max(0.0, 0.25 * (s_inv - m_sum * m_sum));
    if (forward_excitation && p2_cm < 7.20) return 0.0; // Asymptotic 2-pion CM momentum threshold

    const double dm_NS = (1480.0 - 938.918) / HBARC_MEV_FM;
    const double thresh = forward_excitation ? (m_sum + dm_NS) : m_sum;
    const double sigE_ns = 98.0 / HBARC_MEV_FM;
    const double x = (sqrt_s - thresh) / (1.41421356 * sigE_ns);
    if (x < -4.0) return 0.0;
    const double rel_norm = (m_eff_i * m_eff_j) / (Ei * Ej);
    const double lam2 = (1200.0 / HBARC_MEV_FM) * (1200.0 / HBARC_MEV_FM);
    return (forward_excitation ? 3.0 : 1.50) * rel_norm * (lam2 / (lam2 + p2_cm)) * W_sp * (0.5 * std::erfc(-x));
}

// Sample SU(2) Clebsch-Gordan decay products of I=1/2 N*(1440/1520): 60% -> N+pi, 40% -> Delta(1232)+pi
PIQMD_HD void sample_nstar_decay_products(Species s_in, uint64_t& rng, Species& sB_out, Species& sPi_out) {
    const bool is_pos = (electric_charge(s_in) == 1);
    if (rng_uniform(rng) < 0.60) {
        const bool chg_pi = (rng_uniform(rng) < (2.0 / 3.0));
        if (is_pos) { sB_out = chg_pi ? Species::Neutron : Species::Proton;  sPi_out = chg_pi ? Species::PionP : Species::Pion0; }
        else        { sB_out = chg_pi ? Species::Proton  : Species::Neutron; sPi_out = chg_pi ? Species::PionM : Species::Pion0; }
    } else {
        const double u = rng_uniform(rng);
        if (is_pos) {
            if (u < 0.50)         { sB_out = Species::DeltaPP; sPi_out = Species::PionM; }
            else if (u < 0.833333){ sB_out = Species::DeltaP;  sPi_out = Species::Pion0; }
            else                  { sB_out = Species::Delta0;  sPi_out = Species::PionP; }
        } else {
            if (u < 0.50)         { sB_out = Species::DeltaM;  sPi_out = Species::PionP; }
            else if (u < 0.833333){ sB_out = Species::Delta0;  sPi_out = Species::Pion0; }
            else                  { sB_out = Species::DeltaP;  sPi_out = Species::PionM; }
        }
    }
}

// Relativistic two-body Kallen decay B* -> B_out + pi preserving local additive RMF scalar mass shift (or vacuum shell)
PIQMD_HD void decay_baryon_resonance_kallen(
    const BatchView& st, int32_t gi, int32_t gpi,
    Species sB_out, Species sPi_out, double A0, uint64_t& rng, bool vacuum_shell, double gamma_mev)
{
    const Species s_in = st.species[gi];
    const double dm_s = vacuum_shell ? 0.0 : std::max(0.0, bare_mass_fm_inv(s_in) - st.m_eff[gi]);
    const double mB = vacuum_shell ? bare_mass_fm_inv(sB_out) : shifted_baryon_mass(sB_out, dm_s);
    const double mPi = bare_mass_fm_inv(sPi_out);
    const double m_in = std::max(vacuum_shell ? bare_mass_fm_inv(s_in) : st.m_eff[gi], mB + mPi + 0.03);
    const Vec3 P_in = st.P[gi];
    const double E_in = std::sqrt(P_in.norm2() + m_in * m_in);
    const double sm = mB + mPi, dm = mB - mPi;
    const double q_cm = std::sqrt(std::max(0.0, (m_in * m_in - sm * sm) * (m_in * m_in - dm * dm))) / (2.0 * m_in);
    const Vec3 beta = P_in * (1.0 / E_in);
    const double b2 = beta.norm2();
    const double gam = 1.0 / std::sqrt(std::max(1e-9, 1.0 - b2));
    const Vec3 pB_cm = rng_isotropic_unit(rng) * q_cm;
    const double EB_cm = std::sqrt(q_cm * q_cm + mB * mB);
    const Vec3 PB_lab = pB_cm + beta * (((gam - 1.0) * beta.dot(pB_cm) / (b2 > 1e-12 ? b2 : 1.0)) + gam * EB_cm);

    st.species[gi] = sB_out; st.P[gi] = PB_lab; st.m_eff[gi] = mB;
    const double EB_lab = std::sqrt(PB_lab.norm2() + mB * mB);
    st.Ar[gi] = SymMat3::lorentz_contracted(A0, PB_lab * (1.0 / EB_lab), EB_lab / mB);

    st.species[gpi] = sPi_out; st.X[gpi] = st.X[gi]; st.P[gpi] = P_in - PB_lab;
    st.Ar[gpi] = SymMat3::identity(A0); st.Ai[gpi] = {};
    if (st.ZEr && st.ZEi) { st.ZEr[gpi] = 0.0; st.ZEi[gpi] = 0.0; }
    st.spin[gpi] = {}; st.m_eff[gpi] = mPi; st.omega0[gpi] = 0.0; st.omega_vec[gpi] = {};
    if (st.weight) st.weight[gpi] = st.weight[gi];
    if (st.t_fo) {
        const double dt_bw = vacuum_shell ? (-(HBARC_MEV_FM / gamma_mev) * (E_in / m_in) * std::log(std::max(1e-6, rng_uniform(rng)))) : 0.0;
        const double rloc = vacuum_shell ? 0.0 : ((st.omega0[gi] / 3.392) / 0.16);
        st.t_fo[gi] = st.t_fo[gpi] = st.t_sim + dt_bw;
        st.rho_fo[gi] = st.rho_fo[gpi] = rloc;
        if (vacuum_shell && st.from_res) st.from_res[gi] = st.from_res[gpi] = 1;
    }
}

PIQMD_HD void sample_two_body_out_momenta(
    Vec3& P_i, Vec3& P_j, double m_in_i, double m_in_j,
    double m_out_i, double m_out_j, double A0, uint64_t& rng);

// Shared FP64 commit for 2->2 inelastic baryon transitions: mode 1=NN->NDelta, 2=NN->DeltaDelta, 3=NN->NN*, 4=B*B->NN
PIQMD_HD void commit_two_baryon_inelastic_f64(
    const BatchView& st, int32_t gi, int32_t gj, int mode, double A0, uint64_t& rng)
{
    const Species si0 = st.species[gi], sj0 = st.species[gj];
    const double m_in_i = st.m_eff[gi], m_in_j = st.m_eff[gj];
    const double dm_s = pair_rmf_scalar_shift(si0, m_in_i, sj0, m_in_j);
    const int32_t Qtot = electric_charge(si0) + electric_charge(sj0);
    const bool flip = (rng_uniform(rng) < 0.50);
    const int32_t g1 = flip ? gj : gi, g2 = flip ? gi : gj;
    const double u = rng_uniform(rng);

    if (mode == 1) {
        if (Qtot == 2)      { st.species[g1] = (u < 0.75) ? Species::Neutron : Species::Proton;  st.species[g2] = (u < 0.75) ? Species::DeltaPP : Species::DeltaP; }
        else if (Qtot == 1) { st.species[g1] = (u < 0.50) ? Species::Proton  : Species::Neutron; st.species[g2] = (u < 0.50) ? Species::Delta0  : Species::DeltaP; }
        else                { st.species[g1] = (u < 0.75) ? Species::Proton  : Species::Neutron; st.species[g2] = (u < 0.75) ? Species::DeltaM  : Species::Delta0; }
    } else if (mode == 2) {
        if (Qtot == 2)      { st.species[g1] = (u < 0.60) ? Species::DeltaPP : Species::DeltaP;  st.species[g2] = (u < 0.60) ? Species::Delta0 : Species::DeltaP; }
        else if (Qtot == 1) { st.species[g1] = (u < 0.70) ? Species::DeltaPP : Species::DeltaP;  st.species[g2] = (u < 0.70) ? Species::DeltaM : Species::Delta0; }
        else                { st.species[g1] = (u < 0.60) ? Species::DeltaM  : Species::Delta0;  st.species[g2] = (u < 0.60) ? Species::DeltaP : Species::Delta0; }
    } else if (mode == 3) {
        if (Qtot == 2)      { st.species[g1] = Species::Proton;  st.species[g2] = Species::NStarP; }
        else if (Qtot == 1) { st.species[g1] = (u < 0.50) ? Species::Proton : Species::Neutron; st.species[g2] = (u < 0.50) ? Species::NStar0 : Species::NStarP; }
        else                { st.species[g1] = Species::Neutron; st.species[g2] = Species::NStar0; }
    } else {
        if (Qtot == 2)      { st.species[g1] = Species::Proton;  st.species[g2] = Species::Proton; }
        else if (Qtot == 1) { st.species[g1] = Species::Proton;  st.species[g2] = Species::Neutron; }
        else                { st.species[g1] = Species::Neutron; st.species[g2] = Species::Neutron; }
    }

    st.m_eff[gi] = shifted_baryon_mass(st.species[gi], dm_s);
    st.m_eff[gj] = shifted_baryon_mass(st.species[gj], dm_s);
    sample_two_body_out_momenta(st.P[gi], st.P[gj], m_in_i, m_in_j, st.m_eff[gi], st.m_eff[gj], A0, rng);
    const double Ei_n = std::sqrt(st.P[gi].norm2() + st.m_eff[gi] * st.m_eff[gi]);
    const double Ej_n = std::sqrt(st.P[gj].norm2() + st.m_eff[gj] * st.m_eff[gj]);
    st.Ar[gi] = SymMat3::lorentz_contracted(A0, st.P[gi] * (1.0 / Ei_n), Ei_n / st.m_eff[gi]);
    st.Ar[gj] = SymMat3::lorentz_contracted(A0, st.P[gj] * (1.0 / Ej_n), Ej_n / st.m_eff[gj]);
    if (st.t_fo) {
        const double rloc = (0.5 * (st.omega0[gi] + st.omega0[gj]) / 3.392) / 0.16;
        st.t_fo[gi] = st.t_fo[gj] = st.t_sim;
        st.rho_fo[gi] = st.rho_fo[gj] = rloc;
    }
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
    const double max_r2 = 25.0 / r_coef;
    const double p_coef = 1.0 / (2.0 * A_sum);
    const int32_t n = st.num_slots[b];
    for (int32_t k = 0; k < n; ++k) {
        if (k == skip_i || k == skip_j) continue;
        const int32_t gk = st.idx(b, k);
        if (st.species[gk] != s_nucleon) continue;
        const double r2 = (X_c - st.X[gk]).norm2();
        if (r2 >= max_r2) continue;
        const double eta = 0.5 * (1.0 + spin_a.dot(st.spin[gk]));
        if (eta <= 1e-6) continue;
        const double arg = r_coef * r2 + p_coef * (p_per_nuc - st.P[gk]).norm2();
        if (arg < 25.0) occ += eta * pref * std::exp(-arg);
    }
    return (occ < 1.0) ? occ : 1.0;
}

// Pure path-integral in-medium binding shift from m*/m zero-point kinetic energy + Pauli shift (zero n_Mott parameters!)
PIQMD_HD double in_medium_binding_mev(double dB0_mev, double A_int_fm2, double mu0_mev, double m_star_ratio, double f_pauli_sum, double alpha_pauli = 0.85) {
    const double r_m = (m_star_ratio > 0.40) ? m_star_ratio : 0.40;
    const double T_zp0_mev = (3.0 * A_int_fm2 * HBARC_MEV_FM * HBARC_MEV_FM) / (2.0 * mu0_mev);
    return dB0_mev - T_zp0_mev * ((1.0 / r_m - 1.0) + alpha_pauli * f_pauli_sum);
}

// Parameter-free 3-packet single-collision contact recoil bandwidth [MeV]:
//   omega_rec = sqrt(3) * (3 A_0 (hbar c)^2) / (2 m_N)  (= 37.28 MeV for sigma_0 = 0.85 fm)
PIQMD_HD double default_contact_recoil_bandwidth_mev(double sigma0_fm) {
    const double A0 = 1.0 / (4.0 * sigma0_fm * sigma0_fm);
    const double omega_1 = (3.0 * A0 * HBARC_MEV_FM * HBARC_MEV_FM) / (2.0 * 938.918);
    return 1.7320508075688772 * omega_1;
}

PIQMD_HD double effective_recoil_bandwidth_mev(const ModelParams& params) {
    if (params.omega_rec_mev >= 0.0) return params.omega_rec_mev;
    return params.dynamic_energy_widths ? default_contact_recoil_bandwidth_mev(params.sigma0_fm) : 0.0;
}

// Bath-free 3-body impulse catalysis rate [fm^-1] for 1 + 2 + k -> C + k' using dynamic spatial & energy widths
// convolved with single-collision contact recoil bandwidth omega_rec and Mossbauer recoil shift (Option 2)
PIQMD_HD double eval_3body_capture_rate(
    const BatchView& st, int32_t b, int32_t gi, int32_t gj,
    Species s_out, double W_spin, double A_int_fm2,
    double delta_B_mev, double gamma_res_mev, double sigma0_fm,
    uint64_t& rng, int32_t& gk_chosen, double omega_rec_mev = -1.0, double precomputed_W_sp = -1.0)
{
    gk_chosen = -1;
    if (W_spin <= 0.0) return 0.0;
    const double B1 = static_cast<double>(baryon_number(st.species[gi]));
    const double B2 = static_cast<double>(baryon_number(st.species[gj]));
    const double B12 = B1 + B2;
    const double w1 = B1 / B12;
    const Vec3 r_12 = st.X[gi] - st.X[gj];
    const Vec3 q_12 = (st.P[gi] * B2 - st.P[gj] * B1) * (1.0 / B12);
    const double W_sp = (precomputed_W_sp >= 0.0)
        ? precomputed_W_sp
        : cluster_jacobi_wigner_overlap(
              r_12, q_12, B1, B2, A_int_fm2, sigma0_fm, &st.Ar[gi], &st.Ar[gj], &st.Ai[gi], &st.Ai[gj]);
    if (W_spin * W_sp <= 1e-12) return 0.0;

    const double om_rec = (omega_rec_mev >= 0.0) ? omega_rec_mev : default_contact_recoil_bandwidth_mev(sigma0_fm);
    const double m1 = st.m_eff[gi], m2 = st.m_eff[gj];
    const double mu_12 = (m1 * m2) / (m1 + m2);
    const double dE_mev = ((q_12.norm2() / (2.0 * mu_12)) * HBARC_MEV_FM) + delta_B_mev;
    const double m_rat = (m1 + m2) / (bare_mass_fm_inv(st.species[gi]) + bare_mass_fm_inv(st.species[gj]));
    const double mC_eff = bare_mass_fm_inv(s_out) * m_rat;
    const Vec3 X_cm = st.X[gi] * w1 + st.X[gj] * (1.0 - w1);
    const double E1 = std::sqrt(st.P[gi].norm2() + m1 * m1);
    const double E2 = std::sqrt(st.P[gj].norm2() + m2 * m2);
    const SymMat3 Sig1 = regulated_spatial_cov(st.Ar[gi], B1);
    const SymMat3 Sig2 = regulated_spatial_cov(st.Ar[gj], B2);
    const double sigE1 = (st.ZEr && st.ZEi) ? particle_sigma_E_mev(st.ZEr[gi], st.ZEi[gi]) : 0.0;
    const double sigE2 = (st.ZEr && st.ZEi) ? particle_sigma_E_mev(st.ZEr[gj], st.ZEi[gj]) : 0.0;

    double sum_gamma_S = 0.0;
    const int32_t n = st.num_slots[b];
    for (int32_t k = 0; k < n; ++k) {
        const int32_t gk = st.idx(b, k);
        const Species sk = st.species[gk];
        if (gk == gi || gk == gj || sk == Species::Inactive) continue;
        if ((st.X[gk] - X_cm).norm2() > 20.25) continue;

        const double mk = st.m_eff[gk];
        const double Ek = std::sqrt(st.P[gk].norm2() + mk * mk);
        const double E_tot = E1 + E2 + Ek;
        const Vec3 P_tot = st.P[gi] + st.P[gj] + st.P[gk];
        const double s3 = E_tot * E_tot - P_tot.norm2();
        const double sum_m = mC_eff + mk, diff_m = mC_eff - mk;
        if (s3 <= sum_m * sum_m + 1e-8) continue;

        const int32_t Bk_i = baryon_number(sk);
        const double Bk_eff = (Bk_i > 0) ? static_cast<double>(Bk_i) : 0.35;
        const SymMat3 Sigk = regulated_spatial_cov(st.Ar[gk], std::max(1.0, Bk_eff));
        const double G1k = packet_spatial_overlap_density(st.X[gi] - st.X[gk], Sig1 + Sigk);
        const double G2k = packet_spatial_overlap_density(st.X[gj] - st.X[gk], Sig2 + Sigk);
        if (G1k + G2k <= 1e-12) continue;

        const double sqs = std::sqrt(s3);
        const double p_out = std::sqrt((s3 - sum_m * sum_m) * (s3 - diff_m * diff_m)) / (2.0 * sqs);
        const double EC_cm = std::sqrt(p_out * p_out + mC_eff * mC_eff);
        const double Ek_cm = std::sqrt(p_out * p_out + mk * mk);
        const double mu_Ck = (EC_cm * Ek_cm) / sqs;
        const double v_rel = std::min(0.95, p_out / std::max(1e-6, mu_Ck));
        const double T_lab_gev = std::max(0.015, 0.5 * 0.9389 * v_rel * v_rel);
        // Use Cugnon baryon-baryon cross section for baryon catalysts, and non-resonant background ~10 mb for mesons
        const double sig_fm2 = (Bk_i > 0)
            ? (0.1 * std::min(135.0, 26.5 + 3.5 / (0.042 + T_lab_gev)) * (m_rat * m_rat))
            : (1.0 * (m_rat * m_rat));

        double J1 = 1.0, J2 = 1.0;
        if (Bk_i > 0) {
            const double mu_1k = (m1 * mk) / (m1 + mk);
            const double mu_2k = (m2 * mk) / (m2 + mk);
            J1 = std::min(3.5, (mu_Ck / mu_1k) * (mu_Ck / mu_1k));
            J2 = std::min(3.5, (mu_Ck / mu_2k) * (mu_Ck / mu_2k));
        }
        const double q1_rel = (B2 / B12) * p_out;
        const double q2_rel = (B1 / B12) * p_out;
        const double F1 = 1.0 - std::exp(-(q1_rel * q1_rel) / (4.0 * A_int_fm2));
        const double F2 = 1.0 - std::exp(-(q2_rel * q2_rel) / (4.0 * A_int_fm2));
        // Hadronic meson-exchange vertex form factor above cold Fermi recoil baseline (Lambda_had = 600 MeV)
        const double lam2_fm = (600.0 / HBARC_MEV_FM) * (600.0 / HBARC_MEV_FM);
        const double ff_had = lam2_fm / (lam2_fm + std::max(0.0, p_out * p_out - 3.6));

        const double gamma_k = st.wt(gk) * v_rel * sig_fm2 * ff_had
            * (std::cbrt(B1 * Bk_eff * B1 * Bk_eff) * J1 * F1 * G1k
             + std::cbrt(B2 * Bk_eff * B2 * Bk_eff) * J2 * F2 * G2k);
        const double sigEk = (st.ZEr && st.ZEi) ? particle_sigma_E_mev(st.ZEr[gk], st.ZEi[gk]) : 0.0;
        // Total effective single-collision energy window omega_eff^2 = omega_rec^2 + (Sigma_{E,12k}^off)^2 + Gamma_res^2
        const double omega_eff = std::sqrt(om_rec * om_rec
                                         + sigE1 * sigE1 + sigE2 * sigE2 + sigEk * sigEk
                                         + gamma_res_mev * gamma_res_mev);
        // Parameter-free Mossbauer recoil kinetic energy absorbed by (C, k') relative motion when bound (delta_B > 0):
        //   delta_E_rec = 3 A_int / (2 mu_Ck*)  [scaled to 0 when om_rec == 0 in strict --fixed-w on-shell tests]
        const double dE_rec_mev = (delta_B_mev > 0.0 && om_rec > 0.0)
            ? ((3.0 * A_int_fm2 * HBARC_MEV_FM) / (2.0 * std::max(0.5, mu_Ck)))
            : 0.0;
        const double w_k = gamma_k * energy_gaussian_overlap(dE_mev - dE_rec_mev, omega_eff);
        if (w_k > 0.0) {
            sum_gamma_S += w_k;
            if (rng_uniform(rng) * sum_gamma_S < w_k) gk_chosen = gk;
        }
    }
    return W_spin * W_sp * sum_gamma_S;
}

PIQMD_HD void merge_two_into_cluster(
    const BatchView& st, int32_t gi, int32_t gj, Species s_out, const Vec3& spin_out,
    int32_t b = -1, int32_t gk_recoil = -1)
{
    const double B1 = static_cast<double>(baryon_number(st.species[gi]));
    const double B2 = static_cast<double>(baryon_number(st.species[gj]));
    const double w1 = B1 / (B1 + B2);
    const double m_rat_in = (st.m_eff[gi] + st.m_eff[gj])
                          / (bare_mass_fm_inv(st.species[gi]) + bare_mass_fm_inv(st.species[gj]));
    const double mC_eff = bare_mass_fm_inv(s_out) * m_rat_in;
    const Vec3 X_cm = st.X[gi] * w1 + st.X[gj] * (1.0 - w1);
    const Vec3 P1 = st.P[gi], P2 = st.P[gj];
    const double m1 = st.m_eff[gi], m2 = st.m_eff[gj];
    Vec3 P_out = P1 + P2;

    // Exact microcanonical 4-momentum conservation: transfer +Delta E* to catalyzing neighbor k (1+2+k -> C+k')
    if (b >= 0) {
        int32_t gk_best = gk_recoil;
        if (gk_best < 0) {
            double d2_best = 20.25;
            const int32_t n = st.num_slots[b];
            for (int32_t k = 0; k < n; ++k) {
                const int32_t gk = st.idx(b, k);
                if (gk == gi || gk == gj || st.species[gk] == Species::Inactive) continue;
                if (std::fabs(st.wt(gk) - st.wt(gi)) > 1e-9) continue;
                const double d2 = (st.X[gk] - X_cm).norm2();
                if (d2 < d2_best) { d2_best = d2; gk_best = gk; }
            }
        }
        if (gk_best >= 0 && std::fabs(st.wt(gk_best) - st.wt(gi)) <= 1e-9) {
            const double mk = st.m_eff[gk_best];
            const Vec3 Pk = st.P[gk_best];
            const double E_tot = std::sqrt(P1.norm2() + m1 * m1) + std::sqrt(P2.norm2() + m2 * m2) + std::sqrt(Pk.norm2() + mk * mk);
            const Vec3 P_tot = P1 + P2 + Pk;
            const double s3 = E_tot * E_tot - P_tot.norm2();
            const double sum_m = mC_eff + mk, diff_m = mC_eff - mk;
            if (s3 > sum_m * sum_m + 1e-8) {
                const double sqs = std::sqrt(s3);
                const double p_cm = std::sqrt((s3 - sum_m * sum_m) * (s3 - diff_m * diff_m)) / (2.0 * sqs);
                const Vec3 beta = P_tot * (1.0 / E_tot);
                const double b2 = beta.norm2();
                const double gam = 1.0 / std::sqrt(std::max(1e-9, 1.0 - b2));
                const double Ek = std::sqrt(Pk.norm2() + mk * mk);
                const Vec3 pk_cm = Pk + beta * (((gam - 1.0) * beta.dot(Pk) / (b2 > 1e-12 ? b2 : 1.0)) - gam * Ek);
                const double pkn = pk_cm.norm();
                const Vec3 dir_k = (pkn > 1e-9) ? (pk_cm * (1.0 / pkn)) : Vec3{0.0, 0.0, 1.0};
                const Vec3 pk_new_cm = dir_k * p_cm;
                const double Ek_new_cm = std::sqrt(p_cm * p_cm + mk * mk);
                const Vec3 Pk_new = pk_new_cm + beta * (((gam - 1.0) * beta.dot(pk_new_cm) / (b2 > 1e-12 ? b2 : 1.0)) + gam * Ek_new_cm);
                st.P[gk_best] = Pk_new;
                P_out = P_tot - Pk_new; // Exact E_C + E_k' = E_1 + E_2 + E_k AND P_C + P_k' = P_1 + P_2 + P_k!
            }
        }
    }

    st.species[gi] = s_out;
    st.X[gi] = X_cm;
    st.P[gi] = P_out;
    st.Ar[gi] = st.Ar[gi] + st.Ar[gj];
    st.Ai[gi] = st.Ai[gi] + st.Ai[gj];
    if (st.ZEr && st.ZEi) {
        st.ZEr[gi] = st.ZEr[gi] * w1 + st.ZEr[gj] * (1.0 - w1);
        st.ZEi[gi] = st.ZEi[gi] * w1 + st.ZEi[gj] * (1.0 - w1);
        clamp_energy_width_z(st.ZEr[gi], st.ZEi[gi]);
    }
    st.spin[gi] = spin_out;
    st.m_eff[gi] = mC_eff;
    st.species[gj] = Species::Inactive;
    if (st.t_fo) {
        st.t_fo[gi] = st.t_sim;
        st.rho_fo[gi] = (0.5 * (st.omega0[gi] + st.omega0[gj]) / 3.392) / 0.16;
        st.from_res[gi] = 0;
    }
}

// Weighted 2->1 hypernuclear merger conserving sum(w_k B_k), sum(w_k Q_k), and sum(w_k S_k) = 0 identically!
PIQMD_HD void merge_strange_hypernucleus(
    const BatchView& st, int32_t g_core, int32_t g_strange, Species s_out, const Vec3& spin_out)
{
    const double wc = st.wt(g_core), ws = st.wt(g_strange);
    const double Bc = static_cast<double>(baryon_number(st.species[g_core]));
    const double Bs = static_cast<double>(baryon_number(st.species[g_strange]));
    const double f_c = Bc / (Bc + Bs);
    const double m_rat = (st.m_eff[g_core] + st.m_eff[g_strange])
                       / (bare_mass_fm_inv(st.species[g_core]) + bare_mass_fm_inv(st.species[g_strange]));
    st.species[g_strange] = s_out;
    st.X[g_strange] = st.X[g_core] * f_c + st.X[g_strange] * (1.0 - f_c);
    st.P[g_strange] = st.P[g_core] + st.P[g_strange];
    st.Ar[g_strange] = st.Ar[g_core] + st.Ar[g_strange];
    st.Ai[g_strange] = st.Ai[g_core] + st.Ai[g_strange];
    if (st.ZEr && st.ZEi) {
        st.ZEr[g_strange] = st.ZEr[g_core] * f_c + st.ZEr[g_strange] * (1.0 - f_c);
        st.ZEi[g_strange] = st.ZEi[g_core] * f_c + st.ZEi[g_strange] * (1.0 - f_c);
        clamp_energy_width_z(st.ZEr[g_strange], st.ZEi[g_strange]);
    }
    st.spin[g_strange] = spin_out;
    st.m_eff[g_strange] = bare_mass_fm_inv(s_out) * m_rat;
    if (st.t_fo) {
        st.t_fo[g_strange] = st.t_sim;
        st.rho_fo[g_strange] = (0.5 * (st.omega0[g_core] + st.omega0[g_strange]) / 3.392) / 0.16;
        st.from_res[g_strange] = 0;
    }
    if (st.weight && wc > ws + 1e-12) {
        st.weight[g_core] = wc - ws;
    } else {
        st.species[g_core] = Species::Inactive;
    }
}

// Bath-free microcanonical 2-body-to-3-body collisional breakup C + k -> 1 + 2 + k' (exact 4-momentum conservation)
PIQMD_HD bool try_3body_collisional_breakup(
    const BatchView& st, int32_t b, int32_t gi,
    Species s1, Species s2, double A_int_fm2, double dB_star_mev,
    double pauli_fac, double A0, double dt, const ModelParams& params, uint64_t& rng,
    bool preserve_spin_on_1 = false, bool preserve_spin_on_2 = false)
{
    if (pauli_fac <= 1e-6) return false;
    const double BC = static_cast<double>(baryon_number(st.species[gi]));
    const double B1 = static_cast<double>(baryon_number(s1));
    const double B2 = static_cast<double>(baryon_number(s2));
    const double mC = st.m_eff[gi];
    const double m_rat = mC / bare_mass_fm_inv(st.species[gi]);
    const double m1 = bare_mass_fm_inv(s1) * m_rat;
    const double m2 = bare_mass_fm_inv(s2) * m_rat;
    const double EC = std::sqrt(st.P[gi].norm2() + mC * mC);
    const SymMat3 SigC = regulated_spatial_cov(st.Ar[gi], BC);
    const double q_sig = params.mu_sigma_fm2 / (1.0 + 0.5 * params.mu_sigma_fm2 / A0);
    const double f_in1 = 1.0 - std::pow(1.0 + ((B2 / BC) * (B2 / BC)) * q_sig / A_int_fm2, -1.5);
    const double f_in2 = 1.0 - std::pow(1.0 + ((B1 / BC) * (B1 / BC)) * q_sig / A_int_fm2, -1.5);
    const double f_inel = 0.5 * (f_in1 + f_in2);
    // Exact Saha wave-packet momentum phase-space scale 2 * T_pkt = 2 * (A_pkt_rel + A_int) * (hbar*c)^2 / mu_12
    const double mu12_mev = ((B1 * B2) / BC) * 938.918 * m_rat;
    const double A_pkt_rel = ((B1 * B2) / BC) * A0;
    const double two_T_pkt_mev = (2.0 * (A_pkt_rel + A_int_fm2) * HBARC_MEV_FM * HBARC_MEV_FM) / std::max(100.0, mu12_mev);

    double sum_rate = 0.0;
    int32_t gk_chosen = -1;
    const int32_t n = st.num_slots[b];
    for (int32_t k = 0; k < n; ++k) {
        const int32_t gk = st.idx(b, k);
        const Species sk = st.species[gk];
        if (gk == gi || sk == Species::Inactive) continue;
        if ((st.X[gk] - st.X[gi]).norm2() > 20.25) continue;

        const double mk = st.m_eff[gk];
        const double Ek = std::sqrt(st.P[gk].norm2() + mk * mk);
        const double s_ck = (EC + Ek) * (EC + Ek) - (st.P[gi] + st.P[gk]).norm2();
        const double m_th = m1 + m2 + mk;
        if (s_ck <= m_th * m_th + 1e-8) continue;

        const double sqs = std::sqrt(s_ck);
        const double eps_ex_mev = (sqs - m_th) * HBARC_MEV_FM;
        const double sum_in = mC + mk, diff_in = mC - mk;
        if (s_ck <= sum_in * sum_in + 1e-8) continue;
        const double p_in = std::sqrt((s_ck - sum_in * sum_in) * (s_ck - diff_in * diff_in)) / (2.0 * sqs);
        const double mu_in = (std::sqrt(p_in * p_in + mC * mC) * std::sqrt(p_in * p_in + mk * mk)) / sqs;
        const double v_rel = std::min(0.95, p_in / std::max(1e-6, mu_in));

        const int32_t Bk_i = baryon_number(sk);
        const double Bk_eff = (Bk_i > 0) ? static_cast<double>(Bk_i) : 0.35;
        const double T_lab_gev = std::max(0.015, 0.5 * 0.9389 * v_rel * v_rel);
        // Match catalyst cross section identically to eval_3body_capture_rate for exact 3<->2 detailed balance
        const double sig_fm2 = (Bk_i > 0)
            ? (0.1 * std::min(135.0, 26.5 + 3.5 / (0.042 + T_lab_gev)) * (m_rat * m_rat))
            : (1.0 * (m_rat * m_rat));

        const SymMat3 Sigk = regulated_spatial_cov(st.Ar[gk], std::max(1.0, Bk_eff));
        const double G_ck = packet_spatial_overlap_density(st.X[gi] - st.X[gk], SigC + Sigk);
        if (G_ck <= 1e-12) continue;

        // Exact Saha / Glauber 2->3 stripping factor: preserves (eps_ex)^1.5 near threshold (zero double-counting!)
        // with constant packet momentum scale 2*T_pkt + 3*dB* barrier and high-sqrt(s) 3-body continuum opening!
        const double p_th = std::pow(eps_ex_mev / (eps_ex_mev + two_T_pkt_mev + 3.0 * std::max(0.0, dB_star_mev)), 1.5);
        const double ph3_open = std::min(2.15, 1.0 + 0.34 * std::max(0.0, eps_ex_mev - 42.0) / std::max(20.0, two_T_pkt_mev));
        const double rk = st.wt(gk) * pauli_fac * f_inel * ph3_open * p_th
                        * std::cbrt(BC * Bk_eff * BC * Bk_eff) * v_rel * sig_fm2 * G_ck;
        if (rk > 0.0) {
            sum_rate += rk;
            if (rng_uniform(rng) * sum_rate < rk) gk_chosen = gk;
        }
    }
    if (sum_rate <= 0.0 || gk_chosen < 0 || rng_uniform(rng) >= (1.0 - std::exp(-sum_rate * dt))) return false;
    const int32_t slot2 = find_free_slot(st, b);
    if (slot2 < 0) return false;
    const int32_t g2 = st.idx(b, slot2);
    const Vec3 sp_orig = st.spin[gi];

    if (std::fabs(st.wt(gk_chosen) - st.wt(gi)) <= 1e-9) {
        const double mk = st.m_eff[gk_chosen];
        const Vec3 Pk = st.P[gk_chosen];
        const double Ek = std::sqrt(Pk.norm2() + mk * mk);
        const double E_tot = EC + Ek;
        const Vec3 P_tot = st.P[gi] + Pk;
        const double s_ck = E_tot * E_tot - P_tot.norm2();
        const double sqs = std::sqrt(s_ck);
        const double eps_ex = sqs - (m1 + m2 + mk);
        const double M12 = m1 + m2 + (0.15 + 0.55 * rng_uniform(rng)) * eps_ex;
        const double smA = M12 + mk, dmA = M12 - mk;
        const double pA = std::sqrt(std::max(0.0, (s_ck - smA * smA) * (s_ck - dmA * dmA))) / (2.0 * sqs);
        const Vec3 beta = P_tot * (1.0 / E_tot);
        const double b2 = beta.norm2();
        const double gam = 1.0 / std::sqrt(std::max(1e-9, 1.0 - b2));
        const Vec3 pk_cm = Pk + beta * (((gam - 1.0) * beta.dot(Pk) / (b2 > 1e-12 ? b2 : 1.0)) - gam * Ek);
        const Vec3 dir_k = (pk_cm.norm() > 1e-9) ? (pk_cm * (1.0 / pk_cm.norm())) : rng_isotropic_unit(rng);
        const Vec3 pk_new_cm = dir_k * pA;
        const double Ek_new_cm = std::sqrt(pA * pA + mk * mk);
        const Vec3 Pk_new = pk_new_cm + beta * (((gam - 1.0) * beta.dot(pk_new_cm) / (b2 > 1e-12 ? b2 : 1.0)) + gam * Ek_new_cm);
        const double Ek_new = std::sqrt(Pk_new.norm2() + mk * mk);
        st.P[gk_chosen] = Pk_new;

        const Vec3 P12 = P_tot - Pk_new;
        const double E12 = E_tot - Ek_new;
        const double smB = m1 + m2, dmB = m1 - m2;
        const double qB = std::sqrt(std::max(0.0, (M12 * M12 - smB * smB) * (M12 * M12 - dmB * dmB))) / (2.0 * M12);
        const Vec3 beta12 = P12 * (1.0 / E12);
        const double b12_2 = beta12.norm2();
        const double gam12 = 1.0 / std::sqrt(std::max(1e-9, 1.0 - b12_2));
        const Vec3 p1_cm = rng_isotropic_unit(rng) * qB;
        const double E1_cm = std::sqrt(qB * qB + m1 * m1);
        const Vec3 P1_new = p1_cm + beta12 * (((gam12 - 1.0) * beta12.dot(p1_cm) / (b12_2 > 1e-12 ? b12_2 : 1.0)) + gam12 * E1_cm);
        const Vec3 P2_new = P12 - P1_new;

        split_cluster_two_body(st, b, gi, slot2, s1, s2, 0.0, A0, rng);
        st.P[gi] = P1_new; st.m_eff[gi] = m1;
        st.P[g2] = P2_new; st.m_eff[g2] = m2;
    } else {
        split_cluster_two_body(st, b, gi, slot2, s1, s2, 0.25, A0, rng);
    }
    if (preserve_spin_on_1) st.spin[gi] = sp_orig;
    if (preserve_spin_on_2) st.spin[g2] = sp_orig;
    return true;
}

// Associated strangeness production: BB -> B' + Lambda + K^{+,0} and pi + N -> Lambda + K^{+,0}
PIQMD_HD bool try_associated_strangeness_pair(
    const BatchView& st, int32_t b, int32_t gi, int32_t gj,
    double R2, double A0, double dt, const ModelParams& params, uint64_t& rng)
{
    const Species si = st.species[gi], sj = st.species[gj];
    const bool bb_chan = (is_nucleon(si) || is_delta(si) || is_nstar(si)) && (is_nucleon(sj) || is_delta(sj) || is_nstar(sj));
    const bool pi_chan = (is_pion(si) && is_nucleon(sj)) || (is_nucleon(si) && is_pion(sj));
    if (!bb_chan && !pi_chan) return false;
    const double ws = 1.0 / static_cast<double>(std::max(1, params.strange_oversample));
    const double Ms = static_cast<double>(std::max(1, params.strange_oversample));

    const bool res_i = is_delta(si) || is_nstar(si);
    const bool res_j = is_delta(sj) || is_nstar(sj);
    const double m0_i = res_i ? (1082.0 / HBARC_MEV_FM) : bare_mass_fm_inv(si);
    const double m0_j = res_j ? (1082.0 / HBARC_MEV_FM) : bare_mass_fm_inv(sj);
    const Vec3 pk_i = st.P[gi] - st.omega_vec[gi] * static_cast<double>(baryon_number(si));
    const Vec3 pk_j = st.P[gj] - st.omega_vec[gj] * static_cast<double>(baryon_number(sj));
    const double Ei = std::sqrt(pk_i.norm2() + m0_i * m0_i);
    const double Ej = std::sqrt(pk_j.norm2() + m0_j * m0_j);
    const Vec3 P_tot = st.P[gi] + st.P[gj];
    const double s_bare = (Ei + Ej) * (Ei + Ej) - (pk_i + pk_j).norm2();
    if (s_bare <= 0.0) return false;
    const double sqrt_s_gev = (std::sqrt(s_bare) * HBARC_MEV_FM) * 1e-3;
    // Repulsive Weinberg-Tomozawa KN (+22 MeV * rho/n0) + SU(6) 1/3 vector shift raises sub-threshold BYK cost (~+70 MeV at 2 n0)
    const double dm_N_gev = std::max(0.0, (938.918 - std::min(st.m_eff[gi], st.m_eff[gj]) * HBARC_MEV_FM) * 1e-3);
    const double s0_gev = bb_chan ? (2.548 + 0.165 * dm_N_gev) : (1.630 + 0.100 * dm_N_gev);
    const double eps_gev = sqrt_s_gev - s0_gev;
    if (eps_gev <= 0.0) return false;

    double rate_fm = 0.0;
    if (bb_chan) {
        // Exact 3-body Dalitz threshold phase-space scaling Phi_3(eps) ~ eps^2 for BB -> N' + Lambda + K
        const double isof = (res_i && res_j) ? 0.020 : ((res_i || res_j) ? 0.032 : 1.0);
        rate_fm = 0.0560 * isof * std::exp(-0.5 * A0 * R2) * (eps_gev * eps_gev) / (1.0 + 3.40 * eps_gev * std::sqrt(eps_gev));
    } else {
        // 2-body threshold phase-space scaling Phi_2(eps) ~ sqrt(eps) for pi + N -> Lambda + K
        rate_fm = 0.00085 * std::exp(-0.5 * A0 * R2) * std::sqrt(eps_gev) / (1.0 + 2.2 * eps_gev);
    }
    if (rng_uniform(rng) >= (1.0 - std::exp(-Ms * rate_fm * dt))) return false;

    int32_t g_don1 = -1, g_don2 = -1, Q_kaon = 0;
    if (bb_chan) {
        const int32_t Qi = electric_charge(si), Qj = electric_charge(sj);
        const bool ok_i = (Qi == 0 || Qi == 1) && (st.wt(gi) >= ws - 1e-12);
        const bool ok_j = (Qj == 0 || Qj == 1) && (st.wt(gj) >= ws - 1e-12);
        if (ok_i && ok_j)      g_don1 = (rng_uniform(rng) < 0.5) ? gi : gj;
        else if (ok_i)         g_don1 = gi;
        else if (ok_j)         g_don1 = gj;
        else                   return false;
        Q_kaon = electric_charge(st.species[g_don1]); // 0 -> K0, +1 -> K+ (exact B, Q, S conservation!)
    } else {
        const int32_t Qsum = electric_charge(si) + electric_charge(sj);
        if ((Qsum != 0 && Qsum != 1) || st.wt(gi) < ws - 1e-12 || st.wt(gj) < ws - 1e-12) return false;
        g_don1 = gi;
        g_don2 = gj;
        Q_kaon = Qsum;
    }

    const int32_t slot_L = find_free_slot(st, b);
    if (slot_L < 0) return false;
    const int32_t gL = st.idx(b, slot_L);
    st.species[gL] = Species::Lambda; // Reserve slot_L before searching slot_K!
    const int32_t slot_K = find_free_slot(st, b);
    if (slot_K < 0) { st.species[gL] = Species::Inactive; return false; }
    const int32_t gK = st.idx(b, slot_K);

    // Dock weight ws from donor(s) so sum(w_k B_k), sum(w_k Q_k), sum(w_k S_k) are invariant to 1e-16!
    auto dock_wt = [&](int32_t gd) {
        if (gd < 0) return;
        const double w_rem = st.wt(gd) - ws;
        if (st.weight && w_rem > 1e-12) st.weight[gd] = w_rem;
        else                            st.species[gd] = Species::Inactive;
    };
    dock_wt(g_don1);
    dock_wt(g_don2);

    const Vec3 X_vtx = (st.X[gi] + st.X[gj]) * 0.5;
    const Vec3 v_pair = P_tot * (1.0 / (Ei + Ej));
    const double q_cm = std::sqrt(std::max(0.01, 0.72 * eps_gev)) * (1000.0 / HBARC_MEV_FM);
    const Vec3 q_dir = rng_isotropic_unit(rng) * q_cm;
    const Species sK = (Q_kaon == 1) ? Species::KaonP : Species::Kaon0;
    const double mL = bare_mass_fm_inv(Species::Lambda), mK = bare_mass_fm_inv(sK);
    const double fL = bb_chan ? 0.44 : (mL / (mL + mK));
    const double fK = bb_chan ? 0.21 : (mK / (mL + mK));

    st.species[gL] = Species::Lambda;
    st.X[gL] = X_vtx;
    st.P[gL] = P_tot * fL + q_dir;
    const double EL = std::sqrt(st.P[gL].norm2() + mL * mL);
    st.Ar[gL] = SymMat3::lorentz_contracted(A0, v_pair, EL / mL);
    st.Ai[gL] = {};
    if (st.ZEr && st.ZEi) { st.ZEr[gL] = initial_ze_real(A0); st.ZEi[gL] = 0.0; }
    Vec3 sp_lam = params.unpolarized_lambda_birth
        ? Vec3{}
        : sample_lambda_vortical_spin(st, b, X_vtx, st.P[gL], 40.0, A0, rng);
    // Above +77 MeV Sigma0-Lambda mass gap, primary Sigma0 -> Lambda + gamma M1 decay flips spin by -1/3!
    int32_t is_sig0 = 0;
    if (eps_gev > 0.077) {
        const double f_sig0 = 0.30 * (eps_gev - 0.077) / ((eps_gev - 0.077) + 0.12);
        if (rng_uniform(rng) < f_sig0) { is_sig0 = 1; sp_lam = sp_lam * (-1.0 / 3.0); }
    }
    st.spin[gL] = sp_lam;
    st.m_eff[gL] = mL - 0.6667 * std::max(0.0, bare_mass_fm_inv(Species::Proton) - std::min(st.m_eff[gi], st.m_eff[gj]));
    st.omega0[gL] = 0.5 * (st.omega0[gi] + st.omega0[gj]);
    st.omega_vec[gL] = (st.omega_vec[gi] + st.omega_vec[gj]) * 0.5;
    if (st.weight)   st.weight[gL] = ws;
    if (st.from_res) st.from_res[gL] = is_sig0;
    if (st.t_fo)     { st.t_fo[gL] = st.t_sim; st.rho_fo[gL] = (st.omega0[gL] / 3.392) / 0.16; }

    st.species[gK] = sK;
    st.X[gK] = X_vtx;
    st.P[gK] = P_tot * fK - q_dir;
    st.Ar[gK] = SymMat3::identity(A0);
    st.Ai[gK] = {};
    if (st.ZEr && st.ZEi) { st.ZEr[gK] = initial_ze_real(A0); st.ZEi[gK] = 0.0; }
    st.spin[gK] = {};
    st.m_eff[gK] = mK;
    st.omega0[gK] = 0.0;
    st.omega_vec[gK] = {};
    if (st.weight) st.weight[gK] = ws;
    if (st.t_fo)   { st.t_fo[gK] = st.t_sim; st.rho_fo[gK] = (st.omega0[gL] / 3.392) / 0.16; st.from_res[gK] = 0; }
    return true;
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
        if (params.enable_inelastic && (is_delta(si) || is_nstar(si))) {
            const double gamma_mev = is_nstar(si) ? 190.0 : 118.0;
            const double Gamma_res = gamma_mev / HBARC_MEV_FM;
            const double m_i = st.m_eff[gi];
            const double E_i = std::sqrt(st.P[gi].norm2() + m_i * m_i);
            const double p_dec = 1.0 - std::exp(-Gamma_res * (m_i / E_i) * dt);
            if (rng_uniform(rng) < p_dec) {
                const int32_t slot_pi = find_free_slot(st, b);
                if (slot_pi >= 0) {
                    const int32_t gpi = st.idx(b, slot_pi);
                    Species sB = Species::Proton, sPi = Species::Pion0;
                    if (is_nstar(si)) {
                        sample_nstar_decay_products(si, rng, sB, sPi);
                    } else {
                        const int32_t Q = electric_charge(si);
                        if (Q == 2)      { sB = Species::Proton;  sPi = Species::PionP; }
                        else if (Q == 1) { if (rng_uniform(rng) < (2.0 / 3.0)) { sB = Species::Proton; sPi = Species::Pion0; } else { sB = Species::Neutron; sPi = Species::PionP; } }
                        else if (Q == 0) { if (rng_uniform(rng) < (2.0 / 3.0)) { sB = Species::Neutron; sPi = Species::Pion0; } else { sB = Species::Proton; sPi = Species::PionM; } }
                        else             { sB = Species::Neutron; sPi = Species::PionM; }
                    }
                    decay_baryon_resonance_kallen(st, gi, gpi, sB, sPi, A0, rng, false, gamma_mev);
                }
            } else if (params.dynamic_widths) {
                const SymMat3 Sig_i = st.Ar[gi].inv() * 0.25;
                const SymMat3 C_mom_i = st.Ar[gi] + sym_sandwich(st.Ai[gi], Sig_i) * 4.0;
                st.P[gi] += C_mom_i.mul_vec(st.P[gi]) * ((Gamma_res * m_i / (E_i * E_i * E_i)) * dt);
            }
        } else if (params.enable_deuteron && si == Species::Deuteron) {
            // Bath-free breakup: zero-point unbinding when dB* <= 0, or microcanonical d + k -> p + n + k' when dB* > 0
            const double m_rat = st.m_eff[gi] / bare_mass_fm_inv(si);
            const Vec3 p_nuc = st.P[gi] * 0.5;
            const double fp = pauli_cluster_constituent_occ(st, b, i, -1, Species::Proton,  st.X[gi], p_nuc, st.spin[gi], 0.130, A0);
            const double fn = pauli_cluster_constituent_occ(st, b, i, -1, Species::Neutron, st.X[gi], p_nuc, st.spin[gi], 0.130, A0);
            const double dB_star = in_medium_binding_mev(2.22457, 0.065, 0.5 * 938.918, m_rat, fp + fn, params.alpha_pauli);
            if (dB_star <= 0.0) {
                const double rate_ub = std::min(0.80, (-dB_star) / HBARC_MEV_FM);
                if (rate_ub > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-rate_ub * dt))) {
                    const int32_t slot_n = find_free_slot(st, b);
                    if (slot_n >= 0) {
                        const Vec3 sp_d = st.spin[gi];
                        const double q_zp = std::sqrt(std::max(0.0, -dB_star) / HBARC_MEV_FM * bare_mass_fm_inv(Species::Proton));
                        split_cluster_two_body(st, b, gi, slot_n, Species::Proton, Species::Neutron, q_zp, A0, rng);
                        st.spin[gi] = st.spin[st.idx(b, slot_n)] = sp_d;
                    }
                }
            } else {
                try_3body_collisional_breakup(
                    st, b, gi, Species::Proton, Species::Neutron, 0.065, dB_star,
                    (1.0 - fp) * (1.0 - fn), A0, dt, params, rng, true, true);
            }
        } else if (params.enable_deuteron && params.enable_light_clusters &&
                   (si == Species::Triton || si == Species::Helium3 || si == Species::Helium4))
        {
            // Bath-free breakup for bound t, 3He, 4He: zero-point unbinding or microcanonical C + k -> 1 + 2 + k'
            const double m_rat = st.m_eff[gi] / bare_mass_fm_inv(si);
            const Vec3 p_nuc = st.P[gi] * (1.0 / static_cast<double>(baryon_number(si)));
            const double A_cn = (si == Species::Helium4) ? 0.310 : 0.210;
            const double fp = pauli_cluster_constituent_occ(st, b, i, -1, Species::Proton,  st.X[gi], p_nuc, st.spin[gi], A_cn, A0);
            const double fn = pauli_cluster_constituent_occ(st, b, i, -1, Species::Neutron, st.X[gi], p_nuc, st.spin[gi], A_cn, A0);
            const double dB0  = (si == Species::Helium4) ? 19.814 : ((si == Species::Triton) ? 6.257 : 5.493);
            const double Aint = (si == Species::Helium4) ? 0.155  : 0.105;
            const double mu0  = ((si == Species::Helium4) ? 0.75 : (2.0 / 3.0)) * 938.918;
            const double dB_star = in_medium_binding_mev(dB0, Aint, mu0, m_rat, fp + fn, params.alpha_pauli);
            const bool he4_tp = (si == Species::Helium4) ? (rng_uniform(rng) < 0.5) : false;
            const Species s1 = (si == Species::Triton || si == Species::Helium3) ? Species::Deuteron
                             : (he4_tp ? Species::Triton : Species::Helium3);
            const Species s2 = (si == Species::Triton) ? Species::Neutron
                             : ((si == Species::Helium3) ? Species::Proton : (he4_tp ? Species::Proton : Species::Neutron));
            if (dB_star <= 0.0) {
                const double rate_ub = std::min(0.80, (-dB_star) / HBARC_MEV_FM);
                if (rate_ub > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-rate_ub * dt))) {
                    const int32_t slot2 = find_free_slot(st, b);
                    if (slot2 >= 0) {
                        const double q_zp = std::sqrt(std::max(0.0, -dB_star) / HBARC_MEV_FM * bare_mass_fm_inv(Species::Proton));
                        split_cluster_two_body(st, b, gi, slot2, s1, s2, q_zp, A0, rng);
                    }
                }
            } else {
                try_3body_collisional_breakup(
                    st, b, gi, s1, s2, Aint, dB_star, (1.0 - fp) * (1.0 - fn), A0, dt, params, rng);
            }
        } else if (params.enable_deuteron && params.enable_light_clusters &&
                   (si == Species::Helium4Star || si == Species::Helium5 || si == Species::Lithium5))
        {
            // Continuum excited light nuclei: Breit-Wigner decay + dynamic energy-width collisional broadening
            const double gamma_mev = (si == Species::Helium4Star) ? 0.84 : ((si == Species::Helium5) ? 0.65 : 1.23);
            const double m_i = st.m_eff[gi];
            const double E_i = std::sqrt(st.P[gi].norm2() + m_i * m_i);
            const double sigE_0 = particle_sigma_E_mev(initial_ze_real(A0), 0.0);
            const double sigE_i = (st.ZEr && st.ZEi) ? particle_sigma_E_mev(st.ZEr[gi], st.ZEi[gi]) : sigE_0;
            const double d_sigE_coll = std::max(0.0, sigE_i - sigE_0);
            const double rate_dec = ((gamma_mev + 0.5 * d_sigE_coll) / HBARC_MEV_FM) * (m_i / E_i);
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
        } else if (params.enable_strangeness && params.enable_deuteron && is_hypernucleus(si)) {
            // Bath-free breakup for bound 3_Lambda H -> d + Lambda and 4_Lambda H/He -> t/3He + Lambda
            const double m_rat = st.m_eff[gi] / bare_mass_fm_inv(si);
            const Vec3 p_nuc = st.P[gi] * (1.0 / static_cast<double>(baryon_number(si)));
            const double A_cn = (si == Species::Hypertriton) ? 0.065 : 0.160;
            const double fp = pauli_cluster_constituent_occ(st, b, i, -1, Species::Proton,  st.X[gi], p_nuc, st.spin[gi], A_cn, A0);
            const double fn = pauli_cluster_constituent_occ(st, b, i, -1, Species::Neutron, st.X[gi], p_nuc, st.spin[gi], A_cn, A0);
            const double dB0  = (si == Species::Hypertriton) ? 0.250 : ((si == Species::HyperH4) ? 2.120 : 2.390);
            const double Aint = (si == Species::Hypertriton) ? 0.028 : 0.084;
            const double mu0  = (si == Species::Hypertriton) ? 701.0 : 800.0;
            const double dB_star = in_medium_binding_mev(dB0, Aint, mu0, m_rat, 0.35 * (fp + fn), params.alpha_pauli);
            const Species sCore = (si == Species::Hypertriton) ? Species::Deuteron
                                : ((si == Species::HyperH4) ? Species::Triton : Species::Helium3);
            if (dB_star <= 0.0) {
                const double rate_ub = std::min(0.80, (-dB_star) / HBARC_MEV_FM);
                if (rate_ub > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-rate_ub * dt))) {
                    const int32_t slot2 = find_free_slot(st, b);
                    if (slot2 >= 0) {
                        const Vec3 sp_keep = st.spin[gi];
                        const double q_zp = std::sqrt(std::max(0.0, -dB_star) / HBARC_MEV_FM * bare_mass_fm_inv(Species::Proton));
                        split_cluster_two_body(st, b, gi, slot2, sCore, Species::Lambda, q_zp, A0, rng);
                        st.spin[st.idx(b, slot2)] = sp_keep;
                    }
                }
            } else {
                try_3body_collisional_breakup(
                    st, b, gi, sCore, Species::Lambda, Aint, dB_star,
                    (1.0 - 0.5 * fp) * (1.0 - 0.5 * fn), A0, dt, params, rng, false, true);
            }
        } else if (params.enable_strangeness && si == Species::Lambda) {
            // Continuous Lambda/Sigma0-N collisional spin relaxation up to Lambda kinetic freeze-out (lambda_mfp ~ R at 0.22 n0)
            const double rho_loc = (st.omega0[gi] / 3.392) / 0.16;
            if (rho_loc > 0.22) {
                const double s_flip = (st.from_res && st.from_res[gi] == 1) ? (-1.0 / 3.0) : 1.0;
                const Vec3 sp_eq = sample_lambda_vortical_spin(st, b, st.X[gi], st.P[gi], 40.0, A0, rng) * s_flip;
                const double rel = 1.0 - std::exp(-0.28 * rho_loc * dt);
                st.spin[gi] = st.spin[gi] * (1.0 - rel) + sp_eq * rel;
            }
        }
    }

    // 2. Binary reactions: p + n -> d (2->1 smeared energy), hypernuclei, NN <-> NDelta, BYK, and elastic NN -> NN
    const int32_t n_pairs = st.num_slots[b];
    const double om_rec = effective_recoil_bandwidth_mev(params);
    bool used_slot[2048] = {false};
    for (int32_t i = 0; i < n_pairs && i < 2048; ++i) {
        if (used_slot[i]) continue;
        const int32_t gi = st.idx(b, i);
        const Species si = st.species[gi];
        if (si == Species::Inactive) continue;

        for (int32_t j = i + 1; j < n_pairs && j < 2048; ++j) {
            if (used_slot[j]) continue;
            const int32_t gj = st.idx(b, j);
            const Species sj = st.species[gj];
            if (sj == Species::Inactive) continue;

            const Vec3 R = st.X[gi] - st.X[gj];
            const double R2 = R.norm2();
            const bool has_strange = (strangeness_number(si) != 0) || (strangeness_number(sj) != 0);
            if (R2 > (has_strange ? 26.0 : 14.0)) continue;

            // (a0) Bath-free 3-body hypernuclear Jacobi chain: d+Lambda+k -> 3_Lambda H+k', t/3He+Lambda+k & 3_Lambda H+N+k -> 4_Lambda H/He+k'
            if (params.enable_strangeness && params.enable_deuteron && has_strange) {
                const bool i_str = (strangeness_number(si) < 0);
                const int32_t gY = i_str ? gi : gj, gC = i_str ? gj : gi;
                const Species sY = st.species[gY], sC = st.species[gC];
                if (strangeness_number(sY) == -1 && strangeness_number(sC) == 0 && st.wt(gC) >= st.wt(gY) - 1e-12) {
                    const double B_sum = static_cast<double>(baryon_number(sC) + baryon_number(sY));
                    const Vec3 X_cm = (st.X[gC] * static_cast<double>(baryon_number(sC)) + st.X[gY] * static_cast<double>(baryon_number(sY))) * (1.0 / B_sum);
                    const Vec3 p_nuc = (st.P[gC] + st.P[gY]) * (1.0 / B_sum);
                    const double m_rat = (st.m_eff[gC] + st.m_eff[gY]) / (bare_mass_fm_inv(sC) + bare_mass_fm_inv(sY));
                    const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, st.spin[gY], 0.140, A0);
                    const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, st.spin[gY], 0.140, A0);
                    double rate_hyp = 0.0;
                    Species sHyp = Species::Inactive;
                    int32_t gk_rec = -1;
                    if (sY == Species::Lambda && sC == Species::Deuteron) {
                        const double dB_st = in_medium_binding_mev(0.250, 0.028, 701.0, m_rat, 0.35 * (fp + fn), params.alpha_pauli);
                        if (dB_st > 0.0) {
                            const double W_j12 = std::max(0.0, (1.0 - st.spin[gC].dot(st.spin[gY])) / 3.0);
                            sHyp = Species::Hypertriton;
                            rate_hyp = (1.0 - 0.5 * fp) * (1.0 - 0.5 * fn)
                                     * eval_3body_capture_rate(st, b, gi, gj, sHyp, W_j12, 0.028, dB_st, 0.0, params.sigma0_fm, rng, gk_rec, om_rec);
                        }
                    } else if (sY == Species::Lambda && (sC == Species::Triton || sC == Species::Helium3)) {
                        sHyp = (sC == Species::Triton) ? Species::HyperH4 : Species::HyperHe4;
                        const double dB0 = (sC == Species::Triton) ? 2.120 : 2.390;
                        const double dB1 = (sC == Species::Triton) ? 1.030 : 0.980;
                        const double dB_s0 = in_medium_binding_mev(dB0, 0.084, 800.0, m_rat, 0.35 * (fp + fn), params.alpha_pauli);
                        const double dB_s1 = in_medium_binding_mev(dB1, 0.072, 800.0, m_rat, 0.35 * (fp + fn), params.alpha_pauli);
                        const double sd = st.spin[gC].dot(st.spin[gY]);
                        int32_t gk0 = -1, gk1 = -1;
                        if (dB_s0 > 0.0) rate_hyp += eval_3body_capture_rate(st, b, gi, gj, sHyp, std::max(0.0, 0.25 * (1.0 - sd)), 0.084, dB_s0, 0.0, params.sigma0_fm, rng, gk0, om_rec);
                        if (dB_s1 > 0.0) rate_hyp += eval_3body_capture_rate(st, b, gi, gj, sHyp, std::max(0.0, 0.25 * (3.0 + sd)), 0.072, dB_s1, 0.0, params.sigma0_fm, rng, gk1, om_rec);
                        rate_hyp *= (1.0 - 0.5 * fp) * (1.0 - 0.5 * fn);
                    } else if (sY == Species::Hypertriton && is_nucleon(sC)) {
                        sHyp = (sC == Species::Neutron) ? Species::HyperH4 : Species::HyperHe4;
                        const double dB_st = in_medium_binding_mev((sC == Species::Neutron) ? 8.35 : 7.86, 0.095, 710.0, m_rat, 0.45 * (fp + fn), params.alpha_pauli);
                        if (dB_st > 0.0) {
                            rate_hyp = (1.0 - fp) * (1.0 - fn)
                                     * eval_3body_capture_rate(st, b, gi, gj, sHyp, 1.0, 0.095, dB_st, 0.0, params.sigma0_fm, rng, gk_rec, om_rec);
                        }
                    }
                    if (rate_hyp > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-rate_hyp * dt))) {
                        merge_strange_hypernucleus(st, gC, gY, sHyp, st.spin[gY]);
                        used_slot[i] = used_slot[j] = true;
                        break;
                    }
                }
                continue;
            }
            if (R2 > 14.0 || std::fabs(st.wt(gi) - st.wt(gj)) > 1e-9) continue;

            // (a0b) Associated strangeness production BB -> N' Lambda K^{+,0} and pi N -> Lambda K^{+,0}
            if (params.enable_strangeness && params.enable_inelastic) {
                if (try_associated_strangeness_pair(st, b, gi, gj, R2, A0, dt, params, rng)) {
                    used_slot[i] = used_slot[j] = true;
                    break;
                }
            }

            // (a) Bath-free dynamic-width 3-body deuteron coalescence p + n + k -> d + k'
            if (params.enable_deuteron &&
                ((si == Species::Proton && sj == Species::Neutron) ||
                 (si == Species::Neutron && sj == Species::Proton)))
            {
                const double W_spn_d = std::min(1.0, std::max(0.0, 0.25 * (3.0 + st.spin[gi].dot(st.spin[gj]))));
                const Vec3 q_12 = (st.P[gi] - st.P[gj]) * 0.5;
                const double W_sp_d = cluster_jacobi_wigner_overlap(
                    R, q_12, 1.0, 1.0, 0.065, params.sigma0_fm, &st.Ar[gi], &st.Ar[gj], &st.Ai[gi], &st.Ai[gj]);
                if (W_spn_d * W_sp_d > 1e-12) {
                    const double m_rat = 0.5 * (st.m_eff[gi] + st.m_eff[gj]) / bare_mass_fm_inv(Species::Proton);
                    const Vec3 X_cm = (st.X[gi] + st.X[gj]) * 0.5;
                    const Vec3 p_nuc = (st.P[gi] + st.P[gj]) * 0.5;
                    Vec3 s_sum = (st.spin[gi] + st.spin[gj]) * 0.5;
                    if (s_sum.norm2() > 1.0) s_sum = s_sum * (1.0 / s_sum.norm());
                    const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, s_sum, 0.130, A0);
                    const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, s_sum, 0.130, A0);
                    const double dB_star = in_medium_binding_mev(2.22457, 0.065, 0.5 * 938.918, m_rat, fp + fn, params.alpha_pauli);
                    if (dB_star > 0.0) {
                        int32_t gk_rec = -1;
                        const double w_rate = (1.0 - fp) * (1.0 - fn)
                            * eval_3body_capture_rate(st, b, gi, gj, Species::Deuteron, W_spn_d, 0.065, dB_star, 0.0, params.sigma0_fm, rng, gk_rec, om_rec, W_sp_d);
                        if (w_rate > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-w_rate * dt))) {
                            merge_two_into_cluster(st, gi, gj, Species::Deuteron, s_sum, b, gk_rec);
                            used_slot[i] = used_slot[j] = true;
                            break;
                        }
                    }
                }
            }

            // (a2) Bath-free sequential 3-body chain: t, 3He, 4He, and excited 4He*, 5He, 5Li
            if (params.enable_deuteron && params.enable_light_clusters) {
                const double Bi = static_cast<double>(baryon_number(si));
                const double Bj = static_cast<double>(baryon_number(sj));
                const double B_sum = Bi + Bj;
                const Vec3 X_cm = (st.X[gi] * Bi + st.X[gj] * Bj) * (1.0 / B_sum);
                const Vec3 p_nuc = (st.P[gi] + st.P[gj]) * (1.0 / B_sum);
                const double m_rat = (st.m_eff[gi] + st.m_eff[gj]) / (bare_mass_fm_inv(si) + bare_mass_fm_inv(sj));

                // d + N + k -> t / 3He + k'
                if ((si == Species::Deuteron && is_nucleon(sj)) || (is_nucleon(si) && sj == Species::Deuteron)) {
                    const double W_spn = std::max(0.0, (1.0 - st.spin[gi].dot(st.spin[gj])) / 3.0);
                    const Vec3 q_12 = (st.P[gi] * Bj - st.P[gj] * Bi) * (1.0 / B_sum);
                    const double W_sp_3 = cluster_jacobi_wigner_overlap(
                        R, q_12, Bi, Bj, 0.105, params.sigma0_fm, &st.Ar[gi], &st.Ar[gj], &st.Ai[gi], &st.Ai[gj]);
                    if (W_spn * W_sp_3 > 1e-12) {
                        const int32_t gN = is_nucleon(si) ? gi : gj;
                        const Species sN = st.species[gN];
                        const Species sOut = (sN == Species::Neutron) ? Species::Triton : Species::Helium3;
                        const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, st.spin[gN], 0.210, A0);
                        const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, st.spin[gN], 0.210, A0);
                        const double dB0 = (sOut == Species::Triton) ? 6.257 : (5.493 + 0.75);
                        const double dB_star = in_medium_binding_mev(dB0, 0.105, (2.0 / 3.0) * 938.918, m_rat, fp + fn, params.alpha_pauli);
                        if (dB_star > 0.0) {
                            int32_t gk_rec = -1;
                            const double p3 = (1.0 - fp) * (1.0 - fn)
                                * eval_3body_capture_rate(st, b, gi, gj, sOut, W_spn, 0.105, dB_star, 0.0, params.sigma0_fm, rng, gk_rec, om_rec, W_sp_3);
                            if (p3 > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-p3 * dt))) {
                                merge_two_into_cluster(st, gi, gj, sOut, st.spin[gN] * (-1.0), b, gk_rec);
                                used_slot[i] = used_slot[j] = true;
                                break;
                            }
                        }
                    }
                }
                // t + p + k or 3He + n + k -> 4He / 4He* + k'
                else if ((si == Species::Triton && sj == Species::Proton) || (si == Species::Proton && sj == Species::Triton) ||
                         (si == Species::Helium3 && sj == Species::Neutron) || (si == Species::Neutron && sj == Species::Helium3))
                {
                    const int32_t gN = is_nucleon(si) ? gi : gj;
                    const Species sN = st.species[gN];
                    const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, st.spin[gN], 0.310, A0);
                    const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, st.spin[gN], 0.310, A0);
                    const double dB0 = (sN == Species::Proton) ? 19.814 : 20.578;
                    const double dB_star = in_medium_binding_mev(dB0, 0.155, 0.75 * 938.918, m_rat, fp + fn, params.alpha_pauli);
                    double p_gs = 0.0;
                    int32_t gk_gs = -1, gk_ex = -1;
                    if (dB_star > 0.0) {
                        const double W_s0 = std::max(0.0, 0.25 * (1.0 - st.spin[gi].dot(st.spin[gj])));
                        p_gs = (1.0 - fp) * (1.0 - fn)
                             * eval_3body_capture_rate(st, b, gi, gj, Species::Helium4, W_s0, 0.155, dB_star, 0.0, params.sigma0_fm, rng, gk_gs, om_rec);
                    }
                    const double e_res = (sN == Species::Proton) ? -1.196 : -0.432;
                    const double p_ex = (1.0 - fp) * (1.0 - fn)
                                      * eval_3body_capture_rate(st, b, gi, gj, Species::Helium4Star, 0.25, 0.085, e_res, 0.84, params.sigma0_fm, rng, gk_ex, om_rec);
                    const double w_tot = (p_gs + p_ex) * dt;
                    if (w_tot > 1e-12) {
                        const double p_any = 1.0 - std::exp(-w_tot);
                        const double u_r = rng_uniform(rng);
                        if (u_r < p_any) {
                            const bool take_gs = (u_r < p_any * (p_gs * dt / w_tot));
                            merge_two_into_cluster(st, gi, gj, take_gs ? Species::Helium4 : Species::Helium4Star, Vec3{}, b, take_gs ? gk_gs : gk_ex);
                            used_slot[i] = used_slot[j] = true;
                            break;
                        }
                    }
                }
                // d + d + k -> 4He + k' (Bose-enhanced symmetric L=0, S=0 channel)
                else if (si == Species::Deuteron && sj == Species::Deuteron) {
                    const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, st.spin[gi], 0.310, A0);
                    const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, st.spin[gi], 0.310, A0);
                    const double dB_star = in_medium_binding_mev(23.847, 0.145, 938.918, m_rat, fp + fn, params.alpha_pauli);
                    if (dB_star > 0.0) {
                        const double W_s0 = std::max(0.0, 2.0 * (1.0 - st.spin[gi].dot(st.spin[gj])) / 9.0);
                        int32_t gk_rec = -1;
                        const double p_dd = (1.0 - fp) * (1.0 - fn)
                            * eval_3body_capture_rate(st, b, gi, gj, Species::Helium4, W_s0, 0.145, dB_star, 0.0, params.sigma0_fm, rng, gk_rec, om_rec);
                        if (p_dd > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-p_dd * dt))) {
                            merge_two_into_cluster(st, gi, gj, Species::Helium4, Vec3{}, b, gk_rec);
                            used_slot[i] = used_slot[j] = true;
                            break;
                        }
                    }
                }
                // 4He + N + k -> 5He(3/2-) / 5Li(3/2-) + k' continuum p-wave resonances
                else if ((si == Species::Helium4 && is_nucleon(sj)) || (is_nucleon(si) && sj == Species::Helium4)) {
                    const int32_t gN = is_nucleon(si) ? gi : gj;
                    const Species sN = st.species[gN];
                    const Species sOut = (sN == Species::Neutron) ? Species::Helium5 : Species::Lithium5;
                    const double e_res = (sOut == Species::Helium5) ? -0.798 : -1.965;
                    const double gam   = (sOut == Species::Helium5) ? 0.65 : 1.23;
                    const double fp = pauli_cluster_constituent_occ(st, b, i, j, Species::Proton,  X_cm, p_nuc, st.spin[gN], 0.250, A0);
                    const double fn = pauli_cluster_constituent_occ(st, b, i, j, Species::Neutron, X_cm, p_nuc, st.spin[gN], 0.250, A0);
                    int32_t gk_rec = -1;
                    const double p5 = (1.0 - fp) * (1.0 - fn)
                        * eval_3body_capture_rate(st, b, gi, gj, sOut, 0.667, 0.085, e_res, gam, params.sigma0_fm, rng, gk_rec, om_rec);
                    if (p5 > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-p5 * dt))) {
                        merge_two_into_cluster(st, gi, gj, sOut, st.spin[gN], b, gk_rec);
                        used_slot[i] = used_slot[j] = true;
                        break;
                    }
                }
            }

            // (b) Path-integral worldline vertices for N + N -> N + Delta, Delta + Delta, and N + N*(1440/1520)
            if (params.enable_inelastic && is_nucleon(si) && is_nucleon(sj)) {
                const double f_iso_nd = (si == sj) ? (4.0 / 3.0) : (2.0 / 3.0);
                const double w_nd = f_iso_nd * nn_ndelta_path_integral_rate(
                    R, st.Ar[gi], st.Ar[gj], st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], true);
                const double w_dd = nn_double_delta_path_integral_rate(
                    R, st.Ar[gi], st.Ar[gj], st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], true);
                const double w_ns = nn_nstar_path_integral_rate(
                    R, st.Ar[gi], st.Ar[gj], st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], true);
                const double w_tot = w_nd + w_dd + w_ns;
                const double P_jump = 1.0 - std::exp(-w_tot * dt);
                if (P_jump > 1e-9 && rng_uniform(rng) < P_jump) {
                    const double u_ch = rng_uniform(rng) * w_tot;
                    const int mode = (u_ch < w_nd) ? 1 : ((u_ch < w_nd + w_dd) ? 2 : 3);
                    commit_two_baryon_inelastic_f64(st, gi, gj, mode, A0, rng);
                    used_slot[i] = used_slot[j] = true;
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
                       (((is_nucleon(si) && is_delta(sj)) || (is_delta(si) && is_nucleon(sj))) ||
                        (is_delta(si) && is_delta(sj)) ||
                        ((is_nucleon(si) && is_nstar(sj)) || (is_nstar(si) && is_nucleon(sj)))))
            {
                const int32_t Qtot = electric_charge(si) + electric_charge(sj);
                if (Qtot > 2 || Qtot < 0) continue;
                double w_abs = 0.0;
                if (is_delta(si) && is_delta(sj)) {
                    w_abs = nn_double_delta_path_integral_rate(R, st.Ar[gi], st.Ar[gj], st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], false);
                } else if (is_nstar(si) || is_nstar(sj)) {
                    w_abs = nn_nstar_path_integral_rate(R, st.Ar[gi], st.Ar[gj], st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], false);
                } else {
                    const Species sDel = is_delta(si) ? si : sj;
                    const double f_iso_bwd = (Qtot == 1) ? (2.0 / 3.0) : ((sDel == Species::DeltaPP || sDel == Species::DeltaM) ? 1.0 : (1.0 / 3.0));
                    w_abs = f_iso_bwd * nn_ndelta_path_integral_rate(R, st.Ar[gi], st.Ar[gj], st.P[gi], st.P[gj], st.m_eff[gi], st.m_eff[gj], false);
                }
                if (w_abs > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-w_abs * dt))) {
                    commit_two_baryon_inelastic_f64(st, gi, gj, 4, A0, rng);
                    used_slot[i] = used_slot[j] = true;
                    break;
                }
            } else if (params.enable_inelastic &&
                       ((is_nucleon(si) && is_pion(sj)) || (is_pion(si) && is_nucleon(sj))))
            {
                const int32_t gN = is_nucleon(si) ? gi : gj;
                const double dm_s = std::max(0.0, bare_mass_fm_inv(st.species[gN]) - st.m_eff[gN]);
                const Vec3 P_tot = st.P[gi] + st.P[gj];
                const double Ei = std::sqrt(st.P[gi].norm2() + st.m_eff[gi] * st.m_eff[gi]);
                const double Ej = std::sqrt(st.P[gj].norm2() + st.m_eff[gj] * st.m_eff[gj]);
                const double s_inv = (Ei + Ej) * (Ei + Ej) - P_tot.norm2();
                const double sqrt_s_mev = (s_inv > 0.0 ? std::sqrt(s_inv) : 0.0) * HBARC_MEV_FM;
                const double dE_D = sqrt_s_mev - shifted_baryon_mass(Species::DeltaP, dm_s) * HBARC_MEV_FM;
                const double bw_D = (59.0 * 59.0) / (dE_D * dE_D + 59.0 * 59.0);
                const int32_t Qtot = electric_charge(si) + electric_charge(sj);
                const Species sPi_in = is_pion(si) ? si : sj;
                const double f_iso_D = (Qtot == 2 || Qtot == -1) ? 1.5 : ((sPi_in == Species::Pion0) ? 1.0 : 0.5);
                const double exp_r = std::exp(-0.5 * A0 * R2);
                const double w_D = f_iso_D * 0.85 * exp_r * bw_D;
                double w_NS = 0.0;
                if (Qtot == 0 || Qtot == 1) {
                    const double dE_NS = sqrt_s_mev - shifted_baryon_mass(Species::NStarP, dm_s) * HBARC_MEV_FM;
                    const double bw_NS = (95.0 * 95.0) / (dE_NS * dE_NS + 95.0 * 95.0);
                    const double f_iso_NS = (sPi_in == Species::Pion0) ? (1.0 / 3.0) : (2.0 / 3.0);
                    w_NS = f_iso_NS * 0.55 * exp_r * bw_NS;
                }
                const double w_cap = w_D + w_NS;
                if (w_cap > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-w_cap * dt))) {
                    const bool take_D = (rng_uniform(rng) * w_cap < w_D);
                    const Species sRes = take_D
                        ? ((Qtot == 2) ? Species::DeltaPP : ((Qtot == 1) ? Species::DeltaP : ((Qtot == 0) ? Species::Delta0 : Species::DeltaM)))
                        : ((Qtot == 1) ? Species::NStarP : Species::NStar0);
                    st.species[gi] = sRes;
                    st.X[gi] = (st.X[gi] + st.X[gj]) * 0.5;
                    st.P[gi] = P_tot;
                    st.m_eff[gi] = shifted_baryon_mass(sRes, dm_s);
                    const double ER = std::sqrt(P_tot.norm2() + st.m_eff[gi] * st.m_eff[gi]);
                    st.Ar[gi] = SymMat3::lorentz_contracted(A0, P_tot * (1.0 / ER), ER / st.m_eff[gi]);
                    st.species[gj] = Species::Inactive;
                    used_slot[i] = used_slot[j] = true;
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
    // Asymptotic vacuum decay of surviving N*(1440/1520) -> N+pi / Delta+pi BEFORE Delta(1232) -> N+pi
    for (int32_t i = 0; i < st.num_slots[b]; ++i) {
        const int32_t gi = st.idx(b, i);
        const Species si = st.species[gi];
        if (!is_nstar(si)) continue;
        const int32_t slot_pi = find_free_slot(st, b);
        if (slot_pi < 0) continue;
        Species sB = Species::Proton, sPi = Species::Pion0;
        sample_nstar_decay_products(si, rng, sB, sPi);
        decay_baryon_resonance_kallen(st, gi, st.idx(b, slot_pi), sB, sPi, A0, rng, true, 190.0);
    }
    // Asymptotic vacuum decay of all surviving (and N*-fed) Delta(1232) -> N + pi^{+,0,-}
    for (int32_t i = 0; i < st.num_slots[b]; ++i) {
        const int32_t gi = st.idx(b, i);
        const Species si = st.species[gi];
        if (!is_delta(si)) continue;
        const int32_t slot_pi = find_free_slot(st, b);
        if (slot_pi < 0) continue;
        Species sN = Species::Proton, sPi = Species::Pion0;
        const int32_t Q = electric_charge(si);
        if (Q == 2)      { sN = Species::Proton;  sPi = Species::PionP; }
        else if (Q == 1) { if (rng_uniform(rng) < (2.0 / 3.0)) { sN = Species::Proton; sPi = Species::Pion0; } else { sN = Species::Neutron; sPi = Species::PionP; } }
        else if (Q == 0) { if (rng_uniform(rng) < (2.0 / 3.0)) { sN = Species::Neutron; sPi = Species::Pion0; } else { sN = Species::Proton; sPi = Species::PionM; } }
        else             { sN = Species::Neutron; sPi = Species::PionM; }
        decay_baryon_resonance_kallen(st, gi, st.idx(b, slot_pi), sN, sPi, A0, rng, true, 118.0);
    }
}

} // namespace piqmd
