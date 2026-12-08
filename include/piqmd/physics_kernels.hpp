#pragma once

#include "piqmd/config.hpp"
#include "piqmd/mat3.hpp"
#include "piqmd/state.hpp"

namespace piqmd {

struct GaussMoments3D {
    double  Vbar = 0.0;
    Vec3    grad = {};
    SymMat3 hess = {};
};

// Exact 3D Gaussian expectation <V0 * exp(-mu * |x_i - x_j|^2)>, gradient, and 3x3 Hessian
PIQMD_HD GaussMoments3D gauss3d_moments(
    const Vec3& R12, const SymMat3& Sigma_rel, double V0, double mu,
    double eps_nlo = 0.0, bool use_nlo = false)
{
    const SymMat3 M = SymMat3::identity(1.0) + Sigma_rel * (2.0 * mu);
    const double detM = M.det();
    if (detM <= 1e-24) return {};
    const SymMat3 Q = M.inv() * mu;
    const Vec3 QR = Q.mul_vec(R12);
    const double quad = R12.dot(QR);
    if (quad > 65.0) return {};

    double Vbar = (V0 / std::sqrt(detM)) * std::exp(-quad);
    if (use_nlo && eps_nlo > 0.0) {
        // Density-gradient NLO finite-range correction factor
        const double corr = 1.0 + 0.15 * eps_nlo * (2.0 * quad - Q.trace());
        Vbar *= (corr > 0.2 ? corr : 0.2);
    }
    const Vec3 grad = QR * (-2.0 * Vbar);
    const SymMat3 hess = (SymMat3::outer(QR) * 4.0 - Q * 2.0) * Vbar;
    return {Vbar, grad, hess};
}

// Nonsingular Pauli function f(D, eta) = D * eta * exp(-D) / (1 - eta * exp(-D)) and df/dD
PIQMD_HD void pauli_func(double D, double eta, double& f_val, double& df_dD) {
    if (eta <= 1e-12 || D > 60.0) {
        f_val = 0.0;
        df_dD = 0.0;
        return;
    }
    if (std::fabs(eta - 1.0) < 1e-9 && D < 1e-4) {
        f_val = 1.0 - 0.5 * D + (D * D) / 12.0;
        df_dD = -0.5 + D / 6.0;
        return;
    }
    const double w = eta * std::exp(-D);
    const double denom = (1.0 - w > 1e-9) ? (1.0 - w) : 1e-9;
    f_val = (D * w) / denom;
    df_dD = w * (1.0 - w - D) / (denom * denom);
}

// Snapshot of single-particle data (fits cleanly in CUDA shared-memory tiles)
struct ParticleTileItem {
    Species s     = Species::Inactive;
    Vec3    X     = {};
    Vec3    P     = {};
    SymMat3 Ar    = {};
    SymMat3 Ai    = {};
    SymMat3 Sigma = {};  // 1/4 Ar^{-1}
    Vec3    spin  = {};
    double  m_eff = 0.0;
    double  rho_b = 0.0; // Local baryon density [fm^-3] from Pass 1 omega_0
    double  wt    = 1.0; // Statistical worldline weight (1.0 for bulk, 1/M_s for oversampled strangeness)
    Vec3    v_kin = {};
    double  E_kin = 1.0;
};

PIQMD_HD ParticleTileItem load_tile_item(const BatchView& st, int32_t idx) {
    ParticleTileItem item;
    item.s = st.species[idx];
    if (item.s == Species::Inactive) return item;
    item.X = st.X[idx];
    item.P = st.P[idx];
    item.wt = st.wt(idx);
    item.Ar = st.Ar[idx];
    item.Ai = st.Ai[idx];
    item.Sigma = item.Ar.inv() * 0.25;
    // Cap strong-interaction coherence length at ~1.30 fm once free packets disperse into vacuum
    const double max_tr = 3.0 * 1.30 * 1.30;
    if (item.Sigma.trace() > max_tr) {
        item.Sigma = item.Sigma * (max_tr / item.Sigma.trace());
    }
    item.spin = st.spin[idx];
    item.m_eff = st.m_eff[idx];
    // Recover local baryon density from omega0 = 0.35 * G_omega * rho_B
    item.rho_b = st.omega0[idx] / 3.392; // 0.35 * (210/197.327) * (pi/0.72)^1.5 = 3.392 fm^2
    const double gq = rmf_coupling_weight(item.s);
    const Vec3 p_star = item.P - st.omega_vec[idx] * gq;
    item.E_kin = std::sqrt(p_star.norm2() + item.m_eff * item.m_eff);
    item.v_kin = p_star * (1.0 / item.E_kin);
    return item;
}

// Pass 1 pair contribution: accumulate Hubbard-Stratonovich scalar & vector mean fields on i from j
// Uses the variationally consistent quadratic-Hamiltonian baryon current J_B^quad (Eq. 56):
//   J_{B,j}^quad(x) = rho_j(x) * [ v_j - 2 M_rel,j^{*-1} A_{I,j} (x - X_j) ]
PIQMD_HD void accumulate_mean_field_pair(
    const ParticleTileItem& pi, const ParticleTileItem& pj,
    const ModelParams& params,
    double& sigma_sum, double& omega0_sum, Vec3& omega_vec_sum)
{
    const int32_t Bi = baryon_number(pi.s);
    const int32_t Bj = baryon_number(pj.s);
    if (Bi == 0 || Bj == 0 || !params.enable_rmf) return;

    const double gq_j = rmf_coupling_weight(pj.s) * pj.wt;
    const Vec3 R = pi.X - pj.X;
    const SymMat3 S_rel = pi.Sigma + pj.Sigma;
    const double Vs0 = (params.V_sigma_mev / HBARC_MEV_FM) * gq_j;
    const double Vw0_b = (params.V_omega_mev / HBARC_MEV_FM) * (static_cast<double>(Bj) * pj.wt);
    const double Vw0_q = (params.V_omega_mev / HBARC_MEV_FM) * gq_j;

    const double mj_use = (pj.m_eff > 0.1) ? pj.m_eff : bare_mass_fm_inv(pj.s);
    const double Ej_use = std::sqrt(pj.P.norm2() + mj_use * mj_use);
    const Vec3 vj_use = pj.P * (1.0 / Ej_use);
    const double scalar_wt = mj_use / Ej_use;

    const auto gs  = gauss3d_moments(R, S_rel, Vs0,   params.mu_sigma_fm2);
    const auto gwb = gauss3d_moments(R, S_rel, Vw0_b, params.mu_omega_fm2);
    const auto gwq = gauss3d_moments(R, S_rel, Vw0_q, params.mu_omega_fm2);

    // Exact Gaussian moment <-2 M_rel,j^{*-1} A_{I,j} (x_j - X_j)> = +M_rel,j^{*-1} A_{I,j} Sigma_j grad_w
    const SymMat3 Minv_j = (SymMat3::identity(1.0) - SymMat3::outer(vj_use)) * (1.0 / Ej_use);
    const Vec3 j_phase = Minv_j.mul_vec(pj.Ai.mul_vec(pj.Sigma.mul_vec(gwq.grad)));

    sigma_sum     += scalar_wt * gs.Vbar;
    omega0_sum    += gwb.Vbar;
    omega_vec_sum += vj_use * gwq.Vbar + j_phase;
}

PIQMD_HD void finalize_mean_field(
    const BatchView& st, int32_t idx, const ModelParams& params,
    double sigma_sum, double omega0_sum, const Vec3& omega_vec_sum)
{
    const Species s = st.species[idx];
    const double m0 = bare_mass_fm_inv(s);
    const int32_t B = baryon_number(s);
    if (s == Species::Inactive || B == 0 || !params.enable_rmf) {
        st.m_eff[idx] = m0;
        st.omega0[idx] = 0.0;
        st.omega_vec[idx] = {};
        return;
    }
    const double lam_fm = (params.lambda_ff_gev * 1000.0) / HBARC_MEV_FM;
    const double p_nuc2 = st.P[idx].norm2() / static_cast<double>(B * B);
    const double ff = 1.0 / (1.0 + p_nuc2 / (lam_fm * lam_fm));
    // Soft self-consistent scalar shift (2/3 SU(6) coupling for Lambda -> U_Lambda(n0) ~ -30 MeV)
    const double d_m = 0.35 * rmf_coupling_weight(s) * sigma_sum * ff;
    const double m_star = (m0 - d_m > 0.40 * m0) ? (m0 - d_m) : (0.40 * m0);
    st.m_eff[idx] = m_star;
    st.omega0[idx] = 0.35 * omega0_sum * ff;
    st.omega_vec[idx] = omega_vec_sum * (0.35 * ff);
}

// Pass 2 pair contribution: forces, velocity shifts, 3x3 curvature K, mixed Hessian C, temporal curvature T, Keldysh bath diffusion D_E, spin-orbit, Pauli & Fock
PIQMD_HD void accumulate_rhs_pair(
    const ParticleTileItem& pi, const ParticleTileItem& pj,
    const ModelParams& params,
    Vec3& dv_accum, Vec3& F_accum, SymMat3& K_accum,
    Vec3& Omega_spin_accum, double& leak_accum, Mat3* C_accum = nullptr,
    double* T_curv_accum = nullptr, double* D_bath_accum = nullptr)
{
    const int32_t Bi = baryon_number(pi.s);
    const int32_t Bj = baryon_number(pj.s);
    const Vec3 R = pi.X - pj.X;
    const SymMat3 S_rel = pi.Sigma + pj.Sigma;
    const SymMat3 Minv_i = (SymMat3::identity(1.0) - SymMat3::outer(pi.v_kin)) * (1.0 / pi.E_kin);

    if (params.enable_coulomb) {
        const int32_t Qi = electric_charge(pi.s);
        const int32_t Qj = electric_charge(pj.s);
        if (Qi != 0 && Qj != 0) {
            const double alpha_em = 1.439964 / HBARC_MEV_FM; // e^2 / (4 pi eps0 hbar c) = 1/137.036
            const double r = R.norm();
            const double sig2 = (S_rel.trace() / 3.0 > 0.15) ? (S_rel.trace() / 3.0) : 0.15;
            const double a_c = 1.0 / std::sqrt(2.0 * sig2);
            double f_coul_over_r3 = (2.0 / std::sqrt(PI)) * (a_c * a_c * a_c) / 3.0;
            if (r > 1e-4) {
                const double u = a_c * r;
                f_coul_over_r3 = (std::erf(u) - (2.0 / std::sqrt(PI)) * u * std::exp(-u * u)) / (r * r * r);
            }
            F_accum += R * (static_cast<double>(Qi * Qj) * pj.wt * alpha_em * f_coul_over_r3);
        }
    }

    // Repulsive Weinberg-Tomozawa KN vector potential (U_K(n0) ~ +22 MeV) on K+, K0 from baryons
    if ((pi.s == Species::KaonP || pi.s == Species::Kaon0) && Bj > 0 && params.enable_rmf) {
        const double Vwk = +(0.32 * params.V_omega_mev / HBARC_MEV_FM) * (static_cast<double>(Bj) * pj.wt) * 0.36;
        const auto gwk = gauss3d_moments(R, S_rel, Vwk, params.mu_omega_fm2);
        F_accum -= gwk.grad;
        return;
    }

    if (Bi == 0 || Bj == 0) return;

    if (params.enable_rmf) {
        // Hubbard-Stratonovich U''(sigma_bar) + worldline kinetic <p*^2 / E*^3> scalar screening (Eq. 66)
        const double rho_avg = 0.5 * (pi.rho_b + pj.rho_b);
        const double g_med = 0.36 + 0.64 * std::exp(-rho_avg / 0.035); // 1.0 in vacuum -> 0.36 in matter (matches Pass 1!)
        const double kin_scr = 0.35 * rho_avg * (pi.v_kin.norm2() / pi.E_kin + pj.v_kin.norm2() / pj.E_kin);
        const double u_scr = params.c_screen_fm3 * (rho_avg * rho_avg) / (rho_avg + 0.025) + kin_scr;
        const double f_scr = (2.0 + u_scr) / (2.0 * (1.0 + u_scr) * (1.0 + u_scr));

        const double gq_prod = rmf_coupling_weight(pi.s) * (rmf_coupling_weight(pj.s) * pj.wt);
        const double fac_s = g_med * f_scr * (pi.m_eff / pi.E_kin) * (pj.m_eff / pj.E_kin);
        const double fac_w = g_med * (1.0 - pi.v_kin.dot(pj.v_kin));
        const double Vs0 = -(params.V_sigma_mev / HBARC_MEV_FM) * gq_prod;
        const double Vw0 = +(params.V_omega_mev / HBARC_MEV_FM) * gq_prod;
        const double eps_s = HBARC_MEV_FM * HBARC_MEV_FM / (2.0 * params.m_sigma_mev * params.m_sigma_mev);
        const double eps_w = HBARC_MEV_FM * HBARC_MEV_FM / (2.0 * params.m_omega_mev * params.m_omega_mev);

        const auto gs = gauss3d_moments(R, S_rel, Vs0, params.mu_sigma_fm2, eps_s, params.enable_hs_nlo);
        const auto gw = gauss3d_moments(R, S_rel, Vw0, params.mu_omega_fm2, eps_w, params.enable_hs_nlo);

        const Vec3 grad_tot = gs.grad * fac_s + gw.grad * fac_w;
        const SymMat3 H_ij  = gs.hess * fac_s + gw.hess * fac_w;

        F_accum  -= grad_tot;
        K_accum  += H_ij;
        dv_accum += pi.v_kin * (-fac_s * gs.Vbar / pi.E_kin) - Minv_i.mul_vec(pj.v_kin) * (g_med * gw.Vbar);
        if (T_curv_accum) {
            const Vec3 dv_ij = pi.v_kin - pj.v_kin;
            *T_curv_accum += H_ij.quad_form(dv_ij);
        }
        if (D_bath_accum) {
            // Schwinger-Keldysh HS medium-bath energy diffusion D_E^bath [fm^-3] with Luttinger Pauli blocking:
            //   Vanishes identically in vacuum (g_ov = 0, grad = 0) and is Pauli-suppressed in cold T=0 nuclei (q_rel << p_F)
            const Vec3 dv_ij = pi.v_kin - pj.v_kin;
            const double v_rel = dv_ij.norm();
            const double mu_ij = (pi.E_kin * pj.E_kin) / (pi.E_kin + pj.E_kin);
            const double q2_ij = (mu_ij * v_rel) * (mu_ij * v_rel);
            const double pF2 = std::pow(1.5 * PI * PI * std::max(0.0, rho_avg), 2.0 / 3.0);
            const double f_pauli = (q2_ij + 0.5 * pF2 > 1e-12)
                ? ((q2_ij / (q2_ij + 0.5 * pF2)) * (q2_ij / (q2_ij + 0.5 * pF2)))
                : 1.0;
            const double tau_sig = HBARC_MEV_FM / params.m_sigma_mev;
            const double dV_dt = dv_ij.dot(grad_tot);
            double g_ov = 0.0;
            const double detS = S_rel.det();
            if (detS > 1e-24) {
                const double quad = 0.5 * R.dot(S_rel.inv().mul_vec(R));
                if (quad < 45.0) g_ov = std::exp(-quad) / (std::pow(2.0 * PI, 1.5) * std::sqrt(detS));
            }
            const double m0_i = bare_mass_fm_inv(pi.s), m0_j = bare_mass_fm_inv(pj.s);
            const double sig_nn_star = 5.2 * (pi.m_eff / m0_i) * (pj.m_eff / m0_j);
            const double om_rec2 = 0.85 * params.mu_omega_fm2 * (v_rel * v_rel);
            *D_bath_accum += 0.5 * pj.wt * f_pauli * (static_cast<double>(Bj) * g_ov * sig_nn_star * v_rel * om_rec2
                                                    + tau_sig * dV_dt * dV_dt);
        }
        if (C_accum) {
            // Mixed position-momentum Hessian C_ab = -g_w (d_a omega_k) M_{kb}^{*-1} + g_s (m* p_b* / E*^3) d_a sigma (Eq. 59)
            C_accum->add_outer(gw.grad, Minv_i.mul_vec(pj.v_kin), -g_med);
            C_accum->add_outer(gs.grad, pi.v_kin, -fac_s / pi.E_kin);
        }

        // O(dt^2) pair-correlation leakage monitor Tr(Sigma_i H_ij Sigma_j H_ij) / 8
        const SymMat3 SH = sym_sandwich(H_ij, pj.Sigma);
        leak_accum += 0.125 * std::fabs(
            pi.Sigma.xx * SH.xx + pi.Sigma.yy * SH.yy + pi.Sigma.zz * SH.zz +
            2.0 * (pi.Sigma.xy * SH.xy + pi.Sigma.xz * SH.xz + pi.Sigma.yz * SH.yz));

        if (params.enable_spin) {
            // Coherent sigma + omega_0 spin-orbit & vortical curl(omega) (Eq. 81 of paper)
            const Vec3 grad_coh   = gw.grad - gs.grad;
            const SymMat3 hess_coh = gw.hess - gs.hess;
            const Vec3 p_star_i = pi.v_kin * pi.E_kin;
            const Vec3 p_star_j = pj.v_kin * pj.E_kin;
            const double inv_denom_i = 1.0 / (pi.E_kin * (pi.E_kin + pi.m_eff));
            const double inv_denom_j = 1.0 / (pj.E_kin * (pj.E_kin + pj.m_eff));

            Omega_spin_accum -= p_star_i.cross(grad_coh) * inv_denom_i;
            Omega_spin_accum -= gw.grad.cross(pj.v_kin) * (1.0 / pi.E_kin);

            // Exact Hamiltonian spin-orbit force F_SO = -dH_spin/dX_i and velocity dH_spin/dP_i
            const Vec3 ls_vec = (pi.spin * 0.5).cross(p_star_i) * inv_denom_i
                              - (pj.spin * 0.5).cross(p_star_j) * inv_denom_j;
            F_accum  += hess_coh.mul_vec(ls_vec);
            dv_accum -= grad_coh.cross(pi.spin * 0.5) * inv_denom_i;
        }
    }

    // Canonical Pauli-potential + normalized 2-fermion Fock exchange reduction (Eqs. 93-95)
    if (params.enable_antisym && pi.s == pj.s &&
        (pi.s == Species::Proton || pi.s == Species::Neutron))
    {
        const double eta = 0.5 * (1.0 + pi.spin.dot(pj.spin));
        if (eta > 1e-8) {
            const double A0 = 1.0 / (4.0 * params.sigma0_fm * params.sigma0_fm);
            const Vec3 dP = pi.P - pj.P;
            const double E_sum = pi.E_kin + pj.E_kin;
            const Vec3 v_bar = (pi.v_kin * pi.E_kin + pj.v_kin * pj.E_kin) * (1.0 / E_sum);
            const double v_bar2 = std::min(0.98, v_bar.norm2());
            const double gamma_bar2 = 1.0 / (1.0 - v_bar2);
            const double E_bar = 0.5 * E_sum;

            // Lorentz-contracted pair width A_R = A0 (I + gamma^2 v v^T), A_R^{-1} = (I - v v^T) / A0:
            // Ensures A_R M_rel^{*-1} A_R = (A0 / E_bar) A_R with longitudinal 1/(gamma^3 m*) dispersion!
            const SymMat3 AR_p = SymMat3::identity(A0) + SymMat3::outer(v_bar) * (A0 * gamma_bar2);
            const SymMat3 AR_inv_p = (SymMat3::identity(1.0) - SymMat3::outer(v_bar)) * (1.0 / A0);
            const Vec3 gradD_R = AR_p.mul_vec(R) * 2.0;
            const Vec3 gradD_P = AR_inv_p.mul_vec(dP) * 0.5;
            const double D = 0.5 * R.dot(gradD_R) + 0.5 * dP.dot(gradD_P);

            if (D < 55.0) {
                double f_p = 0.0, df_dD = 0.0;
                pauli_func(D, eta, f_p, df_dD);
                const double pref_p = (A0 / E_bar) * df_dD;
                F_accum  -= gradD_R * pref_p;
                dv_accum += gradD_P * pref_p;
                const double R2_ar = R.dot(AR_p.mul_vec(R));
                const double P2_ar = 0.25 * dP.dot(AR_inv_p.mul_vec(dP));
                if (R2_ar > P2_ar) {
                    K_accum += (SymMat3::outer(gradD_R) * 0.25 - SymMat3::outer(gradD_P)) * (-4.0 * pref_p);
                }

                // Exact normalized 2-fermion interaction correction (Eq. 95):
                //   Delta V_M = eta * (e^{-D} V_dir,M - I_Fock,M) / (1 - eta e^{-D})
                // Vanishes identically for spatially constant V_M (mu_M -> 0) and stays nonsingular as D -> 0!
                const double rho_avg_f = 0.5 * (pi.rho_b + pj.rho_b);
                const double g_med_f = 0.36 + 0.64 * std::exp(-rho_avg_f / 0.035);
                const double u_scr_f = params.c_screen_fm3 * (rho_avg_f * rho_avg_f) / (rho_avg_f + 0.025);
                const double f_scr_f = (2.0 + u_scr_f) / (2.0 * (1.0 + u_scr_f) * (1.0 + u_scr_f));
                const double mu_s = params.mu_sigma_fm2;
                const double mu_w = params.mu_omega_fm2;
                const double Vs_eff = -(params.V_sigma_mev / HBARC_MEV_FM) * g_med_f * f_scr_f
                                      * ((pi.m_eff * pj.m_eff) / (pi.E_kin * pj.E_kin));
                const double Vw_eff = +(params.V_omega_mev / HBARC_MEV_FM) * g_med_f
                                      * (1.0 - pi.v_kin.dot(pj.v_kin));

                const double D_iso = A0 * R.norm2() + dP.norm2() / (4.0 * A0);
                const double w = (D_iso < 55.0) ? (eta * std::exp(-D_iso)) : 0.0;
                const double one_m_w = (1.0 - w > 1e-4) ? (1.0 - w) : 1e-4;
                auto accum_norm_fock = [&](double V_eff, double mu_m) {
                    const double ps = std::pow(A0 / (A0 + mu_m), 1.5);
                    const double alpha_d = (A0 * mu_m) / (A0 + mu_m);
                    const double R2_iso = R.norm2();
                    const double dP2_iso = dP.norm2();
                    const double V_dir = V_eff * ps * std::exp(-alpha_d * R2_iso);
                    const Vec3 gR_dir = R * (-2.0 * alpha_d * V_dir);
                    const double exp_f = A0 * R2_iso + dP2_iso / (4.0 * (A0 + mu_m));
                    const double I_fock = (exp_f < 55.0) ? (V_eff * ps * std::exp(-exp_f)) : 0.0;
                    const Vec3 gR_fock = R * (-2.0 * A0 * I_fock);
                    const Vec3 gP_fock = dP * (-I_fock / (2.0 * (A0 + mu_m)));
                    const Vec3 gD_R_iso = R * (2.0 * A0);
                    const Vec3 gD_P_iso = dP * (1.0 / (2.0 * A0));
                    const double coeff_D = (w * (V_dir - eta * I_fock)) / (one_m_w * one_m_w);
                    const Vec3 gR_dV = (gR_dir * w - gR_fock * eta) * (1.0 / one_m_w) - gD_R_iso * coeff_D;
                    const Vec3 gP_dV = (gP_fock * (-eta)) * (1.0 / one_m_w) - gD_P_iso * coeff_D;
                    F_accum  -= gR_dV;
                    dv_accum += gP_dV;
                };
                accum_norm_fock(Vs_eff, mu_s);
                accum_norm_fock(Vw_eff, mu_w);
            }
        }
    }
}

// Finalize single-particle worldline derivatives (centroid, momentum, 3x3 width A, off-shell energy width Z_E = 1/A_E, spin)
PIQMD_HD void finalize_particle_rhs(
    const BatchView& st, const DerivView& dv_out, int32_t idx, const ModelParams& params,
    const Vec3& dv_accum, const Vec3& F_accum, const SymMat3& K_accum,
    const Vec3& Omega_spin_accum, double leak_accum, const Mat3* C_accum = nullptr,
    double T_curv_accum = 0.0, double D_bath_accum = 0.0)
{
    const Species s = st.species[idx];
    if (s == Species::Inactive) {
        dv_out.dX[idx] = {}; dv_out.dP[idx] = {};
        dv_out.dAr[idx] = {}; dv_out.dAi[idx] = {}; dv_out.dspin[idx] = {};
        if (dv_out.dZEr) dv_out.dZEr[idx] = 0.0;
        if (dv_out.dZEi) dv_out.dZEi[idx] = 0.0;
        st.leak_rate[idx] = 0.0;
        return;
    }
    const int32_t B = baryon_number(s);
    const Vec3 p_star = st.P[idx] - st.omega_vec[idx] * rmf_coupling_weight(s);
    const double m_eff = st.m_eff[idx];
    const double E_kin = std::sqrt(p_star.norm2() + m_eff * m_eff);
    const Vec3 v_kin = p_star * (1.0 / E_kin);

    // General 3x3 tensor momentum-covariance group-velocity shift (Eq. 49):
    //   dv_disp = -(1 / E*^2) * [ C v + 1/2 v (Tr C - 3 v^T C v) ], C = Ar + 4 Ai Sigma Ai
    Vec3 dv_disp{};
    if (params.dynamic_widths && B > 0) {
        const SymMat3& Ar = st.Ar[idx];
        const SymMat3& Ai = st.Ai[idx];
        const SymMat3 Sig = Ar.inv() * 0.25;
        const SymMat3 C_mom = Ar + sym_sandwich(Ai, Sig) * 4.0;
        const Vec3 Cv = C_mom.mul_vec(v_kin);
        const double vCv = v_kin.dot(Cv);
        dv_disp = (Cv + v_kin * (0.5 * (C_mom.trace() - 3.0 * vCv))) * (-1.0 / (E_kin * E_kin));
    }

    Vec3 v_tot = v_kin + dv_disp + dv_accum;
    const double v2 = v_tot.norm2();
    if (v2 >= 0.995) v_tot = v_tot * (std::sqrt(0.995 / v2)); // Strict worldline subluminality |v| < c

    dv_out.dX[idx] = v_tot;
    dv_out.dP[idx] = F_accum;
    st.leak_rate[idx] = leak_accum;

    if (params.dynamic_widths) {
        // Relativistic anisotropic inverse mass tensor M_rel^{*-1} = (I - v v^T) / E* + mixed -(C A + A C^T)
        const SymMat3 Minv = (SymMat3::identity(1.0) - SymMat3::outer(v_kin)) * (1.0 / E_kin);
        const SymMat3& Ar = st.Ar[idx];
        const SymMat3& Ai = st.Ai[idx];
        dv_out.dAr[idx] = sym_triple_sum(Ar, Minv, Ai) * 2.0;
        dv_out.dAi[idx] = (sym_sandwich(Ai, Minv) - sym_sandwich(Ar, Minv)) * 2.0 + K_accum * 0.5;
        if (C_accum) {
            dv_out.dAr[idx] = dv_out.dAr[idx] - C_accum->sym_prod_sum(Ar);
            dv_out.dAi[idx] = dv_out.dAi[idx] - C_accum->sym_prod_sum(Ai);
        }
        if (dv_out.dZEr && dv_out.dZEi && st.ZEr && st.ZEi) {
            const double lam_fm = (params.lambda_ff_gev * 1000.0) / HBARC_MEV_FM;
            const double lam2 = lam_fm * lam_fm;
            const double B_d = (B > 0) ? static_cast<double>(B) : 1.0;
            const double p_nuc2 = st.P[idx].norm2() / (B_d * B_d);
            const double ff = 1.0 / (1.0 + p_nuc2 / lam2);
            const double m0 = bare_mass_fm_inv(s);
            const double sig_net = st.omega0[idx] - (m0 - m_eff) * (m_eff / E_kin);
            const double E_nuc = E_kin / B_d;
            const double re_sig_pp = (B > 0 && params.enable_rmf)
                ? (sig_net * (2.0 * ff / lam2) * (4.0 * ff * E_nuc * E_nuc / lam2 - 1.0))
                : 0.0;
            const double zr = st.ZEr[idx], zi = st.ZEi[idx];
            // Wave-packet mass-shell coherence restoration time tau_shell = 4 * sigma0_fm (~3.4 fm/c):
            //   Since Z_E ~ (sigma_E^off)^2, variance decays at rate 2 / tau_shell = 1 / (2 * sigma0_fm):
            //   dZ_E/dt = -(2/tau_shell) Z_E + 8 D_E^bath + 2i T_curv - (i/2) Re Sigma^{R''} Z_E^2
            // Drives sigma_E^off(t) -> 0 exponentially in vacuum where D_E^bath = 0 and T_curv = 0!
            const double gamma_z = 2.0 / (4.0 * params.sigma0_fm);
            dv_out.dZEr[idx] = -gamma_z * zr + 8.0 * D_bath_accum + re_sig_pp * zr * zi;
            dv_out.dZEi[idx] = -gamma_z * zi + 2.0 * T_curv_accum - 0.5 * re_sig_pp * (zr * zr - zi * zi);
        }
    } else {
        dv_out.dAr[idx] = {};
        dv_out.dAi[idx] = {};
        if (dv_out.dZEr) dv_out.dZEr[idx] = 0.0;
        if (dv_out.dZEi) dv_out.dZEi[idx] = 0.0;
    }

    dv_out.dspin[idx] = params.enable_spin ? Omega_spin_accum.cross(st.spin[idx]) : Vec3{};
}

} // namespace piqmd
