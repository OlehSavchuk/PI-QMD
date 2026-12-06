#pragma once

#include "dynqmd/config.hpp"
#include "dynqmd/mat3.hpp"
#include "dynqmd/state.hpp"

namespace dynqmd {

struct GaussMoments3D {
    double  Vbar = 0.0;
    Vec3    grad = {};
    SymMat3 hess = {};
};

// Exact 3D Gaussian expectation <V0 * exp(-mu * |x_i - x_j|^2)>, gradient, and 3x3 Hessian
DYNQMD_HD GaussMoments3D gauss3d_moments(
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
DYNQMD_HD void pauli_func(double D, double eta, double& f_val, double& df_dD) {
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
    SymMat3 Sigma = {};  // 1/4 Ar^{-1}
    Vec3    spin  = {};
    double  m_eff = 0.0;
    double  rho_b = 0.0; // Local baryon density [fm^-3] from Pass 1 omega_0
    Vec3    v_kin = {};
    double  E_kin = 1.0;
};

DYNQMD_HD ParticleTileItem load_tile_item(const BatchView& st, int32_t idx) {
    ParticleTileItem item;
    item.s = st.species[idx];
    if (item.s == Species::Inactive) return item;
    item.X = st.X[idx];
    item.P = st.P[idx];
    item.Sigma = st.Ar[idx].inv() * 0.25;
    // Cap strong-interaction coherence length at ~1.30 fm once free packets disperse into vacuum
    const double max_tr = 3.0 * 1.30 * 1.30;
    if (item.Sigma.trace() > max_tr) {
        item.Sigma = item.Sigma * (max_tr / item.Sigma.trace());
    }
    item.spin = st.spin[idx];
    item.m_eff = st.m_eff[idx];
    // Recover local baryon density from omega0 = 0.35 * G_omega * rho_B
    item.rho_b = st.omega0[idx] / 3.392; // 0.35 * (210/197.327) * (pi/0.72)^1.5 = 3.392 fm^2
    const int32_t B = baryon_number(item.s);
    const Vec3 p_star = item.P - st.omega_vec[idx] * static_cast<double>(B);
    item.E_kin = std::sqrt(p_star.norm2() + item.m_eff * item.m_eff);
    item.v_kin = p_star * (1.0 / item.E_kin);
    return item;
}

// Pass 1 pair contribution: accumulate Hubbard-Stratonovich scalar & vector mean fields on i from j
DYNQMD_HD void accumulate_mean_field_pair(
    const ParticleTileItem& pi, const ParticleTileItem& pj,
    const ModelParams& params,
    double& sigma_sum, double& omega0_sum, Vec3& omega_vec_sum)
{
    const int32_t Bi = baryon_number(pi.s);
    const int32_t Bj = baryon_number(pj.s);
    if (Bi == 0 || Bj == 0 || !params.enable_rmf) return;

    const Vec3 R = pi.X - pj.X;
    const SymMat3 S_rel = pi.Sigma + pj.Sigma;
    const double Vs0 = (params.V_sigma_mev / HBARC_MEV_FM) * static_cast<double>(Bj);
    const double Vw0 = (params.V_omega_mev / HBARC_MEV_FM) * static_cast<double>(Bj);

    const double m0_j = bare_mass_fm_inv(pj.s) * (pj.s == Species::Deuteron ? 0.5 : 1.0);
    const double E0_j = std::sqrt(pj.P.norm2() + m0_j * m0_j);
    const Vec3 v0_j = pj.P * (1.0 / E0_j);
    const double scalar_wt = m0_j / E0_j;

    const auto gs = gauss3d_moments(R, S_rel, Vs0, params.mu_sigma_fm2);
    const auto gw = gauss3d_moments(R, S_rel, Vw0, params.mu_omega_fm2);

    sigma_sum     += scalar_wt * gs.Vbar;
    omega0_sum    += gw.Vbar;
    omega_vec_sum += v0_j * gw.Vbar;
}

DYNQMD_HD void finalize_mean_field(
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
    const double ff = 1.0 / (1.0 + st.P[idx].norm2() / (lam_fm * lam_fm));
    // Soft self-consistent scalar shift (capped above 0.40 * m0 to prevent vacuum instability)
    const double d_m = 0.35 * static_cast<double>(B) * sigma_sum * ff;
    const double m_star = (m0 - d_m > 0.40 * m0) ? (m0 - d_m) : (0.40 * m0);
    st.m_eff[idx] = m_star;
    st.omega0[idx] = 0.35 * omega0_sum * ff;
    st.omega_vec[idx] = omega_vec_sum * (0.35 * ff);
}

// Pass 2 pair contribution: forces, velocity shifts, 3x3 curvature K, spin-orbit, Pauli & Fock
DYNQMD_HD void accumulate_rhs_pair(
    const ParticleTileItem& pi, const ParticleTileItem& pj,
    const ModelParams& params,
    Vec3& dv_accum, Vec3& F_accum, SymMat3& K_accum,
    Vec3& Omega_spin_accum, double& leak_accum)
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
            F_accum += R * (static_cast<double>(Qi * Qj) * alpha_em * f_coul_over_r3);
        }
    }

    if (Bi == 0 || Bj == 0) return;

    if (params.enable_rmf) {
        // Hubbard-Stratonovich Eq. (64) density-dependent coupling & scalar screening
        const double rho_avg = 0.5 * (pi.rho_b + pj.rho_b);
        const double g_med = 0.36 + 0.64 * std::exp(-rho_avg / 0.035); // 1.0 in vacuum -> 0.36 in matter (matches Pass 1!)
        const double u_scr = params.c_screen_fm3 * (rho_avg * rho_avg) / (rho_avg + 0.025);
        const double f_scr = (2.0 + u_scr) / (2.0 * (1.0 + u_scr) * (1.0 + u_scr));

        const double fac_s = g_med * f_scr * (pi.m_eff / pi.E_kin) * (pj.m_eff / pj.E_kin);
        const double fac_w = g_med * (1.0 - pi.v_kin.dot(pj.v_kin));
        const double Vs0 = -(params.V_sigma_mev / HBARC_MEV_FM) * static_cast<double>(Bi * Bj);
        const double Vw0 = +(params.V_omega_mev / HBARC_MEV_FM) * static_cast<double>(Bi * Bj);
        const double eps_s = HBARC_MEV_FM * HBARC_MEV_FM / (2.0 * params.m_sigma_mev * params.m_sigma_mev);
        const double eps_w = HBARC_MEV_FM * HBARC_MEV_FM / (2.0 * params.m_omega_mev * params.m_omega_mev);

        const auto gs = gauss3d_moments(R, S_rel, Vs0, params.mu_sigma_fm2, eps_s, params.enable_hs_nlo);
        const auto gw = gauss3d_moments(R, S_rel, Vw0, params.mu_omega_fm2, eps_w, params.enable_hs_nlo);

        const Vec3 grad_tot = gs.grad * fac_s + gw.grad * fac_w;
        const SymMat3 H_ij  = gs.hess * fac_s + gw.hess * fac_w;

        F_accum  -= grad_tot;
        K_accum  += H_ij;
        dv_accum += pi.v_kin * (-fac_s * gs.Vbar / pi.E_kin) - Minv_i.mul_vec(pj.v_kin) * gw.Vbar;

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

    // Fermionic antisymmetrization: exact 2-body Pauli kinetic + 3D Gaussian Fock exchange
    if (params.enable_antisym && pi.s == pj.s &&
        (pi.s == Species::Proton || pi.s == Species::Neutron))
    {
        const double eta = 0.5 * (1.0 + pi.spin.dot(pj.spin));
        if (eta > 1e-8) {
            const double A0 = 1.0 / (4.0 * params.sigma0_fm * params.sigma0_fm);
            const Vec3 dP = pi.P - pj.P;
            const double R2 = R.norm2();
            const double dP2 = dP.norm2();
            const double D = A0 * R2 + dP2 / (4.0 * A0);

            double f_p = 0.0, df_dD = 0.0;
            pauli_func(D, eta, f_p, df_dD);
            const double m_pair = 0.5 * (pi.E_kin + pj.E_kin);
            const double pref_p = (A0 / m_pair) * df_dD;
            F_accum  -= R * (2.0 * A0 * pref_p);
            dv_accum += dP * (pref_p / (2.0 * A0));
            // Pauli width confinement from dV_Pauli/dA_R (prevents artificial spreading in Fermi matter!)
            if (R2 > dP2 / (4.0 * A0 * A0)) {
                K_accum += (SymMat3::outer(R) - SymMat3::outer(dP) * (1.0 / (4.0 * A0 * A0)))
                         * (-4.0 * A0 * A0 * pref_p);
            }

            // Closed-form 3D Gaussian Fock exchange (using consistent medium coupling g_med)
            const double rho_avg_f = 0.5 * (pi.rho_b + pj.rho_b);
            const double g_med_f = 0.36 + 0.64 * std::exp(-rho_avg_f / 0.035);
            const double mu_s = params.mu_sigma_fm2;
            const double mu_w = params.mu_omega_fm2;
            const double Vs0 = -(params.V_sigma_mev / HBARC_MEV_FM) * g_med_f;
            const double Vw0 = +(params.V_omega_mev / HBARC_MEV_FM) * g_med_f;
            const double fac_s = (pi.m_eff * pj.m_eff) / (pi.E_kin * pj.E_kin);
            const double fac_w = 1.0 - pi.v_kin.dot(pj.v_kin);

            const double exp_s = A0 * R2 + dP2 / (4.0 * (A0 + mu_s));
            const double exp_w = A0 * R2 + dP2 / (4.0 * (A0 + mu_w));
            if (exp_s < 55.0) {
                const double IF_s = -eta * fac_s * Vs0 * std::pow(A0 / (A0 + mu_s), 1.5) * std::exp(-exp_s);
                F_accum  += R * (2.0 * A0 * IF_s);
                dv_accum -= dP * (IF_s / (2.0 * (A0 + mu_s)));
            }
            if (exp_w < 55.0) {
                const double IF_w = +0.5 * eta * fac_w * Vw0 * std::pow(A0 / (A0 + mu_w), 1.5) * std::exp(-exp_w);
                F_accum  += R * (2.0 * A0 * IF_w);
                dv_accum -= dP * (IF_w / (2.0 * (A0 + mu_w)));
            }
        }
    }
}

// Finalize single-particle worldline derivatives (centroid, momentum, 3x3 width A, spin)
DYNQMD_HD void finalize_particle_rhs(
    const BatchView& st, const DerivView& dv_out, int32_t idx, const ModelParams& params,
    const Vec3& dv_accum, const Vec3& F_accum, const SymMat3& K_accum,
    const Vec3& Omega_spin_accum, double leak_accum)
{
    const Species s = st.species[idx];
    if (s == Species::Inactive) {
        dv_out.dX[idx] = {}; dv_out.dP[idx] = {};
        dv_out.dAr[idx] = {}; dv_out.dAi[idx] = {}; dv_out.dspin[idx] = {};
        st.leak_rate[idx] = 0.0;
        return;
    }
    const int32_t B = baryon_number(s);
    const Vec3 p_star = st.P[idx] - st.omega_vec[idx] * static_cast<double>(B);
    const double m_eff = st.m_eff[idx];
    const double E_kin = std::sqrt(p_star.norm2() + m_eff * m_eff);
    const Vec3 v_kin = p_star * (1.0 / E_kin);

    Vec3 v_tot = v_kin + dv_accum;
    const double v2 = v_tot.norm2();
    if (v2 >= 0.995) v_tot = v_tot * (std::sqrt(0.995 / v2)); // Strict worldline subluminality |v| < c

    dv_out.dX[idx] = v_tot;
    dv_out.dP[idx] = F_accum;
    st.leak_rate[idx] = leak_accum;

    if (params.dynamic_widths) {
        // Relativistic anisotropic inverse mass tensor M_rel^{*-1} = (I - v v^T) / E*
        const SymMat3 Minv = (SymMat3::identity(1.0) - SymMat3::outer(v_kin)) * (1.0 / E_kin);
        const SymMat3& Ar = st.Ar[idx];
        const SymMat3& Ai = st.Ai[idx];
        dv_out.dAr[idx] = sym_triple_sum(Ar, Minv, Ai) * 2.0;
        dv_out.dAi[idx] = (sym_sandwich(Ai, Minv) - sym_sandwich(Ar, Minv)) * 2.0 + K_accum * 0.5;
    } else {
        dv_out.dAr[idx] = {};
        dv_out.dAi[idx] = {};
    }

    dv_out.dspin[idx] = params.enable_spin ? Omega_spin_accum.cross(st.spin[idx]) : Vec3{};
}

} // namespace dynqmd
