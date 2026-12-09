#pragma once

#include <cmath>
#include "piqmd/physics_kernels.hpp"

namespace piqmd {

struct Vec3f {
    float x = 0.0f, y = 0.0f, z = 0.0f;

    PIQMD_HD Vec3f operator+(const Vec3f& o) const { return {x + o.x, y + o.y, z + o.z}; }
    PIQMD_HD Vec3f operator-(const Vec3f& o) const { return {x - o.x, y - o.y, z - o.z}; }
    PIQMD_HD Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
    PIQMD_HD Vec3f& operator+=(const Vec3f& o) { x += o.x; y += o.y; z += o.z; return *this; }
    PIQMD_HD Vec3f& operator-=(const Vec3f& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }

    PIQMD_HD float dot(const Vec3f& o) const { return x * o.x + y * o.y + z * o.z; }
    PIQMD_HD float norm2() const { return x * x + y * y + z * z; }
    PIQMD_HD float norm() const { return sqrtf(norm2()); }
    PIQMD_HD Vec3f cross(const Vec3f& o) const {
        return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
    }
};

PIQMD_HD Vec3f from_vec3(const Vec3& v) {
    return {static_cast<float>(v.x), static_cast<float>(v.y), static_cast<float>(v.z)};
}
PIQMD_HD Vec3 to_vec3(const Vec3f& v) {
    return {static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z)};
}

struct SymMat3f {
    float xx = 0.0f, yy = 0.0f, zz = 0.0f;
    float xy = 0.0f, xz = 0.0f, yz = 0.0f;

    PIQMD_HD static SymMat3f identity(float s = 1.0f) { return {s, s, s, 0.0f, 0.0f, 0.0f}; }
    PIQMD_HD static SymMat3f outer(const Vec3f& u) {
        return {u.x * u.x, u.y * u.y, u.z * u.z, u.x * u.y, u.x * u.z, u.y * u.z};
    }
    PIQMD_HD SymMat3f operator+(const SymMat3f& o) const {
        return {xx + o.xx, yy + o.yy, zz + o.zz, xy + o.xy, xz + o.xz, yz + o.yz};
    }
    PIQMD_HD SymMat3f operator-(const SymMat3f& o) const {
        return {xx - o.xx, yy - o.yy, zz - o.zz, xy - o.xy, xz - o.xz, yz - o.yz};
    }
    PIQMD_HD SymMat3f operator*(float s) const {
        return {xx * s, yy * s, zz * s, xy * s, xz * s, yz * s};
    }
    PIQMD_HD SymMat3f& operator+=(const SymMat3f& o) {
        xx += o.xx; yy += o.yy; zz += o.zz; xy += o.xy; xz += o.xz; yz += o.yz;
        return *this;
    }
    PIQMD_HD Vec3f mul_vec(const Vec3f& v) const {
        return {xx * v.x + xy * v.y + xz * v.z,
                xy * v.x + yy * v.y + yz * v.z,
                xz * v.x + yz * v.y + zz * v.z};
    }
    PIQMD_HD float quad_form(const Vec3f& v) const { return v.dot(mul_vec(v)); }
    PIQMD_HD float trace() const { return xx + yy + zz; }
    PIQMD_HD float det() const {
        return xx * (yy * zz - yz * yz) - xy * (xy * zz - xz * yz) + xz * (xy * yz - yy * xz);
    }
    PIQMD_HD SymMat3f inv() const {
        const float c_xx =  (yy * zz - yz * yz);
        const float c_yy =  (xx * zz - xz * xz);
        const float c_zz =  (xx * yy - xy * xy);
        const float c_xy = -(xy * zz - xz * yz);
        const float c_xz =  (xy * yz - yy * xz);
        const float c_yz = -(xx * yz - xy * xz);
        const float d = xx * c_xx + xy * c_xy + xz * c_xz;
        const float inv_d = 1.0f / (fabsf(d) > 1e-24f ? d : 1e-24f);
        return {c_xx * inv_d, c_yy * inv_d, c_zz * inv_d, c_xy * inv_d, c_xz * inv_d, c_yz * inv_d};
    }
};

PIQMD_HD SymMat3f from_sym3(const SymMat3& s) {
    return {static_cast<float>(s.xx), static_cast<float>(s.yy), static_cast<float>(s.zz),
            static_cast<float>(s.xy), static_cast<float>(s.xz), static_cast<float>(s.yz)};
}
PIQMD_HD SymMat3 to_sym3(const SymMat3f& s) {
    return {static_cast<double>(s.xx), static_cast<double>(s.yy), static_cast<double>(s.zz),
            static_cast<double>(s.xy), static_cast<double>(s.xz), static_cast<double>(s.yz)};
}

struct Mat3f {
    float m[3][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    PIQMD_HD void add_outer(const Vec3f& u, const Vec3f& v, float scale = 1.0f) {
        const float ux = u.x * scale, uy = u.y * scale, uz = u.z * scale;
        m[0][0] += ux * v.x; m[0][1] += ux * v.y; m[0][2] += ux * v.z;
        m[1][0] += uy * v.x; m[1][1] += uy * v.y; m[1][2] += uy * v.z;
        m[2][0] += uz * v.x; m[2][1] += uz * v.y; m[2][2] += uz * v.z;
    }
};

PIQMD_HD void accum_mat3_f32_to_f64(Mat3& dst, const Mat3f& src) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            dst.m[r][c] += static_cast<double>(src.m[r][c]);
}

// Fast unrolled A * M * A for symmetric 3x3 float matrices (zero loops, pure FP32 FMA!)
PIQMD_HD SymMat3f sym_sandwich_f32(const SymMat3f& A, const SymMat3f& M) {
    const float b00 = M.xx * A.xx + M.xy * A.xy + M.xz * A.xz;
    const float b01 = M.xx * A.xy + M.xy * A.yy + M.xz * A.yz;
    const float b02 = M.xx * A.xz + M.xy * A.yz + M.xz * A.zz;
    const float b10 = M.xy * A.xx + M.yy * A.xy + M.yz * A.xz;
    const float b11 = M.xy * A.xy + M.yy * A.yy + M.yz * A.yz;
    const float b12 = M.xy * A.xz + M.yy * A.yz + M.yz * A.zz;
    const float b20 = M.xz * A.xx + M.yz * A.xy + M.zz * A.xz;
    const float b21 = M.xz * A.xy + M.yz * A.yy + M.zz * A.yz;
    const float b22 = M.xz * A.xz + M.yz * A.yz + M.zz * A.zz;
    return {
        A.xx * b00 + A.xy * b10 + A.xz * b20,
        A.xy * b01 + A.yy * b11 + A.yz * b21,
        A.xz * b02 + A.yz * b12 + A.zz * b22,
        A.xx * b01 + A.xy * b11 + A.xz * b21,
        A.xx * b02 + A.xy * b12 + A.xz * b22,
        A.xy * b02 + A.yy * b12 + A.yz * b22
    };
}

struct GaussMoments3Df {
    float     Vbar = 0.0f;
    Vec3f     grad = {};
    SymMat3f  hess = {};
};

PIQMD_HD GaussMoments3Df gauss3d_moments_f32(
    const Vec3f& R12, const SymMat3f& Sigma_rel, float V0, float mu,
    float eps_nlo = 0.0f, bool use_nlo = false)
{
    const SymMat3f M = SymMat3f::identity(1.0f) + Sigma_rel * (2.0f * mu);
    const float detM = M.det();
    if (detM <= 1e-18f) return {};
    const SymMat3f Q = M.inv() * mu;
    const Vec3f QR = Q.mul_vec(R12);
    const float quad = R12.dot(QR);
    if (quad > 50.0f) return {};

    float Vbar = (V0 / sqrtf(detM)) * expf(-quad);
    if (use_nlo && eps_nlo > 0.0f) {
        const float corr = 1.0f + 0.15f * eps_nlo * (2.0f * quad - Q.trace());
        Vbar *= (corr > 0.2f ? corr : 0.2f);
    }
    const Vec3f grad = QR * (-2.0f * Vbar);
    const SymMat3f hess = (SymMat3f::outer(QR) * 4.0f - Q * 2.0f) * Vbar;
    return {Vbar, grad, hess};
}

PIQMD_HD void pauli_func_f32(float D, float eta, float& f_val, float& df_dD) {
    if (eta <= 1e-8f || D > 45.0f) {
        f_val = 0.0f; df_dD = 0.0f;
        return;
    }
    if (fabsf(eta - 1.0f) < 1e-6f && D < 1e-3f) {
        f_val = 1.0f - 0.5f * D + (D * D) * 0.083333336f;
        df_dD = -0.5f + D * 0.16666667f;
        return;
    }
    const float w = eta * expf(-D);
    const float denom = (1.0f - w > 1e-6f) ? (1.0f - w) : 1e-6f;
    f_val = (D * w) / denom;
    df_dD = w * (1.0f - w - D) / (denom * denom);
}

struct ModelParamsF32 {
    float V_sig_fm = 0.0f, mu_sig = 0.0f, eps_s = 0.0f;
    float V_om_fm  = 0.0f, mu_om  = 0.0f, eps_w = 0.0f;
    float tau_sig  = 0.0f, c_screen = 0.0f;
    float A0 = 0.0f, inv_A0 = 0.0f, alpha_em = 0.0f;
    float ps_sig = 0.0f, alpha_d_sig = 0.0f, inv_2_A0_mus = 0.0f, inv_4_A0_mus = 0.0f;
    float ps_om  = 0.0f, alpha_d_om  = 0.0f, inv_2_A0_muw = 0.0f, inv_4_A0_muw = 0.0f;
    uint8_t enable_rmf = 1, enable_coulomb = 1, enable_hs_nlo = 1, enable_antisym = 1, enable_spin = 1;
};

inline ModelParamsF32 make_params_f32(const ModelParams& p) {
    ModelParamsF32 f;
    f.V_sig_fm = static_cast<float>(p.V_sigma_mev / HBARC_MEV_FM);
    f.mu_sig   = static_cast<float>(p.mu_sigma_fm2);
    f.eps_s    = static_cast<float>((HBARC_MEV_FM * HBARC_MEV_FM) / (2.0 * p.m_sigma_mev * p.m_sigma_mev));
    f.V_om_fm  = static_cast<float>(p.V_omega_mev / HBARC_MEV_FM);
    f.mu_om    = static_cast<float>(p.mu_omega_fm2);
    f.eps_w    = static_cast<float>((HBARC_MEV_FM * HBARC_MEV_FM) / (2.0 * p.m_omega_mev * p.m_omega_mev));
    f.tau_sig  = static_cast<float>(HBARC_MEV_FM / p.m_sigma_mev);
    f.c_screen = static_cast<float>(p.c_screen_fm3);
    const double a0_d = 1.0 / (4.0 * p.sigma0_fm * p.sigma0_fm);
    f.A0       = static_cast<float>(a0_d);
    f.inv_A0   = static_cast<float>(1.0 / a0_d);
    f.alpha_em = static_cast<float>(1.439964 / HBARC_MEV_FM);
    const float rs = f.A0 / (f.A0 + f.mu_sig);
    f.ps_sig   = rs * sqrtf(rs);
    f.alpha_d_sig = (f.A0 * f.mu_sig) / (f.A0 + f.mu_sig);
    f.inv_2_A0_mus = 0.5f / (f.A0 + f.mu_sig);
    f.inv_4_A0_mus = 0.25f / (f.A0 + f.mu_sig);
    const float rw = f.A0 / (f.A0 + f.mu_om);
    f.ps_om    = rw * sqrtf(rw);
    f.alpha_d_om  = (f.A0 * f.mu_om) / (f.A0 + f.mu_om);
    f.inv_2_A0_muw = 0.5f / (f.A0 + f.mu_om);
    f.inv_4_A0_muw = 0.25f / (f.A0 + f.mu_om);
    f.enable_rmf     = p.enable_rmf ? 1 : 0;
    f.enable_coulomb = p.enable_coulomb ? 1 : 0;
    f.enable_hs_nlo  = p.enable_hs_nlo ? 1 : 0;
    f.enable_antisym = p.enable_antisym ? 1 : 0;
    f.enable_spin    = p.enable_spin ? 1 : 0;
    return f;
}

// Compact 120-byte single-precision shared-memory tile item (2.3x smaller than FP64 tile!)
struct ParticleTileItemF32 {
    Species   s     = Species::Inactive;
    int8_t    B     = 0;
    int8_t    Q     = 0;
    Vec3f     X     = {};
    Vec3f     P     = {};
    SymMat3f  Ai    = {};
    SymMat3f  Sigma = {};
    Vec3f     spin  = {};
    Vec3f     v_kin = {};
    float     m_eff = 0.0f;
    float     m_rat = 1.0f; // m_eff / m0
    float     gq    = 0.0f; // rmf_coupling_weight(s)
    float     rho_b = 0.0f;
    float     wt    = 1.0f;
    float     E_kin = 1.0f;
};

PIQMD_HD ParticleTileItemF32 load_tile_item_f32(const BatchView& st, int32_t idx) {
    ParticleTileItemF32 item;
    item.s = st.species[idx];
    if (item.s == Species::Inactive) return item;
    item.B  = static_cast<int8_t>(baryon_number(item.s));
    item.Q  = static_cast<int8_t>(electric_charge(item.s));
    item.gq = static_cast<float>(rmf_coupling_weight(item.s));
    item.X  = from_vec3(st.X[idx]);
    item.P  = from_vec3(st.P[idx]);
    item.wt = static_cast<float>(st.wt(idx));
    item.Ai = from_sym3(st.Ai[idx]);
    SymMat3 sig_d = st.Ar[idx].inv() * 0.25;
    const double max_tr = 3.0 * 1.30 * 1.30;
    if (sig_d.trace() > max_tr) sig_d = sig_d * (max_tr / sig_d.trace());
    item.Sigma = from_sym3(sig_d);
    item.spin  = from_vec3(st.spin[idx]);
    const double m0 = bare_mass_fm_inv(item.s);
    const double me = st.m_eff[idx];
    item.m_eff = static_cast<float>(me);
    item.m_rat = (m0 > 1e-9) ? static_cast<float>(me / m0) : 1.0f;
    item.rho_b = static_cast<float>(st.omega0[idx] / 3.392);
    const Vec3 p_star = st.P[idx] - st.omega_vec[idx] * static_cast<double>(item.gq);
    const double ek = std::sqrt(p_star.norm2() + me * me);
    item.E_kin = static_cast<float>(ek);
    item.v_kin = from_vec3(p_star * (1.0 / ek));
    return item;
}

PIQMD_HD void accumulate_mean_field_pair_f32(
    const ParticleTileItemF32& pi, const ParticleTileItemF32& pj,
    const ModelParamsF32& p,
    float& sigma_sum, float& omega0_sum, Vec3f& omega_vec_sum)
{
    if (pi.B == 0 || pj.B == 0 || !p.enable_rmf) return;

    const float gq_j = pj.gq * pj.wt;
    const Vec3f R = pi.X - pj.X;
    if (R.norm2() > 144.0f) return;
    const SymMat3f S_rel = pi.Sigma + pj.Sigma;
    const float Vs0   = p.V_sig_fm * gq_j;
    const float Vw0_b = p.V_om_fm * (static_cast<float>(pj.B) * pj.wt);
    const float Vw0_q = p.V_om_fm * gq_j;

    const float mj_use = (pj.m_eff > 0.1f) ? pj.m_eff : static_cast<float>(bare_mass_fm_inv(pj.s));
    const float inv_Ej = 1.0f / sqrtf(pj.P.norm2() + mj_use * mj_use);
    const Vec3f vj_use = pj.P * inv_Ej;
    const float scalar_wt = mj_use * inv_Ej;

    // Notice gwb & gwq share identical (R, S_rel, mu_om) -> compute ONE Gaussian instead of TWO!
    const auto gs  = gauss3d_moments_f32(R, S_rel, Vs0,   p.mu_sig);
    const auto gw1 = gauss3d_moments_f32(R, S_rel, 1.0f,  p.mu_om);

    const SymMat3f Minv_j = (SymMat3f::identity(1.0f) - SymMat3f::outer(vj_use)) * inv_Ej;
    const Vec3f j_phase = Minv_j.mul_vec(pj.Ai.mul_vec(pj.Sigma.mul_vec(gw1.grad * Vw0_q)));

    sigma_sum     += scalar_wt * gs.Vbar;
    omega0_sum    += Vw0_b * gw1.Vbar;
    omega_vec_sum += vj_use * (Vw0_q * gw1.Vbar) + j_phase;
}

PIQMD_HD void accumulate_rhs_pair_f32(
    const ParticleTileItemF32& pi, const ParticleTileItemF32& pj,
    const ModelParamsF32& p,
    Vec3f& dv_accum, Vec3f& F_accum, SymMat3f& K_accum,
    Vec3f& Omega_spin_accum, float& leak_accum, Mat3f& C_accum,
    float& T_curv_accum, float& D_bath_accum)
{
    const Vec3f R = pi.X - pj.X;
    const float r2 = R.norm2();
    const SymMat3f S_rel = pi.Sigma + pj.Sigma;

    if (p.enable_coulomb && pi.Q != 0 && pj.Q != 0) {
        const float r = sqrtf(r2);
        const float tr3 = S_rel.trace() * 0.33333334f;
        const float sig2 = (tr3 > 0.15f) ? tr3 : 0.15f;
        const float a_c = 1.0f / sqrtf(2.0f * sig2);
        float f_coul_over_r3 = 1.12837917f * (a_c * a_c * a_c) * 0.33333334f;
        if (r > 1e-4f) {
            const float u = a_c * r;
            f_coul_over_r3 = (erff(u) - 1.12837917f * u * expf(-u * u)) / (r2 * r);
        }
        F_accum += R * (static_cast<float>(pi.Q * pj.Q) * pj.wt * p.alpha_em * f_coul_over_r3);
    }

    if ((pi.s == Species::KaonP || pi.s == Species::Kaon0) && pj.B > 0 && p.enable_rmf) {
        const float Vwk = (0.32f * 0.36f) * p.V_om_fm * (static_cast<float>(pj.B) * pj.wt);
        const auto gwk = gauss3d_moments_f32(R, S_rel, Vwk, p.mu_om);
        F_accum -= gwk.grad;
        return;
    }

    if (pi.B == 0 || pj.B == 0) return;

    // Exact cutoff: for r^2 > 144 fm^2 (r > 12 fm), nuclear sigma/omega/Pauli/Fock Gaussians < 10^{-18}!
    if (r2 > 144.0f) return;

    const float inv_Ei = 1.0f / pi.E_kin;
    const SymMat3f Minv_i = (SymMat3f::identity(1.0f) - SymMat3f::outer(pi.v_kin)) * inv_Ei;

    if (p.enable_rmf) {
        const float rho_avg = 0.5f * (pi.rho_b + pj.rho_b);
        const float g_med = 0.36f + 0.64f * expf(-rho_avg * 28.571428f); // 1 / 0.035
        const float kin_scr = 0.35f * rho_avg * (pi.v_kin.norm2() * inv_Ei + pj.v_kin.norm2() / pj.E_kin);
        const float u_scr = p.c_screen * (rho_avg * rho_avg) / (rho_avg + 0.025f) + kin_scr;
        const float one_p_u = 1.0f + u_scr;
        const float f_scr = (2.0f + u_scr) / (2.0f * one_p_u * one_p_u);

        const float gq_prod = pi.gq * (pj.gq * pj.wt);
        const float fac_s = g_med * f_scr * (pi.m_eff * inv_Ei) * (pj.m_eff / pj.E_kin);
        const float fac_w = g_med * (1.0f - pi.v_kin.dot(pj.v_kin));
        const float Vs0 = -p.V_sig_fm * gq_prod;
        const float Vw0 = +p.V_om_fm * gq_prod;

        const auto gs = gauss3d_moments_f32(R, S_rel, Vs0, p.mu_sig, p.eps_s, p.enable_hs_nlo != 0);
        const auto gw = gauss3d_moments_f32(R, S_rel, Vw0, p.mu_om,  p.eps_w, p.enable_hs_nlo != 0);

        const Vec3f grad_tot = gs.grad * fac_s + gw.grad * fac_w;
        const SymMat3f H_ij  = gs.hess * fac_s + gw.hess * fac_w;
        const Vec3f Minv_vj  = Minv_i.mul_vec(pj.v_kin);

        F_accum  -= grad_tot;
        K_accum  += H_ij;
        dv_accum += pi.v_kin * (-fac_s * gs.Vbar * inv_Ei) - Minv_vj * (g_med * gw.Vbar);

        const Vec3f dv_ij = pi.v_kin - pj.v_kin;
        T_curv_accum += H_ij.quad_form(dv_ij);

        // Schwinger-Keldysh HS medium-bath energy diffusion D_E^bath [fm^-3] with Luttinger Pauli blocking
        const float v_rel2 = dv_ij.norm2();
        const float v_rel  = sqrtf(v_rel2);
        const float mu_ij  = (pi.E_kin * pj.E_kin) / (pi.E_kin + pj.E_kin);
        const float q2_ij  = (mu_ij * mu_ij) * v_rel2;
        const float rho_pos = (rho_avg > 0.0f) ? (14.8044066f * rho_avg) : 0.0f; // 1.5 * pi^2 * rho_avg
        const float pF2    = cbrtf(rho_pos * rho_pos);
        const float denom_pf = q2_ij + 0.5f * pF2;
        float f_pauli = 1.0f;
        if (denom_pf > 1e-10f) {
            const float r_pf = q2_ij / denom_pf;
            f_pauli = r_pf * r_pf;
        }
        const float dV_dt = dv_ij.dot(grad_tot);
        float g_ov = 0.0f;
        const float detS = S_rel.det();
        if (detS > 1e-18f) {
            const float quad = 0.5f * R.dot(S_rel.inv().mul_vec(R));
            if (quad < 40.0f) g_ov = (0.0634936359f / sqrtf(detS)) * expf(-quad);
        }
        const float sig_nn_star = 5.2f * pi.m_rat * pj.m_rat;
        const float om_rec2 = 0.85f * p.mu_om * v_rel2;
        D_bath_accum += 0.5f * pj.wt * f_pauli * (static_cast<float>(pj.B) * g_ov * sig_nn_star * v_rel * om_rec2
                                                + p.tau_sig * dV_dt * dV_dt);

        C_accum.add_outer(gw.grad, Minv_vj, -g_med);
        C_accum.add_outer(gs.grad, pi.v_kin, -fac_s * inv_Ei);

        const SymMat3f SH = sym_sandwich_f32(H_ij, pj.Sigma);
        leak_accum += 0.125f * fabsf(
            pi.Sigma.xx * SH.xx + pi.Sigma.yy * SH.yy + pi.Sigma.zz * SH.zz +
            2.0f * (pi.Sigma.xy * SH.xy + pi.Sigma.xz * SH.xz + pi.Sigma.yz * SH.yz));

        if (p.enable_spin) {
            const Vec3f grad_coh    = gw.grad - gs.grad;
            const SymMat3f hess_coh = gw.hess - gs.hess;
            const Vec3f p_star_i = pi.v_kin * pi.E_kin;
            const Vec3f p_star_j = pj.v_kin * pj.E_kin;
            const float inv_denom_i = 1.0f / (pi.E_kin * (pi.E_kin + pi.m_eff));
            const float inv_denom_j = 1.0f / (pj.E_kin * (pj.E_kin + pj.m_eff));

            Omega_spin_accum -= p_star_i.cross(grad_coh) * inv_denom_i;
            Omega_spin_accum -= gw.grad.cross(pj.v_kin) * inv_Ei;

            const Vec3f ls_vec = (pi.spin * 0.5f).cross(p_star_i) * inv_denom_i
                               - (pj.spin * 0.5f).cross(p_star_j) * inv_denom_j;
            F_accum  += hess_coh.mul_vec(ls_vec);
            dv_accum -= grad_coh.cross(pi.spin * 0.5f) * inv_denom_i;
        }
    }

    if (p.enable_antisym && pi.s == pj.s &&
        (pi.s == Species::Proton || pi.s == Species::Neutron))
    {
        const float eta = 0.5f * (1.0f + pi.spin.dot(pj.spin));
        if (eta > 1e-7f) {
            const Vec3f dP = pi.P - pj.P;
            const float E_sum = pi.E_kin + pj.E_kin;
            const Vec3f v_bar = (pi.v_kin * pi.E_kin + pj.v_kin * pj.E_kin) * (1.0f / E_sum);
            const float vb2_raw = v_bar.norm2();
            const float v_bar2 = (vb2_raw < 0.98f) ? vb2_raw : 0.98f;
            const float gamma_bar2 = 1.0f / (1.0f - v_bar2);
            const float E_bar = 0.5f * E_sum;

            const SymMat3f vv = SymMat3f::outer(v_bar);
            const SymMat3f AR_p = SymMat3f::identity(p.A0) + vv * (p.A0 * gamma_bar2);
            const SymMat3f AR_inv_p = (SymMat3f::identity(1.0f) - vv) * p.inv_A0;
            const Vec3f gradD_R = AR_p.mul_vec(R) * 2.0f;
            const Vec3f gradD_P = AR_inv_p.mul_vec(dP) * 0.5f;
            const float R2_ar = 0.5f * R.dot(gradD_R);
            const float P2_ar = 0.5f * dP.dot(gradD_P);
            const float D = R2_ar + P2_ar;

            if (D < 45.0f) {
                float f_p = 0.0f, df_dD = 0.0f;
                pauli_func_f32(D, eta, f_p, df_dD);
                const float pref_p = (p.A0 / E_bar) * df_dD;
                F_accum  -= gradD_R * pref_p;
                dv_accum += gradD_P * pref_p;
                if (R2_ar > P2_ar) {
                    K_accum += (SymMat3f::outer(gradD_R) * 0.25f - SymMat3f::outer(gradD_P)) * (-4.0f * pref_p);
                }

                const float rho_avg_f = 0.5f * (pi.rho_b + pj.rho_b);
                const float g_med_f = 0.36f + 0.64f * expf(-rho_avg_f * 28.571428f);
                const float u_scr_f = p.c_screen * (rho_avg_f * rho_avg_f) / (rho_avg_f + 0.025f);
                const float opu = 1.0f + u_scr_f;
                const float f_scr_f = (2.0f + u_scr_f) / (2.0f * opu * opu);
                const float Vs_eff = -p.V_sig_fm * g_med_f * f_scr_f * ((pi.m_eff * pj.m_eff) / (pi.E_kin * pj.E_kin));
                const float Vw_eff = +p.V_om_fm * g_med_f * (1.0f - pi.v_kin.dot(pj.v_kin));

                const float dP2_iso = dP.norm2();
                const float D_iso = p.A0 * r2 + 0.25f * p.inv_A0 * dP2_iso;
                const float w = (D_iso < 45.0f) ? (eta * expf(-D_iso)) : 0.0f;
                const float one_m_w = (1.0f - w > 1e-4f) ? (1.0f - w) : 1e-4f;
                const float inv_omw = 1.0f / one_m_w;
                const Vec3f gD_R_iso = R * (2.0f * p.A0);
                const Vec3f gD_P_iso = dP * (0.5f * p.inv_A0);

                auto accum_fock = [&](float V_eff, float ps, float alpha_d, float inv_2_am, float inv_4_am) {
                    const float V_dir = V_eff * ps * expf(-alpha_d * r2);
                    const Vec3f gR_dir = R * (-2.0f * alpha_d * V_dir);
                    const float exp_f = p.A0 * r2 + dP2_iso * inv_4_am;
                    const float I_fock = (exp_f < 45.0f) ? (V_eff * ps * expf(-exp_f)) : 0.0f;
                    const Vec3f gR_fock = R * (-2.0f * p.A0 * I_fock);
                    const Vec3f gP_fock = dP * (-I_fock * inv_2_am);
                    const float coeff_D = (w * (V_dir - eta * I_fock)) * (inv_omw * inv_omw);
                    F_accum  -= (gR_dir * w - gR_fock * eta) * inv_omw - gD_R_iso * coeff_D;
                    dv_accum += (gP_fock * (-eta)) * inv_omw - gD_P_iso * coeff_D;
                };
                accum_fock(Vs_eff, p.ps_sig, p.alpha_d_sig, p.inv_2_A0_mus, p.inv_4_A0_mus);
                accum_fock(Vw_eff, p.ps_om,  p.alpha_d_om,  p.inv_2_A0_muw, p.inv_4_A0_muw);
            }
        }
    }
}

} // namespace piqmd
