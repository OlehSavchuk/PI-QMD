#pragma once

#include "piqmd/fp32_kernels.cuh"
#include "piqmd/reactions.hpp"

namespace piqmd {

PIQMD_HD SymMat3f sym_triple_sum_f32(const SymMat3f& A, const SymMat3f& M, const SymMat3f& B) {
    const float mb00 = M.xx * B.xx + M.xy * B.xy + M.xz * B.xz;
    const float mb01 = M.xx * B.xy + M.xy * B.yy + M.xz * B.yz;
    const float mb02 = M.xx * B.xz + M.xy * B.yz + M.xz * B.zz;
    const float mb10 = M.xy * B.xx + M.yy * B.xy + M.yz * B.xz;
    const float mb11 = M.xy * B.xy + M.yy * B.yy + M.yz * B.yz;
    const float mb12 = M.xy * B.xz + M.yy * B.yz + M.yz * B.zz;
    const float mb20 = M.xz * B.xx + M.yz * B.xy + M.zz * B.xz;
    const float mb21 = M.xz * B.xy + M.yz * B.yy + M.zz * B.yz;
    const float mb22 = M.xz * B.xz + M.yz * B.yz + M.zz * B.zz;

    const float p00 = A.xx * mb00 + A.xy * mb10 + A.xz * mb20;
    const float p01 = A.xx * mb01 + A.xy * mb11 + A.xz * mb21;
    const float p02 = A.xx * mb02 + A.xy * mb12 + A.xz * mb22;
    const float p10 = A.xy * mb00 + A.yy * mb10 + A.yz * mb20;
    const float p11 = A.xy * mb01 + A.yy * mb11 + A.yz * mb21;
    const float p12 = A.xy * mb02 + A.yy * mb12 + A.yz * mb22;
    const float p20 = A.xz * mb00 + A.yz * mb10 + A.zz * mb20;
    const float p21 = A.xz * mb01 + A.yz * mb11 + A.zz * mb21;
    const float p22 = A.xz * mb02 + A.yz * mb12 + A.zz * mb22;
    return {2.0f * p00, 2.0f * p11, 2.0f * p22, p01 + p10, p02 + p20, p12 + p21};
}

struct RxnSlotF32 {
    Species   s       = Species::Inactive;
    int8_t    B       = 0;
    int8_t    Q       = 0;
    Vec3f     X       = {};
    Vec3f     P       = {};
    Vec3f     spin    = {};
    SymMat3f  Sig_reg = {};
    SymMat3f  Sig_raw = {};
    SymMat3f  SR      = {};
    SymMat3f  SI      = {};
    float     m_eff   = 0.0f;
    float     m0      = 0.0f;
    float     E_eff   = 1.0f;
    float     sigE    = 0.0f;
    float     wt      = 1.0f;
    float     cbrt_B2 = 1.0f;
};

PIQMD_HD RxnSlotF32 load_rxn_slot_f32(const BatchView& st, int32_t g) {
    RxnSlotF32 sl;
    sl.s = st.species[g];
    if (sl.s == Species::Inactive) return sl;
    sl.B  = static_cast<int8_t>(baryon_number(sl.s));
    sl.Q  = static_cast<int8_t>(electric_charge(sl.s));
    sl.X  = from_vec3(st.X[g]);
    sl.P  = from_vec3(st.P[g]);
    sl.spin = from_vec3(st.spin[g]);
    sl.m_eff = static_cast<float>(st.m_eff[g]);
    sl.m0    = static_cast<float>(bare_mass_fm_inv(sl.s));
    sl.E_eff = sqrtf(sl.P.norm2() + sl.m_eff * sl.m_eff);
    sl.sigE  = (st.ZEr && st.ZEi) ? static_cast<float>(particle_sigma_E_mev(st.ZEr[g], st.ZEi[g])) : 0.0f;
    sl.wt    = static_cast<float>(st.wt(g));
    const float b_eff = (sl.B > 0) ? static_cast<float>(sl.B) : 0.35f;
    sl.cbrt_B2 = (sl.B == 1) ? 1.0f : cbrtf(b_eff * b_eff);

    SymMat3f R1 = from_sym3(st.Ar[g]);
    SymMat3f I1 = from_sym3(st.Ai[g]);
    SymMat3f inv_raw = R1.inv();
    sl.Sig_raw = inv_raw * 0.25f;
    const float b_use = (sl.B > 0) ? static_cast<float>(sl.B) : 1.0f;
    const float max_tr = (3.0f * 0.86f * 0.86f) / b_use;
    const float tr1 = sl.Sig_raw.trace();
    sl.Sig_reg = (tr1 > max_tr && tr1 > 1e-12f) ? (sl.Sig_raw * (max_tr / tr1)) : sl.Sig_raw;
    if (tr1 > max_tr && tr1 > 1e-12f) {
        const float sc = tr1 / max_tr;
        R1 = R1 * sc; I1 = I1 * (1.0f / sc); inv_raw = inv_raw * (1.0f / sc);
    }
    sl.SR = (R1 + sym_sandwich_f32(I1, inv_raw)).inv();
    sl.SI = sym_triple_sum_f32(inv_raw, I1, sl.SR) * 0.5f;
    return sl;
}

PIQMD_HD float packet_overlap_f32(const Vec3f& dX, const SymMat3f& Sig_sum) {
    const float detS = Sig_sum.det();
    if (detS <= 1e-18f) return 0.0f;
    const float quad = 0.5f * dX.dot(Sig_sum.inv().mul_vec(dX));
    return (quad <= 45.0f) ? ((0.0634936359f / sqrtf(detS)) * expf(-quad)) : 0.0f;
}

PIQMD_HD float wigner_overlap_f32(
    const Vec3f& r_12, const Vec3f& q_12, float A_int,
    const RxnSlotF32& p1, const RxnSlotF32& p2)
{
    const SymMat3f SR = p1.SR + p2.SR;
    const SymMat3f SI = p1.SI + p2.SI;
    const SymMat3f SR_inv = SR.inv();
    const SymMat3f Ar_rel = (SR + sym_sandwich_f32(SI, SR_inv)).inv();
    const SymMat3f Ai_rel = sym_triple_sum_f32(SR_inv, SI, Ar_rel) * 0.5f;
    const SymMat3f M_R = Ar_rel + SymMat3f::identity(A_int);
    const float det_rel = Ar_rel.det(), det_MR = M_R.det();
    if (det_rel <= 1e-18f || det_MR <= 1e-18f) return 0.0f;
    const SymMat3f M_R_inv = M_R.inv();
    const SymMat3f W_M = M_R + sym_sandwich_f32(Ai_rel, M_R_inv);
    const float det_WM = W_M.det();
    if (det_WM <= 1e-18f) return 0.0f;

    const float a4 = 4.0f * A_int;
    const float pref = sqrtf((det_rel * (a4 * a4 * a4)) / (det_MR * det_WM));
    const Vec3f mr_r = M_R_inv.mul_vec(r_12);
    const Vec3f q_eff = q_12 + Ai_rel.mul_vec(mr_r) * (2.0f * A_int);
    const float sp_arg = (2.0f * A_int) * r_12.dot(Ar_rel.mul_vec(mr_r))
                       + 0.5f * q_eff.dot(W_M.inv().mul_vec(q_eff));
    return (sp_arg <= 45.0f) ? (pref * expf(-sp_arg)) : 0.0f;
}

PIQMD_HD void pauli_cluster_occ_both_f32(
    const RxnSlotF32* slots, int32_t n, int32_t skip_i, int32_t skip_j,
    const Vec3f& X_c, const Vec3f& p_per_nuc, const Vec3f& spin_a,
    float A_cn, float A0, float& fp_out, float& fn_out)
{
    float occ_p = 0.0f, occ_n = 0.0f;
    const float A_sum = A_cn + A0;
    const float ratio = (4.0f * A_cn * A0) / (A_sum * A_sum);
    const float pref = ratio * sqrtf(ratio);
    const float r_coef = (2.0f * A_cn * A0) / A_sum;
    const float max_r2 = 24.0f / r_coef;
    const float p_coef = 0.5f / A_sum;
    for (int32_t k = 0; k < n; ++k) {
        if (k == skip_i || k == skip_j) continue;
        const Species sk = slots[k].s;
        if (sk != Species::Proton && sk != Species::Neutron) continue;
        const float r2 = (X_c - slots[k].X).norm2();
        if (r2 >= max_r2) continue;
        const float eta = 0.5f * (1.0f + spin_a.dot(slots[k].spin));
        if (eta <= 1e-6f) continue;
        const float arg = r_coef * r2 + p_coef * (p_per_nuc - slots[k].P).norm2();
        if (arg < 24.0f) {
            const float v = eta * pref * expf(-arg);
            if (sk == Species::Proton) occ_p += v;
            else                       occ_n += v;
        }
    }
    fp_out = (occ_p < 1.0f) ? occ_p : 1.0f;
    fn_out = (occ_n < 1.0f) ? occ_n : 1.0f;
}

PIQMD_HD float pauli_phase_space_occ_f32(
    const RxnSlotF32* slots, int32_t n, int32_t skip_i, int32_t skip_j,
    Species sa, const Vec3f& Xa, const Vec3f& Pa_cand, const Vec3f& spin_a, float A0)
{
    float occ = 0.0f;
    const float inv_4A0 = 0.25f / A0;
    for (int32_t k = 0; k < n; ++k) {
        if (k == skip_i || k == skip_j || slots[k].s != sa) continue;
        const float r2 = (Xa - slots[k].X).norm2();
        if (A0 * r2 >= 24.0f) continue;
        const float eta = 0.5f * (1.0f + spin_a.dot(slots[k].spin));
        if (eta <= 1e-6f) continue;
        const float D = A0 * r2 + (Pa_cand - slots[k].P).norm2() * inv_4A0;
        if (D < 24.0f) occ += eta * expf(-D);
    }
    return (occ < 1.0f) ? occ : 1.0f;
}

PIQMD_HD float nn_ndelta_rate_f32(const Vec3f& R, const RxnSlotF32& pi, const RxnSlotF32& pj, bool forward_ex) {
    const SymMat3f Sig_tr = pi.Sig_raw + pj.Sig_raw + SymMat3f::identity(1.0f); // 1 / (2 * 0.50) = 1.0
    const float detS = Sig_tr.det();
    if (detS <= 1e-18f) return 0.0f;
    const float quad = 0.5f * R.dot(Sig_tr.inv().mul_vec(R));
    if (quad > 45.0f) return 0.0f;
    const float W_sp = (0.0634936359f / sqrtf(detS)) * expf(-quad);

    const float E_sum = pi.E_eff + pj.E_eff;
    const float s_inv = E_sum * E_sum - (pi.P + pj.P).norm2();
    if (s_inv <= 0.0f) return 0.0f;
    const float sqs = sqrtf(s_inv);
    const float m_sum = pi.m_eff + pj.m_eff;
    if (forward_ex && sqs < m_sum + 0.69955f) return 0.0f; // m_pi = 138.04 / 197.327
    const float thresh = forward_ex ? (m_sum + 1.48526f) : m_sum;
    const float x = (sqs - thresh) * 2.186914f; // 1 / (sqrt(2) * sigE_tot), sigE_tot = 0.32333 fm^-1
    if (x < -4.0f) return 0.0f;

    const float rel_norm = (pi.m_eff * pj.m_eff) / (pi.E_eff * pj.E_eff);
    const float p2_cm = fmaxf(0.0f, 0.25f * (s_inv - m_sum * m_sum));
    const float ff_had = 18.5549f / (18.5549f + p2_cm); // (850 / 197.327)^2 = 18.5549
    return (forward_ex ? 4.1f : 2.05f) * rel_norm * ff_had * W_sp * (0.5f * erfcf(-x));
}

PIQMD_HD float nn_double_delta_rate_f32(const Vec3f& R, const RxnSlotF32& pi, const RxnSlotF32& pj, bool forward_ex) {
    const SymMat3f Sig_tr = pi.Sig_raw + pj.Sig_raw + SymMat3f::identity(1.0f);
    const float detS = Sig_tr.det();
    if (detS <= 1e-18f) return 0.0f;
    const float quad = 0.5f * R.dot(Sig_tr.inv().mul_vec(R));
    if (quad > 45.0f) return 0.0f;
    const float W_sp = (0.0634936359f / sqrtf(detS)) * expf(-quad);

    const float E_sum = pi.E_eff + pj.E_eff;
    const float s_inv = E_sum * E_sum - (pi.P + pj.P).norm2();
    if (s_inv <= 0.0f) return 0.0f;
    const float sqs = sqrtf(s_inv);
    const float m_sum = pi.m_eff + pj.m_eff;
    const float p2_cm = fmaxf(0.0f, 0.25f * (s_inv - m_sum * m_sum));
    if (forward_ex && p2_cm < 7.20f) return 0.0f;
    const float thresh = forward_ex ? (m_sum + 2.97052f) : m_sum;
    const float x = (sqs - thresh) * 1.641445f; // 1 / (sqrt(2) * (85 / 197.327))
    if (x < -4.0f) return 0.0f;
    const float rel_norm = (pi.m_eff * pj.m_eff) / (pi.E_eff * pj.E_eff);
    return (forward_ex ? 3.8f : 0.95f) * rel_norm * (36.9826f / (36.9826f + p2_cm)) * W_sp * (0.5f * erfcf(-x));
}

PIQMD_HD float nn_nstar_rate_f32(const Vec3f& R, const RxnSlotF32& pi, const RxnSlotF32& pj, bool forward_ex) {
    const SymMat3f Sig_tr = pi.Sig_raw + pj.Sig_raw + SymMat3f::identity(1.0f);
    const float detS = Sig_tr.det();
    if (detS <= 1e-18f) return 0.0f;
    const float quad = 0.5f * R.dot(Sig_tr.inv().mul_vec(R));
    if (quad > 45.0f) return 0.0f;
    const float W_sp = (0.0634936359f / sqrtf(detS)) * expf(-quad);

    const float E_sum = pi.E_eff + pj.E_eff;
    const float s_inv = E_sum * E_sum - (pi.P + pj.P).norm2();
    if (s_inv <= 0.0f) return 0.0f;
    const float sqs = sqrtf(s_inv);
    const float m_sum = pi.m_eff + pj.m_eff;
    const float p2_cm = fmaxf(0.0f, 0.25f * (s_inv - m_sum * m_sum));
    if (forward_ex && p2_cm < 7.20f) return 0.0f;
    const float thresh = forward_ex ? (m_sum + 2.74206f) : m_sum;
    const float x = (sqs - thresh) * 1.423744f; // 1 / (sqrt(2) * (98 / 197.327))
    if (x < -4.0f) return 0.0f;
    const float rel_norm = (pi.m_eff * pj.m_eff) / (pi.E_eff * pj.E_eff);
    return (forward_ex ? 3.0f : 1.50f) * rel_norm * (36.9826f / (36.9826f + p2_cm)) * W_sp * (0.5f * erfcf(-x));
}

PIQMD_HD float eval_3body_capture_rate_f32(
    const RxnSlotF32* slots, int32_t n, int32_t i, int32_t j,
    Species s_out, float W_spin, float W_sp, float A_int,
    float delta_B_mev, float gamma_res_mev, float om_rec_mev,
    uint64_t& rng, int32_t& k_chosen)
{
    k_chosen = -1;
    if (W_spin * W_sp <= 1e-11f) return 0.0f;
    const RxnSlotF32& p1 = slots[i];
    const RxnSlotF32& p2 = slots[j];
    const float B1 = static_cast<float>(p1.B), B2 = static_cast<float>(p2.B), B12 = B1 + B2;
    const float w1 = B1 / B12;
    const Vec3f q_12 = (p1.P * B2 - p2.P * B1) * (1.0f / B12);
    const float mu_12 = (p1.m_eff * p2.m_eff) / (p1.m_eff + p2.m_eff);
    const float dE_mev = (q_12.norm2() / (2.0f * mu_12)) * 197.32698f + delta_B_mev;
    const float m_rat = (p1.m_eff + p2.m_eff) / (p1.m0 + p2.m0);
    const float mC_eff = static_cast<float>(bare_mass_fm_inv(s_out)) * m_rat;
    const Vec3f X_cm = p1.X * w1 + p2.X * (1.0f - w1);
    const Vec3f P12 = p1.P + p2.P;
    const float E12 = p1.E_eff + p2.E_eff;
    const float om_base2 = om_rec_mev * om_rec_mev + p1.sigE * p1.sigE + p2.sigE * p2.sigE + gamma_res_mev * gamma_res_mev;
    const float inv_4Aint = 0.25f / A_int;
    const float m_rat2 = m_rat * m_rat;

    float sum_w = 0.0f;
    for (int32_t k = 0; k < n; ++k) {
        if (k == i || k == j) continue;
        const RxnSlotF32& pk = slots[k];
        if (pk.s == Species::Inactive || (pk.X - X_cm).norm2() > 20.25f) continue;

        const float E_tot = E12 + pk.E_eff;
        const Vec3f P_tot = P12 + pk.P;
        const float s3 = E_tot * E_tot - P_tot.norm2();
        const float sum_m = mC_eff + pk.m_eff, diff_m = mC_eff - pk.m_eff;
        if (s3 <= sum_m * sum_m + 1e-6f) continue;

        const float G1k = packet_overlap_f32(p1.X - pk.X, p1.Sig_reg + pk.Sig_reg);
        const float G2k = packet_overlap_f32(p2.X - pk.X, p2.Sig_reg + pk.Sig_reg);
        if (G1k + G2k <= 1e-11f) continue;

        const float sqs = sqrtf(s3);
        const float p_out2 = ((s3 - sum_m * sum_m) * (s3 - diff_m * diff_m)) / (4.0f * s3);
        const float p_out  = sqrtf(p_out2);
        const float mu_Ck  = (sqrtf(p_out2 + mC_eff * mC_eff) * sqrtf(p_out2 + pk.m_eff * pk.m_eff)) / sqs;
        const float v_rel  = fminf(0.95f, p_out / fmaxf(1e-5f, mu_Ck));
        const float T_lab  = fmaxf(0.015f, 0.46945f * v_rel * v_rel);
        const float sig_fm2 = (pk.B > 0) ? (0.1f * fminf(135.0f, 26.5f + 3.5f / (0.042f + T_lab)) * m_rat2) : m_rat2;

        float J1 = 1.0f, J2 = 1.0f;
        if (pk.B > 0) {
            const float r1 = mu_Ck * (p1.m_eff + pk.m_eff) / (p1.m_eff * pk.m_eff);
            const float r2 = mu_Ck * (p2.m_eff + pk.m_eff) / (p2.m_eff * pk.m_eff);
            J1 = fminf(3.5f, r1 * r1); J2 = fminf(3.5f, r2 * r2);
        }
        const float q1 = (B2 / B12) * p_out, q2 = (B1 / B12) * p_out;
        const float F1 = 1.0f - expf(-q1 * q1 * inv_4Aint);
        const float F2 = 1.0f - expf(-q2 * q2 * inv_4Aint);
        const float ff_had = 9.2449f / (9.2449f + fmaxf(0.0f, p_out2 - 3.6f)); // (600/197.327)^2 = 9.2449
        const float gamma_k = pk.wt * v_rel * sig_fm2 * ff_had
            * (p1.cbrt_B2 * pk.cbrt_B2 * J1 * F1 * G1k + p2.cbrt_B2 * pk.cbrt_B2 * J2 * F2 * G2k);

        const float om2 = om_base2 + pk.sigE * pk.sigE;
        if (om2 <= 2.5e-3f) continue;
        const float dE_rec = (delta_B_mev > 0.0f && om_rec_mev > 0.0f)
            ? ((1.5f * A_int * 197.32698f) / fmaxf(0.5f, mu_Ck)) : 0.0f;
        const float diff_E = dE_mev - dE_rec;
        const float arg_E = 0.5f * (diff_E * diff_E) / om2;
        if (arg_E >= 45.0f) continue;
        const float w_k = gamma_k * expf(-arg_E);
        if (w_k > 0.0f) {
            sum_w += w_k;
            if (static_cast<float>(rng_uniform(rng)) * sum_w < w_k) k_chosen = k;
        }
    }
    return W_spin * W_sp * sum_w;
}

enum class RxnAction : uint8_t {
    MergeCluster   = 1,
    NNtoNDelta     = 2,
    ElasticNN      = 3,
    BStarBtoNN     = 4,
    NPiToResonance = 5,
    NNtoDeltaDelta = 6,
    NNtoNNStar     = 7
};

struct RxnProposal {
    int32_t   pair_id  = 0;
    int16_t   i        = 0;
    int16_t   j        = 0;
    int16_t   k_rec    = -1;
    RxnAction act      = RxnAction::MergeCluster;
    Species   s_out    = Species::Inactive;
    Vec3f     spin_out = {};
    Vec3f     dir_cm   = {}; // Unit CM scattering direction for ElasticNN
};

PIQMD_HD uint64_t splitmix_pair_rng(uint64_t base_seed, int32_t pair_id) {
    uint64_t z = base_seed ^ (0xD1B54A32D192ED03ULL * static_cast<uint64_t>(pair_id + 1));
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

PIQMD_HD void decode_pair_index(int32_t p, int32_t n, int32_t& i_out, int32_t& j_out) {
    const int32_t M = (n * (n - 1)) >> 1;
    const int32_t k_rev = (M - 1) - p;
    int32_t r = static_cast<int32_t>((sqrtf(8.0f * static_cast<float>(k_rev) + 1.0f) - 1.0f) * 0.5f);
    while (((r + 1) * (r + 2)) <= (k_rev << 1)) ++r;
    while ((r * (r + 1)) > (k_rev << 1)) --r;
    i_out = (n - 2) - r;
    j_out = (n - 1) - (k_rev - ((r * (r + 1)) >> 1));
}

PIQMD_HD void sample_elastic_cand_f32(
    const RxnSlotF32& pi, const RxnSlotF32& pj, uint64_t& rng,
    Vec3f& Pi_out, Vec3f& Pj_out, Vec3f& dir_cm_out)
{
    const Vec3f P_tot = pi.P + pj.P;
    const float E_tot = pi.E_eff + pj.E_eff;
    const float s = E_tot * E_tot - P_tot.norm2();
    const float sum_m = pi.m_eff + pj.m_eff, diff_m = pi.m_eff - pj.m_eff;
    float p_cm = 0.12f;
    if (s > sum_m * sum_m) {
        p_cm = sqrtf((s - sum_m * sum_m) * (s - diff_m * diff_m)) / (2.0f * sqrtf(s));
    }
    const Vec3f d_u = from_vec3(rng_isotropic_unit(rng));
    dir_cm_out = d_u;
    const Vec3f beta = P_tot * (1.0f / E_tot);
    const float b2 = beta.norm2();
    const float gam = 1.0f / sqrtf(fmaxf(1e-7f, 1.0f - b2));
    const Vec3f p3_cm = d_u * p_cm;
    const float E3_cm = sqrtf(p_cm * p_cm + pi.m_eff * pi.m_eff);
    const float bp3 = beta.dot(p3_cm);
    Pi_out = p3_cm + beta * (((gam - 1.0f) * bp3 / (b2 > 1e-10f ? b2 : 1.0f)) + gam * E3_cm);
    Pj_out = P_tot - Pi_out;
}

PIQMD_HD void commit_kallen_breakup_f64(
    const BatchView& st, int32_t b, int32_t gi, int32_t slot2, int32_t gk_chosen,
    Species s1, Species s2, double A0, uint64_t& rng, bool keep_sp1, bool keep_sp2)
{
    const int32_t g2 = st.idx(b, slot2);
    const Vec3 sp_orig = st.spin[gi];
    const double mC = st.m_eff[gi];
    const double m_rat = mC / bare_mass_fm_inv(st.species[gi]);
    const double m1 = bare_mass_fm_inv(s1) * m_rat;
    const double m2 = bare_mass_fm_inv(s2) * m_rat;
    const double EC = std::sqrt(st.P[gi].norm2() + mC * mC);

    if (gk_chosen >= 0 && std::fabs(st.wt(gk_chosen) - st.wt(gi)) <= 1e-9) {
        const double mk = st.m_eff[gk_chosen];
        const Vec3 Pk = st.P[gk_chosen];
        const double Ek = std::sqrt(Pk.norm2() + mk * mk);
        const double E_tot = EC + Ek;
        const Vec3 P_tot = st.P[gi] + Pk;
        const double s_ck = E_tot * E_tot - P_tot.norm2();
        const double sqs = std::sqrt(std::max(1e-9, s_ck));
        const double eps_ex = std::max(0.0, sqs - (m1 + m2 + mk));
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
        const Vec3 beta12 = P12 * (1.0 / std::max(1e-9, E12));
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
    if (keep_sp1) st.spin[gi] = sp_orig;
    if (keep_sp2) st.spin[g2] = sp_orig;
}

PIQMD_HD void commit_elastic_boost_f64(
    const BatchView& st, int32_t gi, int32_t gj, const Vec3f& dir_cm_f)
{
    const double mi = st.m_eff[gi], mj = st.m_eff[gj];
    const double Ei = std::sqrt(st.P[gi].norm2() + mi * mi);
    const double Ej = std::sqrt(st.P[gj].norm2() + mj * mj);
    const Vec3 P_tot = st.P[gi] + st.P[gj];
    const double E_tot = Ei + Ej;
    const double s = E_tot * E_tot - P_tot.norm2();
    if (s <= 1e-8) return;
    const double sum_m = mi + mj, diff_m = mi - mj;
    double p_cm = 0.12;
    if (s > sum_m * sum_m) {
        p_cm = std::sqrt((s - sum_m * sum_m) * (s - diff_m * diff_m)) / (2.0 * std::sqrt(s));
    }
    Vec3 d = to_vec3(dir_cm_f);
    const double dn = d.norm();
    d = (dn > 1e-12) ? (d * (1.0 / dn)) : Vec3{0.0, 0.0, 1.0};
    const Vec3 beta = P_tot * (1.0 / E_tot);
    const double b2 = beta.norm2();
    const double gam = 1.0 / std::sqrt(b2 < 1.0 - 1e-9 ? (1.0 - b2) : 1e-9);
    const Vec3 p3_cm = d * p_cm;
    const double E3_cm = std::sqrt(p_cm * p_cm + mi * mi);
    st.P[gi] = p3_cm + beta * (((gam - 1.0) * beta.dot(p3_cm) / (b2 > 1e-12 ? b2 : 1.0)) + gam * E3_cm);
    st.P[gj] = P_tot - st.P[gi];
}

#if defined(__CUDACC__)
constexpr int RXN_THREADS = 64;
constexpr int MAX_RXN_PROPS = 384;

__global__ void batched_reactions_kernel_mixed(
    BatchView st, ModelParams params, RxnSlotF32* d_all_slots)
{
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= st.batch_size) return;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    RxnSlotF32* slots = d_all_slots + static_cast<size_t>(b) * static_cast<size_t>(st.max_particles);

    __shared__ int32_t sh_n1b, sh_n_cur, sh_n_props;
    __shared__ int16_t sh_1b[512];
    __shared__ float   sh_fp[RXN_THREADS], sh_fn[RXN_THREADS], sh_rk[RXN_THREADS];
    __shared__ int32_t sh_gk[RXN_THREADS];
    __shared__ float   sh_dB_star, sh_pauli_fac;
    __shared__ Species sh_s_cur;
    __shared__ uint64_t sh_base_rng;
    __shared__ uint8_t sh_used[2048];
    __shared__ RxnProposal sh_props[MAX_RXN_PROPS];

    if (tid == 0) {
        sh_n1b = 0;
        sh_n_cur = st.num_slots[b];
    }
    __syncthreads();

    const int32_t n0 = sh_n_cur;
    for (int32_t k = tid; k < n0; k += RXN_THREADS) {
        const RxnSlotF32 sl = load_rxn_slot_f32(st, st.idx(b, k));
        slots[k] = sl;
        if (is_delta(sl.s) || is_nstar(sl.s) || (static_cast<int>(sl.s) >= static_cast<int>(Species::Deuteron))) {
            const int32_t pos = atomicAdd(&sh_n1b, 1);
            if (pos < 512) sh_1b[pos] = static_cast<int16_t>(k);
        }
    }
    __syncthreads();

    const double dt_d = params.dt_fm;
    const float  dt_f = static_cast<float>(dt_d);
    const double A0_d = 1.0 / (4.0 * params.sigma0_fm * params.sigma0_fm);
    const float  A0_f = static_cast<float>(A0_d);
    const float  mu_sig_f = static_cast<float>(params.mu_sigma_fm2);
    const float  q_sig_f  = mu_sig_f / (1.0f + 0.5f * mu_sig_f / A0_f);

    const int32_t n1b = (sh_n1b < 512) ? sh_n1b : 512;
    for (int32_t idx = 0; idx < n1b; ++idx) {
        const int32_t i = sh_1b[idx];
        const int32_t gi = st.idx(b, i);
        if (tid == 0) { sh_s_cur = st.species[gi]; sh_n_cur = st.num_slots[b]; }
        __syncthreads();
        const Species si = sh_s_cur;
        const int32_t nc = sh_n_cur;

        if (params.enable_inelastic && (is_delta(si) || is_nstar(si))) {
            if (tid == 0) {
                uint64_t& rng = st.rng_state[b];
                const double gamma_mev = is_nstar(si) ? 190.0 : 118.0;
                const double Gamma_res = gamma_mev / HBARC_MEV_FM;
                const double m_i = st.m_eff[gi];
                const double E_i = std::sqrt(st.P[gi].norm2() + m_i * m_i);
                if (rng_uniform(rng) < (1.0 - std::exp(-Gamma_res * (m_i / E_i) * dt_d))) {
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
                        decay_baryon_resonance_kallen(st, gi, gpi, sB, sPi, A0_d, rng, false, gamma_mev);
                        slots[i] = load_rxn_slot_f32(st, gi);
                        slots[slot_pi] = load_rxn_slot_f32(st, gpi);
                    }
                } else if (params.dynamic_widths) {
                    const SymMat3 Sig_i = st.Ar[gi].inv() * 0.25;
                    const SymMat3 C_mom_i = st.Ar[gi] + sym_sandwich(st.Ai[gi], Sig_i) * 4.0;
                    st.P[gi] += C_mom_i.mul_vec(st.P[gi]) * ((Gamma_res * m_i / (E_i * E_i * E_i)) * dt_d);
                    slots[i] = load_rxn_slot_f32(st, gi);
                }
            }
            __syncthreads();
        } else if (params.enable_deuteron && params.enable_light_clusters &&
                   (si == Species::Helium4Star || si == Species::Helium5 || si == Species::Lithium5))
        {
            if (tid == 0) {
                uint64_t& rng = st.rng_state[b];
                const double gamma_mev = (si == Species::Helium4Star) ? 0.84 : ((si == Species::Helium5) ? 0.65 : 1.23);
                const double m_i = st.m_eff[gi];
                const double E_i = std::sqrt(st.P[gi].norm2() + m_i * m_i);
                const double sigE_i = (st.ZEr && st.ZEi) ? particle_sigma_E_mev(st.ZEr[gi], st.ZEi[gi]) : 0.0;
                const double rate_dec = ((gamma_mev + 0.5 * sigE_i) / HBARC_MEV_FM) * (m_i / E_i);
                if (rng_uniform(rng) < (1.0 - std::exp(-rate_dec * dt_d))) {
                    const int32_t slot2 = find_free_slot(st, b);
                    if (slot2 >= 0) {
                        if (si == Species::Helium4Star) {
                            if (rng_uniform(rng) < 0.65) split_cluster_two_body(st, b, gi, slot2, Species::Triton, Species::Proton, 42.3 / HBARC_MEV_FM, A0_d, rng);
                            else                         split_cluster_two_body(st, b, gi, slot2, Species::Helium3, Species::Neutron, 25.4 / HBARC_MEV_FM, A0_d, rng);
                        } else if (si == Species::Helium5) {
                            split_cluster_two_body(st, b, gi, slot2, Species::Helium4, Species::Neutron, 34.6 / HBARC_MEV_FM, A0_d, rng);
                        } else {
                            split_cluster_two_body(st, b, gi, slot2, Species::Helium4, Species::Proton, 54.3 / HBARC_MEV_FM, A0_d, rng);
                        }
                        slots[i] = load_rxn_slot_f32(st, gi);
                        slots[slot2] = load_rxn_slot_f32(st, st.idx(b, slot2));
                    }
                }
            }
            __syncthreads();
        }

        else if (params.enable_deuteron &&
                 (si == Species::Deuteron ||
                  (params.enable_light_clusters &&
                   (si == Species::Triton || si == Species::Helium3 || si == Species::Helium4))))
        {
            const RxnSlotF32 ci = slots[i];
            const float BC = static_cast<float>(ci.B);
            const Vec3f p_nuc = ci.P * (1.0f / BC);
            const float A_cn = (si == Species::Deuteron) ? 0.130f : ((si == Species::Helium4) ? 0.310f : 0.210f);
            const float A_sum = A_cn + A0_f;
            const float rat_p = (4.0f * A_cn * A0_f) / (A_sum * A_sum);
            const float pref_p = rat_p * sqrtf(rat_p);
            const float r_coef = (2.0f * A_cn * A0_f) / A_sum;
            const float max_r2 = 24.0f / r_coef;
            const float p_coef = 0.5f / A_sum;

            float loc_fp = 0.0f, loc_fn = 0.0f;
            for (int32_t k = tid; k < nc; k += RXN_THREADS) {
                if (k == i) continue;
                const Species sk = slots[k].s;
                if (sk != Species::Proton && sk != Species::Neutron) continue;
                const float r2 = (ci.X - slots[k].X).norm2();
                if (r2 >= max_r2) continue;
                const float eta = 0.5f * (1.0f + ci.spin.dot(slots[k].spin));
                if (eta <= 1e-6f) continue;
                const float arg = r_coef * r2 + p_coef * (p_nuc - slots[k].P).norm2();
                if (arg < 24.0f) {
                    const float v = eta * pref_p * expf(-arg);
                    if (sk == Species::Proton) loc_fp += v; else loc_fn += v;
                }
            }
            sh_fp[tid] = loc_fp; sh_fn[tid] = loc_fn;
            __syncthreads();

            if (tid == 0) {
                float fp = 0.0f, fn = 0.0f;
                for (int t = 0; t < RXN_THREADS; ++t) { fp += sh_fp[t]; fn += sh_fn[t]; }
                if (fp > 1.0f) fp = 1.0f;
                if (fn > 1.0f) fn = 1.0f;
                const double dB0  = (si == Species::Deuteron) ? 2.22457 : ((si == Species::Helium4) ? 19.814 : ((si == Species::Triton) ? 6.257 : 5.493));
                const double Aint = (si == Species::Deuteron) ? 0.065   : ((si == Species::Helium4) ? 0.155  : 0.105);
                const double mu0  = ((si == Species::Deuteron) ? 0.5 : ((si == Species::Helium4) ? 0.75 : (2.0 / 3.0))) * 938.918;
                const double m_rat_d = st.m_eff[gi] / bare_mass_fm_inv(si);
                sh_dB_star = static_cast<float>(in_medium_binding_mev(dB0, Aint, mu0, m_rat_d, static_cast<double>(fp + fn), params.alpha_pauli));
                sh_pauli_fac = (1.0f - fp) * (1.0f - fn);
            }
            __syncthreads();

            const Species s1 = (si == Species::Deuteron) ? Species::Proton
                             : ((si == Species::Triton || si == Species::Helium3) ? Species::Deuteron : Species::Triton);
            const Species s2 = (si == Species::Deuteron) ? Species::Neutron
                             : ((si == Species::Triton) ? Species::Neutron : Species::Proton);

            if (sh_dB_star <= 0.0f) {
                if (tid == 0) {
                    uint64_t& rng = st.rng_state[b];
                    const double rate_ub = std::min(0.80, (-static_cast<double>(sh_dB_star)) / HBARC_MEV_FM);
                    if (rate_ub > 0.0 && rng_uniform(rng) < (1.0 - std::exp(-rate_ub * dt_d))) {
                        const int32_t slot2 = find_free_slot(st, b);
                        if (slot2 >= 0) {
                            Species a1 = s1, a2 = s2;
                            if (si == Species::Helium4 && rng_uniform(rng) >= 0.5) { a1 = Species::Helium3; a2 = Species::Neutron; }
                            const Vec3 sp_d = st.spin[gi];
                            const double q_zp = std::sqrt(std::max(0.0, -static_cast<double>(sh_dB_star)) / HBARC_MEV_FM * bare_mass_fm_inv(Species::Proton));
                            split_cluster_two_body(st, b, gi, slot2, a1, a2, q_zp, A0_d, rng);
                            if (si == Species::Deuteron) st.spin[gi] = st.spin[st.idx(b, slot2)] = sp_d;
                            slots[i] = load_rxn_slot_f32(st, gi);
                            slots[slot2] = load_rxn_slot_f32(st, st.idx(b, slot2));
                        }
                    }
                }
                __syncthreads();
            } else if (sh_pauli_fac > 1e-6f) {
                const float B1 = static_cast<float>(baryon_number(s1)), B2 = static_cast<float>(baryon_number(s2));
                const float Aint_f = (si == Species::Deuteron) ? 0.065f : ((si == Species::Helium4) ? 0.155f : 0.105f);
                const float m_rat_f = ci.m_eff / ci.m0;
                const float m1_f = static_cast<float>(bare_mass_fm_inv(s1)) * m_rat_f;
                const float m2_f = static_cast<float>(bare_mass_fm_inv(s2)) * m_rat_f;
                const float a1 = 1.0f + ((B2 / BC) * (B2 / BC)) * q_sig_f / Aint_f;
                const float a2 = 1.0f + ((B1 / BC) * (B1 / BC)) * q_sig_f / Aint_f;
                const float f_inel = 0.5f * ((1.0f - 1.0f / (a1 * sqrtf(a1))) + (1.0f - 1.0f / (a2 * sqrtf(a2))));
                const float mu12_mev = ((B1 * B2) / BC) * 938.918f * m_rat_f;
                const float two_T_pkt = (2.0f * (((B1 * B2) / BC) * A0_f + Aint_f) * 38937.938f) / fmaxf(100.0f, mu12_mev);
                const float m_rat2 = m_rat_f * m_rat_f;

                float my_sum = 0.0f;
                int32_t my_k = -1;
                uint64_t trng = splitmix_pair_rng(st.rng_state[b], idx * 97 + tid);
                for (int32_t k = tid; k < nc; k += RXN_THREADS) {
                    if (k == i) continue;
                    const RxnSlotF32& pk = slots[k];
                    if (pk.s == Species::Inactive || (pk.X - ci.X).norm2() > 20.25f) continue;
                    const float E_sum = ci.E_eff + pk.E_eff;
                    const float s_ck = E_sum * E_sum - (ci.P + pk.P).norm2();
                    const float m_th = m1_f + m2_f + pk.m_eff;
                    const float sum_in = ci.m_eff + pk.m_eff, diff_in = ci.m_eff - pk.m_eff;
                    if (s_ck <= m_th * m_th + 1e-6f || s_ck <= sum_in * sum_in + 1e-6f) continue;
                    const float G_ck = packet_overlap_f32(ci.X - pk.X, ci.Sig_reg + pk.Sig_reg);
                    if (G_ck <= 1e-11f) continue;
                    const float sqs = sqrtf(s_ck);
                    const float eps_ex = (sqs - m_th) * 197.32698f;
                    const float p_in2 = ((s_ck - sum_in * sum_in) * (s_ck - diff_in * diff_in)) / (4.0f * s_ck);
                    const float p_in = sqrtf(p_in2);
                    const float mu_in = (sqrtf(p_in2 + ci.m_eff * ci.m_eff) * sqrtf(p_in2 + pk.m_eff * pk.m_eff)) / sqs;
                    const float v_rel = fminf(0.95f, p_in / fmaxf(1e-5f, mu_in));
                    const float T_lab = fmaxf(0.015f, 0.46945f * v_rel * v_rel);
                    const float sig_fm2 = (pk.B > 0) ? (0.1f * fminf(135.0f, 26.5f + 3.5f / (0.042f + T_lab)) * m_rat2) : m_rat2;
                    const float rt = eps_ex / (eps_ex + two_T_pkt + 3.0f * fmaxf(0.0f, sh_dB_star));
                    const float p_th = rt * sqrtf(rt);
                    const float ph3 = fminf(2.15f, 1.0f + 0.34f * fmaxf(0.0f, eps_ex - 42.0f) / fmaxf(20.0f, two_T_pkt));
                    const float rk = pk.wt * sh_pauli_fac * f_inel * ph3 * p_th * ci.cbrt_B2 * pk.cbrt_B2 * v_rel * sig_fm2 * G_ck;
                    if (rk > 0.0f) {
                        my_sum += rk;
                        if (static_cast<float>(rng_uniform(trng)) * my_sum < rk) my_k = k;
                    }
                }
                sh_rk[tid] = my_sum; sh_gk[tid] = my_k;
                __syncthreads();

                if (tid == 0) {
                    uint64_t& rng = st.rng_state[b];
                    double tot_r = 0.0;
                    int32_t k_win = -1;
                    for (int t = 0; t < RXN_THREADS; ++t) {
                        if (sh_rk[t] > 0.0f && sh_gk[t] >= 0) {
                            tot_r += static_cast<double>(sh_rk[t]);
                            if (rng_uniform(rng) * tot_r < static_cast<double>(sh_rk[t])) k_win = sh_gk[t];
                        }
                    }
                    if (tot_r > 0.0 && k_win >= 0 && rng_uniform(rng) < (1.0 - std::exp(-tot_r * dt_d))) {
                        const int32_t slot2 = find_free_slot(st, b);
                        if (slot2 >= 0) {
                            Species a1 = s1, a2 = s2;
                            if (si == Species::Helium4 && rng_uniform(rng) >= 0.5) { a1 = Species::Helium3; a2 = Species::Neutron; }
                            const bool keep12 = (si == Species::Deuteron);
                            const int32_t gk_win = st.idx(b, k_win);
                            commit_kallen_breakup_f64(st, b, gi, slot2, gk_win, a1, a2, A0_d, rng, keep12, keep12);
                            slots[i] = load_rxn_slot_f32(st, gi);
                            slots[slot2] = load_rxn_slot_f32(st, st.idx(b, slot2));
                            slots[k_win] = load_rxn_slot_f32(st, gk_win);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Step 2: Parallel 64-thread FP32 scan over all M = n*(n-1)/2 pairs
    if (tid == 0) {
        sh_n_cur = (st.num_slots[b] < 2048) ? st.num_slots[b] : 2048;
        sh_n_props = 0;
        (void)rng_uniform(st.rng_state[b]);
        sh_base_rng = splitmix_pair_rng(st.rng_state[b], b * 7919 + 17);
    }
    for (int32_t u = tid; u < 2048; u += RXN_THREADS) sh_used[u] = 0;
    __syncthreads();

    const int32_t n_pairs = sh_n_cur;
    const float om_rec_f = static_cast<float>(effective_recoil_bandwidth_mev(params));
    const float alpha_p_f = static_cast<float>(params.alpha_pauli);

    auto emit_prop = [&](int32_t p_id, int32_t i, int32_t j, int32_t k_rec, RxnAction act,
                         Species s_out, const Vec3f& sp_out, const Vec3f& dir_cm) {
        const int32_t pos = atomicAdd(&sh_n_props, 1);
        if (pos < MAX_RXN_PROPS) {
            sh_props[pos] = {p_id, static_cast<int16_t>(i), static_cast<int16_t>(j),
                             static_cast<int16_t>(k_rec), act, s_out, sp_out, dir_cm};
        }
    };

    constexpr int CHUNK_I = 16;
    for (int32_t i_base = 0; i_base < n_pairs; i_base += CHUNK_I) {
        if (tid == 0) sh_n_props = 0;
        __syncthreads();

        const int32_t rows = ((i_base + CHUNK_I) < n_pairs) ? CHUNK_I : (n_pairs - i_base);
        const int32_t chunk_tot = rows * n_pairs;
        for (int32_t loc = tid; loc < chunk_tot; loc += RXN_THREADS) {
            const int32_t i = i_base + (loc / n_pairs);
            const int32_t j = loc % n_pairs;
            if (j <= i || sh_used[i] || sh_used[j]) continue;
            const int32_t p_id = i * n_pairs + j;
            const RxnSlotF32& pi = slots[i];
            const RxnSlotF32& pj = slots[j];
        const Species si = pi.s, sj = pj.s;
        if (si == Species::Inactive || sj == Species::Inactive) continue;
        const Vec3f R = pi.X - pj.X;
        const float R2 = R.norm2();
        if (R2 > 14.0f || fabsf(pi.wt - pj.wt) > 1e-6f) continue;

        uint64_t prng = splitmix_pair_rng(sh_base_rng, p_id);
        bool fired = false;

        // (a) p + n + k -> d + k'
        if (params.enable_deuteron &&
            ((si == Species::Proton && sj == Species::Neutron) || (si == Species::Neutron && sj == Species::Proton)))
        {
            const float W_spn = fminf(1.0f, fmaxf(0.0f, 0.25f * (3.0f + pi.spin.dot(pj.spin))));
            const Vec3f q_12 = (pi.P - pj.P) * 0.5f;
            const float W_sp = wigner_overlap_f32(R, q_12, 0.065f, pi, pj);
            if (W_spn * W_sp > 1e-11f) {
                const float m_rat = 0.5f * (pi.m_eff + pj.m_eff) / pi.m0;
                const Vec3f X_cm = (pi.X + pj.X) * 0.5f, p_nuc = (pi.P + pj.P) * 0.5f;
                Vec3f s_sum = (pi.spin + pj.spin) * 0.5f;
                const float sn2 = s_sum.norm2();
                if (sn2 > 1.0f) s_sum = s_sum * (1.0f / sqrtf(sn2));
                float fp = 0.0f, fn = 0.0f;
                pauli_cluster_occ_both_f32(slots, n_pairs, i, j, X_cm, p_nuc, s_sum, 0.130f, A0_f, fp, fn);
                const float r_m = (m_rat > 0.40f) ? m_rat : 0.40f;
                const float dB_st = 2.22457f - 8.0938f * ((1.0f / r_m - 1.0f) + alpha_p_f * (fp + fn));
                if (dB_st > 0.0f) {
                    int32_t k_rec = -1;
                    const float w_rate = (1.0f - fp) * (1.0f - fn)
                        * eval_3body_capture_rate_f32(slots, n_pairs, i, j, Species::Deuteron, W_spn, W_sp, 0.065f, dB_st, 0.0f, om_rec_f, prng, k_rec);
                    if (w_rate > 0.0f && static_cast<float>(rng_uniform(prng)) < (1.0f - expf(-w_rate * dt_f))) {
                        emit_prop(p_id, i, j, k_rec, RxnAction::MergeCluster, Species::Deuteron, s_sum, {});
                        fired = true;
                    }
                }
            }
        }
        if (fired) continue;

        // (a2) Light clusters: d+N -> t/3He, t+p/3He+n -> 4He/4He*, d+d -> 4He, 4He+N -> 5He/5Li
        if (params.enable_deuteron && params.enable_light_clusters && pi.B > 0 && pj.B > 0) {
            const float Bi = static_cast<float>(pi.B), Bj = static_cast<float>(pj.B), B_sum = Bi + Bj;
            const Vec3f X_cm = (pi.X * Bi + pj.X * Bj) * (1.0f / B_sum);
            const Vec3f p_nuc = (pi.P + pj.P) * (1.0f / B_sum);
            const float m_rat = fmaxf(0.40f, (pi.m_eff + pj.m_eff) / (pi.m0 + pj.m0));
            const Vec3f q_12 = (pi.P * Bj - pj.P * Bi) * (1.0f / B_sum);

            if ((si == Species::Deuteron && is_nucleon(sj)) || (is_nucleon(si) && sj == Species::Deuteron)) {
                const float W_spn = fmaxf(0.0f, (1.0f - pi.spin.dot(pj.spin)) * 0.33333334f);
                const float W_sp = wigner_overlap_f32(R, q_12, 0.105f, pi, pj);
                if (W_spn * W_sp > 1e-11f) {
                    const RxnSlotF32& pN = is_nucleon(si) ? pi : pj;
                    const Species sOut = (pN.s == Species::Neutron) ? Species::Triton : Species::Helium3;
                    float fp = 0.0f, fn = 0.0f;
                    pauli_cluster_occ_both_f32(slots, n_pairs, i, j, X_cm, p_nuc, pN.spin, 0.210f, A0_f, fp, fn);
                    const float dB0 = (sOut == Species::Triton) ? 6.257f : 6.243f;
                    const float dB_st = dB0 - 9.8058f * ((1.0f / m_rat - 1.0f) + alpha_p_f * (fp + fn));
                    if (dB_st > 0.0f) {
                        int32_t k_rec = -1;
                        const float p3 = (1.0f - fp) * (1.0f - fn)
                            * eval_3body_capture_rate_f32(slots, n_pairs, i, j, sOut, W_spn, W_sp, 0.105f, dB_st, 0.0f, om_rec_f, prng, k_rec);
                        if (p3 > 0.0f && static_cast<float>(rng_uniform(prng)) < (1.0f - expf(-p3 * dt_f))) {
                            emit_prop(p_id, i, j, k_rec, RxnAction::MergeCluster, sOut, pN.spin * (-1.0f), {});
                            continue;
                        }
                    }
                }
            } else if ((si == Species::Triton && sj == Species::Proton) || (si == Species::Proton && sj == Species::Triton) ||
                       (si == Species::Helium3 && sj == Species::Neutron) || (si == Species::Neutron && sj == Species::Helium3)) {
                const float W_sp_gs = wigner_overlap_f32(R, q_12, 0.155f, pi, pj);
                const float W_sp_ex = wigner_overlap_f32(R, q_12, 0.085f, pi, pj);
                if (W_sp_gs + W_sp_ex > 1e-11f) {
                    const RxnSlotF32& pN = is_nucleon(si) ? pi : pj;
                    float fp = 0.0f, fn = 0.0f;
                    pauli_cluster_occ_both_f32(slots, n_pairs, i, j, X_cm, p_nuc, pN.spin, 0.310f, A0_f, fp, fn);
                    const float dB0 = (pN.s == Species::Proton) ? 19.814f : 20.578f;
                    const float dB_st = dB0 - 12.870f * ((1.0f / m_rat - 1.0f) + alpha_p_f * (fp + fn));
                    float p_gs = 0.0f;
                    int32_t k_gs = -1, k_ex = -1;
                    if (dB_st > 0.0f) {
                        const float W_s0 = fmaxf(0.0f, 0.25f * (1.0f - pi.spin.dot(pj.spin)));
                        p_gs = (1.0f - fp) * (1.0f - fn)
                             * eval_3body_capture_rate_f32(slots, n_pairs, i, j, Species::Helium4, W_s0, W_sp_gs, 0.155f, dB_st, 0.0f, om_rec_f, prng, k_gs);
                    }
                    const float e_res = (pN.s == Species::Proton) ? -1.196f : -0.432f;
                    const float p_ex = (1.0f - fp) * (1.0f - fn)
                                     * eval_3body_capture_rate_f32(slots, n_pairs, i, j, Species::Helium4Star, 0.25f, W_sp_ex, 0.085f, e_res, 0.84f, om_rec_f, prng, k_ex);
                    const float w_tot = (p_gs + p_ex) * dt_f;
                    if (w_tot > 1e-11f) {
                        const float p_any = 1.0f - expf(-w_tot);
                        const float u_r = static_cast<float>(rng_uniform(prng));
                        if (u_r < p_any) {
                            const bool take_gs = (u_r < p_any * (p_gs * dt_f / w_tot));
                            emit_prop(p_id, i, j, take_gs ? k_gs : k_ex, RxnAction::MergeCluster,
                                      take_gs ? Species::Helium4 : Species::Helium4Star, {}, {});
                            continue;
                        }
                    }
                }
            } else if (si == Species::Deuteron && sj == Species::Deuteron) {
                const float W_s0 = fmaxf(0.0f, 0.22222222f * (1.0f - pi.spin.dot(pj.spin)));
                const float W_sp = wigner_overlap_f32(R, q_12, 0.145f, pi, pj);
                if (W_s0 * W_sp > 1e-11f) {
                    float fp = 0.0f, fn = 0.0f;
                    pauli_cluster_occ_both_f32(slots, n_pairs, i, j, X_cm, p_nuc, pi.spin, 0.310f, A0_f, fp, fn);
                    const float dB_st = 23.847f - 9.0297f * ((1.0f / m_rat - 1.0f) + alpha_p_f * (fp + fn));
                    if (dB_st > 0.0f) {
                        int32_t k_rec = -1;
                        const float p_dd = (1.0f - fp) * (1.0f - fn)
                            * eval_3body_capture_rate_f32(slots, n_pairs, i, j, Species::Helium4, W_s0, W_sp, 0.145f, dB_st, 0.0f, om_rec_f, prng, k_rec);
                        if (p_dd > 0.0f && static_cast<float>(rng_uniform(prng)) < (1.0f - expf(-p_dd * dt_f))) {
                            emit_prop(p_id, i, j, k_rec, RxnAction::MergeCluster, Species::Helium4, {}, {});
                            continue;
                        }
                    }
                }
            } else if ((si == Species::Helium4 && is_nucleon(sj)) || (is_nucleon(si) && sj == Species::Helium4)) {
                const float W_sp = wigner_overlap_f32(R, q_12, 0.085f, pi, pj);
                if (W_sp > 1e-11f) {
                    const RxnSlotF32& pN = is_nucleon(si) ? pi : pj;
                    const Species sOut = (pN.s == Species::Neutron) ? Species::Helium5 : Species::Lithium5;
                    float fp = 0.0f, fn = 0.0f;
                    pauli_cluster_occ_both_f32(slots, n_pairs, i, j, X_cm, p_nuc, pN.spin, 0.250f, A0_f, fp, fn);
                    int32_t k_rec = -1;
                    const float p5 = (1.0f - fp) * (1.0f - fn)
                        * eval_3body_capture_rate_f32(slots, n_pairs, i, j, sOut, 0.667f, W_sp, 0.085f,
                            (sOut == Species::Helium5) ? -0.798f : -1.965f, (sOut == Species::Helium5) ? 0.65f : 1.23f, om_rec_f, prng, k_rec);
                    if (p5 > 0.0f && static_cast<float>(rng_uniform(prng)) < (1.0f - expf(-p5 * dt_f))) {
                        emit_prop(p_id, i, j, k_rec, RxnAction::MergeCluster, sOut, pN.spin, {});
                        continue;
                    }
                }
            }
        }

        // (b,c) NN <-> NDelta / DeltaDelta / NN*, Elastic NN -> NN, and N + pi -> Delta / N*
        if (params.enable_inelastic && is_nucleon(si) && is_nucleon(sj)) {
            const float f_iso_fwd = (si == sj) ? 1.3333334f : 0.6666667f;
            const float w_nd = f_iso_fwd * nn_ndelta_rate_f32(R, pi, pj, true);
            const float w_dd = nn_double_delta_rate_f32(R, pi, pj, true);
            const float w_ns = nn_nstar_rate_f32(R, pi, pj, true);
            const float w_tot = w_nd + w_dd + w_ns;
            const float P_jump = 1.0f - expf(-w_tot * dt_f);
            if (P_jump > 1e-8f && static_cast<float>(rng_uniform(prng)) < P_jump) {
                const float u_ch = static_cast<float>(rng_uniform(prng)) * w_tot;
                const RxnAction act = (u_ch < w_nd) ? RxnAction::NNtoNDelta
                    : ((u_ch < w_nd + w_dd) ? RxnAction::NNtoDeltaDelta : RxnAction::NNtoNNStar);
                emit_prop(p_id, i, j, -1, act, Species::Inactive, {}, {});
                continue;
            }
        }
        if (params.enable_elastic_nn && is_nucleon(si) && is_nucleon(sj)) {
            const Vec3f v_rel = pi.P * (1.0f / pi.E_eff) - pj.P * (1.0f / pj.E_eff);
            const float vr2 = v_rel.norm2();
            const float rv  = R.dot(v_rel);
            if (vr2 > 0.0064f && rv <= 0.0f && rv >= -vr2 * dt_f) {
                const float b2_pair = R2 - (rv * rv) / vr2;
                const float E_sum = pi.E_eff + pj.E_eff;
                const float s_pair = E_sum * E_sum - (pi.P + pj.P).norm2();
                const float T_lab = fmaxf(0.015f, (s_pair * 0.0389379f - 3.526f) * 0.532538f);
                const float sig_mb = (si == sj) ? (22.0f + 1.8f / (0.045f + T_lab)) : (31.0f + 5.2f / (0.040f + T_lab));
                const float sig_fm2 = 0.1f * fminf(sig_mb, 135.0f);
                const float sig_p2 = fminf(1.80f, ((pi.Sig_raw.trace() + pj.Sig_raw.trace()) * 0.33333334f) + 0.18f);
                if (b2_pair >= 0.0f && b2_pair < 9.0f * sig_p2) {
                    const float opacity = (sig_fm2 / (6.2831853f * sig_p2)) * expf(-b2_pair / (2.0f * sig_p2));
                    if (static_cast<float>(rng_uniform(prng)) < (1.0f - expf(-opacity))) {
                        Vec3f Pi_c{}, Pj_c{}, dir_cm{};
                        sample_elastic_cand_f32(pi, pj, prng, Pi_c, Pj_c, dir_cm);
                        const float fi = pauli_phase_space_occ_f32(slots, n_pairs, i, j, si, pi.X, Pi_c, pi.spin, A0_f);
                        const float fj = pauli_phase_space_occ_f32(slots, n_pairs, i, j, sj, pj.X, Pj_c, pj.spin, A0_f);
                        if (static_cast<float>(rng_uniform(prng)) < (1.0f - fi) * (1.0f - fj)) {
                            emit_prop(p_id, i, j, -1, RxnAction::ElasticNN, Species::Inactive, {}, dir_cm);
                            continue;
                        }
                    }
                }
            }
        } else if (params.enable_inelastic &&
                   (((is_nucleon(si) && is_delta(sj)) || (is_delta(si) && is_nucleon(sj))) ||
                    (is_delta(si) && is_delta(sj)) ||
                    ((is_nucleon(si) && is_nstar(sj)) || (is_nstar(si) && is_nucleon(sj)))))
        {
            const int Qtot = static_cast<int>(pi.Q) + static_cast<int>(pj.Q);
            if (Qtot >= 0 && Qtot <= 2) {
                float w_abs = 0.0f;
                if (is_delta(si) && is_delta(sj)) {
                    w_abs = nn_double_delta_rate_f32(R, pi, pj, false);
                } else if (is_nstar(si) || is_nstar(sj)) {
                    w_abs = nn_nstar_rate_f32(R, pi, pj, false);
                } else {
                    const Species sDel = is_delta(si) ? si : sj;
                    const float f_iso_bwd = (Qtot == 1) ? 0.6666667f
                        : ((sDel == Species::DeltaPP || sDel == Species::DeltaM) ? 1.0f : 0.33333334f);
                    w_abs = f_iso_bwd * nn_ndelta_rate_f32(R, pi, pj, false);
                }
                if (w_abs > 0.0f && static_cast<float>(rng_uniform(prng)) < (1.0f - expf(-w_abs * dt_f))) {
                    emit_prop(p_id, i, j, -1, RxnAction::BStarBtoNN, Species::Inactive, {}, {});
                    continue;
                }
            }
        } else if (params.enable_inelastic && ((is_nucleon(si) && is_pion(sj)) || (is_pion(si) && is_nucleon(sj)))) {
            const RxnSlotF32& pN = is_nucleon(si) ? pi : pj;
            const float dm_s_mev = fmaxf(0.0f, pN.m0 - pN.m_eff) * 197.32698f;
            const float E_sum = pi.E_eff + pj.E_eff;
            const float s_inv = E_sum * E_sum - (pi.P + pj.P).norm2();
            const float sqs_mev = ((s_inv > 0.0f) ? sqrtf(s_inv) : 0.0f) * 197.32698f;
            const float dE_D = sqs_mev - fmaxf(492.8f, 1232.0f - dm_s_mev);
            const float bw_D = 3481.0f / (dE_D * dE_D + 3481.0f);
            const int Qtot = static_cast<int>(pi.Q) + static_cast<int>(pj.Q);
            const Species sPi_in = is_pion(si) ? si : sj;
            const float f_iso_D = (Qtot == 2 || Qtot == -1) ? 1.5f : ((sPi_in == Species::Pion0) ? 1.0f : 0.5f);
            const float exp_r = expf(-0.5f * A0_f * R2);
            const float w_D = f_iso_D * 0.85f * exp_r * bw_D;
            float w_NS = 0.0f;
            if (Qtot == 0 || Qtot == 1) {
                const float dE_NS = sqs_mev - fmaxf(592.0f, 1480.0f - dm_s_mev);
                const float bw_NS = 9025.0f / (dE_NS * dE_NS + 9025.0f);
                const float f_iso_NS = (sPi_in == Species::Pion0) ? 0.33333334f : 0.6666667f;
                w_NS = f_iso_NS * 0.55f * exp_r * bw_NS;
            }
            const float w_cap = w_D + w_NS;
            if (w_cap > 0.0f && static_cast<float>(rng_uniform(prng)) < (1.0f - expf(-w_cap * dt_f))) {
                const bool take_D = (static_cast<float>(rng_uniform(prng)) * w_cap < w_D);
                const Species sRes = take_D
                    ? ((Qtot == 2) ? Species::DeltaPP : ((Qtot == 1) ? Species::DeltaP : ((Qtot == 0) ? Species::Delta0 : Species::DeltaM)))
                    : ((Qtot == 1) ? Species::NStarP : Species::NStar0);
                emit_prop(p_id, i, j, -1, RxnAction::NPiToResonance, sRes, {}, {});
                continue;
            }
        }
    }
    __syncthreads();

    // Step 3: Deterministic lexicographic sort & exact FP64 commit on tid == 0
    if (tid == 0) {
        uint64_t& rng = st.rng_state[b];
        const int32_t np = (sh_n_props < MAX_RXN_PROPS) ? sh_n_props : MAX_RXN_PROPS;
        for (int32_t a = 1; a < np; ++a) {
            const RxnProposal key = sh_props[a];
            int32_t c = a - 1;
            while (c >= 0 && sh_props[c].pair_id > key.pair_id) {
                sh_props[c + 1] = sh_props[c];
                --c;
            }
            sh_props[c + 1] = key;
        }
        for (int32_t a = 0; a < np; ++a) {
            const RxnProposal& pr = sh_props[a];
            const int32_t i = pr.i, j = pr.j, kr = pr.k_rec;
            if (sh_used[i] || sh_used[j]) continue;
            const int32_t gi = st.idx(b, i), gj = st.idx(b, j);
            if (st.species[gi] == Species::Inactive || st.species[gj] == Species::Inactive) continue;
            if (kr >= 0 && ((sh_used[kr] & 1) || st.species[st.idx(b, kr)] == Species::Inactive)) continue;

            const uint8_t tag = (pr.act == RxnAction::ElasticNN) ? 2 : 3;
            sh_used[i] |= tag;
            sh_used[j] |= tag;

            if (pr.act == RxnAction::MergeCluster) {
                const int32_t gkr = (kr >= 0) ? st.idx(b, kr) : -1;
                merge_two_into_cluster(st, gi, gj, pr.s_out, to_vec3(pr.spin_out), b, gkr);
            } else if (pr.act == RxnAction::NNtoNDelta) {
                commit_two_baryon_inelastic_f64(st, gi, gj, 1, A0_d, rng);
            } else if (pr.act == RxnAction::NNtoDeltaDelta) {
                commit_two_baryon_inelastic_f64(st, gi, gj, 2, A0_d, rng);
            } else if (pr.act == RxnAction::NNtoNNStar) {
                commit_two_baryon_inelastic_f64(st, gi, gj, 3, A0_d, rng);
            } else if (pr.act == RxnAction::ElasticNN) {
                commit_elastic_boost_f64(st, gi, gj, pr.dir_cm);
                if (st.t_fo) {
                    const double rloc = (0.5 * (st.omega0[gi] + st.omega0[gj]) / 3.392) / 0.16;
                    st.t_fo[gi] = st.t_fo[gj] = st.t_sim; st.rho_fo[gi] = st.rho_fo[gj] = rloc;
                }
            } else if (pr.act == RxnAction::BStarBtoNN) {
                commit_two_baryon_inelastic_f64(st, gi, gj, 4, A0_d, rng);
            } else if (pr.act == RxnAction::NPiToResonance) {
                const int32_t gN = is_nucleon(st.species[gi]) ? gi : gj;
                const double dm_s = std::max(0.0, bare_mass_fm_inv(st.species[gN]) - st.m_eff[gN]);
                const Species sRes = (pr.s_out != Species::Inactive) ? pr.s_out : Species::DeltaP;
                const Vec3 P_tot = st.P[gi] + st.P[gj];
                st.species[gi] = sRes;
                st.X[gi] = (st.X[gi] + st.X[gj]) * 0.5;
                st.P[gi] = P_tot;
                st.m_eff[gi] = shifted_baryon_mass(sRes, dm_s);
                const double ER = std::sqrt(P_tot.norm2() + st.m_eff[gi] * st.m_eff[gi]);
                st.Ar[gi] = SymMat3::lorentz_contracted(A0_d, P_tot * (1.0 / ER), ER / st.m_eff[gi]);
                st.species[gj] = Species::Inactive;
            }
            slots[i] = load_rxn_slot_f32(st, gi);
            slots[j] = load_rxn_slot_f32(st, gj);
            if (kr >= 0 && pr.act == RxnAction::MergeCluster) {
                slots[kr] = load_rxn_slot_f32(st, st.idx(b, kr));
            }
        }
    }
        __syncthreads();
    } // end CHUNK_I loop
}
#endif // __CUDACC__

} // namespace piqmd
