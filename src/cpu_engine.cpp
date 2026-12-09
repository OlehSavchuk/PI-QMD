#include "piqmd/cpu_engine.hpp"
#include "piqmd/physics_kernels.hpp"
#include "piqmd/reactions.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <thread>

namespace piqmd {

namespace {
template <typename Fn>
void parallel_for_events(int32_t batch_size, int32_t num_threads, Fn&& fn) {
    if (num_threads <= 1 || batch_size <= 1) {
        for (int32_t b = 0; b < batch_size; ++b) fn(b);
        return;
    }
    const int32_t n_workers = std::min(batch_size, num_threads);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(n_workers));
    for (int32_t t = 0; t < n_workers; ++t) {
        workers.emplace_back([t, n_workers, batch_size, &fn]() {
            for (int32_t b = t; b < batch_size; b += n_workers) {
                fn(b);
            }
        });
    }
    for (auto& w : workers) w.join();
}
} // namespace

CpuBatchEngine::CpuBatchEngine(int32_t batch_size, int32_t max_particles, int32_t num_threads)
    : batch_size_(batch_size)
{
    if (num_threads <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        num_threads_ = (hc > 0) ? static_cast<int32_t>(hc) : 4;
    } else {
        num_threads_ = num_threads;
    }
    scratch_.allocate(batch_size, max_particles);
    const size_t total = static_cast<size_t>(batch_size) * static_cast<size_t>(max_particles);
    for (int s = 0; s < 4; ++s) {
        kX_[s].resize(total);
        kP_[s].resize(total);
        kAr_[s].resize(total);
        kAi_[s].resize(total);
        kZEr_[s].resize(total);
        kZEi_[s].resize(total);
        kspin_[s].resize(total);
    }
}

void CpuBatchEngine::evaluate_rhs(BatchView st, DerivView dv, const ModelParams& params) {
    parallel_for_events(batch_size_, num_threads_, [&](int32_t b) {
        const int32_t n = st.num_slots[b];
        std::vector<ParticleTileItem> items(static_cast<size_t>(n));
        for (int32_t i = 0; i < n; ++i) {
            items[i] = load_tile_item(st, st.idx(b, i));
        }

        // Pass 1: self-consistent Hubbard-Stratonovich scalar & vector mean fields
        for (int32_t i = 0; i < n; ++i) {
            const int32_t gi = st.idx(b, i);
            if (items[i].s == Species::Inactive) continue;
            double sig_sum = 0.0, w0_sum = 0.0;
            Vec3 wv_sum{};
            for (int32_t j = 0; j < n; ++j) {
                if (i == j || items[j].s == Species::Inactive) continue;
                accumulate_mean_field_pair(items[i], items[j], params, sig_sum, w0_sum, wv_sum);
            }
            finalize_mean_field(st, gi, params, sig_sum, w0_sum, wv_sum);
        }

        // Reload kinetic velocities with updated self-consistent m_eff & omega_vec
        for (int32_t i = 0; i < n; ++i) {
            items[i] = load_tile_item(st, st.idx(b, i));
        }

        // Pass 2: forces, velocity shifts, 3x3 curvature K, spin-orbit, Pauli & Fock
        for (int32_t i = 0; i < n; ++i) {
            const int32_t gi = st.idx(b, i);
            if (items[i].s == Species::Inactive) {
                finalize_particle_rhs(st, dv, gi, params, {}, {}, {}, {}, 0.0);
                continue;
            }
            Vec3 dv_acc{}, F_acc{}, Omega_acc{};
            SymMat3 K_acc{};
            Mat3 C_acc{};
            double leak_acc = 0.0, T_curv_acc = 0.0, D_bath_acc = 0.0;
            for (int32_t j = 0; j < n; ++j) {
                if (i == j || items[j].s == Species::Inactive) continue;
                accumulate_rhs_pair(items[i], items[j], params, dv_acc, F_acc, K_acc, Omega_acc, leak_acc, &C_acc, &T_curv_acc, &D_bath_acc);
            }
            finalize_particle_rhs(st, dv, gi, params, dv_acc, F_acc, K_acc, Omega_acc, leak_acc, &C_acc, T_curv_acc, D_bath_acc);
        }
    });
}

void CpuBatchEngine::step_rk4(HostBatchState& state, const ModelParams& params) {
    const double dt = params.dt_fm;
    const double stage_wt[4] = {0.5 * dt, 0.5 * dt, dt, 0.0};

    scratch_.species   = state.species;
    scratch_.num_slots = state.num_slots;
    scratch_.rng_state = state.rng_state;
    scratch_.m_eff     = state.m_eff;
    scratch_.omega0    = state.omega0;
    scratch_.omega_vec = state.omega_vec;
    scratch_.weight    = state.weight;

    for (int s = 0; s < 4; ++s) {
        DerivView dv{kX_[s].data(), kP_[s].data(), kAr_[s].data(), kAi_[s].data(),
                     kZEr_[s].data(), kZEi_[s].data(), kspin_[s].data()};
        if (s == 0) {
            evaluate_rhs(state.view(), dv, params);
        } else {
            evaluate_rhs(scratch_.view(), dv, params);
        }
        if (s < 3) {
            const double h = stage_wt[s];
            parallel_for_events(batch_size_, num_threads_, [&](int32_t b) {
                const int32_t n = state.num_slots[b];
                for (int32_t i = 0; i < n; ++i) {
                    const int32_t g = state.view().idx(b, i);
                    scratch_.X[g]    = state.X[g]    + kX_[s][g] * h;
                    scratch_.P[g]    = state.P[g]    + kP_[s][g] * h;
                    scratch_.Ar[g]   = state.Ar[g]   + kAr_[s][g] * h;
                    enforce_spd_width(scratch_.Ar[g]);
                    scratch_.Ai[g]   = state.Ai[g]   + kAi_[s][g] * h;
                    clamp_phase_chirp(scratch_.Ai[g]);
                    scratch_.ZEr[g]  = state.ZEr[g]  + kZEr_[s][g] * h;
                    scratch_.ZEi[g]  = state.ZEi[g]  + kZEi_[s][g] * h;
                    clamp_energy_width_z(scratch_.ZEr[g], scratch_.ZEi[g]);
                    scratch_.spin[g] = state.spin[g] + kspin_[s][g] * h;
                }
            });
        }
    }

    state.t_sim += dt;
    // Combine 4th-order Runge-Kutta stages + stochastic inelastic & 2<->1 deuteron step
    parallel_for_events(batch_size_, num_threads_, [&](int32_t b) {
        const int32_t n = state.num_slots[b];
        for (int32_t i = 0; i < n; ++i) {
            const int32_t g = state.view().idx(b, i);
            if (state.species[g] == Species::Inactive) continue;
            const double sp0 = state.spin[g].norm();
            state.X[g]    += (kX_[0][g] + kX_[1][g] * 2.0 + kX_[2][g] * 2.0 + kX_[3][g]) * (dt / 6.0);
            state.P[g]    += (kP_[0][g] + kP_[1][g] * 2.0 + kP_[2][g] * 2.0 + kP_[3][g]) * (dt / 6.0);
            state.Ar[g]   += (kAr_[0][g] + kAr_[1][g] * 2.0 + kAr_[2][g] * 2.0 + kAr_[3][g]) * (dt / 6.0);
            enforce_spd_width(state.Ar[g]);
            state.Ai[g]   += (kAi_[0][g] + kAi_[1][g] * 2.0 + kAi_[2][g] * 2.0 + kAi_[3][g]) * (dt / 6.0);
            clamp_phase_chirp(state.Ai[g]);
            state.ZEr[g]  += (kZEr_[0][g] + kZEr_[1][g] * 2.0 + kZEr_[2][g] * 2.0 + kZEr_[3][g]) * (dt / 6.0);
            state.ZEi[g]  += (kZEi_[0][g] + kZEi_[1][g] * 2.0 + kZEi_[2][g] * 2.0 + kZEi_[3][g]) * (dt / 6.0);
            clamp_energy_width_z(state.ZEr[g], state.ZEi[g]);
            state.spin[g] += (kspin_[0][g] + kspin_[1][g] * 2.0 + kspin_[2][g] * 2.0 + kspin_[3][g]) * (dt / 6.0);
            const double sp1 = state.spin[g].norm();
            if (sp0 > 1e-12 && sp1 > 1e-12) {
                state.spin[g] = state.spin[g] * (sp0 / sp1); // Preserve spin Bloch norm exactly
            }
        }
        if (params.enable_elastic_nn || params.enable_inelastic || params.enable_deuteron || params.enable_strangeness) {
            run_event_reactions(state.view(), b, params);
        }
    });
}

void CpuBatchEngine::run(HostBatchState& state, const ModelParams& params, int32_t num_steps) {
    for (int32_t step = 0; step < num_steps; ++step) {
        step_rk4(state, params);
    }
}

void init_heavy_ion_batch(
    HostBatchState& state, int32_t batch_size,
    int32_t A1, int32_t Z1, int32_t A2, int32_t Z2,
    double E_kin_lab_gev, double b_impact_fm,
    const ModelParams& params, uint64_t seed)
{
    const int32_t max_part = (A1 + A2) * 3 + 128; // Headroom for produced pions & oversampled strangeness
    state.allocate(batch_size, max_part, seed);

    const double mN_gev = 0.938918;
    const double E_lab = mN_gev + E_kin_lab_gev;
    const double s_nn = 2.0 * mN_gev * mN_gev + 2.0 * mN_gev * E_lab;
    const double E_cm = 0.5 * std::sqrt(s_nn);
    const double P_cm_gev = std::sqrt(std::max(E_cm * E_cm - mN_gev * mN_gev, 0.0));
    const double gamma_cm = E_cm / mN_gev;
    const double v_cm = P_cm_gev / E_cm;
    const double P_cm_fm = (P_cm_gev * 1000.0) / HBARC_MEV_FM;

    const double R1 = 1.12 * std::cbrt(static_cast<double>(A1));
    const double R2 = 1.12 * std::cbrt(static_cast<double>(A2));
    // Deconvolved centroid radii so convolving with nucleon Gaussians sigma0 reproduces R_rms!
    const double sig2_deconv = 2.5 * params.sigma0_fm * params.sigma0_fm;
    const double Rc1 = std::sqrt(std::max(0.36, R1 * R1 - sig2_deconv));
    const double Rc2 = std::sqrt(std::max(0.36, R2 * R2 - sig2_deconv));
    // Separate beyond 3*sigma_parallel Gaussian density tail overlap (no hard-sphere touching!)
    const double z_sep = (0.5 * (R1 + R2) + 3.0 * params.sigma0_fm) / gamma_cm + 1.0;
    const double A0 = 1.0 / (4.0 * params.sigma0_fm * params.sigma0_fm);
    const double pF_fm = 220.0 / HBARC_MEV_FM;

    BatchView vw = state.view();
    for (int32_t b = 0; b < batch_size; ++b) {
        uint64_t& rng = vw.rng_state[b];
        int32_t slot = 0;

        auto place_nucleus = [&](int32_t A, int32_t Z, double Rc_ws, double sign_z) {
            const int32_t start_slot = slot;
            Vec3 mean_pos{}, mean_mom{};
            for (int32_t k = 0; k < A; ++k) {
                const int32_t g = vw.idx(b, slot++);
                vw.species[g] = (k < Z) ? Species::Proton : Species::Neutron;
                // Deconvolved core + smooth Box-Muller Gaussian surface diffuseness (a_surf ~ 0.45 fm)
                const double r_core = Rc_ws * std::cbrt(rng_uniform(rng));
                const double u1 = std::max(1e-12, rng_uniform(rng));
                const double u2 = rng_uniform(rng);
                const double g_surf = 0.45 * std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * PI * u2);
                const Vec3 u_pos = rng_isotropic_unit(rng) * std::max(0.0, r_core + g_surf);
                const double p_loc = pF_fm * std::cbrt(rng_uniform(rng));
                const Vec3 u_mom = rng_isotropic_unit(rng) * p_loc;
                vw.X[g] = u_pos;
                vw.P[g] = u_mom;
                mean_pos += u_pos;
                mean_mom += u_mom;
            }
            mean_pos = mean_pos * (1.0 / static_cast<double>(A));
            mean_mom = mean_mom * (1.0 / static_cast<double>(A));
            for (int32_t k = A - 1; k > 0; --k) {
                const int32_t j_sw = static_cast<int32_t>(rng_uniform(rng) * static_cast<double>(k + 1)) % (k + 1);
                const Species tmp_s = vw.species[vw.idx(b, start_slot + k)];
                vw.species[vw.idx(b, start_slot + k)] = vw.species[vw.idx(b, start_slot + j_sw)];
                vw.species[vw.idx(b, start_slot + j_sw)] = tmp_s;
            }
            for (int32_t k = 0; k < A; ++k) {
                const int32_t g = vw.idx(b, start_slot + k);
                const Vec3 up = vw.X[g] - mean_pos;
                const Vec3 um = vw.P[g] - mean_mom;
                vw.X[g] = {up.x + 0.5 * sign_z * b_impact_fm, up.y, up.z / gamma_cm - sign_z * z_sep};
                vw.P[g] = {um.x, um.y, gamma_cm * um.z + sign_z * P_cm_fm};
                const Vec3 v_beam{0.0, 0.0, sign_z * v_cm};
                vw.Ar[g] = SymMat3::lorentz_contracted(A0, v_beam, gamma_cm);
                vw.Ai[g] = {};
                vw.ZEr[g] = initial_ze_real(A0);
                vw.ZEi[g] = 0.0;
                vw.spin[g] = rng_isotropic_unit(rng);
                vw.m_eff[g] = bare_mass_fm_inv(vw.species[g]);
            }
        };

        place_nucleus(A1, Z1, Rc1, +1.0);
        place_nucleus(A2, Z2, Rc2, -1.0);
        vw.num_slots[b] = slot;
    }
}

BatchObservables CpuBatchEngine::compute_observables(const HostBatchState& state) {
    BatchObservables obs{};
    if (state.batch_size <= 0) return obs;

    double n_baryons_for_width = 0.0;
    double sum_yx2 = 0.0, sum_yz2 = 0.0;
    double lam_wt_sum = 0.0, lam_pol_sum = 0.0, lam_pol_sq_sum = 0.0;
    double vort_w_sum = 0.0, vort_curl_j_sum = 0.0;
    int64_t lam_count = 0;
    for (int32_t b = 0; b < state.batch_size; ++b) {
        const int32_t n = state.num_slots[b];
        for (int32_t i = 0; i < n; ++i) {
            const size_t g = static_cast<size_t>(b) * static_cast<size_t>(state.max_particles) + static_cast<size_t>(i);
            const Species s = state.species[g];
            if (s == Species::Inactive) continue;
            const double wt = state.weight.empty() ? 1.0 : state.weight[g];
            if (wt <= 1e-12) continue;

            const int32_t B = baryon_number(s);
            obs.mean_baryon_number += wt * static_cast<double>(B);
            obs.mean_charge        += wt * static_cast<double>(electric_charge(s));
            obs.mean_strangeness   += wt * static_cast<double>(strangeness_number(s));
            obs.mean_leak_rate     += wt * state.leak_rate[g];

            if (s == Species::Proton)        { obs.mean_nucleons += wt; obs.mean_protons  += wt; }
            else if (s == Species::Neutron)  { obs.mean_nucleons += wt; obs.mean_neutrons += wt; }
            else if (is_delta(s) || is_nstar(s)) obs.mean_deltas      += wt;
            else if (s == Species::PionM)    { obs.mean_pions += wt; obs.mean_pi_minus += wt; }
            else if (s == Species::Pion0)    { obs.mean_pions += wt; obs.mean_pi_zero  += wt; }
            else if (s == Species::PionP)    { obs.mean_pions += wt; obs.mean_pi_plus  += wt; }
            else if (s == Species::Deuteron)   obs.mean_deuterons     += wt;
            else if (s == Species::Triton)     obs.mean_tritons       += wt;
            else if (s == Species::Helium3)    obs.mean_helium3       += wt;
            else if (s == Species::Helium4)    obs.mean_helium4       += wt;
            else if (s == Species::Helium4Star || s == Species::Helium5 || s == Species::Lithium5)
                obs.mean_excited_clust += wt;
            else if (s == Species::Lambda) {
                obs.mean_lambdas += wt;
                const double pj = -state.spin[g].y; // Global J_sys = -y_hat!
                lam_wt_sum     += wt;
                lam_pol_sum    += wt * pj;
                lam_pol_sq_sum += wt * pj * pj;
                ++lam_count;
            }
            else if (s == Species::KaonP)       obs.mean_kaons         += wt;
            else if (s == Species::Kaon0)     { obs.mean_kaons += wt; obs.mean_k0s += 0.5 * wt; }
            else if (s == Species::Hypertriton) obs.mean_hypertriton   += wt;
            else if (s == Species::HyperH4)     obs.mean_hyper_h4      += wt;
            else if (s == Species::HyperHe4)    obs.mean_hyper_he4     += wt;

            if (B > 0) {
                const SymMat3 Sig = state.Ar[g].inv() * 0.25;
                obs.mean_sigma_trans += wt * std::sqrt(0.5 * (Sig.xx + Sig.yy));
                obs.mean_sigma_long  += wt * std::sqrt(Sig.zz > 0.0 ? Sig.zz : 0.0);
                if (!state.ZEr.empty()) {
                    obs.mean_sigma_E_mev += wt * particle_sigma_E_mev(state.ZEr[g], state.ZEi[g]);
                }
                n_baryons_for_width  += wt;

                const double m0 = bare_mass_fm_inv(s);
                const Vec3& P = state.P[g];
                const double E = std::sqrt(P.norm2() + m0 * m0);
                const double yx = 0.5 * std::log((E + P.x) / (E - P.x));
                const double yz = 0.5 * std::log((E + P.z) / (E - P.z));
                sum_yx2 += wt * B * yx * yx;
                sum_yz2 += wt * B * yz * yz;
            }

            // Central region (R_c = 1.75 fm Gaussian probe) baryon density & RMF CM energy density T^{00}(0)
            SymMat3 Sig_c = (B > 0) ? (state.Ar[g].inv() * 0.25) : SymMat3::identity(0.7225);
            const double max_tr_c = 3.0 * 1.30 * 1.30;
            if (Sig_c.trace() > max_tr_c) Sig_c = Sig_c * (max_tr_c / Sig_c.trace());
            const SymMat3 S_probe = Sig_c + SymMat3::identity(1.75 * 1.75);
            const double det_p = S_probe.det();
            if (det_p > 1e-18) {
                const SymMat3 inv_p = S_probe.inv();
                const double qc = 0.5 * state.X[g].dot(inv_p.mul_vec(state.X[g]));
                if (qc < 45.0) {
                    const double g_cent = std::exp(-qc) / (std::pow(2.0 * PI, 1.5) * std::sqrt(det_p)); // [fm^-3]
                    const double m0_f = bare_mass_fm_inv(s);
                    const double E_free_mev = std::sqrt(state.P[g].norm2() + m0_f * m0_f) * HBARC_MEV_FM;
                    double e_tot_mev = E_free_mev;
                    if (B > 0 && state.omega0[g] > 1e-6) {
                        const double rho_i = state.omega0[g] / 3.392;
                        const double g_med = 0.36 + 0.64 * std::exp(-rho_i / 0.035);
                        const double u_scr = 2.0 * (rho_i * rho_i) / (rho_i + 0.025);
                        const double f_scr = (2.0 + u_scr) / (2.0 * (1.0 + u_scr) * (1.0 + u_scr));
                        const double gq_c = rmf_coupling_weight(s);
                        const Vec3 p_st = state.P[g] - state.omega_vec[g] * gq_c;
                        const double E_st2 = p_st.norm2() + state.m_eff[g] * state.m_eff[g];
                        const double v_st2 = (E_st2 > 1e-12) ? (p_st.norm2() / E_st2) : 0.0;
                        const double m_rat2 = (E_st2 > 1e-12) ? ((state.m_eff[g] * state.m_eff[g]) / E_st2) : 1.0;
                        e_tot_mev += 0.5 * gq_c * rho_i * g_med
                                   * (1912.0 * (1.0 - v_st2) - 4911.0 * f_scr * m_rat2);
                    }
                    obs.central_rho_n0     += wt * (static_cast<double>(B) * g_cent) / 0.16;
                    obs.central_eps_gev    += wt * (e_tot_mev * 1e-3) * g_cent;
                    obs.central_eps_ex_mev += wt * (e_tot_mev - 938.918 * static_cast<double>(B)) * g_cent;
                    if (B > 0) {
                        const double gq_v = rmf_coupling_weight(s);
                        const Vec3 p_v = state.P[g] - state.omega_vec[g] * gq_v;
                        const double E_v = std::sqrt(p_v.norm2() + state.m_eff[g] * state.m_eff[g]);
                        const Vec3 v_st = p_v * (1.0 / (E_v > 1e-9 ? E_v : 1.0));
                        const Vec3 gk_grad = inv_p.mul_vec(state.X[g]);
                        const double w_b = wt * static_cast<double>(B) * g_cent;
                        vort_w_sum      += w_b;
                        vort_curl_j_sum += w_b * (gk_grad.x * v_st.z - gk_grad.z * v_st.x);
                    }
                }
            }
        }
    }

    const double invB = 1.0 / static_cast<double>(state.batch_size);
    obs.mean_baryon_number *= invB;
    obs.mean_charge        *= invB;
    obs.mean_strangeness   *= invB;
    obs.mean_nucleons      *= invB;
    obs.mean_protons       *= invB;
    obs.mean_neutrons      *= invB;
    obs.mean_deltas        *= invB;
    obs.mean_pions         *= invB;
    obs.mean_pi_minus      *= invB;
    obs.mean_pi_zero       *= invB;
    obs.mean_pi_plus       *= invB;
    obs.mean_deuterons     *= invB;
    obs.mean_tritons       *= invB;
    obs.mean_helium3       *= invB;
    obs.mean_helium4       *= invB;
    obs.mean_excited_clust *= invB;
    obs.mean_lambdas       *= invB;
    obs.mean_kaons         *= invB;
    obs.mean_k0s           *= invB;
    obs.mean_hypertriton   *= invB;
    obs.mean_hyper_h4      *= invB;
    obs.mean_hyper_he4     *= invB;
    obs.mean_leak_rate     *= invB;
    obs.central_rho_n0     *= invB;
    obs.central_eps_gev    *= invB;
    obs.central_eps_ex_mev *= invB;
    if (lam_wt_sum > 1e-12) {
        const double p_mean = lam_pol_sum / lam_wt_sum;
        obs.lambda_pol_pct = 100.0 * p_mean;
        if (lam_count > 1) {
            const double var_p = std::max(0.0, lam_pol_sq_sum / lam_wt_sum - p_mean * p_mean);
            obs.lambda_pol_err_pct = 100.0 * std::sqrt(var_p / static_cast<double>(lam_count));
        }
    }
    if (n_baryons_for_width > 0.0) {
        obs.mean_sigma_trans /= n_baryons_for_width;
        obs.mean_sigma_long  /= n_baryons_for_width;
        obs.mean_sigma_E_mev /= n_baryons_for_width;
    }
    obs.var_xz = (sum_yz2 > 1e-12) ? (sum_yx2 / sum_yz2) : 0.0;
    obs.central_omega_j = (vort_w_sum > 1e-12) ? (vort_curl_j_sum / vort_w_sum) : 0.0;
    return obs;
}

std::vector<FlowBin> compute_flow_rapidity_profile(
    const HostBatchState& state, double E_kin_lab_gev, int32_t n_bins, double pT_min_mev, int32_t mass_filter)
{
    const double mN_gev = 0.938918;
    const double E_lab = mN_gev + E_kin_lab_gev;
    const double s_nn = 2.0 * mN_gev * mN_gev + 2.0 * mN_gev * E_lab;
    const double E_cm = 0.5 * std::sqrt(s_nn);
    const double P_cm = std::sqrt(std::max(E_cm * E_cm - mN_gev * mN_gev, 0.0));
    const double y_beam = 0.5 * std::log((E_cm + P_cm) / (E_cm - P_cm));
    const double pT_cut_fm = pT_min_mev / HBARC_MEV_FM;

    const double y0_min = -1.25, y0_max = +1.25;
    const double dy0 = (y0_max - y0_min) / static_cast<double>(n_bins);

    std::vector<FlowBin> bins(static_cast<size_t>(n_bins));
    std::vector<double> sum_v1_sq(static_cast<size_t>(n_bins), 0.0);
    std::vector<double> sum_v2_sq(static_cast<size_t>(n_bins), 0.0);
    for (int32_t k = 0; k < n_bins; ++k) {
        bins[k].y0_center = y0_min + (k + 0.5) * dy0;
    }

    for (int32_t b = 0; b < state.batch_size; ++b) {
        for (int32_t i = 0; i < state.num_slots[b]; ++i) {
            const size_t g = static_cast<size_t>(b) * static_cast<size_t>(state.max_particles) + static_cast<size_t>(i);
            const Species s = state.species[g];
            if (s == Species::Inactive) continue;
            const int32_t B_num = baryon_number(s);
            if (mass_filter < 0) {
                if (!is_pion(s)) continue;
                if (mass_filter == -1 && s == Species::Pion0) continue; // Charged pions pi+ + pi-
                if (mass_filter == -2 && s != Species::PionP) continue; // pi+
                if (mass_filter == -3 && s != Species::PionM) continue; // pi-
            } else {
                if (B_num <= 0) continue;
                if (mass_filter > 0 && B_num != mass_filter) continue;
                if (mass_filter == 1 && s != Species::Proton) continue;
            }
            const int32_t wt = (mass_filter == 0) ? B_num : 1;

            const Vec3& P = state.P[g];
            const double pT2 = P.x * P.x + P.y * P.y;
            const double pT = std::sqrt(pT2);
            const double a_div = (B_num > 0) ? static_cast<double>(B_num) : 1.0;
            if (pT / a_div < pT_cut_fm) continue;

            const double m0 = bare_mass_fm_inv(s);
            const double E = std::sqrt(P.norm2() + m0 * m0);
            const double y = 0.5 * std::log((E + P.z) / (E - P.z));
            const double y0 = y / (y_beam > 1e-9 ? y_beam : 1.0);

            const int32_t bin = static_cast<int32_t>(std::floor((y0 - y0_min) / dy0));
            if (bin < 0 || bin >= n_bins) continue;

            const double c1 = P.x / pT;
            const double c2 = (P.x * P.x - P.y * P.y) / pT2;
            bins[bin].v1 += wt * c1;
            bins[bin].v2 += wt * c2;
            sum_v1_sq[bin] += wt * c1 * c1;
            sum_v2_sq[bin] += wt * c2 * c2;
            bins[bin].count += wt;
        }
    }

    for (int32_t k = 0; k < n_bins; ++k) {
        const int64_t n = bins[k].count;
        if (n > 0) {
            bins[k].v1 /= static_cast<double>(n);
            bins[k].v2 /= static_cast<double>(n);
            if (n > 1) {
                const double var1 = std::max(0.0, sum_v1_sq[k] / n - bins[k].v1 * bins[k].v1);
                const double var2 = std::max(0.0, sum_v2_sq[k] / n - bins[k].v2 * bins[k].v2);
                bins[k].v1_err = std::sqrt(var1 / static_cast<double>(n));
                bins[k].v2_err = std::sqrt(var2 / static_cast<double>(n));
            }
        }
    }
    return bins;
}

void export_reaction_plane_vorticity_map(
    const HostBatchState& state, double sigma0_fm, double t_fm, const std::string& csv_path)
{
    if (csv_path.empty() || state.batch_size <= 0) return;
    std::ofstream ofs(csv_path);
    ofs << "t_fm,z_fm,x_fm,rho_n0,vz,vx,omega_j_c_fm,T_loc_mev,varpi_th,P_eq_pct\n";
    const double A0 = 1.0 / (4.0 * sigma0_fm * sigma0_fm);
    const double alpha_v = 0.26 * A0;
    const double norm_g = std::pow(alpha_v / PI, 1.5);
    const double invB = 1.0 / static_cast<double>(state.batch_size);
    const int32_t nz = 41, nx = 41;
    for (int32_t iz = 0; iz < nz; ++iz) {
        const double z = -10.0 + 20.0 * static_cast<double>(iz) / static_cast<double>(nz - 1);
        for (int32_t ix = 0; ix < nx; ++ix) {
            const double x = -8.5 + 17.0 * static_cast<double>(ix) / static_cast<double>(nx - 1);
            const Vec3 r_pt{x, 0.0, z};
            double W_sum = 0.0;
            Vec3 v_sum{}, grad_w{};
            for (int32_t b = 0; b < state.batch_size; ++b) {
                for (int32_t i = 0; i < state.num_slots[b]; ++i) {
                    const size_t g = static_cast<size_t>(b) * static_cast<size_t>(state.max_particles) + static_cast<size_t>(i);
                    const Species sk = state.species[g];
                    const int32_t Bk = baryon_number(sk);
                    if (Bk <= 0) continue;
                    const Vec3 dX = state.X[g] - r_pt;
                    const double r2 = dX.norm2();
                    if (r2 > 36.0) continue;
                    const double wt = state.weight.empty() ? 1.0 : state.weight[g];
                    const double wk = static_cast<double>(Bk) * wt * std::exp(-alpha_v * r2);
                    const Vec3 pk_st = state.P[g] - state.omega_vec[g] * rmf_coupling_weight(sk);
                    const double Ek = std::sqrt(pk_st.norm2() + state.m_eff[g] * state.m_eff[g]);
                    W_sum  += wk;
                    v_sum  += pk_st * (wk / (Ek > 1e-9 ? Ek : 1.0));
                    grad_w += dX * (2.0 * alpha_v * wk);
                }
            }
            const double rho_n0 = (W_sum * norm_g * invB) / 0.16;
            if (W_sum <= 1e-8 || rho_n0 < 0.015) {
                ofs << t_fm << "," << z << "," << x << "," << rho_n0 << ",0,0,0,15.5,0,0\n";
                continue;
            }
            const Vec3 v_m = v_sum * (1.0 / W_sum);
            double curl_j = 0.0, pt2_var = 0.0;
            for (int32_t b = 0; b < state.batch_size; ++b) {
                for (int32_t i = 0; i < state.num_slots[b]; ++i) {
                    const size_t g = static_cast<size_t>(b) * static_cast<size_t>(state.max_particles) + static_cast<size_t>(i);
                    const Species sk = state.species[g];
                    const int32_t Bk = baryon_number(sk);
                    if (Bk <= 0) continue;
                    const Vec3 dX = state.X[g] - r_pt;
                    const double r2 = dX.norm2();
                    if (r2 > 36.0) continue;
                    const double wt = state.weight.empty() ? 1.0 : state.weight[g];
                    const double wk = static_cast<double>(Bk) * wt * std::exp(-alpha_v * r2);
                    const Vec3 pk_st = state.P[g] - state.omega_vec[g] * rmf_coupling_weight(sk);
                    const double Ek = std::sqrt(pk_st.norm2() + state.m_eff[g] * state.m_eff[g]);
                    const Vec3 dv = pk_st * (1.0 / (Ek > 1e-9 ? Ek : 1.0)) - v_m;
                    curl_j += (dX.x * dv.z - dX.z * dv.x) * (2.0 * alpha_v * wk / W_sum);
                    const Vec3 dp_n = pk_st * (1.0 / static_cast<double>(Bk)) - v_m * (938.918 / HBARC_MEV_FM);
                    pt2_var += wk * (dp_n.x * dp_n.x + dp_n.y * dp_n.y);
                }
            }
            const double T_mev = std::min(115.0, std::max(15.5, (pt2_var / W_sum) * (HBARC_MEV_FM * HBARC_MEV_FM) / (2.0 * 938.918) - 6.5));
            const double gam_f = 1.0 / std::sqrt(std::max(0.20, 1.0 - v_m.norm2()));
            const double T_fm = T_mev / HBARC_MEV_FM;
            const double varpi_th = 0.5 * gam_f * curl_j / T_fm;
            const double mL = bare_mass_fm_inv(Species::Lambda);
            const Vec3 p_fl = v_m * (mL * gam_f);
            const double EL = std::sqrt(p_fl.norm2() + mL * mL);
            const double p_so_j = -(p_fl.cross(grad_w * (0.280 / W_sum))).y / (2.0 * EL * (EL + mL) * T_fm);
            const double p_eq_raw = 0.440 * (mL / EL) * gam_f * curl_j / T_fm + p_so_j;
            const double p_eq_pct = 100.0 * std::tanh(p_eq_raw);
            ofs << t_fm << "," << z << "," << x << "," << rho_n0 << "," << v_m.z << "," << v_m.x << ","
                << curl_j << "," << T_mev << "," << varpi_th << "," << p_eq_pct << "\n";
        }
    }
}

void export_lambda_records_csv(
    const HostBatchState& state, double E_kin_lab_gev, const std::string& csv_path)
{
    if (csv_path.empty() || state.batch_size <= 0) return;
    const double mN_gev = 0.938918;
    const double s_nn = 2.0 * mN_gev * mN_gev + 2.0 * mN_gev * (mN_gev + E_kin_lab_gev);
    const double E_cm = 0.5 * std::sqrt(s_nn);
    const double P_cm = std::sqrt(std::max(0.0, E_cm * E_cm - mN_gev * mN_gev));
    const double y_beam = 0.5 * std::log((E_cm + P_cm) / (E_cm - P_cm));
    const double mL = bare_mass_fm_inv(Species::Lambda);
    std::ofstream ofs(csv_path);
    ofs << "z_fm,x_fm,y_fm,pT_mev,y0,P_pct,weight,from_sig0\n";
    for (int32_t b = 0; b < state.batch_size; ++b) {
        for (int32_t i = 0; i < state.num_slots[b]; ++i) {
            const size_t g = static_cast<size_t>(b) * static_cast<size_t>(state.max_particles) + static_cast<size_t>(i);
            if (state.species[g] != Species::Lambda) continue;
            const double wt = state.weight.empty() ? 1.0 : state.weight[g];
            const Vec3& P = state.P[g];
            const double pT_mev = std::sqrt(P.x * P.x + P.y * P.y) * HBARC_MEV_FM;
            const double EL = std::sqrt(P.norm2() + mL * mL);
            const double y_cm = 0.5 * std::log((EL + P.z) / std::max(1e-9, EL - P.z));
            const double y0 = y_cm / std::max(1e-6, y_beam);
            const int32_t fs0 = state.from_res.empty() ? 0 : state.from_res[g];
            ofs << state.X[g].z << "," << state.X[g].x << "," << state.X[g].y << ","
                << pT_mev << "," << y0 << "," << (-100.0 * state.spin[g].y) << ","
                << wt << "," << fs0 << "\n";
        }
    }
}

} // namespace piqmd
