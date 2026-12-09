#include "piqmd/config.hpp"
#include "piqmd/cpu_engine.hpp"
#include "piqmd/reactions.hpp"
#if defined(PIQMD_USE_CUDA)
#include "piqmd/cuda_engine.cuh"
#endif

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    using namespace piqmd;

    int32_t batch_size = 16;
    int32_t A1 = 40, Z1 = 20;
    int32_t A2 = 40, Z2 = 20;
    double E_lab_gev = 0.80;
    double b_fm = 2.5;
    int32_t steps = 120;
    int32_t num_threads = 0;
    bool prefer_gpu = true;
    bool print_flow = false;
    std::string flow_csv_path;
    std::string cluster_flow_csv_path;
    std::string cluster_flow_fopi_csv_path;
    std::string pion_flow_csv_path;
    std::string event_yields_csv_path;
    std::string freezeout_csv_path;
    std::string traj_csv_path;
    std::string vort_map_prefix;
    std::string lambda_csv_path;
    int32_t vort_step1 = -1, vort_step2 = -1;
    int32_t dump_every = 2;
    uint64_t base_seed = 20261205ULL;
    ModelParams params;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_i = [&]() { return (i + 1 < argc) ? std::atoi(argv[++i]) : 0; };
        auto next_d = [&]() { return (i + 1 < argc) ? std::atof(argv[++i]) : 0.0; };
        auto next_s = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (arg == "--events")        batch_size    = next_i();
        else if (arg == "--A1")       A1            = next_i();
        else if (arg == "--Z1")       Z1            = next_i();
        else if (arg == "--A2")       A2            = next_i();
        else if (arg == "--Z2")       Z2            = next_i();
        else if (arg == "--elab")     E_lab_gev     = next_d();
        else if (arg == "--b")        b_fm          = next_d();
        else if (arg == "--steps")    steps         = next_i();
        else if (arg == "--dt")       params.dt_fm  = next_d();
        else if (arg == "--threads")  num_threads   = next_i();
        else if (arg == "--cpu")      prefer_gpu    = false;
        else if (arg == "--fp64-gpu") params.mixed_precision_gpu = false;
        else if (arg == "--mixed-gpu") params.mixed_precision_gpu = true;
        else if (arg == "--fixed-w")  { params.dynamic_widths = false; params.dynamic_energy_widths = false; params.omega_rec_mev = 0.0; }
        else if (arg == "--fixed-spatial-w") { params.dynamic_widths = false; params.dynamic_energy_widths = true; }
        else if (arg == "--fixed-energy-w")  { params.dynamic_widths = true;  params.dynamic_energy_widths = false; params.omega_rec_mev = 0.0; }
        else if (arg == "--omega-rec")       params.omega_rec_mev = next_d();
        else if (arg == "--no-fock")  params.enable_antisym = false;
        else if (arg == "--no-el")    params.enable_elastic_nn = false;
        else if (arg == "--no-reactions") {
            params.enable_elastic_nn = params.enable_inelastic = params.enable_deuteron = false;
            params.enable_light_clusters = params.enable_strangeness = false;
        }
        else if (arg == "--no-strange") params.enable_strangeness = false;
        else if (arg == "--strange-oversample") params.strange_oversample = std::max(1, next_i());
        else if (arg == "--alpha-pauli") params.alpha_pauli  = next_d();
        else if (arg == "--unpol-lambda-birth") params.unpolarized_lambda_birth = true;
        else if (arg == "--flow")       print_flow    = true;
        else if (arg == "--flow-csv")              { flow_csv_path = next_s(); print_flow = true; }
        else if (arg == "--cluster-flow-csv")      { cluster_flow_csv_path = next_s(); print_flow = true; }
        else if (arg == "--cluster-flow-fopi-csv") { cluster_flow_fopi_csv_path = next_s(); print_flow = true; }
        else if (arg == "--pion-flow-csv")         { pion_flow_csv_path = next_s(); print_flow = true; }
        else if (arg == "--event-yields-csv")      event_yields_csv_path = next_s();
        else if (arg == "--freezeout-csv")         freezeout_csv_path = next_s();
        else if (arg == "--vorticity-map-prefix")  vort_map_prefix = next_s();
        else if (arg == "--vorticity-step1")       vort_step1 = next_i();
        else if (arg == "--vorticity-step2")       vort_step2 = next_i();
        else if (arg == "--lambda-csv")            lambda_csv_path = next_s();
        else if (arg == "--dump-traj")        traj_csv_path = next_s();
        else if (arg == "--dump-every") dump_every    = std::max(1, next_i());
        else if (arg == "--seed")       base_seed     = std::strtoull(next_s().c_str(), nullptr, 10);
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: pi-qmd [--events B] [--A1 A1 --Z1 Z1 --A2 A2 --Z2 Z2]\n"
                      << "                  [--elab GeV/A] [--b fm] [--steps N] [--dt fm]\n"
                      << "                  [--threads T] [--cpu] [--fixed-w] [--no-fock]\n";
            return 0;
        }
    }

    HostBatchState state;
    init_heavy_ion_batch(state, batch_size, A1, Z1, A2, Z2, E_lab_gev, b_fm, params, base_seed);

    bool use_cuda = false;
#if defined(PIQMD_USE_CUDA)
    use_cuda = prefer_gpu && CudaBatchEngine::is_available();
#else
    (void)prefer_gpu;
#endif

    CpuBatchEngine cpu_engine(batch_size, state.max_particles, num_threads);

    std::cout << "====================================================================\n"
              << " PI-QMD: Batched Relativistic Dynamic-Width Worldline QMD\n"
              << " System : (" << A1 << "," << Z1 << ") + (" << A2 << "," << Z2 << ")"
              << " at E_lab = " << E_lab_gev << " GeV/A, b = " << b_fm << " fm\n"
              << " Batch  : " << batch_size << " events | Steps: " << steps
              << " (dt = " << params.dt_fm << " fm/c)\n"
              << " Backend: " << (use_cuda
                                    ? (params.mixed_precision_gpu
                                        ? "CUDA GPU (FP32/FP64 mixed-precision 2D tiled)"
                                        : "CUDA GPU (strict FP64 2D tiled)")
                                    : ("CPU (" + std::to_string(cpu_engine.num_threads()) + " threads)"))
              << "\n====================================================================\n"
              << "   t[fm/c]       <B>       <Q>       <N>   <Delta>      <pi>       <d>   sig_T[fm]   sig_L[fm]\n";

    const auto t0 = std::chrono::steady_clock::now();
    const int32_t report_every = (steps >= 6) ? (steps / 6) : 1;

    auto print_row = [&](double t_cur) {
        const auto obs = CpuBatchEngine::compute_observables(state);
        std::cout << std::fixed << std::setprecision(2)
                  << std::setw(10) << t_cur
                  << std::setw(10) << obs.mean_baryon_number
                  << std::setw(10) << obs.mean_charge
                  << std::setw(10) << obs.mean_nucleons
                  << std::setw(10) << obs.mean_deltas
                  << std::setw(10) << obs.mean_pions
                  << std::setw(10) << obs.mean_deuterons
                  << std::setprecision(3)
                  << std::setw(12) << obs.mean_sigma_trans
                  << std::setw(12) << obs.mean_sigma_long << "\n";
    };

    const double mN_gev = 0.938918;
    const double s_nn = 2.0 * mN_gev * mN_gev + 2.0 * mN_gev * (mN_gev + E_lab_gev);
    const double E_cm = 0.5 * std::sqrt(s_nn);

    std::ofstream traj_ofs, obs_ofs;
    if (!traj_csv_path.empty()) {
        traj_ofs.open(traj_csv_path);
        traj_ofs << "frame,t_fm,id,species,x,y,z,px,py,pz,sxx,sxz,szz,spin_x,spin_y,spin_z\n";
        obs_ofs.open(traj_csv_path + ".obs.csv");
        obs_ofs << "frame,t_fm,N,p,n,Delta,pi,d,t,He3,He4,Astar,sig_T,sig_L,sig_E_mev,rho_c_n0,eps_c_gev,eps_ex_mev,omega_j_c_fm,P_Lambda_pct,Lambda\n";
    }
    int32_t dump_frame = 0;
    auto dump_snapshot = [&](double t_cur) {
        if (!traj_ofs.is_open()) return;
        const auto obs = CpuBatchEngine::compute_observables(state);
        obs_ofs << dump_frame << "," << t_cur << "," << obs.mean_nucleons << ","
                << obs.mean_protons << "," << obs.mean_neutrons << ","
                << obs.mean_deltas << "," << obs.mean_pions << "," << obs.mean_deuterons << ","
                << obs.mean_tritons << "," << obs.mean_helium3 << "," << obs.mean_helium4 << ","
                << obs.mean_excited_clust << ","
                << obs.mean_sigma_trans << "," << obs.mean_sigma_long << "," << obs.mean_sigma_E_mev << ","
                << obs.central_rho_n0 << "," << obs.central_eps_gev << "," << obs.central_eps_ex_mev << ","
                << obs.central_omega_j << "," << obs.lambda_pol_pct << "," << obs.mean_lambdas << "\n";
        for (int32_t i = 0; i < state.num_slots[0]; ++i) {
            const Species sp = state.species[i];
            if (sp == Species::Inactive) continue;
            const SymMat3 Sig = state.Ar[i].inv() * 0.25;
            traj_ofs << dump_frame << "," << t_cur << "," << i << "," << static_cast<int>(sp) << ","
                     << state.X[i].x << "," << state.X[i].y << "," << state.X[i].z << ","
                     << state.P[i].x << "," << state.P[i].y << "," << state.P[i].z << ","
                     << Sig.xx << "," << Sig.xz << "," << Sig.zz << ","
                     << state.spin[i].x << "," << state.spin[i].y << "," << state.spin[i].z << "\n";
        }
        ++dump_frame;
    };

    print_row(0.0);
    dump_snapshot(0.0);
#if defined(PIQMD_USE_CUDA)
    if (use_cuda) {
        CudaBatchEngine gpu_engine(batch_size, state.max_particles);
        gpu_engine.upload(state);
        for (int32_t s = 1; s <= steps; ++s) {
            const double t_cur = s * params.dt_fm;
            gpu_engine.step_rk4(params);
            const bool need_vort = !vort_map_prefix.empty() && (s == vort_step1 || s == vort_step2);
            const bool need_dl = (!traj_csv_path.empty() && (s % dump_every == 0 || s == steps))
                              || (s % report_every == 0 || s == steps) || need_vort;
            if (need_dl) gpu_engine.download(state);
            if (!vort_map_prefix.empty() && s == vort_step1)
                export_reaction_plane_vorticity_map(state, params.sigma0_fm, t_cur, vort_map_prefix + "_s1.csv");
            if (!vort_map_prefix.empty() && s == vort_step2)
                export_reaction_plane_vorticity_map(state, params.sigma0_fm, t_cur, vort_map_prefix + "_s2.csv");
            if (!traj_csv_path.empty() && (s % dump_every == 0 || s == steps)) dump_snapshot(t_cur);
            if (s % report_every == 0 || s == steps) print_row(t_cur);
        }
    } else
#endif
    {
        for (int32_t s = 1; s <= steps; ++s) {
            const double t_cur = s * params.dt_fm;
            cpu_engine.step_rk4(state, params);
            if (!vort_map_prefix.empty() && s == vort_step1)
                export_reaction_plane_vorticity_map(state, params.sigma0_fm, t_cur, vort_map_prefix + "_s1.csv");
            if (!vort_map_prefix.empty() && s == vort_step2)
                export_reaction_plane_vorticity_map(state, params.sigma0_fm, t_cur, vort_map_prefix + "_s2.csv");
            if (!traj_csv_path.empty() && (s % dump_every == 0 || s == steps)) {
                dump_snapshot(t_cur);
            }
            if (s % report_every == 0 || s == steps) {
                print_row(t_cur);
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const auto pre_obs = CpuBatchEngine::compute_observables(state);
    for (int32_t b = 0; b < batch_size; ++b) {
        decay_excited_clusters_event(state.view(), b, params.sigma0_fm);
    }
    if (!lambda_csv_path.empty()) {
        export_lambda_records_csv(state, E_lab_gev, lambda_csv_path);
    }
    if (!freezeout_csv_path.empty()) {
        std::ofstream fofs(freezeout_csv_path);
        fofs << "species,A,Z,t_fo,rho_fo,from_res,pT_mev\n";
        for (int32_t b = 0; b < batch_size; ++b) {
            for (int32_t i = 0; i < state.num_slots[b]; ++i) {
                const size_t g = static_cast<size_t>(b) * static_cast<size_t>(state.max_particles) + static_cast<size_t>(i);
                const Species sp = state.species[g];
                const int32_t A = baryon_number(sp);
                if (A <= 0 || state.t_fo[g] <= 0.01) continue; // Only reacted participant baryons/clusters
                const double pT_mev = std::sqrt(state.P[g].x * state.P[g].x + state.P[g].y * state.P[g].y) * HBARC_MEV_FM;
                fofs << static_cast<int>(sp) << "," << A << "," << electric_charge(sp) << ","
                     << state.t_fo[g] << "," << state.rho_fo[g] << "," << state.from_res[g] << "," << pT_mev << "\n";
            }
        }
    }
    if (!event_yields_csv_path.empty()) {
        std::ofstream yofs(event_yields_csv_path);
        yofs << "event,p,n,d,t,He3,He4,Lambda,K0S,H3L,H4L,He4L,pim,pi0,pip\n";
        for (int32_t b = 0; b < batch_size; ++b) {
            double np = 0, nn = 0, nd = 0, nt = 0, nhe3 = 0, nhe4 = 0, nL = 0, nk0 = 0, nh3l = 0, nh4l = 0, nhe4l = 0;
            double npim = 0, npi0 = 0, npip = 0;
            for (int32_t i = 0; i < state.num_slots[b]; ++i) {
                const size_t g = static_cast<size_t>(b) * static_cast<size_t>(state.max_particles) + static_cast<size_t>(i);
                const double w = state.weight[g];
                switch (state.species[g]) {
                    case Species::Proton:      np    += w; break;
                    case Species::Neutron:     nn    += w; break;
                    case Species::Deuteron:    nd    += w; break;
                    case Species::Triton:      nt    += w; break;
                    case Species::Helium3:     nhe3  += w; break;
                    case Species::Helium4:     nhe4  += w; break;
                    case Species::Lambda:      nL    += w; break;
                    case Species::Kaon0:       nk0   += 0.5 * w; break;
                    case Species::Hypertriton: nh3l  += w; break;
                    case Species::HyperH4:     nh4l  += w; break;
                    case Species::HyperHe4:    nhe4l += w; break;
                    case Species::PionM:       npim  += w; break;
                    case Species::Pion0:       npi0  += w; break;
                    case Species::PionP:       npip  += w; break;
                    default: break;
                }
            }
            yofs << b << "," << np << "," << nn << "," << nd << "," << nt << "," << nhe3 << "," << nhe4 << ","
                 << nL << "," << nk0 << "," << nh3l << "," << nh4l << "," << nhe4l << ","
                 << npim << "," << npi0 << "," << npip << "\n";
        }
    }
    const auto final_obs = CpuBatchEngine::compute_observables(state);
    const double pi_ratio = (final_obs.mean_pi_plus > 1e-6) ? (final_obs.mean_pi_minus / final_obs.mean_pi_plus) : 0.0;
    std::cout << "--------------------------------------------------------------------\n"
              << std::setprecision(3) << " Wall time: " << sec << " s  ("
              << (batch_size / (sec > 1e-9 ? sec : 1e-9)) << " events/s)"
              << "  |  Stopping var_xz = " << final_obs.var_xz
              << "  |  <M_pi> = " << (final_obs.mean_pions + final_obs.mean_deltas) << "\n"
              << " Pions (post-Delta decay): <pi->=" << final_obs.mean_pi_minus
              << " <pi0>=" << final_obs.mean_pi_zero
              << " <pi+>=" << final_obs.mean_pi_plus
              << "  |  pi-/pi+ = " << pi_ratio << "\n"
              << " Light nuclei (post-feeddown from <A*>=" << pre_obs.mean_excited_clust << "):"
              << " <p>=" << final_obs.mean_protons << " <n>=" << final_obs.mean_neutrons
              << " <d>=" << final_obs.mean_deuterons << " <t>=" << final_obs.mean_tritons
              << " <3He>=" << final_obs.mean_helium3 << " <4He>=" << final_obs.mean_helium4 << "\n"
              << std::setprecision(5)
              << " Strangeness & Hypernuclei (<S>=" << final_obs.mean_strangeness << "):"
              << " <Lambda>=" << final_obs.mean_lambdas
              << " <K0S>=" << final_obs.mean_k0s
              << " <3LH>=" << final_obs.mean_hypertriton
              << " <4LH>=" << final_obs.mean_hyper_h4
              << " <4LHe>=" << final_obs.mean_hyper_he4
              << std::setprecision(2)
              << " | P_Lambda=" << final_obs.lambda_pol_pct << "+/-" << final_obs.lambda_pol_err_pct << "%\n";

    if (print_flow) {
        // FOPI standard scaled transverse 4-velocity cut u_t0 > 0.4 -> pT/A >= 0.4 * P_cm
        const double p_cm_mev = std::sqrt(std::max(E_cm * E_cm - mN_gev * mN_gev, 0.0)) * 1000.0;
        const double pT_fopi_mev = std::max(80.0, 0.40 * p_cm_mev);
        const auto bins = compute_flow_rapidity_profile(state, E_lab_gev, 10, pT_fopi_mev);
        double s_xy = 0.0, s_xx = 0.0, v2_num = 0.0, v2_den = 0.0;
        std::cout << "--------------------------------------------------------------------\n"
                  << " Collective Flow Profile (FOPI cut u_t0 >= 0.4, pT/A >= "
                  << std::fixed << std::setprecision(1) << pT_fopi_mev << " MeV/c):\n"
                  << "      y0          v1      +/- err          v2      +/- err     count\n";
        for (const auto& b : bins) {
            std::cout << std::fixed << std::setprecision(3)
                      << std::setw(8) << b.y0_center
                      << std::setw(12) << b.v1 << std::setw(13) << b.v1_err
                      << std::setw(12) << b.v2 << std::setw(13) << b.v2_err
                      << std::setw(10) << b.count << "\n";
            if (std::fabs(b.y0_center) < 0.65 && b.count > 0) {
                s_xy += static_cast<double>(b.count) * b.y0_center * b.v1;
                s_xx += static_cast<double>(b.count) * b.y0_center * b.y0_center;
            }
            if (std::fabs(b.y0_center) < 0.45 && b.count > 0) {
                v2_num += static_cast<double>(b.count) * b.v2;
                v2_den += static_cast<double>(b.count);
            }
        }
        const double slope = (s_xx > 1e-9) ? (s_xy / s_xx) : 0.0;
        const double v2_mid = (v2_den > 0.0) ? (v2_num / v2_den) : 0.0;
        std::cout << " -> Midrapidity slope dv1/dy0 = " << std::showpos << slope
                  << "  |  Midrapidity v2(|y0|<0.45) = " << v2_mid << std::noshowpos << "\n";

        if (!flow_csv_path.empty()) {
            std::ofstream ofs(flow_csv_path);
            ofs << "y0,v1,v1_err,v2,v2_err,count\n";
            for (const auto& b : bins) {
                ofs << b.y0_center << "," << b.v1 << "," << b.v1_err << ","
                    << b.v2 << "," << b.v2_err << "," << b.count << "\n";
            }
        }
        auto write_cluster_flow = [&](const std::string& path, double pT_cut_mev) {
            if (path.empty()) return;
            const auto fp = compute_flow_rapidity_profile(state, E_lab_gev, 8, pT_cut_mev, 1);
            const auto fd = compute_flow_rapidity_profile(state, E_lab_gev, 8, pT_cut_mev, 2);
            const auto f3 = compute_flow_rapidity_profile(state, E_lab_gev, 8, pT_cut_mev, 3);
            const auto f4 = compute_flow_rapidity_profile(state, E_lab_gev, 8, pT_cut_mev, 4);
            std::ofstream cfs(path);
            cfs << "y0,v1_p,e1_p,v2_p,e2_p,n_p,v1_d,e1_d,v2_d,e2_d,n_d,v1_A3,e1_A3,v2_A3,e2_A3,n_A3,v1_He4,e1_He4,v2_He4,e2_He4,n_He4\n";
            for (size_t k = 0; k < fp.size(); ++k) {
                cfs << fp[k].y0_center << ","
                    << fp[k].v1 << "," << fp[k].v1_err << "," << fp[k].v2 << "," << fp[k].v2_err << "," << fp[k].count << ","
                    << fd[k].v1 << "," << fd[k].v1_err << "," << fd[k].v2 << "," << fd[k].v2_err << "," << fd[k].count << ","
                    << f3[k].v1 << "," << f3[k].v1_err << "," << f3[k].v2 << "," << f3[k].v2_err << "," << f3[k].count << ","
                    << f4[k].v1 << "," << f4[k].v1_err << "," << f4[k].v2 << "," << f4[k].v2_err << "," << f4[k].count << "\n";
            }
        };
        write_cluster_flow(cluster_flow_csv_path, 70.0);
        write_cluster_flow(cluster_flow_fopi_csv_path, pT_fopi_mev);
        if (!pion_flow_csv_path.empty()) {
            const auto f_all = compute_flow_rapidity_profile(state, E_lab_gev, 8, 50.0, -1);
            const auto f_pip = compute_flow_rapidity_profile(state, E_lab_gev, 8, 50.0, -2);
            const auto f_pim = compute_flow_rapidity_profile(state, E_lab_gev, 8, 50.0, -3);
            std::ofstream pfs(pion_flow_csv_path);
            pfs << "y0,v1_pi,e1_pi,v2_pi,e2_pi,n_pi,v1_pip,e1_pip,v2_pip,e2_pip,n_pip,v1_pim,e1_pim,v2_pim,e2_pim,n_pim\n";
            for (size_t k = 0; k < f_all.size(); ++k) {
                pfs << f_all[k].y0_center << ","
                    << f_all[k].v1 << "," << f_all[k].v1_err << "," << f_all[k].v2 << "," << f_all[k].v2_err << "," << f_all[k].count << ","
                    << f_pip[k].v1 << "," << f_pip[k].v1_err << "," << f_pip[k].v2 << "," << f_pip[k].v2_err << "," << f_pip[k].count << ","
                    << f_pim[k].v1 << "," << f_pim[k].v1_err << "," << f_pim[k].v2 << "," << f_pim[k].v2_err << "," << f_pim[k].count << "\n";
            }
        }
    }
    return 0;
}
