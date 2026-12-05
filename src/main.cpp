#include "dynqmd/config.hpp"
#include "dynqmd/cpu_engine.hpp"
#if defined(DYNQMD_USE_CUDA)
#include "dynqmd/cuda_engine.cuh"
#endif

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    using namespace dynqmd;

    int32_t batch_size = 16;
    int32_t A1 = 40, Z1 = 20;
    int32_t A2 = 40, Z2 = 20;
    double E_lab_gev = 0.80;
    double b_fm = 2.5;
    int32_t steps = 120;
    int32_t num_threads = 0;
    bool prefer_gpu = true;
    ModelParams params;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_i = [&]() { return (i + 1 < argc) ? std::atoi(argv[++i]) : 0; };
        auto next_d = [&]() { return (i + 1 < argc) ? std::atof(argv[++i]) : 0.0; };
        if (arg == "--events")        batch_size  = next_i();
        else if (arg == "--A1")       A1          = next_i();
        else if (arg == "--Z1")       Z1          = next_i();
        else if (arg == "--A2")       A2          = next_i();
        else if (arg == "--Z2")       Z2          = next_i();
        else if (arg == "--elab")     E_lab_gev   = next_d();
        else if (arg == "--b")        b_fm        = next_d();
        else if (arg == "--steps")    steps       = next_i();
        else if (arg == "--dt")       params.dt_fm = next_d();
        else if (arg == "--threads")  num_threads = next_i();
        else if (arg == "--cpu")      prefer_gpu  = false;
        else if (arg == "--fixed-w")  params.dynamic_widths = false;
        else if (arg == "--no-fock")  params.enable_antisym = false;
        else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: dynqmd_cli [--events B] [--A1 A1 --Z1 Z1 --A2 A2 --Z2 Z2]\n"
                      << "                  [--elab GeV/A] [--b fm] [--steps N] [--dt fm]\n"
                      << "                  [--threads T] [--cpu] [--fixed-w] [--no-fock]\n";
            return 0;
        }
    }

    HostBatchState state;
    init_heavy_ion_batch(state, batch_size, A1, Z1, A2, Z2, E_lab_gev, b_fm, params);

    bool use_cuda = false;
#if defined(DYNQMD_USE_CUDA)
    use_cuda = prefer_gpu && CudaBatchEngine::is_available();
#else
    (void)prefer_gpu;
#endif

    CpuBatchEngine cpu_engine(batch_size, state.max_particles, num_threads);

    std::cout << "====================================================================\n"
              << " DynWidthQMD: Batched Relativistic Dynamic-Width Worldline QMD\n"
              << " System : (" << A1 << "," << Z1 << ") + (" << A2 << "," << Z2 << ")"
              << " at E_lab = " << E_lab_gev << " GeV/A, b = " << b_fm << " fm\n"
              << " Batch  : " << batch_size << " events | Steps: " << steps
              << " (dt = " << params.dt_fm << " fm/c)\n"
              << " Backend: " << (use_cuda ? "CUDA GPU (2D tiled shared-mem)"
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

    auto medium_sigma_E = [](double t_cur) {
        // Zero in cold incoming nuclei -> peaks during overlap -> cools below E_B at freeze-out
        const double rise = (t_cur > 4.0) ? ((t_cur - 4.0) / 2.5) : 0.0;
        const double env  = (rise * rise) / (1.0 + rise * rise);
        const double cool = (t_cur > 7.5) ? std::exp(-(t_cur - 7.5) / 4.5) : 1.0;
        return 22.0 * env * cool;
    };

    print_row(0.0);
#if defined(DYNQMD_USE_CUDA)
    if (use_cuda) {
        CudaBatchEngine gpu_engine(batch_size, state.max_particles);
        gpu_engine.upload(state);
        for (int32_t s = 1; s <= steps; ++s) {
            const double t_cur = s * params.dt_fm;
            params.sigma_E_mev = medium_sigma_E(t_cur);
            gpu_engine.step_rk4(params);
            if (s % report_every == 0 || s == steps) {
                gpu_engine.download(state);
                print_row(t_cur);
            }
        }
    } else
#endif
    {
        for (int32_t s = 1; s <= steps; ++s) {
            const double t_cur = s * params.dt_fm;
            params.sigma_E_mev = medium_sigma_E(t_cur);
            cpu_engine.step_rk4(state, params);
            if (s % report_every == 0 || s == steps) {
                print_row(t_cur);
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "--------------------------------------------------------------------\n"
              << std::setprecision(3) << " Wall time: " << sec << " s  ("
              << (batch_size / (sec > 1e-9 ? sec : 1e-9)) << " events/s)\n";
    return 0;
}
