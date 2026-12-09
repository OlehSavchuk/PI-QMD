#pragma once

#include <vector>
#include "piqmd/config.hpp"
#include "piqmd/mat3.hpp"

namespace piqmd {

// Raw-pointer view passed to both CPU threads and CUDA __global__ kernels
struct BatchView {
    int32_t batch_size    = 0;
    int32_t max_particles = 0;

    Species*  species   = nullptr;
    Vec3*     X         = nullptr;
    Vec3*     P         = nullptr;
    SymMat3*  Ar        = nullptr;
    SymMat3*  Ai        = nullptr;
    double*   ZEr       = nullptr;
    double*   ZEi       = nullptr;
    Vec3*     spin      = nullptr;
    double*   m_eff     = nullptr;
    double*   omega0    = nullptr;
    Vec3*     omega_vec = nullptr;
    double*   leak_rate = nullptr;
    double*   t_fo      = nullptr;
    double*   rho_fo    = nullptr;
    int32_t*  from_res  = nullptr;
    double*   weight    = nullptr;
    int32_t*  num_slots = nullptr;
    uint64_t* rng_state = nullptr;
    double    t_sim     = 0.0;

    PIQMD_HD int32_t idx(int32_t b, int32_t i) const {
        return b * max_particles + i;
    }
    PIQMD_HD double wt(int32_t g) const {
        return weight ? weight[g] : 1.0;
    }
};

struct DerivView {
    Vec3*    dX    = nullptr;
    Vec3*    dP    = nullptr;
    SymMat3* dAr   = nullptr;
    SymMat3* dAi   = nullptr;
    double*  dZEr  = nullptr;
    double*  dZEi  = nullptr;
    Vec3*    dspin = nullptr;
};

struct HostBatchState {
    int32_t batch_size    = 0;
    int32_t max_particles = 0;

    std::vector<Species>  species;
    std::vector<Vec3>     X;
    std::vector<Vec3>     P;
    std::vector<SymMat3>  Ar;
    std::vector<SymMat3>  Ai;
    std::vector<double>   ZEr;
    std::vector<double>   ZEi;
    std::vector<Vec3>     spin;
    std::vector<double>   m_eff;
    std::vector<double>   omega0;
    std::vector<Vec3>     omega_vec;
    std::vector<double>   leak_rate;
    std::vector<double>   t_fo;
    std::vector<double>   rho_fo;
    std::vector<int32_t>  from_res;
    std::vector<double>   weight;
    std::vector<int32_t>  num_slots;
    std::vector<uint64_t> rng_state;
    double                t_sim = 0.0;

    void allocate(int32_t B, int32_t N_max, uint64_t base_seed = 20261205ULL) {
        batch_size = B;
        max_particles = N_max;
        t_sim = 0.0;
        const size_t total = static_cast<size_t>(B) * static_cast<size_t>(N_max);
        species.assign(total, Species::Inactive);
        X.assign(total, Vec3{});
        P.assign(total, Vec3{});
        Ar.assign(total, SymMat3::identity(0.25));
        Ai.assign(total, SymMat3{});
        ZEr.assign(total, initial_ze_real(1.0 / (4.0 * 0.85 * 0.85)));
        ZEi.assign(total, 0.0);
        spin.assign(total, Vec3{});
        m_eff.assign(total, bare_mass_fm_inv(Species::Proton));
        omega0.assign(total, 0.0);
        omega_vec.assign(total, Vec3{});
        leak_rate.assign(total, 0.0);
        t_fo.assign(total, 0.0);
        rho_fo.assign(total, 1.0);
        from_res.assign(total, 0);
        weight.assign(total, 1.0);
        num_slots.assign(static_cast<size_t>(B), 0);
        rng_state.resize(static_cast<size_t>(B));
        for (int32_t b = 0; b < B; ++b) {
            uint64_t z = base_seed ^ (0xD1B54A32D192ED03ULL * static_cast<uint64_t>(b + 1));
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            rng_state[b] = z ^ (z >> 31);
        }
    }

    BatchView view() {
        return {
            batch_size, max_particles,
            species.data(), X.data(), P.data(), Ar.data(), Ai.data(),
            ZEr.data(), ZEi.data(), spin.data(),
            m_eff.data(), omega0.data(), omega_vec.data(), leak_rate.data(),
            t_fo.data(), rho_fo.data(), from_res.data(), weight.data(),
            num_slots.data(), rng_state.data(), t_sim
        };
    }
};

} // namespace piqmd
