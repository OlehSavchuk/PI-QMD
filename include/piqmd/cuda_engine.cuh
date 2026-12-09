#pragma once

#include <cstdint>
#include "piqmd/config.hpp"
#include "piqmd/state.hpp"

namespace piqmd {

class CudaBatchEngine {
public:
    CudaBatchEngine(int32_t batch_size, int32_t max_particles);
    ~CudaBatchEngine();

    CudaBatchEngine(const CudaBatchEngine&) = delete;
    CudaBatchEngine& operator=(const CudaBatchEngine&) = delete;

    void upload(const HostBatchState& host_state);
    void download(HostBatchState& host_state) const;

    void step_rk4(const ModelParams& params);
    void run(HostBatchState& host_state, const ModelParams& params, int32_t num_steps);

    static bool is_available();

private:
    int32_t   batch_size_    = 0;
    int32_t   max_particles_ = 0;
    BatchView d_state_{};
    BatchView d_scratch_{};
    DerivView d_k_[4]{};
    void*     d_rxn_slots_   = nullptr;
};

} // namespace piqmd
