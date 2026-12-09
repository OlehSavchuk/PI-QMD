#include "piqmd/cuda_engine.cuh"
#include "piqmd/physics_kernels.hpp"
#include "piqmd/fp32_kernels.cuh"
#include "piqmd/fp32_reactions.cuh"
#include "piqmd/reactions.hpp"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#define PIQMD_CUDA_CHECK(call)                                                        \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            throw std::runtime_error(std::string("CUDA error: ") +                     \
                                     cudaGetErrorString(err__));                       \
        }                                                                              \
    } while (0)

namespace piqmd {

namespace {

constexpr int TILE_SIZE = 64;

// Pass 1: 2D batched shared-memory tiled Hubbard-Stratonovich mean-field accumulation
__global__ void batched_mean_field_kernel(BatchView st, ModelParams params) {
    __shared__ ParticleTileItem sh_tile[TILE_SIZE];

    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (b >= st.batch_size) return;

    const int32_t n = st.num_slots[b];
    const int32_t i = static_cast<int32_t>(blockIdx.x * TILE_SIZE + threadIdx.x);
    const bool valid_i = (i < n);
    const int32_t gi = valid_i ? st.idx(b, i) : 0;

    ParticleTileItem my_item{};
    if (valid_i) my_item = load_tile_item(st, gi);

    double sig_sum = 0.0, w0_sum = 0.0;
    Vec3 wv_sum{};

    const int32_t num_tiles = (n + TILE_SIZE - 1) / TILE_SIZE;
    for (int32_t t = 0; t < num_tiles; ++t) {
        const int32_t j_load = t * TILE_SIZE + static_cast<int32_t>(threadIdx.x);
        sh_tile[threadIdx.x] = (j_load < n) ? load_tile_item(st, st.idx(b, j_load)) : ParticleTileItem{};
        __syncthreads();

        if (valid_i && my_item.s != Species::Inactive) {
            const int32_t tile_limit = (t * TILE_SIZE + TILE_SIZE < n) ? TILE_SIZE : (n - t * TILE_SIZE);
            for (int32_t k = 0; k < tile_limit; ++k) {
                const int32_t j = t * TILE_SIZE + k;
                if (j != i && sh_tile[k].s != Species::Inactive) {
                    accumulate_mean_field_pair(my_item, sh_tile[k], params, sig_sum, w0_sum, wv_sum);
                }
            }
        }
        __syncthreads();
    }

    if (valid_i) {
        finalize_mean_field(st, gi, params, sig_sum, w0_sum, wv_sum);
    }
}

// Pass 2: 2D batched shared-memory tiled forces, 3x3 width ODE, spin-orbit, Pauli & Fock
__global__ void batched_rhs_kernel(BatchView st, DerivView dv, ModelParams params) {
    __shared__ ParticleTileItem sh_tile[TILE_SIZE];

    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (b >= st.batch_size) return;

    const int32_t n = st.num_slots[b];
    const int32_t i = static_cast<int32_t>(blockIdx.x * TILE_SIZE + threadIdx.x);
    const bool valid_i = (i < n);
    const int32_t gi = valid_i ? st.idx(b, i) : 0;

    ParticleTileItem my_item{};
    if (valid_i) my_item = load_tile_item(st, gi);

    Vec3 dv_acc{}, F_acc{}, Omega_acc{};
    SymMat3 K_acc{};
    Mat3 C_acc{};
    double leak_acc = 0.0, T_curv_acc = 0.0, D_bath_acc = 0.0;

    const int32_t num_tiles = (n + TILE_SIZE - 1) / TILE_SIZE;
    for (int32_t t = 0; t < num_tiles; ++t) {
        const int32_t j_load = t * TILE_SIZE + static_cast<int32_t>(threadIdx.x);
        sh_tile[threadIdx.x] = (j_load < n) ? load_tile_item(st, st.idx(b, j_load)) : ParticleTileItem{};
        __syncthreads();

        if (valid_i && my_item.s != Species::Inactive) {
            const int32_t tile_limit = (t * TILE_SIZE + TILE_SIZE < n) ? TILE_SIZE : (n - t * TILE_SIZE);
            for (int32_t k = 0; k < tile_limit; ++k) {
                const int32_t j = t * TILE_SIZE + k;
                if (j != i && sh_tile[k].s != Species::Inactive) {
                    accumulate_rhs_pair(my_item, sh_tile[k], params, dv_acc, F_acc, K_acc, Omega_acc, leak_acc, &C_acc, &T_curv_acc, &D_bath_acc);
                }
            }
        }
        __syncthreads();
    }

    if (valid_i) {
        finalize_particle_rhs(st, dv, gi, params, dv_acc, F_acc, K_acc, Omega_acc, leak_acc, &C_acc, T_curv_acc, D_bath_acc);
    }
}

// Mixed-Precision Pass 1: FP32 shared-memory tiled Gaussian pair evaluation -> FP64 mean-field accumulation
__global__ void batched_mean_field_kernel_mixed(BatchView st, ModelParams params, ModelParamsF32 pf) {
    __shared__ ParticleTileItemF32 sh_tile[TILE_SIZE];

    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (b >= st.batch_size) return;

    const int32_t n = st.num_slots[b];
    const int32_t i = static_cast<int32_t>(blockIdx.x * TILE_SIZE + threadIdx.x);
    const bool valid_i = (i < n);
    const int32_t gi = valid_i ? st.idx(b, i) : 0;

    ParticleTileItemF32 my_item{};
    if (valid_i) my_item = load_tile_item_f32(st, gi);

    double sig_sum = 0.0, w0_sum = 0.0;
    Vec3 wv_sum{};

    const int32_t num_tiles = (n + TILE_SIZE - 1) / TILE_SIZE;
    for (int32_t t = 0; t < num_tiles; ++t) {
        const int32_t j_load = t * TILE_SIZE + static_cast<int32_t>(threadIdx.x);
        sh_tile[threadIdx.x] = (j_load < n) ? load_tile_item_f32(st, st.idx(b, j_load)) : ParticleTileItemF32{};
        __syncthreads();

        if (valid_i && my_item.s != Species::Inactive) {
            float sig_t = 0.0f, w0_t = 0.0f;
            Vec3f wv_t{};
            const int32_t tile_limit = (t * TILE_SIZE + TILE_SIZE < n) ? TILE_SIZE : (n - t * TILE_SIZE);
            for (int32_t k = 0; k < tile_limit; ++k) {
                const int32_t j = t * TILE_SIZE + k;
                if (j != i && sh_tile[k].s != Species::Inactive) {
                    accumulate_mean_field_pair_f32(my_item, sh_tile[k], pf, sig_t, w0_t, wv_t);
                }
            }
            sig_sum += static_cast<double>(sig_t);
            w0_sum  += static_cast<double>(w0_t);
            wv_sum  += to_vec3(wv_t);
        }
        __syncthreads();
    }

    if (valid_i) {
        finalize_mean_field(st, gi, params, sig_sum, w0_sum, wv_sum);
    }
}

// Mixed-Precision Pass 2: FP32 shared-memory tiled pair forces/Hessians -> per-tile FP64 flush -> FP64 RK4 finalize
__global__ void batched_rhs_kernel_mixed(BatchView st, DerivView dv, ModelParams params, ModelParamsF32 pf) {
    __shared__ ParticleTileItemF32 sh_tile[TILE_SIZE];

    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (b >= st.batch_size) return;

    const int32_t n = st.num_slots[b];
    const int32_t i = static_cast<int32_t>(blockIdx.x * TILE_SIZE + threadIdx.x);
    const bool valid_i = (i < n);
    const int32_t gi = valid_i ? st.idx(b, i) : 0;

    ParticleTileItemF32 my_item{};
    if (valid_i) my_item = load_tile_item_f32(st, gi);

    Vec3 dv_acc{}, F_acc{}, Omega_acc{};
    SymMat3 K_acc{};
    Mat3 C_acc{};
    double leak_acc = 0.0, T_curv_acc = 0.0, D_bath_acc = 0.0;

    const int32_t num_tiles = (n + TILE_SIZE - 1) / TILE_SIZE;
    for (int32_t t = 0; t < num_tiles; ++t) {
        const int32_t j_load = t * TILE_SIZE + static_cast<int32_t>(threadIdx.x);
        sh_tile[threadIdx.x] = (j_load < n) ? load_tile_item_f32(st, st.idx(b, j_load)) : ParticleTileItemF32{};
        __syncthreads();

        if (valid_i && my_item.s != Species::Inactive) {
            Vec3f dv_t{}, F_t{}, Om_t{};
            SymMat3f K_t{};
            Mat3f C_t{};
            float leak_t = 0.0f, T_t = 0.0f, D_t = 0.0f;
            const int32_t tile_limit = (t * TILE_SIZE + TILE_SIZE < n) ? TILE_SIZE : (n - t * TILE_SIZE);
            for (int32_t k = 0; k < tile_limit; ++k) {
                const int32_t j = t * TILE_SIZE + k;
                if (j != i && sh_tile[k].s != Species::Inactive) {
                    accumulate_rhs_pair_f32(my_item, sh_tile[k], pf, dv_t, F_t, K_t, Om_t, leak_t, C_t, T_t, D_t);
                }
            }
            dv_acc     += to_vec3(dv_t);
            F_acc      += to_vec3(F_t);
            Omega_acc  += to_vec3(Om_t);
            K_acc      += to_sym3(K_t);
            accum_mat3_f32_to_f64(C_acc, C_t);
            leak_acc   += static_cast<double>(leak_t);
            T_curv_acc += static_cast<double>(T_t);
            D_bath_acc += static_cast<double>(D_t);
        }
        __syncthreads();
    }

    if (valid_i) {
        finalize_particle_rhs(st, dv, gi, params, dv_acc, F_acc, K_acc, Omega_acc, leak_acc, &C_acc, T_curv_acc, D_bath_acc);
    }
}

__global__ void rk4_stage_kernel(BatchView base, BatchView scratch, DerivView k, double h) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < base.batch_size) scratch.num_slots[idx] = base.num_slots[idx];
    const int32_t total = base.batch_size * base.max_particles;
    if (idx >= total) return;
    scratch.species[idx]   = base.species[idx];
    scratch.X[idx]         = base.X[idx]    + k.dX[idx] * h;
    scratch.P[idx]         = base.P[idx]    + k.dP[idx] * h;
    scratch.Ar[idx]        = base.Ar[idx]   + k.dAr[idx] * h;
    enforce_spd_width(scratch.Ar[idx]);
    scratch.Ai[idx]        = base.Ai[idx]   + k.dAi[idx] * h;
    clamp_phase_chirp(scratch.Ai[idx]);
    scratch.ZEr[idx]       = base.ZEr[idx]  + k.dZEr[idx] * h;
    scratch.ZEi[idx]       = base.ZEi[idx]  + k.dZEi[idx] * h;
    clamp_energy_width_z(scratch.ZEr[idx], scratch.ZEi[idx]);
    scratch.spin[idx]      = base.spin[idx] + k.dspin[idx] * h;
    scratch.m_eff[idx]     = base.m_eff[idx];
    scratch.omega0[idx]    = base.omega0[idx];
    scratch.omega_vec[idx] = base.omega_vec[idx];
    if (scratch.weight && base.weight) scratch.weight[idx] = base.weight[idx];
}

__global__ void rk4_combine_kernel(
    BatchView st, DerivView k0, DerivView k1, DerivView k2, DerivView k3, double dt)
{
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t total = st.batch_size * st.max_particles;
    if (idx >= total || st.species[idx] == Species::Inactive) return;

    const double w = dt / 6.0;
    const double sp0 = st.spin[idx].norm();
    st.X[idx]    += (k0.dX[idx] + k1.dX[idx] * 2.0 + k2.dX[idx] * 2.0 + k3.dX[idx]) * w;
    st.P[idx]    += (k0.dP[idx] + k1.dP[idx] * 2.0 + k2.dP[idx] * 2.0 + k3.dP[idx]) * w;
    st.Ar[idx]   += (k0.dAr[idx] + k1.dAr[idx] * 2.0 + k2.dAr[idx] * 2.0 + k3.dAr[idx]) * w;
    enforce_spd_width(st.Ar[idx]);
    st.Ai[idx]   += (k0.dAi[idx] + k1.dAi[idx] * 2.0 + k2.dAi[idx] * 2.0 + k3.dAi[idx]) * w;
    clamp_phase_chirp(st.Ai[idx]);
    st.ZEr[idx]  += (k0.dZEr[idx] + k1.dZEr[idx] * 2.0 + k2.dZEr[idx] * 2.0 + k3.dZEr[idx]) * w;
    st.ZEi[idx]  += (k0.dZEi[idx] + k1.dZEi[idx] * 2.0 + k2.dZEi[idx] * 2.0 + k3.dZEi[idx]) * w;
    clamp_energy_width_z(st.ZEr[idx], st.ZEi[idx]);
    st.spin[idx] += (k0.dspin[idx] + k1.dspin[idx] * 2.0 + k2.dspin[idx] * 2.0 + k3.dspin[idx]) * w;
    const double sp1 = st.spin[idx].norm();
    if (sp0 > 1e-12 && sp1 > 1e-12) {
        st.spin[idx] = st.spin[idx] * (sp0 / sp1);
    }
}

__global__ void batched_reactions_kernel(BatchView st, ModelParams params) {
    const int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= st.batch_size) return;
    run_event_reactions(st, b, params);
}

void alloc_device_batch(BatchView& v, int32_t B, int32_t N_max) {
    v.batch_size = B;
    v.max_particles = N_max;
    const size_t tot = static_cast<size_t>(B) * static_cast<size_t>(N_max);
    PIQMD_CUDA_CHECK(cudaMalloc(&v.species,   tot * sizeof(Species)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.X,         tot * sizeof(Vec3)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.P,         tot * sizeof(Vec3)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.Ar,        tot * sizeof(SymMat3)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.Ai,        tot * sizeof(SymMat3)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.ZEr,       tot * sizeof(double)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.ZEi,       tot * sizeof(double)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.spin,      tot * sizeof(Vec3)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.m_eff,     tot * sizeof(double)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.omega0,    tot * sizeof(double)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.omega_vec, tot * sizeof(Vec3)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.leak_rate, tot * sizeof(double)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.t_fo,      tot * sizeof(double)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.rho_fo,    tot * sizeof(double)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.from_res,  tot * sizeof(int32_t)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.weight,    tot * sizeof(double)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.num_slots, static_cast<size_t>(B) * sizeof(int32_t)));
    PIQMD_CUDA_CHECK(cudaMalloc(&v.rng_state, static_cast<size_t>(B) * sizeof(uint64_t)));
}

void free_device_batch(BatchView& v) {
    cudaFree(v.species); cudaFree(v.X); cudaFree(v.P);
    cudaFree(v.Ar); cudaFree(v.Ai); cudaFree(v.ZEr); cudaFree(v.ZEi); cudaFree(v.spin);
    cudaFree(v.m_eff); cudaFree(v.omega0); cudaFree(v.omega_vec);
    cudaFree(v.leak_rate); cudaFree(v.t_fo); cudaFree(v.rho_fo);
    cudaFree(v.from_res); cudaFree(v.weight); cudaFree(v.num_slots); cudaFree(v.rng_state);
    v = {};
}

} // namespace

CudaBatchEngine::CudaBatchEngine(int32_t batch_size, int32_t max_particles)
    : batch_size_(batch_size), max_particles_(max_particles)
{
    alloc_device_batch(d_state_, batch_size, max_particles);
    alloc_device_batch(d_scratch_, batch_size, max_particles);
    const size_t tot = static_cast<size_t>(batch_size) * static_cast<size_t>(max_particles);
    PIQMD_CUDA_CHECK(cudaMalloc(&d_rxn_slots_, tot * sizeof(RxnSlotF32)));
    for (int s = 0; s < 4; ++s) {
        PIQMD_CUDA_CHECK(cudaMalloc(&d_k_[s].dX,    tot * sizeof(Vec3)));
        PIQMD_CUDA_CHECK(cudaMalloc(&d_k_[s].dP,    tot * sizeof(Vec3)));
        PIQMD_CUDA_CHECK(cudaMalloc(&d_k_[s].dAr,   tot * sizeof(SymMat3)));
        PIQMD_CUDA_CHECK(cudaMalloc(&d_k_[s].dAi,   tot * sizeof(SymMat3)));
        PIQMD_CUDA_CHECK(cudaMalloc(&d_k_[s].dZEr,  tot * sizeof(double)));
        PIQMD_CUDA_CHECK(cudaMalloc(&d_k_[s].dZEi,  tot * sizeof(double)));
        PIQMD_CUDA_CHECK(cudaMalloc(&d_k_[s].dspin, tot * sizeof(Vec3)));
    }
}

CudaBatchEngine::~CudaBatchEngine() {
    free_device_batch(d_state_);
    free_device_batch(d_scratch_);
    cudaFree(d_rxn_slots_);
    for (int s = 0; s < 4; ++s) {
        cudaFree(d_k_[s].dX); cudaFree(d_k_[s].dP);
        cudaFree(d_k_[s].dAr); cudaFree(d_k_[s].dAi);
        cudaFree(d_k_[s].dZEr); cudaFree(d_k_[s].dZEi);
        cudaFree(d_k_[s].dspin);
    }
}

void CudaBatchEngine::upload(const HostBatchState& h) {
    const size_t tot = static_cast<size_t>(batch_size_) * static_cast<size_t>(max_particles_);
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.species,   h.species.data(),   tot * sizeof(Species),  cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.X,         h.X.data(),         tot * sizeof(Vec3),     cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.P,         h.P.data(),         tot * sizeof(Vec3),     cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.Ar,        h.Ar.data(),        tot * sizeof(SymMat3),  cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.Ai,        h.Ai.data(),        tot * sizeof(SymMat3),  cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.ZEr,       h.ZEr.data(),       tot * sizeof(double),   cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.ZEi,       h.ZEi.data(),       tot * sizeof(double),   cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.spin,      h.spin.data(),      tot * sizeof(Vec3),     cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.m_eff,     h.m_eff.data(),     tot * sizeof(double),   cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.omega0,    h.omega0.data(),    tot * sizeof(double),   cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.omega_vec, h.omega_vec.data(), tot * sizeof(Vec3),     cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.leak_rate, h.leak_rate.data(), tot * sizeof(double),   cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.t_fo,      h.t_fo.data(),      tot * sizeof(double),   cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.rho_fo,    h.rho_fo.data(),    tot * sizeof(double),   cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.from_res,  h.from_res.data(),  tot * sizeof(int32_t),  cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.weight,    h.weight.data(),    tot * sizeof(double),   cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.num_slots, h.num_slots.data(), static_cast<size_t>(batch_size_) * sizeof(int32_t),  cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_state_.rng_state, h.rng_state.data(), static_cast<size_t>(batch_size_) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    PIQMD_CUDA_CHECK(cudaMemcpy(d_scratch_.num_slots, h.num_slots.data(), static_cast<size_t>(batch_size_) * sizeof(int32_t), cudaMemcpyHostToDevice));
    d_state_.t_sim = h.t_sim;
}

void CudaBatchEngine::download(HostBatchState& h) const {
    const size_t tot = static_cast<size_t>(batch_size_) * static_cast<size_t>(max_particles_);
    PIQMD_CUDA_CHECK(cudaMemcpy(h.species.data(),   d_state_.species,   tot * sizeof(Species),  cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.X.data(),         d_state_.X,         tot * sizeof(Vec3),     cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.P.data(),         d_state_.P,         tot * sizeof(Vec3),     cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.Ar.data(),        d_state_.Ar,        tot * sizeof(SymMat3),  cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.Ai.data(),        d_state_.Ai,        tot * sizeof(SymMat3),  cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.ZEr.data(),       d_state_.ZEr,       tot * sizeof(double),   cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.ZEi.data(),       d_state_.ZEi,       tot * sizeof(double),   cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.spin.data(),      d_state_.spin,      tot * sizeof(Vec3),     cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.m_eff.data(),     d_state_.m_eff,     tot * sizeof(double),   cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.omega0.data(),    d_state_.omega0,    tot * sizeof(double),   cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.omega_vec.data(), d_state_.omega_vec, tot * sizeof(Vec3),     cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.leak_rate.data(), d_state_.leak_rate, tot * sizeof(double),   cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.t_fo.data(),      d_state_.t_fo,      tot * sizeof(double),   cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.rho_fo.data(),    d_state_.rho_fo,    tot * sizeof(double),   cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.from_res.data(),  d_state_.from_res,  tot * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.weight.data(),    d_state_.weight,    tot * sizeof(double),   cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.num_slots.data(), d_state_.num_slots, static_cast<size_t>(batch_size_) * sizeof(int32_t),  cudaMemcpyDeviceToHost));
    PIQMD_CUDA_CHECK(cudaMemcpy(h.rng_state.data(), d_state_.rng_state, static_cast<size_t>(batch_size_) * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    h.t_sim = d_state_.t_sim;
}

void CudaBatchEngine::step_rk4(const ModelParams& params) {
    const dim3 grid2d((max_particles_ + TILE_SIZE - 1) / TILE_SIZE, batch_size_);
    const dim3 block2d(TILE_SIZE);
    const int32_t tot = batch_size_ * max_particles_;
    const int32_t grid1d = (tot + 255) / 256;
    const double dt = params.dt_fm;
    const double stage_wt[4] = {0.5 * dt, 0.5 * dt, dt, 0.0};
    const ModelParamsF32 pf = params.mixed_precision_gpu ? make_params_f32(params) : ModelParamsF32{};

    for (int s = 0; s < 4; ++s) {
        BatchView cur = (s == 0) ? d_state_ : d_scratch_;
        if (params.mixed_precision_gpu) {
            batched_mean_field_kernel_mixed<<<grid2d, block2d>>>(cur, params, pf);
            batched_rhs_kernel_mixed<<<grid2d, block2d>>>(cur, d_k_[s], params, pf);
        } else {
            batched_mean_field_kernel<<<grid2d, block2d>>>(cur, params);
            batched_rhs_kernel<<<grid2d, block2d>>>(cur, d_k_[s], params);
        }
        if (s < 3) {
            rk4_stage_kernel<<<grid1d, 256>>>(d_state_, d_scratch_, d_k_[s], stage_wt[s]);
        }
    }
    d_state_.t_sim += dt;
    rk4_combine_kernel<<<grid1d, 256>>>(d_state_, d_k_[0], d_k_[1], d_k_[2], d_k_[3], dt);
    if (params.enable_elastic_nn || params.enable_inelastic || params.enable_deuteron || params.enable_strangeness) {
        if (params.mixed_precision_gpu && !params.enable_strangeness) {
            batched_reactions_kernel_mixed<<<batch_size_, RXN_THREADS>>>(
                d_state_, params, static_cast<RxnSlotF32*>(d_rxn_slots_));
        } else {
            batched_reactions_kernel<<<batch_size_, 1>>>(d_state_, params);
        }
    }
}

void CudaBatchEngine::run(HostBatchState& host_state, const ModelParams& params, int32_t num_steps) {
    upload(host_state);
    for (int32_t step = 0; step < num_steps; ++step) step_rk4(params);
    PIQMD_CUDA_CHECK(cudaDeviceSynchronize());
    download(host_state);
}

bool CudaBatchEngine::is_available() {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess) && (count > 0);
}

} // namespace piqmd
