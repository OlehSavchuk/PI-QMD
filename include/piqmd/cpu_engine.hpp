#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "piqmd/config.hpp"
#include "piqmd/state.hpp"

namespace piqmd {

struct BatchObservables {
    double mean_baryon_number = 0.0;
    double mean_charge        = 0.0;
    double mean_nucleons      = 0.0;
    double mean_protons       = 0.0;
    double mean_neutrons      = 0.0;
    double mean_deltas        = 0.0;
    double mean_pions         = 0.0;
    double mean_pi_minus      = 0.0;
    double mean_pi_zero       = 0.0;
    double mean_pi_plus       = 0.0;
    double mean_deuterons     = 0.0;
    double mean_tritons       = 0.0;
    double mean_helium3       = 0.0;
    double mean_helium4       = 0.0;
    double mean_excited_clust = 0.0; // <4He* + 5He + 5Li>
    double mean_sigma_trans   = 0.0;
    double mean_sigma_long    = 0.0;
    double mean_sigma_E_mev   = 0.0;
    double mean_leak_rate     = 0.0;
    double var_xz             = 0.0; // FOPI nuclear stopping ratio Var(y_x) / Var(y_z)
    double v1_slope_midrap    = 0.0; // dv1/dy0 for |y0| < 0.5
    double v2_midrap          = 0.0; // <(px^2 - py^2)/pT^2> for |y0| < 0.4
    double central_rho_n0     = 0.0; // Central fireball baryon density rho_B(0) / n_0 (R_c = 1.75 fm)
    double central_eps_gev    = 0.0; // Central CM energy density T^{00}(0) [GeV/fm^3]
    double central_eps_ex_mev = 0.0; // Central excitation energy density eps(0) - m_N rho_B(0) [MeV/fm^3]
    double mean_strangeness   = 0.0; // Total net strangeness <sum w_i S_i> (must equal 0!)
    double mean_lambdas       = 0.0; // <Lambda (+ Sigma0)>
    double mean_kaons         = 0.0; // <K+ + K0>
    double mean_k0s           = 0.0; // <K0_S> = 0.5 * <K0>
    double mean_hypertriton   = 0.0; // <3_Lambda H>
    double mean_hyper_h4      = 0.0; // <4_Lambda H>
    double mean_hyper_he4     = 0.0; // <4_Lambda He>
    double lambda_pol_pct     = 0.0; // Global Lambda polarization <P_J> = <-zeta_y> [%]
    double lambda_pol_err_pct = 0.0; // Statistical uncertainty on <P_J> [%]
    double central_omega_j    = 0.0; // Midrapidity almond vorticity <-omega_y> = <(curl v)_J> [c/fm]
};

struct FlowBin {
    double  y0_center = 0.0;
    double  v1        = 0.0;
    double  v1_err    = 0.0;
    double  v2        = 0.0;
    double  v2_err    = 0.0;
    int64_t count     = 0;
};

std::vector<FlowBin> compute_flow_rapidity_profile(
    const HostBatchState& state, double E_kin_lab_gev, int32_t n_bins = 10,
    double pT_min_mev = 60.0, int32_t mass_filter = 0);

void export_reaction_plane_vorticity_map(
    const HostBatchState& state, double sigma0_fm, double t_fm, const std::string& csv_path);

void export_lambda_records_csv(
    const HostBatchState& state, double E_kin_lab_gev, const std::string& csv_path);

// Initialize a batch of B heavy-ion collision events (A1, Z1) + (A2, Z2) at E_lab [GeV/nucleon]
void init_heavy_ion_batch(
    HostBatchState& state, int32_t batch_size,
    int32_t A1, int32_t Z1, int32_t A2, int32_t Z2,
    double E_kin_lab_gev, double b_impact_fm,
    const ModelParams& params, uint64_t seed = 20261205ULL);

class CpuBatchEngine {
public:
    CpuBatchEngine(int32_t batch_size, int32_t max_particles, int32_t num_threads = 0);

    void step_rk4(HostBatchState& state, const ModelParams& params);
    void run(HostBatchState& state, const ModelParams& params, int32_t num_steps);
    static BatchObservables compute_observables(const HostBatchState& state);

    int32_t num_threads() const { return num_threads_; }

private:
    int32_t batch_size_  = 0;
    int32_t num_threads_ = 1;

    HostBatchState scratch_;
    std::vector<Vec3>    kX_[4], kP_[4], kspin_[4];
    std::vector<SymMat3> kAr_[4], kAi_[4];
    std::vector<double>  kZEr_[4], kZEi_[4];

    void evaluate_rhs(BatchView st, DerivView dv, const ModelParams& params);
};

} // namespace piqmd
