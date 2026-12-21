#pragma once

#include "flashmc_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace flashmc {

struct HostPhysics {
    PhysicsTableHeader hdr;
    std::vector<float> mu_pe, mu_comp, mu_rayl, mu_pair;
    std::vector<float> e_dedx_tot, e_dedx_rad, e_dedx_r, e_sigma_ioni, e_sigma_brem, e_range, e_inv_lambda1;
    std::vector<float> mat_x0_g_cm2, mat_zeff, mat_k_edge;
    std::vector<float> sf_norm, ff2_norm;

    // v3 Heavy charged particle (proton, C-12, nuclear fragments) physics
    bool has_ion_physics = false;
    IonPhysicsHeader ion_hdr{};
    std::vector<float> ion_mass_mev, ion_charge, ion_nucleons;
    std::vector<float> mat_ne_per_g, mat_nuc_cat_w;
    std::vector<float> ion_dedx, ion_range, ion_inv_lambda1, ion_sigma_inel, ion_sigma_el;
    std::vector<NucOutcome> nuc_bank;

    // v4/v5 Seltzer-Berger conditional bremsstrahlung (SBQ1) and screened mixed MSC (MSC1)
    bool has_sbq1 = false;
    bool has_msc1 = false;
    float msc_separator_mev_c = 0.0f;
};

struct HostBeamline {
    BeamlineHeader hdr{};
    std::vector<BeamlineSolid> solids;
    std::vector<float> vertices;          // n_vertices * 3 (CT-grid cm)
    std::vector<uint32_t> indices;        // n_triangles * 3
    std::vector<BeamlineTriMeta> tri_meta;// n_triangles (outward unit normal + solid_id)

    // v4 Magnetic beamline optics (quadrupoles / dipoles)
    BeamlineMagnetHeader mag_hdr{};
    std::vector<BeamlineMagnet> magnets;
};

struct HostCase {
    CaseHeader hdr;
    std::vector<BeamSpec> beams;
    std::vector<PhspSourceSpec> phsp_sources;
    std::vector<uint8_t> mat_id;
    std::vector<float> density;
    HostBeamline beamline;
};

struct LoadedPhsp {
    std::vector<PhspParticle> photons;
    std::vector<PhspParticle> electrons; // includes e- (weight_tag > 0) and e+ (weight_tag < 0)
    uint64_t header_orig_histories = 0;
    uint64_t header_nonempty_histories = 0;
    uint64_t total_particles_read = 0;
    uint64_t skipped_unsupported = 0;
    uint32_t multiple_use = 1;
};

struct RunOptions {
    uint64_t override_histories_per_beam = 0;
    uint32_t override_phsp_multiple_use = 0;
    uint32_t seed_override = 0;
    uint32_t n_batches = 20;
    float target_uncert_pct = 0.0f; // >0 enables uncertainty-driven auto-stopping (mean 1-sigma % in >50% dose voxels)
    uint32_t max_batches = 200;     // safety cap for auto-stopping
    bool enable_electron_transport = true;
    float e_cut_mev = 0.005f;
    bool enable_energy_audit = false;
    std::string beamline_diag_csv; // optional CSV output for beamline RMS envelope & transmission diagnostics
};

struct BeamlineDiagResult {
    bool enabled = false;
    std::vector<double> z_ct_cm;
    std::vector<double> count_e;
    std::vector<double> mean_x_cm;
    std::vector<double> rms_x_cm;
    std::vector<double> mean_y_cm;
    std::vector<double> rms_y_cm;
    std::vector<double> count_e_all;
    std::vector<double> rms_x_all_cm;
    std::vector<double> rms_y_all_cm;
    std::vector<double> count_g;
    uint64_t n_prim_launched = 0;
    uint64_t n_pipe_wall_hits = 0;
    std::vector<uint64_t> n_solid_entries;
    std::vector<uint64_t> n_solid_entries_hi;
    uint64_t n_enter_phantom_e = 0;
    uint64_t n_enter_phantom_pos = 0;
    uint64_t n_enter_phantom_g = 0;
    double e_enter_phantom_e_mev = 0.0;
    double e_enter_phantom_pos_mev = 0.0;
    double e_enter_phantom_g_mev = 0.0;
};

struct EnergyAudit {
    bool enabled = false;
    double e_init_mev = 0.0;        // Primary kinetic energy launched
    double e_dep_ct_mev = 0.0;      // Deposited in CT / phantom voxels (online transport tally)
    double e_dep_ct_grid_mev = 0.0; // Reconstructed independently from final dose_gy * voxel_mass
    double e_dep_out_mev = 0.0;     // Deposited outside CT (air drifts, magnets, STL collimators/foils)
    double e_esc_mev = 0.0;         // Escaping particle kinetic energy
    double e_mass_net_mev = 0.0;    // Net KE -> rest mass (+2 m_e c^2 pair prod, -2 m_e c^2 e+ annihilation)
    double e_nuc_gamma_mev = 0.0;   // Untracked prompt nuclear de-excitation gammas (ions)
    double e_nuc_q_neut_mev = 0.0;  // Untracked nuclear neutrons + Q-value binding energy (ions)
    double e_dropped_mev = 0.0;     // Energy lost to any queue/stack/step-limit overflow (expected 0)
};

struct RunResult {
    std::vector<float> dose_gy;
    std::vector<float> std_gy; // 1-sigma per-voxel statistical uncertainty in Gy
    uint64_t total_histories = 0;
    uint32_t batches_completed = 0;
    float mean_rel_uncert_pct = 0.0f;
    double elapsed_gpu_sec = 0.0;
    double elapsed_setup_sec = 0.0;
    EnergyAudit energy_audit{};
    BeamlineDiagResult beamline_diag{};
};

// Reads TOPAS ASCII, TOPAS Binary, or TOPAS Limited (Varian IAEA) phase space into
// partitioned CT-frame photon and electron/positron buffers.
bool load_topas_phsp(const PhspSourceSpec& spec, LoadedPhsp& out);

RunResult run_gpu_simulation(
    const HostCase& hc,
    const HostPhysics& hp,
    const std::vector<LoadedPhsp>& phsp_data,
    const RunOptions& opts);

} // namespace flashmc
