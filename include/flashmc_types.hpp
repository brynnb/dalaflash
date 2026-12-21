#pragma once

#include <cstdint>

namespace flashmc {

static constexpr uint32_t PHYSICS_MAGIC = 0x464D4350u; // "FMCP"
static constexpr uint32_t PHYSICS_VERSION = 3u;        // v3 appends IonPhysicsHeader + ion/nuclear tables
// v4 appends "SBQ1", uint32(257), float[n_materials][n_energy_bins][257] conditional bremsstrahlung quantiles.
static constexpr uint32_t SB_PHYSICS_VERSION = 4u;
// v5 appends "MSC1", uint32(133), float separator, float[n_materials][n_energy_bins][133] mixed scattering tables.
static constexpr uint32_t MSC_PHYSICS_VERSION = 5u;

static constexpr uint32_t CASE_MAGIC = 0x464D4343u;    // "FMCC"
static constexpr uint32_t CASE_VERSION = 4u;           // v4 appends optional BeamlineMagnetHeader + magnets

static constexpr uint32_t DOSE_MAGIC = 0x464D4344u;    // "FMCD"
static constexpr uint32_t DOSE_VERSION = 2u;           // v2 appends float std_gy[n_voxels] after dose_gy[n_voxels]

static constexpr int MAX_MATERIALS = 64;
static constexpr int MAX_SPECTRUM_BINS = 256;
static constexpr int MAX_BEAMS = 16;
static constexpr int MAX_PHSP_PATH = 512;
static constexpr int N_ION_SPECIES = 7;                // 0:p, 1:d, 2:He4, 3:Li7, 4:Be9, 5:B11, 6:C12
static constexpr int N_NUC_CAT = 3;                    // 0:H (Z=1), 1:C/N/O (Z=2..9), 2:Ca+ (Z>=10)
static constexpr int MAX_NUC_FRAGS = 6;                // Up to 6 tracked forward fragments (covers full Z=6 C-12 breakup)

// Physics energy grid: log-spaced from E_min_MeV to E_max_MeV
struct PhysicsTableHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_materials;
    uint32_t n_energy_bins;      // e.g. 512
    uint32_t n_q_bins;           // e.g. 256 for F(x)^2 and S(x)
    float e_min_mev;             // 0.001 MeV (1 keV)
    float e_max_mev;             // 25.0 MeV
    float q_min_inv_cm;          // 1e5 cm^-1
    float q_max_inv_cm;          // 1e11 cm^-1
    float delta_cut_mev;         // Discrete Moller & Bremsstrahlung production threshold (MeV)
    uint32_t reserved[2];
};

// Followed in physics_tables.bin by:
//   float mu_pe[n_materials * n_energy_bins];     // cm^2/g
//   float mu_comp[n_materials * n_energy_bins];   // cm^2/g
//   float mu_rayl[n_materials * n_energy_bins];   // cm^2/g
//   float mu_pair[n_materials * n_energy_bins];   // cm^2/g
//   float e_dedx_tot[n_materials * n_energy_bins];// MeV * cm^2/g (unrestricted total e- dE/dx)
//   float e_dedx_rad[n_materials * n_energy_bins];// MeV * cm^2/g (radiative e- dE/dx)
//   float e_dedx_r[n_materials * n_energy_bins];  // MeV * cm^2/g (restricted continuous e- dE/dx below delta_cut)
//   float e_sigma_ioni[n_materials * n_energy_bins]; // cm^2/g (discrete Moller delta-ray cross section / rho)
//   float e_sigma_brem[n_materials * n_energy_bins]; // cm^2/g (discrete Bremsstrahlung cross section / rho)
//   float e_range[n_materials * n_energy_bins];   // g/cm^2 (CSDA range * rho)
//   float e_inv_lambda1[n_materials * n_energy_bins]; // cm^2/g (Geant4 Goudsmit-Saunderson 1/lambda_1 / rho)
//   float mat_x0_g_cm2[n_materials];              // radiation length * rho in g/cm^2
//   float mat_zeff[n_materials];                  // effective Z
//   float mat_k_edge_mev[n_materials];            // highest K-edge binding energy among major elements (for info)
//   float sf_norm[n_materials * n_q_bins];        // S_mat(q) / Z_mean in [0, 1] for Compton rejection
//   float ff2_norm[n_materials * n_q_bins];       // F_mat(q)^2 / F_mat(0)^2 in [0, 1] for Rayleigh rejection

// Followed in physics_tables.bin (v3) by:
struct IonPhysicsHeader {
    uint32_t n_species;        // N_ION_SPECIES = 7 (p, d, He4, Li7, Be9, B11, C12)
    uint32_t n_energy_bins;    // e.g. 512 (0.05 to 500 MeV/u)
    uint32_t n_nuc_cat;        // N_NUC_CAT = 3 (H, C/N/O, Ca+)
    uint32_t n_nuc_e_bins;     // e.g. 16 (10 to 500 MeV/u)
    uint32_t n_nuc_outcomes;   // e.g. 128 real Geant4 collision outcomes per (species, cat, nuc_e)
    float e_min_mev_u;         // 0.05 MeV/u
    float e_max_mev_u;         // 500.0 MeV/u
    float nuc_e_min_mev_u;     // 10.0 MeV/u
    float nuc_e_max_mev_u;     // 500.0 MeV/u
    uint32_t reserved[3];
};

struct alignas(16) NucFrag {
    float e_mev_u;     // Kinetic energy per nucleon (MeV/u)
    float cos_theta;   // Polar cosine relative to projectile direction
    uint8_t species;   // 0..N_ION_SPECIES-1
    uint8_t pad[7];
};

struct alignas(16) NucOutcome {
    float local_edep_mev;         // Heavy target recoil / short-range ion energy deposited locally (MeV)
    float gamma_edep_mev;         // Prompt de-excitation gamma energy (MeV)
    uint32_t n_frags;             // Tracked light charged fragments (0..MAX_NUC_FRAGS)
    uint32_t pad;
    NucFrag frags[MAX_NUC_FRAGS];
};

// Followed in physics_tables.bin (v3) after IonPhysicsHeader by:
//   float ion_mass_mev[n_species];
//   float ion_charge[n_species];
//   float ion_nucleons[n_species];
//   float mat_ne_per_g[n_materials];                        // Electron density / rho (electrons / g)
//   float mat_nuc_cat_w[n_materials * n_nuc_cat];           // Target nuclear category weights (H, CNO, Ca+)
//   float ion_dedx[n_species * n_materials * n_ie];         // MeV * cm^2/g
//   float ion_range[n_species * n_materials * n_ie];        // g/cm^2
//   float ion_inv_lambda1[n_species * n_materials * n_ie];  // cm^2/g
//   float ion_sigma_inel[n_species * n_materials * n_ie];   // cm^2/g
//   float ion_sigma_el[n_species * n_materials * n_ie];     // cm^2/g
//   NucOutcome nuc_bank[n_species * n_nuc_cat * n_nuc_e_bins * n_nuc_outcomes];

enum ParticleType : uint32_t {
    PARTICLE_GAMMA    = 0,
    PARTICLE_ELECTRON = 1,
    PARTICLE_POSITRON = 2,
    PARTICLE_PROTON   = 3, // ion species 0
    PARTICLE_DEUTERON = 4, // ion species 1
    PARTICLE_ALPHA    = 5, // ion species 2 (He-4)
    PARTICLE_LI7      = 6, // ion species 3
    PARTICLE_BE9      = 7, // ion species 4
    PARTICLE_B11      = 8, // ion species 5
    PARTICLE_C12      = 9, // ion species 6 (Carbon-12)
};

enum PosDistType : uint32_t {
    POS_NONE = 0,
    POS_FLAT = 1,
    POS_GAUSSIAN = 2,
};

enum ShapeType : uint32_t {
    SHAPE_ELLIPSE = 0,
    SHAPE_RECTANGLE = 1,
};

enum AngDistType : uint32_t {
    ANG_NONE = 0,
    ANG_FLAT = 1,
    ANG_GAUSSIAN = 2,
};

enum SpecType : uint32_t {
    SPEC_MONO_OR_GAUSS = 0,
    SPEC_CONTINUOUS = 1,
    SPEC_DISCRETE = 2,
};

struct BeamSpec {
    uint32_t particle_type;
    uint32_t pos_dist;
    uint32_t pos_shape;
    uint32_t ang_dist;
    uint32_t spec_type;
    uint32_t n_spec_bins;
    uint64_t histories;

    // Transform from beam local frame to CT-local frame!
    // p_ct = R_beam_to_ct * p_local + origin_ct
    // d_ct = R_beam_to_ct * d_local
    float origin_ct_cm[3];
    float rot_beam_to_ct[9]; // row-major 3x3

    float pos_cutoff_x_cm;
    float pos_cutoff_y_cm;
    float pos_spread_x_cm;
    float pos_spread_y_cm;

    // TOPAS Marsaglia angular parameters
    float marsaglia_cutoff_x;
    float marsaglia_cutoff_y;
    float marsaglia_spread_x;
    float marsaglia_spread_y;

    float mono_energy_mev;
    float mono_energy_spread_mev;
    float pad[2];

    float spec_e_mev[MAX_SPECTRUM_BINS];
    float spec_w[MAX_SPECTRUM_BINS];
    float spec_cdf[MAX_SPECTRUM_BINS]; // cumulative integral for Continuous (or CDF for Discrete)
    float spec_slope[MAX_SPECTRUM_BINS];
};

struct PhspSourceSpec {
    char file_prefix[MAX_PHSP_PATH]; // Path prefix (without .phsp/.header; trailing .phsp stripped if given)
    float origin_ct_cm[3];           // Component origin transformed into CT-grid [0, L] cm
    float rot_src_to_ct[9];          // Row-major 3x3 rotation from phase-space local frame to CT-grid frame
    float scale_pos[3];              // PhaseSpaceScale{X,Y,Z}PosBy
    uint32_t invert_axis[3];         // PhaseSpaceInvert{X,Y,Z}Axis (0 or 1)
    uint32_t multiple_use;           // PhaseSpaceMultipleUse (>= 1)
    uint32_t ignore_unsupported;     // IgnoreUnsupportedParticles (0 or 1)
    uint32_t reserved[3];
};

// Compact 32-byte GPU-aligned phase-space particle (already transformed into CT-grid coordinates)
// Separated by species (photons vs electrons/positrons); negative weight_tag marks a positron (weight = -weight_tag).
struct alignas(16) PhspParticle {
    float px, py, pz;   // cm in CT grid [0, L]
    float ux, uy, uz;   // unit direction in CT grid
    float e_mev;        // kinetic energy (MeV)
    float weight_tag;   // >0: gamma or e- weight; <0: e+ with weight = -weight_tag
};

struct CaseHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    float dx_cm;
    float dy_cm;
    float dz_cm;
    uint32_t n_beams;
    uint32_t n_materials;
    uint32_t seed;
    uint32_t n_phsp_sources;
};

// Followed in case.bin (v2) by:
//   BeamSpec beams[n_beams];
//   PhspSourceSpec phsp_sources[n_phsp_sources];
//   uint8_t mat_id[nz * ny * nx];   // row-major [iz][iy][ix], 0..n_materials-1
//   float   density[nz * ny * nx];  // g/cm^3
// Followed in case.bin (v3) by:
//   BeamlineHeader bl_hdr;
//   if bl_hdr.n_triangles > 0:
//     BeamlineSolid   solids[n_solids];
//     float           vertices[n_vertices * 3];   // CT-grid coordinates (cm)
//     uint32_t        indices[n_triangles * 3];
//     BeamlineTriMeta tri_meta[n_triangles];      // unit outward normal + solid_id

struct alignas(16) BeamlineSolid {
    uint32_t mat_id;
    float density_g_cm3;
    uint32_t pad[2];
};

struct alignas(16) BeamlineTriMeta {
    float nx, ny, nz;
    uint32_t solid_id;
};

struct BeamlineHeader {
    uint32_t n_solids;
    uint32_t n_vertices;
    uint32_t n_triangles;
    uint32_t world_mat_id;
    float world_density_g_cm3;
    float bbox_min[3];
    float bbox_max[3];
    uint32_t reserved;
};

enum MagnetFieldType : uint32_t {
    MAGNET_DIPOLE     = 0, // Uniform B = (grad_x, grad_y, field_z) in Tesla
    MAGNET_QUADRUPOLE = 1, // B_local = (grad_x * y_local, grad_y * x_local, 0) in Tesla (grad in T/cm)
};

struct alignas(16) BeamlineMagnet {
    uint32_t field_type;
    uint32_t mat_id;
    float density_g_cm3;
    float pad0;
    float center_ct_cm[3];
    float half_len_cm[3];
    float grad_x_t_per_cm; // Quadrupole MagneticFieldGradientX (T/cm), or Dipole Bx (T)
    float grad_y_t_per_cm; // Quadrupole MagneticFieldGradientY (T/cm), or Dipole By (T)
    float field_z_t;       // Dipole Bz (T)
    float pad1[3];
};

struct BeamlineMagnetHeader {
    uint32_t n_magnets;
    uint32_t world_mat_id;
    float world_density_g_cm3;
    uint32_t reserved;
};

struct DoseHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    float dx_cm;
    float dy_cm;
    float dz_cm;
    uint64_t total_histories;
    double elapsed_gpu_sec;
    double elapsed_total_sec;
    uint32_t n_batches;
    float mean_rel_uncert_pct;
};
// Followed by float dose_gy[nz * ny * nx] in Gray (J/kg), cumulative over run (matching TOPAS DoseToMedium)
// and in v2:  float std_gy[nz * ny * nx]  1-sigma statistical uncertainty in Gray (J/kg)

} // namespace flashmc
