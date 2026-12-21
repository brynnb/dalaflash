// FlashMC: Native Apple Silicon (M4) Metal 3.1+ GPU Monte Carlo Transport Kernels
//
// Physics & feature parity with src/gpu_transport.hip:
//   - Geant4 11.3.2 G4EmStandardPhysics_option4 tabulated EM physics (1 keV .. 350 MeV)
//   - 8x8x8 super-voxel tiled Woodcock photon transport (PE, Compton + S(q), Rayleigh + F(q)^2, Pair)
//   - Class-II condensed-history e-/e+ transport with exact Dirac-Mott mixed MSC, Moller & Brem,
//     compensated double-float (hi+lo) energy tracking (sub-ppm closure without FP64),
//     and full multi-generation CT electromagnetic showers
//   - Heavy ions & protons (p..C-12): Geant4 dE/dx, Bohr/Vavilov straggling, MSC, elastic + QGSP_BIC bank
//   - Exact 4-stage RK4 relativistic Lorentz magnetic optics (TOPAS TsMagneticFieldQuadrupole / Dipole)
//   - Hardware M4 RT-core triangle-mesh ray tracing (metal::raytracing::primitive_acceleration_structure)
//     for STL collimators, foils, and evacuated stainless steel beam pipes (with orthogonal grazing fallback)
//   - Optional 64-bit fixed-point energy-conservation audit & 305-plane beamline RMS diagnostics

#include <metal_stdlib>
#include <metal_atomic>
#include <metal_raytracing>

using namespace metal;
using namespace metal::raytracing;

constant int BLOCK_SHIFT = 3;
constant int BLOCK_SIZE  = 8;
constant int N_COARSE_E  = 32;

constant float ME_MEV        = 0.51099895f;
constant float INV_HC_MEV_CM = 8.0655439e9f;
constant float PI_F          = 3.14159265358979323846f;
constant float TWO_PI_F      = 6.28318530717958647692f;
constant float AUDIT_SCALE   = 10000.0f; // 0.1 eV fixed-point resolution in atomic_ulong

constant uint PARTICLE_GAMMA    = 0u;
constant uint PARTICLE_ELECTRON = 1u;
constant uint PARTICLE_POSITRON = 2u;
constant uint PARTICLE_PROTON   = 3u;

constant uint POS_FLAT     = 1u;
constant uint POS_GAUSSIAN = 2u;
constant uint SHAPE_ELLIPSE = 0u;
constant uint ANG_FLAT     = 1u;
constant uint ANG_GAUSSIAN = 2u;
constant uint SPEC_CONTINUOUS = 1u;
constant uint SPEC_DISCRETE   = 2u;

constant uint MAGNET_QUADRUPOLE = 1u;

constant int N_NUC_CAT     = 3;
constant int MAX_NUC_FRAGS = 6;
constant int MAX_SPECTRUM_BINS = 256;
constant int MAX_BLSTACK   = 24;

constant int AUDIT_INIT       = 0;
constant int AUDIT_DEP_CT     = 1;
constant int AUDIT_DEP_OUT    = 2;
constant int AUDIT_ESC        = 3;
constant int AUDIT_MASS_NET   = 4;
constant int AUDIT_NUC_GAMMA  = 5;
constant int AUDIT_NUC_Q_NEUT = 6;
constant int AUDIT_DROPPED    = 7;

// ============================================================================
// Host-Shared POD Structs (byte-identical to include/flashmc_types.hpp)
// ============================================================================

struct BeamSpec {
    uint particle_type;
    uint pos_dist;
    uint pos_shape;
    uint ang_dist;
    uint spec_type;
    uint n_spec_bins;
    ulong histories;

    float origin_ct_cm[3];
    float rot_beam_to_ct[9];

    float pos_cutoff_x_cm;
    float pos_cutoff_y_cm;
    float pos_spread_x_cm;
    float pos_spread_y_cm;

    float marsaglia_cutoff_x;
    float marsaglia_cutoff_y;
    float marsaglia_spread_x;
    float marsaglia_spread_y;

    float mono_energy_mev;
    float mono_energy_spread_mev;
    float pad[2];

    float spec_e_mev[MAX_SPECTRUM_BINS];
    float spec_w[MAX_SPECTRUM_BINS];
    float spec_cdf[MAX_SPECTRUM_BINS];
    float spec_slope[MAX_SPECTRUM_BINS];
};

struct PhspParticle {
    float px, py, pz;
    float ux, uy, uz;
    float e_mev;
    float weight_tag;
};

struct BeamlineSolid {
    uint mat_id;
    float density_g_cm3;
    uint pad[2];
};

struct BeamlineTriMeta {
    float nx, ny, nz;
    uint solid_id;
};

struct BeamlineMagnet {
    uint field_type;
    uint mat_id;
    float density_g_cm3;
    float pad0;
    float center_ct_cm[3];
    float half_len_cm[3];
    float grad_x_t_per_cm;
    float grad_y_t_per_cm;
    float field_z_t;
    float pad1[3];
};

struct NucFrag {
    float e_mev_u;
    float cos_theta;
    uchar species;
    uchar pad[7];
};

struct NucOutcome {
    float local_edep_mev;
    float gamma_edep_mev;
    uint n_frags;
    uint pad;
    NucFrag frags[MAX_NUC_FRAGS];
};

// Packed constant parameter block passed at [[buffer(0)]] to all compute kernels
struct MetalParams {
    // CT / Phantom grid
    int nx, ny, nz;
    float dx, dy, dz;
    float inv_dx, inv_dy, inv_dz;
    float lx, ly, lz;
    int bnx, bny, bnz;
    float bdx, bdy, bdz;
    float inv_dlog_ec;

    // EM Physics grid & offsets into packed phys_em buffer
    uint n_mat, n_e, n_q;
    float log_e_min, inv_dlog_e;
    float log_q_min, inv_dlog_q;
    float e_min, e_max, delta_cut_mev;
    uint has_sbq1;
    uint has_msc1;
    uint off_mu_pe;
    uint off_mu_comp;
    uint off_mu_rayl;
    uint off_mu_pair;
    uint off_e_dedx_tot;
    uint off_e_dedx_rad;
    uint off_e_dedx_r;
    uint off_e_sigma_ioni;
    uint off_e_sigma_brem;
    uint off_e_range;
    uint off_e_inv_lambda1;
    uint off_mat_x0;
    uint off_mat_zeff;
    uint off_mat_z_cbrt;
    uint off_sf_norm;
    uint off_ff2_norm;
    uint off_solid_tcut;
    uint off_solid_dedx_r;
    uint off_solid_sig_ioni;

    // Ion physics grid & offsets into packed phys_ion buffer
    uint has_ion;
    uint ion_n_species, ion_n_ie, ion_n_nuc_cat, ion_n_nuc_e, ion_n_nuc_out;
    float ion_ie_min, ion_ie_max, ion_log_ie_min, ion_inv_dlog_ie;
    float ion_nuc_e_min, ion_nuc_e_max, ion_log_nuc_e_min, ion_inv_dlog_nuc_e;
    uint off_ion_mass;
    uint off_ion_charge;
    uint off_ion_nucleons;
    uint off_mat_ne_per_g;
    uint off_mat_nuc_cat_w;
    uint off_ion_dedx;
    uint off_ion_range;
    uint off_ion_inv_l1;
    uint off_ion_sig_inel;
    uint off_ion_sig_el;

    // Beamline & Magnets
    int has_beamline;
    int n_solids;
    int world_mat_id;
    float world_density;
    float bl_bbox_min[3];
    float bl_bbox_max[3];
    float bl_esc_min[3];
    float bl_esc_max[3];
    int n_magnets;
    int mag_world_mat_id;
    float mag_world_density;

    // Diagnostics & Energy Audit
    int enable_audit;
    int diag_enabled;
    int diag_n_planes;
    float diag_z0_cm;
    float diag_inv_dz_plane;
    float diag_core_e_thresh;
    float diag_hi_e_thresh;

    // Per-dispatch launch parameters
    int beam_idx;
    int is_electron_beam;
    int enable_electron_transport;
    float e_cut_mev;
    uint seed_base;
    uint count;
    ulong hist_offset;
    ulong rng_tag;
    ulong n_own;
    ulong disjoint_stride;
    ulong batch_rem;
    ulong reuse_offset;
    ulong reuse_count;
    uint src_idx;
    uint ct_e_cap;
    uint ct_g_cap;
    uint pad_end;
};

static_assert(sizeof(MetalParams) == 496, "MetalParams ABI size mismatch with metal_transport.mm");

// ============================================================================
// Compensated Double-Float (Hi+Lo) Energy & Precision Math Helpers
// ============================================================================

struct df64 {
    float hi;
    float lo;
};

inline df64 df_make(float v) { return {v, 0.0f}; }
inline float df_val(df64 a) { return a.hi + a.lo; }

inline df64 df_sub(df64 a, float b) {
    float s = a.hi - b;
    float v = s - a.hi;
    float err = (a.hi - (s - v)) - (b + v);
    float lo = a.lo + err;
    float hi = s + lo;
    return {hi, lo - (hi - s)};
}

// Accurate log(1 + x) for tiny x (MSL does not provide log1p)
inline float log1p_exact(float x) {
    float u = 1.0f + x;
    return (u == 1.0f) ? x : (log(u) * (x / (u - 1.0f)));
}

inline void atomic_add_f32(device atomic_float* addr, float val) {
    if (val != 0.0f) {
        atomic_fetch_add_explicit(addr, val, memory_order_relaxed);
    }
}

inline void atomic_add_u64(device atomic_uint* base, uint slot, ulong delta) {
    uint lo = static_cast<uint>(delta & 0xFFFFFFFFUL);
    uint hi = static_cast<uint>(delta >> 32);
    uint old_lo = atomic_fetch_add_explicit(&base[2u * slot], lo, memory_order_relaxed);
    if (old_lo + lo < old_lo) {
        hi += 1u;
    }
    if (hi != 0u) {
        atomic_fetch_add_explicit(&base[2u * slot + 1u], hi, memory_order_relaxed);
    }
}

inline void audit_add(device atomic_uint* audit, int enable, int slot, float val_mev) {
    if (!enable || val_mev == 0.0f) return;
    long scaled = static_cast<long>(rint(val_mev * AUDIT_SCALE));
    if (scaled != 0L) {
        atomic_add_u64(audit, static_cast<uint>(slot), static_cast<ulong>(scaled));
    }
}

// ============================================================================
// PCG32 PRNG (Bit-identical to HIP engine)
// ============================================================================

struct Pcg32 {
    ulong state;
    ulong inc;
};

inline uint pcg_next(thread Pcg32& r) {
    ulong oldstate = r.state;
    r.state = oldstate * 6364136223846793005UL + r.inc;
    uint xorshifted = static_cast<uint>(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint rot = static_cast<uint>(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
}

inline void pcg_seed(thread Pcg32& r, ulong initstate, ulong initseq) {
    r.state = 0UL;
    r.inc = (initseq << 1u) | 1UL;
    pcg_next(r);
    r.state += initstate;
    pcg_next(r);
}

inline float pcg_uniform(thread Pcg32& r) {
    return (static_cast<float>(pcg_next(r) >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

inline void pcg_gauss2(thread Pcg32& r, thread float& g0, thread float& g1) {
    float u1 = pcg_uniform(r);
    float u2 = pcg_uniform(r);
    float rad = sqrt(-2.0f * log(u1));
    float cp;
    float sp = sincos(TWO_PI_F * u2, cp);
    g0 = rad * cp;
    g1 = rad * sp;
}

// ============================================================================
// Physics Table Lookups & Beamline Diagnostics
// ============================================================================

inline float lookup_e(device const float* phys, uint off, constant MetalParams& P, int mat, float log_e) {
    float f = (log_e - P.log_e_min) * P.inv_dlog_e;
    f = fmin(fmax(f, 0.0f), static_cast<float>(P.n_e - 1u) - 1e-5f);
    int i0 = static_cast<int>(f);
    float t = f - static_cast<float>(i0);
    uint idx = off + static_cast<uint>(mat) * P.n_e + static_cast<uint>(i0);
    return phys[idx] + t * (phys[idx + 1u] - phys[idx]);
}

inline float sample_sb_photon(device const float* phys, constant MetalParams& P,
                              int mat, float energy, float u) {
    if (energy <= P.delta_cut_mev) return 0.0f;
    float b = clamp((log(energy) - P.log_e_min) * P.inv_dlog_e, 0.0f, static_cast<float>(P.n_e - 1u));
    uint i = min(static_cast<uint>(b), P.n_e - 2u);
    float p = clamp(u, 0.0f, 1.0f) * 256.0f;
    uint j = min(static_cast<uint>(p), 255u);
    float t = p - static_cast<float>(j);
    uint base = P.off_e_sigma_brem + P.n_mat * P.n_e + (static_cast<uint>(mat) * P.n_e + i) * 257u + j;
    float lo = phys[base] + t * (phys[base + 1u] - phys[base]);
    float hi = phys[base + 257u] + t * (phys[base + 258u] - phys[base + 257u]);
    float h = lo + (b - static_cast<float>(i)) * (hi - lo);
    return fmin(energy, P.delta_cut_mev * exp(h * log(energy / P.delta_cut_mev)));
}

inline float sample_brem_photon(device const float* phys, constant MetalParams& P,
                                int mat, float energy, thread Pcg32& rng) {
    if (P.has_sbq1 != 0u) {
        return sample_sb_photon(phys, P, mat, energy, pcg_uniform(rng));
    }
    float log_cut = log(P.delta_cut_mev);
    float log_en = log(energy);
    float k = P.delta_cut_mev;
    for (int tries = 0; tries < 32; ++tries) {
        k = exp(log_cut + pcg_uniform(rng) * (log_en - log_cut));
        float f = k / energy;
        if (pcg_uniform(rng) <= 1.0f - f + 0.75f * f * f) break;
    }
    return fmin(k, energy);
}

inline float lookup_q(device const float* phys, uint off, constant MetalParams& P, int mat, float q_inv_cm) {
    uint row = off + static_cast<uint>(mat) * P.n_q;
    if (q_inv_cm <= 1.0e5f) return phys[row];
    float f = (log(q_inv_cm) - P.log_q_min) * P.inv_dlog_q;
    if (f >= static_cast<float>(P.n_q - 1u)) return phys[row + P.n_q - 1u];
    f = fmax(f, 0.0f);
    int i0 = static_cast<int>(f);
    float t = f - static_cast<float>(i0);
    return phys[row + static_cast<uint>(i0)] + t * (phys[row + static_cast<uint>(i0 + 1)] - phys[row + static_cast<uint>(i0)]);
}

inline float lookup_ion(device const float* iphys, uint off, constant MetalParams& P, int sp, int mat, float log_eu) {
    float f = (log_eu - P.ion_log_ie_min) * P.ion_inv_dlog_ie;
    f = fmin(fmax(f, 0.0f), static_cast<float>(P.ion_n_ie - 1u) - 1e-4f);
    int i0 = static_cast<int>(f);
    float t = f - static_cast<float>(i0);
    uint idx = off + (static_cast<uint>(sp) * P.n_mat + static_cast<uint>(mat)) * P.ion_n_ie + static_cast<uint>(i0);
    return iphys[idx] + t * (iphys[idx + 1u] - iphys[idx]);
}

// Diagnostics layout in diag_buf (64-bit slots stored as pairs of atomic_uint, scaled by 1e4 for coords/energies):
//   [0..3]: n_pipe_hits, n_ct_e, n_ct_pos, n_ct_g
//   [4..6]: enter_e_mev (e-, e+, gamma) * 1e4
//   [7 .. 7 + n_planes*11 - 1]: per-plane [core: n, x, x2, y, y2 | all: n, x, x2, y, y2 | gamma: n]
//   [7 + n_planes*11 .. + 2*n_solids - 1]: solid_entries_all[n_solids], solid_entries_hi[n_solids]
inline void diag_add_scaled(device atomic_uint* dbuf, uint idx, float val) {
    long sv = static_cast<long>(rint(val * AUDIT_SCALE));
    if (sv != 0L) atomic_add_u64(dbuf, idx, static_cast<ulong>(sv));
}

inline void diag_record_plane_point(
    device atomic_uint* dbuf, constant MetalParams& P,
    int k, float x, float y, bool is_gamma, float e_mev, float weight) {
    if (!P.diag_enabled || k < 0 || k >= P.diag_n_planes) return;
    uint row = 7u + static_cast<uint>(k) * 11u;
    if (is_gamma) {
        diag_add_scaled(dbuf, row + 10u, weight);
    } else {
        if (e_mev >= P.diag_core_e_thresh) {
            diag_add_scaled(dbuf, row + 0u, weight);
            diag_add_scaled(dbuf, row + 1u, weight * x);
            diag_add_scaled(dbuf, row + 2u, weight * x * x);
            diag_add_scaled(dbuf, row + 3u, weight * y);
            diag_add_scaled(dbuf, row + 4u, weight * y * y);
        }
        diag_add_scaled(dbuf, row + 5u, weight);
        diag_add_scaled(dbuf, row + 6u, weight * x);
        diag_add_scaled(dbuf, row + 7u, weight * x * x);
        diag_add_scaled(dbuf, row + 8u, weight * y);
        diag_add_scaled(dbuf, row + 9u, weight * y * y);
    }
}

inline void diag_record_segment(
    device atomic_uint* dbuf, constant MetalParams& P,
    float x0, float y0, float z0, float x1, float y1, float z1,
    bool is_gamma, float e_mev, bool in_channel, float weight) {
    if (!P.diag_enabled || !in_channel || z1 <= z0) return;
    float f0 = (z0 - P.diag_z0_cm) * P.diag_inv_dz_plane;
    float f1 = (z1 - P.diag_z0_cm) * P.diag_inv_dz_plane;
    int k0 = max(0, static_cast<int>(floor(f0)) + 1);
    int k1 = min(P.diag_n_planes - 1, static_cast<int>(floor(f1)));
    if (k0 > k1) return;
    float inv_dz_seg = 1.0f / (z1 - z0);
    float dz_plane = 1.0f / P.diag_inv_dz_plane;
    for (int k = k0; k <= k1; ++k) {
        float zk = P.diag_z0_cm + static_cast<float>(k) * dz_plane;
        float t = clamp((zk - z0) * inv_dz_seg, 0.0f, 1.0f);
        diag_record_plane_point(dbuf, P, k, x0 + t * (x1 - x0), y0 + t * (y1 - y0), is_gamma, e_mev, weight);
    }
}

inline void diag_record_ct_entry(device atomic_uint* dbuf, constant MetalParams& P, bool is_gamma, int is_pos, float e_mev) {
    if (!P.diag_enabled) return;
    if (is_gamma) {
        atomic_add_u64(dbuf, 3u, 1UL);
        diag_add_scaled(dbuf, 6u, e_mev);
    } else if (is_pos) {
        atomic_add_u64(dbuf, 2u, 1UL);
        diag_add_scaled(dbuf, 5u, e_mev);
    } else {
        atomic_add_u64(dbuf, 1u, 1UL);
        diag_add_scaled(dbuf, 4u, e_mev);
    }
}

inline void diag_record_solid_entry(device atomic_uint* dbuf, constant MetalParams& P, int sid, float rho, float e_mev) {
    if (!P.diag_enabled || sid < 0 || sid >= P.n_solids) return;
    uint base = 7u + static_cast<uint>(P.diag_n_planes) * 11u;
    atomic_add_u64(dbuf, base + static_cast<uint>(sid), 1UL);
    if (rho >= 1.0f) {
        atomic_add_u64(dbuf, 0u, 1UL);
        if (e_mev >= P.diag_hi_e_thresh) {
            atomic_add_u64(dbuf, base + static_cast<uint>(P.n_solids + sid), 1UL);
        }
    }
}

// ============================================================================
// Direction Rotations & Exact Dirac-Mott Mixed Multiple Scattering
// ============================================================================

inline void rotate_dir_cs(thread float& ux, thread float& uy, thread float& uz, float cos_t, float sin_t, float phi) {
    float cp;
    float sp = sincos(phi, cp);
    float sin_t_cp = sin_t * cp;
    float sin_t_sp = sin_t * sp;

    float vx, vy, vz, wx, wy, wz;
    if (fabs(uz) < 0.9f) {
        float r2 = ux * ux + uy * uy;
        float inv_r = rsqrt(r2);
        vx = ux * uz * inv_r;
        vy = uy * uz * inv_r;
        vz = -r2 * inv_r;
        wx = -uy * inv_r;
        wy = ux * inv_r;
        wz = 0.0f;
    } else {
        float inv_r = rsqrt(uy * uy + uz * uz);
        wx = 0.0f;
        wy = -uz * inv_r;
        wz = uy * inv_r;
        vx = uy * wz - uz * wy;
        vy = uz * wx - ux * wz;
        vz = ux * wy - uy * wx;
    }
    float nx = sin_t_cp * vx + sin_t_sp * wx + cos_t * ux;
    float ny = sin_t_cp * vy + sin_t_sp * wy + cos_t * uy;
    float nz = sin_t_cp * vz + sin_t_sp * wz + cos_t * uz;
    float inv_len = rsqrt(nx * nx + ny * ny + nz * nz);
    ux = nx * inv_len;
    uy = ny * inv_len;
    uz = nz * inv_len;
}

inline void rotate_dir(thread float& ux, thread float& uy, thread float& uz, float cos_t, float phi) {
    float sin_t = sqrt(fmax(0.0f, 1.0f - cos_t * cos_t));
    rotate_dir_cs(ux, uy, uz, cos_t, sin_t, phi);
}

inline void rotate_dir_omc(thread float& ux, thread float& uy, thread float& uz, float omc, float phi) {
    omc = clamp(omc, 0.0f, 2.0f);
    float sin_t = sqrt(fmax(0.0f, omc * (2.0f - omc)));
    rotate_dir_cs(ux, uy, uz, 1.0f - omc, sin_t, phi);
}

inline void apply_msc_vmf(thread float& ux, thread float& uy, thread float& uz, float u_tot, thread Pcg32& rng) {
    if (u_tot <= 1e-14f) return;
    if (u_tot < 0.02f) {
        float omc = fmin(2.0f, -u_tot * (1.0f - 0.5f * u_tot) * log(pcg_uniform(rng)));
        rotate_dir_omc(ux, uy, uz, omc, TWO_PI_F * pcg_uniform(rng));
        return;
    }
    float cos_t;
    if (u_tot > 8.0f) {
        cos_t = 2.0f * pcg_uniform(rng) - 1.0f;
    } else {
        float m = exp(-u_tot);
        float kappa = m * (3.0f - m * m) / fmax(1.0f - m * m, 1e-6f);
        if (kappa > 20.0f) {
            float omc = fmin(2.0f, -log(pcg_uniform(rng)) / kappa);
            rotate_dir_omc(ux, uy, uz, omc, TWO_PI_F * pcg_uniform(rng));
            return;
        } else {
            float w = 1.0f - pcg_uniform(rng) * (1.0f - exp(-2.0f * kappa));
            cos_t = clamp(1.0f + log(fmax(w, 1e-30f)) / kappa, -1.0f, 1.0f);
        }
    }
    rotate_dir(ux, uy, uz, cos_t, TWO_PI_F * pcg_uniform(rng));
}

inline float mott_moment_eval(float x, float A, float beta2) {
    float xpA = x + A;
    float inv_xpA = 1.0f / xpA;
    float log_term = log1p_exact(x / A);
    float i_ruth = log_term - x * inv_xpA;
    float i_spin = x - 2.0f * A * log_term + A * x * inv_xpA;
    return fmax(i_ruth - beta2 * i_spin, 0.0f);
}

inline void apply_msc_mixed(
    thread float& ux, thread float& uy, thread float& uz,
    float u_tot, float zeff, float z_cbrt, float e_mid, thread Pcg32& rng) {
    if (u_tot <= 1e-14f) return;

    const float INV_ALPHA = 137.035999f;
    const float ALPHA_OVER_TF = 1.0f / (INV_ALPHA * 0.8853f);
    const float K_HARD = 32.0f;

    float p2 = fmax(e_mid * (e_mid + 2.0f * ME_MEV), 1e-9f);
    float e_tot = e_mid + ME_MEV;
    float beta2 = clamp(p2 / (e_tot * e_tot), 1e-9f, 1.0f);
    float z_eff = fmax(zeff, 1.0f);
    float chi0 = ALPHA_OVER_TF * ME_MEV * z_cbrt * rsqrt(p2);
    float az_b = (z_eff / INV_ALPHA) * rsqrt(beta2);
    float A = fmax(0.25f * chi0 * chi0 * (1.13f + 3.76f * az_b * az_b), 1e-13f);

    float inv_1pA = 1.0f / (1.0f + A);
    float i_tot = fmax(mott_moment_eval(1.0f, A, beta2), 1e-6f);
    float max_inv = 1.0f / A;
    float k_eff = fmin(K_HARD, 2.0f / fmax(u_tot, 1e-6f));
    float inv_uc_A = 2.0f * k_eff * i_tot + inv_1pA;

    float u_soft, lam_prop;
    if (inv_uc_A >= max_inv) {
        inv_uc_A = max_inv;
        u_soft = 0.0f;
        lam_prop = u_tot * (max_inv - inv_1pA) / (2.0f * i_tot);
    } else {
        float u_c = fmax(0.0f, 1.0f / inv_uc_A - A);
        float f_soft = clamp(mott_moment_eval(u_c, A, beta2) / i_tot, 0.0f, 1.0f);
        u_soft = u_tot * f_soft;
        lam_prop = k_eff * u_tot;
    }

    if (u_soft > 1e-14f) {
        apply_msc_vmf(ux, uy, uz, u_soft, rng);
    }

    if (lam_prop > 1e-14f) {
        float span = inv_uc_A - inv_1pA;
        if (lam_prop < 1e-3f) {
            if (pcg_uniform(rng) < lam_prop) {
                float inv_uA = inv_uc_A - pcg_uniform(rng) * span;
                float u_h = clamp(1.0f / inv_uA - A, 0.0f, 1.0f);
                if (pcg_uniform(rng) <= 1.0f - beta2 * u_h) {
                    rotate_dir_omc(ux, uy, uz, 2.0f * u_h, TWO_PI_F * pcg_uniform(rng));
                }
            }
        } else {
            float L = exp(-fmin(lam_prop, 20.0f));
            float prod = 1.0f;
            for (int k = 0; k < 24; ++k) {
                prod *= pcg_uniform(rng);
                if (prod <= L) break;
                float inv_uA = inv_uc_A - pcg_uniform(rng) * span;
                float u_h = clamp(1.0f / inv_uA - A, 0.0f, 1.0f);
                if (pcg_uniform(rng) <= 1.0f - beta2 * u_h) {
                    rotate_dir_omc(ux, uy, uz, 2.0f * u_h, TWO_PI_F * pcg_uniform(rng));
                }
            }
        }
    }
}

inline void apply_msc_table(
    device const float* phys, constant MetalParams& P, int mat,
    thread float& ux, thread float& uy, thread float& uz,
    float mass, float e_mid, bool explicit_delta, thread Pcg32& rng) {
    if (mass <= 0.0f) return;
    float f = clamp((log(e_mid) - P.log_e_min) * P.inv_dlog_e, 0.0f, static_cast<float>(P.n_e - 1u));
    int i = (static_cast<int>(f) < static_cast<int>(P.n_e) - 1) ? static_cast<int>(f) : (static_cast<int>(P.n_e) - 2);
    float a = f - static_cast<float>(i);
    uint r_off = P.off_e_inv_lambda1 + P.n_mat * P.n_e + 133u * (static_cast<uint>(mat) * P.n_e + static_cast<uint>(i));
    uint s_off = r_off + 133u;
    float soft = phys[r_off + 1u] + a * (phys[s_off + 1u] - phys[r_off + 1u]);
    if (!explicit_delta) soft += phys[r_off + 3u] + a * (phys[s_off + 3u] - phys[r_off + 3u]);
    apply_msc_vmf(ux, uy, uz, mass * soft, rng);
    float mean = mass * (phys[r_off + 2u] + a * (phys[s_off + 2u] - phys[r_off + 2u]));
    if (mean <= 0.0f) return;
    for (float arrival = -log(pcg_uniform(rng)); arrival < mean; arrival -= log(pcg_uniform(rng))) {
        uint q_off = ((pcg_uniform(rng) * mean < mass * a * phys[s_off + 2u]) ? s_off : r_off) + 4u;
        float u = 128.0f * (1.0f - sqrt(sqrt(pcg_uniform(rng))));
        uint j = static_cast<uint>(clamp(u, 0.0f, 127.0f));
        float omc = exp(phys[q_off + j] + (u - static_cast<float>(j)) * (phys[q_off + j + 1u] - phys[q_off + j]));
        rotate_dir_omc(ux, uy, uz, omc, TWO_PI_F * pcg_uniform(rng));
    }
}

inline void apply_msc_electron(
    device const float* phys, constant MetalParams& P, int mat,
    thread float& ux, thread float& uy, thread float& uz,
    float ds, float rho, float inv_l1, float e_mid,
    bool explicit_delta, thread Pcg32& rng) {
    if (P.has_msc1 != 0u) {
        apply_msc_table(phys, P, mat, ux, uy, uz, ds * rho, e_mid, explicit_delta, rng);
    } else {
        apply_msc_mixed(ux, uy, uz, ds * inv_l1,
                        phys[P.off_mat_zeff + mat], phys[P.off_mat_z_cbrt + mat], e_mid, rng);
    }
}

// ============================================================================
// Geometry & Magnetic Optics Helpers
// ============================================================================

inline bool slab_test(float p, float d, float lo, float hi, thread float& tmin, thread float& tmax) {
    if (fabs(d) < 1e-12f) return (p >= lo && p <= hi);
    float inv_d = 1.0f / d;
    float t0 = (lo - p) * inv_d;
    float t1 = (hi - p) * inv_d;
    if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
    tmin = fmax(tmin, t0);
    tmax = fmin(tmax, t1);
    return tmin <= tmax;
}

inline bool intersect_aabb3(
    float px, float py, float pz, float dx, float dy, float dz,
    float bmin0, float bmin1, float bmin2,
    float bmax0, float bmax1, float bmax2,
    thread float& t_enter, thread float& t_exit) {
    float tmin = 0.0f, tmax = 1e30f;
    if (!slab_test(px, dx, bmin0, bmax0, tmin, tmax)) return false;
    if (!slab_test(py, dy, bmin1, bmax1, tmin, tmax)) return false;
    if (!slab_test(pz, dz, bmin2, bmax2, tmin, tmax)) return false;
    if (tmax <= 0.0f) return false;
    t_enter = tmin;
    t_exit = tmax;
    return true;
}

inline bool intersect_ct_box(
    float px, float py, float pz, float dx, float dy, float dz,
    float lx, float ly, float lz, thread float& t_enter) {
    float t_ex;
    return intersect_aabb3(px, py, pz, dx, dy, dz, 0.0f, 0.0f, 0.0f, lx, ly, lz, t_enter, t_ex);
}

inline void eval_magnet_B(BeamlineMagnet m, float px, float py, float pz,
                          thread float& bx, thread float& by, thread float& bz) {
    if (m.field_type == MAGNET_QUADRUPOLE) {
        bx = m.grad_x_t_per_cm * (py - m.center_ct_cm[1]);
        by = m.grad_y_t_per_cm * (px - m.center_ct_cm[0]);
        bz = 0.0f;
    } else {
        bx = m.grad_x_t_per_cm;
        by = m.grad_y_t_per_cm;
        bz = m.field_z_t;
    }
}

inline bool point_in_magnet(BeamlineMagnet m, float px, float py, float pz) {
    return fabs(px - m.center_ct_cm[0]) <= m.half_len_cm[0] &&
           fabs(py - m.center_ct_cm[1]) <= m.half_len_cm[1] &&
           fabs(pz - m.center_ct_cm[2]) <= m.half_len_cm[2];
}

inline int find_magnet(device const BeamlineMagnet* mags, int n_mag, float px, float py, float pz) {
    for (int i = 0; i < n_mag; ++i) {
        if (point_in_magnet(mags[i], px, py, pz)) return i;
    }
    return -1;
}

inline float dist_exit_magnet(BeamlineMagnet m, float px, float py, float pz, float ux, float uy, float uz) {
    float tx = (ux > 1e-12f) ? ((m.center_ct_cm[0] + m.half_len_cm[0] - px) / ux)
             : ((ux < -1e-12f) ? ((m.center_ct_cm[0] - m.half_len_cm[0] - px) / ux) : 1e30f);
    float ty = (uy > 1e-12f) ? ((m.center_ct_cm[1] + m.half_len_cm[1] - py) / uy)
             : ((uy < -1e-12f) ? ((m.center_ct_cm[1] - m.half_len_cm[1] - py) / uy) : 1e30f);
    float tz = (uz > 1e-12f) ? ((m.center_ct_cm[2] + m.half_len_cm[2] - pz) / uz)
             : ((uz < -1e-12f) ? ((m.center_ct_cm[2] - m.half_len_cm[2] - pz) / uz) : 1e30f);
    return fmax(0.0f, fmin(tx, fmin(ty, tz)));
}

inline float dist_enter_any_magnet(device const BeamlineMagnet* mags, int n_mag,
                                   float px, float py, float pz, float ux, float uy, float uz) {
    float d_min = 1e30f;
    for (int i = 0; i < n_mag; ++i) {
        BeamlineMagnet m = mags[i];
        float tin = 1e30f, tout = 0.0f;
        if (intersect_aabb3(px, py, pz, ux, uy, uz,
                            m.center_ct_cm[0] - m.half_len_cm[0], m.center_ct_cm[1] - m.half_len_cm[1], m.center_ct_cm[2] - m.half_len_cm[2],
                            m.center_ct_cm[0] + m.half_len_cm[0], m.center_ct_cm[1] + m.half_len_cm[1], m.center_ct_cm[2] + m.half_len_cm[2],
                            tin, tout) && tin > 1e-5f) {
            d_min = fmin(d_min, tin);
        }
    }
    return d_min;
}

inline void nudge_out_of_magnet(BeamlineMagnet m, float ux, float uy, float uz, float d_ex,
                                thread float& px, thread float& py, thread float& pz) {
    float nudge = (d_ex < 1e-4f) ? 2e-3f : 1e-3f;
    px += ux * nudge; py += uy * nudge; pz += uz * nudge;
    if (point_in_magnet(m, px, py, pz)) {
        float dx_m = m.half_len_cm[0] - fabs(px - m.center_ct_cm[0]);
        float dy_m = m.half_len_cm[1] - fabs(py - m.center_ct_cm[1]);
        float dz_m = m.half_len_cm[2] - fabs(pz - m.center_ct_cm[2]);
        if (dx_m <= dy_m && dx_m <= dz_m) px += (px >= m.center_ct_cm[0] ? 2e-3f : -2e-3f);
        else if (dy_m <= dz_m)            py += (py >= m.center_ct_cm[1] ? 2e-3f : -2e-3f);
        else                              pz += (pz >= m.center_ct_cm[2] ? 2e-3f : -2e-3f);
    }
}

inline void lorentz_deriv(BeamlineMagnet m, float kappa, float rx, float ry, float rz,
                          float vx, float vy, float vz,
                          thread float& dux, thread float& duy, thread float& duz) {
    float bx, by, bz;
    eval_magnet_B(m, rx, ry, rz, bx, by, bz);
    dux = kappa * (vy * bz - vz * by);
    duy = kappa * (vz * bx - vx * bz);
    duz = kappa * (vx * by - vy * bx);
}

inline void renorm3(thread float& vx, thread float& vy, thread float& vz) {
    float inv = rsqrt(fmax(vx * vx + vy * vy + vz * vz, 1e-24f));
    vx *= inv; vy *= inv; vz *= inv;
}

inline void rk4_lorentz_step(BeamlineMagnet m, float kappa, float ds,
                             thread float& px, thread float& py, thread float& pz,
                             thread float& ux, thread float& uy, thread float& uz) {
    float k1x, k1y, k1z;
    lorentz_deriv(m, kappa, px, py, pz, ux, uy, uz, k1x, k1y, k1z);

    float r2x = px + 0.5f * ds * ux, r2y = py + 0.5f * ds * uy, r2z = pz + 0.5f * ds * uz;
    float u2x = ux + 0.5f * ds * k1x, u2y = uy + 0.5f * ds * k1y, u2z = uz + 0.5f * ds * k1z;
    renorm3(u2x, u2y, u2z);
    float k2x, k2y, k2z;
    lorentz_deriv(m, kappa, r2x, r2y, r2z, u2x, u2y, u2z, k2x, k2y, k2z);

    float r3x = px + 0.5f * ds * u2x, r3y = py + 0.5f * ds * u2y, r3z = pz + 0.5f * ds * u2z;
    float u3x = ux + 0.5f * ds * k2x, u3y = uy + 0.5f * ds * k2y, u3z = uz + 0.5f * ds * k2z;
    renorm3(u3x, u3y, u3z);
    float k3x, k3y, k3z;
    lorentz_deriv(m, kappa, r3x, r3y, r3z, u3x, u3y, u3z, k3x, k3y, k3z);

    float r4x = px + ds * u3x, r4y = py + ds * u3y, r4z = pz + ds * u3z;
    float u4x = ux + ds * k3x, u4y = uy + ds * k3y, u4z = uz + ds * k3z;
    renorm3(u4x, u4y, u4z);
    float k4x, k4y, k4z;
    lorentz_deriv(m, kappa, r4x, r4y, r4z, u4x, u4y, u4z, k4x, k4y, k4z);

    float c6 = ds * (1.0f / 6.0f);
    px += c6 * (ux + 2.0f * u2x + 2.0f * u3x + u4x);
    py += c6 * (uy + 2.0f * u2y + 2.0f * u3y + u4y);
    pz += c6 * (uz + 2.0f * u2z + 2.0f * u3z + u4z);
    ux += c6 * (k1x + 2.0f * k2x + 2.0f * k3x + k4x);
    uy += c6 * (k1y + 2.0f * k2y + 2.0f * k3y + k4y);
    uz += c6 * (k1z + 2.0f * k2z + 2.0f * k3z + k4z);
    renorm3(ux, uy, uz);
}

// Hardware M4 RT-core point-in-solid query with XY-orthogonal grazing fallback
inline int locate_solid_metal(
    primitive_acceleration_structure accel,
    device const BeamlineTriMeta* tri_meta,
    constant MetalParams& P,
    float px, float py, float pz) {
    if (px < P.bl_bbox_min[0] || px > P.bl_bbox_max[0] ||
        py < P.bl_bbox_min[1] || py > P.bl_bbox_max[1] ||
        pz < P.bl_bbox_min[2] || pz > P.bl_bbox_max[2]) {
        return -1;
    }

    const float px_dir[2] = { 0.37139068f, -0.55708601f };
    const float py_dir[2] = { 0.55708601f,  0.37139068f };
    const float pz_dir[2] = { 0.74278135f,  0.74278135f };

    intersection_params ip;
    ip.assume_geometry_type(geometry_type::triangle);
    ip.force_opacity(forced_opacity::non_opaque);
    ip.set_triangle_cull_mode(triangle_cull_mode::none);
    ip.accept_any_intersection(false);

    intersection_query<triangle_data> iq;

    for (int pass = 0; pass < 2; ++pass) {
        float dx = px_dir[pass], dy = py_dir[pass], dz = pz_dir[pass];
        float tx_max = (dx > 0.0f) ? ((P.bl_bbox_max[0] - px) / dx) : ((P.bl_bbox_min[0] - px) / dx);
        float ty_max = (dy > 0.0f) ? ((P.bl_bbox_max[1] - py) / dy) : ((P.bl_bbox_min[1] - py) / dy);
        float tz_max = (dz > 0.0f) ? ((P.bl_bbox_max[2] - pz) / dz) : ((P.bl_bbox_min[2] - pz) / dz);
        float max_t = fmin(tx_max, fmin(ty_max, tz_max)) + 1e-2f;
        if (max_t <= 1e-6f) return -1;

        int hit_sid[12];
        float hit_min_t[12];
        int hit_is_back[12];
        int n_hit_solids = 0;
        bool had_grazing = false;

        ray r;
        r.origin = float3(px, py, pz);
        r.direction = float3(dx, dy, dz);
        r.min_distance = 1e-6f;
        r.max_distance = max_t;
        iq.reset(r, accel, ip);
        for (int iter = 0; iter < 128 && iq.next(); ++iter) {
            if (iq.get_candidate_intersection_type() != intersection_type::triangle) continue;
            uint prim_id = iq.get_candidate_primitive_id();
            float hit_t = iq.get_candidate_triangle_distance();
            BeamlineTriMeta meta = tri_meta[prim_id];
            float ndotd = meta.nx * dx + meta.ny * dy + meta.nz * dz;
            if (fabs(ndotd) < 0.12f) {
                if (pass == 0) { had_grazing = true; break; }
                if (fabs(ndotd) < 1e-6f) continue;
            }

            int sid = static_cast<int>(meta.solid_id);
            int is_back = (ndotd > 0.0f) ? 1 : 0;
            int slot = -1;
            for (int k = 0; k < n_hit_solids; ++k) {
                if (hit_sid[k] == sid) { slot = k; break; }
            }
            if (slot >= 0) {
                if (hit_t < hit_min_t[slot]) {
                    hit_min_t[slot] = hit_t;
                    hit_is_back[slot] = is_back;
                }
            } else if (n_hit_solids < 12) {
                hit_sid[n_hit_solids] = sid;
                hit_min_t[n_hit_solids] = hit_t;
                hit_is_back[n_hit_solids] = is_back;
                ++n_hit_solids;
            }
        }
        if (had_grazing) continue;

        int best_solid = -1;
        float best_depth = -1.0f;
        for (int k = 0; k < n_hit_solids; ++k) {
            if (hit_is_back[k] && hit_min_t[k] > best_depth) {
                best_depth = hit_min_t[k];
                best_solid = hit_sid[k];
            }
        }
        return best_solid;
    }
    return -1;
}

inline void push_across_hit(BeamlineTriMeta meta, float ux, float uy, float uz, float hit_t,
                            thread float& px, thread float& py, thread float& pz) {
    float ndotu = meta.nx * ux + meta.ny * uy + meta.nz * uz;
    float sgn_n = (ndotu >= 0.0f) ? 1.0f : -1.0f;
    float eps_n = (fabs(meta.nz) > 0.5f) ? 3e-4f : 5e-5f;
    px += ux * hit_t + (sgn_n * eps_n) * meta.nx;
    py += uy * hit_t + (sgn_n * eps_n) * meta.ny;
    pz += uz * hit_t + (sgn_n * eps_n) * meta.nz;
}

// ============================================================================
// Primary TOPAS Beam Sampler (Exact Marsaglia + Spectrum)
// ============================================================================

inline void sample_beam_primary(
    device const BeamSpec& b, thread Pcg32& rng,
    thread float& px, thread float& py, thread float& pz,
    thread float& ux, thread float& uy, thread float& uz,
    thread float& energy_mev) {

    float lx = 0.0f, ly = 0.0f;
    if (b.pos_dist == POS_FLAT || b.pos_dist == POS_GAUSSIAN) {
        for (int tries = 0; tries < 256; ++tries) {
            if (b.pos_dist == POS_FLAT) {
                lx = (2.0f * pcg_uniform(rng) - 1.0f) * b.pos_cutoff_x_cm;
                ly = (2.0f * pcg_uniform(rng) - 1.0f) * b.pos_cutoff_y_cm;
            } else {
                float g0, g1;
                pcg_gauss2(rng, g0, g1);
                lx = g0 * b.pos_spread_x_cm;
                ly = g1 * b.pos_spread_y_cm;
            }
            if (b.pos_shape == SHAPE_ELLIPSE) {
                float rx = lx / b.pos_cutoff_x_cm;
                float ry = ly / b.pos_cutoff_y_cm;
                if (rx * rx + ry * ry < 1.0f) break;
            } else {
                if (fabs(lx) < b.pos_cutoff_x_cm && fabs(ly) < b.pos_cutoff_y_cm) break;
            }
        }
    }

    float ldx = 0.0f, ldy = 0.0f, ldz = 1.0f;
    if (b.ang_dist == ANG_FLAT || b.ang_dist == ANG_GAUSSIAN) {
        float mx = 0.0f, my = 0.0f;
        for (int tries = 0; tries < 256; ++tries) {
            if (b.ang_dist == ANG_FLAT) {
                mx = (2.0f * pcg_uniform(rng) - 1.0f) * b.marsaglia_cutoff_x;
                my = (2.0f * pcg_uniform(rng) - 1.0f) * b.marsaglia_cutoff_y;
            } else {
                float g0, g1;
                pcg_gauss2(rng, g0, g1);
                mx = g0 * b.marsaglia_spread_x;
                my = g1 * b.marsaglia_spread_y;
            }
            float rx = mx / b.marsaglia_cutoff_x;
            float ry = my / b.marsaglia_cutoff_y;
            if (rx * rx + ry * ry <= 1.0f) break;
        }
        float r2 = mx * mx + my * my;
        float tmp = sqrt(fmax(0.0f, 1.0f - r2));
        ldx = 2.0f * mx * tmp;
        ldy = 2.0f * my * tmp;
        ldz = 1.0f - 2.0f * r2;
    }

    px = b.rot_beam_to_ct[0] * lx + b.rot_beam_to_ct[1] * ly + b.origin_ct_cm[0];
    py = b.rot_beam_to_ct[3] * lx + b.rot_beam_to_ct[4] * ly + b.origin_ct_cm[1];
    pz = b.rot_beam_to_ct[6] * lx + b.rot_beam_to_ct[7] * ly + b.origin_ct_cm[2];

    ux = b.rot_beam_to_ct[0] * ldx + b.rot_beam_to_ct[1] * ldy + b.rot_beam_to_ct[2] * ldz;
    uy = b.rot_beam_to_ct[3] * ldx + b.rot_beam_to_ct[4] * ldy + b.rot_beam_to_ct[5] * ldz;
    uz = b.rot_beam_to_ct[6] * ldx + b.rot_beam_to_ct[7] * ldy + b.rot_beam_to_ct[8] * ldz;
    renorm3(ux, uy, uz);

    if (b.spec_type == SPEC_CONTINUOUS && b.n_spec_bins >= 2u) {
        int nb = static_cast<int>(b.n_spec_bins);
        float target = pcg_uniform(rng) * b.spec_cdf[nb - 1];
        int lo = 0, hi = nb - 2;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (b.spec_cdf[mid] <= target) lo = mid;
            else hi = mid - 1;
        }
        float e = b.spec_e_mev[lo];
        float slope = b.spec_slope[lo];
        float wj = b.spec_w[lo];
        if (fabs(slope) > 1e-12f) {
            float bv = wj / slope;
            float cv = 2.0f * (target - b.spec_cdf[lo]) / slope;
            float delta = fmax(0.0f, bv * bv + cv);
            e += ((slope < 0.0f) ? -1.0f : 1.0f) * sqrt(delta) - bv;
        } else if (wj > 0.0f) {
            e += (target - b.spec_cdf[lo]) / wj;
        }
        energy_mev = fmax(e, 0.001f);
    } else if (b.spec_type == SPEC_DISCRETE && b.n_spec_bins >= 1u) {
        float u = pcg_uniform(rng);
        int lo = 0, hi = static_cast<int>(b.n_spec_bins) - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (b.spec_cdf[mid] < u) lo = mid + 1;
            else hi = mid;
        }
        energy_mev = b.spec_e_mev[lo];
    } else {
        float e = b.mono_energy_mev;
        if (b.mono_energy_spread_mev > 0.0f) {
            float g0, g1;
            pcg_gauss2(rng, g0, g1);
            e = fmax(0.001f, e + g0 * b.mono_energy_spread_mev);
        }
        energy_mev = e;
    }
}

// ============================================================================
// Queue Helper & Photon Interaction Samplers
// ============================================================================

inline void push_ct_particle(
    device PhspParticle* dst, device atomic_uint* cnt, uint cap,
    float px, float py, float pz, float ux, float uy, float uz, float e_mev, float weight_tag,
    device atomic_uint* audit, int enable_audit) {
    uint slot = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
    if (slot < cap) {
        dst[slot] = {px, py, pz, ux, uy, uz, e_mev, weight_tag};
    } else {
        audit_add(audit, enable_audit, AUDIT_DROPPED, e_mev * fabs(weight_tag));
    }
}

inline void sample_compton(
    device const float* phys, constant MetalParams& P, int mat, float e_mev, thread Pcg32& rng,
    thread float& e_prime, thread float& cos_theta) {
    float k = e_mev / ME_MEV;
    float eps_min = 1.0f / (1.0f + 2.0f * k);
    float ln_inv_eps_min = -log(eps_min);
    float alpha1 = ln_inv_eps_min;
    float alpha2 = 0.5f * (1.0f - eps_min * eps_min);
    float p1 = alpha1 / (alpha1 + alpha2);

    float eps = 1.0f;
    cos_theta = 1.0f;
    for (int tries = 0; tries < 64; ++tries) {
        if (pcg_uniform(rng) < p1) {
            eps = exp(-pcg_uniform(rng) * ln_inv_eps_min);
        } else {
            eps = sqrt(eps_min * eps_min + pcg_uniform(rng) * (1.0f - eps_min * eps_min));
        }
        float t = (1.0f - eps) / (k * eps);
        float sin2_t = t * (2.0f - t);
        if (sin2_t < 0.0f) continue;
        float g_kn = 1.0f - (eps * sin2_t) / (1.0f + eps * eps);
        if (pcg_uniform(rng) > g_kn) continue;
        cos_theta = 1.0f - t;
        float q_inv_cm = e_mev * INV_HC_MEV_CM * sqrt(fmax(0.0f, 0.5f * t));
        float sf = lookup_q(phys, P.off_sf_norm, P, mat, q_inv_cm);
        if (pcg_uniform(rng) <= sf) {
            e_prime = e_mev * eps;
            return;
        }
    }
    e_prime = e_mev * eps;
}

inline float sample_rayleigh(
    device const float* phys, constant MetalParams& P, int mat, float e_mev, thread Pcg32& rng) {
    float q_max = e_mev * INV_HC_MEV_CM;
    float u0 = fmin(1.0f, (3.0e8f / fmax(q_max, 1.0f)) * (3.0e8f / fmax(q_max, 1.0f)));
    float ff2_u0 = lookup_q(phys, P.off_ff2_norm, P, mat, q_max * sqrt(u0));
    float tail_h = clamp(ff2_u0 * 1.05f, 1e-4f, 1.0f);
    float p_head = u0 / (u0 + (1.0f - u0) * tail_h);

    for (int tries = 0; tries < 64; ++tries) {
        float u, env_val;
        if (pcg_uniform(rng) < p_head) {
            u = pcg_uniform(rng) * u0;
            env_val = 1.0f;
        } else {
            u = u0 + pcg_uniform(rng) * (1.0f - u0);
            env_val = tail_h;
        }
        float cos_t = 1.0f - 2.0f * u;
        float ff2 = lookup_q(phys, P.off_ff2_norm, P, mat, q_max * sqrt(fmax(0.0f, u)));
        if (pcg_uniform(rng) * env_val <= 0.5f * (1.0f + cos_t * cos_t) * ff2) {
            return cos_t;
        }
    }
    return 1.0f;
}

// ============================================================================
// CT Electron & Photon Transport Functions
// ============================================================================

struct ParticleState {
    float px, py, pz;
    float ux, uy, uz;
    float e_mev;
    int is_pos;
};

inline void transport_ct_electron(
    constant MetalParams& P,
    device const float* phys,
    device const uchar* ct_mat,
    device const float* ct_rho,
    device atomic_float* edep,
    device atomic_uint* audit,
    device atomic_uint* dbuf,
    thread Pcg32& rng,
    float init_px, float init_py, float init_pz,
    float init_ux, float init_uy, float init_uz,
    float init_e_mev, float weight, int init_is_pos,
    bool enable_sec,
    device PhspParticle* ct_g_out, device atomic_uint* ct_g_cnt, uint ct_g_cap) {

    ParticleState estack[16];
    int esp = 0;
    estack[esp++] = {init_px, init_py, init_pz, init_ux, init_uy, init_uz, init_e_mev, init_is_pos};
    float local_dep = 0.0f;

    while (esp > 0) {
        ParticleState cur = estack[--esp];
        float px = cur.px, py = cur.py, pz = cur.pz;
        float ux = cur.ux, uy = cur.uy, uz = cur.uz;
        df64 e_d = df_make(cur.e_mev);
        int is_pos = cur.is_pos;

        int ix = static_cast<int>(px * P.inv_dx);
        int iy = static_cast<int>(py * P.inv_dy);
        int iz = static_cast<int>(pz * P.inv_dz);

        int max_steps = enable_sec ? 4096 : 512;
        bool finished = false;
        for (int step = 0; step < max_steps; ++step) {
            float e_mev = df_val(e_d);
            if (ix < 0 || ix >= P.nx || iy < 0 || iy >= P.ny || iz < 0 || iz >= P.nz) {
                audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight);
                finished = true;
                break;
            }
            int vidx = (iz * P.ny + iy) * P.nx + ix;
            if (e_mev <= P.e_cut_mev) {
                atomic_add_f32(&edep[vidx], e_mev * weight);
                local_dep += e_mev * weight;
                if (enable_sec && is_pos && ct_g_out != nullptr) {
                    audit_add(audit, P.enable_audit, AUDIT_MASS_NET, -2.0f * ME_MEV * weight);
                    float ct_a = 2.0f * pcg_uniform(rng) - 1.0f;
                    float st_a = sqrt(fmax(0.0f, 1.0f - ct_a * ct_a));
                    float cp_a; float sp_a = sincos(TWO_PI_F * pcg_uniform(rng), cp_a);
                    float gx = st_a * cp_a, gy = st_a * sp_a, gz = ct_a;
                    push_ct_particle(ct_g_out, ct_g_cnt, ct_g_cap, px, py, pz,  gx,  gy,  gz, ME_MEV, weight, audit, P.enable_audit);
                    push_ct_particle(ct_g_out, ct_g_cnt, ct_g_cap, px, py, pz, -gx, -gy, -gz, ME_MEV, weight, audit, P.enable_audit);
                }
                finished = true;
                break;
            }

            int mat = static_cast<int>(ct_mat[vidx]);
            float rho = ct_rho[vidx];
            float log_e = log(fmax(e_mev, P.e_min));
            float range_cm = lookup_e(phys, P.off_e_range, P, mat, log_e) / rho;
            if (range_cm < 0.0005f) {
                atomic_add_f32(&edep[vidx], e_mev * weight);
                local_dep += e_mev * weight;
                if (enable_sec && is_pos && ct_g_out != nullptr) {
                    audit_add(audit, P.enable_audit, AUDIT_MASS_NET, -2.0f * ME_MEV * weight);
                    float ct_a = 2.0f * pcg_uniform(rng) - 1.0f;
                    float st_a = sqrt(fmax(0.0f, 1.0f - ct_a * ct_a));
                    float cp_a; float sp_a = sincos(TWO_PI_F * pcg_uniform(rng), cp_a);
                    float gx = st_a * cp_a, gy = st_a * sp_a, gz = ct_a;
                    push_ct_particle(ct_g_out, ct_g_cnt, ct_g_cap, px, py, pz,  gx,  gy,  gz, ME_MEV, weight, audit, P.enable_audit);
                    push_ct_particle(ct_g_out, ct_g_cnt, ct_g_cap, px, py, pz, -gx, -gy, -gz, ME_MEV, weight, audit, P.enable_audit);
                }
                finished = true;
                break;
            }

            float dedx_r = enable_sec
                ? (lookup_e(phys, P.off_e_dedx_r, P, mat, log_e) * rho)
                : (fmax(lookup_e(phys, P.off_e_dedx_tot, P, mat, log_e) - lookup_e(phys, P.off_e_dedx_rad, P, mat, log_e), 1e-6f) * rho);
            float sig_ioni = (enable_sec && e_mev > 2.0f * P.delta_cut_mev)
                           ? (lookup_e(phys, P.off_e_sigma_ioni, P, mat, log_e) * rho) : 0.0f;
            float sig_brem = (enable_sec && e_mev > P.delta_cut_mev)
                           ? (lookup_e(phys, P.off_e_sigma_brem, P, mat, log_e) * rho) : 0.0f;
            float sig_disc = sig_ioni + sig_brem;
            float inv_l1 = lookup_e(phys, P.off_e_inv_lambda1, P, mat, log_e) * rho;

            float tx = (ux > 1e-12f) ? (((ix + 1) * P.dx - px) / ux)
                     : ((ux < -1e-12f) ? ((ix * P.dx - px) / ux) : 1e30f);
            float ty = (uy > 1e-12f) ? (((iy + 1) * P.dy - py) / uy)
                     : ((uy < -1e-12f) ? ((iy * P.dy - py) / uy) : 1e30f);
            float tz = (uz > 1e-12f) ? (((iz + 1) * P.dz - pz) / uz)
                     : ((uz < -1e-12f) ? ((iz * P.dz - pz) / uz) : 1e30f);
            tx = fmax(tx, 0.0f); ty = fmax(ty, 0.0f); tz = fmax(tz, 0.0f);
            float d_bound = fmin(tx, fmin(ty, tz));

            float s_vox_cap = fmax(0.05f, fmin(P.dx, fmin(P.dy, P.dz)));
            float s_max = fmin(0.25f * range_cm, fmin(0.20f * e_mev / fmax(dedx_r, 1e-6f), s_vox_cap));
            if (inv_l1 > 1e-4f) s_max = fmin(s_max, 0.25f / inv_l1);
            float s_disc = (enable_sec && sig_disc > 1e-12f) ? (-log(pcg_uniform(rng)) / sig_disc) : 1e30f;

            float ds = fmin(d_bound, fmin(s_max, s_disc));
            bool hit_disc = (enable_sec && s_disc < d_bound && s_disc < s_max);
            bool hit_bound = (!hit_disc && d_bound <= s_max);

            float de_est = fmin(e_mev, dedx_r * ds);
            float e_mid = fmax(e_mev - 0.5f * de_est, P.e_min);
            float log_em = log(e_mid);
            float dedx_mid = enable_sec
                ? (lookup_e(phys, P.off_e_dedx_r, P, mat, log_em) * rho)
                : (fmax(lookup_e(phys, P.off_e_dedx_tot, P, mat, log_em) - lookup_e(phys, P.off_e_dedx_rad, P, mat, log_em), 1e-6f) * rho);
            float de = fmin(e_mev, dedx_mid * ds);

            atomic_add_f32(&edep[vidx], de * weight);
            local_dep += de * weight;
            e_d = df_sub(e_d, de);
            e_mev = df_val(e_d);

            float ox = px, oy = py, oz = pz;
            px += ux * ds; py += uy * ds; pz += uz * ds;
            diag_record_segment(dbuf, P, ox, oy, oz, px, py, pz, false, e_mev, true, weight);

            if (hit_bound) {
                if (tx <= ty && tx <= tz) ix += (ux > 0.0f) ? 1 : -1;
                else if (ty <= tz)        iy += (uy > 0.0f) ? 1 : -1;
                else                      iz += (uz > 0.0f) ? 1 : -1;
            }

            if (e_mev <= P.e_cut_mev) {
                if (ix >= 0 && ix < P.nx && iy >= 0 && iy < P.ny && iz >= 0 && iz < P.nz) {
                    atomic_add_f32(&edep[(iz * P.ny + iy) * P.nx + ix], e_mev * weight);
                    local_dep += e_mev * weight;
                    if (enable_sec && is_pos && ct_g_out != nullptr) {
                        audit_add(audit, P.enable_audit, AUDIT_MASS_NET, -2.0f * ME_MEV * weight);
                        float ct_a = 2.0f * pcg_uniform(rng) - 1.0f;
                        float st_a = sqrt(fmax(0.0f, 1.0f - ct_a * ct_a));
                        float cp_a; float sp_a = sincos(TWO_PI_F * pcg_uniform(rng), cp_a);
                        float gx = st_a * cp_a, gy = st_a * sp_a, gz = ct_a;
                        push_ct_particle(ct_g_out, ct_g_cnt, ct_g_cap, px, py, pz,  gx,  gy,  gz, ME_MEV, weight, audit, P.enable_audit);
                        push_ct_particle(ct_g_out, ct_g_cnt, ct_g_cap, px, py, pz, -gx, -gy, -gz, ME_MEV, weight, audit, P.enable_audit);
                    }
                } else {
                    audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight);
                }
                finished = true;
                break;
            }

            float inv_l1_mid = lookup_e(phys, P.off_e_inv_lambda1, P, mat, log_em) * rho;
            if (enable_sec) {
                apply_msc_electron(phys, P, mat, ux, uy, uz, ds, rho, inv_l1_mid, e_mid, true, rng);
            } else {
                apply_msc_vmf(ux, uy, uz, ds * inv_l1_mid, rng);
            }

            if (enable_sec && hit_disc) {
                if (pcg_uniform(rng) * sig_disc < sig_ioni && e_mev > 2.0f * P.delta_cut_mev) {
                    float eps_min = P.delta_cut_mev / e_mev;
                    float gamma_r = 1.0f + e_mev / ME_MEV;
                    float gf = (gamma_r - 1.0f) / gamma_r;
                    float gf2 = gf * gf;
                    float c2 = (2.0f * gamma_r - 1.0f) / (gamma_r * gamma_r);
                    float g_max = 1.0f + 1.25f * gf2;
                    float eps = eps_min;
                    for (int tries = 0; tries < 32; ++tries) {
                        eps = eps_min / (1.0f - pcg_uniform(rng) * (1.0f - 2.0f * eps_min));
                        float r_e = eps / (1.0f - eps);
                        if (pcg_uniform(rng) * g_max <= (1.0f - c2 * r_e + r_e * r_e + gf2 * eps * eps)) break;
                    }
                    float t_delta = eps * e_mev;
                    df64 e_prim_d = df_sub(e_d, t_delta);
                    float e_prim = fmax(0.0f, df_val(e_prim_d));
                    float cos_td = sqrt(fmin(1.0f, (t_delta * (e_mev + 2.0f * ME_MEV)) / fmax(e_mev * (t_delta + 2.0f * ME_MEV), 1e-12f)));
                    float primary_s2 = clamp(2.0f * ME_MEV * t_delta / fmax(e_mev * (e_prim + 2.0f * ME_MEV), 1e-12f), 0.0f, 1.0f);
                    float phi = TWO_PI_F * pcg_uniform(rng);
                    float dx = ux, dy = uy, dz = uz;
                    rotate_dir(dx, dy, dz, cos_td, phi);
                    rotate_dir_omc(ux, uy, uz, primary_s2 / (1.0f + sqrt(1.0f - primary_s2)), phi + PI_F);
                    if (esp < 16) {
                        estack[esp++] = {px, py, pz, ux, uy, uz, e_prim, is_pos};
                        ux = dx; uy = dy; uz = dz;
                        e_d = df_make(t_delta);
                        is_pos = 0;
                    } else {
                        e_d = e_prim_d;
                        atomic_add_f32(&edep[vidx], t_delta * weight);
                        local_dep += t_delta * weight;
                    }
                } else if (e_mev > P.delta_cut_mev) {
                    float k = sample_brem_photon(phys, P, mat, e_mev, rng);
                    e_d = df_sub(e_d, k);
                    if (k > P.e_min && ct_g_out != nullptr) {
                        float gamma_r = 1.0f + e_mev / ME_MEV;
                        float u_b = pcg_uniform(rng);
                        float theta_b = sqrt(u_b / fmax(1.0f - u_b, 1e-4f)) / gamma_r;
                        float bx = ux, by = uy, bz = uz;
                        rotate_dir(bx, by, bz, (theta_b < PI_F) ? cos(theta_b) : -1.0f, TWO_PI_F * pcg_uniform(rng));
                        push_ct_particle(ct_g_out, ct_g_cnt, ct_g_cap, px, py, pz, bx, by, bz, k, weight, audit, P.enable_audit);
                    } else if (k > 0.0f) {
                        atomic_add_f32(&edep[vidx], k * weight);
                        local_dep += k * weight;
                    }
                }
            }
        }
        if (!finished) {
            audit_add(audit, P.enable_audit, AUDIT_DROPPED, df_val(e_d) * weight);
        }
    }
    audit_add(audit, P.enable_audit, AUDIT_DEP_CT, local_dep);
}

inline void transport_ct_photon(
    constant MetalParams& P,
    device const float* phys,
    device const uchar* ct_mat,
    device const float* ct_rho,
    device const float* block_sigma_max,
    device atomic_float* edep,
    device atomic_uint* audit,
    device atomic_uint* dbuf,
    thread Pcg32& rng,
    float px, float py, float pz,
    float ux, float uy, float uz,
    float e_mev, float weight,
    device PhspParticle* ct_e_out, device atomic_uint* ct_e_cnt, uint ct_e_cap) {

    float log_e = log(fmax(e_mev, P.e_min));
    int ec = clamp(static_cast<int>((log_e - P.log_e_min) * P.inv_dlog_ec), 0, N_COARSE_E - 1);
    int bix = min(P.bnx - 1, max(0, static_cast<int>(px / P.bdx)));
    int biy = min(P.bny - 1, max(0, static_cast<int>(py / P.bdy)));
    int biz = min(P.bnz - 1, max(0, static_cast<int>(pz / P.bdz)));

    float local_dep = 0.0f;
    bool terminated = false;

    for (int step = 0; step < 8192; ++step) {
        if (bix < 0 || bix >= P.bnx || biy < 0 || biy >= P.bny || biz < 0 || biz >= P.bnz) {
            audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight);
            terminated = true;
            break;
        }
        int bidx = (biz * P.bny + biy) * P.bnx + bix;
        float sigma_maj = block_sigma_max[bidx * N_COARSE_E + ec];

        float bx_lim = (ux > 0.0f) ? fmin((bix + 1) * P.bdx, P.lx) : (bix * P.bdx);
        float by_lim = (uy > 0.0f) ? fmin((biy + 1) * P.bdy, P.ly) : (biy * P.bdy);
        float bz_lim = (uz > 0.0f) ? fmin((biz + 1) * P.bdz, P.lz) : (biz * P.bdz);

        float tx = (fabs(ux) > 1e-12f) ? fmax(0.0f, (bx_lim - px) / ux) : 1e30f;
        float ty = (fabs(uy) > 1e-12f) ? fmax(0.0f, (by_lim - py) / uy) : 1e30f;
        float tz = (fabs(uz) > 1e-12f) ? fmax(0.0f, (bz_lim - pz) / uz) : 1e30f;
        float d_block = fmin(tx, fmin(ty, tz));
        float s_free = (sigma_maj > 1e-12f) ? (-log(pcg_uniform(rng)) / sigma_maj) : 1e30f;

        if (s_free >= d_block) {
            float ox = px, oy = py, oz = pz;
            px += ux * d_block; py += uy * d_block; pz += uz * d_block;
            diag_record_segment(dbuf, P, ox, oy, oz, px, py, pz, true, e_mev, true, weight);
            if (tx <= ty && tx <= tz) {
                if (ux > 0.0f) { if (bx_lim >= P.lx) { audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight); terminated = true; break; } bix += 1; }
                else bix -= 1;
            } else if (ty <= tz) {
                if (uy > 0.0f) { if (by_lim >= P.ly) { audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight); terminated = true; break; } biy += 1; }
                else biy -= 1;
            } else {
                if (uz > 0.0f) { if (bz_lim >= P.lz) { audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight); terminated = true; break; } biz += 1; }
                else biz -= 1;
            }
            continue;
        }

        float ox_i = px, oy_i = py, oz_i = pz;
        px += ux * s_free; py += uy * s_free; pz += uz * s_free;
        diag_record_segment(dbuf, P, ox_i, oy_i, oz_i, px, py, pz, true, e_mev, true, weight);

        if (px < 0.0f || px >= P.lx || py < 0.0f || py >= P.ly || pz < 0.0f || pz >= P.lz) {
            audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight);
            terminated = true;
            break;
        }
        int ix = min(P.nx - 1, max(0, static_cast<int>(px * P.inv_dx)));
        int iy = min(P.ny - 1, max(0, static_cast<int>(py * P.inv_dy)));
        int iz = min(P.nz - 1, max(0, static_cast<int>(pz * P.inv_dz)));
        int vidx = (iz * P.ny + iy) * P.nx + ix;
        int mat = static_cast<int>(ct_mat[vidx]);
        float rho = ct_rho[vidx];

        float s_pe   = lookup_e(phys, P.off_mu_pe,   P, mat, log_e) * rho;
        float s_comp = lookup_e(phys, P.off_mu_comp, P, mat, log_e) * rho;
        float s_rayl = lookup_e(phys, P.off_mu_rayl, P, mat, log_e) * rho;
        float s_pair = (e_mev > 1.022f) ? (lookup_e(phys, P.off_mu_pair, P, mat, log_e) * rho) : 0.0f;
        float s_tot  = s_pe + s_comp + s_rayl + s_pair;

        float r = pcg_uniform(rng) * sigma_maj;
        if (r >= s_tot) continue; // Woodcock null collision

        if (r < s_pe) {
            if (P.enable_electron_transport && e_mev > P.e_cut_mev) {
                float ex = ux, ey = uy, ez = uz;
                rotate_dir(ex, ey, ez, 2.0f * pcg_uniform(rng) - 1.0f, TWO_PI_F * pcg_uniform(rng));
                if (ct_e_out != nullptr) {
                    push_ct_particle(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, ex, ey, ez, e_mev, weight, audit, P.enable_audit);
                } else {
                    transport_ct_electron(P, phys, ct_mat, ct_rho, edep, audit, dbuf, rng,
                                          px, py, pz, ex, ey, ez, e_mev, weight, 0, false, nullptr, nullptr, 0u);
                }
            } else {
                atomic_add_f32(&edep[vidx], e_mev * weight);
                local_dep += e_mev * weight;
            }
            terminated = true;
            break;
        } else if (r < s_pe + s_comp) {
            float e_prime, cos_t;
            sample_compton(phys, P, mat, e_mev, rng, e_prime, cos_t);
            float e_rec = fmax(0.0f, e_mev - e_prime);
            float oux = ux, ouy = uy, ouz = uz;
            rotate_dir(ux, uy, uz, cos_t, TWO_PI_F * pcg_uniform(rng));
            if (P.enable_electron_transport && e_rec > P.e_cut_mev) {
                float rex = e_mev * oux - e_prime * ux;
                float rey = e_mev * ouy - e_prime * uy;
                float rez = e_mev * ouz - e_prime * uz;
                float r2 = rex * rex + rey * rey + rez * rez;
                if (r2 > 1e-18f) { float ir = rsqrt(r2); rex *= ir; rey *= ir; rez *= ir; }
                else { rex = oux; rey = ouy; rez = ouz; }
                if (ct_e_out != nullptr) {
                    push_ct_particle(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, rex, rey, rez, e_rec, weight, audit, P.enable_audit);
                } else {
                    transport_ct_electron(P, phys, ct_mat, ct_rho, edep, audit, dbuf, rng,
                                          px, py, pz, rex, rey, rez, e_rec, weight, 0, false, nullptr, nullptr, 0u);
                }
            } else {
                atomic_add_f32(&edep[vidx], e_rec * weight);
                local_dep += e_rec * weight;
            }
            e_mev = e_prime;
            if (e_mev <= P.e_min) {
                atomic_add_f32(&edep[vidx], e_mev * weight);
                local_dep += e_mev * weight;
                terminated = true;
                break;
            }
            log_e = log(e_mev);
            ec = clamp(static_cast<int>((log_e - P.log_e_min) * P.inv_dlog_ec), 0, N_COARSE_E - 1);
        } else if (r < s_pe + s_comp + s_rayl) {
            rotate_dir(ux, uy, uz, sample_rayleigh(phys, P, mat, e_mev, rng), TWO_PI_F * pcg_uniform(rng));
        } else {
            float ke_tot = fmax(0.0f, e_mev - 2.0f * ME_MEV);
            audit_add(audit, P.enable_audit, AUDIT_MASS_NET, 2.0f * ME_MEV * weight);
            float x_bh = 0.5f;
            for (int tries = 0; tries < 16; ++tries) {
                x_bh = pcg_uniform(rng);
                if (pcg_uniform(rng) <= 1.0f - (4.0f / 3.0f) * x_bh * (1.0f - x_bh)) break;
            }
            float ke1 = ke_tot * x_bh, ke2 = ke_tot - ke1;
            float phi_p = TWO_PI_F * pcg_uniform(rng);
            float u1 = pcg_uniform(rng), u2 = pcg_uniform(rng);
            float th1 = sqrt(u1 / fmax(1.0f - u1, 1e-4f)) * (ME_MEV / (ke1 + ME_MEV));
            float th2 = sqrt(u2 / fmax(1.0f - u2, 1e-4f)) * (ME_MEV / (ke2 + ME_MEV));
            float e1x = ux, e1y = uy, e1z = uz, e2x = ux, e2y = uy, e2z = uz;
            rotate_dir(e1x, e1y, e1z, (th1 < PI_F) ? cos(th1) : -1.0f, phi_p);
            rotate_dir(e2x, e2y, e2z, (th2 < PI_F) ? cos(th2) : -1.0f, phi_p + PI_F);

            if (P.enable_electron_transport && ct_e_out != nullptr) {
                if (ke1 > P.e_cut_mev) push_ct_particle(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, e1x, e1y, e1z, ke1, weight, audit, P.enable_audit);
                else { atomic_add_f32(&edep[vidx], ke1 * weight); local_dep += ke1 * weight; }
                if (ke2 > P.e_cut_mev) {
                    push_ct_particle(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, e2x, e2y, e2z, ke2, -weight, audit, P.enable_audit);
                    terminated = true;
                    break;
                } else {
                    atomic_add_f32(&edep[vidx], ke2 * weight); local_dep += ke2 * weight;
                    audit_add(audit, P.enable_audit, AUDIT_MASS_NET, -2.0f * ME_MEV * weight);
                    e_mev = ME_MEV; weight *= 2.0f;
                    rotate_dir(ux, uy, uz, 2.0f * pcg_uniform(rng) - 1.0f, TWO_PI_F * pcg_uniform(rng));
                    log_e = log(e_mev);
                    ec = clamp(static_cast<int>((log_e - P.log_e_min) * P.inv_dlog_ec), 0, N_COARSE_E - 1);
                }
            } else {
                atomic_add_f32(&edep[vidx], ke_tot * weight); local_dep += ke_tot * weight;
                audit_add(audit, P.enable_audit, AUDIT_MASS_NET, -2.0f * ME_MEV * weight);
                e_mev = ME_MEV; weight *= 2.0f;
                rotate_dir(ux, uy, uz, 2.0f * pcg_uniform(rng) - 1.0f, TWO_PI_F * pcg_uniform(rng));
                log_e = log(e_mev);
                ec = clamp(static_cast<int>((log_e - P.log_e_min) * P.inv_dlog_ec), 0, N_COARSE_E - 1);
            }
        }
    }
    if (!terminated) audit_add(audit, P.enable_audit, AUDIT_DROPPED, e_mev * weight);
    audit_add(audit, P.enable_audit, AUDIT_DEP_CT, local_dep);
}

// ============================================================================
// Compute Kernel 1: CT Multi-Generation EM Shower Kernels (Electrons & Photons)
// ============================================================================

kernel void metal_ct_shower_electron_kernel(
    constant MetalParams& P              [[buffer(0)]],
    device const float* phys             [[buffer(1)]],
    device const uchar* ct_mat           [[buffer(2)]],
    device const float* ct_rho           [[buffer(3)]],
    device atomic_float* edep            [[buffer(4)]],
    device const PhspParticle* in_e      [[buffer(5)]],
    device PhspParticle* ct_g_out        [[buffer(6)]],
    device atomic_uint* ct_g_cnt         [[buffer(7)]],
    device atomic_uint* audit           [[buffer(8)]],
    device atomic_uint* dbuf            [[buffer(9)]],
    uint tid [[thread_position_in_grid]]) {

    if (tid >= P.count) return;
    PhspParticle p = in_e[tid];
    Pcg32 rng;
    pcg_seed(rng, P.rng_tag ^ (static_cast<ulong>(tid) * 0x9E3779B97F4A7C15UL + 13UL),
             (P.rng_tag * 0x94D049BB133111EBUL) ^ (static_cast<ulong>(tid) + 5471UL));

    int is_pos = (p.weight_tag < 0.0f) ? 1 : 0;
    transport_ct_electron(P, phys, ct_mat, ct_rho, edep, audit, dbuf, rng,
                          p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, fabs(p.weight_tag), is_pos,
                          true, ct_g_out, ct_g_cnt, P.ct_g_cap);
}

kernel void metal_ct_shower_photon_kernel(
    constant MetalParams& P              [[buffer(0)]],
    device const float* phys             [[buffer(1)]],
    device const uchar* ct_mat           [[buffer(2)]],
    device const float* ct_rho           [[buffer(3)]],
    device const float* block_sigma_max  [[buffer(4)]],
    device atomic_float* edep            [[buffer(5)]],
    device const PhspParticle* in_g      [[buffer(6)]],
    device PhspParticle* ct_e_out        [[buffer(7)]],
    device atomic_uint* ct_e_cnt         [[buffer(8)]],
    device atomic_uint* audit           [[buffer(9)]],
    device atomic_uint* dbuf            [[buffer(10)]],
    uint tid [[thread_position_in_grid]]) {

    if (tid >= P.count) return;
    PhspParticle p = in_g[tid];
    Pcg32 rng;
    pcg_seed(rng, P.rng_tag ^ (static_cast<ulong>(tid) * 0x9E3779B97F4A7C15UL + 17UL),
             (P.rng_tag * 0xBF58476D1CE4E5B9UL) ^ (static_cast<ulong>(tid) + 7919UL));

    transport_ct_photon(P, phys, ct_mat, ct_rho, block_sigma_max, edep, audit, dbuf, rng,
                        p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, fabs(p.weight_tag),
                        ct_e_out, ct_e_cnt, P.ct_e_cap);
}

// ============================================================================
// Compute Kernel 2: Pure CT / Magnet-Only EM Primary Init -> CT Shower Queues
// ============================================================================

kernel void metal_init_em_ct_kernel(
    constant MetalParams& P              [[buffer(0)]],
    device const float* phys             [[buffer(1)]],
    device const BeamSpec* beams         [[buffer(2)]],
    device const BeamlineMagnet* magnets [[buffer(3)]],
    device PhspParticle* ct_e_out        [[buffer(4)]],
    device atomic_uint* ct_e_cnt         [[buffer(5)]],
    device PhspParticle* ct_g_out        [[buffer(6)]],
    device atomic_uint* ct_g_cnt         [[buffer(7)]],
    device atomic_uint* audit           [[buffer(8)]],
    device atomic_uint* dbuf            [[buffer(9)]],
    uint tid [[thread_position_in_grid]]) {

    if (tid >= P.count) return;
    device const BeamSpec& beam = beams[P.beam_idx];
    Pcg32 rng;
    pcg_seed(rng, static_cast<ulong>(P.seed_base) * 0x9E3779B97F4A7C15UL ^ (P.hist_offset + tid + 1UL),
             (static_cast<ulong>(P.beam_idx) << 32) ^ (P.hist_offset + tid + 1337UL));

    float px, py, pz, ux, uy, uz, e_mev;
    sample_beam_primary(beam, rng, px, py, pz, ux, uy, uz, e_mev);
    audit_add(audit, P.enable_audit, AUDIT_INIT, e_mev);
    diag_record_plane_point(dbuf, P, 0, px, py, !P.is_electron_beam, e_mev, 1.0f);

    if (!P.is_electron_beam) {
        float t_enter = 0.0f;
        if (!intersect_ct_box(px, py, pz, ux, uy, uz, P.lx, P.ly, P.lz, t_enter)) {
            audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev);
            return;
        }
        if (t_enter > 0.0f) { px += ux * (t_enter + 1e-5f); py += uy * (t_enter + 1e-5f); pz += uz * (t_enter + 1e-5f); }
        diag_record_ct_entry(dbuf, P, true, 0, e_mev);
        push_ct_particle(ct_g_out, ct_g_cnt, P.ct_g_cap, px, py, pz, ux, uy, uz, e_mev, 1.0f, audit, P.enable_audit);
        return;
    }

    int is_pos = (beam.particle_type == PARTICLE_POSITRON) ? 1 : 0;
    float wtag = is_pos ? -1.0f : 1.0f;
    float q_sgn = is_pos ? 1.0f : -1.0f;
    df64 e_d = df_make(e_mev);
    float local_out = 0.0f;

    for (int step = 0; step < 8192; ++step) {
        e_mev = df_val(e_d);
        if (px >= 0.0f && px < P.lx && py >= 0.0f && py < P.ly && pz >= 0.0f && pz < P.lz) {
            audit_add(audit, P.enable_audit, AUDIT_DEP_OUT, local_out);
            diag_record_ct_entry(dbuf, P, false, is_pos, e_mev);
            push_ct_particle(ct_e_out, ct_e_cnt, P.ct_e_cap, px, py, pz, ux, uy, uz, e_mev, wtag, audit, P.enable_audit);
            return;
        }
        if (e_mev <= P.e_cut_mev) {
            local_out += e_mev;
            audit_add(audit, P.enable_audit, AUDIT_DEP_OUT, local_out);
            return;
        }

        int in_mag = (P.n_magnets > 0) ? find_magnet(magnets, P.n_magnets, px, py, pz) : -1;
        int mat = P.mag_world_mat_id;
        float rho = P.mag_world_density;
        float ds = 0.0f;
        float ox = px, oy = py, oz = pz;

        if (in_mag >= 0) {
            BeamlineMagnet m = magnets[in_mag];
            mat = static_cast<int>(m.mat_id);
            rho = m.density_g_cm3;
            float d_ex = dist_exit_magnet(m, px, py, pz, ux, uy, uz);
            bool exiting = (d_ex <= 0.25f);
            ds = exiting ? d_ex : 0.25f;
            float pc = sqrt(fmax(e_mev * (e_mev + 2.0f * ME_MEV), 1e-6f));
            float kappa = q_sgn * 2.99792458f / pc;
            if (ds > 1e-6f) rk4_lorentz_step(m, kappa, ds, px, py, pz, ux, uy, uz);
            if (exiting) nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
        } else {
            float d_next = 1e30f, t_ct = 1e30f;
            if (intersect_ct_box(px, py, pz, ux, uy, uz, P.lx, P.ly, P.lz, t_ct)) d_next = fmin(d_next, t_ct);
            float d_mag = (P.n_magnets > 0) ? dist_enter_any_magnet(magnets, P.n_magnets, px, py, pz, ux, uy, uz) : 1e30f;
            d_next = fmin(d_next, d_mag);
            if (d_next >= 1e29f) {
                audit_add(audit, P.enable_audit, AUDIT_DEP_OUT, local_out);
                audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev);
                return;
            }
            float step_lim = (rho > 1e-6f) ? 2.5f : d_next;
            if (d_next <= step_lim) {
                ds = d_next;
                px += ux * (ds + 2e-4f); py += uy * (ds + 2e-4f); pz += uz * (ds + 2e-4f);
            } else {
                ds = step_lim;
                px += ux * ds; py += uy * ds; pz += uz * ds;
            }
        }
        diag_record_segment(dbuf, P, ox, oy, oz, px, py, pz, false, e_mev, true, 1.0f);

        if (rho > 1e-7f && ds > 1e-6f) {
            float log_e = log(fmax(e_mev, P.e_min));
            float dedx_r = lookup_e(phys, P.off_e_dedx_r, P, mat, log_e) * rho;
            float inv_l1 = lookup_e(phys, P.off_e_inv_lambda1, P, mat, log_e) * rho;
            float sig_brem = (e_mev > P.delta_cut_mev) ? (lookup_e(phys, P.off_e_sigma_brem, P, mat, log_e) * rho) : 0.0f;

            float de = fmin(e_mev, dedx_r * ds);
            float e_mid = fmax(e_mev - 0.5f * de, P.e_min);
            local_out += de;
            e_d = df_sub(e_d, de);
            e_mev = df_val(e_d);
            if (e_mev <= P.e_cut_mev) {
                local_out += e_mev;
                audit_add(audit, P.enable_audit, AUDIT_DEP_OUT, local_out);
                return;
            }
            apply_msc_electron(phys, P, mat, ux, uy, uz, ds, rho, inv_l1, e_mid, false, rng);

            if (sig_brem > 1e-12f && pcg_uniform(rng) < (1.0f - exp(-sig_brem * ds)) && e_mev > P.delta_cut_mev) {
                float k = sample_brem_photon(phys, P, mat, e_mev, rng);
                e_d = df_sub(e_d, k);
                if (k > P.e_min) {
                    float gamma_r = 1.0f + e_mev / ME_MEV;
                    float u_b = pcg_uniform(rng);
                    float theta_b = sqrt(u_b / fmax(1.0f - u_b, 1e-4f)) / gamma_r;
                    float bx = ux, by = uy, bz = uz;
                    rotate_dir(bx, by, bz, (theta_b < PI_F) ? cos(theta_b) : -1.0f, TWO_PI_F * pcg_uniform(rng));
                    float tg = 1e30f;
                    if (intersect_ct_box(px, py, pz, bx, by, bz, P.lx, P.ly, P.lz, tg)) {
                        float gx = px + bx * (fmax(tg, 0.0f) + 1e-5f);
                        float gy = py + by * (fmax(tg, 0.0f) + 1e-5f);
                        float gz = pz + bz * (fmax(tg, 0.0f) + 1e-5f);
                        diag_record_ct_entry(dbuf, P, true, 0, k);
                        push_ct_particle(ct_g_out, ct_g_cnt, P.ct_g_cap, gx, gy, gz, bx, by, bz, k, 1.0f, audit, P.enable_audit);
                    } else {
                        audit_add(audit, P.enable_audit, AUDIT_ESC, k);
                    }
                } else {
                    local_out += k;
                }
            }
        }
    }
    audit_add(audit, P.enable_audit, AUDIT_DEP_OUT, local_out);
    audit_add(audit, P.enable_audit, AUDIT_DROPPED, df_val(e_d));
}

// ============================================================================
// Compute Kernel 3: Unified Hardware-RT Beamline + Quadrupole Optics Kernel
//   Tracks primaries + full beamline secondaries through arbitrary STL/cylinder
//   solids (Vacuum bores, StainlessSteel pipes, Tungsten collimators, foils)
//   + RK4 quadrupole/dipole fields on Apple M4 RT cores, handing CT-bound
//   particles cleanly into d_ct_e / d_ct_g for multi-gen CT shower tracking!
// ============================================================================

struct BlTrack {
    float px, py, pz;
    float ux, uy, uz;
    float e_mev;
    float weight_tag; // +w: e-, -w: e+
    int cur_solid;    // -1: world air, >=0: beamline solid
    int is_gamma;     // 0: e-/e+, 1: photon
};

kernel void metal_beamline_rt_kernel(
    constant MetalParams& P                  [[buffer(0)]],
    device const float* phys                 [[buffer(1)]],
    device const BeamSpec* beams             [[buffer(2)]],
    device const BeamlineSolid* bl_solids    [[buffer(3)]],
    device const BeamlineTriMeta* bl_meta    [[buffer(4)]],
    device const BeamlineMagnet* magnets     [[buffer(5)]],
    device PhspParticle* ct_e_out            [[buffer(6)]],
    device atomic_uint* ct_e_cnt             [[buffer(7)]],
    device PhspParticle* ct_g_out            [[buffer(8)]],
    device atomic_uint* ct_g_cnt             [[buffer(9)]],
    device atomic_uint* audit               [[buffer(10)]],
    device atomic_uint* dbuf                [[buffer(11)]],
    primitive_acceleration_structure accel   [[buffer(12)]],
    uint tid [[thread_position_in_grid]]) {

    if (tid >= P.count) return;
    device const BeamSpec& beam = beams[P.beam_idx];
    Pcg32 rng;
    pcg_seed(rng, static_cast<ulong>(P.seed_base) * 0x9E3779B97F4A7C15UL ^ (P.hist_offset + tid + 1UL),
             (static_cast<ulong>(P.beam_idx) << 32) ^ (P.hist_offset + tid + 1337UL));

    float ipx, ipy, ipz, iux, iuy, iuz, ie;
    sample_beam_primary(beam, rng, ipx, ipy, ipz, iux, iuy, iuz, ie);
    audit_add(audit, P.enable_audit, AUDIT_INIT, ie);
    diag_record_plane_point(dbuf, P, 0, ipx, ipy, !P.is_electron_beam, ie, 1.0f);

    float init_wtag = (P.is_electron_beam && beam.particle_type == PARTICLE_POSITRON) ? -1.0f : 1.0f;
    if (ipx >= 0.0f && ipx < P.lx && ipy >= 0.0f && ipy < P.ly && ipz >= 0.0f && ipz < P.lz) {
        if (P.is_electron_beam) {
            diag_record_ct_entry(dbuf, P, false, (init_wtag < 0.0f) ? 1 : 0, ie);
            push_ct_particle(ct_e_out, ct_e_cnt, P.ct_e_cap, ipx, ipy, ipz, iux, iuy, iuz, ie, init_wtag, audit, P.enable_audit);
        } else {
            diag_record_ct_entry(dbuf, P, true, 0, ie);
            push_ct_particle(ct_g_out, ct_g_cnt, P.ct_g_cap, ipx, ipy, ipz, iux, iuy, iuz, ie, 1.0f, audit, P.enable_audit);
        }
        return;
    }

    float p_nx = ipx + 5e-4f * iux, p_ny = ipy + 5e-4f * iuy, p_nz = ipz + 5e-4f * iuz;
    int init_sid = locate_solid_metal(accel, bl_meta, P, p_nx, p_ny, p_nz);
    if (init_sid >= 0) {
        ipx = p_nx; ipy = p_ny; ipz = p_nz;
        if (P.is_electron_beam) diag_record_solid_entry(dbuf, P, init_sid, bl_solids[init_sid].density_g_cm3, ie);
    }

    intersector<triangle_data> inter;
    inter.assume_geometry_type(geometry_type::triangle);
    inter.set_triangle_cull_mode(triangle_cull_mode::none);

    BlTrack bstack[MAX_BLSTACK];
    int bsp = 0;
    bstack[bsp++] = {ipx, ipy, ipz, iux, iuy, iuz, ie, init_wtag, init_sid, P.is_electron_beam ? 0 : 1};

    float local_out = 0.0f;

    while (bsp > 0) {
        BlTrack tr = bstack[--bsp];
        float px = tr.px, py = tr.py, pz = tr.pz;
        float ux = tr.ux, uy = tr.uy, uz = tr.uz;
        df64 e_d = df_make(tr.e_mev);
        float wtag = tr.weight_tag;
        float weight = fabs(wtag);
        int is_pos = (wtag < 0.0f) ? 1 : 0;
        float q_sgn = is_pos ? 1.0f : -1.0f;
        int cur_solid = tr.cur_solid;

        if (tr.is_gamma) {
            // ---- Beamline Photon Transport ----
            bool g_done = false;
            for (int step = 0; step < 512; ++step) {
                float e_mev = df_val(e_d);
                if (e_mev <= P.e_min) { local_out += e_mev * weight; g_done = true; break; }
                if (px >= 0.0f && px < P.lx && py >= 0.0f && py < P.ly && pz >= 0.0f && pz < P.lz) {
                    diag_record_ct_entry(dbuf, P, true, 0, e_mev);
                    push_ct_particle(ct_g_out, ct_g_cnt, P.ct_g_cap, px, py, pz, ux, uy, uz, e_mev, weight, audit, P.enable_audit);
                    g_done = true; break;
                }
                float t_ct = 1e30f;
                bool hits_ct = intersect_ct_box(px, py, pz, ux, uy, uz, P.lx, P.ly, P.lz, t_ct);
                if (!hits_ct) t_ct = 1e30f;

                float t_bl_in = 1e30f, t_bl_out = 0.0f;
                bool hits_bl = false;
                if (cur_solid < 0) {
                    hits_bl = intersect_aabb3(px, py, pz, ux, uy, uz,
                                              P.bl_bbox_min[0], P.bl_bbox_min[1], P.bl_bbox_min[2],
                                              P.bl_bbox_max[0], P.bl_bbox_max[1], P.bl_bbox_max[2], t_bl_in, t_bl_out);
                    if (!hits_ct && !hits_bl) { audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight); g_done = true; break; }
                }

                int mat = (cur_solid >= 0) ? static_cast<int>(bl_solids[cur_solid].mat_id) : P.world_mat_id;
                float rho = (cur_solid >= 0) ? bl_solids[cur_solid].density_g_cm3 : P.world_density;
                float log_e = log(fmax(e_mev, P.e_min));
                float s_pe   = lookup_e(phys, P.off_mu_pe,   P, mat, log_e) * rho;
                float s_comp = lookup_e(phys, P.off_mu_comp, P, mat, log_e) * rho;
                float s_rayl = lookup_e(phys, P.off_mu_rayl, P, mat, log_e) * rho;
                float s_pair = (e_mev > 1.022f) ? (lookup_e(phys, P.off_mu_pair, P, mat, log_e) * rho) : 0.0f;
                float s_tot  = s_pe + s_comp + s_rayl + s_pair;

                float s_free = (s_tot > 1e-12f) ? (-log(pcg_uniform(rng)) / s_tot) : 1e30f;
                float ray_max_t = fmin(s_free, t_ct);
                if (cur_solid < 0 && !hits_ct) ray_max_t = fmin(ray_max_t, t_bl_out + 1e-3f);

                bool has_hit = false;
                float hit_t = 1e30f;
                uint hit_prim = 0u;
                if (cur_solid >= 0 || (hits_bl && ray_max_t >= t_bl_in)) {
                    ray r; r.origin = float3(px, py, pz); r.direction = float3(ux, uy, uz);
                    r.min_distance = 1e-6f; r.max_distance = fmin(ray_max_t, 1e5f);
                    auto h = inter.intersect(r, accel);
                    if (h.type != intersection_type::none) { has_hit = true; hit_t = h.distance; hit_prim = h.primitive_id; }
                }

                bool in_gchan = (cur_solid >= 0 && rho <= 1e-10f) ||
                                (cur_solid < 0 && pz > P.bl_bbox_max[2] && fabs(px - 0.5f * P.lx) <= 20.0f && fabs(py - 0.5f * P.ly) <= 20.0f);
                if (has_hit) {
                    float ox = px, oy = py, oz = pz;
                    push_across_hit(bl_meta[hit_prim], ux, uy, uz, hit_t, px, py, pz);
                    diag_record_segment(dbuf, P, ox, oy, oz, px, py, pz, true, e_mev, in_gchan, weight);
                    cur_solid = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                    continue;
                }
                if (hits_ct && t_ct <= s_free) {
                    float ox = px, oy = py, oz = pz;
                    px += ux * (t_ct + 1e-5f); py += uy * (t_ct + 1e-5f); pz += uz * (t_ct + 1e-5f);
                    diag_record_segment(dbuf, P, ox, oy, oz, px, py, pz, true, e_mev, in_gchan, weight);
                    diag_record_ct_entry(dbuf, P, true, 0, e_mev);
                    push_ct_particle(ct_g_out, ct_g_cnt, P.ct_g_cap, px, py, pz, ux, uy, uz, e_mev, weight, audit, P.enable_audit);
                    g_done = true; break;
                }
                if ((cur_solid < 0 && !hits_ct && s_free > t_bl_out) || s_tot <= 1e-12f) {
                    if (cur_solid >= 0 && s_tot <= 1e-12f) {
                        int chk = locate_solid_metal(accel, bl_meta, P, px + ux * 1e-3f, py + uy * 1e-3f, pz + uz * 1e-3f);
                        if (chk != cur_solid) { cur_solid = chk; continue; }
                    }
                    audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight);
                    g_done = true; break;
                }

                float ox = px, oy = py, oz = pz;
                px += ux * s_free; py += uy * s_free; pz += uz * s_free;
                diag_record_segment(dbuf, P, ox, oy, oz, px, py, pz, true, e_mev, in_gchan, weight);

                float rr = pcg_uniform(rng) * s_tot;
                if (rr < s_pe) {
                    if (P.enable_electron_transport && e_mev > P.e_cut_mev && bsp < MAX_BLSTACK) {
                        float r_sec = (cur_solid >= 0 && rho > 1e-10f) ? (lookup_e(phys, P.off_e_range, P, mat, log_e) / rho) : 1.0f;
                        if (r_sec >= 0.005f) {
                            float ex = ux, ey = uy, ez = uz;
                            rotate_dir(ex, ey, ez, 2.0f * pcg_uniform(rng) - 1.0f, TWO_PI_F * pcg_uniform(rng));
                            bstack[bsp++] = {px, py, pz, ex, ey, ez, e_mev, weight, cur_solid, 0};
                        } else local_out += e_mev * weight;
                    } else local_out += e_mev * weight;
                    g_done = true; break;
                } else if (rr < s_pe + s_comp) {
                    float e_prime, cos_t;
                    sample_compton(phys, P, mat, e_mev, rng, e_prime, cos_t);
                    float e_rec = fmax(0.0f, e_mev - e_prime);
                    float oux = ux, ouy = uy, ouz = uz;
                    rotate_dir(ux, uy, uz, cos_t, TWO_PI_F * pcg_uniform(rng));
                    if (P.enable_electron_transport && e_rec > P.e_cut_mev && bsp < MAX_BLSTACK) {
                        float r_sec = (cur_solid >= 0 && rho > 1e-10f) ? (lookup_e(phys, P.off_e_range, P, mat, log(fmax(e_rec, P.e_min))) / rho) : 1.0f;
                        if (r_sec >= 0.005f) {
                            float rex = e_mev * oux - e_prime * ux, rey = e_mev * ouy - e_prime * uy, rez = e_mev * ouz - e_prime * uz;
                            float r2 = rex * rex + rey * rey + rez * rez;
                            if (r2 > 1e-18f) { float ir = rsqrt(r2); rex *= ir; rey *= ir; rez *= ir; } else { rex = oux; rey = ouy; rez = ouz; }
                            bstack[bsp++] = {px, py, pz, rex, rey, rez, e_rec, weight, cur_solid, 0};
                        } else local_out += e_rec * weight;
                    } else local_out += e_rec * weight;
                    e_d = df_make(e_prime);
                } else if (rr < s_pe + s_comp + s_rayl) {
                    rotate_dir(ux, uy, uz, sample_rayleigh(phys, P, mat, e_mev, rng), TWO_PI_F * pcg_uniform(rng));
                } else {
                    float ke_tot = fmax(0.0f, e_mev - 2.0f * ME_MEV);
                    audit_add(audit, P.enable_audit, AUDIT_MASS_NET, 2.0f * ME_MEV * weight);
                    float ke1 = ke_tot * pcg_uniform(rng), ke2 = ke_tot - ke1;
                    bool pushed_pos = false;
                    if (P.enable_electron_transport) {
                        float r1 = (cur_solid >= 0 && rho > 1e-10f) ? (lookup_e(phys, P.off_e_range, P, mat, log(fmax(ke1, P.e_min))) / rho) : 1.0f;
                        if (ke1 > P.e_cut_mev && r1 >= 0.005f && bsp < MAX_BLSTACK) bstack[bsp++] = {px, py, pz, ux, uy, uz, ke1, weight, cur_solid, 0};
                        else local_out += ke1 * weight;
                        float r2 = (cur_solid >= 0 && rho > 1e-10f) ? (lookup_e(phys, P.off_e_range, P, mat, log(fmax(ke2, P.e_min))) / rho) : 1.0f;
                        if (ke2 > P.e_cut_mev && r2 >= 0.005f && bsp < MAX_BLSTACK) { bstack[bsp++] = {px, py, pz, ux, uy, uz, ke2, -weight, cur_solid, 0}; pushed_pos = true; }
                        else local_out += ke2 * weight;
                    } else {
                        local_out += ke_tot * weight;
                    }
                    if (!pushed_pos) {
                        audit_add(audit, P.enable_audit, AUDIT_MASS_NET, -2.0f * ME_MEV * weight);
                        float ct_a = 2.0f * pcg_uniform(rng) - 1.0f;
                        float st_a = sqrt(fmax(0.0f, 1.0f - ct_a * ct_a));
                        float cp_a; float sp_a = sincos(TWO_PI_F * pcg_uniform(rng), cp_a);
                        if (bsp < MAX_BLSTACK) bstack[bsp++] = {px, py, pz,  st_a * cp_a,  st_a * sp_a,  ct_a, ME_MEV, weight, cur_solid, 1};
                        else audit_add(audit, P.enable_audit, AUDIT_DROPPED, ME_MEV * weight);
                        if (bsp < MAX_BLSTACK) bstack[bsp++] = {px, py, pz, -st_a * cp_a, -st_a * sp_a, -ct_a, ME_MEV, weight, cur_solid, 1};
                        else audit_add(audit, P.enable_audit, AUDIT_DROPPED, ME_MEV * weight);
                    }
                    g_done = true; break;
                }
            }
            if (!g_done) audit_add(audit, P.enable_audit, AUDIT_DROPPED, df_val(e_d) * weight);
            continue;
        }

        // ---- Beamline Electron / Positron Transport (Vacuum Bore, Dense Solids, World Air + RK4 Magnets) ----
        bool e_done = false;
        for (int step = 0; step < 8192; ++step) {
            float e_mev = df_val(e_d);
            if (px >= 0.0f && px < P.lx && py >= 0.0f && py < P.ly && pz >= 0.0f && pz < P.lz) {
                diag_record_ct_entry(dbuf, P, false, is_pos, e_mev);
                push_ct_particle(ct_e_out, ct_e_cnt, P.ct_e_cap, px, py, pz, ux, uy, uz, e_mev, wtag, audit, P.enable_audit);
                e_done = true; break;
            }
            if (e_mev <= P.e_cut_mev) {
                local_out += e_mev * weight;
                if (is_pos) {
                    audit_add(audit, P.enable_audit, AUDIT_MASS_NET, -2.0f * ME_MEV * weight);
                    float ct_a = 2.0f * pcg_uniform(rng) - 1.0f;
                    float st_a = sqrt(fmax(0.0f, 1.0f - ct_a * ct_a));
                    float cp_a; float sp_a = sincos(TWO_PI_F * pcg_uniform(rng), cp_a);
                    if (bsp < MAX_BLSTACK) bstack[bsp++] = {px, py, pz,  st_a * cp_a,  st_a * sp_a,  ct_a, ME_MEV, weight, cur_solid, 1};
                    else audit_add(audit, P.enable_audit, AUDIT_DROPPED, ME_MEV * weight);
                    if (bsp < MAX_BLSTACK) bstack[bsp++] = {px, py, pz, -st_a * cp_a, -st_a * sp_a, -ct_a, ME_MEV, weight, cur_solid, 1};
                    else audit_add(audit, P.enable_audit, AUDIT_DROPPED, ME_MEV * weight);
                }
                e_done = true; break;
            }

            int mat = (cur_solid >= 0) ? static_cast<int>(bl_solids[cur_solid].mat_id) : P.world_mat_id;
            float rho = (cur_solid >= 0) ? bl_solids[cur_solid].density_g_cm3 : P.world_density;
            int in_mag = (P.n_magnets > 0) ? find_magnet(magnets, P.n_magnets, px, py, pz) : -1;
            float ox = px, oy = py, oz = pz;

            // Fast exact Vacuum solid branch (e.g. evacuated beam pipe bore)
            if (cur_solid >= 0 && rho <= 1e-10f) {
                bool hit_bound = false;
                int new_solid = cur_solid;
                if (in_mag >= 0) {
                    BeamlineMagnet m = magnets[in_mag];
                    float d_ex = dist_exit_magnet(m, px, py, pz, ux, uy, uz);
                    float s_mag = fmin(0.25f, d_ex);
                    bool exiting = (s_mag == d_ex && d_ex <= 0.25f);
                    float tx_p = px, ty_p = py, tz_p = pz, tx_u = ux, ty_u = uy, tz_u = uz;
                    float pc = sqrt(fmax(e_mev * (e_mev + 2.0f * ME_MEV), 1e-6f));
                    float kappa = q_sgn * 2.99792458f / pc;
                    if (s_mag > 1e-6f) rk4_lorentz_step(m, kappa, s_mag, tx_p, ty_p, tz_p, tx_u, ty_u, tz_u);
                    float chx = tx_p - px, chy = ty_p - py, chz = tz_p - pz;
                    float ch_len = sqrt(chx * chx + chy * chy + chz * chz);
                    if (ch_len > 1e-6f) {
                        float inv_ch = 1.0f / ch_len;
                        float cdx = chx * inv_ch, cdy = chy * inv_ch, cdz = chz * inv_ch;
                        ray r; r.origin = float3(px, py, pz); r.direction = float3(cdx, cdy, cdz);
                        r.min_distance = 1e-6f; r.max_distance = ch_len;
                        auto h = inter.intersect(r, accel);
                        if (h.type != intersection_type::none) {
                            hit_bound = true;
                            float ds_h = s_mag * clamp(h.distance * inv_ch, 0.0f, 1.0f);
                            if (ds_h > 1e-6f) rk4_lorentz_step(m, kappa, ds_h, px, py, pz, ux, uy, uz);
                            px = ox; py = oy; pz = oz;
                            push_across_hit(bl_meta[h.primitive_id], cdx, cdy, cdz, h.distance, px, py, pz);
                            new_solid = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                        } else {
                            px = tx_p; py = ty_p; pz = tz_p; ux = tx_u; uy = ty_u; uz = tz_u;
                            if (exiting) {
                                nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
                                int chk = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                                if (chk != cur_solid) { hit_bound = true; new_solid = chk; }
                            }
                        }
                    } else {
                        nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
                        int chk = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                        if (chk != cur_solid) { hit_bound = true; new_solid = chk; }
                    }
                } else {
                    float d_mag = (P.n_magnets > 0) ? dist_enter_any_magnet(magnets, P.n_magnets, px, py, pz, ux, uy, uz) : 1e30f;
                    ray r; r.origin = float3(px, py, pz); r.direction = float3(ux, uy, uz);
                    r.min_distance = 1e-6f; r.max_distance = fmin(d_mag, 1e5f);
                    auto h = inter.intersect(r, accel);
                    if (h.type != intersection_type::none) {
                        hit_bound = true;
                        push_across_hit(bl_meta[h.primitive_id], ux, uy, uz, h.distance, px, py, pz);
                        new_solid = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                    } else if (d_mag < 1e29f) {
                        px += ux * (d_mag + 5e-4f); py += uy * (d_mag + 5e-4f); pz += uz * (d_mag + 5e-4f);
                        int chk = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                        if (chk != cur_solid) { hit_bound = true; new_solid = chk; }
                    } else {
                        px += ux * 2e-3f; py += uy * 2e-3f; pz += uz * 2e-3f;
                        new_solid = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                        if (new_solid == cur_solid) new_solid = -1;
                        hit_bound = true;
                    }
                }
                diag_record_segment(dbuf, P, ox, oy, oz, px, py, pz, false, e_mev, true, weight);
                if (hit_bound && new_solid != cur_solid) {
                    if (new_solid >= 0 && bl_solids[new_solid].density_g_cm3 >= 1.0f) {
                        diag_record_solid_entry(dbuf, P, new_solid, bl_solids[new_solid].density_g_cm3, e_mev);
                    }
                    cur_solid = new_solid;
                }
                continue;
            }

            // Escape check when in World Air outside all magnets/solids/CT
            float t_ct = 1e30f;
            bool hits_ct = intersect_ct_box(px, py, pz, ux, uy, uz, P.lx, P.ly, P.lz, t_ct);
            if (!hits_ct) t_ct = 1e30f;
            float t_bl_in = 1e30f, t_bl_out = 0.0f;
            bool hits_bl = (cur_solid < 0) ? intersect_aabb3(px, py, pz, ux, uy, uz,
                                                             P.bl_bbox_min[0], P.bl_bbox_min[1], P.bl_bbox_min[2],
                                                             P.bl_bbox_max[0], P.bl_bbox_max[1], P.bl_bbox_max[2], t_bl_in, t_bl_out) : true;
            float d_mag_in = (P.n_magnets > 0 && in_mag < 0) ? dist_enter_any_magnet(magnets, P.n_magnets, px, py, pz, ux, uy, uz) : 1e30f;

            if (cur_solid < 0 && !hits_ct && !hits_bl && in_mag < 0 && d_mag_in >= 1e29f) {
                if (rho <= 1e-10f ||
                    px < P.bl_esc_min[0] || px > P.bl_esc_max[0] ||
                    py < P.bl_esc_min[1] || py > P.bl_esc_max[1] ||
                    pz < P.bl_esc_min[2] || pz > P.bl_esc_max[2]) {
                    audit_add(audit, P.enable_audit, AUDIT_ESC, e_mev * weight);
                    e_done = true; break;
                }
            }

            float log_e = log(fmax(e_mev, P.e_min));
            float range_cm = (rho > 1e-10f) ? (lookup_e(phys, P.off_e_range, P, mat, log_e) / rho) : 1e30f;
            if (range_cm < 0.0005f) {
                local_out += e_mev * weight;
                if (is_pos) {
                    audit_add(audit, P.enable_audit, AUDIT_MASS_NET, -2.0f * ME_MEV * weight);
                    float ct_a = 2.0f * pcg_uniform(rng) - 1.0f;
                    float st_a = sqrt(fmax(0.0f, 1.0f - ct_a * ct_a));
                    float cp_a; float sp_a = sincos(TWO_PI_F * pcg_uniform(rng), cp_a);
                    if (bsp < MAX_BLSTACK) bstack[bsp++] = {px, py, pz,  st_a * cp_a,  st_a * sp_a,  ct_a, ME_MEV, weight, cur_solid, 1};
                    else audit_add(audit, P.enable_audit, AUDIT_DROPPED, ME_MEV * weight);
                    if (bsp < MAX_BLSTACK) bstack[bsp++] = {px, py, pz, -st_a * cp_a, -st_a * sp_a, -ct_a, ME_MEV, weight, cur_solid, 1};
                    else audit_add(audit, P.enable_audit, AUDIT_DROPPED, ME_MEV * weight);
                }
                e_done = true; break;
            }

            float tcut = (cur_solid >= 0) ? phys[P.off_solid_tcut + cur_solid] : P.delta_cut_mev;
            float dedx_r = (cur_solid >= 0)
                ? lookup_e(phys, P.off_solid_dedx_r, P, cur_solid, log_e)
                : ((rho > 1e-10f) ? (lookup_e(phys, P.off_e_dedx_r, P, mat, log_e) * rho) : 0.0f);
            float sig_ioni = (e_mev > 2.0f * tcut)
                ? ((cur_solid >= 0) ? lookup_e(phys, P.off_solid_sig_ioni, P, cur_solid, log_e)
                                    : ((rho > 1e-10f) ? (lookup_e(phys, P.off_e_sigma_ioni, P, mat, log_e) * rho) : 0.0f)) : 0.0f;
            float sig_brem = (rho > 1e-10f && e_mev > P.delta_cut_mev) ? (lookup_e(phys, P.off_e_sigma_brem, P, mat, log_e) * rho) : 0.0f;
            float sig_disc = sig_ioni + sig_brem;
            float inv_l1 = (rho > 1e-10f) ? (lookup_e(phys, P.off_e_inv_lambda1, P, mat, log_e) * rho) : 0.0f;

            float step_cap = (cur_solid >= 0) ? 0.05f : 2.5f;
            float s_max = (rho > 1e-10f) ? fmin(0.25f * range_cm, fmin(0.20f * e_mev / fmax(dedx_r, 1e-6f), step_cap)) : 1e30f;
            if (inv_l1 > 1e-4f) s_max = fmin(s_max, 0.25f / inv_l1);
            float s_disc = (sig_disc > 1e-12f) ? (-log(pcg_uniform(rng)) / sig_disc) : 1e30f;
            float s_phys = fmin(s_max, s_disc);

            bool hit_bound = false, hit_ct = false, hit_disc = false;
            float ds = s_phys;
            int new_solid = cur_solid;

            if (in_mag >= 0) {
                BeamlineMagnet m = magnets[in_mag];
                float d_ex = dist_exit_magnet(m, px, py, pz, ux, uy, uz);
                float s_try = fmin(s_phys, fmin(0.25f, fmin(d_ex, t_ct)));
                bool exiting = (s_try == d_ex && d_ex <= 0.25f && d_ex <= s_phys && d_ex <= t_ct);
                float tx_p = px, ty_p = py, tz_p = pz, tx_u = ux, ty_u = uy, tz_u = uz;
                float pc = sqrt(fmax(e_mev * (e_mev + 2.0f * ME_MEV), 1e-6f));
                float kappa = q_sgn * 2.99792458f / pc;
                if (s_try > 1e-6f) rk4_lorentz_step(m, kappa, s_try, tx_p, ty_p, tz_p, tx_u, ty_u, tz_u);
                float chx = tx_p - px, chy = ty_p - py, chz = tz_p - pz;
                float ch_len = sqrt(chx * chx + chy * chy + chz * chz);
                if (ch_len > 1e-6f) {
                    float inv_ch = 1.0f / ch_len;
                    float cdx = chx * inv_ch, cdy = chy * inv_ch, cdz = chz * inv_ch;
                    ray r; r.origin = float3(px, py, pz); r.direction = float3(cdx, cdy, cdz);
                    r.min_distance = 1e-6f; r.max_distance = ch_len;
                    auto h = inter.intersect(r, accel);
                    if (h.type != intersection_type::none) {
                        hit_bound = true;
                        ds = s_try * clamp(h.distance * inv_ch, 0.0f, 1.0f);
                        if (ds > 1e-6f) rk4_lorentz_step(m, kappa, ds, px, py, pz, ux, uy, uz);
                        px = ox; py = oy; pz = oz;
                        push_across_hit(bl_meta[h.primitive_id], cdx, cdy, cdz, h.distance, px, py, pz);
                        new_solid = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                    } else {
                        ds = s_try;
                        px = tx_p; py = ty_p; pz = tz_p; ux = tx_u; uy = ty_u; uz = tz_u;
                        hit_ct = (cur_solid < 0 && hits_ct && t_ct <= s_try + 1e-5f && t_ct <= s_phys);
                        hit_disc = (!hit_ct && s_disc <= s_try + 1e-6f && s_disc <= s_max);
                        if (hit_ct) { px += ux * 2e-4f; py += uy * 2e-4f; pz += uz * 2e-4f; }
                        else if (exiting) {
                            nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
                            if (cur_solid >= 0) {
                                int chk = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                                if (chk != cur_solid) { hit_bound = true; new_solid = chk; }
                            }
                        }
                    }
                } else {
                    nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
                    ds = 0.0f;
                    if (cur_solid >= 0) {
                        int chk = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                        if (chk != cur_solid) { hit_bound = true; new_solid = chk; }
                    }
                }
            } else {
                float s_lim = (cur_solid < 0) ? fmin(s_phys, fmin(t_ct, d_mag_in)) : s_phys;
                bool has_hit = false; float hit_t = 1e30f; uint hit_prim = 0u;
                if (cur_solid >= 0 || (hits_bl && s_lim >= t_bl_in)) {
                    ray r; r.origin = float3(px, py, pz); r.direction = float3(ux, uy, uz);
                    r.min_distance = 1e-6f; r.max_distance = s_lim;
                    auto h = inter.intersect(r, accel);
                    if (h.type != intersection_type::none) { has_hit = true; hit_t = h.distance; hit_prim = h.primitive_id; }
                }
                hit_bound = has_hit;
                bool hit_mag = (cur_solid < 0 && !hit_bound && d_mag_in < t_ct && d_mag_in <= s_phys);
                hit_ct = (cur_solid < 0 && !hit_bound && !hit_mag && hits_ct && t_ct <= s_phys);
                hit_disc = (!hit_bound && !hit_mag && !hit_ct && s_disc <= s_max);
                ds = hit_bound ? hit_t : (hit_mag ? d_mag_in : (hit_ct ? t_ct : s_phys));

                if (hit_bound) {
                    push_across_hit(bl_meta[hit_prim], ux, uy, uz, ds, px, py, pz);
                    new_solid = locate_solid_metal(accel, bl_meta, P, px, py, pz);
                } else if (hit_mag) {
                    px += ux * (ds + 5e-4f); py += uy * (ds + 5e-4f); pz += uz * (ds + 5e-4f);
                } else if (hit_ct) {
                    px += ux * (ds + 2e-4f); py += uy * (ds + 2e-4f); pz += uz * (ds + 2e-4f);
                } else {
                    px += ux * ds; py += uy * ds; pz += uz * ds;
                }
            }

            if (cur_solid < 0) {
                bool in_chan = (pz > P.bl_bbox_max[2] && fabs(px - 0.5f * P.lx) <= 20.0f && fabs(py - 0.5f * P.ly) <= 20.0f);
                diag_record_segment(dbuf, P, ox, oy, oz, px, py, pz, false, e_mev, in_chan, weight);
            }

            if (rho > 1e-10f && ds > 1e-7f) {
                float de_est = fmin(e_mev, dedx_r * ds);
                float e_mid = fmax(e_mev - 0.5f * de_est, P.e_min);
                float log_em = log(e_mid);
                float dedx_mid = (cur_solid >= 0) ? lookup_e(phys, P.off_solid_dedx_r, P, cur_solid, log_em)
                                                  : (lookup_e(phys, P.off_e_dedx_r, P, mat, log_em) * rho);
                float de = fmin(e_mev, dedx_mid * ds);
                local_out += de * weight;
                e_d = df_sub(e_d, de);
                e_mev = df_val(e_d);
                if (e_mev <= P.e_cut_mev) {
                    local_out += e_mev * weight;
                    if (is_pos) {
                        audit_add(audit, P.enable_audit, AUDIT_MASS_NET, -2.0f * ME_MEV * weight);
                        float ct_a = 2.0f * pcg_uniform(rng) - 1.0f;
                        float st_a = sqrt(fmax(0.0f, 1.0f - ct_a * ct_a));
                        float cp_a; float sp_a = sincos(TWO_PI_F * pcg_uniform(rng), cp_a);
                        if (bsp < MAX_BLSTACK) bstack[bsp++] = {px, py, pz,  st_a * cp_a,  st_a * sp_a,  ct_a, ME_MEV, weight, new_solid, 1};
                        else audit_add(audit, P.enable_audit, AUDIT_DROPPED, ME_MEV * weight);
                        if (bsp < MAX_BLSTACK) bstack[bsp++] = {px, py, pz, -st_a * cp_a, -st_a * sp_a, -ct_a, ME_MEV, weight, new_solid, 1};
                        else audit_add(audit, P.enable_audit, AUDIT_DROPPED, ME_MEV * weight);
                    }
                    e_done = true; break;
                }
                float inv_l1_mid = lookup_e(phys, P.off_e_inv_lambda1, P, mat, log_em) * rho;
                apply_msc_electron(phys, P, mat, ux, uy, uz, ds, rho, inv_l1_mid, e_mid, true, rng);
            }

            if (hit_ct) {
                diag_record_ct_entry(dbuf, P, false, is_pos, e_mev);
                push_ct_particle(ct_e_out, ct_e_cnt, P.ct_e_cap, px, py, pz, ux, uy, uz, e_mev, wtag, audit, P.enable_audit);
                e_done = true; break;
            }
            if (hit_bound && new_solid != cur_solid) {
                if (new_solid >= 0 && rho < 1.0f && bl_solids[new_solid].density_g_cm3 >= 1.0f) {
                    diag_record_solid_entry(dbuf, P, new_solid, bl_solids[new_solid].density_g_cm3, e_mev);
                }
                cur_solid = new_solid;
            } else if (hit_disc) {
                if (pcg_uniform(rng) * sig_disc < sig_ioni && e_mev > 2.0f * tcut) {
                    float eps_min = tcut / e_mev;
                    float gamma_r = 1.0f + e_mev / ME_MEV;
                    float gf = (gamma_r - 1.0f) / gamma_r;
                    float gf2 = gf * gf;
                    float c2 = (2.0f * gamma_r - 1.0f) / (gamma_r * gamma_r);
                    float g_max = 1.0f + 1.25f * gf2;
                    float eps = eps_min;
                    for (int tries = 0; tries < 32; ++tries) {
                        eps = eps_min / (1.0f - pcg_uniform(rng) * (1.0f - 2.0f * eps_min));
                        float r_e = eps / (1.0f - eps);
                        if (pcg_uniform(rng) * g_max <= (1.0f - c2 * r_e + r_e * r_e + gf2 * eps * eps)) break;
                    }
                    float t_delta = eps * e_mev;
                    e_d = df_sub(e_d, t_delta);
                    float e_prim = fmax(0.0f, df_val(e_d));
                    float cos_td = sqrt(fmin(1.0f, (t_delta * (e_mev + 2.0f * ME_MEV)) / fmax(e_mev * (t_delta + 2.0f * ME_MEV), 1e-12f)));
                    float primary_s2 = clamp(2.0f * ME_MEV * t_delta / fmax(e_mev * (e_prim + 2.0f * ME_MEV), 1e-12f), 0.0f, 1.0f);
                    float phi = TWO_PI_F * pcg_uniform(rng);
                    float dx = ux, dy = uy, dz = uz;
                    rotate_dir(dx, dy, dz, cos_td, phi);
                    rotate_dir_omc(ux, uy, uz, primary_s2 / (1.0f + sqrt(1.0f - primary_s2)), phi + PI_F);
                    if (t_delta > P.e_min && bsp < MAX_BLSTACK) {
                        bstack[bsp++] = {px, py, pz, dx, dy, dz, t_delta, weight, cur_solid, 0};
                    } else local_out += t_delta * weight;
                } else if (e_mev > P.delta_cut_mev) {
                    float k = sample_brem_photon(phys, P, mat, e_mev, rng);
                    e_d = df_sub(e_d, k);
                    if (k > P.e_min && bsp < MAX_BLSTACK) {
                        float gamma_r = 1.0f + e_mev / ME_MEV;
                        float u_b = pcg_uniform(rng);
                        float theta_b = sqrt(u_b / fmax(1.0f - u_b, 1e-4f)) / gamma_r;
                        float bx = ux, by = uy, bz = uz;
                        rotate_dir(bx, by, bz, (theta_b < PI_F) ? cos(theta_b) : -1.0f, TWO_PI_F * pcg_uniform(rng));
                        bstack[bsp++] = {px, py, pz, bx, by, bz, k, weight, cur_solid, 1};
                    } else local_out += k * weight;
                }
            }
        }
        if (!e_done) audit_add(audit, P.enable_audit, AUDIT_DROPPED, df_val(e_d) * weight);
    }
    audit_add(audit, P.enable_audit, AUDIT_DEP_OUT, local_out);
}

// ============================================================================
// Compute Kernel 4: TOPAS / IAEA Phase-Space CT Transport
// ============================================================================

kernel void metal_phsp_init_kernel(
    constant MetalParams& P              [[buffer(0)]],
    device const PhspParticle* particles [[buffer(1)]],
    device PhspParticle* ct_e_out        [[buffer(2)]],
    device atomic_uint* ct_e_cnt         [[buffer(3)]],
    device PhspParticle* ct_g_out        [[buffer(4)]],
    device atomic_uint* ct_g_cnt         [[buffer(5)]],
    device atomic_uint* audit           [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {

    if (tid >= P.count) return;
    ulong h = P.hist_offset + tid;
    ulong own_idx = h % P.n_own;
    ulong pidx = own_idx * P.disjoint_stride + P.batch_rem;
    PhspParticle p = particles[pidx];
    float w = fabs(p.weight_tag);
    audit_add(audit, P.enable_audit, AUDIT_INIT, p.e_mev * w);

    float t_enter = 0.0f;
    if (!intersect_ct_box(p.px, p.py, p.pz, p.ux, p.uy, p.uz, P.lx, P.ly, P.lz, t_enter)) {
        audit_add(audit, P.enable_audit, AUDIT_ESC, p.e_mev * w);
        return;
    }
    if (t_enter > 0.0f) { p.px += p.ux * (t_enter + 1e-5f); p.py += p.uy * (t_enter + 1e-5f); p.pz += p.uz * (t_enter + 1e-5f); }
    if (P.is_electron_beam) {
        push_ct_particle(ct_e_out, ct_e_cnt, P.ct_e_cap, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, p.weight_tag, audit, P.enable_audit);
    } else {
        push_ct_particle(ct_g_out, ct_g_cnt, P.ct_g_cap, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, w, audit, P.enable_audit);
    }
}

// ============================================================================
// Compute Kernel 5: Heavy Ion & Proton Transport (p, d, He-4 .. C-12)
// ============================================================================

struct IonState {
    float px, py, pz;
    float ux, uy, uz;
    float e_mev_u;
    int species;
};

kernel void metal_transport_ion_kernel(
    constant MetalParams& P              [[buffer(0)]],
    device const float* iphys            [[buffer(1)]],
    device const NucOutcome* nuc_bank    [[buffer(2)]],
    device const uchar* ct_mat           [[buffer(3)]],
    device const float* ct_rho           [[buffer(4)]],
    device atomic_float* edep            [[buffer(5)]],
    device const BeamSpec* beams         [[buffer(6)]],
    device const BeamlineMagnet* magnets [[buffer(7)]],
    device atomic_uint* audit           [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {

    if (tid >= P.count) return;
    device const BeamSpec& beam = beams[P.beam_idx];
    int init_sp = clamp(static_cast<int>(beam.particle_type) - static_cast<int>(PARTICLE_PROTON), 0, static_cast<int>(P.ion_n_species) - 1);
    float init_A = iphys[P.off_ion_nucleons + init_sp];

    Pcg32 rng;
    pcg_seed(rng, static_cast<ulong>(P.seed_base) * 0x9E3779B97F4A7C15UL ^ (P.hist_offset + tid + 1UL),
             (static_cast<ulong>(P.beam_idx) << 32) ^ (P.hist_offset + tid + 27183UL));

    const float BOHR_CONST = 2.60681e-25f;
    float px, py, pz, ux, uy, uz, e_tot_mev;
    sample_beam_primary(beam, rng, px, py, pz, ux, uy, uz, e_tot_mev);
    audit_add(audit, P.enable_audit, AUDIT_INIT, e_tot_mev);
    float eu = e_tot_mev / init_A;

    float loc_dep_ct = 0.0f, loc_dep_out = 0.0f, loc_esc = 0.0f, loc_ngam = 0.0f, loc_nqn = 0.0f, loc_drop = 0.0f;

    bool hit_ct = false;
    if (P.n_magnets > 0 || (px < 0.0f || px >= P.lx || py < 0.0f || py >= P.ly || pz < 0.0f || pz >= P.lz)) {
        float Z0 = iphys[P.off_ion_charge + init_sp];
        float M0 = iphys[P.off_ion_mass + init_sp];
        for (int mstep = 0; mstep < 4096; ++mstep) {
            if (px >= 0.0f && px < P.lx && py >= 0.0f && py < P.ly && pz >= 0.0f && pz < P.lz) { hit_ct = true; break; }
            if (eu <= P.ion_ie_min) break;
            int in_mag = (P.n_magnets > 0) ? find_magnet(magnets, P.n_magnets, px, py, pz) : -1;
            int mat = P.mag_world_mat_id;
            float rho = P.mag_world_density;
            float ds = 0.0f;
            if (in_mag >= 0) {
                BeamlineMagnet m = magnets[in_mag];
                mat = static_cast<int>(m.mat_id); rho = m.density_g_cm3;
                float d_ex = dist_exit_magnet(m, px, py, pz, ux, uy, uz);
                bool exiting = (d_ex <= 0.25f);
                ds = exiting ? d_ex : 0.25f;
                float ek = eu * init_A;
                float kappa = Z0 * 2.99792458f / sqrt(fmax(ek * (ek + 2.0f * M0), 1e-6f));
                if (ds > 1e-6f) rk4_lorentz_step(m, kappa, ds, px, py, pz, ux, uy, uz);
                if (exiting) nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
            } else {
                float d_next = 1e30f, t_ct = 1e30f;
                if (intersect_ct_box(px, py, pz, ux, uy, uz, P.lx, P.ly, P.lz, t_ct)) d_next = fmin(d_next, t_ct);
                if (P.n_magnets > 0) d_next = fmin(d_next, dist_enter_any_magnet(magnets, P.n_magnets, px, py, pz, ux, uy, uz));
                if (d_next >= 1e29f) break;
                float slim = (rho > 1e-6f) ? 5.0f : d_next;
                if (d_next <= slim) { ds = d_next; px += ux * (ds + 2e-4f); py += uy * (ds + 2e-4f); pz += uz * (ds + 2e-4f); }
                else { ds = slim; px += ux * ds; py += uy * ds; pz += uz * ds; }
            }
            if (rho > 1e-7f && ds > 1e-6f) {
                float log_eu = log(fmax(eu, P.ion_ie_min));
                float dedx = lookup_ion(iphys, P.off_ion_dedx, P, init_sp, mat, log_eu) * rho;
                float inv_l1 = lookup_ion(iphys, P.off_ion_inv_l1, P, init_sp, mat, log_eu) * rho;
                float deu = fmin(eu, (dedx * ds) / init_A);
                loc_dep_out += deu * init_A;
                eu -= deu;
                apply_msc_vmf(ux, uy, uz, ds * inv_l1, rng);
            }
        }
    } else {
        hit_ct = true;
    }

    if (!hit_ct || eu <= P.ion_ie_min) {
        if (eu <= P.ion_ie_min) loc_dep_out += eu * init_A;
        else                    loc_esc += eu * init_A;
        audit_add(audit, P.enable_audit, AUDIT_DEP_OUT, loc_dep_out);
        audit_add(audit, P.enable_audit, AUDIT_ESC, loc_esc);
        return;
    }

    IonState istack[20];
    int isp = 0;
    istack[isp++] = {px, py, pz, ux, uy, uz, eu, init_sp};

    while (isp > 0) {
        IonState cur = istack[--isp];
        px = cur.px; py = cur.py; pz = cur.pz;
        ux = cur.ux; uy = cur.uy; uz = cur.uz;
        eu = cur.e_mev_u;
        int sp = cur.species;
        float A = iphys[P.off_ion_nucleons + sp];
        float Z = iphys[P.off_ion_charge + sp];
        float M = iphys[P.off_ion_mass + sp];
        float z_m23 = pow(Z, -2.0f / 3.0f);

        int ix = static_cast<int>(px * P.inv_dx);
        int iy = static_cast<int>(py * P.inv_dy);
        int iz = static_cast<int>(pz * P.inv_dz);
        bool ion_done = false;

        for (int step = 0; step < 8192; ++step) {
            if (ix < 0 || ix >= P.nx || iy < 0 || iy >= P.ny || iz < 0 || iz >= P.nz) { loc_esc += eu * A; ion_done = true; break; }
            int vidx = (iz * P.ny + iy) * P.nx + ix;
            float ek = eu * A;
            if (eu <= P.ion_ie_min || ek <= 0.1f) { atomic_add_f32(&edep[vidx], ek); loc_dep_ct += ek; ion_done = true; break; }

            int mat = static_cast<int>(ct_mat[vidx]);
            float rho = ct_rho[vidx];
            float log_eu = log(fmax(eu, P.ion_ie_min));
            float range_cm = lookup_ion(iphys, P.off_ion_range, P, sp, mat, log_eu) / rho;
            if (range_cm < 0.002f) { atomic_add_f32(&edep[vidx], ek); loc_dep_ct += ek; ion_done = true; break; }

            float dedx = lookup_ion(iphys, P.off_ion_dedx, P, sp, mat, log_eu) * rho;
            float sig_inel = lookup_ion(iphys, P.off_ion_sig_inel, P, sp, mat, log_eu) * rho;
            float sig_el   = lookup_ion(iphys, P.off_ion_sig_el, P, sp, mat, log_eu) * rho;
            float sig_nuc  = sig_inel + sig_el;

            float tx = (ux > 1e-12f) ? (((ix + 1) * P.dx - px) / ux) : ((ux < -1e-12f) ? ((ix * P.dx - px) / ux) : 1e30f);
            float ty = (uy > 1e-12f) ? (((iy + 1) * P.dy - py) / uy) : ((uy < -1e-12f) ? ((iy * P.dy - py) / uy) : 1e30f);
            float tz = (uz > 1e-12f) ? (((iz + 1) * P.dz - pz) / uz) : ((uz < -1e-12f) ? ((iz * P.dz - pz) / uz) : 1e30f);
            tx = fmax(tx, 0.0f); ty = fmax(ty, 0.0f); tz = fmax(tz, 0.0f);
            float d_bound = fmin(tx, fmin(ty, tz));

            float s_max = fmin(0.15f * range_cm, fmin(0.05f * ek / fmax(dedx, 1e-6f), 0.15f));
            float s_nuc = (sig_nuc > 1e-12f) ? (-log(pcg_uniform(rng)) / sig_nuc) : 1e30f;
            float ds = fmin(d_bound, fmin(s_max, s_nuc));
            bool hit_nuc = (s_nuc < d_bound && s_nuc < s_max);
            bool hit_bound = (!hit_nuc && d_bound <= s_max);

            float eu_mid = fmax(eu - 0.5f * fmin(ek, dedx * ds) / A, P.ion_ie_min);
            float log_eum = log(eu_mid);
            float de_mean = lookup_ion(iphys, P.off_ion_dedx, P, sp, mat, log_eum) * rho * ds;
            float gamma_r = 1.0f + (eu_mid * A) / M;
            float inv_g2 = 1.0f / (gamma_r * gamma_r);
            float beta2 = fmax(1.0f - inv_g2, 1e-6f);
            float z_eff = Z * (1.0f - exp(-125.0f * sqrt(beta2) * z_m23));
            float ne_cm3 = iphys[P.off_mat_ne_per_g + mat] * rho;
            float var_de = BOHR_CONST * ne_cm3 * z_eff * z_eff * ((1.0f - 0.5f * beta2) / fmax(inv_g2, 1e-4f)) * ds;
            float g0, g1; pcg_gauss2(rng, g0, g1);
            float de = fmin(ek, fmax(0.0f, de_mean + sqrt(fmax(var_de, 0.0f)) * g0));

            atomic_add_f32(&edep[vidx], de);
            loc_dep_ct += de;
            ek -= de; eu = ek / A;
            px += ux * ds; py += uy * ds; pz += uz * ds;
            if (hit_bound) {
                if (tx <= ty && tx <= tz) ix += (ux > 0.0f) ? 1 : -1;
                else if (ty <= tz)        iy += (uy > 0.0f) ? 1 : -1;
                else                      iz += (uz > 0.0f) ? 1 : -1;
            }
            if (eu <= P.ion_ie_min || ek <= 0.1f) {
                if (ix >= 0 && ix < P.nx && iy >= 0 && iy < P.ny && iz >= 0 && iz < P.nz) {
                    atomic_add_f32(&edep[(iz * P.ny + iy) * P.nx + ix], ek); loc_dep_ct += ek;
                } else loc_esc += ek;
                ion_done = true; break;
            }
            apply_msc_vmf(ux, uy, uz, ds * lookup_ion(iphys, P.off_ion_inv_l1, P, sp, mat, log_eum) * rho, rng);

            if (hit_nuc) {
                if (pcg_uniform(rng) * sig_nuc < sig_el) {
                    float pc = sqrt(fmax(ek * (ek + 2.0f * M), 1e-3f));
                    float q_mev = 100.0f * sqrt(-2.0f * log(pcg_uniform(rng)));
                    float sin_half = fmin(0.95f, q_mev / fmax(2.0f * pc, 1e-3f));
                    rotate_dir(ux, uy, uz, 1.0f - 2.0f * sin_half * sin_half, TWO_PI_F * pcg_uniform(rng));
                    float e_rec = fmin(ek * 0.5f, (q_mev * q_mev) / (2.0f * 14900.0f));
                    atomic_add_f32(&edep[vidx], e_rec); loc_dep_ct += e_rec; ek -= e_rec; eu = ek / A;
                } else {
                    float w0 = iphys[P.off_mat_nuc_cat_w + mat * N_NUC_CAT + 0];
                    float w1 = iphys[P.off_mat_nuc_cat_w + mat * N_NUC_CAT + 1];
                    float w2 = iphys[P.off_mat_nuc_cat_w + mat * N_NUC_CAT + 2];
                    int cat = 1;
                    if (sp == 0 && eu < 290.0f) {
                        cat = ((w1 + w2) > 1e-6f && pcg_uniform(rng) * (w1 + w2) >= w1) ? 2 : 1;
                    } else {
                        float rn = pcg_uniform(rng);
                        cat = (rn < w0) ? 0 : ((rn < w0 + w1) ? 1 : 2);
                    }
                    float f_ne = clamp((log(fmax(eu, P.ion_nuc_e_min)) - P.ion_log_nuc_e_min) * P.ion_inv_dlog_nuc_e,
                                       0.0f, static_cast<float>(P.ion_n_nuc_e - 1u));
                    uint ie_b = static_cast<uint>(rint(f_ne));
                    uint io = pcg_next(rng) % P.ion_n_nuc_out;
                    uint bidx = (((static_cast<uint>(sp) * P.ion_n_nuc_cat + static_cast<uint>(cat)) * P.ion_n_nuc_e + ie_b) * P.ion_n_nuc_out) + io;
                    NucOutcome out = nuc_bank[bidx];
                    float e_ref = exp(P.ion_log_nuc_e_min + static_cast<float>(ie_b) / P.ion_inv_dlog_nuc_e);
                    float escale = clamp(eu / fmax(e_ref, 1.0f), 0.1f, 2.0f);
                    float e_loc = fmin(ek, out.local_edep_mev * escale);
                    if (e_loc > 0.0f) { atomic_add_f32(&edep[vidx], e_loc); loc_dep_ct += e_loc; }
                    float e_gam = fmin(fmax(0.0f, ek - e_loc), out.gamma_edep_mev * escale);
                    loc_ngam += e_gam;
                    float e_frags = 0.0f;
                    uint nf = min(out.n_frags, static_cast<uint>(MAX_NUC_FRAGS));
                    for (uint fi = 0u; fi < nf; ++fi) {
                        NucFrag fr = out.frags[fi];
                        int fsp = static_cast<int>(fr.species);
                        float feu = fr.e_mev_u * escale;
                        float f_ek = feu * iphys[P.off_ion_nucleons + fsp];
                        if (feu > P.ion_ie_min && isp < 20) {
                            float fx = ux, fy = uy, fz = uz;
                            rotate_dir(fx, fy, fz, fr.cos_theta, TWO_PI_F * pcg_uniform(rng));
                            istack[isp++] = {px, py, pz, fx, fy, fz, feu, fsp};
                            e_frags += f_ek;
                        } else if (feu > 0.0f) {
                            atomic_add_f32(&edep[vidx], f_ek); loc_dep_ct += f_ek; e_frags += f_ek;
                        }
                    }
                    loc_nqn += ek - e_loc - e_gam - e_frags;
                    ion_done = true; break;
                }
            }
        }
        if (!ion_done) loc_drop += eu * A;
    }
    audit_add(audit, P.enable_audit, AUDIT_DEP_CT, loc_dep_ct);
    audit_add(audit, P.enable_audit, AUDIT_DEP_OUT, loc_dep_out);
    audit_add(audit, P.enable_audit, AUDIT_ESC, loc_esc);
    audit_add(audit, P.enable_audit, AUDIT_NUC_GAMMA, loc_ngam);
    audit_add(audit, P.enable_audit, AUDIT_NUC_Q_NEUT, loc_nqn);
    audit_add(audit, P.enable_audit, AUDIT_DROPPED, loc_drop);
}
