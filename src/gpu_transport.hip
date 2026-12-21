// DalaFlash: Native AMD HIP GPU Monte Carlo Radiation Transport Engine
//
// Key GPU architecture features:
//   - 100% GPU-resident from TOPAS primary sampling to 3D CT DoseToMedium scoring
//   - Hierarchical 8x8x8 super-voxel tiled Woodcock (delta-scattering) photon transport:
//       * Zero fine-voxel boundary stopping for photons across fine CT voxels
//       * Exact per-block, per-energy-band majorant eliminates null-collision waste in air/tissue
//   - Geant4 (opt4) tabulated mass attenuation (PE, Compton, Rayleigh, Pair)
//     and G4EMLOW atomic form factors F(q)^2 & incoherent scattering functions S(q)
//   - Explicit Class-II condensed-history electron/positron transport (restricted dE/dx,
//     mixed multiple Coulomb scattering, Moller delta rays, and Seltzer-Berger bremsstrahlung)
//     supporting both kV secondary electrons and MeV/VHEE primary electron beams

#include "flashmc_engine.hpp"

#include <hip/hip_runtime.h>
#ifdef DALAFLASH_USE_HIPRT
#include <hiprt/hiprt.h>
#include <hiprt/hiprt_device.h>
#ifdef __HIP_DEVICE_COMPILE__
#include <hiprt/impl/hiprt_device_impl.h>
HIPRT_DEVICE bool intersectFunc(
    const uint32_t, const uint32_t, const hiprtFuncTableHeader&, const hiprtRay&, void*, hiprtHit&) {
    return false;
}
HIPRT_DEVICE bool filterFunc(
    const uint32_t, const uint32_t, const hiprtFuncTableHeader&, const hiprtRay&, void*, const hiprtHit&) {
    return false;
}
#endif
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace flashmc {

static constexpr int BLOCK_SHIFT = 3; // 8x8x8 super-voxels
static constexpr int BLOCK_SIZE = 1 << BLOCK_SHIFT;
static constexpr int N_COARSE_E = 32; // Coarse energy bands for super-voxel Woodcock majorants

static constexpr float ME_MEV = 0.51099895f;
static constexpr float INV_HC_MEV_CM = 8.0655439e9f; // 1/(h*c) in MeV^-1 cm^-1
static constexpr float MEV_TO_JOULE = 1.602176634e-13f;
static constexpr float PI_F = 3.14159265358979323846f;
static constexpr float TWO_PI_F = 6.28318530717958647692f;

#define HIP_CHECK(call)                                                                 \
    do {                                                                                \
        hipError_t err__ = (call);                                                      \
        if (err__ != hipSuccess) {                                                      \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n",                        \
                         static_cast<int>(err__), hipGetErrorString(err__),             \
                         __FILE__, __LINE__);                                           \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

#ifdef DALAFLASH_USE_HIPRT
#define HIPRT_CHECK(call)                                                               \
    do {                                                                                \
        hiprtError err__ = (call);                                                      \
        if (err__ != hiprtSuccess) {                                                    \
            std::fprintf(stderr, "HIPRT error %d at %s:%d\n",                           \
                         static_cast<int>(err__), __FILE__, __LINE__);                  \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)
#endif

struct DeviceBeamline {
#ifdef DALAFLASH_USE_HIPRT
    hiprtGeometry geom;
#endif
    const BeamlineSolid* solids;
    const BeamlineTriMeta* tri_meta;
    int n_solids;
    int world_mat_id;
    float world_density;
    float bbox_min[3];
    float bbox_max[3];
    float esc_min[3];
    float esc_max[3];

    // Conservative 3D Euclidean Distance Field (cm) to nearest beamline triangle
    const float* safety_grid;
    int snx, sny, snz;
    float s_min_x, s_min_y, s_min_z;
    float s_inv_h;

    // Per-solid Geant4-matched 0.05 mm electron range-cut tables ([n_solids] & [n_solids * n_e])
    const float* solid_tcut_mev;
    const float* solid_dedx_r;   // MeV / cm (already multiplied by rho!)
    const float* solid_sig_ioni; // 1 / cm   (already multiplied by rho!)
};

struct DevicePhysics {
    uint32_t n_mat;
    uint32_t n_e;
    uint32_t n_q;
    float log_e_min;
    float inv_dlog_e;
    float log_q_min;
    float inv_dlog_q;
    float e_min;
    float e_max;
    float delta_cut_mev;
    uint32_t has_sbq1;
    uint32_t has_msc1;

    const float* mu_pe;
    const float* mu_comp;
    const float* mu_rayl;
    const float* mu_pair;
    const float* e_dedx_tot;
    const float* e_dedx_rad;
    const float* e_dedx_r;
    const float* e_sigma_ioni;
    const float* e_sigma_brem;
    const float* e_range;
    const float* e_inv_lambda1;
    const float* mat_x0_g_cm2;
    const float* mat_zeff;
    const float* mat_z_cbrt;
    const float* sf_norm;
    const float* ff2_norm;
};

struct DeviceIonPhysics {
    uint32_t n_species;
    uint32_t n_mat;
    uint32_t n_ie;
    uint32_t n_nuc_cat;
    uint32_t n_nuc_e;
    uint32_t n_nuc_out;
    float ie_min;
    float ie_max;
    float log_ie_min;
    float inv_dlog_ie;
    float nuc_e_min;
    float nuc_e_max;
    float log_nuc_e_min;
    float inv_dlog_nuc_e;

    const float* ion_mass_mev;
    const float* ion_charge;
    const float* ion_nucleons;
    const float* mat_ne_per_g;
    const float* mat_nuc_cat_w;
    const float* ion_dedx;
    const float* ion_range;
    const float* ion_inv_lambda1;
    const float* ion_sigma_inel;
    const float* ion_sigma_el;
    const NucOutcome* nuc_bank;
};

struct DeviceMagnets {
    const BeamlineMagnet* magnets;
    int n_magnets;
    int world_mat_id;
    float world_density;
};

enum AuditSlot : int {
    AUDIT_INIT       = 0,
    AUDIT_DEP_CT     = 1,
    AUDIT_DEP_OUT    = 2,
    AUDIT_ESC        = 3,
    AUDIT_MASS_NET   = 4,
    AUDIT_NUC_GAMMA  = 5,
    AUDIT_NUC_Q_NEUT = 6,
    AUDIT_DROPPED    = 7,
    N_AUDIT_SLOTS    = 8
};

__device__ __forceinline__ void audit_add(double* audit, int slot, double val_mev) {
    if (audit == nullptr) return;
    // Warp-level sum reduces global double atomic contention by up to 32x when --energy-audit is on
    unsigned long long mask = static_cast<unsigned long long>(__ballot(1));
    if (mask == 0xFFFFFFFFULL) {
        for (int off = 16; off > 0; off >>= 1) {
            val_mev += __shfl_down(val_mev, off);
        }
        if (__lane_id() == 0 && val_mev != 0.0) {
            atomicAdd(&audit[slot], val_mev);
        }
    } else if (val_mev != 0.0) {
        atomicAdd(&audit[slot], val_mev);
    }
}

// Warp-aggregated atomic slot allocation (1 atomicAdd per active wave instead of 32)
__device__ __forceinline__ uint32_t wf_warp_alloc(uint32_t* global_cnt) {
    unsigned long long mask = static_cast<unsigned long long>(__ballot(1));
    uint32_t total = __popcll(mask);
    uint32_t leader = static_cast<uint32_t>(__ffsll(mask) - 1);
    uint32_t lane = __lane_id();
    uint32_t base = 0;
    if (lane == leader) {
        base = atomicAdd(global_cnt, total);
    }
    base = __shfl(base, leader);
    uint32_t rank = __popcll(mask & ((1ULL << lane) - 1ULL));
    return base + rank;
}

__device__ __forceinline__ void wf_push_p(
    PhspParticle* dst, uint32_t* cnt, uint32_t cap,
    float px, float py, float pz, float ux, float uy, float uz, float e_mev, float weight_tag,
    double* audit = nullptr) {
    uint32_t slot = wf_warp_alloc(cnt);
    if (slot < cap) {
        dst[slot] = {px, py, pz, ux, uy, uz, e_mev, weight_tag};
    } else {
        audit_add(audit, AUDIT_DROPPED, static_cast<double>(e_mev) * static_cast<double>(fabsf(weight_tag)));
    }
}

__device__ __forceinline__ void wf_push_ps(
    PhspParticle* dst, int16_t* sid_dst, uint32_t* cnt, uint32_t cap,
    float px, float py, float pz, float ux, float uy, float uz, float e_mev, float weight_tag, int sid,
    double* audit = nullptr) {
    uint32_t slot = wf_warp_alloc(cnt);
    if (slot < cap) {
        dst[slot] = {px, py, pz, ux, uy, uz, e_mev, weight_tag};
        sid_dst[slot] = static_cast<int16_t>(sid);
    } else {
        audit_add(audit, AUDIT_DROPPED, static_cast<double>(e_mev) * static_cast<double>(fabsf(weight_tag)));
    }
}

__device__ __forceinline__ float lookup_ion(
    const float* __restrict__ table, const DeviceIonPhysics& iph, int sp, int mat, float log_eu) {
    float f = (log_eu - iph.log_ie_min) * iph.inv_dlog_ie;
    f = fminf(fmaxf(f, 0.0f), static_cast<float>(iph.n_ie - 1) - 1e-4f);
    int idx = static_cast<int>(f);
    float frac = f - static_cast<float>(idx);
    size_t base = (static_cast<size_t>(sp) * iph.n_mat + static_cast<size_t>(mat)) * iph.n_ie + static_cast<size_t>(idx);
    return table[base] + frac * (table[base + 1] - table[base]);
}

struct ParticleState {
    float px, py, pz;
    float ux, uy, uz;
    float e_mev;
    int is_pos; // 1 for positron (annihilates into two 511 keV photons at rest), 0 for electron/photon
};

struct DeviceBeamlineDiag {
    int enabled;
    int n_planes;
    int n_solids;
    float z0_cm;
    float inv_dz_plane;
    float core_e_thresh_mev;          // e.g., 0.10 * E0 (20 MeV for 200 MeV beam)
    float hi_e_thresh_mev;            // e.g., 0.50 * E0 (100 MeV for 200 MeV beam)
    double* plane_data;               // [n_planes * 11]: core(n,x,x2,y,y2), all_chan(n,x,x2,y,y2), gamma(n)
    unsigned long long* solid_entries;// [n_solids * 2]: [0..n-1]=all, [n..2n-1]=hi-E
    unsigned long long* counters;     // [4]: n_pipe_hits, n_ct_e, n_ct_pos, n_ct_g
    double* enter_e_mev;              // [3]: ct_e_mev, ct_pos_mev, ct_g_mev
};

__device__ __forceinline__ void diag_record_plane_point(
    const DeviceBeamlineDiag& dg, int k, float x, float y, bool is_gamma, float e_mev, float weight) {
    if (!dg.enabled || k < 0 || k >= dg.n_planes) return;
    double* row = dg.plane_data + static_cast<size_t>(k) * 11u;
    double dw = static_cast<double>(weight);
    if (is_gamma) {
        atomicAdd(&row[10], dw);
    } else {
        double dx = static_cast<double>(x);
        double dy = static_cast<double>(y);
        if (e_mev >= dg.core_e_thresh_mev) {
            atomicAdd(&row[0], dw);
            atomicAdd(&row[1], dw * dx);
            atomicAdd(&row[2], dw * dx * dx);
            atomicAdd(&row[3], dw * dy);
            atomicAdd(&row[4], dw * dy * dy);
        }
        atomicAdd(&row[5], dw);
        atomicAdd(&row[6], dw * dx);
        atomicAdd(&row[7], dw * dx * dx);
        atomicAdd(&row[8], dw * dy);
        atomicAdd(&row[9], dw * dy * dy);
    }
}

__device__ __forceinline__ void diag_record_segment(
    const DeviceBeamlineDiag& dg,
    float x0, float y0, float z0,
    float x1, float y1, float z1,
    bool is_gamma, float e_mev, bool in_channel, float weight) {
    if (!dg.enabled || !in_channel || z1 <= z0) return;
    float f0 = (z0 - dg.z0_cm) * dg.inv_dz_plane;
    float f1 = (z1 - dg.z0_cm) * dg.inv_dz_plane;
    int k0 = static_cast<int>(floorf(f0)) + 1; // strictly > z0
    int k1 = static_cast<int>(floorf(f1));     // <= z1
    if (k0 < 0) k0 = 0;
    if (k1 >= dg.n_planes) k1 = dg.n_planes - 1;
    if (k0 > k1) return;
    float inv_dz_seg = 1.0f / (z1 - z0);
    float dz_plane = 1.0f / dg.inv_dz_plane;
    for (int k = k0; k <= k1; ++k) {
        float zk = dg.z0_cm + static_cast<float>(k) * dz_plane;
        float t = fminf(1.0f, fmaxf(0.0f, (zk - z0) * inv_dz_seg));
        diag_record_plane_point(dg, k, x0 + t * (x1 - x0), y0 + t * (y1 - y0), is_gamma, e_mev, weight);
    }
}

__device__ __forceinline__ void diag_record_ct_entry(
    const DeviceBeamlineDiag& dg, bool is_gamma, int is_pos, float e_mev) {
    if (!dg.enabled) return;
    if (is_gamma) {
        atomicAdd(&dg.counters[3], 1ULL);
        atomicAdd(&dg.enter_e_mev[2], static_cast<double>(e_mev));
    } else if (is_pos) {
        atomicAdd(&dg.counters[2], 1ULL);
        atomicAdd(&dg.enter_e_mev[1], static_cast<double>(e_mev));
    } else {
        atomicAdd(&dg.counters[1], 1ULL);
        atomicAdd(&dg.enter_e_mev[0], static_cast<double>(e_mev));
    }
}

__device__ __forceinline__ void diag_record_solid_entry(
    const DeviceBeamlineDiag& dg, int solid_id, float solid_rho, float e_mev) {
    if (!dg.enabled || solid_id < 0 || solid_id >= dg.n_solids) return;
    atomicAdd(&dg.solid_entries[solid_id], 1ULL);
    if (solid_rho >= 1.0f) {
        atomicAdd(&dg.counters[0], 1ULL);
        if (e_mev >= dg.hi_e_thresh_mev) {
            atomicAdd(&dg.solid_entries[dg.n_solids + solid_id], 1ULL);
        }
    }
}

struct DeviceCT {
    int nx, ny, nz;
    float dx, dy, dz;
    float inv_dx, inv_dy, inv_dz;
    float lx, ly, lz;

    // 8x8x8 super-voxel majorant grid for tiled Woodcock tracking
    int bnx, bny, bnz;
    float bdx, bdy, bdz;
    float inv_bdx, inv_bdy, inv_bdz;
    float inv_dlog_ec; // coarse energy band mapping

    const uint8_t* mat_id;
    const float* density;
    const float* block_sigma_max; // [block_idx * N_COARSE_E + k] in 1/cm
    float* energy_dep_mev;        // [nz * ny * nx]
    double* energy_audit;         // optional [N_AUDIT_SLOTS] energy balance counters (nullptr when off)
    DeviceBeamlineDiag diag;      // optional beamline envelope & transmission monitors
};

// Fast, high-quality PCG32 PRNG per GPU thread
struct Pcg32 {
    uint64_t state;
    uint64_t inc;

    __device__ __forceinline__ void seed(uint64_t initstate, uint64_t initseq) {
        state = 0u;
        inc = (initseq << 1u) | 1u;
        next_u32();
        state += initstate;
        next_u32();
    }

    __device__ __forceinline__ uint32_t next_u32() {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31u));
    }

    // Uniform in (0, 1) strictly avoiding exact 0 for log()
    __device__ __forceinline__ float uniform() {
        return (static_cast<float>(next_u32() >> 8) + 0.5f) * (1.0f / 16777216.0f);
    }

    __device__ __forceinline__ void gauss2(float& g0, float& g1) {
        float u1 = uniform();
        float u2 = uniform();
        float r = sqrtf(-2.0f * logf(u1));
        float phi = TWO_PI_F * u2;
        g0 = r * cosf(phi);
        g1 = r * sinf(phi);
    }
};

__device__ __forceinline__ float lookup_e(const float* table, const DevicePhysics& ph, int mat, float log_e) {
    float f = (log_e - ph.log_e_min) * ph.inv_dlog_e;
    f = fminf(fmaxf(f, 0.0f), static_cast<float>(ph.n_e - 1) - 1e-5f);
    int i0 = static_cast<int>(f);
    float t = f - static_cast<float>(i0);
    int base = mat * static_cast<int>(ph.n_e) + i0;
    return table[base] + t * (table[base + 1] - table[base]);
}

// Invert the cut-conditioned Seltzer-Berger distribution (v4/v5 SBQ1). Interpolate
// log energy fractions so both endpoints track the actual kinetic energy.
__device__ __forceinline__ float sample_sb_photon(const DevicePhysics& P,
                                                  int mat, float energy, float u) {
    if (energy <= P.delta_cut_mev) return 0.0f;
    const float b = fminf(fmaxf((logf(energy) - P.log_e_min) * P.inv_dlog_e, 0.0f),
                          float(P.n_e - 1u));
    const unsigned i = min(unsigned(b), unsigned(P.n_e - 2u));
    const float p = fminf(fmaxf(u, 0.0f), 1.0f) * 256.0f;
    const unsigned j = min(unsigned(p), 255u);
    const float t = p - float(j);
    const float* q = P.e_sigma_brem + P.n_mat * P.n_e
        + (unsigned(mat) * P.n_e + i) * 257u + j;
    const float lo = q[0] + t * (q[1] - q[0]);
    const float hi = q[257] + t * (q[258] - q[257]);
    const float h = lo + (b - float(i)) * (hi - lo);
    return fminf(energy, P.delta_cut_mev * expf(h * logf(energy / P.delta_cut_mev)));
}

__device__ __forceinline__ float sample_brem_photon(const DevicePhysics& P,
                                                    int mat, float energy, Pcg32& rng) {
    if (P.has_sbq1) {
        return sample_sb_photon(P, mat, energy, rng.uniform());
    }
    float log_cut = logf(P.delta_cut_mev);
    float log_en = logf(energy);
    float k = P.delta_cut_mev;
    for (int tries = 0; tries < 32; ++tries) {
        k = expf(log_cut + rng.uniform() * (log_en - log_cut));
        float f = k / energy;
        if (rng.uniform() <= 1.0f - f + 0.75f * f * f) break;
    }
    return fminf(k, energy);
}

__device__ __forceinline__ float lookup_q(const float* table, const DevicePhysics& ph, int mat, float q_inv_cm) {
    if (q_inv_cm <= 1.0e5f) {
        return table[mat * static_cast<int>(ph.n_q)];
    }
    float f = (logf(q_inv_cm) - ph.log_q_min) * ph.inv_dlog_q;
    if (f >= static_cast<float>(ph.n_q - 1)) {
        return table[mat * static_cast<int>(ph.n_q) + ph.n_q - 1];
    }
    f = fmaxf(f, 0.0f);
    int i0 = static_cast<int>(f);
    float t = f - static_cast<float>(i0);
    int base = mat * static_cast<int>(ph.n_q) + i0;
    return table[base] + t * (table[base + 1] - table[base]);
}

// Rotate unit vector (ux, uy, uz) by precomputed (cos_t, sin_t) and azimuth phi
__device__ __forceinline__ void rotate_dir_cs(
    float& ux, float& uy, float& uz, float cos_t, float sin_t, float phi) {
    float sp, cp;
    sincosf(phi, &sp, &cp);
    float sin_t_cp = sin_t * cp;
    float sin_t_sp = sin_t * sp;

    float vx, vy, vz, wx, wy, wz;
    if (fabsf(uz) < 0.9f) {
        float r2 = ux * ux + uy * uy;
        float inv_r = rsqrtf(r2);
        vx = ux * uz * inv_r;
        vy = uy * uz * inv_r;
        vz = -r2 * inv_r;
        wx = -uy * inv_r;
        wy = ux * inv_r;
        wz = 0.0f;
    } else {
        // Exact singularity-free orthonormal basis near +/-z (preserves sub-mrad VHEE & ion angles!)
        float inv_r = rsqrtf(uy * uy + uz * uz);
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
    float inv_len = rsqrtf(nx * nx + ny * ny + nz * nz);
    ux = nx * inv_len;
    uy = ny * inv_len;
    uz = nz * inv_len;
}

// Rotate unit vector (ux, uy, uz) by polar angle cos_theta and azimuth phi
__device__ __forceinline__ void rotate_dir(float& ux, float& uy, float& uz, float cos_t, float phi) {
    float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
    rotate_dir_cs(ux, uy, uz, cos_t, sin_t, phi);
}

// Small-angle-exact rotation using omc = 1 - cos(theta) in [0, 2] (immune to 1 - cos^2 cancellation!)
__device__ __forceinline__ void rotate_dir_omc(float& ux, float& uy, float& uz, float omc, float phi) {
    omc = fminf(2.0f, fmaxf(0.0f, omc));
    float sin_t = sqrtf(fmaxf(0.0f, omc * (2.0f - omc)));
    rotate_dir_cs(ux, uy, uz, 1.0f - omc, sin_t, phi);
}

// Fast exact first-moment von Mises-Fisher multiple scattering (<cos theta> = exp(-u_tot))
__device__ __forceinline__ void apply_msc_vmf(
    float& ux, float& uy, float& uz, float u_tot, Pcg32& rng) {
    if (u_tot <= 1e-14f) return;
    if (u_tot < 0.02f) {
        float omc = fminf(2.0f, -u_tot * (1.0f - 0.5f * u_tot) * logf(rng.uniform()));
        rotate_dir_omc(ux, uy, uz, omc, TWO_PI_F * rng.uniform());
        return;
    }
    float cos_t;
    if (u_tot > 8.0f) {
        cos_t = 2.0f * rng.uniform() - 1.0f; // Fully diffused isotropic direction
    } else {
        float m = expf(-u_tot);
        float kappa = m * (3.0f - m * m) / fmaxf(1.0f - m * m, 1e-6f);
        if (kappa > 20.0f) {
            float omc = fminf(2.0f, -logf(rng.uniform()) / kappa);
            rotate_dir_omc(ux, uy, uz, omc, TWO_PI_F * rng.uniform());
            return;
        } else {
            float w = 1.0f - rng.uniform() * (1.0f - expf(-2.0f * kappa));
            cos_t = fmaxf(-1.0f, fminf(1.0f, 1.0f + logf(fmaxf(w, 1e-30f)) / kappa));
        }
    }
    rotate_dir(ux, uy, uz, cos_t, TWO_PI_F * rng.uniform());
}

// Step-invariant Class-II Mixed Multiple Scattering (exact Dirac-Mott screened-Rutherford
// (1 - beta^2 * u)/(u + A)^2 hard scatters via Poisson thinning + soft VMF core matching
// Geant4's exact 1/lambda_1). Accurately reproduces the narrow Moliere/Goudsmit-Saunderson
// core, relativistic helicity suppression of 180-deg backscatter, and 1/theta^4 tail in
// thin foils, air gaps, heavy collimators, and CT voxels with zero step-size bias.
__device__ __forceinline__ void apply_msc_mixed(
    float& ux, float& uy, float& uz,
    float u_tot, float zeff, float z_cbrt, float e_mid, Pcg32& rng) {
    if (u_tot <= 1e-14f) return;

    constexpr float INV_ALPHA = 137.035999f;
    constexpr float ALPHA_OVER_TF = 1.0f / (INV_ALPHA * 0.8853f);
    constexpr float K_HARD = 32.0f;

    float p2 = fmaxf(e_mid * (e_mid + 2.0f * ME_MEV), 1e-9f);
    float e_tot = e_mid + ME_MEV;
    float beta2 = fminf(1.0f, fmaxf(p2 / (e_tot * e_tot), 1e-9f));
    float z_eff = fmaxf(zeff, 1.0f);
    float chi0 = ALPHA_OVER_TF * ME_MEV * z_cbrt * rsqrtf(p2);
    float az_b = (z_eff / INV_ALPHA) * rsqrtf(beta2);
    // Exact Moliere screening down to 350 MeV (A ~ 2e-10 in water/air at 250 MeV)
    float A = fmaxf(0.25f * chi0 * chi0 * (1.13f + 3.76f * az_b * az_b), 1e-13f);

    // Exact closed-form transport integral I(x) = int_0^x u*(1 - beta^2*u)/(u + A)^2 du
    auto mott_moment = [&](float x) -> float {
        float xpA = x + A;
        float inv_xpA = 1.0f / xpA;
        float log_term = log1pf(x / A);
        float i_ruth = log_term - x * inv_xpA;
        float i_spin = x - 2.0f * A * log_term + A * x * inv_xpA;
        return fmaxf(i_ruth - beta2 * i_spin, 0.0f);
    };

    float inv_1pA = 1.0f / (1.0f + A);
    float i_tot = fmaxf(mott_moment(1.0f), 1e-6f);
    float max_inv = 1.0f / A;
    // Exact K_HARD=32 on thin foils/small steps (zero thin-step Poisson overhead); cap mean hard
    // scatters <= 2.0 on large bulk steps while preserving exact 1/lambda_1 split on [0, 1].
    float k_eff = fminf(K_HARD, 2.0f / fmaxf(u_tot, 1e-6f));
    float inv_uc_A = 2.0f * k_eff * i_tot + inv_1pA;

    float u_soft, lam_prop;
    if (inv_uc_A >= max_inv) {
        // Ultra-low energy / ultra-thin step: automatic exact analog Dirac-Mott single scattering
        inv_uc_A = max_inv;
        u_soft = 0.0f;
        lam_prop = u_tot * (max_inv - inv_1pA) / (2.0f * i_tot);
    } else {
        float uc_p_A = 1.0f / inv_uc_A;
        float u_c = fmaxf(0.0f, uc_p_A - A);
        float i_soft = mott_moment(u_c);
        float f_soft = fminf(1.0f, fmaxf(0.0f, i_soft / i_tot));
        u_soft = u_tot * f_soft;
        lam_prop = k_eff * u_tot;
    }

    // 1. Soft multiple-scattering core (exact VMF on [0, u_c], small-angle cancellation-free)
    if (u_soft > 1e-14f) {
        if (u_soft < 0.02f) {
            float omc = fminf(2.0f, -u_soft * (1.0f - 0.5f * u_soft) * logf(rng.uniform()));
            rotate_dir_omc(ux, uy, uz, omc, TWO_PI_F * rng.uniform());
        } else {
            float m = expf(-u_soft);
            float kappa = m * (3.0f - m * m) / fmaxf(1.0f - m * m, 1e-6f);
            if (kappa > 20.0f) {
                float omc = fminf(2.0f, -logf(rng.uniform()) / kappa);
                rotate_dir_omc(ux, uy, uz, omc, TWO_PI_F * rng.uniform());
            } else {
                float w = 1.0f - rng.uniform() * (1.0f - expf(-2.0f * kappa));
                float cos_t = fmaxf(-1.0f, fminf(1.0f, 1.0f + logf(fmaxf(w, 1e-30f)) / kappa));
                rotate_dir(ux, uy, uz, cos_t, TWO_PI_F * rng.uniform());
            }
        }
    }

    // 2. Exact Poisson-thinned hard Dirac-Mott scatters on [u_c, 1]
    if (lam_prop > 1e-14f) {
        float span = inv_uc_A - inv_1pA;
        if (lam_prop < 1e-3f) {
            // Avoid float32 exp(-lam_prop) == 1.0f underflow on tiny VHEE air/magnet steps
            if (rng.uniform() < lam_prop) {
                float inv_uA = inv_uc_A - rng.uniform() * span;
                float u_h = fminf(1.0f, fmaxf(0.0f, 1.0f / inv_uA - A));
                if (rng.uniform() <= 1.0f - beta2 * u_h) {
                    rotate_dir_omc(ux, uy, uz, 2.0f * u_h, TWO_PI_F * rng.uniform());
                }
            }
        } else {
            float L = expf(-fminf(lam_prop, 20.0f));
            float prod = 1.0f;
            for (int k = 0; k < 24; ++k) {
                prod *= rng.uniform();
                if (prod <= L) break;
                float inv_uA = inv_uc_A - rng.uniform() * span;
                float u_h = fminf(1.0f, fmaxf(0.0f, 1.0f / inv_uA - A));
                // Exact Dirac-Mott spin-helicity thinning: accept with probability (1 - beta^2 * u_h)
                if (rng.uniform() <= 1.0f - beta2 * u_h) {
                    rotate_dir_omc(ux, uy, uz, 2.0f * u_h, TWO_PI_F * rng.uniform());
                }
            }
        }
    }
}

// v5 MSC1 tabulated screened mixed multiple scattering:
// Row layout (133 floats per mat,E): full first moment, soft moment, hard collision rate,
// Moller moment (added only on paths without explicit knock-ons), and 129 log(1-cos) inverse CDF
// points at 1 - (1 - i/128)^4. All rates are per g/cm^2.
__device__ __forceinline__ void apply_msc_table(
    const float* table, const DevicePhysics& P, int mat,
    float& ux, float& uy, float& uz, float mass,
    float e_mid, bool explicit_delta, Pcg32& rng) {
    if (mass <= 0.0f) return;
    float f = fminf(fmaxf((logf(e_mid) - P.log_e_min) * P.inv_dlog_e, 0.0f), float(P.n_e - 1u));
    int i = (int(f) < int(P.n_e) - 1 ? int(f) : int(P.n_e) - 2);
    float a = f - float(i);
    const float* r = table + P.n_mat * P.n_e + 133u * (unsigned(mat) * P.n_e + unsigned(i));
    const float* s = r + 133;
    float soft = r[1] + a * (s[1] - r[1]);
    if (!explicit_delta) soft += r[3] + a * (s[3] - r[3]);
    apply_msc_vmf(ux, uy, uz, mass * soft, rng);
    float mean = mass * (r[2] + a * (s[2] - r[2]));
    if (mean <= 0.0f) return;
    for (float arrival = -logf(rng.uniform()); arrival < mean; arrival -= logf(rng.uniform())) {
        const float* q = (rng.uniform() * mean < mass * a * s[2] ? s : r) + 4;
        float u = 128.0f * (1.0f - sqrtf(sqrtf(rng.uniform())));
        int j = int(fminf(127.0f, fmaxf(0.0f, u)));
        float omc = expf(q[j] + (u - float(j)) * (q[j + 1] - q[j]));
        rotate_dir_omc(ux, uy, uz, omc, TWO_PI_F * rng.uniform());
    }
}

__device__ __forceinline__ void apply_msc_electron(
    const DevicePhysics& ph, int mat,
    float& ux, float& uy, float& uz,
    float ds, float rho, float inv_l1, float e_mid,
    bool explicit_delta, Pcg32& rng) {
    if (ph.has_msc1) {
        apply_msc_table(ph.e_inv_lambda1, ph, mat, ux, uy, uz, ds * rho, e_mid, explicit_delta, rng);
    } else {
        apply_msc_mixed(ux, uy, uz, ds * inv_l1, ph.mat_zeff[mat], ph.mat_z_cbrt[mat], e_mid, rng);
    }
}

// Intersect ray (p, d) with arbitrary AABB [bmin, bmax]
__device__ __forceinline__ bool intersect_aabb(
    float px, float py, float pz,
    float dx, float dy, float dz,
    const float bmin[3], const float bmax[3],
    float& t_enter, float& t_exit) {
    float tmin = 0.0f;
    float tmax = 1e30f;

    auto slab = [&](float p, float d, float lo, float hi) -> bool {
        if (fabsf(d) < 1e-12f) {
            return (p >= lo && p <= hi);
        }
        float inv_d = 1.0f / d;
        float t0 = (lo - p) * inv_d;
        float t1 = (hi - p) * inv_d;
        if (t0 > t1) {
            float tmp = t0; t0 = t1; t1 = tmp;
        }
        tmin = fmaxf(tmin, t0);
        tmax = fminf(tmax, t1);
        return tmin <= tmax;
    };

    if (!slab(px, dx, bmin[0], bmax[0])) return false;
    if (!slab(py, dy, bmin[1], bmax[1])) return false;
    if (!slab(pz, dz, bmin[2], bmax[2])) return false;
    if (tmax <= 0.0f) return false;
    t_enter = tmin;
    t_exit = tmax;
    return true;
}

// Intersect ray (p, d) with AABB [0, Lx] x [0, Ly] x [0, Lz]
// Returns true if ray enters or starts inside the box; t_enter >= 0 is distance to entry.
__device__ __forceinline__ bool intersect_ct_box(
    float px, float py, float pz,
    float dx, float dy, float dz,
    float lx, float ly, float lz,
    float& t_enter) {
    float tmin = 0.0f;
    float tmax = 1e30f;

    auto slab = [&](float p, float d, float L) -> bool {
        if (fabsf(d) < 1e-12f) {
            return (p >= 0.0f && p <= L);
        }
        float inv_d = 1.0f / d;
        float t0 = (0.0f - p) * inv_d;
        float t1 = (L - p) * inv_d;
        if (t0 > t1) {
            float tmp = t0; t0 = t1; t1 = tmp;
        }
        tmin = fmaxf(tmin, t0);
        tmax = fminf(tmax, t1);
        return tmin <= tmax;
    };

    if (!slab(px, dx, lx)) return false;
    if (!slab(py, dy, ly)) return false;
    if (!slab(pz, dz, lz)) return false;
    if (tmax <= 0.0f) return false;
    t_enter = tmin;
    return true;
}

// ============================================================================
// Magnetic Beamline Optics (Quadrupole & Dipole RK4 Relativistic Lorentz Stepper)
// Shared by both pure-magnet EM/ion transport and unified beamline+magnet wavefronts
// ============================================================================

__device__ __forceinline__ void eval_magnet_B(
    const BeamlineMagnet& m, float px, float py, float pz,
    float& bx, float& by, float& bz) {
    if (m.field_type == MAGNET_QUADRUPOLE) {
        // Exact TOPAS TsMagneticFieldQuadrupole: B_local = (grad_x * y_local, grad_y * x_local, 0)
        bx = m.grad_x_t_per_cm * (py - m.center_ct_cm[1]);
        by = m.grad_y_t_per_cm * (px - m.center_ct_cm[0]);
        bz = 0.0f;
    } else {
        bx = m.grad_x_t_per_cm;
        by = m.grad_y_t_per_cm;
        bz = m.field_z_t;
    }
}

__device__ __forceinline__ bool point_in_magnet(const BeamlineMagnet& m, float px, float py, float pz) {
    return fabsf(px - m.center_ct_cm[0]) <= m.half_len_cm[0] &&
           fabsf(py - m.center_ct_cm[1]) <= m.half_len_cm[1] &&
           fabsf(pz - m.center_ct_cm[2]) <= m.half_len_cm[2];
}

__device__ __forceinline__ int find_magnet(const DeviceMagnets& dm, float px, float py, float pz) {
    for (int mi = 0; mi < dm.n_magnets; ++mi) {
        if (point_in_magnet(dm.magnets[mi], px, py, pz)) return mi;
    }
    return -1;
}

__device__ __forceinline__ float dist_exit_magnet(
    const BeamlineMagnet& m, float px, float py, float pz, float ux, float uy, float uz) {
    float tx = (ux > 1e-12f) ? ((m.center_ct_cm[0] + m.half_len_cm[0] - px) / ux)
             : ((ux < -1e-12f) ? ((m.center_ct_cm[0] - m.half_len_cm[0] - px) / ux) : 1e30f);
    float ty = (uy > 1e-12f) ? ((m.center_ct_cm[1] + m.half_len_cm[1] - py) / uy)
             : ((uy < -1e-12f) ? ((m.center_ct_cm[1] - m.half_len_cm[1] - py) / uy) : 1e30f);
    float tz = (uz > 1e-12f) ? ((m.center_ct_cm[2] + m.half_len_cm[2] - pz) / uz)
             : ((uz < -1e-12f) ? ((m.center_ct_cm[2] - m.half_len_cm[2] - pz) / uz) : 1e30f);
    return fmaxf(0.0f, fminf(tx, fminf(ty, tz)));
}

__device__ __forceinline__ float dist_enter_any_magnet(
    const DeviceMagnets& dm, float px, float py, float pz, float ux, float uy, float uz) {
    float d_min = 1e30f;
    for (int mi = 0; mi < dm.n_magnets; ++mi) {
        const BeamlineMagnet& m = dm.magnets[mi];
        float bmin[3] = {m.center_ct_cm[0] - m.half_len_cm[0],
                         m.center_ct_cm[1] - m.half_len_cm[1],
                         m.center_ct_cm[2] - m.half_len_cm[2]};
        float bmax[3] = {m.center_ct_cm[0] + m.half_len_cm[0],
                         m.center_ct_cm[1] + m.half_len_cm[1],
                         m.center_ct_cm[2] + m.half_len_cm[2]};
        float tin = 1e30f, tout = 0.0f;
        if (intersect_aabb(px, py, pz, ux, uy, uz, bmin, bmax, tin, tout) && tin > 1e-5f) {
            d_min = fminf(d_min, tin);
        }
    }
    return d_min;
}

__device__ __forceinline__ void nudge_out_of_magnet(
    const BeamlineMagnet& m, float ux, float uy, float uz, float d_ex,
    float& px, float& py, float& pz) {
    float nudge = (d_ex < 1e-4f) ? 2e-3f : 1e-3f;
    px += ux * nudge;
    py += uy * nudge;
    pz += uz * nudge;
    if (point_in_magnet(m, px, py, pz)) {
        float dx_m = m.half_len_cm[0] - fabsf(px - m.center_ct_cm[0]);
        float dy_m = m.half_len_cm[1] - fabsf(py - m.center_ct_cm[1]);
        float dz_m = m.half_len_cm[2] - fabsf(pz - m.center_ct_cm[2]);
        if (dx_m <= dy_m && dx_m <= dz_m) px += (px >= m.center_ct_cm[0] ? 2e-3f : -2e-3f);
        else if (dy_m <= dz_m)            py += (py >= m.center_ct_cm[1] ? 2e-3f : -2e-3f);
        else                              pz += (pz >= m.center_ct_cm[2] ? 2e-3f : -2e-3f);
    }
}

// Exact 4-stage Runge-Kutta relativistic Lorentz integrator: dr/ds = u, du/ds = kappa * (u x B)
// kappa [cm^-1 T^-1] = q_charge * 2.99792458 / pc_mev
__device__ __forceinline__ void rk4_lorentz_step(
    const BeamlineMagnet& m, float kappa, float ds,
    float& px, float& py, float& pz,
    float& ux, float& uy, float& uz) {
    auto deriv_u = [&](float rx, float ry, float rz, float vx, float vy, float vz,
                       float& dux, float& duy, float& duz) {
        float bx, by, bz;
        eval_magnet_B(m, rx, ry, rz, bx, by, bz);
        dux = kappa * (vy * bz - vz * by);
        duy = kappa * (vz * bx - vx * bz);
        duz = kappa * (vx * by - vy * bx);
    };
    auto renorm = [](float& vx, float& vy, float& vz) {
        float inv = rsqrtf(fmaxf(vx * vx + vy * vy + vz * vz, 1e-24f));
        vx *= inv; vy *= inv; vz *= inv;
    };

    float k1x, k1y, k1z;
    deriv_u(px, py, pz, ux, uy, uz, k1x, k1y, k1z);

    float r2x = px + 0.5f * ds * ux, r2y = py + 0.5f * ds * uy, r2z = pz + 0.5f * ds * uz;
    float u2x = ux + 0.5f * ds * k1x, u2y = uy + 0.5f * ds * k1y, u2z = uz + 0.5f * ds * k1z;
    renorm(u2x, u2y, u2z);
    float k2x, k2y, k2z;
    deriv_u(r2x, r2y, r2z, u2x, u2y, u2z, k2x, k2y, k2z);

    float r3x = px + 0.5f * ds * u2x, r3y = py + 0.5f * ds * u2y, r3z = pz + 0.5f * ds * u2z;
    float u3x = ux + 0.5f * ds * k2x, u3y = uy + 0.5f * ds * k2y, u3z = uz + 0.5f * ds * k2z;
    renorm(u3x, u3y, u3z);
    float k3x, k3y, k3z;
    deriv_u(r3x, r3y, r3z, u3x, u3y, u3z, k3x, k3y, k3z);

    float r4x = px + ds * u3x, r4y = py + ds * u3y, r4z = pz + ds * u3z;
    float u4x = ux + ds * k3x, u4y = uy + ds * k3y, u4z = uz + ds * k3z;
    renorm(u4x, u4y, u4z);
    float k4x, k4y, k4z;
    deriv_u(r4x, r4y, r4z, u4x, u4y, u4z, k4x, k4y, k4z);

    float c6 = ds * (1.0f / 6.0f);
    px += c6 * (ux + 2.0f * u2x + 2.0f * u3x + u4x);
    py += c6 * (uy + 2.0f * u2y + 2.0f * u3y + u4y);
    pz += c6 * (uz + 2.0f * u2z + 2.0f * u3z + u4z);
    ux += c6 * (k1x + 2.0f * k2x + 2.0f * k3x + k4x);
    uy += c6 * (k1y + 2.0f * k2y + 2.0f * k3y + k4y);
    uz += c6 * (k1z + 2.0f * k2z + 2.0f * k3z + k4z);
    renorm(ux, uy, uz);
}

// Sample TOPAS Beam source particle in CT-grid coordinates
__device__ __forceinline__ void sample_beam_primary(
    const BeamSpec& b, Pcg32& rng,
    float& px, float& py, float& pz,
    float& ux, float& uy, float& uz,
    float& energy_mev) {

    // 1. Local position (z = 0)
    float lx = 0.0f, ly = 0.0f;
    if (b.pos_dist == POS_FLAT || b.pos_dist == POS_GAUSSIAN) {
        for (int tries = 0; tries < 256; ++tries) {
            if (b.pos_dist == POS_FLAT) {
                lx = (2.0f * rng.uniform() - 1.0f) * b.pos_cutoff_x_cm;
                ly = (2.0f * rng.uniform() - 1.0f) * b.pos_cutoff_y_cm;
            } else {
                float g0, g1;
                rng.gauss2(g0, g1);
                lx = g0 * b.pos_spread_x_cm;
                ly = g1 * b.pos_spread_y_cm;
            }
            if (b.pos_shape == SHAPE_ELLIPSE) {
                float rx = lx / b.pos_cutoff_x_cm;
                float ry = ly / b.pos_cutoff_y_cm;
                if (rx * rx + ry * ry < 1.0f) break;
            } else {
                if (fabsf(lx) < b.pos_cutoff_x_cm && fabsf(ly) < b.pos_cutoff_y_cm) break;
            }
        }
    }

    // 2. Local direction (exact TOPAS Marsaglia method from TsGeneratorBeam.cc)
    float ldx = 0.0f, ldy = 0.0f, ldz = 1.0f;
    if (b.ang_dist == ANG_FLAT || b.ang_dist == ANG_GAUSSIAN) {
        float mx = 0.0f, my = 0.0f;
        for (int tries = 0; tries < 256; ++tries) {
            if (b.ang_dist == ANG_FLAT) {
                mx = (2.0f * rng.uniform() - 1.0f) * b.marsaglia_cutoff_x;
                my = (2.0f * rng.uniform() - 1.0f) * b.marsaglia_cutoff_y;
            } else {
                float g0, g1;
                rng.gauss2(g0, g1);
                mx = g0 * b.marsaglia_spread_x;
                my = g1 * b.marsaglia_spread_y;
            }
            float rx = mx / b.marsaglia_cutoff_x;
            float ry = my / b.marsaglia_cutoff_y;
            if (rx * rx + ry * ry <= 1.0f) break;
        }
        float r2 = mx * mx + my * my;
        float tmp = sqrtf(fmaxf(0.0f, 1.0f - r2));
        ldx = 2.0f * mx * tmp;
        ldy = 2.0f * my * tmp;
        ldz = 1.0f - 2.0f * r2;
    }

    // 3. Transform to CT-grid frame
    const float* R = b.rot_beam_to_ct;
    px = R[0] * lx + R[1] * ly + b.origin_ct_cm[0];
    py = R[3] * lx + R[4] * ly + b.origin_ct_cm[1];
    pz = R[6] * lx + R[7] * ly + b.origin_ct_cm[2];

    ux = R[0] * ldx + R[1] * ldy + R[2] * ldz;
    uy = R[3] * ldx + R[4] * ldy + R[5] * ldz;
    uz = R[6] * ldx + R[7] * ldy + R[8] * ldz;
    float inv_u = rsqrtf(ux * ux + uy * uy + uz * uz);
    ux *= inv_u; uy *= inv_u; uz *= inv_u;

    // 4. Energy sampling (exact TOPAS TsVGenerator::SetEnergy)
    if (b.spec_type == SPEC_CONTINUOUS && b.n_spec_bins >= 2) {
        int nb = static_cast<int>(b.n_spec_bins);
        float target = rng.uniform() * b.spec_cdf[nb - 1];
        // Binary search bin j such that spec_cdf[j] <= target < spec_cdf[j+1]
        int lo = 0, hi = nb - 2;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (b.spec_cdf[mid] <= target) lo = mid;
            else hi = mid - 1;
        }
        int j = lo;
        float e = b.spec_e_mev[j];
        float slope = b.spec_slope[j];
        float wj = b.spec_w[j];
        if (fabsf(slope) > 1e-12f) {
            float bv = wj / slope;
            float cv = 2.0f * (target - b.spec_cdf[j]) / slope;
            float delta = fmaxf(0.0f, bv * bv + cv);
            float sgn = (slope < 0.0f) ? -1.0f : 1.0f;
            e += sgn * sqrtf(delta) - bv;
        } else if (wj > 0.0f) {
            e += (target - b.spec_cdf[j]) / wj;
        }
        energy_mev = fmaxf(e, 0.001f);
    } else if (b.spec_type == SPEC_DISCRETE && b.n_spec_bins >= 1) {
        float u = rng.uniform();
        int nb = static_cast<int>(b.n_spec_bins);
        int lo = 0, hi = nb - 1;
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
            rng.gauss2(g0, g1);
            e = fmaxf(0.001f, e + g0 * b.mono_energy_spread_mev);
        }
        energy_mev = e;
    }
}

// Class-II condensed-history electron transport inside the CT grid:
//   - Geant4 restricted stopping power (e_dedx_r) below delta_cut_mev
//   - Geant4 Goudsmit-Saunderson step-invariant multiple scattering via exact 1/lambda_1
//   - Discrete Moller delta-ray production (iterative per-thread stack)
//   - Discrete Bethe-Heitler bremsstrahlung emission (optional output queue)
template <bool EnableSecondaries>
__device__ void transport_electron(
    const DeviceCT& ct, const DevicePhysics& ph, Pcg32& rng,
    float init_px, float init_py, float init_pz,
    float init_ux, float init_uy, float init_uz,
    float init_e_mev, float e_cut_mev, float weight = 1.0f, int init_is_pos = 0,
    ParticleState* brem_out = nullptr, int* n_brem_out = nullptr, int max_brem = 0,
    PhspParticle* ct_g_out = nullptr, uint32_t* ct_g_cnt = nullptr, uint32_t ct_g_cap = 0) {

    constexpr int MAX_ESTACK = EnableSecondaries ? 16 : 1;
    ParticleState estack[MAX_ESTACK];
    int esp = 0;
    estack[esp++] = {init_px, init_py, init_pz, init_ux, init_uy, init_uz, init_e_mev, init_is_pos};
    double local_dep = 0.0;
    const double dw = static_cast<double>(weight);

    auto push_gamma = [&](float ax, float ay, float az, float gx, float gy, float gz, float ge) {
        if constexpr (EnableSecondaries) {
            if (ct_g_out != nullptr) {
                wf_push_p(ct_g_out, ct_g_cnt, ct_g_cap, ax, ay, az, gx, gy, gz, ge, weight, ct.energy_audit);
            } else if (brem_out != nullptr && n_brem_out != nullptr && *n_brem_out < max_brem) {
                brem_out[(*n_brem_out)++] = {ax, ay, az, gx, gy, gz, ge, 0};
            } else {
                audit_add(ct.energy_audit, AUDIT_DROPPED, static_cast<double>(ge) * dw);
            }
        }
    };

    auto emit_annihilation = [&](float ax, float ay, float az) {
        if constexpr (EnableSecondaries) {
            audit_add(ct.energy_audit, AUDIT_MASS_NET, -2.0 * static_cast<double>(ME_MEV) * dw);
            float cos_t = 2.0f * rng.uniform() - 1.0f;
            float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
            float phi = TWO_PI_F * rng.uniform();
            float gx = sin_t * cosf(phi);
            float gy = sin_t * sinf(phi);
            float gz = cos_t;
            push_gamma(ax, ay, az, gx, gy, gz, ME_MEV);
            push_gamma(ax, ay, az, -gx, -gy, -gz, ME_MEV);
        }
    };

    while (esp > 0) {
        ParticleState cur = estack[--esp];
        float px = cur.px, py = cur.py, pz = cur.pz;
        float ux = cur.ux, uy = cur.uy, uz = cur.uz;
        double e_d = static_cast<double>(cur.e_mev);
        float e_mev = cur.e_mev;
        int is_pos = cur.is_pos;

        int ix = static_cast<int>(px * ct.inv_dx);
        int iy = static_cast<int>(py * ct.inv_dy);
        int iz = static_cast<int>(pz * ct.inv_dz);

        const int max_steps = EnableSecondaries ? 4096 : 512;
        bool finished = false;
        for (int step = 0; step < max_steps; ++step) {
            e_mev = static_cast<float>(e_d);
            if (ix < 0 || ix >= ct.nx || iy < 0 || iy >= ct.ny || iz < 0 || iz >= ct.nz) {
                audit_add(ct.energy_audit, AUDIT_ESC, e_d * dw);
                finished = true;
                break;
            }
            int vidx = (iz * ct.ny + iy) * ct.nx + ix;
            if (e_d <= static_cast<double>(e_cut_mev)) {
                atomicAdd(&ct.energy_dep_mev[vidx], e_mev * weight);
                local_dep += e_d * dw;
                if (is_pos) emit_annihilation(px, py, pz);
                finished = true;
                break;
            }

            int mat = ct.mat_id[vidx];
            float rho = ct.density[vidx];
            float log_e = logf(fmaxf(e_mev, ph.e_min));
            float range_cm = lookup_e(ph.e_range, ph, mat, log_e) / rho;

            // Fast local deposit if remaining CSDA range is tiny (< 5 microns)
            if (range_cm < 0.0005f) {
                atomicAdd(&ct.energy_dep_mev[vidx], e_mev * weight);
                local_dep += e_d * dw;
                if (is_pos) emit_annihilation(px, py, pz);
                finished = true;
                break;
            }

            float dedx_r;
            if constexpr (EnableSecondaries) {
                dedx_r = lookup_e(ph.e_dedx_r, ph, mat, log_e) * rho;
            } else {
                // Collisional-only stopping power when bremsstrahlung transport is disabled
                float dtot = lookup_e(ph.e_dedx_tot, ph, mat, log_e);
                float drad = lookup_e(ph.e_dedx_rad, ph, mat, log_e);
                dedx_r = fmaxf(dtot - drad, 1e-6f) * rho;
            }
            float sig_ioni = (EnableSecondaries && e_mev > 2.0f * ph.delta_cut_mev)
                           ? (lookup_e(ph.e_sigma_ioni, ph, mat, log_e) * rho) : 0.0f;
            float sig_brem = (EnableSecondaries && e_mev > ph.delta_cut_mev)
                           ? (lookup_e(ph.e_sigma_brem, ph, mat, log_e) * rho) : 0.0f;
            float sig_disc = sig_ioni + sig_brem;
            float inv_l1 = lookup_e(ph.e_inv_lambda1, ph, mat, log_e) * rho; // 1 / cm

            // Exact distance to current voxel boundary
            float tx = (ux > 1e-12f) ? (((ix + 1) * ct.dx - px) / ux)
                     : ((ux < -1e-12f) ? ((ix * ct.dx - px) / ux) : 1e30f);
            float ty = (uy > 1e-12f) ? (((iy + 1) * ct.dy - py) / uy)
                     : ((uy < -1e-12f) ? ((iy * ct.dy - py) / uy) : 1e30f);
            float tz = (uz > 1e-12f) ? (((iz + 1) * ct.dz - pz) / uz)
                     : ((uz < -1e-12f) ? ((iz * ct.dz - pz) / uz) : 1e30f);
            tx = fmaxf(tx, 0.0f);
            ty = fmaxf(ty, 0.0f);
            tz = fmaxf(tz, 0.0f);
            float d_bound = fminf(tx, fminf(ty, tz));

            float s_vox_cap = fmaxf(0.05f, fminf(ct.dx, fminf(ct.dy, ct.dz)));
            float s_max = fminf(0.25f * range_cm, fminf(0.20f * e_mev / fmaxf(dedx_r, 1e-6f), s_vox_cap));
            if (inv_l1 > 1e-4f) {
                s_max = fminf(s_max, 0.25f / inv_l1);
            }
            float s_disc = (EnableSecondaries && sig_disc > 1e-12f) ? (-logf(rng.uniform()) / sig_disc) : 1e30f;

            float ds = fminf(d_bound, fminf(s_max, s_disc));
            bool hit_disc = (EnableSecondaries && s_disc < d_bound && s_disc < s_max);
            bool hit_bound = (!hit_disc && d_bound <= s_max);

            // Midpoint continuous energy loss
            double de_est = fmin(e_d, static_cast<double>(dedx_r) * static_cast<double>(ds));
            float e_mid = fmaxf(static_cast<float>(e_d - 0.5 * de_est), ph.e_min);
            float log_em = logf(e_mid);
            float dedx_mid;
            if constexpr (EnableSecondaries) {
                dedx_mid = lookup_e(ph.e_dedx_r, ph, mat, log_em) * rho;
            } else {
                dedx_mid = fmaxf(lookup_e(ph.e_dedx_tot, ph, mat, log_em) - lookup_e(ph.e_dedx_rad, ph, mat, log_em), 1e-6f) * rho;
            }
            double de = fmin(e_d, static_cast<double>(dedx_mid) * static_cast<double>(ds));

            atomicAdd(&ct.energy_dep_mev[vidx], static_cast<float>(de) * weight);
            local_dep += de * dw;
            e_d -= de;
            e_mev = static_cast<float>(e_d);

            // Advance position and explicitly step integer voxel index on boundary crossing
            float ox = px, oy = py, oz = pz;
            px += ux * ds;
            py += uy * ds;
            pz += uz * ds;
            diag_record_segment(ct.diag, ox, oy, oz, px, py, pz, false, e_mev, true, weight);
            if (hit_bound) {
                if (tx <= ty && tx <= tz) {
                    ix += (ux > 0.0f) ? 1 : -1;
                } else if (ty <= tz) {
                    iy += (uy > 0.0f) ? 1 : -1;
                } else {
                    iz += (uz > 0.0f) ? 1 : -1;
                }
            }

            if (e_d <= static_cast<double>(e_cut_mev)) {
                if (ix >= 0 && ix < ct.nx && iy >= 0 && iy < ct.ny && iz >= 0 && iz < ct.nz) {
                    atomicAdd(&ct.energy_dep_mev[(iz * ct.ny + iy) * ct.nx + ix], e_mev * weight);
                    local_dep += e_d * dw;
                    if (is_pos) emit_annihilation(px, py, pz);
                } else {
                    audit_add(ct.energy_audit, AUDIT_ESC, e_d * dw);
                }
                finished = true;
                break;
            }

            // Multiple scattering: v5 MSC1 tabulated mixed MSC (or v3 Dirac-Mott) for MeV electron beams;
            // lightweight VMF for short-range (<0.1 mm) kV photoelectrons to keep photon kernel occupancy maximal.
            float inv_l1_mid = lookup_e(ph.e_inv_lambda1, ph, mat, log_em) * rho;
            if constexpr (EnableSecondaries) {
                apply_msc_electron(ph, mat, ux, uy, uz, ds, rho, inv_l1_mid, e_mid, true, rng);
            } else {
                float u_msc = ds * inv_l1_mid;
                if (u_msc > 1e-7f) {
                    float cos_t;
                    if (u_msc < 0.02f) {
                        cos_t = 1.0f - fminf(-u_msc * (1.0f - 0.5f * u_msc) * logf(rng.uniform()), 2.0f);
                    } else {
                        float m = expf(-u_msc);
                        float kappa = m * (3.0f - m * m) / fmaxf(1.0f - m * m, 1e-6f);
                        if (kappa > 20.0f) {
                            cos_t = fmaxf(-1.0f, 1.0f + logf(rng.uniform()) / kappa);
                        } else {
                            float w = 1.0f - rng.uniform() * (1.0f - expf(-2.0f * kappa));
                            cos_t = fmaxf(-1.0f, fminf(1.0f, 1.0f + logf(fmaxf(w, 1e-30f)) / kappa));
                        }
                    }
                    rotate_dir(ux, uy, uz, cos_t, TWO_PI_F * rng.uniform());
                }
            }

            // Discrete hard collision (Moller delta ray or Bremsstrahlung photon)
            if constexpr (EnableSecondaries) {
                if (hit_disc) {
                    if (rng.uniform() * sig_disc < sig_ioni && e_mev > 2.0f * ph.delta_cut_mev) {
                        float eps_min = ph.delta_cut_mev / e_mev;
                        float gamma_r = 1.0f + e_mev / ME_MEV;
                        float gf = (gamma_r - 1.0f) / gamma_r;
                        float gf2 = gf * gf;
                        float c2 = (2.0f * gamma_r - 1.0f) / (gamma_r * gamma_r);
                        float g_max = 1.0f + 1.25f * gf2;

                        float eps = eps_min;
                        for (int tries = 0; tries < 32; ++tries) {
                            eps = eps_min / (1.0f - rng.uniform() * (1.0f - 2.0f * eps_min));
                            float r_e = eps / (1.0f - eps);
                            float w = 1.0f - c2 * r_e + r_e * r_e + gf2 * eps * eps;
                            if (rng.uniform() * g_max <= w) break;
                        }
                        float t_delta = eps * e_mev;
                        double e_prim_d = fmax(0.0, e_d - static_cast<double>(t_delta));
                        float e_prim = static_cast<float>(e_prim_d);
                        float cos_td = sqrtf(fminf(1.0f, (t_delta * (e_mev + 2.0f * ME_MEV)) / fmaxf(e_mev * (t_delta + 2.0f * ME_MEV), 1e-12f)));
                        float primary_s2 = fminf(1.0f, fmaxf(0.0f, 2.0f * ME_MEV * t_delta / fmaxf(e_mev * (e_prim + 2.0f * ME_MEV), 1e-12f)));
                        float phi = TWO_PI_F * rng.uniform();

                        float dx = ux, dy = uy, dz = uz;
                        rotate_dir(dx, dy, dz, cos_td, phi);
                        rotate_dir_omc(ux, uy, uz, primary_s2 / (1.0f + sqrtf(1.0f - primary_s2)), phi + PI_F);
                        if (esp < MAX_ESTACK) {
                            // Always push higher-energy primary and immediately track lower-energy delta ray!
                            // Mathematically caps stack depth at <= log2(E_max / T_cut) <= 15 (ZERO overflow even at 350 MeV!).
                            estack[esp++] = {px, py, pz, ux, uy, uz, e_prim, is_pos};
                            ux = dx; uy = dy; uz = dz;
                            e_d = static_cast<double>(t_delta);
                            e_mev = t_delta;
                            is_pos = 0;
                        } else {
                            e_d = e_prim_d;
                            e_mev = e_prim;
                            atomicAdd(&ct.energy_dep_mev[vidx], t_delta * weight);
                            local_dep += static_cast<double>(t_delta) * dw;
                        }
                    } else if (e_mev > ph.delta_cut_mev) {
                        float k = sample_brem_photon(ph, mat, e_mev, rng);
                        e_d -= static_cast<double>(k);
                        e_mev = static_cast<float>(e_d);
                        if (k > ph.e_min) {
                            float gamma_r = 1.0f + (e_mev + k) / ME_MEV;
                            float u_b = rng.uniform();
                            float theta_b = sqrtf(u_b / fmaxf(1.0f - u_b, 1e-4f)) / gamma_r;
                            float cos_tb = (theta_b < PI_F) ? cosf(theta_b) : -1.0f;
                            float phi = TWO_PI_F * rng.uniform();
                            float bx = ux, by = uy, bz = uz;
                            rotate_dir(bx, by, bz, cos_tb, phi);
                            push_gamma(px, py, pz, bx, by, bz, k);
                        } else if (k > 0.0f) {
                            atomicAdd(&ct.energy_dep_mev[vidx], k * weight);
                            local_dep += static_cast<double>(k) * dw;
                        }
                    }
                }
            }
        }
        if (!finished) {
            audit_add(ct.energy_audit, AUDIT_DROPPED, static_cast<double>(e_mev) * dw);
        }
    }
    audit_add(ct.energy_audit, AUDIT_DEP_CT, local_dep);
}

// Sample Compton scattering (Klein-Nishina + exact G4EMLOW S(q)/Z rejection)
__device__ __forceinline__ void sample_compton(
    const DevicePhysics& ph, int mat, float e_mev, Pcg32& rng,
    float& e_prime, float& cos_theta) {

    float k = e_mev / ME_MEV;
    float eps_min = 1.0f / (1.0f + 2.0f * k);
    float ln_inv_eps_min = -logf(eps_min);
    float alpha1 = ln_inv_eps_min;
    float alpha2 = 0.5f * (1.0f - eps_min * eps_min);
    float p1 = alpha1 / (alpha1 + alpha2);

    float eps = 1.0f;
    cos_theta = 1.0f;
    for (int tries = 0; tries < 64; ++tries) {
        float r1 = rng.uniform();
        if (r1 < p1) {
            eps = expf(-rng.uniform() * ln_inv_eps_min);
        } else {
            float r2 = rng.uniform();
            eps = sqrtf(eps_min * eps_min + r2 * (1.0f - eps_min * eps_min));
        }
        float t = (1.0f - eps) / (k * eps);
        float sin2_t = t * (2.0f - t);
        if (sin2_t < 0.0f) continue;

        // Klein-Nishina rejection
        float g_kn = 1.0f - (eps * sin2_t) / (1.0f + eps * eps);
        if (rng.uniform() > g_kn) continue;

        // Atomic binding incoherent scattering function S(q)/Z rejection (critical at kV!)
        cos_theta = 1.0f - t;
        float sin_half = sqrtf(fmaxf(0.0f, 0.5f * t));
        float q_inv_cm = e_mev * INV_HC_MEV_CM * sin_half;
        float sf = lookup_q(ph.sf_norm, ph, mat, q_inv_cm);
        if (rng.uniform() <= sf) {
            e_prime = e_mev * eps;
            return;
        }
    }
    e_prime = e_mev * eps;
}

// Sample Rayleigh coherent scattering (Thompson (1+cos^2) + G4EMLOW F(q)^2/Z^2 rejection)
__device__ __forceinline__ float sample_rayleigh(
    const DevicePhysics& ph, int mat, float e_mev, Pcg32& rng) {

    // At kV energies, F(q)^2 is strongly forward-peaked -> importance sample q or reject cleanly
    // Simple exact rejection on cos_theta in [-1, 1] with adaptive forward focus using q_max
    float q_max = e_mev * INV_HC_MEV_CM; // sin(theta/2) = 1
    // Use proposal distribution concentrated near forward angles: u = sin^2(theta/2) = (1 - cos_theta)/2
    // Standard rejection on cos_theta works well below 50 keV; above 50 keV F^2 concentrates at small u.
    // Exact importance proposal: split at u0 = min(1, (2.5e8 / q_max)^2) or sample log-u!
    float u0 = fminf(1.0f, (3.0e8f / fmaxf(q_max, 1.0f)) * (3.0e8f / fmaxf(q_max, 1.0f)));
    // Exact piecewise-constant envelope: p(u) = 1 on [0, u0], and ff2(u0) on (u0, 1]
    float ff2_u0 = lookup_q(ph.ff2_norm, ph, mat, q_max * sqrtf(u0));
    // Give safety factor 1.05 on tail envelope
    float tail_h = fminf(1.0f, fmaxf(ff2_u0 * 1.05f, 1e-4f));
    float area1 = u0;
    float area2 = (1.0f - u0) * tail_h;
    float p_head = area1 / (area1 + area2);

    for (int tries = 0; tries < 64; ++tries) {
        float u, env_val;
        if (rng.uniform() < p_head) {
            u = rng.uniform() * u0;
            env_val = 1.0f;
        } else {
            u = u0 + rng.uniform() * (1.0f - u0);
            env_val = tail_h;
        }
        float cos_t = 1.0f - 2.0f * u;
        float q = q_max * sqrtf(fmaxf(0.0f, u));
        float ff2 = lookup_q(ph.ff2_norm, ph, mat, q);
        float w = 0.5f * (1.0f + cos_t * cos_t) * ff2;
        if (rng.uniform() * env_val <= w) {
            return cos_t;
        }
    }
    return 1.0f;
}

// Hierarchical 8x8x8 tiled Woodcock photon transport inside the CT grid
__device__ void transport_photon(
    const DeviceCT& ct, const DevicePhysics& ph, Pcg32& rng,
    float px, float py, float pz,
    float ux, float uy, float uz,
    float e_mev, int enable_electron_transport, float e_cut_mev, float weight = 1.0f,
    PhspParticle* ct_e_out = nullptr, uint32_t* ct_e_cnt = nullptr, uint32_t ct_e_cap = 0) {

    float log_e = logf(fmaxf(e_mev, ph.e_min));
    int ec = static_cast<int>((log_e - ph.log_e_min) * ct.inv_dlog_ec);
    ec = max(0, min(N_COARSE_E - 1, ec));

    int bix = min(ct.bnx - 1, max(0, static_cast<int>(px * ct.inv_bdx)));
    int biy = min(ct.bny - 1, max(0, static_cast<int>(py * ct.inv_bdy)));
    int biz = min(ct.bnz - 1, max(0, static_cast<int>(pz * ct.inv_bdz)));

    double local_dep = 0.0;
    bool terminated = false;
    const int max_photon_steps = 8192;
    for (int step = 0; step < max_photon_steps; ++step) {
        if (bix < 0 || bix >= ct.bnx || biy < 0 || biy >= ct.bny || biz < 0 || biz >= ct.bnz) {
            audit_add(ct.energy_audit, AUDIT_ESC, static_cast<double>(e_mev) * static_cast<double>(weight));
            terminated = true;
            break;
        }

        int bidx = (biz * ct.bny + biy) * ct.bnx + bix;
        float sigma_maj = ct.block_sigma_max[bidx * N_COARSE_E + ec];

        // Distance to current 8x8x8 super-block boundary (exact 3D DDA integer stepping)
        float bx_lim = (ux > 0.0f) ? fminf((bix + 1) * ct.bdx, ct.lx) : (bix * ct.bdx);
        float by_lim = (uy > 0.0f) ? fminf((biy + 1) * ct.bdy, ct.ly) : (biy * ct.bdy);
        float bz_lim = (uz > 0.0f) ? fminf((biz + 1) * ct.bdz, ct.lz) : (biz * ct.bdz);

        float tx = (fabsf(ux) > 1e-12f) ? fmaxf(0.0f, (bx_lim - px) / ux) : 1e30f;
        float ty = (fabsf(uy) > 1e-12f) ? fmaxf(0.0f, (by_lim - py) / uy) : 1e30f;
        float tz = (fabsf(uz) > 1e-12f) ? fmaxf(0.0f, (bz_lim - pz) / uz) : 1e30f;

        float d_block = fminf(tx, fminf(ty, tz));

        float s_free = (sigma_maj > 1e-12f) ? (-logf(rng.uniform()) / sigma_maj) : 1e30f;

        if (s_free >= d_block) {
            // Exact integer super-block transition (immune to float32 ULP stalling on faces!)
            float ox = px, oy = py, oz = pz;
            px += ux * d_block;
            py += uy * d_block;
            pz += uz * d_block;
            diag_record_segment(ct.diag, ox, oy, oz, px, py, pz, true, e_mev, true, weight);
            if (tx <= ty && tx <= tz) {
                if (ux > 0.0f) {
                    if (bx_lim >= ct.lx) {
                        audit_add(ct.energy_audit, AUDIT_ESC, static_cast<double>(e_mev) * static_cast<double>(weight));
                        terminated = true;
                        break;
                    }
                    bix += 1;
                } else {
                    bix -= 1;
                }
            } else if (ty <= tz) {
                if (uy > 0.0f) {
                    if (by_lim >= ct.ly) {
                        audit_add(ct.energy_audit, AUDIT_ESC, static_cast<double>(e_mev) * static_cast<double>(weight));
                        terminated = true;
                        break;
                    }
                    biy += 1;
                } else {
                    biy -= 1;
                }
            } else {
                if (uz > 0.0f) {
                    if (bz_lim >= ct.lz) {
                        audit_add(ct.energy_audit, AUDIT_ESC, static_cast<double>(e_mev) * static_cast<double>(weight));
                        terminated = true;
                        break;
                    }
                    biz += 1;
                } else {
                    biz -= 1;
                }
            }
            continue;
        }

        // Potential interaction inside super-block
        float ox_i = px, oy_i = py, oz_i = pz;
        px += ux * s_free;
        py += uy * s_free;
        pz += uz * s_free;
        diag_record_segment(ct.diag, ox_i, oy_i, oz_i, px, py, pz, true, e_mev, true, weight);

        if (px < 0.0f || px >= ct.lx || py < 0.0f || py >= ct.ly || pz < 0.0f || pz >= ct.lz) {
            audit_add(ct.energy_audit, AUDIT_ESC, static_cast<double>(e_mev) * static_cast<double>(weight));
            terminated = true;
            break;
        }
        int ix = min(ct.nx - 1, max(0, static_cast<int>(px * ct.inv_dx)));
        int iy = min(ct.ny - 1, max(0, static_cast<int>(py * ct.inv_dy)));
        int iz = min(ct.nz - 1, max(0, static_cast<int>(pz * ct.inv_dz)));

        int vidx = (iz * ct.ny + iy) * ct.nx + ix;
        int mat = ct.mat_id[vidx];
        float rho = ct.density[vidx];

        float s_pe   = lookup_e(ph.mu_pe,   ph, mat, log_e) * rho;
        float s_comp = lookup_e(ph.mu_comp, ph, mat, log_e) * rho;
        float s_rayl = lookup_e(ph.mu_rayl, ph, mat, log_e) * rho;
        float s_pair = (e_mev > 1.022f) ? (lookup_e(ph.mu_pair, ph, mat, log_e) * rho) : 0.0f;
        float s_tot  = s_pe + s_comp + s_rayl + s_pair;

        float r = rng.uniform() * sigma_maj;
        if (r >= s_tot) {
            // Fictitious (null) collision -> continue unmodified!
            continue;
        }

        if (r < s_pe) {
            // Photoelectric absorption
            if (enable_electron_transport && e_mev > e_cut_mev) {
                float cos_t = 2.0f * rng.uniform() - 1.0f;
                float phi = TWO_PI_F * rng.uniform();
                float ex = ux, ey = uy, ez = uz;
                rotate_dir(ex, ey, ez, cos_t, phi);
                if (ct_e_out != nullptr) {
                    wf_push_p(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, ex, ey, ez, e_mev, weight, ct.energy_audit);
                } else {
                    transport_electron<false>(ct, ph, rng, px, py, pz, ex, ey, ez, e_mev, e_cut_mev, weight);
                }
            } else {
                atomicAdd(&ct.energy_dep_mev[vidx], e_mev * weight);
                local_dep += static_cast<double>(e_mev) * static_cast<double>(weight);
            }
            terminated = true;
            break; // Photon absorbed!
        } else if (r < s_pe + s_comp) {
            // Compton scattering
            float e_prime, cos_t;
            sample_compton(ph, mat, e_mev, rng, e_prime, cos_t);
            float phi = TWO_PI_F * rng.uniform();
            float e_recoil = fmaxf(0.0f, e_mev - e_prime);

            float old_ux = ux, old_uy = uy, old_uz = uz;
            rotate_dir(ux, uy, uz, cos_t, phi);

            if (e_recoil > 0.0f) {
                if (enable_electron_transport && e_recoil > e_cut_mev) {
                    float rex = e_mev * old_ux - e_prime * ux;
                    float rey = e_mev * old_uy - e_prime * uy;
                    float rez = e_mev * old_uz - e_prime * uz;
                    float r2 = rex * rex + rey * rey + rez * rez;
                    if (r2 > 1e-18f) {
                        float ir = rsqrtf(r2);
                        rex *= ir; rey *= ir; rez *= ir;
                    } else {
                        rex = old_ux; rey = old_uy; rez = old_uz;
                    }
                    if (ct_e_out != nullptr) {
                        wf_push_p(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, rex, rey, rez, e_recoil, weight, ct.energy_audit);
                    } else {
                        transport_electron<false>(ct, ph, rng, px, py, pz, rex, rey, rez, e_recoil, e_cut_mev, weight);
                    }
                } else {
                    atomicAdd(&ct.energy_dep_mev[vidx], e_recoil * weight);
                    local_dep += static_cast<double>(e_recoil) * static_cast<double>(weight);
                }
            }

            e_mev = e_prime;
            if (e_mev <= ph.e_min) {
                atomicAdd(&ct.energy_dep_mev[vidx], e_mev * weight);
                local_dep += static_cast<double>(e_mev) * static_cast<double>(weight);
                terminated = true;
                break;
            }
            log_e = logf(e_mev);
            ec = static_cast<int>((log_e - ph.log_e_min) * ct.inv_dlog_ec);
            ec = max(0, min(N_COARSE_E - 1, ec));
        } else if (r < s_pe + s_comp + s_rayl) {
            // Rayleigh coherent scattering (zero energy loss)
            float cos_t = sample_rayleigh(ph, mat, e_mev, rng);
            float phi = TWO_PI_F * rng.uniform();
            rotate_dir(ux, uy, uz, cos_t, phi);
        } else {
            // Bethe-Heitler Pair production (e- + e+, above 1.022 MeV; full shower cascade up to 350 MeV!)
            float ke_tot = fmaxf(0.0f, e_mev - 2.0f * ME_MEV);
            audit_add(ct.energy_audit, AUDIT_MASS_NET, 2.0 * static_cast<double>(ME_MEV) * static_cast<double>(weight));
            float x_bh = 0.5f;
            for (int tries = 0; tries < 16; ++tries) {
                x_bh = rng.uniform();
                if (rng.uniform() <= 1.0f - (4.0f / 3.0f) * x_bh * (1.0f - x_bh)) break;
            }
            float ke1 = ke_tot * x_bh;
            float ke2 = ke_tot - ke1;
            float phi_p = TWO_PI_F * rng.uniform();
            float u1 = rng.uniform(), u2 = rng.uniform();
            float th1 = sqrtf(u1 / fmaxf(1.0f - u1, 1e-4f)) * (ME_MEV / (ke1 + ME_MEV));
            float th2 = sqrtf(u2 / fmaxf(1.0f - u2, 1e-4f)) * (ME_MEV / (ke2 + ME_MEV));
            float e1x = ux, e1y = uy, e1z = uz;
            float e2x = ux, e2y = uy, e2z = uz;
            rotate_dir(e1x, e1y, e1z, (th1 < PI_F) ? cosf(th1) : -1.0f, phi_p);
            rotate_dir(e2x, e2y, e2z, (th2 < PI_F) ? cosf(th2) : -1.0f, phi_p + PI_F);

            if (enable_electron_transport && ct_e_out != nullptr) {
                // Full multi-generation EM shower: push e- (+weight) and e+ (-weight -> annihilates at rest!)
                if (ke1 > e_cut_mev) {
                    wf_push_p(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, e1x, e1y, e1z, ke1, weight, ct.energy_audit);
                } else {
                    atomicAdd(&ct.energy_dep_mev[vidx], ke1 * weight);
                    local_dep += static_cast<double>(ke1) * static_cast<double>(weight);
                }
                if (ke2 > e_cut_mev) {
                    wf_push_p(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, e2x, e2y, e2z, ke2, -weight, ct.energy_audit);
                } else {
                    atomicAdd(&ct.energy_dep_mev[vidx], ke2 * weight);
                    local_dep += static_cast<double>(ke2) * static_cast<double>(weight);
                    // Low-energy positron annihilates immediately -> emit 511 keV photon pair
                    audit_add(ct.energy_audit, AUDIT_MASS_NET, -2.0 * static_cast<double>(ME_MEV) * static_cast<double>(weight));
                    e_mev = ME_MEV;
                    weight *= 2.0f;
                    rotate_dir(ux, uy, uz, 2.0f * rng.uniform() - 1.0f, TWO_PI_F * rng.uniform());
                    log_e = logf(e_mev);
                    ec = max(0, min(N_COARSE_E - 1, static_cast<int>((log_e - ph.log_e_min) * ct.inv_dlog_ec)));
                    continue;
                }
                terminated = true;
                break; // Original photon converted; e+ will emit its own exact annihilation pair when it stops!
            } else {
                if (enable_electron_transport) {
                    transport_electron<false>(ct, ph, rng, px, py, pz, e1x, e1y, e1z, ke1, e_cut_mev, weight);
                    transport_electron<false>(ct, ph, rng, px, py, pz, e2x, e2y, e2z, ke2, e_cut_mev, weight);
                } else {
                    atomicAdd(&ct.energy_dep_mev[vidx], ke_tot * weight);
                    local_dep += static_cast<double>(ke_tot) * static_cast<double>(weight);
                }
                audit_add(ct.energy_audit, AUDIT_MASS_NET, -2.0 * static_cast<double>(ME_MEV) * static_cast<double>(weight));
                e_mev = ME_MEV;
                weight *= 2.0f;
                rotate_dir(ux, uy, uz, 2.0f * rng.uniform() - 1.0f, TWO_PI_F * rng.uniform());
                log_e = logf(e_mev);
                ec = max(0, min(N_COARSE_E - 1, static_cast<int>((log_e - ph.log_e_min) * ct.inv_dlog_ec)));
            }
        }
    }
    if (!terminated) {
        audit_add(ct.energy_audit, AUDIT_DROPPED, static_cast<double>(e_mev) * static_cast<double>(weight));
    }
    audit_add(ct.energy_audit, AUDIT_DEP_CT, local_dep);
}

#ifdef DALAFLASH_USE_HIPRT
// Compact 32-entry BVH8 private stack (128 B vs 256 B default; supports BVH8 depth up to 10)
using FastBvhStack = hiprt::PrivateStack<uint32_t, 32u>;

__device__ __forceinline__ hiprtHit bvh_closest(hiprtGeometry geom, const hiprtRay& ray) {
    FastBvhStack stack;
    hiprt::GeomTraversal<FastBvhStack, hiprt::TriangleNode, hiprtTraversalTerminateAtClosestHit> trav(geom, ray, stack);
    return trav.getNextHit();
}

// Hardware-accelerated RDNA4 point-in-solid query (100% immune to flush coplanar STL faces
// AND CAD tessellation overlaps like 6 um bore-wall chord intersections).
// Tracks the closest hit independently per solid along one non-axial AnyHit ray:
// a point p is strictly inside closed outward-wound solid S iff S's own closest hit is a backface (dot > 0).
__device__ __noinline__ int locate_solid_hiprt(
    const DeviceBeamline& bl, float px, float py, float pz) {
    if (px < bl.bbox_min[0] || px > bl.bbox_max[0] ||
        py < bl.bbox_min[1] || py > bl.bbox_max[1] ||
        pz < bl.bbox_min[2] || pz > bl.bbox_max[2]) {
        return -1;
    }

    // Two mutually XY-orthogonal irrational probes: if Probe 0 grazes any curved 128-gon
    // facet nearly tangentially (|n.d| < 0.12), Probe 1 is dead-perpendicular to that surface!
    constexpr float PROBE_DIR[2][3] = {
        { 0.37139068f, 0.55708601f, 0.74278135f},
        {-0.55708601f, 0.37139068f, 0.74278135f}
    };

    for (int pass = 0; pass < 2; ++pass) {
        float dx = PROBE_DIR[pass][0];
        float dy = PROBE_DIR[pass][1];
        float dz = PROBE_DIR[pass][2];

        float tx_max = (dx > 0.0f) ? ((bl.bbox_max[0] - px) / dx) : ((bl.bbox_min[0] - px) / dx);
        float ty_max = (dy > 0.0f) ? ((bl.bbox_max[1] - py) / dy) : ((bl.bbox_min[1] - py) / dy);
        float tz_max = (dz > 0.0f) ? ((bl.bbox_max[2] - pz) / dz) : ((bl.bbox_min[2] - pz) / dz);
        float max_t = fminf(tx_max, fminf(ty_max, tz_max)) + 1e-2f;
        if (max_t <= 1e-6f) return -1;

        hiprtRay ray;
        ray.origin = {px, py, pz};
        ray.minT = 1e-6f;
        ray.direction = {dx, dy, dz};
        ray.maxT = max_t;

        constexpr int MAX_HIT_SOLIDS = 12;
        int hit_sid[MAX_HIT_SOLIDS];
        float hit_min_t[MAX_HIT_SOLIDS];
        int hit_is_back[MAX_HIT_SOLIDS];
        int n_hit_solids = 0;
        bool had_grazing = false;

        FastBvhStack stack;
        hiprt::GeomTraversal<FastBvhStack, hiprt::TriangleNode, hiprtTraversalTerminateAtAnyHit> trav(bl.geom, ray, stack);
        for (int iter = 0; iter < 128; ++iter) {
            hiprtHit hit = trav.getNextHit();
            if (!hit.hasHit()) break;
            BeamlineTriMeta meta = bl.tri_meta[hit.primID];
            float ndotd = meta.nx * dx + meta.ny * dy + meta.nz * dz;
            if (fabsf(ndotd) < 0.12f) {
                if (pass == 0) {
                    had_grazing = true;
                    break;
                }
                if (fabsf(ndotd) < 1e-6f) continue;
            }

            int sid = static_cast<int>(meta.solid_id);
            int is_back = (ndotd > 0.0f) ? 1 : 0;

            int slot = -1;
            for (int k = 0; k < n_hit_solids; ++k) {
                if (hit_sid[k] == sid) {
                    slot = k;
                    break;
                }
            }
            if (slot >= 0) {
                if (hit.t < hit_min_t[slot]) {
                    hit_min_t[slot] = hit.t;
                    hit_is_back[slot] = is_back;
                }
            } else if (n_hit_solids < MAX_HIT_SOLIDS) {
                hit_sid[n_hit_solids] = sid;
                hit_min_t[n_hit_solids] = hit.t;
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

// Advance a hit position cleanly across a surface triangle (even at extreme grazing angles
// such as 5 mrad along a 6.5 m steel beam pipe, or on flush coplanar cylinder/cap contacts).
__device__ __forceinline__ void push_across_hit(
    const BeamlineTriMeta& meta, float ux, float uy, float uz, float hit_t,
    float& px, float& py, float& pz) {
    float ndotu = meta.nx * ux + meta.ny * uy + meta.nz * uz;
    float sgn_n = (ndotu >= 0.0f) ? 1.0f : -1.0f;
    float eps_n = (fabsf(meta.nz) > 0.5f) ? 3e-4f : 5e-5f;
    px += ux * hit_t + (sgn_n * eps_n) * meta.nx;
    py += uy * hit_t + (sgn_n * eps_n) * meta.ny;
    pz += uz * hit_t + (sgn_n * eps_n) * meta.nz;
}

// ============================================================================
// Conservative 3D Beamline Safety Field (GPU Separable 3D Euclidean Distance Transform)
//   Computes a mathematically airtight lower bound on distance (cm) from any point
//   in each voxel to the nearest beamline triangle (works for any arbitrary CAD/STL).
//   Allows interior solid steps to skip BVH8 ray-tracing and relax boundary step caps
//   (Geant4 G4Navigator::ComputeSafety + fUseDistanceToBoundary on GPU).
// ============================================================================

constexpr int MAX_EDT_DIM = 384;

__global__ void init_safety_inf_kernel(float* __restrict__ grid, size_t n_vox) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_vox) grid[idx] = 1e20f;
}

__global__ void rasterize_beamline_tris_kernel(
    const float* __restrict__ verts,
    const uint32_t* __restrict__ indices,
    const BeamlineTriMeta* __restrict__ meta,
    uint32_t n_tris,
    float* __restrict__ grid,
    int snx, int sny, int snz,
    float s_min_x, float s_min_y, float s_min_z,
    float h, float inv_h) {

    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tris) return;

    uint32_t i0 = indices[3u * t + 0u];
    uint32_t i1 = indices[3u * t + 1u];
    uint32_t i2 = indices[3u * t + 2u];
    float x0 = verts[3u * i0 + 0u], y0 = verts[3u * i0 + 1u], z0 = verts[3u * i0 + 2u];
    float x1 = verts[3u * i1 + 0u], y1 = verts[3u * i1 + 1u], z1 = verts[3u * i1 + 2u];
    float x2 = verts[3u * i2 + 0u], y2 = verts[3u * i2 + 1u], z2 = verts[3u * i2 + 2u];

    float tmin_x = fminf(x0, fminf(x1, x2)) - 1e-4f;
    float tmax_x = fmaxf(x0, fmaxf(x1, x2)) + 1e-4f;
    float tmin_y = fminf(y0, fminf(y1, y2)) - 1e-4f;
    float tmax_y = fmaxf(y0, fmaxf(y1, y2)) + 1e-4f;
    float tmin_z = fminf(z0, fminf(z1, z2)) - 1e-4f;
    float tmax_z = fmaxf(z0, fmaxf(z1, z2)) + 1e-4f;

    int ix0 = max(0, min(snx - 1, static_cast<int>(floorf((tmin_x - s_min_x) * inv_h))));
    int ix1 = max(0, min(snx - 1, static_cast<int>(floorf((tmax_x - s_min_x) * inv_h))));
    int iy0 = max(0, min(sny - 1, static_cast<int>(floorf((tmin_y - s_min_y) * inv_h))));
    int iy1 = max(0, min(sny - 1, static_cast<int>(floorf((tmax_y - s_min_y) * inv_h))));
    int iz0 = max(0, min(snz - 1, static_cast<int>(floorf((tmin_z - s_min_z) * inv_h))));
    int iz1 = max(0, min(snz - 1, static_cast<int>(floorf((tmax_z - s_min_z) * inv_h))));

    BeamlineTriMeta m = meta[t];
    float nx = m.nx, ny = m.ny, nz = m.nz;
    float nlen2 = nx * nx + ny * ny + nz * nz;
    float plane_half = 0.5f * h * (fabsf(nx) + fabsf(ny) + fabsf(nz)) + 1e-4f;

    for (int iz = iz0; iz <= iz1; ++iz) {
        float cz = s_min_z + (static_cast<float>(iz) + 0.5f) * h;
        size_t z_off = static_cast<size_t>(iz) * sny;
        for (int iy = iy0; iy <= iy1; ++iy) {
            float cy = s_min_y + (static_cast<float>(iy) + 0.5f) * h;
            size_t yz_off = (z_off + static_cast<size_t>(iy)) * snx;
            for (int ix = ix0; ix <= ix1; ++ix) {
                if (nlen2 > 1e-8f) {
                    float cx = s_min_x + (static_cast<float>(ix) + 0.5f) * h;
                    float dist_p = fabsf(nx * (cx - x0) + ny * (cy - y0) + nz * (cz - z0));
                    if (dist_p > plane_half) continue;
                }
                grid[yz_off + static_cast<size_t>(ix)] = 0.0f;
            }
        }
    }
}

template <int Axis>
__global__ void edt_1d_kernel(
    const float* __restrict__ in_g,
    float* __restrict__ out_g,
    int snx, int sny, int snz,
    float h_cm) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    int n = 0;
    size_t base = 0;
    size_t stride = 1;

    if constexpr (Axis == 0) {
        uint32_t total = static_cast<uint32_t>(sny) * static_cast<uint32_t>(snz);
        if (tid >= total) return;
        int iy = static_cast<int>(tid % static_cast<uint32_t>(sny));
        int iz = static_cast<int>(tid / static_cast<uint32_t>(sny));
        n = snx;
        base = (static_cast<size_t>(iz) * sny + iy) * snx;
        stride = 1;
    } else if constexpr (Axis == 1) {
        uint32_t total = static_cast<uint32_t>(snx) * static_cast<uint32_t>(snz);
        if (tid >= total) return;
        int ix = static_cast<int>(tid % static_cast<uint32_t>(snx));
        int iz = static_cast<int>(tid / static_cast<uint32_t>(snx));
        n = sny;
        base = static_cast<size_t>(iz) * sny * snx + ix;
        stride = static_cast<size_t>(snx);
    } else {
        uint32_t total = static_cast<uint32_t>(snx) * static_cast<uint32_t>(sny);
        if (tid >= total) return;
        int ix = static_cast<int>(tid % static_cast<uint32_t>(snx));
        int iy = static_cast<int>(tid / static_cast<uint32_t>(snx));
        n = snz;
        base = static_cast<size_t>(iy) * snx + ix;
        stride = static_cast<size_t>(snx) * static_cast<size_t>(sny);
    }

    float f[MAX_EDT_DIM];
    uint16_t v[MAX_EDT_DIM];
    float z[MAX_EDT_DIM + 1];

    int k = -1;
    for (int q = 0; q < n; ++q) {
        float fq = in_g[base + static_cast<size_t>(q) * stride];
        f[q] = fq;
        if (fq >= 1e15f) continue;
        if (k < 0) {
            k = 0;
            v[0] = static_cast<uint16_t>(q);
            z[0] = -1e20f;
            z[1] = 1e20f;
            continue;
        }
        while (true) {
            int vk = static_cast<int>(v[k]);
            float s = ((fq + static_cast<float>(q * q)) - (f[vk] + static_cast<float>(vk * vk)))
                      / static_cast<float>(2 * (q - vk));
            if (s <= z[k]) {
                --k;
                if (k < 0) {
                    k = 0;
                    v[0] = static_cast<uint16_t>(q);
                    z[0] = -1e20f;
                    z[1] = 1e20f;
                    break;
                }
            } else {
                ++k;
                v[k] = static_cast<uint16_t>(q);
                z[k] = s;
                z[k + 1] = 1e20f;
                break;
            }
        }
    }

    if (k < 0) {
        float fill = (Axis == 2) ? 0.0f : 1e20f;
        for (int q = 0; q < n; ++q) out_g[base + static_cast<size_t>(q) * stride] = fill;
        return;
    }

    int j = 0;
    for (int q = 0; q < n; ++q) {
        while (z[j + 1] < static_cast<float>(q)) ++j;
        int vj = static_cast<int>(v[j]);
        float d = static_cast<float>(q - vj);
        float d2 = d * d + f[vj];
        if constexpr (Axis == 2) {
            // Triangle-inequality airtight lower bound: ||c_A - c_B|| - sqrt(3)*h
            float safe_cm = h_cm * sqrtf(d2) - 1.7320508f * h_cm - 1e-4f;
            out_g[base + static_cast<size_t>(q) * stride] = fmaxf(0.0f, safe_cm);
        } else {
            out_g[base + static_cast<size_t>(q) * stride] = d2;
        }
    }
}

__device__ __forceinline__ float query_beamline_safety(
    const DeviceBeamline& bl, const DeviceCT& ct, float px, float py, float pz) {
    if (!bl.safety_grid) return 0.0f;
    int ix = static_cast<int>(floorf((px - bl.s_min_x) * bl.s_inv_h));
    int iy = static_cast<int>(floorf((py - bl.s_min_y) * bl.s_inv_h));
    int iz = static_cast<int>(floorf((pz - bl.s_min_z) * bl.s_inv_h));
    if (ix < 0 || ix >= bl.snx || iy < 0 || iy >= bl.sny || iz < 0 || iz >= bl.snz) return 0.0f;
    float d_tri = bl.safety_grid[(static_cast<size_t>(iz) * bl.sny + iy) * bl.snx + ix];
    if (d_tri <= 0.0f) return 0.0f;
    float dx = fmaxf(0.0f, fmaxf(-px, px - ct.lx));
    float dy = fmaxf(0.0f, fmaxf(-py, py - ct.ly));
    float dz = fmaxf(0.0f, fmaxf(-pz, pz - ct.lz));
    return fminf(d_tri, sqrtf(dx * dx + dy * dy + dz * dz));
}

// ============================================================================
// Wavefront Queue-Sorted Beamline + CT Architecture
//   Separates World-Air electrons, Solid/Metal electrons, Beamline photons,
//   CT electrons, and CT photons into dedicated low-VGPR GPU kernels with
//   warp-aggregated queue compaction so stopped shield electrons never stall
//   active particles or CT voxel tracking.
// ============================================================================

enum WfQueueIdx : int {
    WF_Q_AIR_E   = 0,
    WF_Q_LIGHT_E = 1,
    WF_Q_HEAVY_E = 2,
    WF_Q_GAMMA   = 3,
    WF_Q_CT_E    = 4,
    WF_Q_CT_G    = 5,
    WF_N_QUEUES  = 6,
};

struct WfQueues {
    PhspParticle* air_e_out;
    PhspParticle* light_e_out;
    int16_t*      light_e_sid_out;
    PhspParticle* heavy_e_out;
    int16_t*      heavy_e_sid_out;
    PhspParticle* gamma_out;
    int16_t*      gamma_sid_out;
    PhspParticle* ct_e;
    PhspParticle* ct_g;
    uint32_t*     cnt; // [WF_N_QUEUES]: air_e, light_e, heavy_e, gamma, ct_e, ct_g
    uint32_t      q_cap;
    uint32_t      ct_cap;
    double*       energy_audit;
};

__device__ __forceinline__ bool is_heavy_solid(const DeviceBeamline& bl, int sid) {
    return bl.solids[sid].density_g_cm3 >= 5.0f;
}

__device__ __forceinline__ void wf_emit_annihilation(
    const WfQueues& q, Pcg32& rng, float ax, float ay, float az, float weight, int sid) {
    audit_add(q.energy_audit, AUDIT_MASS_NET, -2.0 * static_cast<double>(ME_MEV) * static_cast<double>(weight));
    float cos_t = 2.0f * rng.uniform() - 1.0f;
    float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
    float phi = TWO_PI_F * rng.uniform();
    float gx = sin_t * cosf(phi);
    float gy = sin_t * sinf(phi);
    float gz = cos_t;
    wf_push_ps(q.gamma_out, q.gamma_sid_out, &q.cnt[WF_Q_GAMMA], q.q_cap,
               ax, ay, az, gx, gy, gz, ME_MEV, weight, sid, q.energy_audit);
    wf_push_ps(q.gamma_out, q.gamma_sid_out, &q.cnt[WF_Q_GAMMA], q.q_cap,
               ax, ay, az, -gx, -gy, -gz, ME_MEV, weight, sid, q.energy_audit);
}

__device__ __forceinline__ void wf_push_solid_e(
    const DeviceBeamline& bl, const WfQueues& q,
    float px, float py, float pz, float ux, float uy, float uz, float e_mev, float wtag, int sid) {
    if (is_heavy_solid(bl, sid)) {
        wf_push_ps(q.heavy_e_out, q.heavy_e_sid_out, &q.cnt[WF_Q_HEAVY_E], q.q_cap,
                   px, py, pz, ux, uy, uz, e_mev, wtag, sid, q.energy_audit);
    } else {
        wf_push_ps(q.light_e_out, q.light_e_sid_out, &q.cnt[WF_Q_LIGHT_E], q.q_cap,
                   px, py, pz, ux, uy, uz, e_mev, wtag, sid, q.energy_audit);
    }
}

__device__ __forceinline__ void wf_sample_moller_brem(
    const DeviceBeamline& bl, const DevicePhysics& ph, const WfQueues& q, Pcg32& rng,
    float px, float py, float pz, float& ux, float& uy, float& uz,
    float& e_mev, float weight, float sig_ioni, float sig_disc, int cur_solid, int mat, float rho,
    float ioni_tcut_mev) {
    if (rng.uniform() * sig_disc < sig_ioni && e_mev > 2.0f * ioni_tcut_mev) {
        float eps_min = ioni_tcut_mev / e_mev;
        float gamma_r = 1.0f + e_mev / ME_MEV;
        float gf = (gamma_r - 1.0f) / gamma_r;
        float gf2 = gf * gf;
        float c2 = (2.0f * gamma_r - 1.0f) / (gamma_r * gamma_r);
        float g_max = 1.0f + 1.25f * gf2;

        float eps = eps_min;
        for (int tries = 0; tries < 32; ++tries) {
            eps = eps_min / (1.0f - rng.uniform() * (1.0f - 2.0f * eps_min));
            float r_e = eps / (1.0f - eps);
            float w = 1.0f - c2 * r_e + r_e * r_e + gf2 * eps * eps;
            if (rng.uniform() * g_max <= w) break;
        }
        float t_delta = eps * e_mev;
        float e_prim = e_mev - t_delta;
        float cos_td = sqrtf(fminf(1.0f, (t_delta * (e_mev + 2.0f * ME_MEV)) / fmaxf(e_mev * (t_delta + 2.0f * ME_MEV), 1e-12f)));
        float primary_s2 = fminf(1.0f, fmaxf(0.0f, 2.0f * ME_MEV * t_delta / fmaxf(e_mev * (e_prim + 2.0f * ME_MEV), 1e-12f)));
        float phi = TWO_PI_F * rng.uniform();

        float dx = ux, dy = uy, dz = uz;
        rotate_dir(dx, dy, dz, cos_td, phi);
        rotate_dir_omc(ux, uy, uz, primary_s2 / (1.0f + sqrtf(1.0f - primary_s2)), phi + PI_F);
        e_mev = e_prim;

        if (t_delta > ph.e_min) {
            if (cur_solid >= 0) {
                wf_push_solid_e(bl, q, px, py, pz, dx, dy, dz, t_delta, weight, cur_solid);
            } else {
                wf_push_p(q.air_e_out, &q.cnt[WF_Q_AIR_E], q.q_cap,
                          px, py, pz, dx, dy, dz, t_delta, weight, q.energy_audit);
            }
        } else if (t_delta > 0.0f) {
            audit_add(q.energy_audit, AUDIT_DEP_OUT, static_cast<double>(t_delta) * static_cast<double>(weight));
        }
    } else if (e_mev > ph.delta_cut_mev) {
        float k = sample_brem_photon(ph, mat, e_mev, rng);
        e_mev -= k;
        if (k > ph.e_min) {
            float gamma_r = 1.0f + (e_mev + k) / ME_MEV;
            float u_b = rng.uniform();
            float theta_b = sqrtf(u_b / fmaxf(1.0f - u_b, 1e-4f)) / gamma_r;
            float cos_tb = (theta_b < PI_F) ? cosf(theta_b) : -1.0f;
            float phi = TWO_PI_F * rng.uniform();
            float bx = ux, by = uy, bz = uz;
            rotate_dir(bx, by, bz, cos_tb, phi);
            wf_push_ps(q.gamma_out, q.gamma_sid_out, &q.cnt[WF_Q_GAMMA], q.q_cap,
                       px, py, pz, bx, by, bz, k, weight, cur_solid, q.energy_audit);
        } else if (k > 0.0f) {
            audit_add(q.energy_audit, AUDIT_DEP_OUT, static_cast<double>(k) * static_cast<double>(weight));
        }
    }
}

template <bool IsElectronBeam>
__global__ void wf_init_beam_kernel(
    DeviceCT ct,
    DeviceBeamline bl,
    const BeamSpec* __restrict__ beams,
    int beam_idx,
    uint64_t hist_offset,
    uint32_t count,
    uint32_t seed_base,
    WfQueues q) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    const BeamSpec& beam = beams[beam_idx];

    Pcg32 rng;
    rng.seed(static_cast<uint64_t>(seed_base) * 0x9E3779B97F4A7C15ULL ^ (hist_offset + tid + 1ULL),
             (static_cast<uint64_t>(beam_idx) << 32) ^ (hist_offset + tid + 1337ULL));

    float px, py, pz, ux, uy, uz, e_mev;
    sample_beam_primary(beam, rng, px, py, pz, ux, uy, uz, e_mev);
    audit_add(q.energy_audit, AUDIT_INIT, static_cast<double>(e_mev));
    float wtag = (IsElectronBeam && beam.particle_type == PARTICLE_POSITRON) ? -1.0f : 1.0f;
    diag_record_plane_point(ct.diag, 0, px, py, !IsElectronBeam, e_mev, 1.0f);

    if (px >= 0.0f && px < ct.lx && py >= 0.0f && py < ct.ly && pz >= 0.0f && pz < ct.lz) {
        if constexpr (IsElectronBeam) {
            diag_record_ct_entry(ct.diag, false, (wtag < 0.0f) ? 1 : 0, e_mev);
            wf_push_p(q.ct_e, &q.cnt[WF_Q_CT_E], q.ct_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
        } else {
            diag_record_ct_entry(ct.diag, true, 0, e_mev);
            wf_push_p(q.ct_g, &q.cnt[WF_Q_CT_G], q.ct_cap, px, py, pz, ux, uy, uz, e_mev, 1.0f, q.energy_audit);
        }
        return;
    }

    // Probe 5 um forward along u so primaries born flush on a pipe/aperture entry cap start cleanly inside it
    float p_nx = px + 5e-4f * ux;
    float p_ny = py + 5e-4f * uy;
    float p_nz = pz + 5e-4f * uz;
    int sid = locate_solid_hiprt(bl, p_nx, p_ny, p_nz);
    if (sid >= 0) {
        px = p_nx; py = p_ny; pz = p_nz;
    }
    if constexpr (IsElectronBeam) {
        if (sid >= 0) {
            diag_record_solid_entry(ct.diag, sid, bl.solids[sid].density_g_cm3, e_mev);
            wf_push_solid_e(bl, q, px, py, pz, ux, uy, uz, e_mev, wtag, sid);
        } else {
            wf_push_p(q.air_e_out, &q.cnt[WF_Q_AIR_E], q.q_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
        }
    } else {
        wf_push_ps(q.gamma_out, q.gamma_sid_out, &q.cnt[WF_Q_GAMMA], q.q_cap,
                   px, py, pz, ux, uy, uz, e_mev, 1.0f, sid, q.energy_audit);
    }
}

template <bool IsElectron>
__global__ void wf_init_phsp_kernel(
    DeviceCT ct,
    DeviceBeamline bl,
    const PhspParticle* __restrict__ particles,
    uint64_t n_own,
    uint64_t disjoint_stride,
    uint64_t batch_rem,
    uint64_t work_offset,
    uint32_t count,
    WfQueues q) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    uint64_t h = work_offset + tid;
    uint64_t own_idx = h % n_own;
    uint64_t pidx = own_idx * disjoint_stride + batch_rem;
    PhspParticle p = particles[pidx];
    audit_add(q.energy_audit, AUDIT_INIT, static_cast<double>(p.e_mev) * static_cast<double>(fabsf(p.weight_tag)));

    if (p.px >= 0.0f && p.px < ct.lx && p.py >= 0.0f && p.py < ct.ly && p.pz >= 0.0f && p.pz < ct.lz) {
        if constexpr (IsElectron) {
            wf_push_p(q.ct_e, &q.cnt[WF_Q_CT_E], q.ct_cap, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, p.weight_tag, q.energy_audit);
        } else {
            wf_push_p(q.ct_g, &q.cnt[WF_Q_CT_G], q.ct_cap, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, fabsf(p.weight_tag), q.energy_audit);
        }
        return;
    }

    int sid = locate_solid_hiprt(bl, p.px, p.py, p.pz);
    if constexpr (IsElectron) {
        if (sid >= 0) {
            wf_push_solid_e(bl, q, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, p.weight_tag, sid);
        } else {
            wf_push_p(q.air_e_out, &q.cnt[WF_Q_AIR_E], q.q_cap, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, p.weight_tag, q.energy_audit);
        }
    } else {
        wf_push_ps(q.gamma_out, q.gamma_sid_out, &q.cnt[WF_Q_GAMMA], q.q_cap,
                   p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, fabsf(p.weight_tag), sid, q.energy_audit);
    }
}

// Uniform Wavefront Kernel 1: Electrons/positrons travelling in World Air (mat = world_mat_id)
// Supports optional RK4 quadrupole/dipole magnetic optics seamlessly alongside BVH beamline solids!
template <bool HasMagnets>
__global__ void wf_step_air_electron_kernel(
    DeviceCT ct,
    DeviceBeamline bl,
    DevicePhysics ph,
    DeviceMagnets dm,
    const PhspParticle* __restrict__ in_q,
    uint32_t count,
    uint64_t rng_tag,
    float e_cut_mev,
    WfQueues q) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    PhspParticle p = in_q[tid];
    float px = p.px, py = p.py, pz = p.pz;
    float ux = p.ux, uy = p.uy, uz = p.uz;
    double e_d = static_cast<double>(p.e_mev);
    float e_mev = p.e_mev;
    float wtag = p.weight_tag;
    float weight = fabsf(wtag);
    int is_pos = (wtag < 0.0f) ? 1 : 0;
    float q_sgn = is_pos ? 1.0f : -1.0f;

    Pcg32 rng;
    rng.seed(rng_tag ^ (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL + 1ULL),
             (rng_tag * 0xBF58476D1CE4E5B9ULL) ^ (tid + 911ULL));

    const int mat = bl.world_mat_id;
    const float rho = bl.world_density;
    const float zeff = ph.mat_zeff[mat];
    const float z_cbrt = ph.mat_z_cbrt[mat];

    const float esc_min_x = bl.esc_min[0];
    const float esc_max_x = bl.esc_max[0];
    const float esc_min_y = bl.esc_min[1];
    const float esc_max_y = bl.esc_max[1];
    const float esc_min_z = bl.esc_min[2];
    const float esc_max_z = bl.esc_max[2];

    double local_out = 0.0;
    const double dw = static_cast<double>(weight);
    auto flush_out = [&]() { audit_add(q.energy_audit, AUDIT_DEP_OUT, local_out); };

    constexpr int MAX_AIR_BURST = 32;
    for (int step = 0; step < MAX_AIR_BURST; ++step) {
        e_mev = static_cast<float>(e_d);
        if (px >= 0.0f && px < ct.lx && py >= 0.0f && py < ct.ly && pz >= 0.0f && pz < ct.lz) {
            flush_out();
            diag_record_ct_entry(ct.diag, false, is_pos, e_mev);
            wf_push_p(q.ct_e, &q.cnt[WF_Q_CT_E], q.ct_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
            return;
        }
        if (e_d <= static_cast<double>(e_cut_mev)) {
            local_out += e_d * dw;
            flush_out();
            if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, -1);
            return;
        }

        int in_mag = -1;
        if constexpr (HasMagnets) {
            in_mag = (dm.n_magnets > 0) ? find_magnet(dm, px, py, pz) : -1;
        }

        float t_ct = 1e30f;
        bool hits_ct = intersect_ct_box(px, py, pz, ux, uy, uz, ct.lx, ct.ly, ct.lz, t_ct);
        if (!hits_ct) t_ct = 1e30f;

        float t_bl_in = 1e30f, t_bl_out = 0.0f;
        bool hits_bl = intersect_aabb(px, py, pz, ux, uy, uz, bl.bbox_min, bl.bbox_max, t_bl_in, t_bl_out);
        float d_mag_in = 1e30f;
        if constexpr (HasMagnets) {
            if (dm.n_magnets > 0 && in_mag < 0) d_mag_in = dist_enter_any_magnet(dm, px, py, pz, ux, uy, uz);
        }

        if (!hits_ct && !hits_bl && in_mag < 0 && d_mag_in >= 1e29f) {
            if (rho <= 1e-10f ||
                px < esc_min_x || px > esc_max_x ||
                py < esc_min_y || py > esc_max_y ||
                pz < esc_min_z || pz > esc_max_z) {
                flush_out();
                audit_add(q.energy_audit, AUDIT_ESC, e_d * dw);
                return;
            }
        }

        float log_e = logf(fmaxf(e_mev, ph.e_min));
        float range_cm = (rho > 1e-10f) ? (lookup_e(ph.e_range, ph, mat, log_e) / rho) : 1e30f;
        if (range_cm < 0.0005f) {
            local_out += e_d * dw;
            flush_out();
            if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, -1);
            return;
        }

        float dedx_r = (rho > 1e-10f) ? (lookup_e(ph.e_dedx_r, ph, mat, log_e) * rho) : 0.0f;
        float sig_ioni = (rho > 1e-10f && e_mev > 2.0f * ph.delta_cut_mev)
                       ? (lookup_e(ph.e_sigma_ioni, ph, mat, log_e) * rho) : 0.0f;
        float sig_brem = (rho > 1e-10f && e_mev > ph.delta_cut_mev)
                       ? (lookup_e(ph.e_sigma_brem, ph, mat, log_e) * rho) : 0.0f;
        float sig_disc = sig_ioni + sig_brem;
        float inv_l1 = (rho > 1e-10f) ? (lookup_e(ph.e_inv_lambda1, ph, mat, log_e) * rho) : 0.0f;

        float s_max = (rho > 1e-10f)
                    ? fminf(0.25f * range_cm, fminf(0.20f * e_mev / fmaxf(dedx_r, 1e-6f), 2.5f))
                    : 1e30f;
        if (inv_l1 > 1e-4f) s_max = fminf(s_max, 0.25f / inv_l1);
        float s_disc = (sig_disc > 1e-12f) ? (-logf(rng.uniform()) / sig_disc) : 1e30f;
        float s_phys = fminf(s_max, s_disc);

        float ox = px, oy = py, oz = pz;
        bool hit_bound = false;
        bool hit_ct = false;
        bool hit_disc = false;
        float ds = s_phys;
        int new_solid = -1;

        if constexpr (HasMagnets) {
        if (in_mag >= 0) {
            // Exact 2.5 mm RK4 Lorentz step inside quadrupole/dipole magnet
            const BeamlineMagnet& m = dm.magnets[in_mag];
            float d_ex = dist_exit_magnet(m, px, py, pz, ux, uy, uz);
            float s_mag = fminf(0.25f, d_ex);
            float s_try = fminf(s_phys, fminf(s_mag, t_ct));
            bool exiting_mag = (s_try == d_ex && d_ex <= 0.25f && d_ex <= s_phys && d_ex <= t_ct);

            float tx_p = px, ty_p = py, tz_p = pz;
            float tx_u = ux, ty_u = uy, tz_u = uz;
            float pc = sqrtf(fmaxf(e_mev * (e_mev + 2.0f * ME_MEV), 1e-6f));
            float kappa = q_sgn * 2.99792458f / pc;
            if (s_try > 1e-6f) {
                rk4_lorentz_step(m, kappa, s_try, tx_p, ty_p, tz_p, tx_u, ty_u, tz_u);
            }
            float chx = tx_p - px, chy = ty_p - py, chz = tz_p - pz;
            float ch_len = sqrtf(chx * chx + chy * chy + chz * chz);
            hiprtHit hit{};
            if (ch_len > 1e-6f) {
                float inv_ch = 1.0f / ch_len;
                float cdx = chx * inv_ch, cdy = chy * inv_ch, cdz = chz * inv_ch;
                float tb0 = 1e30f, tb1 = 0.0f;
                if (intersect_aabb(px, py, pz, cdx, cdy, cdz, bl.bbox_min, bl.bbox_max, tb0, tb1) && ch_len >= tb0) {
                    hiprtRay ray;
                    ray.origin = {px, py, pz};
                    ray.minT = 1e-6f;
                    ray.direction = {cdx, cdy, cdz};
                    ray.maxT = ch_len;
                    hit = bvh_closest(bl.geom, ray);
                }
                if (hit.hasHit()) {
                    hit_bound = true;
                    float frac = fminf(1.0f, fmaxf(0.0f, hit.t * inv_ch));
                    ds = s_try * frac;
                    if (ds > 1e-6f) {
                        rk4_lorentz_step(m, kappa, ds, px, py, pz, ux, uy, uz);
                    }
                    BeamlineTriMeta meta = bl.tri_meta[hit.primID];
                    px = ox; py = oy; pz = oz;
                    push_across_hit(meta, cdx, cdy, cdz, hit.t, px, py, pz);
                    new_solid = locate_solid_hiprt(bl, px, py, pz);
                } else {
                    ds = s_try;
                    px = tx_p; py = ty_p; pz = tz_p;
                    ux = tx_u; uy = ty_u; uz = tz_u;
                    hit_ct = (hits_ct && t_ct <= s_try + 1e-5f && t_ct <= s_phys);
                    hit_disc = (!hit_ct && s_disc <= s_try + 1e-6f && s_disc <= s_max);
                    if (hit_ct) {
                        px += ux * 2e-4f; py += uy * 2e-4f; pz += uz * 2e-4f;
                    } else if (exiting_mag) {
                        nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
                    }
                }
            } else {
                // Grazing exit with near-zero chord
                nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
                ds = 0.0f;
            }
        } else {
            // Outside magnets: straight step capped by nearest magnet entry, CT entry, or solid hit
            float s_lim = fminf(s_phys, fminf(t_ct, d_mag_in));
            hiprtHit hit{};
            if (hits_bl && s_lim >= t_bl_in) {
                hiprtRay ray;
                ray.origin = {px, py, pz};
                ray.minT = 1e-6f;
                ray.direction = {ux, uy, uz};
                ray.maxT = s_lim;
                hit = bvh_closest(bl.geom, ray);
            }
            hit_bound = hit.hasHit();
            bool hit_mag = (!hit_bound && d_mag_in < t_ct && d_mag_in <= s_phys);
            hit_ct = (!hit_bound && !hit_mag && hits_ct && t_ct <= s_phys);
            hit_disc = (!hit_bound && !hit_mag && !hit_ct && s_disc <= s_max);
            ds = hit_bound ? hit.t : (hit_mag ? d_mag_in : (hit_ct ? t_ct : s_phys));

            if (hit_bound) {
                BeamlineTriMeta meta = bl.tri_meta[hit.primID];
                push_across_hit(meta, ux, uy, uz, ds, px, py, pz);
                new_solid = locate_solid_hiprt(bl, px, py, pz);
            } else if (hit_mag) {
                px += ux * (ds + 5e-4f);
                py += uy * (ds + 5e-4f);
                pz += uz * (ds + 5e-4f);
            } else if (hit_ct) {
                px += ux * (ds + 2e-4f);
                py += uy * (ds + 2e-4f);
                pz += uz * (ds + 2e-4f);
            } else {
                px += ux * ds;
                py += uy * ds;
                pz += uz * ds;
            }
        }
        } else {
            float s_lim = fminf(s_phys, t_ct);
            hiprtHit hit{};
            if (hits_bl && s_lim >= t_bl_in) {
                hiprtRay ray;
                ray.origin = {px, py, pz};
                ray.minT = 1e-6f;
                ray.direction = {ux, uy, uz};
                ray.maxT = s_lim;
                hit = bvh_closest(bl.geom, ray);
            }
            hit_bound = hit.hasHit();
            hit_ct = (!hit_bound && hits_ct && t_ct <= s_phys);
            hit_disc = (!hit_bound && !hit_ct && s_disc <= s_max);
            ds = hit_bound ? hit.t : (hit_ct ? t_ct : s_phys);
            if (hit_bound) {
                BeamlineTriMeta meta = bl.tri_meta[hit.primID];
                push_across_hit(meta, ux, uy, uz, ds, px, py, pz);
                new_solid = locate_solid_hiprt(bl, px, py, pz);
            } else if (hit_ct) {
                px += ux * (ds + 2e-4f);
                py += uy * (ds + 2e-4f);
                pz += uz * (ds + 2e-4f);
            } else {
                px += ux * ds;
                py += uy * ds;
                pz += uz * ds;
            }
        }

        bool in_chan = (pz > bl.bbox_max[2] && fabsf(px - 0.5f * ct.lx) <= 20.0f && fabsf(py - 0.5f * ct.ly) <= 20.0f);
        diag_record_segment(ct.diag, ox, oy, oz, px, py, pz, false, e_mev, in_chan, weight);

        if (rho > 1e-10f && ds > 1e-7f) {
            double de_est = fmin(e_d, static_cast<double>(dedx_r) * static_cast<double>(ds));
            float e_mid = fmaxf(static_cast<float>(e_d - 0.5 * de_est), ph.e_min);
            float log_em = logf(e_mid);
            float dedx_mid = lookup_e(ph.e_dedx_r, ph, mat, log_em) * rho;
            double de_air = fmin(e_d, static_cast<double>(dedx_mid) * static_cast<double>(ds));
            local_out += de_air * dw;
            e_d -= de_air;
            e_mev = static_cast<float>(e_d);

            if (e_d <= static_cast<double>(e_cut_mev)) {
                local_out += e_d * dw;
                flush_out();
                if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, new_solid);
                return;
            }

            float inv_l1_mid = lookup_e(ph.e_inv_lambda1, ph, mat, log_em) * rho;
            apply_msc_electron(ph, mat, ux, uy, uz, ds, rho, inv_l1_mid, e_mid, true, rng);
        }

        if (hit_ct) {
            flush_out();
            diag_record_ct_entry(ct.diag, false, is_pos, e_mev);
            wf_push_p(q.ct_e, &q.cnt[WF_Q_CT_E], q.ct_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
            return;
        }
        if (hit_bound && new_solid >= 0) {
            flush_out();
            diag_record_solid_entry(ct.diag, new_solid, bl.solids[new_solid].density_g_cm3, e_mev);
            wf_push_solid_e(bl, q, px, py, pz, ux, uy, uz, e_mev, wtag, new_solid);
            return;
        }
        if (hit_disc) {
            float e_before = e_mev;
            wf_sample_moller_brem(bl, ph, q, rng, px, py, pz, ux, uy, uz, e_mev, weight, sig_ioni, sig_disc, -1, mat, rho, ph.delta_cut_mev);
            e_d -= static_cast<double>(e_before - e_mev);
        }
    }

    // Still alive in Air after burst -> compact into next Air round
    flush_out();
    wf_push_p(q.air_e_out, &q.cnt[WF_Q_AIR_E], q.q_cap, px, py, pz, ux, uy, uz, static_cast<float>(e_d), wtag, q.energy_audit);
}

// Uniform Wavefront Kernel 2: Solid electrons partitioned into Heavy Metal (Tantalum/Tungsten/Steel/Pb)
// vs Light Solid / Vacuum (Vacuum bore, PLA, Al2O3, Plexiglass) with unified RK4 magnetic optics.
template <bool HeavyMetal, bool HasMagnets>
__global__ void wf_step_solid_electron_kernel(
    DeviceCT ct,
    DeviceBeamline bl,
    DevicePhysics ph,
    DeviceMagnets dm,
    const PhspParticle* __restrict__ in_q,
    const int16_t* __restrict__ in_sid,
    uint32_t count,
    uint64_t rng_tag,
    float e_cut_mev,
    WfQueues q) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    PhspParticle p = in_q[tid];
    int cur_solid = static_cast<int>(in_sid[tid]);
    float px = p.px, py = p.py, pz = p.pz;
    float ux = p.ux, uy = p.uy, uz = p.uz;
    double e_d = static_cast<double>(p.e_mev);
    float e_mev = p.e_mev;
    float wtag = p.weight_tag;
    float weight = fabsf(wtag);
    int is_pos = (wtag < 0.0f) ? 1 : 0;
    float q_sgn = is_pos ? 1.0f : -1.0f;

    Pcg32 rng;
    rng.seed(rng_tag ^ (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL + (HeavyMetal ? 5ULL : 3ULL)),
             (rng_tag * 0x94D049BB133111EBULL) ^ (tid + (HeavyMetal ? 3571ULL : 2333ULL)));

    int mat = static_cast<int>(bl.solids[cur_solid].mat_id);
    float rho = bl.solids[cur_solid].density_g_cm3;
    float zeff = ph.mat_zeff[mat];
    float z_cbrt = ph.mat_z_cbrt[mat];
    float tcut = bl.solid_tcut_mev[cur_solid];
    float safety = query_beamline_safety(bl, ct, px, py, pz);
    double local_out = 0.0;
    const double dw = static_cast<double>(weight);
    auto flush_out = [&]() { audit_add(q.energy_audit, AUDIT_DEP_OUT, local_out); };

    const int max_burst = (!HeavyMetal && rho <= 1e-10f) ? 96 : 32;
    for (int step = 0; step < max_burst; ++step) {
        e_mev = static_cast<float>(e_d);
        if (e_d <= static_cast<double>(e_cut_mev)) {
            local_out += e_d * dw;
            flush_out();
            if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, cur_solid);
            return;
        }

        int in_mag = -1;
        if constexpr (HasMagnets) {
            in_mag = (dm.n_magnets > 0) ? find_magnet(dm, px, py, pz) : -1;
        }
        bool is_vac = (rho <= 1e-10f);

        float ox = px, oy = py, oz = pz;

        if constexpr (!HeavyMetal) {
        if (is_vac) {
            // Exact zero-density Vacuum solid transport (e.g. evacuated beam pipe bore) with optional RK4 magnets!
            bool hit_bound = false;
            int new_solid = cur_solid;
            if constexpr (HasMagnets) {
            if (in_mag >= 0) {
                const BeamlineMagnet& m = dm.magnets[in_mag];
                float d_ex = dist_exit_magnet(m, px, py, pz, ux, uy, uz);
                float s_mag = fminf(0.25f, d_ex);
                bool exiting_mag = (s_mag == d_ex && d_ex <= 0.25f);
                float tx_p = px, ty_p = py, tz_p = pz;
                float tx_u = ux, ty_u = uy, tz_u = uz;
                float pc = sqrtf(fmaxf(e_mev * (e_mev + 2.0f * ME_MEV), 1e-6f));
                float kappa = q_sgn * 2.99792458f / pc;
                if (s_mag > 1e-6f) {
                    rk4_lorentz_step(m, kappa, s_mag, tx_p, ty_p, tz_p, tx_u, ty_u, tz_u);
                }
                float chx = tx_p - px, chy = ty_p - py, chz = tz_p - pz;
                float ch_len = sqrtf(chx * chx + chy * chy + chz * chz);
                if (ch_len > 1e-6f) {
                    float inv_ch = 1.0f / ch_len;
                    float cdx = chx * inv_ch, cdy = chy * inv_ch, cdz = chz * inv_ch;
                    hiprtHit hit{};
                    if (ch_len >= safety - 1e-5f) {
                        float fs = query_beamline_safety(bl, ct, px, py, pz);
                        if (fs > safety) safety = fs;
                    }
                    if (ch_len >= safety - 1e-5f) {
                        hiprtRay ray;
                        ray.origin = {px, py, pz};
                        ray.minT = 1e-6f;
                        ray.direction = {cdx, cdy, cdz};
                        ray.maxT = ch_len;
                        hit = bvh_closest(bl.geom, ray);
                    }
                    if (hit.hasHit()) {
                        hit_bound = true;
                        float frac = fminf(1.0f, fmaxf(0.0f, hit.t * inv_ch));
                        float ds_h = s_mag * frac;
                        if (ds_h > 1e-6f) rk4_lorentz_step(m, kappa, ds_h, px, py, pz, ux, uy, uz);
                        BeamlineTriMeta meta = bl.tri_meta[hit.primID];
                        px = ox; py = oy; pz = oz;
                        push_across_hit(meta, cdx, cdy, cdz, hit.t, px, py, pz);
                        new_solid = locate_solid_hiprt(bl, px, py, pz);
                        safety = 0.0f;
                    } else {
                        px = tx_p; py = ty_p; pz = tz_p;
                        ux = tx_u; uy = ty_u; uz = tz_u;
                        safety = fmaxf(0.0f, safety - ch_len);
                        if (exiting_mag) {
                            nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
                            int chk_s = locate_solid_hiprt(bl, px, py, pz);
                            if (chk_s != cur_solid) {
                                hit_bound = true;
                                new_solid = chk_s;
                                safety = 0.0f;
                            }
                        }
                    }
                } else {
                    nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
                    int chk_s = locate_solid_hiprt(bl, px, py, pz);
                    if (chk_s != cur_solid) { hit_bound = true; new_solid = chk_s; safety = 0.0f; }
                }
            } else {
                float d_mag_in = (dm.n_magnets > 0) ? dist_enter_any_magnet(dm, px, py, pz, ux, uy, uz) : 1e30f;
                hiprtRay ray;
                ray.origin = {px, py, pz};
                ray.minT = 1e-6f;
                ray.direction = {ux, uy, uz};
                ray.maxT = fminf(d_mag_in, 1e5f);
                hiprtHit hit = bvh_closest(bl.geom, ray);
                if (hit.hasHit()) {
                    hit_bound = true;
                    BeamlineTriMeta meta = bl.tri_meta[hit.primID];
                    push_across_hit(meta, ux, uy, uz, hit.t, px, py, pz);
                    new_solid = locate_solid_hiprt(bl, px, py, pz);
                    safety = 0.0f;
                } else if (d_mag_in < 1e29f) {
                    px += ux * (d_mag_in + 5e-4f);
                    py += uy * (d_mag_in + 5e-4f);
                    pz += uz * (d_mag_in + 5e-4f);
                    int chk_s = locate_solid_hiprt(bl, px, py, pz);
                    if (chk_s != cur_solid) {
                        hit_bound = true;
                        new_solid = chk_s;
                    }
                    safety = 0.0f;
                } else {
                    px += ux * 2e-3f; py += uy * 2e-3f; pz += uz * 2e-3f;
                    new_solid = locate_solid_hiprt(bl, px, py, pz);
                    if (new_solid < 0 || new_solid == cur_solid) {
                        flush_out();
                        wf_push_p(q.air_e_out, &q.cnt[WF_Q_AIR_E], q.q_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
                        return;
                    }
                    hit_bound = true;
                    safety = 0.0f;
                }
            }
            } else {
                hiprtRay ray;
                ray.origin = {px, py, pz};
                ray.minT = 1e-6f;
                ray.direction = {ux, uy, uz};
                ray.maxT = 1e5f;
                hiprtHit hit = bvh_closest(bl.geom, ray);
                if (hit.hasHit()) {
                    hit_bound = true;
                    BeamlineTriMeta meta = bl.tri_meta[hit.primID];
                    push_across_hit(meta, ux, uy, uz, hit.t, px, py, pz);
                    new_solid = locate_solid_hiprt(bl, px, py, pz);
                    safety = 0.0f;
                } else {
                    px += ux * 2e-3f; py += uy * 2e-3f; pz += uz * 2e-3f;
                    new_solid = locate_solid_hiprt(bl, px, py, pz);
                    if (new_solid < 0 || new_solid == cur_solid) {
                        flush_out();
                        wf_push_p(q.air_e_out, &q.cnt[WF_Q_AIR_E], q.q_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
                        return;
                    }
                    hit_bound = true;
                    safety = 0.0f;
                }
            }
            diag_record_segment(ct.diag, ox, oy, oz, px, py, pz, false, e_mev, true, weight);
            if (hit_bound) {
                if (px >= 0.0f && px < ct.lx && py >= 0.0f && py < ct.ly && pz >= 0.0f && pz < ct.lz) {
                    flush_out();
                    diag_record_ct_entry(ct.diag, false, is_pos, e_mev);
                    wf_push_p(q.ct_e, &q.cnt[WF_Q_CT_E], q.ct_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
                    return;
                }
                if (new_solid < 0) {
                    flush_out();
                    wf_push_p(q.air_e_out, &q.cnt[WF_Q_AIR_E], q.q_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
                    return;
                }
                if (new_solid != cur_solid) {
                    if (bl.solids[new_solid].density_g_cm3 >= 1.0f) {
                        diag_record_solid_entry(ct.diag, new_solid, bl.solids[new_solid].density_g_cm3, e_mev);
                    }
                    if (is_heavy_solid(bl, new_solid) != HeavyMetal) {
                        flush_out();
                        wf_push_solid_e(bl, q, px, py, pz, ux, uy, uz, e_mev, wtag, new_solid);
                        return;
                    }
                    cur_solid = new_solid;
                    mat = static_cast<int>(bl.solids[cur_solid].mat_id);
                    rho = bl.solids[cur_solid].density_g_cm3;
                    zeff = ph.mat_zeff[mat];
                    z_cbrt = ph.mat_z_cbrt[mat];
                    tcut = bl.solid_tcut_mev[cur_solid];
                }
            }
            continue;
        }
        }

        float log_e = logf(fmaxf(e_mev, ph.e_min));
        float range_cm = lookup_e(ph.e_range, ph, mat, log_e) / rho;
        if (range_cm < 0.0005f) {
            local_out += e_d * dw;
            flush_out();
            if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, cur_solid);
            return;
        }

        float dedx_r = lookup_e(bl.solid_dedx_r, ph, cur_solid, log_e);
        float sig_ioni = (e_mev > 2.0f * tcut)
                       ? lookup_e(bl.solid_sig_ioni, ph, cur_solid, log_e) : 0.0f;
        float sig_brem = (e_mev > ph.delta_cut_mev)
                       ? (lookup_e(ph.e_sigma_brem, ph, mat, log_e) * rho) : 0.0f;
        float sig_disc = sig_ioni + sig_brem;
        float inv_l1 = lookup_e(ph.e_inv_lambda1, ph, mat, log_e) * rho;

        // Refresh safety once if range_cm could fit inside the local conservative safety sphere
        if (range_cm >= safety) {
            float fresh_s = query_beamline_safety(bl, ct, px, py, pz);
            if (fresh_s > safety) safety = fresh_s;
        }

        // Exact Range-Trapped Fast Path (non-scoring beamline solid interior, outside magnetic fields):
        if (in_mag < 0 && range_cm < safety - 1e-4f) {
            for (int tstep = 0; tstep < 64; ++tstep) {
                if (e_mev <= ph.delta_cut_mev) {
                    local_out += static_cast<double>(e_mev) * dw;
                    flush_out();
                    if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, cur_solid);
                    return;
                }
                float tl = logf(e_mev);
                float trange = lookup_e(ph.e_range, ph, mat, tl) / rho;
                if (trange < 0.0005f) {
                    local_out += static_cast<double>(e_mev) * dw;
                    flush_out();
                    if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, cur_solid);
                    return;
                }
                if (trange >= safety - 1e-4f) break; // Re-enter exact BVH loop if straggling nears boundary

                float t_dedx_tot = lookup_e(ph.e_dedx_tot, ph, mat, tl) * rho;
                float t_dedx_rad = lookup_e(ph.e_dedx_rad, ph, mat, tl) * rho;
                float t_dedx_c = fmaxf(t_dedx_tot - t_dedx_rad, 0.25f * t_dedx_tot);
                float t_brem = lookup_e(ph.e_sigma_brem, ph, mat, tl) * rho;

                float t_smax = fminf(fminf(0.30f * trange, 0.25f * e_mev / fmaxf(t_dedx_c, 1e-6f)), 0.5f * safety);
                float t_sbrem = (t_brem > 1e-12f) ? (-logf(rng.uniform()) / t_brem) : 1e30f;
                bool emit_brem = (t_sbrem <= t_smax);
                float tds = emit_brem ? t_sbrem : t_smax;

                float tde = fminf(e_mev, t_dedx_c * tds);
                float tem = fmaxf(e_mev - 0.5f * tde, ph.e_min);
                float tlm = logf(tem);
                float t_dedx_cm = fmaxf((lookup_e(ph.e_dedx_tot, ph, mat, tlm) - lookup_e(ph.e_dedx_rad, ph, mat, tlm)) * rho,
                                        0.25f * lookup_e(ph.e_dedx_tot, ph, mat, tlm) * rho);
                double tde_act = fmin(e_d, static_cast<double>(t_dedx_cm) * static_cast<double>(tds));
                local_out += tde_act * dw;
                e_d -= tde_act;
                e_mev = static_cast<float>(e_d);
                px += ux * tds;
                py += uy * tds;
                pz += uz * tds;
                safety -= tds;

                if (e_d <= static_cast<double>(ph.delta_cut_mev)) {
                    local_out += e_d * dw;
                    flush_out();
                    if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, cur_solid);
                    return;
                }

                float t_inv_l1 = lookup_e(ph.e_inv_lambda1, ph, mat, tlm) * rho;
                apply_msc_vmf(ux, uy, uz, tds * t_inv_l1, rng);

                if (emit_brem) {
                    float k = sample_brem_photon(ph, mat, e_mev, rng);
                    e_d -= static_cast<double>(k);
                    e_mev = static_cast<float>(e_d);
                    if (k > ph.e_min) {
                        float gamma_r = 1.0f + (e_mev + k) / ME_MEV;
                        float u_b = rng.uniform();
                        float theta_b = sqrtf(u_b / fmaxf(1.0f - u_b, 1e-4f)) / gamma_r;
                        float cos_tb = (theta_b < PI_F) ? cosf(theta_b) : -1.0f;
                        float phi = TWO_PI_F * rng.uniform();
                        float bx = ux, by = uy, bz = uz;
                        rotate_dir(bx, by, bz, cos_tb, phi);
                        wf_push_ps(q.gamma_out, q.gamma_sid_out, &q.cnt[WF_Q_GAMMA], q.q_cap,
                                   px, py, pz, bx, by, bz, k, weight, cur_solid, q.energy_audit);
                    } else if (k > 0.0f) {
                        local_out += static_cast<double>(k) * dw;
                    }
                }
            }
            // Refresh state if we broke out back toward a boundary
            if (e_mev <= e_cut_mev) {
                local_out += static_cast<double>(e_mev) * dw;
                flush_out();
                if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, cur_solid);
                return;
            }
            continue;
        }

        float s_geom_cap = fmaxf(0.05f, safety - 2e-5f);
        float s_max = fminf(0.25f * range_cm, fminf(0.20f * e_mev / fmaxf(dedx_r, 1e-6f), s_geom_cap));
        if (inv_l1 > 1e-4f) s_max = fminf(s_max, 0.25f / inv_l1);
        float s_disc = (sig_disc > 1e-12f) ? (-logf(rng.uniform()) / sig_disc) : 1e30f;
        float s_phys = fminf(s_max, s_disc);

        // Refresh conservative safety sphere from 3D EDT before committing to a BVH8 ray trace
        if (s_phys >= safety - 1e-5f) {
            float fresh_safe = query_beamline_safety(bl, ct, px, py, pz);
            if (fresh_safe > safety) {
                safety = fresh_safe;
                float new_cap = fmaxf(0.05f, safety - 2e-5f);
                if (new_cap > s_geom_cap) {
                    s_max = fminf(0.25f * range_cm, fminf(0.20f * e_mev / fmaxf(dedx_r, 1e-6f), new_cap));
                    if (inv_l1 > 1e-4f) s_max = fminf(s_max, 0.25f / inv_l1);
                    s_phys = fminf(s_max, s_disc);
                }
            }
        }

        bool hit_bound = false;
        float ds = s_phys;
        hiprtHit hit{};
        int new_solid = cur_solid;
        if constexpr (HasMagnets) {
        if (in_mag >= 0) {
            // Exact magnetic curvature inside dense solid (e.g. StainlessSteel pipe wall in Q1-Q5)
            const BeamlineMagnet& m = dm.magnets[in_mag];
            float d_ex = dist_exit_magnet(m, px, py, pz, ux, uy, uz);
            float s_try = fminf(s_phys, fminf(0.25f, d_ex));
            bool exiting_mag = (s_try == d_ex && d_ex <= 0.25f && d_ex <= s_phys);
            float tx_p = px, ty_p = py, tz_p = pz;
            float tx_u = ux, ty_u = uy, tz_u = uz;
            float pc = sqrtf(fmaxf(e_mev * (e_mev + 2.0f * ME_MEV), 1e-6f));
            float kappa = q_sgn * 2.99792458f / pc;
            if (s_try > 1e-6f) rk4_lorentz_step(m, kappa, s_try, tx_p, ty_p, tz_p, tx_u, ty_u, tz_u);
            float chx = tx_p - px, chy = ty_p - py, chz = tz_p - pz;
            float ch_len = sqrtf(chx * chx + chy * chy + chz * chz);
            if (ch_len > 1e-6f && ch_len >= safety - 1e-5f) {
                float inv_ch = 1.0f / ch_len;
                hiprtRay ray;
                ray.origin = {px, py, pz};
                ray.minT = 1e-6f;
                ray.direction = {chx * inv_ch, chy * inv_ch, chz * inv_ch};
                ray.maxT = ch_len;
                hit = bvh_closest(bl.geom, ray);
                hit_bound = hit.hasHit();
            }
            if (hit_bound) {
                float inv_ch = 1.0f / ch_len;
                float cdx = chx * inv_ch, cdy = chy * inv_ch, cdz = chz * inv_ch;
                ds = s_try * fminf(1.0f, fmaxf(0.0f, hit.t * inv_ch));
                if (ds > 1e-6f) rk4_lorentz_step(m, kappa, ds, px, py, pz, ux, uy, uz);
                BeamlineTriMeta meta = bl.tri_meta[hit.primID];
                px = ox; py = oy; pz = oz;
                push_across_hit(meta, cdx, cdy, cdz, hit.t, px, py, pz);
                new_solid = locate_solid_hiprt(bl, px, py, pz);
                safety = 0.0f;
            } else {
                ds = s_try;
                px = tx_p; py = ty_p; pz = tz_p;
                ux = tx_u; uy = ty_u; uz = tz_u;
                safety = fmaxf(0.0f, safety - ch_len);
                if (exiting_mag || ch_len <= 1e-6f) {
                    nudge_out_of_magnet(m, ux, uy, uz, d_ex, px, py, pz);
                    int chk_s = locate_solid_hiprt(bl, px, py, pz);
                    if (chk_s != cur_solid) {
                        hit_bound = true;
                        new_solid = chk_s;
                        safety = 0.0f;
                    }
                }
            }
        } else {
            if (s_phys >= safety - 1e-5f) {
                // Near a boundary: short-range RDNA4 BVH8 ray capped at s_phys
                hiprtRay ray;
                ray.origin = {px, py, pz};
                ray.minT = 1e-6f;
                ray.direction = {ux, uy, uz};
                ray.maxT = s_phys;
                hit = bvh_closest(bl.geom, ray);
                hit_bound = hit.hasHit();
                if (hit_bound) ds = hit.t;
            }
            if (hit_bound) {
                BeamlineTriMeta meta = bl.tri_meta[hit.primID];
                push_across_hit(meta, ux, uy, uz, ds, px, py, pz);
                new_solid = locate_solid_hiprt(bl, px, py, pz);
                safety = 0.0f;
            } else {
                px += ux * ds;
                py += uy * ds;
                pz += uz * ds;
                safety = fmaxf(0.0f, safety - ds);
            }
        }
        } else {
            if (s_phys >= safety - 1e-5f) {
                hiprtRay ray;
                ray.origin = {px, py, pz};
                ray.minT = 1e-6f;
                ray.direction = {ux, uy, uz};
                ray.maxT = s_phys;
                hit = bvh_closest(bl.geom, ray);
                hit_bound = hit.hasHit();
                if (hit_bound) ds = hit.t;
            }
            if (hit_bound) {
                BeamlineTriMeta meta = bl.tri_meta[hit.primID];
                push_across_hit(meta, ux, uy, uz, ds, px, py, pz);
                new_solid = locate_solid_hiprt(bl, px, py, pz);
                safety = 0.0f;
            } else {
                px += ux * ds;
                py += uy * ds;
                pz += uz * ds;
                safety = fmaxf(0.0f, safety - ds);
            }
        }
        bool hit_disc = (!hit_bound && s_disc <= ds + 1e-6f && s_disc <= s_max);

        double de_est = fmin(e_d, static_cast<double>(dedx_r) * static_cast<double>(ds));
        float e_mid = fmaxf(static_cast<float>(e_d - 0.5 * de_est), ph.e_min);
        float log_em = logf(e_mid);
        float dedx_mid = lookup_e(bl.solid_dedx_r, ph, cur_solid, log_em);
        double de_sol = fmin(e_d, static_cast<double>(dedx_mid) * static_cast<double>(ds));
        local_out += de_sol * dw;
        e_d -= de_sol;
        e_mev = static_cast<float>(e_d);

        if (e_d <= static_cast<double>(e_cut_mev)) {
            local_out += e_d * dw;
            flush_out();
            if (is_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, new_solid);
            return;
        }

        float inv_l1_mid = lookup_e(ph.e_inv_lambda1, ph, mat, log_em) * rho;
        apply_msc_electron(ph, mat, ux, uy, uz, ds, rho, inv_l1_mid, e_mid, true, rng);

        if (hit_bound) {
            if (px >= 0.0f && px < ct.lx && py >= 0.0f && py < ct.ly && pz >= 0.0f && pz < ct.lz) {
                flush_out();
                diag_record_ct_entry(ct.diag, false, is_pos, e_mev);
                wf_push_p(q.ct_e, &q.cnt[WF_Q_CT_E], q.ct_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
                return;
            }
            if (new_solid < 0) {
                flush_out();
                wf_push_p(q.air_e_out, &q.cnt[WF_Q_AIR_E], q.q_cap, px, py, pz, ux, uy, uz, e_mev, wtag, q.energy_audit);
                return;
            }
            if (new_solid != cur_solid) {
                if (rho < 1.0f && bl.solids[new_solid].density_g_cm3 >= 1.0f) {
                    diag_record_solid_entry(ct.diag, new_solid, bl.solids[new_solid].density_g_cm3, e_mev);
                }
                if (is_heavy_solid(bl, new_solid) != HeavyMetal) {
                    flush_out();
                    wf_push_solid_e(bl, q, px, py, pz, ux, uy, uz, e_mev, wtag, new_solid);
                    return;
                }
                cur_solid = new_solid;
                mat = static_cast<int>(bl.solids[cur_solid].mat_id);
                rho = bl.solids[cur_solid].density_g_cm3;
                zeff = ph.mat_zeff[mat];
                z_cbrt = ph.mat_z_cbrt[mat];
                tcut = bl.solid_tcut_mev[cur_solid];
            }
        } else if (hit_disc) {
            float e_before = e_mev;
            wf_sample_moller_brem(bl, ph, q, rng, px, py, pz, ux, uy, uz, e_mev, weight, sig_ioni, sig_disc, cur_solid, mat, rho, tcut);
            e_d -= static_cast<double>(e_before - e_mev);
        }
    }

    flush_out();
    e_mev = static_cast<float>(e_d);
    if constexpr (HeavyMetal) {
        wf_push_ps(q.heavy_e_out, q.heavy_e_sid_out, &q.cnt[WF_Q_HEAVY_E], q.q_cap,
                   px, py, pz, ux, uy, uz, e_mev, wtag, cur_solid, q.energy_audit);
    } else {
        wf_push_ps(q.light_e_out, q.light_e_sid_out, &q.cnt[WF_Q_LIGHT_E], q.q_cap,
                   px, py, pz, ux, uy, uz, e_mev, wtag, cur_solid, q.energy_audit);
    }
}

// Uniform Wavefront Kernel 3: Beamline Photons (bremsstrahlung / annihilation / primary X-rays)
__global__ void wf_step_beamline_gamma_kernel(
    DeviceCT ct,
    DeviceBeamline bl,
    DevicePhysics ph,
    const PhspParticle* __restrict__ in_q,
    const int16_t* __restrict__ in_sid,
    uint32_t count,
    uint64_t rng_tag,
    int enable_electron_transport,
    float e_cut_mev,
    WfQueues q) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    PhspParticle p = in_q[tid];
    int cur_solid = static_cast<int>(in_sid[tid]);
    float px = p.px, py = p.py, pz = p.pz;
    float ux = p.ux, uy = p.uy, uz = p.uz;
    float e_mev = p.e_mev;
    float weight = fabsf(p.weight_tag);

    Pcg32 rng;
    rng.seed(rng_tag ^ (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL + 7ULL),
             (rng_tag * 0xBF58476D1CE4E5B9ULL) ^ (tid + 4099ULL));

    double local_out = 0.0;
    const double dw = static_cast<double>(weight);
    auto flush_out = [&]() { audit_add(q.energy_audit, AUDIT_DEP_OUT, local_out); };

    constexpr int MAX_GAMMA_BURST = 32;
    for (int step = 0; step < MAX_GAMMA_BURST; ++step) {
        if (e_mev <= ph.e_min) {
            local_out += static_cast<double>(e_mev) * dw;
            flush_out();
            return;
        }
        if (px >= 0.0f && px < ct.lx && py >= 0.0f && py < ct.ly && pz >= 0.0f && pz < ct.lz) {
            flush_out();
            diag_record_ct_entry(ct.diag, true, 0, e_mev);
            wf_push_p(q.ct_g, &q.cnt[WF_Q_CT_G], q.ct_cap, px, py, pz, ux, uy, uz, e_mev, weight, q.energy_audit);
            return;
        }

        float t_ct = 1e30f;
        bool hits_ct = intersect_ct_box(px, py, pz, ux, uy, uz, ct.lx, ct.ly, ct.lz, t_ct);
        if (!hits_ct) t_ct = 1e30f;

        float t_bl_in = 1e30f, t_bl_out = 0.0f;
        bool hits_bl = false;
        if (cur_solid < 0) {
            hits_bl = intersect_aabb(px, py, pz, ux, uy, uz, bl.bbox_min, bl.bbox_max, t_bl_in, t_bl_out);
            if (!hits_ct && !hits_bl) {
                flush_out();
                audit_add(q.energy_audit, AUDIT_ESC, static_cast<double>(e_mev) * dw);
                return;
            }
        }

        int mat = (cur_solid >= 0) ? static_cast<int>(bl.solids[cur_solid].mat_id) : bl.world_mat_id;
        float rho = (cur_solid >= 0) ? bl.solids[cur_solid].density_g_cm3 : bl.world_density;

        float log_e = logf(fmaxf(e_mev, ph.e_min));
        float s_pe   = lookup_e(ph.mu_pe,   ph, mat, log_e) * rho;
        float s_comp = lookup_e(ph.mu_comp, ph, mat, log_e) * rho;
        float s_rayl = lookup_e(ph.mu_rayl, ph, mat, log_e) * rho;
        float s_pair = (e_mev > 1.022f) ? (lookup_e(ph.mu_pair, ph, mat, log_e) * rho) : 0.0f;
        float s_tot  = s_pe + s_comp + s_rayl + s_pair;

        float s_free = (s_tot > 1e-12f) ? (-logf(rng.uniform()) / s_tot) : 1e30f;
        float ray_max_t = fminf(s_free, t_ct);
        if (cur_solid < 0 && !hits_ct) {
            ray_max_t = fminf(ray_max_t, t_bl_out + 1e-3f);
        }

        hiprtHit hit{};
        bool need_ray = (cur_solid >= 0 || (hits_bl && ray_max_t >= t_bl_in));
        if (need_ray && cur_solid >= 0 && ray_max_t < 5.0f) {
            if (ray_max_t < query_beamline_safety(bl, ct, px, py, pz) - 1e-5f) {
                need_ray = false;
            }
        }
        if (need_ray) {
            hiprtRay ray;
            ray.origin = {px, py, pz};
            ray.minT = 1e-6f;
            ray.direction = {ux, uy, uz};
            ray.maxT = fminf(ray_max_t, 1e5f);
            hit = bvh_closest(bl.geom, ray);
        }

        if (hit.hasHit()) {
            float ox_g = px, oy_g = py, oz_g = pz;
            BeamlineTriMeta meta = bl.tri_meta[hit.primID];
            push_across_hit(meta, ux, uy, uz, hit.t, px, py, pz);
            bool in_gchan = (cur_solid >= 0 && rho <= 1e-10f) ||
                            (cur_solid < 0 && pz > bl.bbox_max[2] && fabsf(px - 0.5f * ct.lx) <= 20.0f && fabsf(py - 0.5f * ct.ly) <= 20.0f);
            diag_record_segment(ct.diag, ox_g, oy_g, oz_g, px, py, pz, true, e_mev, in_gchan, weight);
            cur_solid = locate_solid_hiprt(bl, px, py, pz);
            continue;
        }

        if (hits_ct && t_ct <= s_free) {
            float ox_g = px, oy_g = py, oz_g = pz;
            px += ux * (t_ct + 1e-5f);
            py += uy * (t_ct + 1e-5f);
            pz += uz * (t_ct + 1e-5f);
            bool in_gchan = (cur_solid >= 0 && rho <= 1e-10f) ||
                            (cur_solid < 0 && pz > bl.bbox_max[2] && fabsf(px - 0.5f * ct.lx) <= 20.0f && fabsf(py - 0.5f * ct.ly) <= 20.0f);
            diag_record_segment(ct.diag, ox_g, oy_g, oz_g, px, py, pz, true, e_mev, in_gchan, weight);
            flush_out();
            diag_record_ct_entry(ct.diag, true, 0, e_mev);
            wf_push_p(q.ct_g, &q.cnt[WF_Q_CT_G], q.ct_cap, px, py, pz, ux, uy, uz, e_mev, weight, q.energy_audit);
            return;
        }

        if (cur_solid < 0 && !hits_ct && s_free > t_bl_out) {
            flush_out();
            audit_add(q.energy_audit, AUDIT_ESC, static_cast<double>(e_mev) * dw);
            return;
        }

        if (s_tot <= 1e-12f) {
            // Zero-density Vacuum solid with no forward hit within 1 km (e.g., exited through edge seam)
            int chk_s = locate_solid_hiprt(bl, px + ux * 1e-3f, py + uy * 1e-3f, pz + uz * 1e-3f);
            if (chk_s != cur_solid) {
                cur_solid = chk_s;
                continue;
            }
            flush_out();
            audit_add(q.energy_audit, AUDIT_ESC, static_cast<double>(e_mev) * dw);
            return;
        }

        float ox_g = px, oy_g = py, oz_g = pz;
        px += ux * s_free;
        py += uy * s_free;
        pz += uz * s_free;
        bool in_gchan = (cur_solid >= 0 && rho <= 1e-10f) ||
                        (cur_solid < 0 && pz > bl.bbox_max[2] && fabsf(px - 0.5f * ct.lx) <= 20.0f && fabsf(py - 0.5f * ct.ly) <= 20.0f);
        diag_record_segment(ct.diag, ox_g, oy_g, oz_g, px, py, pz, true, e_mev, in_gchan, weight);

        auto push_sec_e = [&](float dx, float dy, float dz, float esec, float wt) {
            bool is_sec_pos = (wt < 0.0f);
            if (esec <= e_cut_mev) {
                local_out += static_cast<double>(esec) * dw;
                if (is_sec_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, cur_solid);
                return;
            }
            if (cur_solid >= 0 && rho > 1e-10f) {
                // Match OpenTOPAS/Geant4 default 0.05 mm range cut in non-scoring beamline solids
                float r_sec = lookup_e(ph.e_range, ph, mat, logf(fmaxf(esec, ph.e_min))) / rho;
                if (r_sec >= 0.005f) {
                    wf_push_solid_e(bl, q, px, py, pz, dx, dy, dz, esec, wt, cur_solid);
                } else {
                    local_out += static_cast<double>(esec) * dw;
                    if (is_sec_pos) wf_emit_annihilation(q, rng, px, py, pz, weight, cur_solid);
                }
            } else if (cur_solid >= 0) {
                wf_push_solid_e(bl, q, px, py, pz, dx, dy, dz, esec, wt, cur_solid);
            } else {
                wf_push_p(q.air_e_out, &q.cnt[WF_Q_AIR_E], q.q_cap,
                          px, py, pz, dx, dy, dz, esec, wt, q.energy_audit);
            }
        };

        float r = rng.uniform() * s_tot;
        if (r < s_pe) {
            if (enable_electron_transport && e_mev > e_cut_mev) {
                float cos_t = 2.0f * rng.uniform() - 1.0f;
                float phi = TWO_PI_F * rng.uniform();
                float ex = ux, ey = uy, ez = uz;
                rotate_dir(ex, ey, ez, cos_t, phi);
                push_sec_e(ex, ey, ez, e_mev, weight);
            } else {
                local_out += static_cast<double>(e_mev) * dw;
            }
            flush_out();
            return;
        } else if (r < s_pe + s_comp) {
            float e_prime, cos_t;
            sample_compton(ph, mat, e_mev, rng, e_prime, cos_t);
            float phi = TWO_PI_F * rng.uniform();
            float e_recoil = fmaxf(0.0f, e_mev - e_prime);
            float old_ux = ux, old_uy = uy, old_uz = uz;
            rotate_dir(ux, uy, uz, cos_t, phi);
            if (enable_electron_transport && e_recoil > e_cut_mev) {
                float rex = e_mev * old_ux - e_prime * ux;
                float rey = e_mev * old_uy - e_prime * uy;
                float rez = e_mev * old_uz - e_prime * uz;
                float r2 = rex * rex + rey * rey + rez * rez;
                if (r2 > 1e-18f) {
                    float ir = rsqrtf(r2);
                    rex *= ir; rey *= ir; rez *= ir;
                } else {
                    rex = old_ux; rey = old_uy; rez = old_uz;
                }
                push_sec_e(rex, rey, rez, e_recoil, weight);
            } else {
                local_out += static_cast<double>(e_recoil) * dw;
            }
            e_mev = e_prime;
        } else if (r < s_pe + s_comp + s_rayl) {
            float cos_t = sample_rayleigh(ph, mat, e_mev, rng);
            float phi = TWO_PI_F * rng.uniform();
            rotate_dir(ux, uy, uz, cos_t, phi);
        } else {
            float ke_tot = fmaxf(0.0f, e_mev - 2.0f * ME_MEV);
            audit_add(q.energy_audit, AUDIT_MASS_NET, 2.0 * static_cast<double>(ME_MEV) * dw);
            float ke1 = ke_tot * rng.uniform();
            float ke2 = ke_tot - ke1;
            if (enable_electron_transport) {
                push_sec_e(ux, uy, uz, ke1, weight);
                push_sec_e(ux, uy, uz, ke2, -weight);
            } else {
                local_out += static_cast<double>(ke_tot) * dw;
                wf_emit_annihilation(q, rng, px, py, pz, weight, cur_solid);
            }
            flush_out();
            return;
        }
    }

    flush_out();
    wf_push_ps(q.gamma_out, q.gamma_sid_out, &q.cnt[WF_Q_GAMMA], q.q_cap,
               px, py, pz, ux, uy, uz, e_mev, weight, cur_solid, q.energy_audit);
}
#endif // DALAFLASH_USE_HIPRT

// Uniform Wavefront Kernel 4: Pure CT Electron Transport (16 waves/SIMD, ZERO HIPRT / ZERO photon code!)
// Any bremsstrahlung or annihilation photons emitted inside the CT are appended to ct_g_out for Kernel 5.
__global__ void wf_ct_electron_kernel(
    DeviceCT ct,
    DevicePhysics ph,
    const PhspParticle* __restrict__ in_ct_e,
    uint32_t count,
    uint64_t rng_tag,
    float e_cut_mev,
    PhspParticle* ct_g_out,
    uint32_t* ct_g_cnt,
    uint32_t ct_g_cap) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    PhspParticle p = in_ct_e[tid];
    float weight = fabsf(p.weight_tag);
    int is_pos = (p.weight_tag < 0.0f) ? 1 : 0;

    Pcg32 rng;
    rng.seed(rng_tag ^ (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL + 11ULL),
             (rng_tag * 0x94D049BB133111EBULL) ^ (tid + 6151ULL));

    transport_electron<true>(ct, ph, rng, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, e_cut_mev,
                             weight, is_pos, nullptr, nullptr, 0, ct_g_out, ct_g_cnt, ct_g_cap);
}

// Uniform Wavefront Kernel 5: Pure CT Photon Transport (62 VGPRs, 16 waves/SIMD, ZERO scratch!)
__global__ void wf_ct_photon_kernel(
    DeviceCT ct,
    DevicePhysics ph,
    const PhspParticle* __restrict__ in_ct_g,
    uint32_t count,
    uint64_t rng_tag,
    int enable_electron_transport,
    float e_cut_mev) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    PhspParticle p = in_ct_g[tid];
    Pcg32 rng;
    rng.seed(rng_tag ^ (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL + 17ULL),
             (rng_tag * 0xBF58476D1CE4E5B9ULL) ^ (tid + 7919ULL));

    transport_photon(ct, ph, rng, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev,
                     enable_electron_transport, e_cut_mev, fabsf(p.weight_tag));
}

// CT-Only Fast Path Kernels (zero beamline overhead when n_triangles == 0)
template <bool IsElectronBeam>
__global__ void transport_kernel(
    DeviceCT ct,
    DevicePhysics ph,
    const BeamSpec* __restrict__ beams,
    int beam_idx,
    uint64_t hist_offset,
    uint64_t hist_count,
    uint32_t seed_base,
    int enable_electron_transport,
    float e_cut_mev) {

    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const BeamSpec& beam = beams[beam_idx];

    Pcg32 rng;
    rng.seed(static_cast<uint64_t>(seed_base) * 0x9E3779B97F4A7C15ULL ^ (tid + 1ULL),
             (static_cast<uint64_t>(beam_idx) << 32) ^ (hist_offset + tid + 1337ULL));

    double local_init = 0.0, local_esc = 0.0;
    for (uint64_t h = tid; h < hist_count; h += stride) {
        float px, py, pz, ux, uy, uz, e_mev;
        sample_beam_primary(beam, rng, px, py, pz, ux, uy, uz, e_mev);
        local_init += static_cast<double>(e_mev);

        float t_enter = 0.0f;
        if (!intersect_ct_box(px, py, pz, ux, uy, uz, ct.lx, ct.ly, ct.lz, t_enter)) {
            local_esc += static_cast<double>(e_mev);
            continue;
        }
        if (t_enter > 0.0f) {
            px += ux * (t_enter + 1e-5f);
            py += uy * (t_enter + 1e-5f);
            pz += uz * (t_enter + 1e-5f);
        }

        if constexpr (IsElectronBeam) {
            ParticleState brem_q[16];
            int n_brem = 0;
            int is_pos = (beam.particle_type == PARTICLE_POSITRON) ? 1 : 0;
            transport_electron<true>(ct, ph, rng, px, py, pz, ux, uy, uz, e_mev, e_cut_mev,
                                     1.0f, is_pos, brem_q, &n_brem, 16);
            for (int ib = 0; ib < n_brem; ++ib) {
                transport_photon(ct, ph, rng, brem_q[ib].px, brem_q[ib].py, brem_q[ib].pz,
                                 brem_q[ib].ux, brem_q[ib].uy, brem_q[ib].uz,
                                 brem_q[ib].e_mev, enable_electron_transport, e_cut_mev, 1.0f);
            }
        } else {
            transport_photon(ct, ph, rng, px, py, pz, ux, uy, uz, e_mev, enable_electron_transport, e_cut_mev, 1.0f);
        }
    }
    audit_add(ct.energy_audit, AUDIT_INIT, local_init);
    audit_add(ct.energy_audit, AUDIT_ESC, local_esc);
}

template <bool IsElectron>
__global__ void transport_phsp_kernel(
    DeviceCT ct,
    DevicePhysics ph,
    const PhspParticle* __restrict__ particles,
    uint64_t n_own,
    uint64_t disjoint_stride,
    uint64_t batch_rem,
    uint64_t reuse_offset,
    uint64_t reuse_count,
    uint32_t src_idx,
    uint32_t seed_base,
    int enable_electron_transport,
    float e_cut_mev) {

    uint64_t total_work = n_own * reuse_count;
    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    Pcg32 rng;
    rng.seed(static_cast<uint64_t>(seed_base) * 0x9E3779B97F4A7C15ULL
                 ^ (static_cast<uint64_t>(batch_rem) * 0xBF58476D1CE4E5B9ULL)
                 ^ (tid + 1ULL),
             (static_cast<uint64_t>(src_idx + 100u) << 32)
                 ^ ((reuse_offset + 1ULL) * 0x94D049BB133111EBULL)
                 ^ (tid + 7919ULL));

    double local_init = 0.0, local_esc = 0.0;
    for (uint64_t h = tid; h < total_work; h += stride) {
        uint64_t own_idx = h % n_own;
        uint64_t pidx = own_idx * disjoint_stride + batch_rem;
        PhspParticle p = particles[pidx];

        float px = p.px, py = p.py, pz = p.pz;
        float ux = p.ux, uy = p.uy, uz = p.uz;
        float e_mev = p.e_mev;
        float weight = fabsf(p.weight_tag);
        int is_pos = (p.weight_tag < 0.0f) ? 1 : 0;
        local_init += static_cast<double>(e_mev) * static_cast<double>(weight);

        float t_enter = 0.0f;
        if (!intersect_ct_box(px, py, pz, ux, uy, uz, ct.lx, ct.ly, ct.lz, t_enter)) {
            local_esc += static_cast<double>(e_mev) * static_cast<double>(weight);
            continue;
        }
        if (t_enter > 0.0f) {
            px += ux * (t_enter + 1e-5f);
            py += uy * (t_enter + 1e-5f);
            pz += uz * (t_enter + 1e-5f);
        }

        if constexpr (IsElectron) {
            ParticleState brem_q[16];
            int n_brem = 0;
            transport_electron<true>(ct, ph, rng, px, py, pz, ux, uy, uz, e_mev, e_cut_mev,
                                     weight, is_pos, brem_q, &n_brem, 16);
            for (int ib = 0; ib < n_brem; ++ib) {
                transport_photon(ct, ph, rng, brem_q[ib].px, brem_q[ib].py, brem_q[ib].pz,
                                 brem_q[ib].ux, brem_q[ib].uy, brem_q[ib].uz,
                                 brem_q[ib].e_mev, enable_electron_transport, e_cut_mev, weight);
            }
        } else {
            transport_photon(ct, ph, rng, px, py, pz, ux, uy, uz, e_mev, enable_electron_transport, e_cut_mev, weight);
        }
    }
    audit_add(ct.energy_audit, AUDIT_INIT, local_init);
    audit_add(ct.energy_audit, AUDIT_ESC, local_esc);
}

// ============================================================================
// Magnetic Beamline Optics (CT-only magnet path)
// + Full Multi-Generation CT Electromagnetic Shower Engine (up to 350 MeV VHEE)
// + Unified Heavy Charged Particle & Geant4 Nuclear Fragmentation Engine (p..C-12)
// ============================================================================

// Propagate an electron/positron from upstream beamline through arbitrary quadrupole/dipole magnets
// and ambient air drifts (with full Geant4 air MSC, energy loss, and bremsstrahlung) into the CT box.
__device__ bool propagate_em_magnets_and_air(
    const DeviceCT& ct, const DevicePhysics& ph, const DeviceMagnets& dm, Pcg32& rng,
    float& px, float& py, float& pz, float& ux, float& uy, float& uz,
    float& e_mev, int is_pos, float e_cut_mev,
    PhspParticle* ct_g_out, uint32_t* ct_g_cnt, uint32_t ct_g_cap) {

    float q_sgn = is_pos ? 1.0f : -1.0f;
    double e_d = static_cast<double>(e_mev);
    double local_out = 0.0;
    auto flush_out = [&]() {
        e_mev = static_cast<float>(e_d);
        audit_add(ct.energy_audit, AUDIT_DEP_OUT, local_out);
    };
    for (int step = 0; step < 8192; ++step) {
        if (px >= 0.0f && px < ct.lx && py >= 0.0f && py < ct.ly && pz >= 0.0f && pz < ct.lz) {
            flush_out();
            return true; // Reached CT/water phantom!
        }
        if (e_d <= static_cast<double>(e_cut_mev)) {
            local_out += e_d;
            e_d = 0.0;
            flush_out();
            return false;
        }
        e_mev = static_cast<float>(e_d);

        int in_mag = -1;
        for (int mi = 0; mi < dm.n_magnets; ++mi) {
            if (point_in_magnet(dm.magnets[mi], px, py, pz)) {
                in_mag = mi;
                break;
            }
        }

        int mat = dm.world_mat_id;
        float rho = dm.world_density;
        float ds = 0.0f;
        bool inside_mag = (in_mag >= 0);

        if (inside_mag) {
            const BeamlineMagnet& m = dm.magnets[in_mag];
            mat = static_cast<int>(m.mat_id);
            rho = m.density_g_cm3;
            float d_ex = dist_exit_magnet(m, px, py, pz, ux, uy, uz);
            float step_lim = 0.25f; // 2.5 mm RK4 step (72 steps per 18 cm quad -> <1e-9 cm error)
            bool exiting = (d_ex <= step_lim);
            ds = exiting ? d_ex : step_lim;
            float pc = sqrtf(fmaxf(e_mev * (e_mev + 2.0f * ME_MEV), 1e-6f));
            float kappa = q_sgn * 2.99792458f / pc;
            if (ds > 1e-6f) {
                rk4_lorentz_step(m, kappa, ds, px, py, pz, ux, uy, uz);
            }
            if (exiting) {
                // Push cleanly across magnet face even at shallow grazing incidence
                float nudge = (d_ex < 1e-4f) ? 2e-3f : 1e-3f;
                px += ux * nudge;
                py += uy * nudge;
                pz += uz * nudge;
                if (point_in_magnet(m, px, py, pz)) {
                    // Grazing curve bent back onto face -> step outward along dominant face normal
                    float dx_m = m.half_len_cm[0] - fabsf(px - m.center_ct_cm[0]);
                    float dy_m = m.half_len_cm[1] - fabsf(py - m.center_ct_cm[1]);
                    float dz_m = m.half_len_cm[2] - fabsf(pz - m.center_ct_cm[2]);
                    if (dx_m <= dy_m && dx_m <= dz_m) px += (px >= m.center_ct_cm[0] ? 1e-3f : -1e-3f);
                    else if (dy_m <= dz_m)            py += (py >= m.center_ct_cm[1] ? 1e-3f : -1e-3f);
                    else                              pz += (pz >= m.center_ct_cm[2] ? 1e-3f : -1e-3f);
                }
            }
        } else {
            // Find nearest intersection ahead: CT box or any magnet box
            float d_next = 1e30f;
            float t_ct = 1e30f;
            if (intersect_ct_box(px, py, pz, ux, uy, uz, ct.lx, ct.ly, ct.lz, t_ct)) {
                d_next = fminf(d_next, t_ct);
            }
            for (int mi = 0; mi < dm.n_magnets; ++mi) {
                const BeamlineMagnet& m = dm.magnets[mi];
                float bmin[3] = {m.center_ct_cm[0] - m.half_len_cm[0],
                                 m.center_ct_cm[1] - m.half_len_cm[1],
                                 m.center_ct_cm[2] - m.half_len_cm[2]};
                float bmax[3] = {m.center_ct_cm[0] + m.half_len_cm[0],
                                 m.center_ct_cm[1] + m.half_len_cm[1],
                                 m.center_ct_cm[2] + m.half_len_cm[2]};
                float tin = 1e30f, tout = 0.0f;
                if (intersect_aabb(px, py, pz, ux, uy, uz, bmin, bmax, tin, tout) && tin > 1e-5f) {
                    d_next = fminf(d_next, tin);
                }
            }
            if (d_next >= 1e29f) {
                flush_out();
                audit_add(ct.energy_audit, AUDIT_ESC, e_d);
                return false; // Escaped beamline without hitting magnets or CT!
            }

            float step_lim = (rho > 1e-6f) ? 2.5f : d_next;
            if (d_next <= step_lim) {
                ds = d_next;
                px += ux * (ds + 2e-4f);
                py += uy * (ds + 2e-4f);
                pz += uz * (ds + 2e-4f);
            } else {
                ds = step_lim;
                px += ux * ds;
                py += uy * ds;
                pz += uz * ds;
            }
        }

        // Apply ambient air physics (energy loss, MSC, and bremsstrahlung) if rho > 0
        if (rho > 1e-7f && ds > 1e-6f) {
            float log_e = logf(fmaxf(e_mev, ph.e_min));
            float dedx_r = lookup_e(ph.e_dedx_r, ph, mat, log_e) * rho;
            float inv_l1 = lookup_e(ph.e_inv_lambda1, ph, mat, log_e) * rho;
            float sig_brem = (e_mev > ph.delta_cut_mev) ? (lookup_e(ph.e_sigma_brem, ph, mat, log_e) * rho) : 0.0f;

            double de = fmin(e_d, static_cast<double>(dedx_r) * static_cast<double>(ds));
            float e_mid = fmaxf(static_cast<float>(e_d - 0.5 * de), ph.e_min);
            local_out += de;
            e_d -= de;
            e_mev = static_cast<float>(e_d);
            if (e_d <= static_cast<double>(e_cut_mev)) {
                local_out += e_d;
                e_d = 0.0;
                flush_out();
                return false;
            }

            apply_msc_electron(ph, mat, ux, uy, uz, ds, rho, inv_l1, e_mid, false, rng);

            if (sig_brem > 1e-12f && rng.uniform() < (1.0f - expf(-sig_brem * ds)) && e_mev > ph.delta_cut_mev) {
                float k = sample_brem_photon(ph, mat, e_mev, rng);
                e_d -= static_cast<double>(k);
                e_mev = static_cast<float>(e_d);
                if (k > ph.e_min && ct_g_out != nullptr) {
                    float gamma_r = 1.0f + (e_mev + k) / ME_MEV;
                    float u_b = rng.uniform();
                    float theta_b = sqrtf(u_b / fmaxf(1.0f - u_b, 1e-4f)) / gamma_r;
                    float cos_tb = (theta_b < PI_F) ? cosf(theta_b) : -1.0f;
                    float bx = ux, by = uy, bz = uz;
                    rotate_dir(bx, by, bz, cos_tb, TWO_PI_F * rng.uniform());
                    float tg = 1e30f;
                    if (intersect_ct_box(px, py, pz, bx, by, bz, ct.lx, ct.ly, ct.lz, tg)) {
                        float gx = px + bx * (fmaxf(tg, 0.0f) + 1e-5f);
                        float gy = py + by * (fmaxf(tg, 0.0f) + 1e-5f);
                        float gz = pz + bz * (fmaxf(tg, 0.0f) + 1e-5f);
                        wf_push_p(ct_g_out, ct_g_cnt, ct_g_cap, gx, gy, gz, bx, by, bz, k, 1.0f, ct.energy_audit);
                    } else {
                        audit_add(ct.energy_audit, AUDIT_ESC, static_cast<double>(k));
                    }
                } else if (k > 0.0f) {
                    local_out += static_cast<double>(k);
                }
            }
        }
    }
    flush_out();
    audit_add(ct.energy_audit, AUDIT_DROPPED, e_d);
    return false;
}

template <bool IsElectronBeam>
__global__ void wf_init_em_ct_kernel(
    DeviceCT ct,
    DevicePhysics ph,
    DeviceMagnets dm,
    const BeamSpec* __restrict__ beams,
    int beam_idx,
    uint64_t hist_offset,
    uint32_t count,
    uint32_t seed_base,
    float e_cut_mev,
    PhspParticle* ct_e_out, uint32_t* ct_e_cnt, uint32_t ct_e_cap,
    PhspParticle* ct_g_out, uint32_t* ct_g_cnt, uint32_t ct_g_cap) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    const BeamSpec& beam = beams[beam_idx];

    Pcg32 rng;
    rng.seed(static_cast<uint64_t>(seed_base) * 0x9E3779B97F4A7C15ULL ^ (hist_offset + tid + 1ULL),
             (static_cast<uint64_t>(beam_idx) << 32) ^ (hist_offset + tid + 1337ULL));

    float px, py, pz, ux, uy, uz, e_mev;
    sample_beam_primary(beam, rng, px, py, pz, ux, uy, uz, e_mev);
    audit_add(ct.energy_audit, AUDIT_INIT, static_cast<double>(e_mev));

    if constexpr (IsElectronBeam) {
        int is_pos = (beam.particle_type == PARTICLE_POSITRON) ? 1 : 0;
        float wtag = is_pos ? -1.0f : 1.0f;
        if (propagate_em_magnets_and_air(ct, ph, dm, rng, px, py, pz, ux, uy, uz, e_mev, is_pos, e_cut_mev,
                                         ct_g_out, ct_g_cnt, ct_g_cap)) {
            wf_push_p(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, ux, uy, uz, e_mev, wtag, ct.energy_audit);
        }
    } else {
        float t_enter = 0.0f;
        if (!intersect_ct_box(px, py, pz, ux, uy, uz, ct.lx, ct.ly, ct.lz, t_enter)) {
            audit_add(ct.energy_audit, AUDIT_ESC, static_cast<double>(e_mev));
            return;
        }
        if (t_enter > 0.0f) {
            px += ux * (t_enter + 1e-5f);
            py += uy * (t_enter + 1e-5f);
            pz += uz * (t_enter + 1e-5f);
        }
        wf_push_p(ct_g_out, ct_g_cnt, ct_g_cap, px, py, pz, ux, uy, uz, e_mev, 1.0f, ct.energy_audit);
    }
}

template <bool IsElectron>
__global__ void wf_init_phsp_ct_kernel(
    DeviceCT ct,
    const PhspParticle* __restrict__ particles,
    uint64_t n_own,
    uint64_t disjoint_stride,
    uint64_t batch_rem,
    uint64_t hist_offset,
    uint32_t count,
    PhspParticle* ct_e_out, uint32_t* ct_e_cnt, uint32_t ct_e_cap,
    PhspParticle* ct_g_out, uint32_t* ct_g_cnt, uint32_t ct_g_cap) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    uint64_t h = hist_offset + static_cast<uint64_t>(tid);
    uint64_t own_idx = h % n_own;
    uint64_t pidx = own_idx * disjoint_stride + batch_rem;
    PhspParticle p = particles[pidx];

    float w = fabsf(p.weight_tag);
    double ew = static_cast<double>(p.e_mev) * static_cast<double>(w);
    audit_add(ct.energy_audit, AUDIT_INIT, ew);

    float px = p.px, py = p.py, pz = p.pz;
    float ux = p.ux, uy = p.uy, uz = p.uz;
    float t_enter = 0.0f;
    if (!intersect_ct_box(px, py, pz, ux, uy, uz, ct.lx, ct.ly, ct.lz, t_enter)) {
        audit_add(ct.energy_audit, AUDIT_ESC, ew);
        return;
    }
    if (t_enter > 0.0f) {
        px += ux * (t_enter + 1e-5f);
        py += uy * (t_enter + 1e-5f);
        pz += uz * (t_enter + 1e-5f);
    }
    if constexpr (IsElectron) {
        wf_push_p(ct_e_out, ct_e_cnt, ct_e_cap, px, py, pz, ux, uy, uz, p.e_mev, p.weight_tag, ct.energy_audit);
    } else {
        wf_push_p(ct_g_out, ct_g_cnt, ct_g_cap, px, py, pz, ux, uy, uz, p.e_mev, w, ct.energy_audit);
    }
}

__global__ void wf_ct_shower_electron_kernel(
    DeviceCT ct,
    DevicePhysics ph,
    const PhspParticle* __restrict__ in_e,
    uint32_t count,
    uint64_t rng_tag,
    float e_cut_mev,
    PhspParticle* ct_g_out,
    uint32_t* ct_g_cnt,
    uint32_t ct_g_cap) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    PhspParticle p = in_e[tid];
    Pcg32 rng;
    rng.seed(rng_tag ^ (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL + 13ULL),
             (rng_tag * 0x94D049BB133111EBULL) ^ (tid + 5471ULL));

    int is_pos = (p.weight_tag < 0.0f) ? 1 : 0;
    float weight = fabsf(p.weight_tag);
    transport_electron<true>(ct, ph, rng, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev, e_cut_mev,
                             weight, is_pos, nullptr, nullptr, 0, ct_g_out, ct_g_cnt, ct_g_cap);
}

__global__ void wf_ct_shower_photon_kernel(
    DeviceCT ct,
    DevicePhysics ph,
    const PhspParticle* __restrict__ in_g,
    uint32_t count,
    uint64_t rng_tag,
    int enable_electron_transport,
    float e_cut_mev,
    PhspParticle* ct_e_out,
    uint32_t* ct_e_cnt,
    uint32_t ct_e_cap) {

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    PhspParticle p = in_g[tid];
    Pcg32 rng;
    rng.seed(rng_tag ^ (static_cast<uint64_t>(tid) * 0x9E3779B97F4A7C15ULL + 17ULL),
             (rng_tag * 0xBF58476D1CE4E5B9ULL) ^ (tid + 7919ULL));

    transport_photon(ct, ph, rng, p.px, p.py, p.pz, p.ux, p.uy, p.uz, p.e_mev,
                     enable_electron_transport, e_cut_mev, fabsf(p.weight_tag),
                     ct_e_out, ct_e_cnt, ct_e_cap);
}

// Unified Heavy Charged Particle Transport Kernel (Protons, Deuterons, He-4, Li-7, Be-9, B-11, C-12)
//   - Geant4 11.3.2 electronic + nuclear stopping power & CSDA range
//   - Exact Bohr/Vavilov energy-loss straggling with Barkas effective charge
//   - Exact Geant4 G4UrbanMsc / G4WentzelVI 1/lambda_1 multiple Coulomb scattering
//   - Geant4 hadronic elastic nuclear scattering + authoritative QGSP_BIC / BinaryLightIon fragmentation bank
//   - Optional RK4 relativistic magnetic optics + air drift before entering the phantom
struct IonState {
    float px, py, pz;
    float ux, uy, uz;
    float e_mev_u;
    int species;
};

__global__ void transport_ion_kernel(
    DeviceCT ct,
    DeviceIonPhysics iph,
    DeviceMagnets dm,
    const BeamSpec* __restrict__ beams,
    int beam_idx,
    uint64_t hist_offset,
    uint64_t hist_count,
    uint32_t seed_base) {

    uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const BeamSpec& beam = beams[beam_idx];
    const int init_sp = max(0, min(static_cast<int>(iph.n_species) - 1,
                                   static_cast<int>(beam.particle_type) - static_cast<int>(PARTICLE_PROTON)));
    const float init_A = iph.ion_nucleons[init_sp];

    Pcg32 rng;
    rng.seed(static_cast<uint64_t>(seed_base) * 0x9E3779B97F4A7C15ULL ^ (tid + 1ULL),
             (static_cast<uint64_t>(beam_idx) << 32) ^ (hist_offset + tid + 27183ULL));

    // Bohr straggling constant: 4 * pi * r_e^2 * (m_e c^2)^2 = 2.60681e-25 MeV^2 cm^2
    constexpr float BOHR_CONST = 2.60681e-25f;

    double loc_init = 0.0, loc_dep_ct = 0.0, loc_dep_out = 0.0, loc_esc = 0.0;
    double loc_ngam = 0.0, loc_nqn = 0.0, loc_drop = 0.0;

    for (uint64_t h = tid; h < hist_count; h += stride) {
        float px, py, pz, ux, uy, uz, e_tot_mev;
        sample_beam_primary(beam, rng, px, py, pz, ux, uy, uz, e_tot_mev);
        loc_init += static_cast<double>(e_tot_mev);
        float eu = e_tot_mev / init_A;

        // Propagate through upstream air drift & any magnetic beamline elements into CT box
        bool hit_ct = false;
        if (dm.n_magnets > 0 || (px < 0.0f || px >= ct.lx || py < 0.0f || py >= ct.ly || pz < 0.0f || pz >= ct.lz)) {
            float Z0 = iph.ion_charge[init_sp];
            float M0 = iph.ion_mass_mev[init_sp];
            for (int mstep = 0; mstep < 4096; ++mstep) {
                if (px >= 0.0f && px < ct.lx && py >= 0.0f && py < ct.ly && pz >= 0.0f && pz < ct.lz) {
                    hit_ct = true;
                    break;
                }
                if (eu <= iph.ie_min) break;
                int in_mag = -1;
                for (int mi = 0; mi < dm.n_magnets; ++mi) {
                    if (point_in_magnet(dm.magnets[mi], px, py, pz)) { in_mag = mi; break; }
                }
                int mat = dm.world_mat_id;
                float rho = dm.world_density;
                float ds = 0.0f;
                if (in_mag >= 0) {
                    const BeamlineMagnet& m = dm.magnets[in_mag];
                    mat = static_cast<int>(m.mat_id);
                    rho = m.density_g_cm3;
                    float d_ex = dist_exit_magnet(m, px, py, pz, ux, uy, uz);
                    bool exiting = (d_ex <= 0.25f);
                    ds = exiting ? d_ex : 0.25f;
                    float ek = eu * init_A;
                    float pc = sqrtf(fmaxf(ek * (ek + 2.0f * M0), 1e-6f));
                    float kappa = Z0 * 2.99792458f / pc;
                    if (ds > 1e-6f) rk4_lorentz_step(m, kappa, ds, px, py, pz, ux, uy, uz);
                    if (exiting) { px += ux * 2e-4f; py += uy * 2e-4f; pz += uz * 2e-4f; }
                } else {
                    float d_next = 1e30f, t_ct = 1e30f;
                    if (intersect_ct_box(px, py, pz, ux, uy, uz, ct.lx, ct.ly, ct.lz, t_ct)) d_next = fminf(d_next, t_ct);
                    for (int mi = 0; mi < dm.n_magnets; ++mi) {
                        const BeamlineMagnet& m = dm.magnets[mi];
                        float bmin[3] = {m.center_ct_cm[0] - m.half_len_cm[0], m.center_ct_cm[1] - m.half_len_cm[1], m.center_ct_cm[2] - m.half_len_cm[2]};
                        float bmax[3] = {m.center_ct_cm[0] + m.half_len_cm[0], m.center_ct_cm[1] + m.half_len_cm[1], m.center_ct_cm[2] + m.half_len_cm[2]};
                        float tin = 1e30f, tout = 0.0f;
                        if (intersect_aabb(px, py, pz, ux, uy, uz, bmin, bmax, tin, tout) && tin > 1e-5f) d_next = fminf(d_next, tin);
                    }
                    if (d_next >= 1e29f) break;
                    float slim = (rho > 1e-6f) ? 5.0f : d_next;
                    if (d_next <= slim) {
                        ds = d_next;
                        px += ux * (ds + 2e-4f); py += uy * (ds + 2e-4f); pz += uz * (ds + 2e-4f);
                    } else {
                        ds = slim;
                        px += ux * ds; py += uy * ds; pz += uz * ds;
                    }
                }
                if (rho > 1e-7f && ds > 1e-6f) {
                    float log_eu = logf(fmaxf(eu, iph.ie_min));
                    float dedx = lookup_ion(iph.ion_dedx, iph, init_sp, mat, log_eu) * rho;
                    float inv_l1 = lookup_ion(iph.ion_inv_lambda1, iph, init_sp, mat, log_eu) * rho;
                    float deu = fminf(eu, (dedx * ds) / init_A);
                    loc_dep_out += static_cast<double>(deu * init_A);
                    eu -= deu;
                    apply_msc_vmf(ux, uy, uz, ds * inv_l1, rng);
                }
            }
        } else {
            hit_ct = true;
        }
        if (!hit_ct) {
            if (eu <= iph.ie_min) loc_dep_out += static_cast<double>(eu * init_A);
            else                  loc_esc += static_cast<double>(eu * init_A);
            continue;
        }
        if (eu <= iph.ie_min) {
            loc_dep_out += static_cast<double>(eu * init_A);
            continue;
        }

        constexpr int MAX_ISTACK = 24;
        IonState istack[MAX_ISTACK];
        int isp = 0;
        istack[isp++] = {px, py, pz, ux, uy, uz, eu, init_sp};

        while (isp > 0) {
            IonState cur = istack[--isp];
            px = cur.px; py = cur.py; pz = cur.pz;
            ux = cur.ux; uy = cur.uy; uz = cur.uz;
            eu = cur.e_mev_u;
            int sp = cur.species;
            float A = iph.ion_nucleons[sp];
            float Z = iph.ion_charge[sp];
            float M = iph.ion_mass_mev[sp];
            float z_m23 = powf(Z, -2.0f / 3.0f);

            int ix = static_cast<int>(px * ct.inv_dx);
            int iy = static_cast<int>(py * ct.inv_dy);
            int iz = static_cast<int>(pz * ct.inv_dz);

            bool ion_done = false;
            for (int step = 0; step < 8192; ++step) {
                if (ix < 0 || ix >= ct.nx || iy < 0 || iy >= ct.ny || iz < 0 || iz >= ct.nz) {
                    loc_esc += static_cast<double>(eu * A);
                    ion_done = true;
                    break;
                }
                int vidx = (iz * ct.ny + iy) * ct.nx + ix;
                float ek = eu * A;
                if (eu <= iph.ie_min || ek <= 0.1f) {
                    atomicAdd(&ct.energy_dep_mev[vidx], ek);
                    loc_dep_ct += static_cast<double>(ek);
                    ion_done = true;
                    break;
                }

                int mat = ct.mat_id[vidx];
                float rho = ct.density[vidx];
                float log_eu = logf(fmaxf(eu, iph.ie_min));
                float range_cm = lookup_ion(iph.ion_range, iph, sp, mat, log_eu) / rho;
                if (range_cm < 0.002f) {
                    atomicAdd(&ct.energy_dep_mev[vidx], ek);
                    loc_dep_ct += static_cast<double>(ek);
                    ion_done = true;
                    break;
                }

                float dedx = lookup_ion(iph.ion_dedx, iph, sp, mat, log_eu) * rho;
                float sig_inel = lookup_ion(iph.ion_sigma_inel, iph, sp, mat, log_eu) * rho;
                float sig_el   = lookup_ion(iph.ion_sigma_el, iph, sp, mat, log_eu) * rho;
                float sig_nuc  = sig_inel + sig_el;

                // Exact 3D DDA voxel boundary distance
                float tx = (ux > 1e-12f) ? (((ix + 1) * ct.dx - px) / ux)
                         : ((ux < -1e-12f) ? ((ix * ct.dx - px) / ux) : 1e30f);
                float ty = (uy > 1e-12f) ? (((iy + 1) * ct.dy - py) / uy)
                         : ((uy < -1e-12f) ? ((iy * ct.dy - py) / uy) : 1e30f);
                float tz = (uz > 1e-12f) ? (((iz + 1) * ct.dz - pz) / uz)
                         : ((uz < -1e-12f) ? ((iz * ct.dz - pz) / uz) : 1e30f);
                tx = fmaxf(tx, 0.0f); ty = fmaxf(ty, 0.0f); tz = fmaxf(tz, 0.0f);
                float d_bound = fminf(tx, fminf(ty, tz));

                float s_max = fminf(0.15f * range_cm, fminf(0.05f * ek / fmaxf(dedx, 1e-6f), 0.15f));
                float s_nuc = (sig_nuc > 1e-12f) ? (-logf(rng.uniform()) / sig_nuc) : 1e30f;

                float ds = fminf(d_bound, fminf(s_max, s_nuc));
                bool hit_nuc = (s_nuc < d_bound && s_nuc < s_max);
                bool hit_bound = (!hit_nuc && d_bound <= s_max);

                // Midpoint stopping power + exact Bohr/Vavilov straggling with Barkas effective charge
                float de_est = fminf(ek, dedx * ds);
                float eu_mid = fmaxf(eu - 0.5f * de_est / A, iph.ie_min);
                float log_eum = logf(eu_mid);
                float dedx_mid = lookup_ion(iph.ion_dedx, iph, sp, mat, log_eum) * rho;
                float de_mean = dedx_mid * ds;

                float gamma_r = 1.0f + (eu_mid * A) / M;
                float inv_g2 = 1.0f / (gamma_r * gamma_r);
                float beta2 = fmaxf(1.0f - inv_g2, 1e-6f);
                float beta = sqrtf(beta2);
                float z_eff = Z * (1.0f - expf(-125.0f * beta * z_m23));
                float ne_cm3 = iph.mat_ne_per_g[mat] * rho;
                float var_de = BOHR_CONST * ne_cm3 * z_eff * z_eff * ((1.0f - 0.5f * beta2) / fmaxf(inv_g2, 1e-4f)) * ds;
                float g0, g1;
                rng.gauss2(g0, g1);
                float de = fminf(ek, fmaxf(0.0f, de_mean + sqrtf(fmaxf(var_de, 0.0f)) * g0));

                atomicAdd(&ct.energy_dep_mev[vidx], de);
                loc_dep_ct += static_cast<double>(de);
                ek -= de;
                eu = ek / A;

                px += ux * ds; py += uy * ds; pz += uz * ds;
                if (hit_bound) {
                    if (tx <= ty && tx <= tz) ix += (ux > 0.0f) ? 1 : -1;
                    else if (ty <= tz)        iy += (uy > 0.0f) ? 1 : -1;
                    else                      iz += (uz > 0.0f) ? 1 : -1;
                }

                if (eu <= iph.ie_min || ek <= 0.1f) {
                    if (ix >= 0 && ix < ct.nx && iy >= 0 && iy < ct.ny && iz >= 0 && iz < ct.nz) {
                        atomicAdd(&ct.energy_dep_mev[(iz * ct.ny + iy) * ct.nx + ix], ek);
                        loc_dep_ct += static_cast<double>(ek);
                    } else {
                        loc_esc += static_cast<double>(ek);
                    }
                    ion_done = true;
                    break;
                }

                // Multiple Coulomb scattering (exact Geant4 1/lambda_1)
                float inv_l1_mid = lookup_ion(iph.ion_inv_lambda1, iph, sp, mat, log_eum) * rho;
                apply_msc_vmf(ux, uy, uz, ds * inv_l1_mid, rng);

                if (hit_nuc) {
                    if (rng.uniform() * sig_nuc < sig_el) {
                        // Hadronic elastic nuclear scatter (diffractive q ~ 100 MeV/c + exact target recoil)
                        float pc = sqrtf(fmaxf(ek * (ek + 2.0f * M), 1e-3f));
                        float q_mev = 100.0f * sqrtf(-2.0f * logf(rng.uniform()));
                        float sin_half = fminf(0.95f, q_mev / fmaxf(2.0f * pc, 1e-3f));
                        float cos_t = 1.0f - 2.0f * sin_half * sin_half;
                        rotate_dir(ux, uy, uz, cos_t, TWO_PI_F * rng.uniform());
                        // Typical recoil on O-16 (M_t ~ 14900 MeV)
                        float e_rec = fminf(ek * 0.5f, (q_mev * q_mev) / (2.0f * 14900.0f));
                        atomicAdd(&ct.energy_dep_mev[vidx], e_rec);
                        loc_dep_ct += static_cast<double>(e_rec);
                        ek -= e_rec;
                        eu = ek / A;
                    } else {
                        // Authoritative Geant4 QGSP_BIC / BinaryLightIon inelastic nuclear reaction!
                        float w0 = iph.mat_nuc_cat_w[mat * N_NUC_CAT + 0];
                        float w1 = iph.mat_nuc_cat_w[mat * N_NUC_CAT + 1];
                        float w2 = iph.mat_nuc_cat_w[mat * N_NUC_CAT + 2];
                        int cat = 1;
                        if (sp == 0 && eu < 290.0f) {
                            // Below pion threshold, p+H has zero inelastic XS -> pick strictly between C/N/O and Ca+
                            float ws = w1 + w2;
                            cat = (ws > 1e-6f && rng.uniform() * ws >= w1) ? 2 : 1;
                        } else {
                            float rn = rng.uniform();
                            cat = (rn < w0) ? 0 : ((rn < w0 + w1) ? 1 : 2);
                        }

                        float f_ne = (logf(fmaxf(eu, iph.nuc_e_min)) - iph.log_nuc_e_min) * iph.inv_dlog_nuc_e;
                        f_ne = fminf(fmaxf(f_ne, 0.0f), static_cast<float>(iph.n_nuc_e - 1));
                        int ie = static_cast<int>(f_ne);
                        if (ie < static_cast<int>(iph.n_nuc_e) - 1 && rng.uniform() < (f_ne - static_cast<float>(ie))) {
                            ++ie;
                        }
                        float e_bin_u = expf(iph.log_nuc_e_min + static_cast<float>(ie) / iph.inv_dlog_nuc_e);
                        float e_scale = fminf(1.5f, fmaxf(0.05f, eu / fmaxf(e_bin_u, 1.0f)));

                        uint32_t o = rng.next_u32() % iph.n_nuc_out;
                        size_t oidx = (((static_cast<size_t>(sp) * iph.n_nuc_cat + static_cast<size_t>(cat))
                                       * iph.n_nuc_e + static_cast<size_t>(ie)) * iph.n_nuc_out + o);
                        const NucOutcome& rec = iph.nuc_bank[oidx];

                        double e_loc = 0.0;
                        if (rec.local_edep_mev > 0.0f) {
                            float dep_loc = rec.local_edep_mev * e_scale;
                            atomicAdd(&ct.energy_dep_mev[vidx], dep_loc);
                            loc_dep_ct += static_cast<double>(dep_loc);
                            e_loc = static_cast<double>(dep_loc);
                        }
                        double e_gam = (rec.gamma_edep_mev > 0.0f)
                            ? static_cast<double>(rec.gamma_edep_mev * e_scale) : 0.0;
                        loc_ngam += e_gam;

                        double e_frags = 0.0;
                        for (uint32_t k = 0; k < rec.n_frags; ++k) {
                            const NucFrag& fr = rec.frags[k];
                            float feu = fr.e_mev_u * e_scale;
                            int fsp = static_cast<int>(fr.species);
                            float f_ek = feu * iph.ion_nucleons[fsp];
                            if (feu > iph.ie_min && isp < MAX_ISTACK) {
                                float fx = ux, fy = uy, fz = uz;
                                rotate_dir(fx, fy, fz, fr.cos_theta, TWO_PI_F * rng.uniform());
                                istack[isp++] = {px, py, pz, fx, fy, fz, feu, fsp};
                                e_frags += static_cast<double>(f_ek);
                            } else if (feu > 0.0f) {
                                atomicAdd(&ct.energy_dep_mev[vidx], f_ek);
                                loc_dep_ct += static_cast<double>(f_ek);
                                e_frags += static_cast<double>(f_ek);
                            }
                        }
                        loc_nqn += static_cast<double>(ek) - e_loc - e_gam - e_frags;
                        ion_done = true;
                        break; // Primary ion reacted; secondary fragments now on istack!
                    }
                }
            }
            if (!ion_done) {
                loc_drop += static_cast<double>(eu * A);
            }
        }
    }
    audit_add(ct.energy_audit, AUDIT_INIT,       loc_init);
    audit_add(ct.energy_audit, AUDIT_DEP_CT,     loc_dep_ct);
    audit_add(ct.energy_audit, AUDIT_DEP_OUT,    loc_dep_out);
    audit_add(ct.energy_audit, AUDIT_ESC,        loc_esc);
    audit_add(ct.energy_audit, AUDIT_NUC_GAMMA,  loc_ngam);
    audit_add(ct.energy_audit, AUDIT_NUC_Q_NEUT, loc_nqn);
    audit_add(ct.energy_audit, AUDIT_DROPPED,    loc_drop);
}

// Double-precision Welford online batch accumulator (immune to fp32 cancellation at <0.5% uncertainty)
__global__ void welford_accumulate_batch_kernel(
    float* __restrict__ batch_edep,
    double* __restrict__ mean_edep,
    double* __restrict__ m2_edep,
    size_t n_voxels,
    int batch_num) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_voxels) return;
    double x = static_cast<double>(batch_edep[idx]);
    batch_edep[idx] = 0.0f;
    double mu = mean_edep[idx];
    double delta = x - mu;
    double new_mu = mu + delta / static_cast<double>(batch_num);
    double delta2 = x - new_mu;
    mean_edep[idx] = new_mu;
    m2_edep[idx] += delta * delta2;
}

__global__ void finalize_dose_and_std_kernel(
    const double* __restrict__ mean_edep,
    const double* __restrict__ m2_edep,
    const float* __restrict__ density_g_cm3,
    float* __restrict__ dose_gy,
    float* __restrict__ std_gy,
    size_t n_voxels,
    int n_batches,
    float voxel_vol_cm3) {

    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_voxels) return;
    double mu = mean_edep[idx];
    if (mu <= 0.0) {
        dose_gy[idx] = 0.0f;
        std_gy[idx] = 0.0f;
        return;
    }
    double nb = static_cast<double>(n_batches);
    double e_tot = nb * mu;
    double e_std = (n_batches >= 2) ? sqrt(fmax(0.0, (nb / (nb - 1.0)) * m2_edep[idx])) : 0.0;
    double mass_kg = fmax(static_cast<double>(density_g_cm3[idx]) * 1.0e-3 * static_cast<double>(voxel_vol_cm3), 1e-20);
    double scale = static_cast<double>(MEV_TO_JOULE) / mass_kg;
    dose_gy[idx] = static_cast<float>(e_tot * scale);
    std_gy[idx] = static_cast<float>(e_std * scale);
}

// Fast GPU reductions for uncertainty-driven auto-stopping (tissue voxels with density >= 0.05 g/cm^3)
__global__ void reduce_max_tissue_dose_kernel(
    const double* __restrict__ mean_edep,
    const float* __restrict__ density_g_cm3,
    float* __restrict__ d_max_out,
    size_t n_voxels,
    int n_batches,
    float voxel_vol_cm3) {

    __shared__ float smax[256];
    size_t tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float local_max = 0.0f;
    double nb = static_cast<double>(n_batches);
    for (size_t i = idx; i < n_voxels; i += stride) {
        float rho = density_g_cm3[i];
        if (rho < 0.05f) continue;
        double mu = mean_edep[i];
        if (mu <= 0.0) continue;
        float d = static_cast<float>((nb * mu * MEV_TO_JOULE) / (rho * 1.0e-3 * voxel_vol_cm3));
        if (d > local_max) local_max = d;
    }
    smax[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < static_cast<size_t>(s) && smax[tid + s] > smax[tid]) smax[tid] = smax[tid + s];
        __syncthreads();
    }
    if (tid == 0 && smax[0] > 0.0f) {
        // Atomic float max via unsigned CAS (all values non-negative)
        unsigned int* addr = reinterpret_cast<unsigned int*>(d_max_out);
        unsigned int val = __float_as_uint(smax[0]);
        unsigned int old = *addr;
        while (val > old) {
            unsigned int prev = atomicCAS(addr, old, val);
            if (prev == old) break;
            old = prev;
        }
    }
}

__global__ void reduce_high_dose_uncert_kernel(
    const double* __restrict__ mean_edep,
    const double* __restrict__ m2_edep,
    const float* __restrict__ density_g_cm3,
    double* __restrict__ d_sum_rel_out,
    unsigned long long* __restrict__ d_cnt_out,
    size_t n_voxels,
    int n_batches,
    float voxel_vol_cm3,
    float dose_thresh) {

    __shared__ double ssum[256];
    __shared__ unsigned long long scnt[256];
    size_t tid = threadIdx.x;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    double lsum = 0.0;
    unsigned long long lcnt = 0;
    double nb = static_cast<double>(n_batches);
    double var_fac = (n_batches >= 2) ? (1.0 / (nb * (nb - 1.0))) : 0.0;
    for (size_t i = idx; i < n_voxels; i += stride) {
        float rho = density_g_cm3[i];
        if (rho < 0.05f) continue;
        double mu = mean_edep[i];
        if (mu <= 0.0) continue;
        float d = static_cast<float>((nb * mu * MEV_TO_JOULE) / (rho * 1.0e-3 * voxel_vol_cm3));
        if (d >= dose_thresh) {
            double rel = sqrt(fmax(0.0, var_fac * m2_edep[i])) / mu;
            lsum += rel;
            lcnt += 1ULL;
        }
    }
    ssum[tid] = lsum;
    scnt[tid] = lcnt;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < static_cast<size_t>(s)) {
            ssum[tid] += ssum[tid + s];
            scnt[tid] += scnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0 && scnt[0] > 0) {
        atomicAdd(d_sum_rel_out, ssum[0]);
        atomicAdd(d_cnt_out, scnt[0]);
    }
}

// Build exact 8x8x8 super-voxel majorant table on host
static std::vector<float> build_block_majorants(
    const HostCase& hc, const HostPhysics& hp, int& bnx, int& bny, int& bnz) {

    const int nx = static_cast<int>(hc.hdr.nx);
    const int ny = static_cast<int>(hc.hdr.ny);
    const int nz = static_cast<int>(hc.hdr.nz);
    bnx = (nx + BLOCK_SIZE - 1) >> BLOCK_SHIFT;
    bny = (ny + BLOCK_SIZE - 1) >> BLOCK_SHIFT;
    bnz = (nz + BLOCK_SIZE - 1) >> BLOCK_SHIFT;

    const int n_mat = static_cast<int>(hp.hdr.n_materials);
    const int n_e = static_cast<int>(hp.hdr.n_energy_bins);

    // Precompute max total mass attenuation per (material, coarse energy band)
    std::vector<float> mat_band_max(n_mat * N_COARSE_E, 0.0f);
    for (int m = 0; m < n_mat; ++m) {
        for (int k = 0; k < N_COARSE_E; ++k) {
            int i0 = (k * (n_e - 1)) / N_COARSE_E;
            int i1 = ((k + 1) * (n_e - 1)) / N_COARSE_E;
            i0 = std::max(0, i0 - 1);
            i1 = std::min(n_e - 1, i1 + 1);
            float mx = 0.0f;
            for (int ie = i0; ie <= i1; ++ie) {
                int idx = m * n_e + ie;
                float tot = hp.mu_pe[idx] + hp.mu_comp[idx] + hp.mu_rayl[idx] + hp.mu_pair[idx];
                if (tot > mx) mx = tot;
            }
            // Add tiny 0.5% headroom for floating-point interpolation safety
            mat_band_max[m * N_COARSE_E + k] = mx * 1.005f;
        }
    }

    // For each 8x8x8 block, record max density seen for each material ID present in that block,
    // then compute tight exact majorant across every coarse energy band.
    const size_t n_blocks = static_cast<size_t>(bnx) * bny * bnz;
    std::vector<float> block_sigma_max(n_blocks * N_COARSE_E, 0.0f);

    std::vector<float> local_mat_max_rho(n_mat, 0.0f);
    for (int biz = 0; biz < bnz; ++biz) {
        int z0 = biz << BLOCK_SHIFT;
        int z1 = std::min(nz, z0 + BLOCK_SIZE);
        for (int biy = 0; biy < bny; ++biy) {
            int y0 = biy << BLOCK_SHIFT;
            int y1 = std::min(ny, y0 + BLOCK_SIZE);
            for (int bix = 0; bix < bnx; ++bix) {
                int x0 = bix << BLOCK_SHIFT;
                int x1 = std::min(nx, x0 + BLOCK_SIZE);
                std::fill(local_mat_max_rho.begin(), local_mat_max_rho.end(), 0.0f);
                for (int z = z0; z < z1; ++z) {
                    for (int y = y0; y < y1; ++y) {
                        size_t row = (static_cast<size_t>(z) * ny + y) * nx;
                        for (int x = x0; x < x1; ++x) {
                            uint8_t m = hc.mat_id[row + x];
                            float r = hc.density[row + x];
                            if (r > local_mat_max_rho[m]) local_mat_max_rho[m] = r;
                        }
                    }
                }
                size_t bidx = (static_cast<size_t>(biz) * bny + biy) * bnx + bix;
                float* dst = &block_sigma_max[bidx * N_COARSE_E];
                for (int m = 0; m < n_mat; ++m) {
                    float mr = local_mat_max_rho[m];
                    if (mr <= 0.0f) continue;
                    const float* mb = &mat_band_max[m * N_COARSE_E];
                    for (int k = 0; k < N_COARSE_E; ++k) {
                        float sig = mr * mb[k];
                        if (sig > dst[k]) dst[k] = sig;
                    }
                }
            }
        }
    }
    return block_sigma_max;
}

RunResult run_gpu_simulation(
    const HostCase& hc,
    const HostPhysics& hp,
    const std::vector<LoadedPhsp>& phsp_data,
    const RunOptions& opts) {

    auto t_setup0 = std::chrono::steady_clock::now();

    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));
    if (dev_count <= 0) {
        std::fprintf(stderr, "ERROR: No HIP GPU found.\n");
        std::exit(1);
    }
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("Using HIP GPU 0: %s (%d CUs, %.1f GB VRAM)\n",
                prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    int bnx = 0, bny = 0, bnz = 0;
    auto block_sigma_max = build_block_majorants(hc, hp, bnx, bny, bnz);

    auto upload = [](const auto& vec) {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        if (vec.empty()) return static_cast<T*>(nullptr);
        T* dptr = nullptr;
        size_t bytes = vec.size() * sizeof(T);
        HIP_CHECK(hipMalloc(&dptr, bytes));
        HIP_CHECK(hipMemcpy(dptr, vec.data(), bytes, hipMemcpyHostToDevice));
        return dptr;
    };

    float* d_mu_pe = upload(hp.mu_pe);
    float* d_mu_comp = upload(hp.mu_comp);
    float* d_mu_rayl = upload(hp.mu_rayl);
    float* d_mu_pair = upload(hp.mu_pair);
    float* d_e_dedx_tot = upload(hp.e_dedx_tot);
    float* d_e_dedx_rad = upload(hp.e_dedx_rad);
    float* d_e_dedx_r = upload(hp.e_dedx_r);
    float* d_e_sigma_ioni = upload(hp.e_sigma_ioni);
    float* d_e_sigma_brem = upload(hp.e_sigma_brem);
    float* d_e_range = upload(hp.e_range);
    float* d_e_inv_lambda1 = upload(hp.e_inv_lambda1);
    float* d_mat_x0 = upload(hp.mat_x0_g_cm2);
    float* d_mat_zeff = upload(hp.mat_zeff);
    std::vector<float> mat_z_cbrt(hp.mat_zeff.size(), 1.0f);
    for (size_t i = 0; i < hp.mat_zeff.size(); ++i) {
        mat_z_cbrt[i] = std::cbrt(std::max(hp.mat_zeff[i], 1.0f));
    }
    float* d_mat_z_cbrt = upload(mat_z_cbrt);
    float* d_sf_norm = upload(hp.sf_norm);
    float* d_ff2_norm = upload(hp.ff2_norm);

    uint8_t* d_mat_id = upload(hc.mat_id);
    float* d_density = upload(hc.density);
    float* d_block_sigma_max = upload(block_sigma_max);
    BeamSpec* d_beams = upload(hc.beams);

    // Optional AMD HIPRT hardware BVH8 beamline geometry (STL collimators + scattering foils)
    const bool has_beamline = (hc.beamline.hdr.n_triangles > 0);
#ifndef DALAFLASH_USE_HIPRT
    if (has_beamline) {
        std::fprintf(stderr, "ERROR: Case contains ray-traced beamline solids (%u triangles), which require building DalaFlash with AMD HIPRT (-DDALAFLASH_HIPRT_DIR=/path/to/HIPRT).\n",
                     hc.beamline.hdr.n_triangles);
        std::exit(1);
    }
#endif
#ifdef DALAFLASH_USE_HIPRT
    hiprtContext rt_ctx = nullptr;
    hiprtGeometry rt_geom = nullptr;
#endif
    BeamlineSolid* d_bl_solids = nullptr;
    BeamlineTriMeta* d_bl_meta = nullptr;
    float* d_bl_verts = nullptr;
    uint32_t* d_bl_indices = nullptr;
    float* d_bl_safety = nullptr;
    float* d_bl_solid_tcut = nullptr;
    float* d_bl_solid_dedx_r = nullptr;
    float* d_bl_solid_sig_ioni = nullptr;
    DeviceBeamline dbl{};

#ifdef DALAFLASH_USE_HIPRT
    if (has_beamline) {
        HIP_CHECK(hipSetDevice(0));
        HIP_CHECK(hipFree(0)); // Ensure primary HIP runtime context is active
        hipCtx_t hip_ctx = nullptr;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        HIP_CHECK(hipCtxGetCurrent(&hip_ctx));
#pragma GCC diagnostic pop

        hiprtContextCreationInput rt_in{};
        rt_in.ctxt = hip_ctx;
        rt_in.device = 0;
        rt_in.deviceType = hiprtDeviceAMD;
        HIPRT_CHECK(hiprtCreateContext(HIPRT_API_VERSION, rt_in, rt_ctx));
        hiprtSetLogLevel(rt_ctx, hiprtLogLevelError | hiprtLogLevelWarn);

        d_bl_solids = upload(hc.beamline.solids);
        d_bl_meta = upload(hc.beamline.tri_meta);
        d_bl_verts = upload(hc.beamline.vertices);
        d_bl_indices = upload(hc.beamline.indices);

        hiprtTriangleMeshPrimitive mesh{};
        mesh.vertices = d_bl_verts;
        mesh.vertexCount = hc.beamline.hdr.n_vertices;
        mesh.vertexStride = 3 * sizeof(float);
        mesh.triangleIndices = d_bl_indices;
        mesh.triangleCount = hc.beamline.hdr.n_triangles;
        mesh.triangleStride = 3 * sizeof(uint32_t);

        hiprtGeometryBuildInput g_in{};
        g_in.type = hiprtPrimitiveTypeTriangleMesh;
        g_in.geomType = 0;
        g_in.primitive.triangleMesh = mesh;

        hiprtBuildOptions b_opts{};
        b_opts.buildFlags = hiprtBuildFlagBitPreferHighQualityBuild;

        size_t temp_bytes = 0;
        HIPRT_CHECK(hiprtGetGeometryBuildTemporaryBufferSize(rt_ctx, g_in, b_opts, temp_bytes));
        void* d_rt_temp = nullptr;
        if (temp_bytes > 0) HIP_CHECK(hipMalloc(&d_rt_temp, temp_bytes));

        HIPRT_CHECK(hiprtCreateGeometry(rt_ctx, g_in, b_opts, rt_geom));
        HIPRT_CHECK(hiprtBuildGeometry(rt_ctx, hiprtBuildOperationBuild, g_in, b_opts, d_rt_temp, nullptr, rt_geom));
        HIP_CHECK(hipDeviceSynchronize());
        if (d_rt_temp) HIP_CHECK(hipFree(d_rt_temp));

        hiprtGeometry rt_geom_compact = nullptr;
        if (hiprtCompactGeometry(rt_ctx, nullptr, rt_geom, rt_geom_compact) == hiprtSuccess && rt_geom_compact != nullptr) {
            rt_geom = rt_geom_compact;
            HIP_CHECK(hipDeviceSynchronize());
        }

        dbl.geom = rt_geom;
        dbl.solids = d_bl_solids;
        dbl.tri_meta = d_bl_meta;
        dbl.n_solids = static_cast<int>(hc.beamline.hdr.n_solids);
        dbl.world_mat_id = static_cast<int>(hc.beamline.hdr.world_mat_id);
        dbl.world_density = hc.beamline.hdr.world_density_g_cm3;
        for (int k = 0; k < 3; ++k) {
            dbl.bbox_min[k] = hc.beamline.hdr.bbox_min[k];
            dbl.bbox_max[k] = hc.beamline.hdr.bbox_max[k];
        }

        // Build Conservative 3D Beamline Safety Field (exact GPU separable 3D EDT)
        {
            constexpr double MAX_EDT_VOXELS = 8000000.0;
            float ext_x = std::max(0.2f, dbl.bbox_max[0] - dbl.bbox_min[0]);
            float ext_y = std::max(0.2f, dbl.bbox_max[1] - dbl.bbox_min[1]);
            float ext_z = std::max(0.2f, dbl.bbox_max[2] - dbl.bbox_min[2]);
            float max_ext = std::max({ext_x, ext_y, ext_z});
            double vol = static_cast<double>(ext_x) * ext_y * ext_z;
            float h = std::max({0.08f, static_cast<float>(std::cbrt(vol / MAX_EDT_VOXELS)),
                                max_ext / static_cast<float>(MAX_EDT_DIM - 4)});
            float pad = h;
            int snx = std::min(MAX_EDT_DIM, std::max(4, static_cast<int>(std::ceil((ext_x + 2.0f * pad) / h))));
            int sny = std::min(MAX_EDT_DIM, std::max(4, static_cast<int>(std::ceil((ext_y + 2.0f * pad) / h))));
            int snz = std::min(MAX_EDT_DIM, std::max(4, static_cast<int>(std::ceil((ext_z + 2.0f * pad) / h))));
            float s_min_x = dbl.bbox_min[0] - pad;
            float s_min_y = dbl.bbox_min[1] - pad;
            float s_min_z = dbl.bbox_min[2] - pad;
            size_t n_svox = static_cast<size_t>(snx) * sny * snz;

            float* d_edt_a = nullptr;
            float* d_edt_b = nullptr;
            HIP_CHECK(hipMalloc(&d_edt_a, n_svox * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_edt_b, n_svox * sizeof(float)));
            HIP_CHECK(hipMalloc(&d_bl_safety, n_svox * sizeof(float)));

            int tb = 256;
            hipLaunchKernelGGL(init_safety_inf_kernel, dim3((n_svox + tb - 1) / tb), dim3(tb), 0, 0, d_edt_a, n_svox);
            hipLaunchKernelGGL(rasterize_beamline_tris_kernel,
                               dim3((hc.beamline.hdr.n_triangles + tb - 1) / tb), dim3(tb), 0, 0,
                               d_bl_verts, d_bl_indices, d_bl_meta, hc.beamline.hdr.n_triangles,
                               d_edt_a, snx, sny, snz, s_min_x, s_min_y, s_min_z, h, 1.0f / h);
            hipLaunchKernelGGL(edt_1d_kernel<0>, dim3((static_cast<uint32_t>(sny) * snz + tb - 1) / tb), dim3(tb), 0, 0,
                               d_edt_a, d_edt_b, snx, sny, snz, h);
            hipLaunchKernelGGL(edt_1d_kernel<1>, dim3((static_cast<uint32_t>(snx) * snz + tb - 1) / tb), dim3(tb), 0, 0,
                               d_edt_b, d_edt_a, snx, sny, snz, h);
            hipLaunchKernelGGL(edt_1d_kernel<2>, dim3((static_cast<uint32_t>(snx) * sny + tb - 1) / tb), dim3(tb), 0, 0,
                               d_edt_a, d_bl_safety, snx, sny, snz, h);
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipFree(d_edt_a));
            HIP_CHECK(hipFree(d_edt_b));

            dbl.safety_grid = d_bl_safety;
            dbl.snx = snx;
            dbl.sny = sny;
            dbl.snz = snz;
            dbl.s_min_x = s_min_x;
            dbl.s_min_y = s_min_y;
            dbl.s_min_z = s_min_z;
            dbl.s_inv_h = 1.0f / h;

            // Build exact per-solid Geant4-matched 0.05 mm (0.005 cm) electron range-cut tables
            // via analytic Moller d(sigma)/d(eps) integration anchored to Geant4 e_sigma_ioni & e_dedx_r.
            {
                constexpr double R_CUT_CM = 0.005;
                uint32_t ns = hc.beamline.hdr.n_solids;
                uint32_t ne = hp.hdr.n_energy_bins;
                double log_e0 = std::log(static_cast<double>(hp.hdr.e_min_mev));
                double log_e1 = std::log(static_cast<double>(hp.hdr.e_max_mev));
                double dlog_e = (log_e1 - log_e0) / static_cast<double>(ne - 1);
                double t0 = static_cast<double>(hp.hdr.delta_cut_mev);

                auto moller_I0 = [](double ea, double gf2, double c2) -> double {
                    return (1.0 - 2.0 * ea) / (ea * (1.0 - ea))
                         + gf2 * (0.5 - ea)
                         - c2 * std::log((1.0 - ea) / ea);
                };
                auto moller_F1 = [](double e, double gf2, double c2) -> double {
                    return std::log(e) + 1.0 / (1.0 - e) + (1.0 + c2) * std::log(1.0 - e) + 0.5 * gf2 * e * e;
                };

                std::vector<float> h_tcut(ns, hp.hdr.delta_cut_mev);
                std::vector<float> h_s_dedx(static_cast<size_t>(ns) * ne, 0.0f);
                std::vector<float> h_s_ioni(static_cast<size_t>(ns) * ne, 0.0f);

                for (uint32_t s = 0; s < ns; ++s) {
                    uint32_t mat = hc.beamline.solids[s].mat_id;
                    double rho = static_cast<double>(hc.beamline.solids[s].density_g_cm3);
                    if (rho <= 1e-10) {
                        h_tcut[s] = hp.hdr.delta_cut_mev;
                        continue; // Vacuum solid: zero dE/dx and zero ionization
                    }
                    double tc = t0;
                    for (uint32_t ie = 0; ie < ne; ++ie) {
                        double r_cm = static_cast<double>(hp.e_range[mat * ne + ie]) / rho;
                        if (r_cm >= R_CUT_CM) {
                            double E_hi = std::exp(log_e0 + ie * dlog_e);
                            if (ie > 0) {
                                double r_lo = static_cast<double>(hp.e_range[mat * ne + ie - 1]) / rho;
                                double E_lo = std::exp(log_e0 + (ie - 1) * dlog_e);
                                double frac = (R_CUT_CM - r_lo) / std::max(r_cm - r_lo, 1e-12);
                                tc = std::max(t0, E_lo * std::pow(E_hi / E_lo, std::clamp(frac, 0.0, 1.0)));
                            } else {
                                tc = std::max(t0, E_hi);
                            }
                            break;
                        }
                    }
                    h_tcut[s] = static_cast<float>(tc);

                    for (uint32_t ie = 0; ie < ne; ++ie) {
                        double E = std::exp(log_e0 + ie * dlog_e);
                        double dedx_r0 = static_cast<double>(hp.e_dedx_r[mat * ne + ie]) * rho;
                        double dedx_tot = static_cast<double>(hp.e_dedx_tot[mat * ne + ie]) * rho;
                        double sig0 = static_cast<double>(hp.e_sigma_ioni[mat * ne + ie]) * rho;
                        double s_dedx = dedx_r0;
                        double s_ioni = sig0;
                        if (tc > t0 * 1.0001 && sig0 > 0.0 && E > 2.0 * t0) {
                            double gamma_r = 1.0 + E / static_cast<double>(ME_MEV);
                            double gf = (gamma_r - 1.0) / gamma_r;
                            double gf2 = gf * gf;
                            double c2 = (2.0 * gamma_r - 1.0) / (gamma_r * gamma_r);
                            double eps0 = t0 / E;
                            double i0_full = moller_I0(eps0, gf2, c2);
                            if (i0_full > 1e-12) {
                                double eps_hi = (E <= 2.0 * tc) ? 0.5 : (tc / E);
                                double i1_sub = std::max(0.0, moller_F1(eps_hi, gf2, c2) - moller_F1(eps0, gf2, c2));
                                double delta_dedx = E * sig0 * (i1_sub / i0_full);
                                s_dedx = std::min(dedx_tot, dedx_r0 + delta_dedx);
                                if (E <= 2.0 * tc) {
                                    s_ioni = 0.0;
                                } else {
                                    double i0_c = std::max(0.0, moller_I0(eps_hi, gf2, c2));
                                    s_ioni = sig0 * std::clamp(i0_c / i0_full, 0.0, 1.0);
                                }
                            }
                        }
                        h_s_dedx[static_cast<size_t>(s) * ne + ie] = static_cast<float>(s_dedx);
                        h_s_ioni[static_cast<size_t>(s) * ne + ie] = static_cast<float>(s_ioni);
                    }
                }
                d_bl_solid_tcut = upload(h_tcut);
                d_bl_solid_dedx_r = upload(h_s_dedx);
                d_bl_solid_sig_ioni = upload(h_s_ioni);
                dbl.solid_tcut_mev = d_bl_solid_tcut;
                dbl.solid_dedx_r = d_bl_solid_dedx_r;
                dbl.solid_sig_ioni = d_bl_solid_sig_ioni;
            }

            std::printf("Built AMD HIPRT BVH8 + 3D Safety Field (%dx%dx%d, h=%.2f mm): %u solids, %u triangles (%u vertices)\n",
                        snx, sny, snz, h * 10.0f,
                        hc.beamline.hdr.n_solids, hc.beamline.hdr.n_triangles, hc.beamline.hdr.n_vertices);
        }
    }
#endif // DALAFLASH_USE_HIPRT

    // Upload v3 Heavy Ion & Geant4 Nuclear Reaction Physics Tables (when present)
    float* d_ion_mass = nullptr;
    float* d_ion_charge = nullptr;
    float* d_ion_nucleons = nullptr;
    float* d_mat_ne_per_g = nullptr;
    float* d_mat_nuc_cat_w = nullptr;
    float* d_ion_dedx = nullptr;
    float* d_ion_range = nullptr;
    float* d_ion_inv_l1 = nullptr;
    float* d_ion_sig_inel = nullptr;
    float* d_ion_sig_el = nullptr;
    NucOutcome* d_nuc_bank = nullptr;
    DeviceIonPhysics diph{};
    if (hp.has_ion_physics) {
        d_ion_mass      = upload(hp.ion_mass_mev);
        d_ion_charge    = upload(hp.ion_charge);
        d_ion_nucleons  = upload(hp.ion_nucleons);
        d_mat_ne_per_g  = upload(hp.mat_ne_per_g);
        d_mat_nuc_cat_w = upload(hp.mat_nuc_cat_w);
        d_ion_dedx      = upload(hp.ion_dedx);
        d_ion_range     = upload(hp.ion_range);
        d_ion_inv_l1    = upload(hp.ion_inv_lambda1);
        d_ion_sig_inel  = upload(hp.ion_sigma_inel);
        d_ion_sig_el    = upload(hp.ion_sigma_el);
        d_nuc_bank      = upload(hp.nuc_bank);

        diph.n_species = hp.ion_hdr.n_species;
        diph.n_mat = hp.hdr.n_materials;
        diph.n_ie = hp.ion_hdr.n_energy_bins;
        diph.n_nuc_cat = hp.ion_hdr.n_nuc_cat;
        diph.n_nuc_e = hp.ion_hdr.n_nuc_e_bins;
        diph.n_nuc_out = hp.ion_hdr.n_nuc_outcomes;
        diph.ie_min = hp.ion_hdr.e_min_mev_u;
        diph.ie_max = hp.ion_hdr.e_max_mev_u;
        diph.log_ie_min = std::log(hp.ion_hdr.e_min_mev_u);
        diph.inv_dlog_ie = static_cast<float>(hp.ion_hdr.n_energy_bins - 1)
                         / (std::log(hp.ion_hdr.e_max_mev_u) - std::log(hp.ion_hdr.e_min_mev_u));
        diph.nuc_e_min = hp.ion_hdr.nuc_e_min_mev_u;
        diph.nuc_e_max = hp.ion_hdr.nuc_e_max_mev_u;
        diph.log_nuc_e_min = std::log(hp.ion_hdr.nuc_e_min_mev_u);
        diph.inv_dlog_nuc_e = static_cast<float>(hp.ion_hdr.n_nuc_e_bins - 1)
                            / (std::log(hp.ion_hdr.nuc_e_max_mev_u) - std::log(hp.ion_hdr.nuc_e_min_mev_u));
        diph.ion_mass_mev = d_ion_mass;
        diph.ion_charge = d_ion_charge;
        diph.ion_nucleons = d_ion_nucleons;
        diph.mat_ne_per_g = d_mat_ne_per_g;
        diph.mat_nuc_cat_w = d_mat_nuc_cat_w;
        diph.ion_dedx = d_ion_dedx;
        diph.ion_range = d_ion_range;
        diph.ion_inv_lambda1 = d_ion_inv_l1;
        diph.ion_sigma_inel = d_ion_sig_inel;
        diph.ion_sigma_el = d_ion_sig_el;
        diph.nuc_bank = d_nuc_bank;
    }

    // Upload v4 Magnetic Beamline Optics (quadrupoles / dipoles)
    BeamlineMagnet* d_magnets = nullptr;
    DeviceMagnets dmag{};
    const bool has_magnets = (!hc.beamline.magnets.empty());
    if (has_magnets) {
        d_magnets = upload(hc.beamline.magnets);
        dmag.magnets = d_magnets;
        dmag.n_magnets = static_cast<int>(hc.beamline.magnets.size());
        dmag.world_mat_id = static_cast<int>(hc.beamline.mag_hdr.world_mat_id);
        dmag.world_density = hc.beamline.mag_hdr.world_density_g_cm3;
    } else if (hc.hdr.version >= 4u) {
        dmag.world_mat_id = static_cast<int>(hc.beamline.mag_hdr.world_mat_id);
        dmag.world_density = hc.beamline.mag_hdr.world_density_g_cm3;
    }

    // Compute unified beamline + magnet + CT escape AABB (padded by 25 cm)
    if (has_beamline) {
        float ct_ext[3] = {hc.hdr.nx * hc.hdr.dx_cm, hc.hdr.ny * hc.hdr.dy_cm, hc.hdr.nz * hc.hdr.dz_cm};
        for (int k = 0; k < 3; ++k) {
            float mn = std::min(dbl.bbox_min[k], 0.0f);
            float mx = std::max(dbl.bbox_max[k], ct_ext[k]);
            for (const auto& m : hc.beamline.magnets) {
                mn = std::min(mn, m.center_ct_cm[k] - m.half_len_cm[k]);
                mx = std::max(mx, m.center_ct_cm[k] + m.half_len_cm[k]);
            }
            for (const auto& bs : hc.beams) {
                mn = std::min(mn, bs.origin_ct_cm[k]);
                mx = std::max(mx, bs.origin_ct_cm[k]);
            }
            dbl.esc_min[k] = mn - 25.0f;
            dbl.esc_max[k] = mx + 25.0f;
        }
    }

    // Determine whether unified beamline CT flushes require multi-generation high-energy EM showers
    bool beamline_em_shower = has_magnets;
    for (const auto& bs : hc.beams) {
        float e_peak = bs.mono_energy_mev;
        if (bs.spec_type != SPEC_MONO_OR_GAUSS && bs.n_spec_bins > 0) {
            e_peak = bs.spec_e_mev[bs.n_spec_bins - 1];
        }
        if (e_peak > 15.0f) beamline_em_shower = true;
    }

    // Check if any beam or phase-space source requires multi-generation CT EM shower queues
    // (always enabled for v4/v5 SBQ1/MSC1 tables so every secondary e-/e+ > e_cut runs full transport,
    // while keeping the legacy v3 kV single-kernel fast path unchanged).
    const bool v5_em_shower = (hp.has_msc1 || hp.has_sbq1);
    beamline_em_shower |= v5_em_shower;
    auto needs_em_shower = [&](const BeamSpec& bs) -> bool {
        if (has_beamline) return false;
        if (bs.particle_type >= PARTICLE_PROTON) return false;
        if (has_magnets || v5_em_shower) return true;
        float e_peak = bs.mono_energy_mev;
        if (bs.spec_type != SPEC_MONO_OR_GAUSS && bs.n_spec_bins > 0) {
            e_peak = bs.spec_e_mev[bs.n_spec_bins - 1];
        }
        if (bs.particle_type == PARTICLE_GAMMA && e_peak > 1.022f) return true;
        if ((bs.particle_type == PARTICLE_ELECTRON || bs.particle_type == PARTICLE_POSITRON) && e_peak > 10.0f) return true;
        return false;
    };
    const bool phsp_em_shower = (!has_beamline && !hc.phsp_sources.empty() && v5_em_shower);
    bool any_em_shower = phsp_em_shower;
    for (const auto& bs : hc.beams) {
        if (needs_em_shower(bs)) any_em_shower = true;
    }

    constexpr uint32_t SH_CHUNK = 131072u;
    constexpr uint32_t SH_CAP   = 4194304u;
    PhspParticle* d_sh_e = nullptr;
    PhspParticle* d_sh_g = nullptr;
    uint32_t*     d_sh_cnt = nullptr;
    if (any_em_shower) {
        HIP_CHECK(hipMalloc(&d_sh_e, SH_CAP * sizeof(PhspParticle)));
        HIP_CHECK(hipMalloc(&d_sh_g, SH_CAP * sizeof(PhspParticle)));
        HIP_CHECK(hipMalloc(&d_sh_cnt, 2 * sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_sh_cnt, 0, 2 * sizeof(uint32_t)));
    }

    // Wavefront ping-pong queues (allocated only when beamline geometry is present)
    constexpr uint32_t WF_CHUNK = 262144u;
    constexpr uint32_t WF_Q_CAP = 3145728u;
    constexpr uint32_t WF_CT_CAP = 2097152u;
    PhspParticle* d_wf_air_e[2] = {nullptr, nullptr};
    PhspParticle* d_wf_light_e[2] = {nullptr, nullptr};
    int16_t*      d_wf_light_sid[2] = {nullptr, nullptr};
    PhspParticle* d_wf_heavy_e[2] = {nullptr, nullptr};
    int16_t*      d_wf_heavy_sid[2] = {nullptr, nullptr};
    PhspParticle* d_wf_gamma[2] = {nullptr, nullptr};
    int16_t*      d_wf_gamma_sid[2] = {nullptr, nullptr};
    PhspParticle* d_wf_ct_e = nullptr;
    PhspParticle* d_wf_ct_g = nullptr;
    uint32_t*     d_wf_cnt = nullptr;

#ifdef DALAFLASH_USE_HIPRT
    if (has_beamline) {
        for (int b = 0; b < 2; ++b) {
            HIP_CHECK(hipMalloc(&d_wf_air_e[b], WF_Q_CAP * sizeof(PhspParticle)));
            HIP_CHECK(hipMalloc(&d_wf_light_e[b], WF_Q_CAP * sizeof(PhspParticle)));
            HIP_CHECK(hipMalloc(&d_wf_light_sid[b], WF_Q_CAP * sizeof(int16_t)));
            HIP_CHECK(hipMalloc(&d_wf_heavy_e[b], WF_Q_CAP * sizeof(PhspParticle)));
            HIP_CHECK(hipMalloc(&d_wf_heavy_sid[b], WF_Q_CAP * sizeof(int16_t)));
            HIP_CHECK(hipMalloc(&d_wf_gamma[b], WF_Q_CAP * sizeof(PhspParticle)));
            HIP_CHECK(hipMalloc(&d_wf_gamma_sid[b], WF_Q_CAP * sizeof(int16_t)));
        }
        HIP_CHECK(hipMalloc(&d_wf_ct_e, WF_CT_CAP * sizeof(PhspParticle)));
        HIP_CHECK(hipMalloc(&d_wf_ct_g, WF_CT_CAP * sizeof(PhspParticle)));
        HIP_CHECK(hipMalloc(&d_wf_cnt, WF_N_QUEUES * sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_wf_cnt, 0, WF_N_QUEUES * sizeof(uint32_t)));
    }
#endif

    struct DevPhsp {
        PhspParticle* d_photons = nullptr;
        PhspParticle* d_electrons = nullptr;
        uint64_t n_photons = 0;
        uint64_t n_electrons = 0;
        uint32_t multiple_use = 1;
    };
    std::vector<DevPhsp> dev_phsps;
    dev_phsps.reserve(phsp_data.size());
    for (const auto& lp : phsp_data) {
        DevPhsp dp{};
        dp.d_photons = upload(lp.photons);
        dp.d_electrons = upload(lp.electrons);
        dp.n_photons = lp.photons.size();
        dp.n_electrons = lp.electrons.size();
        dp.multiple_use = (opts.override_phsp_multiple_use > 0) ? opts.override_phsp_multiple_use : lp.multiple_use;
        dev_phsps.push_back(dp);
    }

    size_t n_voxels = static_cast<size_t>(hc.hdr.nx) * hc.hdr.ny * hc.hdr.nz;
    float* d_batch_edep = nullptr;
    double* d_mean_edep = nullptr;
    double* d_m2_edep = nullptr;
    float* d_dose_gy = nullptr;
    float* d_std_gy = nullptr;
    float* d_max_dose_tmp = nullptr;
    double* d_sum_rel_tmp = nullptr;
    unsigned long long* d_cnt_tmp = nullptr;

    HIP_CHECK(hipMalloc(&d_batch_edep, n_voxels * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_mean_edep, n_voxels * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_m2_edep, n_voxels * sizeof(double)));
    HIP_CHECK(hipMalloc(&d_dose_gy, n_voxels * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_std_gy, n_voxels * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_max_dose_tmp, sizeof(float)));
    HIP_CHECK(hipMalloc(&d_sum_rel_tmp, sizeof(double)));
    HIP_CHECK(hipMalloc(&d_cnt_tmp, sizeof(unsigned long long)));

    HIP_CHECK(hipMemset(d_batch_edep, 0, n_voxels * sizeof(float)));
    HIP_CHECK(hipMemset(d_mean_edep, 0, n_voxels * sizeof(double)));
    HIP_CHECK(hipMemset(d_m2_edep, 0, n_voxels * sizeof(double)));

    DevicePhysics dph{};
    dph.n_mat = hp.hdr.n_materials;
    dph.n_e = hp.hdr.n_energy_bins;
    dph.n_q = hp.hdr.n_q_bins;
    dph.e_min = hp.hdr.e_min_mev;
    dph.e_max = hp.hdr.e_max_mev;
    dph.delta_cut_mev = hp.hdr.delta_cut_mev;
    dph.has_sbq1 = hp.has_sbq1 ? 1u : 0u;
    dph.has_msc1 = hp.has_msc1 ? 1u : 0u;
    dph.log_e_min = std::log(hp.hdr.e_min_mev);
    dph.inv_dlog_e = static_cast<float>(hp.hdr.n_energy_bins - 1) / (std::log(hp.hdr.e_max_mev) - std::log(hp.hdr.e_min_mev));
    dph.log_q_min = std::log(hp.hdr.q_min_inv_cm);
    dph.inv_dlog_q = static_cast<float>(hp.hdr.n_q_bins - 1) / (std::log(hp.hdr.q_max_inv_cm) - std::log(hp.hdr.q_min_inv_cm));
    dph.mu_pe = d_mu_pe;
    dph.mu_comp = d_mu_comp;
    dph.mu_rayl = d_mu_rayl;
    dph.mu_pair = d_mu_pair;
    dph.e_dedx_tot = d_e_dedx_tot;
    dph.e_dedx_rad = d_e_dedx_rad;
    dph.e_dedx_r = d_e_dedx_r;
    dph.e_sigma_ioni = d_e_sigma_ioni;
    dph.e_sigma_brem = d_e_sigma_brem;
    dph.e_range = d_e_range;
    dph.e_inv_lambda1 = d_e_inv_lambda1;
    dph.mat_x0_g_cm2 = d_mat_x0;
    dph.mat_zeff = d_mat_zeff;
    dph.mat_z_cbrt = d_mat_z_cbrt;
    dph.sf_norm = d_sf_norm;
    dph.ff2_norm = d_ff2_norm;

    DeviceCT dct{};
    dct.nx = static_cast<int>(hc.hdr.nx);
    dct.ny = static_cast<int>(hc.hdr.ny);
    dct.nz = static_cast<int>(hc.hdr.nz);
    dct.dx = hc.hdr.dx_cm;
    dct.dy = hc.hdr.dy_cm;
    dct.dz = hc.hdr.dz_cm;
    dct.inv_dx = 1.0f / hc.hdr.dx_cm;
    dct.inv_dy = 1.0f / hc.hdr.dy_cm;
    dct.inv_dz = 1.0f / hc.hdr.dz_cm;
    dct.lx = dct.nx * dct.dx;
    dct.ly = dct.ny * dct.dy;
    dct.lz = dct.nz * dct.dz;
    dct.bnx = bnx;
    dct.bny = bny;
    dct.bnz = bnz;
    dct.bdx = dct.dx * BLOCK_SIZE;
    dct.bdy = dct.dy * BLOCK_SIZE;
    dct.bdz = dct.dz * BLOCK_SIZE;
    dct.inv_bdx = 1.0f / dct.bdx;
    dct.inv_bdy = 1.0f / dct.bdy;
    dct.inv_bdz = 1.0f / dct.bdz;
    dct.inv_dlog_ec = static_cast<float>(N_COARSE_E) / (std::log(hp.hdr.e_max_mev) - std::log(hp.hdr.e_min_mev));
    dct.mat_id = d_mat_id;
    dct.density = d_density;
    dct.block_sigma_max = d_block_sigma_max;
    dct.energy_dep_mev = d_batch_edep;

    double* d_energy_audit = nullptr;
    if (opts.enable_energy_audit) {
        HIP_CHECK(hipMalloc(&d_energy_audit, N_AUDIT_SLOTS * sizeof(double)));
        HIP_CHECK(hipMemset(d_energy_audit, 0, N_AUDIT_SLOTS * sizeof(double)));
    }
    dct.energy_audit = d_energy_audit;

    // Optional GPU beamline RMS envelope & transmission diagnostics (--beamline-diag)
    const bool enable_bdiag = !opts.beamline_diag_csv.empty();
    constexpr int N_DIAG_PLANES = 305;
    double* d_diag_planes = nullptr;
    unsigned long long* d_diag_solids = nullptr;
    unsigned long long* d_diag_cnt = nullptr;
    double* d_diag_enter_e = nullptr;
    float diag_z0_cm = 0.0f;
    float diag_dz_plane = 1.0f;
    int diag_n_solids = has_beamline ? static_cast<int>(hc.beamline.hdr.n_solids) : 0;
    dct.diag = DeviceBeamlineDiag{};
    if (enable_bdiag) {
        diag_z0_cm = 0.0f;
        float e0_ref = 0.0f;
        for (const auto& bs : hc.beams) {
            if (bs.origin_ct_cm[2] < diag_z0_cm) diag_z0_cm = bs.origin_ct_cm[2];
            if (bs.mono_energy_mev > e0_ref) e0_ref = bs.mono_energy_mev;
        }
        float z_end = dct.lz;
        diag_dz_plane = std::max(1e-3f, (z_end - diag_z0_cm) / static_cast<float>(N_DIAG_PLANES - 1));
        HIP_CHECK(hipMalloc(&d_diag_planes, static_cast<size_t>(N_DIAG_PLANES) * 11u * sizeof(double)));
        HIP_CHECK(hipMemset(d_diag_planes, 0, static_cast<size_t>(N_DIAG_PLANES) * 11u * sizeof(double)));
        if (diag_n_solids > 0) {
            HIP_CHECK(hipMalloc(&d_diag_solids, static_cast<size_t>(diag_n_solids) * 2u * sizeof(unsigned long long)));
            HIP_CHECK(hipMemset(d_diag_solids, 0, static_cast<size_t>(diag_n_solids) * 2u * sizeof(unsigned long long)));
        }
        HIP_CHECK(hipMalloc(&d_diag_cnt, 4u * sizeof(unsigned long long)));
        HIP_CHECK(hipMemset(d_diag_cnt, 0, 4u * sizeof(unsigned long long)));
        HIP_CHECK(hipMalloc(&d_diag_enter_e, 3u * sizeof(double)));
        HIP_CHECK(hipMemset(d_diag_enter_e, 0, 3u * sizeof(double)));

        dct.diag.enabled = 1;
        dct.diag.n_planes = N_DIAG_PLANES;
        dct.diag.n_solids = diag_n_solids;
        dct.diag.z0_cm = diag_z0_cm;
        dct.diag.inv_dz_plane = 1.0f / diag_dz_plane;
        dct.diag.core_e_thresh_mev = (e0_ref > 0.0f) ? (0.10f * e0_ref) : 0.0f;
        dct.diag.hi_e_thresh_mev   = (e0_ref > 0.0f) ? (0.50f * e0_ref) : 0.0f;
        dct.diag.plane_data = d_diag_planes;
        dct.diag.solid_entries = d_diag_solids;
        dct.diag.counters = d_diag_cnt;
        dct.diag.enter_e_mev = d_diag_enter_e;
    }

    auto t_setup1 = std::chrono::steady_clock::now();

    const int threads = 256;
    const int blocks = prop.multiProcessorCount * 64;
    const int vox_blocks = static_cast<int>((n_voxels + threads - 1) / threads);
    const int red_blocks = std::min(blocks, vox_blocks);
    const uint32_t seed = (opts.seed_override != 0) ? opts.seed_override : hc.hdr.seed;
    const float voxel_vol_cm3 = hc.hdr.dx_cm * hc.hdr.dy_cm * hc.hdr.dz_cm;

    const bool auto_stop = (opts.target_uncert_pct > 0.0f);
    const uint32_t n_batches_fixed = std::max(2u, opts.n_batches);
    const uint32_t loop_limit = auto_stop ? std::max(n_batches_fixed, opts.max_batches) : n_batches_fixed;

    // Precompute per-beam total & per-batch history counts
    std::vector<uint64_t> beam_tot(hc.beams.size(), 0);
    std::vector<uint64_t> beam_per_batch(hc.beams.size(), 0);
    for (size_t b = 0; b < hc.beams.size(); ++b) {
        uint64_t nh = (opts.override_histories_per_beam > 0) ? opts.override_histories_per_beam : hc.beams[b].histories;
        beam_tot[b] = nh;
        beam_per_batch[b] = std::max<uint64_t>(1ULL, nh / n_batches_fixed);
    }

    hipEvent_t ev_start, ev_stop;
    HIP_CHECK(hipEventCreate(&ev_start));
    HIP_CHECK(hipEventCreate(&ev_stop));

    const bool do_profile = (std::getenv("FLASHMC_PROFILE") != nullptr);
    hipEvent_t ev_p0 = nullptr, ev_p1 = nullptr;
    if (do_profile) {
        HIP_CHECK(hipEventCreate(&ev_p0));
        HIP_CHECK(hipEventCreate(&ev_p1));
    }
    double prof_init_ms = 0.0, prof_air_ms = 0.0, prof_light_ms = 0.0, prof_heavy_ms = 0.0;
    double prof_gamma_ms = 0.0, prof_cte_ms = 0.0, prof_ctg_ms = 0.0;
    uint64_t prof_n_air = 0, prof_n_light = 0, prof_n_heavy = 0, prof_n_gamma = 0, prof_n_cte = 0, prof_n_ctg = 0;

    auto prof_begin = [&]() {
        if (do_profile) HIP_CHECK(hipEventRecord(ev_p0));
    };
    auto prof_end = [&](double& acc_ms) {
        if (do_profile) {
            HIP_CHECK(hipEventRecord(ev_p1));
            HIP_CHECK(hipEventSynchronize(ev_p1));
            float ms = 0.0f;
            HIP_CHECK(hipEventElapsedTime(&ms, ev_p0, ev_p1));
            acc_ms += static_cast<double>(ms);
        }
    };

#ifdef DALAFLASH_USE_HIPRT
    auto make_wf_q = [&](int e_out_buf, int g_out_buf) -> WfQueues {
        WfQueues q{};
        q.air_e_out = d_wf_air_e[e_out_buf];
        q.light_e_out = d_wf_light_e[e_out_buf];
        q.light_e_sid_out = d_wf_light_sid[e_out_buf];
        q.heavy_e_out = d_wf_heavy_e[e_out_buf];
        q.heavy_e_sid_out = d_wf_heavy_sid[e_out_buf];
        q.gamma_out = d_wf_gamma[g_out_buf];
        q.gamma_sid_out = d_wf_gamma_sid[g_out_buf];
        q.ct_e = d_wf_ct_e;
        q.ct_g = d_wf_ct_g;
        q.cnt = d_wf_cnt;
        q.q_cap = WF_Q_CAP;
        q.ct_cap = WF_CT_CAP;
        q.energy_audit = d_energy_audit;
        return q;
    };

    uint64_t wf_flush_seq = 0;
    uint64_t prof_r_air = 0, prof_r_light = 0, prof_r_heavy = 0, prof_r_gamma = 0;
    auto flush_ct_queues = [&](uint64_t tag_base) {
        uint32_t h_ct[2] = {0, 0};
        HIP_CHECK(hipMemcpy(h_ct, d_wf_cnt + WF_Q_CT_E, 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (beamline_em_shower) {
            for (int gen = 0; gen < 64 && (h_ct[0] > 0 || h_ct[1] > 0); ++gen) {
                if (h_ct[0] > WF_CT_CAP || h_ct[1] > WF_CT_CAP) {
                    std::fprintf(stderr, "ERROR: Wavefront CT shower queue overflow (ct_e=%u, ct_g=%u, cap=%u)\n",
                                 h_ct[0], h_ct[1], WF_CT_CAP);
                    std::exit(1);
                }
                if (h_ct[0] > 0) {
                    uint32_t z0 = 0;
                    HIP_CHECK(hipMemcpy(d_wf_cnt + WF_Q_CT_E, &z0, sizeof(uint32_t), hipMemcpyHostToDevice));
                    prof_n_cte += h_ct[0];
                    uint32_t nblk = (h_ct[0] + threads - 1) / threads;
                    prof_begin();
                    hipLaunchKernelGGL(
                        wf_ct_shower_electron_kernel,
                        dim3(nblk), dim3(threads), 0, 0,
                        dct, dph, d_wf_ct_e, h_ct[0],
                        tag_base ^ (++wf_flush_seq * 0x9E3779B97F4A7C15ULL),
                        opts.e_cut_mev, d_wf_ct_g, d_wf_cnt + WF_Q_CT_G, WF_CT_CAP);
                    prof_end(prof_cte_ms);
                    HIP_CHECK(hipMemcpy(h_ct, d_wf_cnt + WF_Q_CT_E, 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));
                }
                if (h_ct[1] > WF_CT_CAP) {
                    std::fprintf(stderr, "ERROR: Wavefront CT shower gamma overflow (%u > %u)\n",
                                 h_ct[1], WF_CT_CAP);
                    std::exit(1);
                }
                if (h_ct[1] > 0) {
                    uint32_t z1 = 0;
                    HIP_CHECK(hipMemcpy(d_wf_cnt + WF_Q_CT_G, &z1, sizeof(uint32_t), hipMemcpyHostToDevice));
                    prof_n_ctg += h_ct[1];
                    uint32_t nblk = (h_ct[1] + threads - 1) / threads;
                    prof_begin();
                    hipLaunchKernelGGL(
                        wf_ct_shower_photon_kernel,
                        dim3(nblk), dim3(threads), 0, 0,
                        dct, dph, d_wf_ct_g, h_ct[1],
                        tag_base ^ (++wf_flush_seq * 0xBF58476D1CE4E5B9ULL),
                        opts.enable_electron_transport ? 1 : 0, opts.e_cut_mev,
                        d_wf_ct_e, d_wf_cnt + WF_Q_CT_E, WF_CT_CAP);
                    prof_end(prof_ctg_ms);
                    HIP_CHECK(hipMemcpy(h_ct, d_wf_cnt + WF_Q_CT_E, 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));
                }
            }
            uint32_t zeros2[2] = {0, 0};
            HIP_CHECK(hipMemcpy(d_wf_cnt + WF_Q_CT_E, zeros2, 2 * sizeof(uint32_t), hipMemcpyHostToDevice));
            return;
        }
        if (h_ct[0] > WF_CT_CAP || h_ct[1] > WF_CT_CAP) {
            std::fprintf(stderr, "ERROR: Wavefront CT queue overflow (ct_e=%u, ct_g=%u, cap=%u)\n",
                         h_ct[0], h_ct[1], WF_CT_CAP);
            std::exit(1);
        }
        if (h_ct[0] > 0) {
            prof_n_cte += h_ct[0];
            uint32_t nblk = (h_ct[0] + threads - 1) / threads;
            prof_begin();
            hipLaunchKernelGGL(
                wf_ct_electron_kernel,
                dim3(nblk), dim3(threads), 0, 0,
                dct, dph, d_wf_ct_e, h_ct[0],
                tag_base ^ (++wf_flush_seq * 0x9E3779B97F4A7C15ULL),
                opts.e_cut_mev, d_wf_ct_g, d_wf_cnt + WF_Q_CT_G, WF_CT_CAP);
            prof_end(prof_cte_ms);
            // Refresh ct_g count because CT electrons may emit CT bremsstrahlung/annihilation photons
            HIP_CHECK(hipMemcpy(&h_ct[1], d_wf_cnt + WF_Q_CT_G, sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (h_ct[1] > WF_CT_CAP) {
                std::fprintf(stderr, "ERROR: Wavefront CT gamma queue overflow after CT brem (%u > %u)\n",
                             h_ct[1], WF_CT_CAP);
                std::exit(1);
            }
        }
        if (h_ct[1] > 0) {
            prof_n_ctg += h_ct[1];
            uint32_t nblk = (h_ct[1] + threads - 1) / threads;
            prof_begin();
            hipLaunchKernelGGL(
                wf_ct_photon_kernel,
                dim3(nblk), dim3(threads), 0, 0,
                dct, dph, d_wf_ct_g, h_ct[1],
                tag_base ^ (++wf_flush_seq * 0xBF58476D1CE4E5B9ULL),
                opts.enable_electron_transport ? 1 : 0, opts.e_cut_mev);
            prof_end(prof_ctg_ms);
        }
        uint32_t zeros2[2] = {0, 0};
        HIP_CHECK(hipMemcpy(d_wf_cnt + WF_Q_CT_E, zeros2, 2 * sizeof(uint32_t), hipMemcpyHostToDevice));
    };

    // Continuous Streaming Wavefront Driver:
    //   - Keeps active electron queues continuously saturated by topping up primaries whenever
    //     active count drops below WF_REFILL_THRESH (zero half-empty tail drains between chunks!)
    //   - Accumulates bremsstrahlung photons across rounds and launches beamline photon waves
    //     in large saturated batches (>= WF_GAMMA_BATCH) instead of tiny per-round fragments.
    constexpr uint32_t WF_REFILL_THRESH = 524288u;
    constexpr uint32_t WF_GAMMA_BATCH   = 262144u;

    auto run_streaming_wavefront = [&](uint64_t total_prim, uint64_t base_tag, auto&& emit_chunk_fn) {
        uint32_t zeros4[4] = {0, 0, 0, 0};
        HIP_CHECK(hipMemcpy(d_wf_cnt, zeros4, 4 * sizeof(uint32_t), hipMemcpyHostToDevice));
        uint32_t h_cnt[WF_N_QUEUES] = {0, 0, 0, 0, 0, 0};
        HIP_CHECK(hipMemcpy(h_cnt + WF_Q_CT_E, d_wf_cnt + WF_Q_CT_E, 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));

        int e_in = 0; // Active air_e, light_e, heavy_e live in buffer e_in
        int g_in = 0; // Active gamma lives in buffer g_in
        uint64_t prim_off = 0;

        for (uint32_t round = 0; round < 100000; ++round) {
            // 1. Continuously refill primaries directly into active buffers while below threshold
            while (prim_off < total_prim &&
                   (h_cnt[WF_Q_AIR_E] + h_cnt[WF_Q_LIGHT_E] + h_cnt[WF_Q_HEAVY_E]) < WF_REFILL_THRESH &&
                   h_cnt[WF_Q_GAMMA] < (WF_Q_CAP / 2)) {
                uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(WF_CHUNK, total_prim - prim_off));
                WfQueues q_init = make_wf_q(e_in, g_in);
                prof_begin();
                emit_chunk_fn(prim_off, count, q_init);
                prof_end(prof_init_ms);
                prim_off += count;
                HIP_CHECK(hipMemcpy(h_cnt, d_wf_cnt, WF_N_QUEUES * sizeof(uint32_t), hipMemcpyDeviceToHost));
                if (h_cnt[WF_Q_AIR_E] > WF_Q_CAP || h_cnt[WF_Q_LIGHT_E] > WF_Q_CAP ||
                    h_cnt[WF_Q_HEAVY_E] > WF_Q_CAP || h_cnt[WF_Q_GAMMA] > WF_Q_CAP) {
                    std::fprintf(stderr, "ERROR: Wavefront init queue overflow (air=%u, light=%u, heavy=%u, gamma=%u, cap=%u)\n",
                                 h_cnt[WF_Q_AIR_E], h_cnt[WF_Q_LIGHT_E], h_cnt[WF_Q_HEAVY_E], h_cnt[WF_Q_GAMMA], WF_Q_CAP);
                    std::exit(1);
                }
            }

            uint32_t n_air   = h_cnt[WF_Q_AIR_E];
            uint32_t n_light = h_cnt[WF_Q_LIGHT_E];
            uint32_t n_heavy = h_cnt[WF_Q_HEAVY_E];
            uint32_t n_gam   = h_cnt[WF_Q_GAMMA];
            if (n_air == 0 && n_light == 0 && n_heavy == 0 && n_gam == 0 && prim_off >= total_prim) break;

            if (h_cnt[WF_Q_CT_E] >= WF_CT_CAP / 2 || h_cnt[WF_Q_CT_G] >= WF_CT_CAP / 2) {
                flush_ct_queues(base_tag ^ (static_cast<uint64_t>(round) << 40));
                h_cnt[WF_Q_CT_E] = 0;
                h_cnt[WF_Q_CT_G] = 0;
            }

            uint64_t rtag = base_tag ^ (static_cast<uint64_t>(round + 1u) * 0x94D049BB133111EBULL);

            // 2. Step uniform electron queues (air, light solid, heavy metal -> e_out; new brem appends to gamma[g_in])
            if (n_air > 0 || n_light > 0 || n_heavy > 0) {
                uint32_t zeros3[3] = {0, 0, 0};
                HIP_CHECK(hipMemcpy(d_wf_cnt, zeros3, 3 * sizeof(uint32_t), hipMemcpyHostToDevice));
                int e_out = 1 - e_in;
                WfQueues q_e = make_wf_q(e_out, g_in);

                if (n_air > 0) {
                    prof_n_air += n_air;
                    ++prof_r_air;
                    uint32_t nblk = (n_air + threads - 1) / threads;
                    prof_begin();
                    if (has_magnets) {
                        hipLaunchKernelGGL(
                            wf_step_air_electron_kernel<true>,
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, dph, dmag, d_wf_air_e[e_in], n_air, rtag ^ 0x1111ULL, opts.e_cut_mev, q_e);
                    } else {
                        hipLaunchKernelGGL(
                            wf_step_air_electron_kernel<false>,
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, dph, dmag, d_wf_air_e[e_in], n_air, rtag ^ 0x1111ULL, opts.e_cut_mev, q_e);
                    }
                    prof_end(prof_air_ms);
                }
                if (n_light > 0) {
                    prof_n_light += n_light;
                    ++prof_r_light;
                    uint32_t nblk = (n_light + threads - 1) / threads;
                    prof_begin();
                    if (has_magnets) {
                        hipLaunchKernelGGL(
                            HIP_KERNEL_NAME(wf_step_solid_electron_kernel<false, true>),
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, dph, dmag, d_wf_light_e[e_in], d_wf_light_sid[e_in], n_light, rtag ^ 0x2222ULL,
                            opts.e_cut_mev, q_e);
                    } else {
                        hipLaunchKernelGGL(
                            HIP_KERNEL_NAME(wf_step_solid_electron_kernel<false, false>),
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, dph, dmag, d_wf_light_e[e_in], d_wf_light_sid[e_in], n_light, rtag ^ 0x2222ULL,
                            opts.e_cut_mev, q_e);
                    }
                    prof_end(prof_light_ms);
                }
                if (n_heavy > 0) {
                    prof_n_heavy += n_heavy;
                    ++prof_r_heavy;
                    uint32_t nblk = (n_heavy + threads - 1) / threads;
                    prof_begin();
                    if (has_magnets) {
                        hipLaunchKernelGGL(
                            HIP_KERNEL_NAME(wf_step_solid_electron_kernel<true, true>),
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, dph, dmag, d_wf_heavy_e[e_in], d_wf_heavy_sid[e_in], n_heavy, rtag ^ 0x2223ULL,
                            opts.e_cut_mev, q_e);
                    } else {
                        hipLaunchKernelGGL(
                            HIP_KERNEL_NAME(wf_step_solid_electron_kernel<true, false>),
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, dph, dmag, d_wf_heavy_e[e_in], d_wf_heavy_sid[e_in], n_heavy, rtag ^ 0x2223ULL,
                            opts.e_cut_mev, q_e);
                    }
                    prof_end(prof_heavy_ms);
                }
                e_in = e_out;
                HIP_CHECK(hipMemcpy(h_cnt, d_wf_cnt, WF_N_QUEUES * sizeof(uint32_t), hipMemcpyDeviceToHost));
                if (h_cnt[WF_Q_AIR_E] > WF_Q_CAP || h_cnt[WF_Q_LIGHT_E] > WF_Q_CAP ||
                    h_cnt[WF_Q_HEAVY_E] > WF_Q_CAP || h_cnt[WF_Q_GAMMA] > WF_Q_CAP) {
                    std::fprintf(stderr, "ERROR: Wavefront electron queue overflow (air=%u, light=%u, heavy=%u, gamma=%u, cap=%u)\n",
                                 h_cnt[WF_Q_AIR_E], h_cnt[WF_Q_LIGHT_E], h_cnt[WF_Q_HEAVY_E], h_cnt[WF_Q_GAMMA], WF_Q_CAP);
                    std::exit(1);
                }
            }

            // 3. Step beamline photon queue in saturated batches (or when electrons have drained)
            n_gam = h_cnt[WF_Q_GAMMA];
            bool electrons_idle = (h_cnt[WF_Q_AIR_E] == 0 && h_cnt[WF_Q_LIGHT_E] == 0 &&
                                   h_cnt[WF_Q_HEAVY_E] == 0 && prim_off >= total_prim);
            if (n_gam >= WF_GAMMA_BATCH || (electrons_idle && n_gam > 0)) {
                uint32_t zero1 = 0;
                HIP_CHECK(hipMemcpy(d_wf_cnt + WF_Q_GAMMA, &zero1, sizeof(uint32_t), hipMemcpyHostToDevice));
                int g_out = 1 - g_in;
                // Secondary PE/Compton/Pair electrons append directly into current live electron buffer e_in!
                WfQueues q_g = make_wf_q(e_in, g_out);
                prof_n_gamma += n_gam;
                ++prof_r_gamma;
                uint32_t nblk = (n_gam + threads - 1) / threads;
                prof_begin();
                hipLaunchKernelGGL(
                    wf_step_beamline_gamma_kernel,
                    dim3(nblk), dim3(threads), 0, 0,
                    dct, dbl, dph, d_wf_gamma[g_in], d_wf_gamma_sid[g_in], n_gam, rtag ^ 0x3333ULL,
                    opts.enable_electron_transport ? 1 : 0, opts.e_cut_mev, q_g);
                prof_end(prof_gamma_ms);
                g_in = g_out;
                HIP_CHECK(hipMemcpy(h_cnt, d_wf_cnt, WF_N_QUEUES * sizeof(uint32_t), hipMemcpyDeviceToHost));
                if (h_cnt[WF_Q_AIR_E] > WF_Q_CAP || h_cnt[WF_Q_LIGHT_E] > WF_Q_CAP ||
                    h_cnt[WF_Q_HEAVY_E] > WF_Q_CAP || h_cnt[WF_Q_GAMMA] > WF_Q_CAP) {
                    std::fprintf(stderr, "ERROR: Wavefront gamma queue overflow (air=%u, light=%u, heavy=%u, gamma=%u, cap=%u)\n",
                                 h_cnt[WF_Q_AIR_E], h_cnt[WF_Q_LIGHT_E], h_cnt[WF_Q_HEAVY_E], h_cnt[WF_Q_GAMMA], WF_Q_CAP);
                    std::exit(1);
                }
            }
            if (round == 99999u) {
                std::fprintf(stderr, "WARNING: Wavefront hit 100000 rounds! Remaining: air=%u light=%u heavy=%u gamma=%u\n",
                             h_cnt[WF_Q_AIR_E], h_cnt[WF_Q_LIGHT_E], h_cnt[WF_Q_HEAVY_E], h_cnt[WF_Q_GAMMA]);
            }
        }
    };
#endif // DALAFLASH_USE_HIPRT

    auto drain_sh_ct_shower = [&](uint64_t tag_base, uint64_t& sh_seq) {
        uint32_t h_sh[2] = {0, 0};
        HIP_CHECK(hipMemcpy(h_sh, d_sh_cnt, 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));
        for (int gen = 0; gen < 64 && (h_sh[0] > 0 || h_sh[1] > 0); ++gen) {
            if (h_sh[0] > SH_CAP || h_sh[1] > SH_CAP) {
                std::fprintf(stderr, "ERROR: CT EM shower queue overflow (e=%u, g=%u, cap=%u)\n",
                             h_sh[0], h_sh[1], SH_CAP);
                std::exit(1);
            }
            if (h_sh[0] > 0) {
                uint32_t z0 = 0;
                HIP_CHECK(hipMemcpy(d_sh_cnt, &z0, sizeof(uint32_t), hipMemcpyHostToDevice));
                uint32_t nb = (h_sh[0] + threads - 1) / threads;
                hipLaunchKernelGGL(
                    wf_ct_shower_electron_kernel,
                    dim3(nb), dim3(threads), 0, 0,
                    dct, dph, d_sh_e, h_sh[0], tag_base ^ (++sh_seq * 0x9E3779B97F4A7C15ULL),
                    opts.e_cut_mev, d_sh_g, d_sh_cnt + 1, SH_CAP);
                HIP_CHECK(hipMemcpy(h_sh, d_sh_cnt, 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));
            }
            if (h_sh[1] > SH_CAP) {
                std::fprintf(stderr, "ERROR: CT EM shower gamma overflow (%u > %u)\n", h_sh[1], SH_CAP);
                std::exit(1);
            }
            if (h_sh[1] > 0) {
                uint32_t z1 = 0;
                HIP_CHECK(hipMemcpy(d_sh_cnt + 1, &z1, sizeof(uint32_t), hipMemcpyHostToDevice));
                uint32_t nb = (h_sh[1] + threads - 1) / threads;
                hipLaunchKernelGGL(
                    wf_ct_shower_photon_kernel,
                    dim3(nb), dim3(threads), 0, 0,
                    dct, dph, d_sh_g, h_sh[1], tag_base ^ (++sh_seq * 0xBF58476D1CE4E5B9ULL),
                    opts.enable_electron_transport ? 1 : 0, opts.e_cut_mev,
                    d_sh_e, d_sh_cnt, SH_CAP);
                HIP_CHECK(hipMemcpy(h_sh, d_sh_cnt, 2 * sizeof(uint32_t), hipMemcpyDeviceToHost));
            }
        }
        if (h_sh[0] > 0 || h_sh[1] > 0) {
            std::fprintf(stderr, "ERROR: CT EM shower did not drain in 64 generations (e=%u, g=%u)\n",
                         h_sh[0], h_sh[1]);
            std::exit(1);
        }
    };

    HIP_CHECK(hipEventRecord(ev_start));

    uint64_t total_histories = 0;
    uint32_t batches_done = 0;

    for (uint32_t bi = 0; bi < loop_limit; ++bi) {
        // 1. Analytic TOPAS Beam sources for this batch
        for (int b = 0; b < static_cast<int>(hc.beams.size()); ++b) {
            uint64_t nh_batch = 0;
            uint64_t off_base = 0;
            if (auto_stop) {
                nh_batch = beam_per_batch[b];
                off_base = static_cast<uint64_t>(bi) * nh_batch;
            } else {
                uint64_t q = beam_tot[b] / n_batches_fixed;
                uint64_t r = beam_tot[b] % n_batches_fixed;
                nh_batch = q + ((bi < r) ? 1ULL : 0ULL);
                off_base = static_cast<uint64_t>(bi) * q + std::min<uint64_t>(bi, r);
            }
            if (nh_batch == 0) continue;
            total_histories += nh_batch;

            bool is_ion  = (hc.beams[b].particle_type >= PARTICLE_PROTON);
            bool is_elec = (hc.beams[b].particle_type == PARTICLE_ELECTRON || hc.beams[b].particle_type == PARTICLE_POSITRON);
            if (is_ion) {
                if (!hp.has_ion_physics) {
                    std::fprintf(stderr, "ERROR: Case requests ion particle_type=%u, but physics_tables.bin lacks v3 ion physics!\n",
                                 hc.beams[b].particle_type);
                    std::exit(1);
                }
                const uint64_t chunk_lim = 50000000ULL;
                for (uint64_t off = 0; off < nh_batch; off += chunk_lim) {
                    uint64_t count = std::min(chunk_lim, nh_batch - off);
                    int use_blocks = static_cast<int>(std::min<uint64_t>(blocks, (count + threads - 1) / threads));
                    hipLaunchKernelGGL(
                        transport_ion_kernel,
                        dim3(use_blocks), dim3(threads), 0, 0,
                        dct, diph, dmag, d_beams, b, off_base + off, count, seed);
                }
            } else if (has_beamline) {
#ifdef DALAFLASH_USE_HIPRT
                uint64_t btag = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL)
                              ^ (static_cast<uint64_t>(b) << 48) ^ (off_base + 1337ULL);
                run_streaming_wavefront(nh_batch, btag, [&](uint64_t off, uint32_t count, const WfQueues& q_init) {
                    uint32_t nblk = (count + threads - 1) / threads;
                    if (is_elec) {
                        hipLaunchKernelGGL(
                            wf_init_beam_kernel<true>,
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, d_beams, b, off_base + off, count, seed, q_init);
                    } else {
                        hipLaunchKernelGGL(
                            wf_init_beam_kernel<false>,
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, d_beams, b, off_base + off, count, seed, q_init);
                    }
                });
#endif
            } else if (needs_em_shower(hc.beams[b])) {
                // Full multi-generation CT electromagnetic shower + RK4 magnetic optics (VHEE / MV photons)
                uint64_t sh_seq = 0;
                uint64_t btag = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL)
                              ^ (static_cast<uint64_t>(b) << 48) ^ (off_base + 7331ULL);
                for (uint64_t off = 0; off < nh_batch; off += SH_CHUNK) {
                    uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(SH_CHUNK, nh_batch - off));
                    uint32_t z2[2] = {0, 0};
                    HIP_CHECK(hipMemcpy(d_sh_cnt, z2, 2 * sizeof(uint32_t), hipMemcpyHostToDevice));
                    uint32_t nblk_init = (count + threads - 1) / threads;
                    if (is_elec) {
                        hipLaunchKernelGGL(
                            wf_init_em_ct_kernel<true>,
                            dim3(nblk_init), dim3(threads), 0, 0,
                            dct, dph, dmag, d_beams, b, off_base + off, count, seed, opts.e_cut_mev,
                            d_sh_e, d_sh_cnt, SH_CAP, d_sh_g, d_sh_cnt + 1, SH_CAP);
                    } else {
                        hipLaunchKernelGGL(
                            wf_init_em_ct_kernel<false>,
                            dim3(nblk_init), dim3(threads), 0, 0,
                            dct, dph, dmag, d_beams, b, off_base + off, count, seed, opts.e_cut_mev,
                            d_sh_e, d_sh_cnt, SH_CAP, d_sh_g, d_sh_cnt + 1, SH_CAP);
                    }
                    drain_sh_ct_shower(btag, sh_seq);
                }
            } else {
                const uint64_t chunk_lim = 50000000ULL;
                for (uint64_t off = 0; off < nh_batch; off += chunk_lim) {
                    uint64_t count = std::min(chunk_lim, nh_batch - off);
                    int use_blocks = static_cast<int>(std::min<uint64_t>(blocks, (count + threads - 1) / threads));
                    if (is_elec) {
                        hipLaunchKernelGGL(
                            transport_kernel<true>,
                            dim3(use_blocks), dim3(threads), 0, 0,
                            dct, dph, d_beams, b, off_base + off, count, seed,
                            opts.enable_electron_transport ? 1 : 0, opts.e_cut_mev);
                    } else {
                        hipLaunchKernelGGL(
                            transport_kernel<false>,
                            dim3(use_blocks), dim3(threads), 0, 0,
                            dct, dph, d_beams, b, off_base + off, count, seed,
                            opts.enable_electron_transport ? 1 : 0, opts.e_cut_mev);
                    }
                }
            }
        }

        // 2. TOPAS / IAEA Phase-Space sources for this batch
        for (uint32_t s = 0; s < static_cast<uint32_t>(dev_phsps.size()); ++s) {
            const auto& dp = dev_phsps[s];
            uint64_t d_stride = auto_stop ? 1ULL : static_cast<uint64_t>(n_batches_fixed);
            uint64_t b_rem = auto_stop ? 0ULL : static_cast<uint64_t>(bi);
            uint64_t reuse_off = auto_stop ? static_cast<uint64_t>(bi) * dp.multiple_use : 0ULL;
            uint64_t reuse_cnt = auto_stop ? 1ULL : static_cast<uint64_t>(dp.multiple_use);

            if (dp.n_photons > b_rem) {
                uint64_t n_own = (dp.n_photons - 1ULL - b_rem) / d_stride + 1ULL;
                uint64_t work = n_own * reuse_cnt;
                total_histories += work;
                if (has_beamline) {
#ifdef DALAFLASH_USE_HIPRT
                    uint64_t ptag = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL)
                                  ^ (static_cast<uint64_t>(s + 100u) << 40)
                                  ^ ((reuse_off + bi + 1ULL) * 0xBF58476D1CE4E5B9ULL);
                    run_streaming_wavefront(work, ptag, [&](uint64_t off, uint32_t count, const WfQueues& q_init) {
                        uint32_t nblk = (count + threads - 1) / threads;
                        hipLaunchKernelGGL(
                            wf_init_phsp_kernel<false>,
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, dp.d_photons, n_own, d_stride, b_rem, off, count, q_init);
                    });
#endif
                } else if (phsp_em_shower) {
                    uint64_t sh_seq = 0;
                    uint64_t ptag = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL)
                                  ^ (static_cast<uint64_t>(s + 100u) << 40)
                                  ^ ((reuse_off + bi + 1ULL) * 0xBF58476D1CE4E5B9ULL);
                    for (uint64_t off = 0; off < work; off += SH_CHUNK) {
                        uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(SH_CHUNK, work - off));
                        uint32_t z2[2] = {0, 0};
                        HIP_CHECK(hipMemcpy(d_sh_cnt, z2, 2 * sizeof(uint32_t), hipMemcpyHostToDevice));
                        uint32_t nblk_init = (count + threads - 1) / threads;
                        hipLaunchKernelGGL(
                            wf_init_phsp_ct_kernel<false>,
                            dim3(nblk_init), dim3(threads), 0, 0,
                            dct, dp.d_photons, n_own, d_stride, b_rem, off, count,
                            d_sh_e, d_sh_cnt, SH_CAP, d_sh_g, d_sh_cnt + 1, SH_CAP);
                        drain_sh_ct_shower(ptag ^ (off << 16), sh_seq);
                    }
                } else {
                    int use_blocks = static_cast<int>(std::min<uint64_t>(blocks, (work + threads - 1) / threads));
                    hipLaunchKernelGGL(
                        transport_phsp_kernel<false>,
                        dim3(use_blocks), dim3(threads), 0, 0,
                        dct, dph, dp.d_photons, n_own, d_stride, b_rem, reuse_off, reuse_cnt,
                        s, seed, opts.enable_electron_transport ? 1 : 0, opts.e_cut_mev);
                }
            }
            if (dp.n_electrons > b_rem) {
                uint64_t n_own = (dp.n_electrons - 1ULL - b_rem) / d_stride + 1ULL;
                uint64_t work = n_own * reuse_cnt;
                total_histories += work;
                if (has_beamline) {
#ifdef DALAFLASH_USE_HIPRT
                    uint64_t ptag = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL)
                                  ^ (static_cast<uint64_t>(s + 200u) << 40)
                                  ^ ((reuse_off + bi + 1ULL) * 0x94D049BB133111EBULL);
                    run_streaming_wavefront(work, ptag, [&](uint64_t off, uint32_t count, const WfQueues& q_init) {
                        uint32_t nblk = (count + threads - 1) / threads;
                        hipLaunchKernelGGL(
                            wf_init_phsp_kernel<true>,
                            dim3(nblk), dim3(threads), 0, 0,
                            dct, dbl, dp.d_electrons, n_own, d_stride, b_rem, off, count, q_init);
                    });
#endif
                } else if (phsp_em_shower) {
                    uint64_t sh_seq = 0;
                    uint64_t ptag = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL)
                                  ^ (static_cast<uint64_t>(s + 200u) << 40)
                                  ^ ((reuse_off + bi + 1ULL) * 0x94D049BB133111EBULL);
                    for (uint64_t off = 0; off < work; off += SH_CHUNK) {
                        uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(SH_CHUNK, work - off));
                        uint32_t z2[2] = {0, 0};
                        HIP_CHECK(hipMemcpy(d_sh_cnt, z2, 2 * sizeof(uint32_t), hipMemcpyHostToDevice));
                        uint32_t nblk_init = (count + threads - 1) / threads;
                        hipLaunchKernelGGL(
                            wf_init_phsp_ct_kernel<true>,
                            dim3(nblk_init), dim3(threads), 0, 0,
                            dct, dp.d_electrons, n_own, d_stride, b_rem, off, count,
                            d_sh_e, d_sh_cnt, SH_CAP, d_sh_g, d_sh_cnt + 1, SH_CAP);
                        drain_sh_ct_shower(ptag ^ (off << 16), sh_seq);
                    }
                } else {
                    int use_blocks = static_cast<int>(std::min<uint64_t>(blocks, (work + threads - 1) / threads));
                    hipLaunchKernelGGL(
                        transport_phsp_kernel<true>,
                        dim3(use_blocks), dim3(threads), 0, 0,
                        dct, dph, dp.d_electrons, n_own, d_stride, b_rem, reuse_off, reuse_cnt,
                        s, seed, opts.enable_electron_transport ? 1 : 0, opts.e_cut_mev);
                }
            }
        }

        // Flush remaining CT-bound particles from this batch before Welford accumulation
#ifdef DALAFLASH_USE_HIPRT
        if (has_beamline) {
            flush_ct_queues((static_cast<uint64_t>(seed) << 32) ^ (bi + 1ULL));
        }
#endif

        batches_done = bi + 1;
        hipLaunchKernelGGL(
            welford_accumulate_batch_kernel,
            dim3(vox_blocks), dim3(threads), 0, 0,
            d_batch_edep, d_mean_edep, d_m2_edep, n_voxels, static_cast<int>(batches_done));

        // Check live high-dose uncertainty when auto-stopping is requested (once >= 4 batches)
        if (auto_stop && batches_done >= 4) {
            HIP_CHECK(hipMemset(d_max_dose_tmp, 0, sizeof(float)));
            hipLaunchKernelGGL(
                reduce_max_tissue_dose_kernel,
                dim3(red_blocks), dim3(threads), 0, 0,
                d_mean_edep, d_density, d_max_dose_tmp, n_voxels, static_cast<int>(batches_done), voxel_vol_cm3);
            float h_max_dose = 0.0f;
            HIP_CHECK(hipMemcpy(&h_max_dose, d_max_dose_tmp, sizeof(float), hipMemcpyDeviceToHost));
            if (h_max_dose > 0.0f) {
                HIP_CHECK(hipMemset(d_sum_rel_tmp, 0, sizeof(double)));
                HIP_CHECK(hipMemset(d_cnt_tmp, 0, sizeof(unsigned long long)));
                hipLaunchKernelGGL(
                    reduce_high_dose_uncert_kernel,
                    dim3(red_blocks), dim3(threads), 0, 0,
                    d_mean_edep, d_m2_edep, d_density, d_sum_rel_tmp, d_cnt_tmp,
                    n_voxels, static_cast<int>(batches_done), voxel_vol_cm3, 0.42f * h_max_dose);
                double h_sum_rel = 0.0;
                unsigned long long h_cnt = 0;
                HIP_CHECK(hipMemcpy(&h_sum_rel, d_sum_rel_tmp, sizeof(double), hipMemcpyDeviceToHost));
                HIP_CHECK(hipMemcpy(&h_cnt, d_cnt_tmp, sizeof(unsigned long long), hipMemcpyDeviceToHost));
                if (h_cnt > 0) {
                    float mean_u_pct = static_cast<float>(100.0 * h_sum_rel / static_cast<double>(h_cnt));
                    if (mean_u_pct <= opts.target_uncert_pct) {
                        std::printf("Auto-stop reached at batch %u (%llu histories): mean >50%% dose uncertainty = %.3f%% <= %.3f%%\n",
                                    batches_done, static_cast<unsigned long long>(total_histories),
                                    mean_u_pct, opts.target_uncert_pct);
                        break;
                    }
                }
            }
        }
    }

    hipLaunchKernelGGL(
        finalize_dose_and_std_kernel,
        dim3(vox_blocks), dim3(threads), 0, 0,
        d_mean_edep, d_m2_edep, d_density, d_dose_gy, d_std_gy,
        n_voxels, static_cast<int>(batches_done), voxel_vol_cm3);

    HIP_CHECK(hipEventRecord(ev_stop));
    HIP_CHECK(hipEventSynchronize(ev_stop));

    float gpu_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&gpu_ms, ev_start, ev_stop));

    RunResult res;
    res.dose_gy.resize(n_voxels);
    res.std_gy.resize(n_voxels);
    HIP_CHECK(hipMemcpy(res.dose_gy.data(), d_dose_gy, n_voxels * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(res.std_gy.data(), d_std_gy, n_voxels * sizeof(float), hipMemcpyDeviceToHost));
    res.total_histories = total_histories;
    res.batches_completed = batches_done;
    res.elapsed_gpu_sec = static_cast<double>(gpu_ms) * 1e-3;
    res.elapsed_setup_sec = std::chrono::duration<double>(t_setup1 - t_setup0).count();

    if (opts.enable_energy_audit && d_energy_audit != nullptr) {
        double h_audit[N_AUDIT_SLOTS] = {};
        HIP_CHECK(hipMemcpy(h_audit, d_energy_audit, N_AUDIT_SLOTS * sizeof(double), hipMemcpyDeviceToHost));
        res.energy_audit.enabled = true;
        res.energy_audit.e_init_mev       = h_audit[AUDIT_INIT];
        res.energy_audit.e_dep_ct_mev     = h_audit[AUDIT_DEP_CT];
        res.energy_audit.e_dep_out_mev    = h_audit[AUDIT_DEP_OUT];
        res.energy_audit.e_esc_mev        = h_audit[AUDIT_ESC];
        res.energy_audit.e_mass_net_mev   = h_audit[AUDIT_MASS_NET];
        res.energy_audit.e_nuc_gamma_mev  = h_audit[AUDIT_NUC_GAMMA];
        res.energy_audit.e_nuc_q_neut_mev = h_audit[AUDIT_NUC_Q_NEUT];
        res.energy_audit.e_dropped_mev    = h_audit[AUDIT_DROPPED];

        double grid_j = 0.0;
        const double vol_cm3_d = static_cast<double>(hc.hdr.dx_cm) * static_cast<double>(hc.hdr.dy_cm) * static_cast<double>(hc.hdr.dz_cm);
        for (size_t i = 0; i < n_voxels; ++i) {
            double mass_kg = static_cast<double>(hc.density[i]) * vol_cm3_d * 1e-3;
            grid_j += static_cast<double>(res.dose_gy[i]) * mass_kg;
        }
        res.energy_audit.e_dep_ct_grid_mev = grid_j / static_cast<double>(MEV_TO_JOULE);
    }

    if (enable_bdiag) {
        std::vector<double> h_planes(static_cast<size_t>(N_DIAG_PLANES) * 11u, 0.0);
        HIP_CHECK(hipMemcpy(h_planes.data(), d_diag_planes, h_planes.size() * sizeof(double), hipMemcpyDeviceToHost));
        unsigned long long h_cnt[4] = {0, 0, 0, 0};
        HIP_CHECK(hipMemcpy(h_cnt, d_diag_cnt, sizeof(h_cnt), hipMemcpyDeviceToHost));
        double h_enter_e[3] = {0.0, 0.0, 0.0};
        HIP_CHECK(hipMemcpy(h_enter_e, d_diag_enter_e, sizeof(h_enter_e), hipMemcpyDeviceToHost));

        auto& bd = res.beamline_diag;
        bd.enabled = true;
        bd.n_prim_launched = total_histories;
        bd.n_pipe_wall_hits = static_cast<uint64_t>(h_cnt[0]);
        bd.n_enter_phantom_e = static_cast<uint64_t>(h_cnt[1]);
        bd.n_enter_phantom_pos = static_cast<uint64_t>(h_cnt[2]);
        bd.n_enter_phantom_g = static_cast<uint64_t>(h_cnt[3]);
        bd.e_enter_phantom_e_mev = h_enter_e[0];
        bd.e_enter_phantom_pos_mev = h_enter_e[1];
        bd.e_enter_phantom_g_mev = h_enter_e[2];
        if (diag_n_solids > 0 && d_diag_solids != nullptr) {
            std::vector<unsigned long long> h_sol(static_cast<size_t>(diag_n_solids) * 2u, 0ULL);
            HIP_CHECK(hipMemcpy(h_sol.data(), d_diag_solids, h_sol.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost));
            bd.n_solid_entries.resize(static_cast<size_t>(diag_n_solids));
            bd.n_solid_entries_hi.resize(static_cast<size_t>(diag_n_solids));
            for (int s = 0; s < diag_n_solids; ++s) {
                bd.n_solid_entries[s] = static_cast<uint64_t>(h_sol[s]);
                bd.n_solid_entries_hi[s] = static_cast<uint64_t>(h_sol[diag_n_solids + s]);
            }
        }
        bd.z_ct_cm.resize(N_DIAG_PLANES);
        bd.count_e.resize(N_DIAG_PLANES);
        bd.mean_x_cm.resize(N_DIAG_PLANES);
        bd.rms_x_cm.resize(N_DIAG_PLANES);
        bd.mean_y_cm.resize(N_DIAG_PLANES);
        bd.rms_y_cm.resize(N_DIAG_PLANES);
        bd.count_e_all.resize(N_DIAG_PLANES);
        bd.rms_x_all_cm.resize(N_DIAG_PLANES);
        bd.rms_y_all_cm.resize(N_DIAG_PLANES);
        bd.count_g.resize(N_DIAG_PLANES);
        const double cx_mid = 0.5 * static_cast<double>(dct.lx);
        const double cy_mid = 0.5 * static_cast<double>(dct.ly);
        for (int k = 0; k < N_DIAG_PLANES; ++k) {
            const double* row = &h_planes[static_cast<size_t>(k) * 11u];
            double ne = row[0];
            double na = row[5];
            bd.z_ct_cm[k] = diag_z0_cm + static_cast<float>(k) * diag_dz_plane;
            bd.count_e[k] = ne;
            bd.count_e_all[k] = na;
            bd.count_g[k] = row[10];
            if (ne > 0.0) {
                double mx = row[1] / ne;
                double my = row[3] / ne;
                bd.mean_x_cm[k] = mx - cx_mid;
                bd.rms_x_cm[k] = std::sqrt(std::max(0.0, row[2] / ne - mx * mx));
                bd.mean_y_cm[k] = my - cy_mid;
                bd.rms_y_cm[k] = std::sqrt(std::max(0.0, row[4] / ne - my * my));
            }
            if (na > 0.0) {
                double mxa = row[6] / na;
                double mya = row[8] / na;
                bd.rms_x_all_cm[k] = std::sqrt(std::max(0.0, row[7] / na - mxa * mxa));
                bd.rms_y_all_cm[k] = std::sqrt(std::max(0.0, row[9] / na - mya * mya));
            }
        }
    }

    // Exact AAPM TG-105 high-dose (>50% of 99.9th percentile tissue dose, or all nonzero voxels for gas/air phantoms)
    {
        std::vector<float> tissue_d;
        tissue_d.reserve(n_voxels / 10);
        float rho_cut = 0.05f;
        for (size_t i = 0; i < n_voxels; ++i) {
            if (hc.density[i] >= rho_cut && res.dose_gy[i] > 0.0f) {
                tissue_d.push_back(res.dose_gy[i]);
            }
        }
        if (tissue_d.empty()) {
            rho_cut = 0.0f;
            for (size_t i = 0; i < n_voxels; ++i) {
                if (res.dose_gy[i] > 0.0f) tissue_d.push_back(res.dose_gy[i]);
            }
        }
        if (!tissue_d.empty()) {
            size_t k999 = static_cast<size_t>(0.999 * static_cast<double>(tissue_d.size() - 1));
            std::nth_element(tissue_d.begin(), tissue_d.begin() + k999, tissue_d.end());
            float thresh = 0.50f * tissue_d[k999];
            double sum_rel = 0.0;
            size_t cnt = 0;
            for (size_t i = 0; i < n_voxels; ++i) {
                if (hc.density[i] >= rho_cut && res.dose_gy[i] >= thresh) {
                    sum_rel += static_cast<double>(res.std_gy[i]) / static_cast<double>(res.dose_gy[i]);
                    ++cnt;
                }
            }
            if (cnt > 0) {
                res.mean_rel_uncert_pct = static_cast<float>(100.0 * sum_rel / static_cast<double>(cnt));
            }
        }
    }

#ifdef DALAFLASH_USE_HIPRT
    if (do_profile && has_beamline) {
        std::printf("Wavefront profile: init=%.1f ms | air_e=%.1f ms (%.1fM / %llu rnd) | light_e=%.1f ms (%.1fM / %llu rnd) | "
                    "heavy_e=%.1f ms (%.1fM / %llu rnd) | gamma=%.1f ms (%.1fM / %llu rnd) | ct_e=%.1f ms (%.2fM) | ct_g=%.1f ms (%.2fM)\n",
                    prof_init_ms,
                    prof_air_ms, static_cast<double>(prof_n_air) * 1e-6, static_cast<unsigned long long>(prof_r_air),
                    prof_light_ms, static_cast<double>(prof_n_light) * 1e-6, static_cast<unsigned long long>(prof_r_light),
                    prof_heavy_ms, static_cast<double>(prof_n_heavy) * 1e-6, static_cast<unsigned long long>(prof_r_heavy),
                    prof_gamma_ms, static_cast<double>(prof_n_gamma) * 1e-6, static_cast<unsigned long long>(prof_r_gamma),
                    prof_cte_ms, static_cast<double>(prof_n_cte) * 1e-6,
                    prof_ctg_ms, static_cast<double>(prof_n_ctg) * 1e-6);
    }
#endif
    if (ev_p0) HIP_CHECK(hipEventDestroy(ev_p0));
    if (ev_p1) HIP_CHECK(hipEventDestroy(ev_p1));
    HIP_CHECK(hipEventDestroy(ev_start));
    HIP_CHECK(hipEventDestroy(ev_stop));
    HIP_CHECK(hipFree(d_mu_pe));
    HIP_CHECK(hipFree(d_mu_comp));
    HIP_CHECK(hipFree(d_mu_rayl));
    HIP_CHECK(hipFree(d_mu_pair));
    HIP_CHECK(hipFree(d_e_dedx_tot));
    HIP_CHECK(hipFree(d_e_dedx_rad));
    HIP_CHECK(hipFree(d_e_dedx_r));
    HIP_CHECK(hipFree(d_e_sigma_ioni));
    HIP_CHECK(hipFree(d_e_sigma_brem));
    HIP_CHECK(hipFree(d_e_range));
    HIP_CHECK(hipFree(d_e_inv_lambda1));
    HIP_CHECK(hipFree(d_mat_x0));
    HIP_CHECK(hipFree(d_mat_zeff));
    HIP_CHECK(hipFree(d_mat_z_cbrt));
    HIP_CHECK(hipFree(d_sf_norm));
    HIP_CHECK(hipFree(d_ff2_norm));
    HIP_CHECK(hipFree(d_mat_id));
    HIP_CHECK(hipFree(d_density));
    HIP_CHECK(hipFree(d_block_sigma_max));
    if (d_beams) HIP_CHECK(hipFree(d_beams));
#ifdef DALAFLASH_USE_HIPRT
    if (rt_geom) HIPRT_CHECK(hiprtDestroyGeometry(rt_ctx, rt_geom));
    if (rt_ctx) HIPRT_CHECK(hiprtDestroyContext(rt_ctx));
#endif
    if (d_bl_solids) HIP_CHECK(hipFree(d_bl_solids));
    if (d_bl_meta) HIP_CHECK(hipFree(d_bl_meta));
    if (d_bl_verts) HIP_CHECK(hipFree(d_bl_verts));
    if (d_bl_indices) HIP_CHECK(hipFree(d_bl_indices));
    if (d_bl_safety) HIP_CHECK(hipFree(d_bl_safety));
    if (d_bl_solid_tcut) HIP_CHECK(hipFree(d_bl_solid_tcut));
    if (d_bl_solid_dedx_r) HIP_CHECK(hipFree(d_bl_solid_dedx_r));
    if (d_bl_solid_sig_ioni) HIP_CHECK(hipFree(d_bl_solid_sig_ioni));
    if (d_ion_mass) HIP_CHECK(hipFree(d_ion_mass));
    if (d_ion_charge) HIP_CHECK(hipFree(d_ion_charge));
    if (d_ion_nucleons) HIP_CHECK(hipFree(d_ion_nucleons));
    if (d_mat_ne_per_g) HIP_CHECK(hipFree(d_mat_ne_per_g));
    if (d_mat_nuc_cat_w) HIP_CHECK(hipFree(d_mat_nuc_cat_w));
    if (d_ion_dedx) HIP_CHECK(hipFree(d_ion_dedx));
    if (d_ion_range) HIP_CHECK(hipFree(d_ion_range));
    if (d_ion_inv_l1) HIP_CHECK(hipFree(d_ion_inv_l1));
    if (d_ion_sig_inel) HIP_CHECK(hipFree(d_ion_sig_inel));
    if (d_ion_sig_el) HIP_CHECK(hipFree(d_ion_sig_el));
    if (d_nuc_bank) HIP_CHECK(hipFree(d_nuc_bank));
    if (d_magnets) HIP_CHECK(hipFree(d_magnets));
    if (d_sh_e) HIP_CHECK(hipFree(d_sh_e));
    if (d_sh_g) HIP_CHECK(hipFree(d_sh_g));
    if (d_sh_cnt) HIP_CHECK(hipFree(d_sh_cnt));
    if (has_beamline) {
        for (int b = 0; b < 2; ++b) {
            HIP_CHECK(hipFree(d_wf_air_e[b]));
            HIP_CHECK(hipFree(d_wf_light_e[b]));
            HIP_CHECK(hipFree(d_wf_light_sid[b]));
            HIP_CHECK(hipFree(d_wf_heavy_e[b]));
            HIP_CHECK(hipFree(d_wf_heavy_sid[b]));
            HIP_CHECK(hipFree(d_wf_gamma[b]));
            HIP_CHECK(hipFree(d_wf_gamma_sid[b]));
        }
        HIP_CHECK(hipFree(d_wf_ct_e));
        HIP_CHECK(hipFree(d_wf_ct_g));
        HIP_CHECK(hipFree(d_wf_cnt));
    }
    for (const auto& dp : dev_phsps) {
        if (dp.d_photons) HIP_CHECK(hipFree(dp.d_photons));
        if (dp.d_electrons) HIP_CHECK(hipFree(dp.d_electrons));
    }
    HIP_CHECK(hipFree(d_batch_edep));
    HIP_CHECK(hipFree(d_mean_edep));
    HIP_CHECK(hipFree(d_m2_edep));
    HIP_CHECK(hipFree(d_dose_gy));
    HIP_CHECK(hipFree(d_std_gy));
    HIP_CHECK(hipFree(d_max_dose_tmp));
    HIP_CHECK(hipFree(d_sum_rel_tmp));
    HIP_CHECK(hipFree(d_cnt_tmp));
    if (d_energy_audit) HIP_CHECK(hipFree(d_energy_audit));
    if (d_diag_planes) HIP_CHECK(hipFree(d_diag_planes));
    if (d_diag_solids) HIP_CHECK(hipFree(d_diag_solids));
    if (d_diag_cnt) HIP_CHECK(hipFree(d_diag_cnt));
    if (d_diag_enter_e) HIP_CHECK(hipFree(d_diag_enter_e));

    return res;
}

} // namespace flashmc
