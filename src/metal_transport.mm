// FlashMC: Native Apple Silicon (M4) Metal 3.1+ GPU Host Driver
//
// Features:
//   - Zero-copy Unified Memory (MTLResourceStorageModeShared) on Apple Silicon M1/M2/M3/M4
//   - Runtime Metal 3.1 shader compilation via the macOS Metal framework
//   - Hardware RT-core acceleration structure (MTLPrimitiveAccelerationStructure) for STL & pipe meshes
//   - Double-precision host Welford batch statistics directly on shared memory + TG-105 auto-stop
//   - Full parity with AMD HIP backend: Photons, Electrons, VHEE, Protons, C-12, Magnets,
//     Phase-Space sources, Energy-Conservation Audit, and 305-plane Beamline Diagnostics

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach-o/dyld.h>

#include "flashmc_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace flashmc {

namespace {

static constexpr int BLOCK_SHIFT = 3;
static constexpr int BLOCK_SIZE  = 1 << BLOCK_SHIFT;
static constexpr int N_COARSE_E  = 32;
static constexpr float ME_MEV       = 0.51099895f;
static constexpr float MEV_TO_JOULE = 1.602176634e-13f;
static constexpr double AUDIT_SCALE = 10000.0;
static constexpr int N_AUDIT_SLOTS  = 8;

enum AuditSlot : int {
    AUDIT_INIT       = 0,
    AUDIT_DEP_CT     = 1,
    AUDIT_DEP_OUT    = 2,
    AUDIT_ESC        = 3,
    AUDIT_MASS_NET   = 4,
    AUDIT_NUC_GAMMA  = 5,
    AUDIT_NUC_Q_NEUT = 6,
    AUDIT_DROPPED    = 7
};

// Byte-for-byte mirror of MetalParams in src/metal_kernels.metal
struct MetalParams {
    int32_t nx, ny, nz;
    float dx, dy, dz;
    float inv_dx, inv_dy, inv_dz;
    float lx, ly, lz;
    int32_t bnx, bny, bnz;
    float bdx, bdy, bdz;
    float inv_dlog_ec;

    uint32_t n_mat, n_e, n_q;
    float log_e_min, inv_dlog_e;
    float log_q_min, inv_dlog_q;
    float e_min, e_max, delta_cut_mev;
    uint32_t has_sbq1;
    uint32_t has_msc1;
    uint32_t off_mu_pe;
    uint32_t off_mu_comp;
    uint32_t off_mu_rayl;
    uint32_t off_mu_pair;
    uint32_t off_e_dedx_tot;
    uint32_t off_e_dedx_rad;
    uint32_t off_e_dedx_r;
    uint32_t off_e_sigma_ioni;
    uint32_t off_e_sigma_brem;
    uint32_t off_e_range;
    uint32_t off_e_inv_lambda1;
    uint32_t off_mat_x0;
    uint32_t off_mat_zeff;
    uint32_t off_mat_z_cbrt;
    uint32_t off_sf_norm;
    uint32_t off_ff2_norm;
    uint32_t off_solid_tcut;
    uint32_t off_solid_dedx_r;
    uint32_t off_solid_sig_ioni;

    uint32_t has_ion;
    uint32_t ion_n_species, ion_n_ie, ion_n_nuc_cat, ion_n_nuc_e, ion_n_nuc_out;
    float ion_ie_min, ion_ie_max, ion_log_ie_min, ion_inv_dlog_ie;
    float ion_nuc_e_min, ion_nuc_e_max, ion_log_nuc_e_min, ion_inv_dlog_nuc_e;
    uint32_t off_ion_mass;
    uint32_t off_ion_charge;
    uint32_t off_ion_nucleons;
    uint32_t off_mat_ne_per_g;
    uint32_t off_mat_nuc_cat_w;
    uint32_t off_ion_dedx;
    uint32_t off_ion_range;
    uint32_t off_ion_inv_l1;
    uint32_t off_ion_sig_inel;
    uint32_t off_ion_sig_el;

    int32_t has_beamline;
    int32_t n_solids;
    int32_t world_mat_id;
    float world_density;
    float bl_bbox_min[3];
    float bl_bbox_max[3];
    float bl_esc_min[3];
    float bl_esc_max[3];
    int32_t n_magnets;
    int32_t mag_world_mat_id;
    float mag_world_density;

    int32_t enable_audit;
    int32_t diag_enabled;
    int32_t diag_n_planes;
    float diag_z0_cm;
    float diag_inv_dz_plane;
    float diag_core_e_thresh;
    float diag_hi_e_thresh;

    int32_t beam_idx;
    int32_t is_electron_beam;
    int32_t enable_electron_transport;
    float e_cut_mev;
    uint32_t seed_base;
    uint32_t count;
    uint64_t hist_offset;
    uint64_t rng_tag;
    uint64_t n_own;
    uint64_t disjoint_stride;
    uint64_t batch_rem;
    uint64_t reuse_offset;
    uint64_t reuse_count;
    uint32_t src_idx;
    uint32_t ct_e_cap;
    uint32_t ct_g_cap;
    uint32_t pad_end;
};

static_assert(sizeof(MetalParams) == 496, "MetalParams ABI size mismatch with metal_kernels.metal");

static std::string find_metal_shader_source() {
    std::vector<std::string> candidates;
    if (const char* env_p = std::getenv("FLASHMC_METAL_SHADER")) {
        candidates.emplace_back(env_p);
    }
    // Check next to executable (build/flashmc -> ../src/metal_kernels.metal or ./metal_kernels.metal)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string exe(sz, '\0');
        if (_NSGetExecutablePath(exe.data(), &sz) == 0) {
            size_t slash = exe.find_last_of('/');
            if (slash != std::string::npos) {
                std::string dir = exe.substr(0, slash);
                candidates.push_back(dir + "/metal_kernels.metal");
                candidates.push_back(dir + "/../src/metal_kernels.metal");
            }
        }
    }
    candidates.emplace_back("src/metal_kernels.metal");
#ifdef FLASHMC_SOURCE_DIR
    candidates.emplace_back(std::string(FLASHMC_SOURCE_DIR) + "/src/metal_kernels.metal");
#endif
    for (const auto& path : candidates) {
        std::ifstream f(path);
        if (f) {
            std::ostringstream ss;
            ss << f.rdbuf();
            std::printf("Loaded Metal shader source: %s\n", path.c_str());
            return ss.str();
        }
    }
    std::fprintf(stderr, "ERROR: Could not find src/metal_kernels.metal. Set FLASHMC_METAL_SHADER=/path/to/metal_kernels.metal\n");
    std::exit(1);
}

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

    std::vector<float> mat_band_max(static_cast<size_t>(n_mat) * N_COARSE_E, 0.0f);
    for (int m = 0; m < n_mat; ++m) {
        for (int k = 0; k < N_COARSE_E; ++k) {
            int i0 = std::max(0, (k * (n_e - 1)) / N_COARSE_E - 1);
            int i1 = std::min(n_e - 1, ((k + 1) * (n_e - 1)) / N_COARSE_E + 1);
            float mx = 0.0f;
            for (int ie = i0; ie <= i1; ++ie) {
                int idx = m * n_e + ie;
                float tot = hp.mu_pe[idx] + hp.mu_comp[idx] + hp.mu_rayl[idx] + hp.mu_pair[idx];
                if (tot > mx) mx = tot;
            }
            mat_band_max[m * N_COARSE_E + k] = mx * 1.005f;
        }
    }

    const size_t n_blocks = static_cast<size_t>(bnx) * bny * bnz;
    std::vector<float> block_sigma_max(n_blocks * N_COARSE_E, 0.0f);
    std::vector<float> local_mat_max_rho(n_mat, 0.0f);

    for (int biz = 0; biz < bnz; ++biz) {
        int z0 = biz << BLOCK_SHIFT, z1 = std::min(nz, z0 + BLOCK_SIZE);
        for (int biy = 0; biy < bny; ++biy) {
            int y0 = biy << BLOCK_SHIFT, y1 = std::min(ny, y0 + BLOCK_SIZE);
            for (int bix = 0; bix < bnx; ++bix) {
                int x0 = bix << BLOCK_SHIFT, x1 = std::min(nx, x0 + BLOCK_SIZE);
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

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name) {
    NSString* name = [NSString stringWithUTF8String:fn_name];
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        std::fprintf(stderr, "ERROR: Metal function '%s' not found in library.\n", fn_name);
        std::exit(1);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        std::fprintf(stderr, "ERROR: Failed to create pipeline '%s': %s\n",
                     fn_name, err ? [[err localizedDescription] UTF8String] : "unknown");
        std::exit(1);
    }
    return pso;
}

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void* src, size_t bytes) {
    size_t alloc_bytes = std::max<size_t>(bytes, 64u);
    id<MTLBuffer> buf = [dev newBufferWithLength:alloc_bytes options:MTLResourceStorageModeShared];
    if (!buf) {
        std::fprintf(stderr, "ERROR: Metal buffer allocation failed (%zu bytes)\n", alloc_bytes);
        std::exit(1);
    }
    if (src && bytes > 0) {
        std::memcpy([buf contents], src, bytes);
    } else {
        std::memset([buf contents], 0, alloc_bytes);
    }
    return buf;
}

static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint32_t count) {
    if (count == 0) return;
    NSUInteger tg = std::min<NSUInteger>([pso maxTotalThreadsPerThreadgroup], 256u);
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

} // namespace

RunResult run_gpu_simulation(
    const HostCase& hc,
    const HostPhysics& hp,
    const std::vector<LoadedPhsp>& phsp_data,
    const RunOptions& opts) {

    @autoreleasepool {
        auto t_setup0 = std::chrono::steady_clock::now();

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "ERROR: No Apple Metal GPU device available.\n");
            std::exit(1);
        }
        std::printf("Using Apple Metal GPU: %s (unified=%s, RT=%s, maxRecWorkingSet=%.1f GB)\n",
                    [[dev name] UTF8String],
                    [dev hasUnifiedMemory] ? "YES" : "NO",
                    [dev supportsRaytracing] ? "YES" : "NO",
                    static_cast<double>([dev recommendedMaxWorkingSetSize]) / (1024.0 * 1024.0 * 1024.0));

        // Compile Metal 3.1 compute + raytracing shaders at runtime
        std::string shader_src = find_metal_shader_source();
        MTLCompileOptions* comp_opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 14.0, *)) {
            comp_opts.languageVersion = MTLLanguageVersion3_1;
        } else if (@available(macOS 13.0, *)) {
            comp_opts.languageVersion = MTLLanguageVersion3_0;
        }
        // Use safe IEEE math (no algebraic reassociation) so Knuth TwoSum double-float
        // energy conservation (df_add/df_sub) stays exact to < 0.1 ppm without FP64.
        if (@available(macOS 15.0, *)) {
            comp_opts.mathMode = MTLMathModeSafe;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            comp_opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }

        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:shader_src.c_str()]
                                               options:comp_opts
                                                 error:&err];
        if (!lib) {
            std::fprintf(stderr, "ERROR: Metal shader compilation failed:\n%s\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            std::exit(1);
        }
        if (err) {
            std::fprintf(stderr, "Metal shader compiler notes:\n%s\n", [[err localizedDescription] UTF8String]);
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLComputePipelineState> pso_ct_e     = make_pipeline(dev, lib, "metal_ct_shower_electron_kernel");
        id<MTLComputePipelineState> pso_ct_g     = make_pipeline(dev, lib, "metal_ct_shower_photon_kernel");
        id<MTLComputePipelineState> pso_init_em  = make_pipeline(dev, lib, "metal_init_em_ct_kernel");
        id<MTLComputePipelineState> pso_bl_rt    = make_pipeline(dev, lib, "metal_beamline_rt_kernel");
        id<MTLComputePipelineState> pso_phsp     = make_pipeline(dev, lib, "metal_phsp_init_kernel");
        id<MTLComputePipelineState> pso_ion      = make_pipeline(dev, lib, "metal_transport_ion_kernel");

        // Build 8x8x8 super-voxel Woodcock majorants
        int bnx = 0, bny = 0, bnz = 0;
        auto block_sigma_max = build_block_majorants(hc, hp, bnx, bny, bnz);

        // Pack all EM physics tables + per-solid 0.05 mm range-cut tables into one flat shared buffer
        MetalParams P{};
        std::vector<float> packed_em;
        auto append_em = [&](const std::vector<float>& v) -> uint32_t {
            uint32_t off = static_cast<uint32_t>(packed_em.size());
            packed_em.insert(packed_em.end(), v.begin(), v.end());
            return off;
        };

        std::vector<float> mat_z_cbrt(hp.mat_zeff.size(), 1.0f);
        for (size_t i = 0; i < hp.mat_zeff.size(); ++i) {
            mat_z_cbrt[i] = std::cbrt(std::max(hp.mat_zeff[i], 1.0f));
        }

        P.off_mu_pe         = append_em(hp.mu_pe);
        P.off_mu_comp       = append_em(hp.mu_comp);
        P.off_mu_rayl       = append_em(hp.mu_rayl);
        P.off_mu_pair       = append_em(hp.mu_pair);
        P.off_e_dedx_tot    = append_em(hp.e_dedx_tot);
        P.off_e_dedx_rad    = append_em(hp.e_dedx_rad);
        P.off_e_dedx_r      = append_em(hp.e_dedx_r);
        P.off_e_sigma_ioni  = append_em(hp.e_sigma_ioni);
        P.off_e_sigma_brem  = append_em(hp.e_sigma_brem);
        P.off_e_range       = append_em(hp.e_range);
        P.off_e_inv_lambda1 = append_em(hp.e_inv_lambda1);
        P.off_mat_x0        = append_em(hp.mat_x0_g_cm2);
        P.off_mat_zeff      = append_em(hp.mat_zeff);
        P.off_mat_z_cbrt    = append_em(mat_z_cbrt);
        P.off_sf_norm       = append_em(hp.sf_norm);
        P.off_ff2_norm      = append_em(hp.ff2_norm);

        const bool has_beamline = (hc.beamline.hdr.n_triangles > 0);
        if (has_beamline) {
            // Exact Geant4-matched 0.05 mm per-solid electron range-cut tables (Vacuum-safe!)
            constexpr double R_CUT_CM = 0.005;
            uint32_t ns = hc.beamline.hdr.n_solids;
            uint32_t ne = hp.hdr.n_energy_bins;
            double log_e0 = std::log(static_cast<double>(hp.hdr.e_min_mev));
            double log_e1 = std::log(static_cast<double>(hp.hdr.e_max_mev));
            double dlog_e = (log_e1 - log_e0) / static_cast<double>(ne - 1);
            double t0 = static_cast<double>(hp.hdr.delta_cut_mev);

            auto moller_I0 = [](double ea, double gf2, double c2) -> double {
                return (1.0 - 2.0 * ea) / (ea * (1.0 - ea)) + gf2 * (0.5 - ea) - c2 * std::log((1.0 - ea) / ea);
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
                    continue;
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
                    double s_dedx = dedx_r0, s_ioni = sig0;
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
                            s_dedx = std::min(dedx_tot, dedx_r0 + E * sig0 * (i1_sub / i0_full));
                            s_ioni = (E <= 2.0 * tc) ? 0.0 : (sig0 * std::clamp(std::max(0.0, moller_I0(eps_hi, gf2, c2)) / i0_full, 0.0, 1.0));
                        }
                    }
                    h_s_dedx[static_cast<size_t>(s) * ne + ie] = static_cast<float>(s_dedx);
                    h_s_ioni[static_cast<size_t>(s) * ne + ie] = static_cast<float>(s_ioni);
                }
            }
            P.off_solid_tcut     = append_em(h_tcut);
            P.off_solid_dedx_r   = append_em(h_s_dedx);
            P.off_solid_sig_ioni = append_em(h_s_ioni);
        }

        // Pack optional ion physics tables
        std::vector<float> packed_ion;
        id<MTLBuffer> buf_phys_ion = nil;
        id<MTLBuffer> buf_nuc_bank = nil;
        if (hp.has_ion_physics) {
            auto append_ion = [&](const std::vector<float>& v) -> uint32_t {
                uint32_t off = static_cast<uint32_t>(packed_ion.size());
                packed_ion.insert(packed_ion.end(), v.begin(), v.end());
                return off;
            };
            P.has_ion = 1u;
            P.ion_n_species     = hp.ion_hdr.n_species;
            P.ion_n_ie          = hp.ion_hdr.n_energy_bins;
            P.ion_n_nuc_cat     = hp.ion_hdr.n_nuc_cat;
            P.ion_n_nuc_e       = hp.ion_hdr.n_nuc_e_bins;
            P.ion_n_nuc_out     = hp.ion_hdr.n_nuc_outcomes;
            P.ion_ie_min        = hp.ion_hdr.e_min_mev_u;
            P.ion_ie_max        = hp.ion_hdr.e_max_mev_u;
            P.ion_log_ie_min    = std::log(hp.ion_hdr.e_min_mev_u);
            P.ion_inv_dlog_ie   = static_cast<float>(hp.ion_hdr.n_energy_bins - 1) / (std::log(hp.ion_hdr.e_max_mev_u) - std::log(hp.ion_hdr.e_min_mev_u));
            P.ion_nuc_e_min     = hp.ion_hdr.nuc_e_min_mev_u;
            P.ion_nuc_e_max     = hp.ion_hdr.nuc_e_max_mev_u;
            P.ion_log_nuc_e_min = std::log(hp.ion_hdr.nuc_e_min_mev_u);
            P.ion_inv_dlog_nuc_e = static_cast<float>(hp.ion_hdr.n_nuc_e_bins - 1) / (std::log(hp.ion_hdr.nuc_e_max_mev_u) - std::log(hp.ion_hdr.nuc_e_min_mev_u));
            P.off_ion_mass      = append_ion(hp.ion_mass_mev);
            P.off_ion_charge    = append_ion(hp.ion_charge);
            P.off_ion_nucleons  = append_ion(hp.ion_nucleons);
            P.off_mat_ne_per_g  = append_ion(hp.mat_ne_per_g);
            P.off_mat_nuc_cat_w = append_ion(hp.mat_nuc_cat_w);
            P.off_ion_dedx      = append_ion(hp.ion_dedx);
            P.off_ion_range     = append_ion(hp.ion_range);
            P.off_ion_inv_l1    = append_ion(hp.ion_inv_lambda1);
            P.off_ion_sig_inel  = append_ion(hp.ion_sigma_inel);
            P.off_ion_sig_el    = append_ion(hp.ion_sigma_el);
            buf_phys_ion = make_shared_buf(dev, packed_ion.data(), packed_ion.size() * sizeof(float));
            buf_nuc_bank = make_shared_buf(dev, hp.nuc_bank.data(), hp.nuc_bank.size() * sizeof(NucOutcome));
        }

        // Fill CT & physics descriptors in MetalParams
        size_t n_voxels = static_cast<size_t>(hc.hdr.nx) * hc.hdr.ny * hc.hdr.nz;
        P.nx = static_cast<int32_t>(hc.hdr.nx);
        P.ny = static_cast<int32_t>(hc.hdr.ny);
        P.nz = static_cast<int32_t>(hc.hdr.nz);
        P.dx = hc.hdr.dx_cm; P.dy = hc.hdr.dy_cm; P.dz = hc.hdr.dz_cm;
        P.inv_dx = 1.0f / hc.hdr.dx_cm; P.inv_dy = 1.0f / hc.hdr.dy_cm; P.inv_dz = 1.0f / hc.hdr.dz_cm;
        P.lx = P.nx * P.dx; P.ly = P.ny * P.dy; P.lz = P.nz * P.dz;
        P.bnx = bnx; P.bny = bny; P.bnz = bnz;
        P.bdx = P.dx * BLOCK_SIZE; P.bdy = P.dy * BLOCK_SIZE; P.bdz = P.dz * BLOCK_SIZE;
        P.inv_dlog_ec = static_cast<float>(N_COARSE_E) / (std::log(hp.hdr.e_max_mev) - std::log(hp.hdr.e_min_mev));

        P.n_mat = hp.hdr.n_materials;
        P.n_e = hp.hdr.n_energy_bins;
        P.n_q = hp.hdr.n_q_bins;
        P.e_min = hp.hdr.e_min_mev;
        P.e_max = hp.hdr.e_max_mev;
        P.delta_cut_mev = hp.hdr.delta_cut_mev;
        P.has_sbq1 = hp.has_sbq1 ? 1u : 0u;
        P.has_msc1 = hp.has_msc1 ? 1u : 0u;
        P.log_e_min = std::log(hp.hdr.e_min_mev);
        P.inv_dlog_e = static_cast<float>(hp.hdr.n_energy_bins - 1) / (std::log(hp.hdr.e_max_mev) - std::log(hp.hdr.e_min_mev));
        P.log_q_min = std::log(hp.hdr.q_min_inv_cm);
        P.inv_dlog_q = static_cast<float>(hp.hdr.n_q_bins - 1) / (std::log(hp.hdr.q_max_inv_cm) - std::log(hp.hdr.q_min_inv_cm));

        // Allocate shared unified-memory GPU buffers
        id<MTLBuffer> buf_dummy     = make_shared_buf(dev, nullptr, 64);
        id<MTLBuffer> buf_phys_em   = make_shared_buf(dev, packed_em.data(), packed_em.size() * sizeof(float));
        id<MTLBuffer> buf_ct_mat    = make_shared_buf(dev, hc.mat_id.data(), hc.mat_id.size() * sizeof(uint8_t));
        id<MTLBuffer> buf_ct_rho    = make_shared_buf(dev, hc.density.data(), hc.density.size() * sizeof(float));
        id<MTLBuffer> buf_block_maj = make_shared_buf(dev, block_sigma_max.data(), block_sigma_max.size() * sizeof(float));
        id<MTLBuffer> buf_edep      = make_shared_buf(dev, nullptr, n_voxels * sizeof(float));
        id<MTLBuffer> buf_beams     = hc.beams.empty() ? buf_dummy
                                    : make_shared_buf(dev, hc.beams.data(), hc.beams.size() * sizeof(BeamSpec));

        // Magnets
        const bool has_magnets = !hc.beamline.magnets.empty();
        id<MTLBuffer> buf_magnets = has_magnets
            ? make_shared_buf(dev, hc.beamline.magnets.data(), hc.beamline.magnets.size() * sizeof(BeamlineMagnet))
            : buf_dummy;
        P.n_magnets = static_cast<int32_t>(hc.beamline.magnets.size());
        P.mag_world_mat_id = (hc.hdr.version >= 4u) ? static_cast<int32_t>(hc.beamline.mag_hdr.world_mat_id) : 0;
        P.mag_world_density = (hc.hdr.version >= 4u) ? hc.beamline.mag_hdr.world_density_g_cm3 : 0.00120479f;

        // Optional Hardware RT Beamline Acceleration Structure (M3/M4 RT Cores)
        id<MTLBuffer> buf_bl_solids = buf_dummy;
        id<MTLBuffer> buf_bl_meta   = buf_dummy;
        id<MTLAccelerationStructure> bl_accel = nil;
        if (has_beamline) {
            if (![dev supportsRaytracing]) {
                std::fprintf(stderr, "ERROR: This Metal GPU does not support hardware ray tracing required for beamline STL/pipe geometry.\n");
                std::exit(1);
            }
            buf_bl_solids = make_shared_buf(dev, hc.beamline.solids.data(), hc.beamline.solids.size() * sizeof(BeamlineSolid));
            buf_bl_meta   = make_shared_buf(dev, hc.beamline.tri_meta.data(), hc.beamline.tri_meta.size() * sizeof(BeamlineTriMeta));
            id<MTLBuffer> buf_verts = make_shared_buf(dev, hc.beamline.vertices.data(), hc.beamline.vertices.size() * sizeof(float));
            id<MTLBuffer> buf_inds  = make_shared_buf(dev, hc.beamline.indices.data(), hc.beamline.indices.size() * sizeof(uint32_t));

            MTLAccelerationStructureTriangleGeometryDescriptor* tri_desc = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
            tri_desc.vertexBuffer = buf_verts;
            tri_desc.vertexStride = 3 * sizeof(float);
            if (@available(macOS 13.0, *)) {
                tri_desc.vertexFormat = MTLAttributeFormatFloat3;
            }
            tri_desc.indexBuffer = buf_inds;
            tri_desc.indexType = MTLIndexTypeUInt32;
            tri_desc.triangleCount = hc.beamline.hdr.n_triangles;

            MTLPrimitiveAccelerationStructureDescriptor* as_desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
            as_desc.geometryDescriptors = @[tri_desc];
            MTLAccelerationStructureSizes as_sizes = [dev accelerationStructureSizesWithDescriptor:as_desc];

            bl_accel = [dev newAccelerationStructureWithSize:as_sizes.accelerationStructureSize];
            id<MTLBuffer> as_scratch = [dev newBufferWithLength:as_sizes.buildScratchBufferSize options:MTLResourceStorageModePrivate];

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> as_enc = [cb accelerationStructureCommandEncoder];
            [as_enc buildAccelerationStructure:bl_accel descriptor:as_desc scratchBuffer:as_scratch scratchBufferOffset:0];
            [as_enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            P.has_beamline = 1;
            P.n_solids = static_cast<int32_t>(hc.beamline.hdr.n_solids);
            P.world_mat_id = static_cast<int32_t>(hc.beamline.hdr.world_mat_id);
            P.world_density = hc.beamline.hdr.world_density_g_cm3;
            float ct_ext[3] = {P.lx, P.ly, P.lz};
            for (int k = 0; k < 3; ++k) {
                P.bl_bbox_min[k] = hc.beamline.hdr.bbox_min[k];
                P.bl_bbox_max[k] = hc.beamline.hdr.bbox_max[k];
                float mn = std::min(P.bl_bbox_min[k], 0.0f);
                float mx = std::max(P.bl_bbox_max[k], ct_ext[k]);
                for (const auto& m : hc.beamline.magnets) {
                    mn = std::min(mn, m.center_ct_cm[k] - m.half_len_cm[k]);
                    mx = std::max(mx, m.center_ct_cm[k] + m.half_len_cm[k]);
                }
                for (const auto& bs : hc.beams) {
                    mn = std::min(mn, bs.origin_ct_cm[k]);
                    mx = std::max(mx, bs.origin_ct_cm[k]);
                }
                P.bl_esc_min[k] = mn - 25.0f;
                P.bl_esc_max[k] = mx + 25.0f;
            }
            std::printf("Built Apple Metal Hardware RT BVH: %u solids, %u triangles (%u vertices)\n",
                        hc.beamline.hdr.n_solids, hc.beamline.hdr.n_triangles, hc.beamline.hdr.n_vertices);
        }

        // CT multi-generation shower queues (chunked to keep M4 Air unified memory lean ~128 MB
        // and keep each Metal command buffer well below the macOS display watchdog timeout)
        uint32_t m4_chunk = has_beamline ? 16384u : 65536u;
        if (const char* env_c = std::getenv("FLASHMC_METAL_CHUNK")) {
            uint32_t v = static_cast<uint32_t>(std::strtoul(env_c, nullptr, 10));
            if (v >= 1024u && v <= 262144u) m4_chunk = v;
        }
        constexpr uint32_t CT_Q_CAP  = 2097152u;
        id<MTLBuffer> buf_ct_e     = make_shared_buf(dev, nullptr, CT_Q_CAP * sizeof(PhspParticle));
        id<MTLBuffer> buf_ct_g     = make_shared_buf(dev, nullptr, CT_Q_CAP * sizeof(PhspParticle));
        id<MTLBuffer> buf_ct_e_cnt = make_shared_buf(dev, nullptr, 64);
        id<MTLBuffer> buf_ct_g_cnt = make_shared_buf(dev, nullptr, 64);
        P.ct_e_cap = CT_Q_CAP;
        P.ct_g_cap = CT_Q_CAP;

        // Optional Energy-Conservation Audit & 305-plane Beamline Diagnostics
        id<MTLBuffer> buf_audit = opts.enable_energy_audit
            ? make_shared_buf(dev, nullptr, N_AUDIT_SLOTS * sizeof(uint64_t))
            : buf_dummy;
        P.enable_audit = opts.enable_energy_audit ? 1 : 0;

        constexpr int N_DIAG_PLANES = 305;
        const bool enable_bdiag = !opts.beamline_diag_csv.empty();
        size_t diag_u64_len = enable_bdiag ? (7u + static_cast<size_t>(N_DIAG_PLANES) * 11u + static_cast<size_t>(P.n_solids) * 2u) : 8u;
        id<MTLBuffer> buf_diag = make_shared_buf(dev, nullptr, diag_u64_len * sizeof(uint64_t));
        float diag_z0_cm = 0.0f, diag_dz_plane = 1.0f;
        if (enable_bdiag) {
            float e0_ref = 0.0f;
            for (const auto& bs : hc.beams) {
                if (bs.origin_ct_cm[2] < diag_z0_cm) diag_z0_cm = bs.origin_ct_cm[2];
                if (bs.mono_energy_mev > e0_ref) e0_ref = bs.mono_energy_mev;
            }
            diag_dz_plane = std::max(1e-3f, (P.lz - diag_z0_cm) / static_cast<float>(N_DIAG_PLANES - 1));
            P.diag_enabled = 1;
            P.diag_n_planes = N_DIAG_PLANES;
            P.diag_z0_cm = diag_z0_cm;
            P.diag_inv_dz_plane = 1.0f / diag_dz_plane;
            P.diag_core_e_thresh = (e0_ref > 0.0f) ? (0.10f * e0_ref) : 0.0f;
            P.diag_hi_e_thresh   = (e0_ref > 0.0f) ? (0.50f * e0_ref) : 0.0f;
        }

        // Upload optional TOPAS / IAEA phase-space buffers
        struct DevPhsp {
            id<MTLBuffer> buf_photons;
            id<MTLBuffer> buf_electrons;
            uint64_t n_photons = 0;
            uint64_t n_electrons = 0;
            uint32_t multiple_use = 1;
        };
        std::vector<DevPhsp> dev_phsps;
        for (const auto& lp : phsp_data) {
            DevPhsp dp{};
            dp.buf_photons   = lp.photons.empty() ? nil : make_shared_buf(dev, lp.photons.data(), lp.photons.size() * sizeof(PhspParticle));
            dp.buf_electrons = lp.electrons.empty() ? nil : make_shared_buf(dev, lp.electrons.data(), lp.electrons.size() * sizeof(PhspParticle));
            dp.n_photons = lp.photons.size();
            dp.n_electrons = lp.electrons.size();
            dp.multiple_use = (opts.override_phsp_multiple_use > 0) ? opts.override_phsp_multiple_use : lp.multiple_use;
            dev_phsps.push_back(dp);
        }

        // Host double-precision Welford accumulators (directly reading zero-copy shared buf_edep!)
        std::vector<double> mean_edep(n_voxels, 0.0);
        std::vector<double> m2_edep(n_voxels, 0.0);
        float* h_batch_edep = static_cast<float*>([buf_edep contents]);
        uint32_t* h_ct_e_cnt = static_cast<uint32_t*>([buf_ct_e_cnt contents]);
        uint32_t* h_ct_g_cnt = static_cast<uint32_t*>([buf_ct_g_cnt contents]);

        P.enable_electron_transport = opts.enable_electron_transport ? 1 : 0;
        P.e_cut_mev = opts.e_cut_mev;
        const uint32_t seed = (opts.seed_override != 0) ? opts.seed_override : hc.hdr.seed;
        P.seed_base = seed;

        const bool auto_stop = (opts.target_uncert_pct > 0.0f);
        const uint32_t n_batches_fixed = std::max(2u, opts.n_batches);
        const uint32_t loop_limit = auto_stop ? std::max(n_batches_fixed, opts.max_batches) : n_batches_fixed;
        const float voxel_vol_cm3 = hc.hdr.dx_cm * hc.hdr.dy_cm * hc.hdr.dz_cm;

        std::vector<uint64_t> beam_tot(hc.beams.size(), 0);
        std::vector<uint64_t> beam_per_batch(hc.beams.size(), 0);
        for (size_t b = 0; b < hc.beams.size(); ++b) {
            uint64_t nh = (opts.override_histories_per_beam > 0) ? opts.override_histories_per_beam : hc.beams[b].histories;
            beam_tot[b] = nh;
            beam_per_batch[b] = std::max<uint64_t>(1ULL, nh / n_batches_fixed);
        }

        // Helper: drain multi-generation CT EM shower queues until both ct_e and ct_g are empty
        uint64_t sh_seq = 0;
        auto drain_ct_shower = [&](uint64_t base_tag) {
            for (int gen = 0; gen < 64; ++gen) {
                uint32_t ne_q = *h_ct_e_cnt;
                uint32_t ng_q = *h_ct_g_cnt;
                if (ne_q == 0 && ng_q == 0) break;
                if (ne_q > CT_Q_CAP || ng_q > CT_Q_CAP) {
                    std::fprintf(stderr, "ERROR: Metal CT shower queue overflow (e=%u, g=%u, cap=%u)\n", ne_q, ng_q, CT_Q_CAP);
                    std::exit(1);
                }
                if (ne_q > 0) {
                    *h_ct_e_cnt = 0;
                    P.count = ne_q;
                    P.rng_tag = base_tag ^ (++sh_seq * 0x9E3779B97F4A7C15ULL);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_ct_e];
                    [enc setBytes:&P length:sizeof(P) atIndex:0];
                    [enc setBuffer:buf_phys_em offset:0 atIndex:1];
                    [enc setBuffer:buf_ct_mat offset:0 atIndex:2];
                    [enc setBuffer:buf_ct_rho offset:0 atIndex:3];
                    [enc setBuffer:buf_edep offset:0 atIndex:4];
                    [enc setBuffer:buf_ct_e offset:0 atIndex:5];
                    [enc setBuffer:buf_ct_g offset:0 atIndex:6];
                    [enc setBuffer:buf_ct_g_cnt offset:0 atIndex:7];
                    [enc setBuffer:buf_audit offset:0 atIndex:8];
                    [enc setBuffer:buf_diag offset:0 atIndex:9];
                    dispatch_1d(enc, pso_ct_e, ne_q);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                ng_q = *h_ct_g_cnt;
                if (ng_q > CT_Q_CAP) {
                    std::fprintf(stderr, "ERROR: Metal CT shower gamma overflow (%u > %u)\n", ng_q, CT_Q_CAP);
                    std::exit(1);
                }
                if (ng_q > 0) {
                    *h_ct_g_cnt = 0;
                    P.count = ng_q;
                    P.rng_tag = base_tag ^ (++sh_seq * 0xBF58476D1CE4E5B9ULL);
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso_ct_g];
                    [enc setBytes:&P length:sizeof(P) atIndex:0];
                    [enc setBuffer:buf_phys_em offset:0 atIndex:1];
                    [enc setBuffer:buf_ct_mat offset:0 atIndex:2];
                    [enc setBuffer:buf_ct_rho offset:0 atIndex:3];
                    [enc setBuffer:buf_block_maj offset:0 atIndex:4];
                    [enc setBuffer:buf_edep offset:0 atIndex:5];
                    [enc setBuffer:buf_ct_g offset:0 atIndex:6];
                    [enc setBuffer:buf_ct_e offset:0 atIndex:7];
                    [enc setBuffer:buf_ct_e_cnt offset:0 atIndex:8];
                    [enc setBuffer:buf_audit offset:0 atIndex:9];
                    [enc setBuffer:buf_diag offset:0 atIndex:10];
                    dispatch_1d(enc, pso_ct_g, ng_q);
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
            }
        };

        auto t_setup1 = std::chrono::steady_clock::now();
        auto t_gpu0 = std::chrono::steady_clock::now();

        uint64_t total_histories = 0;
        uint32_t batches_done = 0;

        for (uint32_t bi = 0; bi < loop_limit; ++bi) {
            // 1. Analytic TOPAS Beams
            for (int b = 0; b < static_cast<int>(hc.beams.size()); ++b) {
                uint64_t nh_batch = 0, off_base = 0;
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
                P.beam_idx = b;
                P.is_electron_beam = is_elec ? 1 : 0;

                if (is_ion) {
                    if (!hp.has_ion_physics) {
                        std::fprintf(stderr, "ERROR: Case requests ion particle_type=%u, but physics_tables.bin lacks v3 ion physics!\n",
                                     hc.beams[b].particle_type);
                        std::exit(1);
                    }
                    for (uint64_t off = 0; off < nh_batch; off += m4_chunk) {
                        uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(m4_chunk, nh_batch - off));
                        P.hist_offset = off_base + off;
                        P.count = cnt;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_ion];
                        [enc setBytes:&P length:sizeof(P) atIndex:0];
                        [enc setBuffer:buf_phys_ion offset:0 atIndex:1];
                        [enc setBuffer:buf_nuc_bank offset:0 atIndex:2];
                        [enc setBuffer:buf_ct_mat offset:0 atIndex:3];
                        [enc setBuffer:buf_ct_rho offset:0 atIndex:4];
                        [enc setBuffer:buf_edep offset:0 atIndex:5];
                        [enc setBuffer:buf_beams offset:0 atIndex:6];
                        [enc setBuffer:buf_magnets offset:0 atIndex:7];
                        [enc setBuffer:buf_audit offset:0 atIndex:8];
                        dispatch_1d(enc, pso_ion, cnt);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                } else {
                    uint64_t btag = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(b) << 48) ^ (off_base + 7331ULL);
                    for (uint64_t off = 0; off < nh_batch; off += m4_chunk) {
                        uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(m4_chunk, nh_batch - off));
                        *h_ct_e_cnt = 0;
                        *h_ct_g_cnt = 0;
                        P.hist_offset = off_base + off;
                        P.count = cnt;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        if (has_beamline) {
                            [enc setComputePipelineState:pso_bl_rt];
                            [enc setBytes:&P length:sizeof(P) atIndex:0];
                            [enc setBuffer:buf_phys_em offset:0 atIndex:1];
                            [enc setBuffer:buf_beams offset:0 atIndex:2];
                            [enc setBuffer:buf_bl_solids offset:0 atIndex:3];
                            [enc setBuffer:buf_bl_meta offset:0 atIndex:4];
                            [enc setBuffer:buf_magnets offset:0 atIndex:5];
                            [enc setBuffer:buf_ct_e offset:0 atIndex:6];
                            [enc setBuffer:buf_ct_e_cnt offset:0 atIndex:7];
                            [enc setBuffer:buf_ct_g offset:0 atIndex:8];
                            [enc setBuffer:buf_ct_g_cnt offset:0 atIndex:9];
                            [enc setBuffer:buf_audit offset:0 atIndex:10];
                            [enc setBuffer:buf_diag offset:0 atIndex:11];
                            [enc setAccelerationStructure:bl_accel atBufferIndex:12];
                            dispatch_1d(enc, pso_bl_rt, cnt);
                        } else {
                            [enc setComputePipelineState:pso_init_em];
                            [enc setBytes:&P length:sizeof(P) atIndex:0];
                            [enc setBuffer:buf_phys_em offset:0 atIndex:1];
                            [enc setBuffer:buf_beams offset:0 atIndex:2];
                            [enc setBuffer:buf_magnets offset:0 atIndex:3];
                            [enc setBuffer:buf_ct_e offset:0 atIndex:4];
                            [enc setBuffer:buf_ct_e_cnt offset:0 atIndex:5];
                            [enc setBuffer:buf_ct_g offset:0 atIndex:6];
                            [enc setBuffer:buf_ct_g_cnt offset:0 atIndex:7];
                            [enc setBuffer:buf_audit offset:0 atIndex:8];
                            [enc setBuffer:buf_diag offset:0 atIndex:9];
                            dispatch_1d(enc, pso_init_em, cnt);
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        drain_ct_shower(btag ^ (off << 16));
                    }
                }
            }

            // 2. TOPAS / IAEA Phase-Space sources
            for (uint32_t s = 0; s < static_cast<uint32_t>(dev_phsps.size()); ++s) {
                const auto& dp = dev_phsps[s];
                uint64_t d_stride = auto_stop ? 1ULL : static_cast<uint64_t>(n_batches_fixed);
                uint64_t b_rem = auto_stop ? 0ULL : static_cast<uint64_t>(bi);
                uint64_t reuse_cnt = auto_stop ? 1ULL : static_cast<uint64_t>(dp.multiple_use);

                auto run_phsp_species = [&](id<MTLBuffer> buf_p, uint64_t n_tot, bool is_e) {
                    if (!buf_p || n_tot <= b_rem) return;
                    uint64_t n_own = (n_tot - 1ULL - b_rem) / d_stride + 1ULL;
                    uint64_t work = n_own * reuse_cnt;
                    total_histories += work;
                    P.is_electron_beam = is_e ? 1 : 0;
                    P.n_own = n_own;
                    P.disjoint_stride = d_stride;
                    P.batch_rem = b_rem;
                    P.src_idx = s;
                    uint64_t ptag = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(s + (is_e ? 200u : 100u)) << 40) ^ bi;
                    for (uint64_t off = 0; off < work; off += m4_chunk) {
                        uint32_t cnt = static_cast<uint32_t>(std::min<uint64_t>(m4_chunk, work - off));
                        *h_ct_e_cnt = 0;
                        *h_ct_g_cnt = 0;
                        P.hist_offset = off;
                        P.count = cnt;
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:pso_phsp];
                        [enc setBytes:&P length:sizeof(P) atIndex:0];
                        [enc setBuffer:buf_p offset:0 atIndex:1];
                        [enc setBuffer:buf_ct_e offset:0 atIndex:2];
                        [enc setBuffer:buf_ct_e_cnt offset:0 atIndex:3];
                        [enc setBuffer:buf_ct_g offset:0 atIndex:4];
                        [enc setBuffer:buf_ct_g_cnt offset:0 atIndex:5];
                        [enc setBuffer:buf_audit offset:0 atIndex:6];
                        dispatch_1d(enc, pso_phsp, cnt);
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        drain_ct_shower(ptag ^ (off << 16));
                    }
                };
                run_phsp_species(dp.buf_photons, dp.n_photons, false);
                run_phsp_species(dp.buf_electrons, dp.n_electrons, true);
            }

            // 3. Double-precision Welford batch update directly on Apple Silicon zero-copy shared memory
            batches_done = bi + 1;
            const double inv_b = 1.0 / static_cast<double>(batches_done);
            for (size_t i = 0; i < n_voxels; ++i) {
                double x = static_cast<double>(h_batch_edep[i]);
                h_batch_edep[i] = 0.0f;
                double mu = mean_edep[i];
                double delta = x - mu;
                double new_mu = mu + delta * inv_b;
                mean_edep[i] = new_mu;
                m2_edep[i] += delta * (x - new_mu);
            }

            // Optional uncertainty-driven auto-stop
            if (auto_stop && batches_done >= 4) {
                double nb = static_cast<double>(batches_done);
                double var_fac = 1.0 / (nb * (nb - 1.0));
                float max_d = 0.0f;
                for (size_t i = 0; i < n_voxels; ++i) {
                    if (hc.density[i] < 0.05f || mean_edep[i] <= 0.0) continue;
                    float d = static_cast<float>((nb * mean_edep[i] * MEV_TO_JOULE) / (hc.density[i] * 1e-3 * voxel_vol_cm3));
                    if (d > max_d) max_d = d;
                }
                if (max_d > 0.0f) {
                    double sum_rel = 0.0; size_t cnt = 0;
                    float thr = 0.42f * max_d;
                    for (size_t i = 0; i < n_voxels; ++i) {
                        if (hc.density[i] < 0.05f || mean_edep[i] <= 0.0) continue;
                        float d = static_cast<float>((nb * mean_edep[i] * MEV_TO_JOULE) / (hc.density[i] * 1e-3 * voxel_vol_cm3));
                        if (d >= thr) {
                            sum_rel += std::sqrt(std::max(0.0, var_fac * m2_edep[i])) / mean_edep[i];
                            ++cnt;
                        }
                    }
                    if (cnt > 0) {
                        float mean_u = static_cast<float>(100.0 * sum_rel / static_cast<double>(cnt));
                        if (mean_u <= opts.target_uncert_pct) {
                            std::printf("Auto-stop reached at batch %u (%llu histories): mean >50%% dose uncertainty = %.3f%% <= %.3f%%\n",
                                        batches_done, static_cast<unsigned long long>(total_histories), mean_u, opts.target_uncert_pct);
                            break;
                        }
                    }
                }
            }
        }

        auto t_gpu1 = std::chrono::steady_clock::now();

        RunResult res;
        res.dose_gy.resize(n_voxels, 0.0f);
        res.std_gy.resize(n_voxels, 0.0f);
        res.total_histories = total_histories;
        res.batches_completed = batches_done;
        res.elapsed_gpu_sec = std::chrono::duration<double>(t_gpu1 - t_gpu0).count();
        res.elapsed_setup_sec = std::chrono::duration<double>(t_setup1 - t_setup0).count();

        const double nb = static_cast<double>(batches_done);
        for (size_t i = 0; i < n_voxels; ++i) {
            double mu = mean_edep[i];
            if (mu <= 0.0) continue;
            double e_tot = nb * mu;
            double e_std = (batches_done >= 2) ? std::sqrt(std::max(0.0, (nb / (nb - 1.0)) * m2_edep[i])) : 0.0;
            double mass_kg = std::max(static_cast<double>(hc.density[i]) * 1e-3 * static_cast<double>(voxel_vol_cm3), 1e-20);
            double scale = static_cast<double>(MEV_TO_JOULE) / mass_kg;
            res.dose_gy[i] = static_cast<float>(e_tot * scale);
            res.std_gy[i]  = static_cast<float>(e_std * scale);
        }

        // Energy conservation audit decode
        if (opts.enable_energy_audit) {
            const int64_t* raw = static_cast<const int64_t*>([buf_audit contents]);
            res.energy_audit.enabled = true;
            res.energy_audit.e_init_mev       = static_cast<double>(raw[AUDIT_INIT])       / AUDIT_SCALE;
            res.energy_audit.e_dep_ct_mev     = static_cast<double>(raw[AUDIT_DEP_CT])     / AUDIT_SCALE;
            res.energy_audit.e_dep_out_mev    = static_cast<double>(raw[AUDIT_DEP_OUT])    / AUDIT_SCALE;
            res.energy_audit.e_esc_mev        = static_cast<double>(raw[AUDIT_ESC])        / AUDIT_SCALE;
            res.energy_audit.e_mass_net_mev   = static_cast<double>(raw[AUDIT_MASS_NET])   / AUDIT_SCALE;
            res.energy_audit.e_nuc_gamma_mev  = static_cast<double>(raw[AUDIT_NUC_GAMMA])  / AUDIT_SCALE;
            res.energy_audit.e_nuc_q_neut_mev = static_cast<double>(raw[AUDIT_NUC_Q_NEUT]) / AUDIT_SCALE;
            res.energy_audit.e_dropped_mev    = static_cast<double>(raw[AUDIT_DROPPED])    / AUDIT_SCALE;

            double grid_j = 0.0;
            double vol_d = static_cast<double>(hc.hdr.dx_cm) * hc.hdr.dy_cm * hc.hdr.dz_cm;
            for (size_t i = 0; i < n_voxels; ++i) {
                grid_j += static_cast<double>(res.dose_gy[i]) * (static_cast<double>(hc.density[i]) * vol_d * 1e-3);
            }
            res.energy_audit.e_dep_ct_grid_mev = grid_j / static_cast<double>(MEV_TO_JOULE);
        }

        // Beamline diagnostics decode
        if (enable_bdiag) {
            const uint64_t* u = static_cast<const uint64_t*>([buf_diag contents]);
            const int64_t*  s = reinterpret_cast<const int64_t*>(u);
            auto& bd = res.beamline_diag;
            bd.enabled = true;
            bd.n_prim_launched = total_histories;
            bd.n_pipe_wall_hits = u[0];
            bd.n_enter_phantom_e = u[1];
            bd.n_enter_phantom_pos = u[2];
            bd.n_enter_phantom_g = u[3];
            bd.e_enter_phantom_e_mev   = static_cast<double>(s[4]) / AUDIT_SCALE;
            bd.e_enter_phantom_pos_mev = static_cast<double>(s[5]) / AUDIT_SCALE;
            bd.e_enter_phantom_g_mev   = static_cast<double>(s[6]) / AUDIT_SCALE;

            size_t sol_base = 7u + static_cast<size_t>(N_DIAG_PLANES) * 11u;
            bd.n_solid_entries.resize(static_cast<size_t>(P.n_solids));
            bd.n_solid_entries_hi.resize(static_cast<size_t>(P.n_solids));
            for (int si = 0; si < P.n_solids; ++si) {
                bd.n_solid_entries[si] = u[sol_base + si];
                bd.n_solid_entries_hi[si] = u[sol_base + P.n_solids + si];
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

            const double cx_mid = 0.5 * static_cast<double>(P.lx);
            const double cy_mid = 0.5 * static_cast<double>(P.ly);
            for (int k = 0; k < N_DIAG_PLANES; ++k) {
                size_t r = 7u + static_cast<size_t>(k) * 11u;
                double ne = static_cast<double>(s[r + 0]) / AUDIT_SCALE;
                double na = static_cast<double>(s[r + 5]) / AUDIT_SCALE;
                bd.z_ct_cm[k] = diag_z0_cm + static_cast<float>(k) * diag_dz_plane;
                bd.count_e[k] = ne;
                bd.count_e_all[k] = na;
                bd.count_g[k] = static_cast<double>(s[r + 10]) / AUDIT_SCALE;
                if (ne > 0.0) {
                    double mx = (static_cast<double>(s[r + 1]) / AUDIT_SCALE) / ne;
                    double my = (static_cast<double>(s[r + 3]) / AUDIT_SCALE) / ne;
                    double vx = std::max(0.0, (static_cast<double>(s[r + 2]) / AUDIT_SCALE) / ne - mx * mx);
                    double vy = std::max(0.0, (static_cast<double>(s[r + 4]) / AUDIT_SCALE) / ne - my * my);
                    bd.mean_x_cm[k] = mx - cx_mid;
                    bd.rms_x_cm[k] = std::sqrt(vx);
                    bd.mean_y_cm[k] = my - cy_mid;
                    bd.rms_y_cm[k] = std::sqrt(vy);
                }
                if (na > 0.0) {
                    double mxa = (static_cast<double>(s[r + 6]) / AUDIT_SCALE) / na;
                    double mya = (static_cast<double>(s[r + 8]) / AUDIT_SCALE) / na;
                    bd.rms_x_all_cm[k] = std::sqrt(std::max(0.0, (static_cast<double>(s[r + 7]) / AUDIT_SCALE) / na - mxa * mxa));
                    bd.rms_y_all_cm[k] = std::sqrt(std::max(0.0, (static_cast<double>(s[r + 9]) / AUDIT_SCALE) / na - mya * mya));
                }
            }
        }

        // AAPM TG-105 high-dose (>50% of 99.9th percentile) mean relative 1-sigma uncertainty (with Air phantom fallback)
        {
            std::vector<float> tissue_d;
            tissue_d.reserve(n_voxels / 10);
            float rho_cut = 0.05f;
            for (size_t i = 0; i < n_voxels; ++i) {
                if (hc.density[i] >= rho_cut && res.dose_gy[i] > 0.0f) tissue_d.push_back(res.dose_gy[i]);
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
                double sum_rel = 0.0; size_t cnt = 0;
                for (size_t i = 0; i < n_voxels; ++i) {
                    if (hc.density[i] >= rho_cut && res.dose_gy[i] >= thresh) {
                        sum_rel += static_cast<double>(res.std_gy[i]) / static_cast<double>(res.dose_gy[i]);
                        ++cnt;
                    }
                }
                if (cnt > 0) res.mean_rel_uncert_pct = static_cast<float>(100.0 * sum_rel / static_cast<double>(cnt));
            }
        }

        return res;
    }
}

} // namespace flashmc
