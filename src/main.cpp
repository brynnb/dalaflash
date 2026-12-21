#include "flashmc_engine.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

namespace {

template <typename T>
bool read_vec(std::ifstream& in, std::vector<T>& v, size_t count) {
    v.resize(count);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
    return static_cast<bool>(in);
}

bool load_physics(const std::string& path, flashmc::HostPhysics& hp) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.read(reinterpret_cast<char*>(&hp.hdr), sizeof(hp.hdr));
    if (!in || hp.hdr.magic != flashmc::PHYSICS_MAGIC ||
        (hp.hdr.version < 2u || hp.hdr.version > flashmc::MSC_PHYSICS_VERSION)) {
        std::fprintf(stderr, "ERROR: invalid physics table header in %s (version=%u)\n", path.c_str(), hp.hdr.version);
        return false;
    }
    size_t nm = hp.hdr.n_materials;
    size_t ne = hp.hdr.n_energy_bins;
    size_t nq = hp.hdr.n_q_bins;
    bool ok = read_vec(in, hp.mu_pe, nm * ne)
        && read_vec(in, hp.mu_comp, nm * ne)
        && read_vec(in, hp.mu_rayl, nm * ne)
        && read_vec(in, hp.mu_pair, nm * ne)
        && read_vec(in, hp.e_dedx_tot, nm * ne)
        && read_vec(in, hp.e_dedx_rad, nm * ne)
        && read_vec(in, hp.e_dedx_r, nm * ne)
        && read_vec(in, hp.e_sigma_ioni, nm * ne)
        && read_vec(in, hp.e_sigma_brem, nm * ne)
        && read_vec(in, hp.e_range, nm * ne)
        && read_vec(in, hp.e_inv_lambda1, nm * ne)
        && read_vec(in, hp.mat_x0_g_cm2, nm)
        && read_vec(in, hp.mat_zeff, nm)
        && read_vec(in, hp.mat_k_edge, nm)
        && read_vec(in, hp.sf_norm, nm * nq)
        && read_vec(in, hp.ff2_norm, nm * nq);
    if (!ok) return false;

    hp.has_ion_physics = false;
    if (hp.hdr.version >= 3u) {
        in.read(reinterpret_cast<char*>(&hp.ion_hdr), sizeof(hp.ion_hdr));
        if (!in) return false;
        size_t ns = hp.ion_hdr.n_species;
        size_t nie = hp.ion_hdr.n_energy_bins;
        size_t ncat = hp.ion_hdr.n_nuc_cat;
        size_t nne = hp.ion_hdr.n_nuc_e_bins;
        size_t nout = hp.ion_hdr.n_nuc_outcomes;
        bool ion_ok = read_vec(in, hp.ion_mass_mev, ns)
            && read_vec(in, hp.ion_charge, ns)
            && read_vec(in, hp.ion_nucleons, ns)
            && read_vec(in, hp.mat_ne_per_g, nm)
            && read_vec(in, hp.mat_nuc_cat_w, nm * ncat)
            && read_vec(in, hp.ion_dedx, ns * nm * nie)
            && read_vec(in, hp.ion_range, ns * nm * nie)
            && read_vec(in, hp.ion_inv_lambda1, ns * nm * nie)
            && read_vec(in, hp.ion_sigma_inel, ns * nm * nie)
            && read_vec(in, hp.ion_sigma_el, ns * nm * nie)
            && read_vec(in, hp.nuc_bank, ns * ncat * nne * nout);
        if (!ion_ok) return false;
        hp.has_ion_physics = true;
    }

    hp.has_sbq1 = false;
    hp.has_msc1 = false;
    hp.msc_separator_mev_c = 0.0f;

    const size_t offset = nm * ne;
    if (hp.hdr.version >= flashmc::SB_PHYSICS_VERSION) {
        // Common GPU layout for HIP and Metal: event rates occupy [0..offset),
        // followed by 257 cut-conditioned Seltzer-Berger log-energy-fraction quantiles per (mat, E).
        char sig[4];
        uint32_t stride = 0;
        in.read(sig, 4);
        in.read(reinterpret_cast<char*>(&stride), sizeof(stride));
        if (!in || std::memcmp(sig, "SBQ1", 4) != 0 || stride != 257u ||
            ne < 2 || !(hp.hdr.delta_cut_mev > 0.0f)) {
            std::fprintf(stderr, "ERROR: invalid SBQ1 block in %s\n", path.c_str());
            return false;
        }
        auto& b = hp.e_sigma_brem;
        b.resize(offset * (1u + stride));
        in.read(reinterpret_cast<char*>(b.data() + offset), static_cast<std::streamsize>(offset * stride * sizeof(float)));
        if (!in) return false;
        for (size_t i = offset; i < b.size(); i += stride) {
            if (!std::isfinite(b[i]) || b[i] != 0.0f || !std::isfinite(b[i + stride - 1u]) || b[i + stride - 1u] != 1.0f) {
                std::fprintf(stderr, "ERROR: invalid SBQ1 quantile endpoints in %s\n", path.c_str());
                return false;
            }
            for (size_t j = 1; j < stride; ++j) {
                if (!std::isfinite(b[i + j]) || !(b[i + j] >= b[i + j - 1u])) {
                    std::fprintf(stderr, "ERROR: non-monotone or non-finite SBQ1 quantile in %s\n", path.c_str());
                    return false;
                }
            }
        }
        hp.has_sbq1 = true;
    }

    if (hp.hdr.version >= flashmc::MSC_PHYSICS_VERSION) {
        char sig[4];
        uint32_t pitch = 0;
        float separator = 0.0f;
        in.read(sig, 4);
        in.read(reinterpret_cast<char*>(&pitch), sizeof(pitch));
        in.read(reinterpret_cast<char*>(&separator), sizeof(separator));
        if (!in || std::memcmp(sig, "MSC1", 4) != 0 || pitch != 133u ||
            !(separator > 0.0f) || !std::isfinite(separator)) {
            std::fprintf(stderr, "ERROR: invalid MSC1 block header in %s\n", path.c_str());
            return false;
        }
        auto& m = hp.e_inv_lambda1;
        m.resize(offset * (1u + pitch));
        in.read(reinterpret_cast<char*>(m.data() + offset), static_cast<std::streamsize>(offset * pitch * sizeof(float)));
        if (!in) return false;
        for (size_t i = 0; i < offset; ++i) {
            const float* r = m.data() + offset + i * pitch;
            for (size_t j = 0; j < pitch; ++j) {
                if (!std::isfinite(r[j]) || (j < 4u && r[j] < 0.0f) ||
                    (j > 4u && r[j] < r[j - 1u])) {
                    std::fprintf(stderr, "ERROR: invalid MSC1 table entry in %s\n", path.c_str());
                    return false;
                }
            }
            if (!(r[0] > 0.0f) || r[1] + r[3] > 1.00001f * r[0] ||
                r[4] < -80.0f || r[pitch - 1u] > 0.693148f) {
                std::fprintf(stderr, "ERROR: inconsistent MSC1 row in %s\n", path.c_str());
                return false;
            }
            m[i] = r[0]; // complete first transport moment for step control & condensed-only paths
        }
        hp.has_msc1 = true;
        hp.msc_separator_mev_c = separator;
    }

    if (in.peek() != std::char_traits<char>::eof()) {
        std::fprintf(stderr, "ERROR: unexpected trailing bytes in physics table %s (version=%u)\n", path.c_str(), hp.hdr.version);
        return false;
    }
    if (hp.has_msc1) {
        std::printf("Scattering: MSC1, separator %.5g MeV/c\n", hp.msc_separator_mev_c);
    }
    if (hp.has_sbq1) {
        std::printf("Bremsstrahlung: SBQ1 conditional spectra, %zu materials, 257 quantiles\n", nm);
    }
    return true;
}

bool load_case(const std::string& path, flashmc::HostCase& hc) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    in.read(reinterpret_cast<char*>(&hc.hdr), sizeof(hc.hdr));
    if (!in || hc.hdr.magic != flashmc::CASE_MAGIC ||
        (hc.hdr.version < 1u || hc.hdr.version > flashmc::CASE_VERSION)) {
        std::fprintf(stderr, "ERROR: invalid case header in %s (version=%u)\n", path.c_str(), hc.hdr.version);
        return false;
    }
    size_t n_vox = static_cast<size_t>(hc.hdr.nx) * hc.hdr.ny * hc.hdr.nz;
    if (!read_vec(in, hc.beams, hc.hdr.n_beams)) return false;
    if (hc.hdr.version >= 2u && hc.hdr.n_phsp_sources > 0) {
        if (!read_vec(in, hc.phsp_sources, hc.hdr.n_phsp_sources)) return false;
    } else {
        hc.phsp_sources.clear();
    }
    if (!read_vec(in, hc.mat_id, n_vox) || !read_vec(in, hc.density, n_vox)) return false;

    hc.beamline = flashmc::HostBeamline{};
    if (hc.hdr.version >= 3u) {
        in.read(reinterpret_cast<char*>(&hc.beamline.hdr), sizeof(hc.beamline.hdr));
        if (!in) return false;
        if (hc.beamline.hdr.n_triangles > 0) {
            if (!read_vec(in, hc.beamline.solids, hc.beamline.hdr.n_solids)) return false;
            if (!read_vec(in, hc.beamline.vertices, static_cast<size_t>(hc.beamline.hdr.n_vertices) * 3)) return false;
            if (!read_vec(in, hc.beamline.indices, static_cast<size_t>(hc.beamline.hdr.n_triangles) * 3)) return false;
            if (!read_vec(in, hc.beamline.tri_meta, hc.beamline.hdr.n_triangles)) return false;
        }
    }
    if (hc.hdr.version >= 4u) {
        in.read(reinterpret_cast<char*>(&hc.beamline.mag_hdr), sizeof(hc.beamline.mag_hdr));
        if (!in) return false;
        if (hc.beamline.mag_hdr.n_magnets > 0) {
            if (!read_vec(in, hc.beamline.magnets, hc.beamline.mag_hdr.n_magnets)) return false;
        }
    }
    return true;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --case <case.bin> --physics <physics_tables.bin> --out <dose.bin>\n"
        "          [--histories-per-beam N] [--phsp-multiple-use M] [--batches B]\n"
        "          [--target-uncert-pct U] [--max-batches M] [--seed S]\n"
        "          [--electron-transport 0|1] [--ecut-kev 5.0] [--energy-audit] [--beamline-diag <out.csv>]\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string case_path, physics_path, out_path;
    flashmc::RunOptions opts{};
    float e_cut_kev = 5.0f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--case" && i + 1 < argc) case_path = argv[++i];
        else if (a == "--physics" && i + 1 < argc) physics_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--histories-per-beam" && i + 1 < argc) opts.override_histories_per_beam = std::stoull(argv[++i]);
        else if (a == "--phsp-multiple-use" && i + 1 < argc) opts.override_phsp_multiple_use = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--batches" && i + 1 < argc) opts.n_batches = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--target-uncert-pct" && i + 1 < argc) opts.target_uncert_pct = std::stof(argv[++i]);
        else if (a == "--max-batches" && i + 1 < argc) opts.max_batches = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) opts.seed_override = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--electron-transport" && i + 1 < argc) opts.enable_electron_transport = (std::stoi(argv[++i]) != 0);
        else if (a == "--ecut-kev" && i + 1 < argc) e_cut_kev = std::stof(argv[++i]);
        else if (a == "--energy-audit") opts.enable_energy_audit = true;
        else if (a == "--beamline-diag" && i + 1 < argc) opts.beamline_diag_csv = argv[++i];
        else {
            print_usage(argv[0]);
            return 1;
        }
    }
    opts.e_cut_mev = e_cut_kev * 1e-3f;

    if (case_path.empty() || physics_path.empty() || out_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();

    flashmc::HostPhysics hp;
    if (!load_physics(physics_path, hp)) {
        std::fprintf(stderr, "ERROR: Failed to load physics tables: %s\n", physics_path.c_str());
        return 1;
    }
    flashmc::HostCase hc;
    if (!load_case(case_path, hc)) {
        std::fprintf(stderr, "ERROR: Failed to load case: %s\n", case_path.c_str());
        return 1;
    }

    std::vector<flashmc::LoadedPhsp> phsp_data;
    phsp_data.reserve(hc.phsp_sources.size());
    for (const auto& ps : hc.phsp_sources) {
        flashmc::LoadedPhsp lp;
        if (!flashmc::load_topas_phsp(ps, lp)) {
            return 1;
        }
        phsp_data.push_back(std::move(lp));
    }

    std::printf("Loaded case: %ux%ux%u voxels (%.3fx%.3fx%.3f mm), %zu beams, %zu phase-space sources, %u beamline solids (%u tris), %u magnets, electron_transport=%s (ecut=%.1f keV), batches=%u\n",
                hc.hdr.nx, hc.hdr.ny, hc.hdr.nz,
                hc.hdr.dx_cm * 10.0f, hc.hdr.dy_cm * 10.0f, hc.hdr.dz_cm * 10.0f,
                hc.beams.size(), hc.phsp_sources.size(),
                hc.beamline.hdr.n_solids, hc.beamline.hdr.n_triangles,
                hc.beamline.mag_hdr.n_magnets,
                opts.enable_electron_transport ? "ON" : "OFF (local kerma)", e_cut_kev, opts.n_batches);

    auto res = flashmc::run_gpu_simulation(hc, hp, phsp_data, opts);

    auto t1 = std::chrono::steady_clock::now();
    double total_sec = std::chrono::duration<double>(t1 - t0).count();

    float max_dose = 0.0f;
    double sum_dose = 0.0;
    size_t nonzero = 0;
    for (float d : res.dose_gy) {
        if (d > 0.0f) {
            ++nonzero;
            sum_dose += d;
            if (d > max_dose) max_dose = d;
        }
    }

    std::printf("GPU transport done: %llu histories (%u batches) in %.4f s (%.2f M histories/sec) | setup=%.3f s, total=%.3f s\n",
                static_cast<unsigned long long>(res.total_histories),
                res.batches_completed,
                res.elapsed_gpu_sec,
                (static_cast<double>(res.total_histories) / res.elapsed_gpu_sec) * 1e-6,
                res.elapsed_setup_sec,
                total_sec);
    std::printf("Dose stats: nonzero=%zu, max=%.6e Gy, sum=%.6f Gy | high-dose (>50%%) mean 1-sigma uncert=%.3f%%\n",
                nonzero, max_dose, sum_dose, res.mean_rel_uncert_pct);

    if (res.energy_audit.enabled) {
        const auto& ea = res.energy_audit;
        double e_acc = ea.e_dep_ct_mev + ea.e_dep_out_mev + ea.e_esc_mev
                     + ea.e_mass_net_mev + ea.e_nuc_gamma_mev + ea.e_nuc_q_neut_mev + ea.e_dropped_mev;
        double inv_init = (ea.e_init_mev > 0.0) ? (100.0 / ea.e_init_mev) : 0.0;
        double resid_mev = e_acc - ea.e_init_mev;
        double resid_pct = resid_mev * inv_init;
        double grid_diff_pct = (ea.e_dep_ct_mev > 0.0)
            ? (100.0 * (ea.e_dep_ct_grid_mev - ea.e_dep_ct_mev) / ea.e_dep_ct_mev) : 0.0;
        std::printf("Energy conservation audit:\n");
        std::printf("  Initial kinetic energy : %15.4f MeV (100.0000%%)\n", ea.e_init_mev);
        std::printf("  Deposited in CT/phantom: %15.4f MeV (%8.4f%%) [grid dose cross-check: %15.4f MeV, diff=%+.5f%%]\n",
                    ea.e_dep_ct_mev, ea.e_dep_ct_mev * inv_init, ea.e_dep_ct_grid_mev, grid_diff_pct);
        std::printf("  Deposited outside CT   : %15.4f MeV (%8.4f%%)\n", ea.e_dep_out_mev, ea.e_dep_out_mev * inv_init);
        std::printf("  Escaping kinetic energy: %15.4f MeV (%8.4f%%)\n", ea.e_esc_mev, ea.e_esc_mev * inv_init);
        std::printf("  Net rest-mass (pair/e+): %+15.4f MeV (%+8.4f%%)\n", ea.e_mass_net_mev, ea.e_mass_net_mev * inv_init);
        std::printf("  Nuclear prompt gammas  : %15.4f MeV (%8.4f%%) [untracked]\n", ea.e_nuc_gamma_mev, ea.e_nuc_gamma_mev * inv_init);
        std::printf("  Nuclear neutrons + Q   : %15.4f MeV (%8.4f%%) [untracked]\n", ea.e_nuc_q_neut_mev, ea.e_nuc_q_neut_mev * inv_init);
        std::printf("  Dropped / overflow     : %15.4f MeV (%8.4f%%)\n", ea.e_dropped_mev, ea.e_dropped_mev * inv_init);
        std::printf("  Closure residual       : %+15.4f MeV (%+.6f%%, %+.2f ppm)\n",
                    resid_mev, resid_pct, resid_pct * 1e4);
    }

    if (res.beamline_diag.enabled) {
        const auto& bd = res.beamline_diag;
        double inv_p = (bd.n_prim_launched > 0) ? (100.0 / static_cast<double>(bd.n_prim_launched)) : 0.0;
        std::printf("Beamline transmission & pipe-loss diagnostics:\n");
        std::printf("  Primary histories launched : %llu\n", static_cast<unsigned long long>(bd.n_prim_launched));
        std::printf("  Dense wall entries (e-/e+) : %llu (%.3f%% of primaries)\n",
                    static_cast<unsigned long long>(bd.n_pipe_wall_hits),
                    static_cast<double>(bd.n_pipe_wall_hits) * inv_p);
        std::printf("  Entered phantom e-         : %llu (%.3f%% of primaries, mean E = %.2f MeV)\n",
                    static_cast<unsigned long long>(bd.n_enter_phantom_e),
                    static_cast<double>(bd.n_enter_phantom_e) * inv_p,
                    (bd.n_enter_phantom_e > 0) ? (bd.e_enter_phantom_e_mev / static_cast<double>(bd.n_enter_phantom_e)) : 0.0);
        std::printf("  Entered phantom e+         : %llu (%.3f%% of primaries, mean E = %.2f MeV)\n",
                    static_cast<unsigned long long>(bd.n_enter_phantom_pos),
                    static_cast<double>(bd.n_enter_phantom_pos) * inv_p,
                    (bd.n_enter_phantom_pos > 0) ? (bd.e_enter_phantom_pos_mev / static_cast<double>(bd.n_enter_phantom_pos)) : 0.0);
        std::printf("  Entered phantom gamma      : %llu (%.3f%% of primaries, mean E = %.2f MeV)\n",
                    static_cast<unsigned long long>(bd.n_enter_phantom_g),
                    static_cast<double>(bd.n_enter_phantom_g) * inv_p,
                    (bd.n_enter_phantom_g > 0) ? (bd.e_enter_phantom_g_mev / static_cast<double>(bd.n_enter_phantom_g)) : 0.0);
        for (size_t s = 0; s < bd.n_solid_entries.size(); ++s) {
            if (bd.n_solid_entries[s] > 0 && hc.beamline.solids[s].density_g_cm3 >= 1.0f) {
                uint64_t hi = (s < bd.n_solid_entries_hi.size()) ? bd.n_solid_entries_hi[s] : 0ULL;
                std::printf("    Solid[%2zu] (rho=%.2f): %llu hi-E hits (%.3f%%), %llu total entries\n",
                            s, hc.beamline.solids[s].density_g_cm3,
                            static_cast<unsigned long long>(hi),
                            static_cast<double>(hi) * inv_p,
                            static_cast<unsigned long long>(bd.n_solid_entries[s]));
            }
        }
        if (!opts.beamline_diag_csv.empty()) {
            std::ofstream csv(opts.beamline_diag_csv);
            if (csv) {
                csv << "z_ct_cm,count_e,mean_x_cm,rms_x_cm,mean_y_cm,rms_y_cm,count_e_all,rms_x_all_cm,rms_y_all_cm,count_g\n";
                for (size_t k = 0; k < bd.z_ct_cm.size(); ++k) {
                    char buf[320];
                    std::snprintf(buf, sizeof(buf), "%.4f,%.1f,%.6f,%.6f,%.6f,%.6f,%.1f,%.6f,%.6f,%.1f\n",
                                  bd.z_ct_cm[k], bd.count_e[k],
                                  bd.mean_x_cm[k], bd.rms_x_cm[k],
                                  bd.mean_y_cm[k], bd.rms_y_cm[k],
                                  bd.count_e_all[k], bd.rms_x_all_cm[k], bd.rms_y_all_cm[k],
                                  bd.count_g[k]);
                    csv << buf;
                }
                std::printf("  Wrote beamline RMS envelope CSV -> %s (%zu planes)\n",
                            opts.beamline_diag_csv.c_str(), bd.z_ct_cm.size());
            }
        }
    }

    flashmc::DoseHeader dh{};
    dh.magic = flashmc::DOSE_MAGIC;
    dh.version = flashmc::DOSE_VERSION;
    dh.nx = hc.hdr.nx;
    dh.ny = hc.hdr.ny;
    dh.nz = hc.hdr.nz;
    dh.dx_cm = hc.hdr.dx_cm;
    dh.dy_cm = hc.hdr.dy_cm;
    dh.dz_cm = hc.hdr.dz_cm;
    dh.total_histories = res.total_histories;
    dh.elapsed_gpu_sec = res.elapsed_gpu_sec;
    dh.elapsed_total_sec = total_sec;
    dh.n_batches = res.batches_completed;
    dh.mean_rel_uncert_pct = res.mean_rel_uncert_pct;

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::fprintf(stderr, "ERROR: Failed to open output file %s\n", out_path.c_str());
        return 1;
    }
    out.write(reinterpret_cast<const char*>(&dh), sizeof(dh));
    out.write(reinterpret_cast<const char*>(res.dose_gy.data()),
              static_cast<std::streamsize>(res.dose_gy.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(res.std_gy.data()),
              static_cast<std::streamsize>(res.std_gy.size() * sizeof(float)));
    out.close();
    return 0;
}
