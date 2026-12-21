// Native C++ TOPAS / IAEA Phase-Space reader matching OpenTOPAS 4.2.3 TsSourcePhaseSpace.cc:
//   - TOPAS ASCII Phase Space (.header + .phsp)
//   - TOPAS Binary Phase Space (.header + .phsp)
//   - TOPAS Limited / Varian IAEA Phase Space (.header/.IAEAheader + .phsp/.IAEAphsp)
// Transforms all loaded particles into CT-grid coordinates and partitions them by species
// (photons vs. electrons/positrons) for zero-divergence GPU wavefront execution.

#include "flashmc_engine.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace flashmc {

namespace {

std::string strip_suffix(const std::string& s, const std::string& suf) {
    if (s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0) {
        return s.substr(0, s.size() - suf.size());
    }
    return s;
}

std::string trim_cr(std::string s) {
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ' || s.back() == '\t')) {
        s.pop_back();
    }
    return s;
}

} // namespace

bool load_topas_phsp(const PhspSourceSpec& spec, LoadedPhsp& out) {
    out = LoadedPhsp{};
    out.multiple_use = (spec.multiple_use > 0) ? spec.multiple_use : 1u;

    std::string raw_prefix(spec.file_prefix, strnlen(spec.file_prefix, MAX_PHSP_PATH));
    std::string prefix = strip_suffix(strip_suffix(strip_suffix(strip_suffix(
        raw_prefix, ".phsp"), ".header"), ".IAEAphsp"), ".IAEAheader");

    std::string hdr_path = prefix + ".header";
    std::string dat_path = prefix + ".phsp";
    {
        std::ifstream test(hdr_path);
        if (!test.good()) {
            hdr_path = prefix + ".IAEAheader";
            dat_path = prefix + ".IAEAphsp";
        }
    }

    std::ifstream hf(hdr_path);
    if (!hf) {
        std::fprintf(stderr, "ERROR: Cannot open phase space header: %s\n", hdr_path.c_str());
        return false;
    }

    bool is_binary = false;
    bool is_limited = false;
    bool limited_has_z = true;
    bool limited_has_weight = true;
    int record_length = 0;
    uint64_t orig_histories = 0;
    uint64_t nonempty_histories = 0;
    uint64_t header_particles = 0;

    // First pass: check if Limited / IAEA format
    bool has_rec = false, has_orig = false, has_part = false;
    std::string line;
    while (std::getline(hf, line)) {
        line = trim_cr(line);
        if (line.find("$RECORD_LENGTH:") != std::string::npos) {
            if (std::getline(hf, line)) {
                std::istringstream iss(line);
                iss >> record_length;
                has_rec = true;
            }
        } else if (line.find("$ORIG_HISTORIES:") != std::string::npos) {
            if (std::getline(hf, line)) {
                std::istringstream iss(line);
                iss >> orig_histories;
                has_orig = true;
            }
        } else if (line.find("$PARTICLES:") != std::string::npos) {
            if (std::getline(hf, line)) {
                std::istringstream iss(line);
                iss >> header_particles;
                has_part = true;
            }
        } else if (line.find("Z is stored") != std::string::npos && line.find('0') != std::string::npos) {
            limited_has_z = false;
        } else if (line.find("Weight is stored") != std::string::npos && line.find('0') != std::string::npos) {
            limited_has_weight = false;
        }
    }
    hf.close();

    if (has_rec && has_orig && has_part) {
        is_limited = true;
        nonempty_histories = orig_histories;
    } else {
        hf.open(hdr_path);
        std::string l1, l2, l3, l4, l5, l6;
        std::getline(hf, l1); l1 = trim_cr(l1);
        if (l1 == "TOPAS Binary Phase Space") {
            is_binary = true;
        } else if (l1 == "TOPAS ASCII Phase Space") {
            is_binary = false;
        } else {
            std::fprintf(stderr, "ERROR: Unrecognized phase-space header first line in %s: '%s'\n",
                         hdr_path.c_str(), l1.c_str());
            return false;
        }
        std::getline(hf, l2);
        std::getline(hf, l3); l3 = trim_cr(l3);
        std::getline(hf, l4); l4 = trim_cr(l4);
        std::getline(hf, l5); l5 = trim_cr(l5);
        if (l3.rfind("Number of Original Histories:", 0) == 0) {
            std::istringstream(l3.substr(29)) >> orig_histories;
        }
        if (l4.rfind("Number of Original Histories that Reached Phase Space:", 0) == 0) {
            std::istringstream(l4.substr(54)) >> nonempty_histories;
        }
        if (l5.rfind("Number of Scored Particles:", 0) == 0) {
            std::istringstream(l5.substr(27)) >> header_particles;
        }
        if (is_binary) {
            std::getline(hf, l6); l6 = trim_cr(l6);
            if (l6.rfind("Number of Bytes per Particle:", 0) == 0) {
                std::istringstream(l6.substr(29)) >> record_length;
            }
        }
        hf.close();
    }

    out.header_orig_histories = orig_histories;
    out.header_nonempty_histories = nonempty_histories;

    std::ifstream df(dat_path, (is_binary || is_limited) ? std::ios::binary : std::ios::in);
    if (!df) {
        std::fprintf(stderr, "ERROR: Cannot open phase space data file: %s\n", dat_path.c_str());
        return false;
    }

    if (header_particles > 0) {
        out.photons.reserve(header_particles / 2 + 1024);
        out.electrons.reserve(header_particles / 2 + 1024);
    }

    const float* R = spec.rot_src_to_ct;
    const float* O = spec.origin_ct_cm;

    auto emit_particle = [&](float lx, float ly, float lz,
                             float dx, float dy, float e_mev, float weight,
                             int pdg, bool cos_z_neg) {
        if (weight < 0.0f) {
            // OpenTOPAS empty-history marker
            return;
        }
        if (e_mev <= 0.0f) {
            return;
        }

        // Exact OpenTOPAS TsSourcePhaseSpace.cc scaling, dz recovery & axis inversion
        lx *= spec.scale_pos[0];
        ly *= spec.scale_pos[1];
        lz *= spec.scale_pos[2];

        double z2 = 1.0 - static_cast<double>(dx) * dx - static_cast<double>(dy) * dy;
        double dz = (z2 > 0.0) ? std::sqrt(z2) : 0.0;
        if (cos_z_neg) dz = -dz;
        if (dz == 0.0) dz = cos_z_neg ? -1e-12 : 1e-12;

        if (spec.invert_axis[0]) { lx = -lx; dx = -dx; }
        if (spec.invert_axis[1]) { ly = -ly; dy = -dy; }
        if (spec.invert_axis[2]) { lz = -lz; dz = -dz; }

        // Transform from phase-space component local frame to CT-grid coordinates
        float px = R[0] * lx + R[1] * ly + R[2] * lz + O[0];
        float py = R[3] * lx + R[4] * ly + R[5] * lz + O[1];
        float pz = R[6] * lx + R[7] * ly + R[8] * lz + O[2];

        float dxf = dx, dyf = dy, dzf = static_cast<float>(dz);
        float ux = R[0] * dxf + R[1] * dyf + R[2] * dzf;
        float uy = R[3] * dxf + R[4] * dyf + R[5] * dzf;
        float uz = R[6] * dxf + R[7] * dyf + R[8] * dzf;
        float ulen = std::sqrt(ux * ux + uy * uy + uz * uz);
        if (ulen > 1e-12f) {
            ux /= ulen; uy /= ulen; uz /= ulen;
        }

        out.total_particles_read++;
        if (pdg == 22) {
            out.photons.push_back(PhspParticle{px, py, pz, ux, uy, uz, e_mev, weight});
        } else if (pdg == 11) {
            out.electrons.push_back(PhspParticle{px, py, pz, ux, uy, uz, e_mev, weight});
        } else if (pdg == -11) {
            // Negative weight_tag marks positron (true weight = -weight_tag)
            out.electrons.push_back(PhspParticle{px, py, pz, ux, uy, uz, e_mev, -weight});
        } else {
            out.skipped_unsupported++;
        }
    };

    if (is_limited) {
        if (record_length <= 0) {
            std::fprintf(stderr, "ERROR: Invalid $RECORD_LENGTH (%d) in %s\n", record_length, hdr_path.c_str());
            return false;
        }
        std::vector<char> rec(static_cast<size_t>(record_length));
        while (df.read(rec.data(), record_length)) {
            size_t off = 0;
            int8_t ccode = static_cast<int8_t>(rec[off]); off += 1;
            bool cos_z_neg = (ccode < 0);
            int code = std::abs(static_cast<int>(ccode));

            float ce = 0.0f, px = 0.0f, py = 0.0f, pz = 0.0f, dx = 0.0f, dy = 0.0f, w = 1.0f;
            std::memcpy(&ce, rec.data() + off, 4); off += 4;
            float e_mev = std::fabs(ce);
            std::memcpy(&px, rec.data() + off, 4); off += 4;
            std::memcpy(&py, rec.data() + off, 4); off += 4;
            if (limited_has_z) { std::memcpy(&pz, rec.data() + off, 4); off += 4; }
            std::memcpy(&dx, rec.data() + off, 4); off += 4;
            std::memcpy(&dy, rec.data() + off, 4); off += 4;
            if (limited_has_weight) { std::memcpy(&w, rec.data() + off, 4); off += 4; }

            int pdg = 0;
            switch (code) {
                case 1: pdg = 22; break;
                case 2: pdg = 11; break;
                case 3: pdg = -11; break;
                case 4: pdg = 2112; break;
                case 5: pdg = 2212; break;
                default: pdg = 0; break;
            }
            emit_particle(px, py, pz, dx, dy, e_mev, w, pdg, cos_z_neg);
        }
    } else if (is_binary) {
        if (record_length < 34) {
            std::fprintf(stderr, "ERROR: Invalid binary record length (%d) in %s\n", record_length, hdr_path.c_str());
            return false;
        }
        std::vector<char> rec(static_cast<size_t>(record_length));
        while (df.read(rec.data(), record_length)) {
            float px, py, pz, dx, dy, e_mev, w;
            int32_t pdg;
            uint8_t cos_z_neg, is_new_hist;
            std::memcpy(&px, rec.data() + 0, 4);
            std::memcpy(&py, rec.data() + 4, 4);
            std::memcpy(&pz, rec.data() + 8, 4);
            std::memcpy(&dx, rec.data() + 12, 4);
            std::memcpy(&dy, rec.data() + 16, 4);
            std::memcpy(&e_mev, rec.data() + 20, 4);
            std::memcpy(&w, rec.data() + 24, 4);
            std::memcpy(&pdg, rec.data() + 28, 4);
            std::memcpy(&cos_z_neg, rec.data() + 32, 1);
            std::memcpy(&is_new_hist, rec.data() + 33, 1);
            (void)is_new_hist;
            emit_particle(px, py, pz, dx, dy, e_mev, w, pdg, cos_z_neg != 0);
        }
    } else {
        // TOPAS ASCII Phase Space
        while (std::getline(df, line)) {
            if (line.empty()) continue;
            float px = 0, py = 0, pz = 0, dx = 0, dy = 0, e_mev = 0, w = 1;
            int pdg = 0, cos_z_neg = 0, is_new_hist = 0;
            std::istringstream iss(line);
            if (!(iss >> px >> py >> pz >> dx >> dy >> e_mev >> w >> pdg >> cos_z_neg >> is_new_hist)) {
                continue;
            }
            (void)is_new_hist;
            emit_particle(px, py, pz, dx, dy, e_mev, w, pdg, cos_z_neg != 0);
        }
    }

    std::printf("Loaded %s phase space '%s': %zu photons, %zu e-/e+ (skipped=%llu, orig_hist=%llu, reuse=%ux)\n",
                is_limited ? "IAEA/Limited" : (is_binary ? "TOPAS Binary" : "TOPAS ASCII"),
                dat_path.c_str(),
                out.photons.size(),
                out.electrons.size(),
                static_cast<unsigned long long>(out.skipped_unsupported),
                static_cast<unsigned long long>(out.header_orig_histories),
                out.multiple_use);

    if (out.skipped_unsupported > 0 && !spec.ignore_unsupported) {
        std::fprintf(stderr,
                     "WARNING: %llu non-EM particles (e.g. neutrons/protons) skipped in phase space '%s'.\n",
                     static_cast<unsigned long long>(out.skipped_unsupported), dat_path.c_str());
    }
    return true;
}

} // namespace flashmc
