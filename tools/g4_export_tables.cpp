// Exports exact Geant4 11.3.2 (G4EmStandardPhysics_option4) mass cross sections,
// electron stopping powers, CSDA ranges, transport mean free paths, and G4EMLOW
// atomic scattering functions S(q) & form factors F(q)^2 for Schneider CT materials
// (plus Air and Water) into a compact binary file for the GPU engine.

#include "flashmc_types.hpp"

#include "G4EmCalculator.hh"
#include "G4EmParameters.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4DecayPhysics.hh"
#include "G4HadronElasticPhysicsHP.hh"
#include "G4HadronPhysicsQGSP_BIC_HP.hh"
#include "G4IonBinaryCascadePhysics.hh"
#include "G4HadronicProcess.hh"
#include "G4HadronicProcessStore.hh"
#include "G4HadronicInteraction.hh"
#include "G4HadProjectile.hh"
#include "G4HadFinalState.hh"
#include "G4Nucleus.hh"
#include "G4DynamicParticle.hh"
#include "G4Electron.hh"
#include "G4Gamma.hh"
#include "G4Proton.hh"
#include "G4Deuteron.hh"
#include "G4Alpha.hh"
#include "G4GenericIon.hh"
#include "G4IonTable.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4ParticleTable.hh"
#include "G4PhysicsListHelper.hh"
#include "G4ProcessManager.hh"
#include "G4ProcessVector.hh"
#include "G4RunManagerFactory.hh"
#include "G4VMultipleScattering.hh"
#include "G4VEmModel.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4SystemOfUnits.hh"
#include "G4PhysicalConstants.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4Box.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "Randomize.hh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct MaterialDef {
    std::string name;
    std::string nist_name; // non-empty -> look up directly via G4NistManager::FindOrBuildMaterial
    double ref_density_g_cm3 = 1.0;
    std::vector<std::pair<std::string, double>> elem_weights;
};

struct ElemTable {
    std::vector<double> x;
    std::vector<double> y;
};

double interp_linear(const ElemTable& t, double xv) {
    if (t.x.empty()) return 0.0;
    if (xv <= t.x.front()) return t.y.front();
    if (xv >= t.x.back()) return t.y.back();
    auto it = std::upper_bound(t.x.begin(), t.x.end(), xv);
    size_t idx = static_cast<size_t>(it - t.x.begin());
    if (idx == 0) return t.y[0];
    double x0 = t.x[idx - 1], x1 = t.x[idx];
    double y0 = t.y[idx - 1], y1 = t.y[idx];
    double frac = (x1 > x0) ? (xv - x0) / (x1 - x0) : 0.0;
    return y0 + frac * (y1 - y0);
}

ElemTable load_g4_two_col(const std::string& path, bool has_two_header_lines) {
    ElemTable t;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "WARNING: Could not open " << path << "\n";
        return t;
    }
    std::string line;
    if (has_two_header_lines) {
        std::getline(in, line);
        std::getline(in, line);
    }
    double xv, yv;
    while (in >> xv >> yv) {
        if (xv < 0.0) break; // terminator -1 -1 in ce-sf files
        t.x.push_back(xv);
        t.y.push_back(yv);
    }
    return t;
}

static std::string strip_quotes(const std::string& s) {
    size_t a = s.find_first_of('"');
    size_t b = s.find_last_of('"');
    if (a != std::string::npos && b != std::string::npos && b > a) {
        return s.substr(a + 1, b - a - 1);
    }
    return s;
}

// Parse Schneider elements and material weight rows from HUtoMaterialSchneider.txt
std::vector<MaterialDef> parse_schneider_materials(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "ERROR: cannot open Schneider file: " << path << "\n";
        std::exit(1);
    }
    std::vector<std::string> elements;
    std::map<int, std::vector<double>> weights_by_idx;

    std::string line;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq);
        std::string val = line.substr(eq + 1);

        // Trim key
        auto trim = [](std::string s) {
            size_t a = s.find_first_not_of(" \t\r\n");
            if (a == std::string::npos) return std::string();
            size_t b = s.find_last_not_of(" \t\r\n");
            return s.substr(a, b - a + 1);
        };
        key = trim(key);
        val = trim(val);

        if (key.find("SchneiderElements") != std::string::npos) {
            std::istringstream iss(val);
            int count = 0;
            iss >> count;
            std::string tok;
            while (iss >> tok) {
                elements.push_back(strip_quotes(tok));
            }
        } else {
            auto pos = key.find("SchneiderMaterialsWeight");
            if (pos != std::string::npos) {
                int idx = std::stoi(key.substr(pos + 24));
                std::istringstream iss(val);
                int count = 0;
                iss >> count;
                std::vector<double> w;
                double v;
                while (iss >> v) w.push_back(v);
                weights_by_idx[idx] = std::move(w);
            }
        }
    }

    if (elements.empty() || weights_by_idx.empty()) {
        std::cerr << "ERROR: Failed to parse Schneider elements/weights from " << path << "\n";
        std::exit(1);
    }

    // Approximate reference density per Schneider bin (mass attenuation is density-independent,
    // electron density effect has tiny dependence on density so realistic ref density is best).
    std::vector<MaterialDef> mats;
    for (const auto& [idx, w] : weights_by_idx) {
        MaterialDef m;
        m.name = "SchneiderMat_" + std::to_string(idx);
        if (idx == 1) m.ref_density_g_cm3 = 0.00121;
        else if (idx == 2) m.ref_density_g_cm3 = 0.26;
        else if (idx <= 9) m.ref_density_g_cm3 = 1.00;
        else if (idx <= 24) m.ref_density_g_cm3 = 1.10 + 0.05 * (idx - 10);
        else m.ref_density_g_cm3 = 4.54; // Titanium

        double sum = 0.0;
        for (size_t i = 0; i < std::min(elements.size(), w.size()); ++i) {
            if (w[i] > 0.0) {
                m.elem_weights.emplace_back(elements[i], w[i]);
                sum += w[i];
            }
        }
        // Normalize weights just like Geant4/TOPAS
        for (auto& kv : m.elem_weights) kv.second /= sum;
        mats.push_back(std::move(m));
    }
    return mats;
}

std::vector<MaterialDef> parse_extra_materials(const std::string& path) {
    std::vector<MaterialDef> extra;
    std::ifstream in(path);
    if (!in) {
        std::cerr << "ERROR: cannot open extra materials file: " << path << "\n";
        std::exit(1);
    }
    std::string line;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        std::istringstream iss(line);
        std::string kind;
        if (!(iss >> kind)) continue;
        MaterialDef m;
        if (kind == "NIST") {
            iss >> m.name >> m.nist_name;
            extra.push_back(std::move(m));
        } else if (kind == "CUSTOM") {
            iss >> m.name >> m.ref_density_g_cm3;
            std::string tok;
            double sum = 0.0;
            while (iss >> tok) {
                auto colon = tok.find(':');
                if (colon == std::string::npos) continue;
                std::string el = tok.substr(0, colon);
                double w = std::stod(tok.substr(colon + 1));
                m.elem_weights.emplace_back(el, w);
                sum += w;
            }
            if (sum > 0.0) {
                for (auto& kv : m.elem_weights) kv.second /= sum;
            }
            extra.push_back(std::move(m));
        }
    }
    return extra;
}

class DummyDetector : public G4VUserDetectorConstruction {
public:
    explicit DummyDetector(const std::vector<MaterialDef>& defs) : defs_(defs) {}
    G4VPhysicalVolume* Construct() override {
        auto* nist = G4NistManager::Instance();
        std::map<std::string, std::string> elem_sym = {
            {"Hydrogen", "H"}, {"Helium", "He"}, {"Lithium", "Li"}, {"Beryllium", "Be"},
            {"Boron", "B"}, {"Carbon", "C"}, {"Nitrogen", "N"}, {"Oxygen", "O"},
            {"Fluorine", "F"}, {"Neon", "Ne"}, {"Sodium", "Na"}, {"Magnesium", "Mg"},
            {"Aluminum", "Al"}, {"Aluminium", "Al"}, {"Silicon", "Si"}, {"Phosphorus", "P"},
            {"Sulfur", "S"}, {"Chlorine", "Cl"}, {"Argon", "Ar"}, {"Potassium", "K"},
            {"Calcium", "Ca"}, {"Titanium", "Ti"}, {"Chromium", "Cr"}, {"Manganese", "Mn"},
            {"Iron", "Fe"}, {"Cobalt", "Co"}, {"Nickel", "Ni"}, {"Copper", "Cu"},
            {"Zinc", "Zn"}, {"Molybdenum", "Mo"}, {"Silver", "Ag"}, {"Tin", "Sn"},
            {"Iodine", "I"}, {"Barium", "Ba"}, {"Tantalum", "Ta"}, {"Tungsten", "W"},
            {"Platinum", "Pt"}, {"Gold", "Au"}, {"Lead", "Pb"}, {"Bismuth", "Bi"}
        };

        auto* world_mat = nist->FindOrBuildMaterial("G4_AIR");
        auto* world_box = new G4Box("World", 2.0 * m, 2.0 * m, 2.0 * m);
        auto* world_log = new G4LogicalVolume(world_box, world_mat, "World");
        auto* world_phys = new G4PVPlacement(nullptr, G4ThreeVector(), world_log, "World", nullptr, false, 0);

        for (size_t i = 0; i < defs_.size(); ++i) {
            const auto& d = defs_[i];
            G4Material* g4mat = nullptr;
            if (!d.nist_name.empty()) {
                g4mat = nist->FindOrBuildMaterial(d.nist_name);
                if (!g4mat) {
                    std::cerr << "ERROR: Unknown NIST material " << d.nist_name << "\n";
                    std::exit(1);
                }
            } else {
                g4mat = new G4Material(d.name, d.ref_density_g_cm3 * g / cm3, static_cast<G4int>(d.elem_weights.size()));
                for (const auto& [ename, frac] : d.elem_weights) {
                    auto it = elem_sym.find(ename);
                    std::string sym = (it != elem_sym.end()) ? it->second : ename;
                    G4Element* el = nist->FindOrBuildElement(sym);
                    if (!el) {
                        std::cerr << "ERROR: Unknown element " << ename << " (" << sym << ")\n";
                        std::exit(1);
                    }
                    g4mat->AddElement(el, frac);
                }
            }
            materials_.push_back(g4mat);
            auto* b = new G4Box("B_" + std::to_string(i), 0.5 * cm, 0.5 * cm, 0.5 * cm);
            auto* lv = new G4LogicalVolume(b, g4mat, "LV_" + std::to_string(i));
            new G4PVPlacement(nullptr, G4ThreeVector(0, 0, (static_cast<double>(i) - 30.0) * 2.0 * cm), lv, "PV_" + std::to_string(i), world_log, false, 0);
        }
        return world_phys;
    }

    const std::vector<G4Material*>& GetMaterials() const { return materials_; }

private:
    std::vector<MaterialDef> defs_;
    std::vector<G4Material*> materials_;
};

class Opt4Physics : public G4VModularPhysicsList {
public:
    Opt4Physics() {
        SetVerboseLevel(0);
        RegisterPhysics(new G4EmStandardPhysics_option4(0));
        RegisterPhysics(new G4DecayPhysics(0));
        RegisterPhysics(new G4HadronElasticPhysicsHP(0));
        RegisterPhysics(new G4HadronPhysicsQGSP_BIC_HP(0));
        RegisterPhysics(new G4IonBinaryCascadePhysics(0));
    }
    void SetCuts() override {
        SetDefaultCutValue(0.05 * mm); // TOPAS default cut is 0.05 mm!
        SetCutsWithDefault();
    }
};

class DummyPrimaryGen : public G4VUserPrimaryGeneratorAction {
public:
    void GeneratePrimaries(G4Event*) override {}
};

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <HUtoMaterialSchneider.txt> <G4EMLOW_dir> <out_physics_tables.bin> [extra_materials.txt]\n";
        return 1;
    }
    std::string schneider_path = argv[1];
    std::string g4emlow_dir = argv[2];
    std::string out_path = argv[3];

    auto defs = parse_schneider_materials(schneider_path);
    // Slots 25 & 26: standard Air and Water
    {
        MaterialDef air;
        air.name = "G4_AIR";
        air.nist_name = "G4_AIR";
        defs.push_back(air);

        MaterialDef water;
        water.name = "G4_WATER";
        water.nist_name = "G4_WATER";
        defs.push_back(water);
    }
    // Optional extra beamline/collimator materials (Tantalum, Tungstenpowder, PLA, AluminumOxide, etc.)
    if (argc >= 5) {
        auto extra = parse_extra_materials(argv[4]);
        for (auto& m : extra) {
            defs.push_back(std::move(m));
        }
    }
    if (defs.size() > flashmc::MAX_MATERIALS) {
        std::cerr << "ERROR: Total materials (" << defs.size() << ") exceeds MAX_MATERIALS (" << flashmc::MAX_MATERIALS << ")\n";
        return 1;
    }

    auto* run_manager = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
    auto* det = new DummyDetector(defs);
    run_manager->SetUserInitialization(det);
    run_manager->SetUserInitialization(new Opt4Physics());
    run_manager->SetUserAction(new DummyPrimaryGen());
    G4EmParameters::Instance()->SetBuildCSDARange(true);
    run_manager->Initialize();
    run_manager->BeamOn(0);

    const auto& g4mats = det->GetMaterials();
    G4EmCalculator calc;
    const auto* gamma = G4Gamma::GammaDefinition();
    const auto* electron = G4Electron::ElectronDefinition();

    constexpr uint32_t N_E = 768;
    constexpr uint32_t N_Q = 256;
    constexpr float E_MIN = 0.001f;   // 1 keV
    constexpr float E_MAX = 350.0f;   // 350 MeV (covers kV, MV, and 50-300 MeV VHEE!)
    constexpr float Q_MIN = 1.0e5f;   // cm^-1
    constexpr float Q_MAX = 1.0e11f;  // cm^-1
    constexpr float DELTA_CUT_MEV = 0.020f; // 20 keV discrete Moller & Brem production cut

    G4VMultipleScattering* e_msc = nullptr;
    if (auto* pm = electron->GetProcessManager()) {
        auto* pvec = pm->GetProcessList();
        for (size_t i = 0; i < pvec->size(); ++i) {
            if (auto* m = dynamic_cast<G4VMultipleScattering*>((*pvec)[i])) {
                e_msc = m;
                break;
            }
        }
    }
    if (!e_msc) {
        std::cerr << "ERROR: Could not locate G4VMultipleScattering for e-\n";
        return 1;
    }

    uint32_t n_mat = static_cast<uint32_t>(g4mats.size());
    std::vector<float> mu_pe(n_mat * N_E, 0.0f);
    std::vector<float> mu_comp(n_mat * N_E, 0.0f);
    std::vector<float> mu_rayl(n_mat * N_E, 0.0f);
    std::vector<float> mu_pair(n_mat * N_E, 0.0f);
    std::vector<float> e_dedx_tot(n_mat * N_E, 0.0f);
    std::vector<float> e_dedx_rad(n_mat * N_E, 0.0f);
    std::vector<float> e_dedx_r(n_mat * N_E, 0.0f);
    std::vector<float> e_sigma_ioni(n_mat * N_E, 0.0f);
    std::vector<float> e_sigma_brem(n_mat * N_E, 0.0f);
    std::vector<float> e_range(n_mat * N_E, 0.0f);
    std::vector<float> e_inv_lambda1(n_mat * N_E, 0.0f);
    std::vector<float> mat_x0_g_cm2(n_mat, 0.0f);
    std::vector<float> mat_zeff(n_mat, 0.0f);
    std::vector<float> mat_k_edge(n_mat, 0.0f);
    std::vector<float> sf_norm(n_mat * N_Q, 0.0f);
    std::vector<float> ff2_norm(n_mat * N_Q, 0.0f);

    // Preload G4EMLOW element tables ce-sf and re-ff for all needed Z
    std::map<int, ElemTable> sf_tables, ff_tables;
    for (auto* mat : g4mats) {
        for (size_t i = 0; i < mat->GetNumberOfElements(); ++i) {
            int Z = static_cast<int>(std::lround(mat->GetElement(i)->GetZ()));
            if (sf_tables.find(Z) == sf_tables.end()) {
                sf_tables[Z] = load_g4_two_col(g4emlow_dir + "/comp/ce-sf-" + std::to_string(Z) + ".dat", false);
                ff_tables[Z] = load_g4_two_col(g4emlow_dir + "/livermore/rayl/re-ff-" + std::to_string(Z) + ".dat", true);
            }
        }
    }

    double log_e_min = std::log(E_MIN);
    double log_e_max = std::log(E_MAX);
    double log_q_min = std::log(Q_MIN);
    double log_q_max = std::log(Q_MAX);

    for (uint32_t m = 0; m < n_mat; ++m) {
        G4Material* mat = g4mats[m];
        double rho_g_cm3 = mat->GetDensity() / (g / cm3);
        double radlen_cm = mat->GetRadlen() / cm;
        mat_x0_g_cm2[m] = static_cast<float>(radlen_cm * rho_g_cm3);

        // Compute effective Z and atomic-number-weighted S(q) and F(q)^2
        const auto* atom_vec = mat->GetVecNbOfAtomsPerVolume();
        double sum_nZ = 0.0;
        double sum_nZ2 = 0.0;
        for (size_t i = 0; i < mat->GetNumberOfElements(); ++i) {
            double Z = mat->GetElement(i)->GetZ();
            double n = atom_vec[i];
            sum_nZ += n * Z;
            sum_nZ2 += n * Z * Z;
        }
        mat_zeff[m] = static_cast<float>(sum_nZ2 / std::max(sum_nZ, 1e-30));

        // Sample F_mat^2(q) and S_mat(q)
        for (uint32_t iq = 0; iq < N_Q; ++iq) {
            double frac = static_cast<double>(iq) / static_cast<double>(N_Q - 1);
            double q = std::exp(log_q_min + frac * (log_q_max - log_q_min));
            double s_sum = 0.0;
            double f2_sum = 0.0;
            for (size_t i = 0; i < mat->GetNumberOfElements(); ++i) {
                int Z = static_cast<int>(std::lround(mat->GetElement(i)->GetZ()));
                double n = atom_vec[i];
                double sv = interp_linear(sf_tables[Z], q);
                double fv = interp_linear(ff_tables[Z], q);
                s_sum += n * sv;
                f2_sum += n * fv * fv;
            }
            sf_norm[m * N_Q + iq] = static_cast<float>(std::clamp(s_sum / std::max(sum_nZ, 1e-30), 0.0, 1.0));
            ff2_norm[m * N_Q + iq] = static_cast<float>(std::clamp(f2_sum / std::max(sum_nZ2, 1e-30), 0.0, 1.0));
        }

        // Query Geant4 G4EmCalculator on the energy grid
        for (uint32_t ie = 0; ie < N_E; ++ie) {
            double frac = static_cast<double>(ie) / static_cast<double>(N_E - 1);
            double E_mev = std::exp(log_e_min + frac * (log_e_max - log_e_min));
            double E = E_mev * MeV;

            // Macroscopic cross sections in 1/cm -> divide by rho (g/cm3) -> mass attenuation cm^2/g
            double s_pe   = calc.ComputeCrossSectionPerVolume(E, gamma, "phot", mat) * cm / rho_g_cm3;
            double s_comp = calc.ComputeCrossSectionPerVolume(E, gamma, "compt", mat) * cm / rho_g_cm3;
            double s_rayl = calc.ComputeCrossSectionPerVolume(E, gamma, "Rayl", mat) * cm / rho_g_cm3;
            double s_pair = (E_mev > 1.022) ? (calc.ComputeCrossSectionPerVolume(E, gamma, "conv", mat) * cm / rho_g_cm3) : 0.0;

            mu_pe[m * N_E + ie]   = static_cast<float>(std::max(0.0, s_pe));
            mu_comp[m * N_E + ie] = static_cast<float>(std::max(0.0, s_comp));
            mu_rayl[m * N_E + ie] = static_cast<float>(std::max(0.0, s_rayl));
            mu_pair[m * N_E + ie] = static_cast<float>(std::max(0.0, s_pair));

            // Electron stopping powers (unrestricted & restricted at DELTA_CUT_MEV), discrete cross sections, CSDA range & MSC 1/lambda_1
            double dedx_ion = calc.ComputeDEDX(E, electron, "eIoni", mat) / (MeV / cm) / rho_g_cm3;
            double dedx_rad = calc.ComputeDEDX(E, electron, "eBrem", mat) / (MeV / cm) / rho_g_cm3;
            double dedx_tot = std::max(1e-6, dedx_ion + dedx_rad);

            double dcut = DELTA_CUT_MEV * MeV;
            double dedx_ion_r = calc.ComputeDEDX(E, electron, "eIoni", mat, dcut) / (MeV / cm) / rho_g_cm3;
            double dedx_brem_r = calc.ComputeDEDX(E, electron, "eBrem", mat, dcut) / (MeV / cm) / rho_g_cm3;
            // Below 2*dcut, no discrete Moller delta rays can be produced, so restricted == unrestricted collisional
            double dedx_r = (E_mev > 2.0 * DELTA_CUT_MEV) ? std::max(1e-6, dedx_ion_r + dedx_brem_r) : std::max(1e-6, dedx_ion);

            double sig_ioni = (E_mev > 2.0 * DELTA_CUT_MEV)
                ? (calc.ComputeCrossSectionPerVolume(E, electron, "eIoni", mat, dcut) * cm / rho_g_cm3) : 0.0;
            double sig_brem = (E_mev > DELTA_CUT_MEV)
                ? (calc.ComputeCrossSectionPerVolume(E, electron, "eBrem", mat, dcut) * cm / rho_g_cm3) : 0.0;

            double range_cm = calc.GetCSDARange(E, electron, mat) / cm;

            // Exact Geant4 opt4 Goudsmit-Saunderson / Urban inverse first transport mean free path (1/lambda_1 / rho)
            double inv_l1 = 0.0;
            if (G4VEmModel* msc_mod = e_msc->SelectModel(E, 0)) {
                inv_l1 = msc_mod->CrossSectionPerVolume(mat, electron, E) * cm / rho_g_cm3;
            }

            e_dedx_tot[m * N_E + ie]    = static_cast<float>(dedx_tot);
            e_dedx_rad[m * N_E + ie]    = static_cast<float>(dedx_rad);
            e_dedx_r[m * N_E + ie]      = static_cast<float>(dedx_r);
            e_sigma_ioni[m * N_E + ie]  = static_cast<float>(std::max(0.0, sig_ioni));
            e_sigma_brem[m * N_E + ie]  = static_cast<float>(std::max(0.0, sig_brem));
            e_range[m * N_E + ie]       = static_cast<float>(std::max(1e-9, range_cm * rho_g_cm3));
            e_inv_lambda1[m * N_E + ie] = static_cast<float>(std::max(0.0, inv_l1));
        }

        if (m == 0 || m == 7 || m == 19 || m >= 25) {
            uint32_t i60 = static_cast<uint32_t>((std::log(0.06) - log_e_min) / (log_e_max - log_e_min) * (N_E - 1));
            uint32_t i9m = static_cast<uint32_t>((std::log(9.0) - log_e_min) / (log_e_max - log_e_min) * (N_E - 1));
            uint32_t i250 = static_cast<uint32_t>((std::log(250.0) - log_e_min) / (log_e_max - log_e_min) * (N_E - 1));
            std::printf("Mat %2u (%-15s) rho=%6.3f Zeff=%5.2f X0=%6.2f | 60keV: pe=%.4f comp=%.4f | 9MeV e-: dEdx=%.3f | 250MeV e-: dEdx=%.3f(rad=%.3f) sBrem=%.4f pair=%.4f\n",
                        m, defs[m].name.c_str(), rho_g_cm3, mat_zeff[m], mat_x0_g_cm2[m],
                        mu_pe[m * N_E + i60], mu_comp[m * N_E + i60],
                        e_dedx_tot[m * N_E + i9m],
                        e_dedx_tot[m * N_E + i250], e_dedx_rad[m * N_E + i250],
                        e_sigma_brem[m * N_E + i250], mu_pair[m * N_E + i250]);
        }
    }

    // =========================================================================
    // Export v3 Heavy Charged Particle & Nuclear Reaction Tables (Geant4 11.3.2)
    //   Species 0..6: p, d, He-4, Li-7, Be-9, B-11, C-12
    // =========================================================================
    constexpr uint32_t N_SP = flashmc::N_ION_SPECIES; // 7
    constexpr uint32_t N_IE = 512;
    constexpr uint32_t N_CAT = flashmc::N_NUC_CAT;    // 3 (H, C/N/O, Ca+)
    constexpr uint32_t N_NE = 16;
    constexpr uint32_t N_NOUT = 128;
    constexpr float IE_MIN = 0.05f;   // 0.05 MeV/u
    constexpr float IE_MAX = 500.0f;  // 500 MeV/u (up to 6000 MeV C-12!)
    constexpr float NE_MIN = 10.0f;   // 10 MeV/u
    constexpr float NE_MAX = 500.0f;  // 500 MeV/u

    G4IonTable* ion_tbl = G4ParticleTable::GetParticleTable()->GetIonTable();
    const G4ParticleDefinition* ion_defs[N_SP] = {
        G4Proton::ProtonDefinition(),
        G4Deuteron::DeuteronDefinition(),
        G4Alpha::AlphaDefinition(),
        ion_tbl->GetIon(3, 7, 0.0),
        ion_tbl->GetIon(4, 9, 0.0),
        ion_tbl->GetIon(5, 11, 0.0),
        ion_tbl->GetIon(6, 12, 0.0),
    };
    const G4ParticleDefinition* gen_ion = G4GenericIon::GenericIonDefinition();
    const char* ion_names[N_SP] = {"proton", "deuteron", "He4", "Li7", "Be9", "B11", "C12"};
    const float ion_Z[N_SP] = {1.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const float ion_A[N_SP] = {1.0f, 2.0f, 4.0f, 7.0f, 9.0f, 11.0f, 12.0f};

    std::vector<float> ion_mass_mev(N_SP, 0.0f);
    std::vector<float> ion_charge(N_SP, 0.0f);
    std::vector<float> ion_nucleons(N_SP, 0.0f);
    for (uint32_t s = 0; s < N_SP; ++s) {
        if (!ion_defs[s]) {
            std::cerr << "ERROR: Failed to obtain Geant4 particle definition for " << ion_names[s] << "\n";
            return 1;
        }
        ion_mass_mev[s] = static_cast<float>(ion_defs[s]->GetPDGMass() / MeV);
        ion_charge[s] = ion_Z[s];
        ion_nucleons[s] = ion_A[s];
    }

    auto find_msc = [](const G4ParticleDefinition* p) -> G4VMultipleScattering* {
        if (!p || !p->GetProcessManager()) return nullptr;
        auto* pv = p->GetProcessManager()->GetProcessList();
        for (size_t i = 0; i < pv->size(); ++i) {
            if (auto* m = dynamic_cast<G4VMultipleScattering*>((*pv)[i])) return m;
        }
        return nullptr;
    };
    auto find_inel = [](const G4ParticleDefinition* p) -> G4HadronicProcess* {
        if (!p || !p->GetProcessManager()) return nullptr;
        auto* pv = p->GetProcessManager()->GetProcessList();
        for (size_t i = 0; i < pv->size(); ++i) {
            if (auto* hp = dynamic_cast<G4HadronicProcess*>((*pv)[i])) {
                if (hp->GetProcessSubType() == fHadronInelastic) return hp;
            }
        }
        return nullptr;
    };

    G4VMultipleScattering* ion_msc[N_SP];
    G4HadronicProcess* ion_inel_proc[N_SP];
    for (uint32_t s = 0; s < N_SP; ++s) {
        const G4ParticleDefinition* proc_holder = (s < 3) ? ion_defs[s] : gen_ion;
        ion_msc[s] = find_msc(proc_holder);
        ion_inel_proc[s] = find_inel(proc_holder);
        if (!ion_msc[s] || !ion_inel_proc[s]) {
            std::cerr << "ERROR: Missing MSC or Inelastic process for " << ion_names[s]
                      << " (msc=" << ion_msc[s] << ", inel=" << ion_inel_proc[s] << ")\n";
            return 1;
        }
    }

    G4HadronicProcessStore* hstore = G4HadronicProcessStore::Instance();

    // Per-material electron density per gram (for exact Bohr/Vavilov straggling) and target category weights
    std::vector<float> mat_ne_per_g(n_mat, 0.0f);
    std::vector<float> mat_nuc_cat_w(static_cast<size_t>(n_mat) * N_CAT, 0.0f);
    for (uint32_t m = 0; m < n_mat; ++m) {
        G4Material* mat = g4mats[m];
        double rho_g_cm3 = mat->GetDensity() / (g / cm3);
        double ne_cm3 = mat->GetElectronDensity() * (cm3); // electrons / cm^3
        mat_ne_per_g[m] = static_cast<float>(ne_cm3 / std::max(rho_g_cm3, 1e-12));

        // Weight target nuclear categories (0:H, 1:C/N/O, 2:Ca+) by Geant4 C-12 inelastic XS at 200 MeV/u
        const auto* atom_vec = mat->GetVecNbOfAtomsPerVolume();
        double wcat[N_CAT] = {0.0, 0.0, 0.0};
        for (size_t i = 0; i < mat->GetNumberOfElements(); ++i) {
            const G4Element* el = mat->GetElement(i);
            int Z = static_cast<int>(std::lround(el->GetZ()));
            int cat = (Z <= 1) ? 0 : ((Z <= 9) ? 1 : 2);
            double xs = hstore->GetInelasticCrossSectionPerAtom(ion_defs[6], 200.0 * 12.0 * MeV, el, mat);
            wcat[cat] += atom_vec[i] * std::max(0.0, xs);
        }
        double wsum = wcat[0] + wcat[1] + wcat[2];
        if (wsum > 0.0) {
            for (uint32_t c = 0; c < N_CAT; ++c) mat_nuc_cat_w[m * N_CAT + c] = static_cast<float>(wcat[c] / wsum);
        } else {
            mat_nuc_cat_w[m * N_CAT + 1] = 1.0f;
        }
    }

    std::vector<float> ion_dedx(static_cast<size_t>(N_SP) * n_mat * N_IE, 0.0f);
    std::vector<float> ion_range(static_cast<size_t>(N_SP) * n_mat * N_IE, 0.0f);
    std::vector<float> ion_inv_lambda1(static_cast<size_t>(N_SP) * n_mat * N_IE, 0.0f);
    std::vector<float> ion_sigma_inel(static_cast<size_t>(N_SP) * n_mat * N_IE, 0.0f);
    std::vector<float> ion_sigma_el(static_cast<size_t>(N_SP) * n_mat * N_IE, 0.0f);

    double log_ie_min = std::log(IE_MIN);
    double log_ie_max = std::log(IE_MAX);

    for (uint32_t s = 0; s < N_SP; ++s) {
        const G4ParticleDefinition* pdef = ion_defs[s];
        double A = static_cast<double>(ion_A[s]);
        for (uint32_t m = 0; m < n_mat; ++m) {
            G4Material* mat = g4mats[m];
            double rho_g_cm3 = mat->GetDensity() / (g / cm3);
            size_t base = (static_cast<size_t>(s) * n_mat + m) * N_IE;
            for (uint32_t ie = 0; ie < N_IE; ++ie) {
                double frac = static_cast<double>(ie) / static_cast<double>(N_IE - 1);
                double Eu_mev = std::exp(log_ie_min + frac * (log_ie_max - log_ie_min));
                double E = Eu_mev * A * MeV;

                double dedx_e = calc.ComputeElectronicDEDX(E, pdef, mat) / (MeV / cm) / rho_g_cm3;
                double dedx_t = calc.ComputeTotalDEDX(E, pdef, mat) / (MeV / cm) / rho_g_cm3;
                double dedx = std::max(dedx_t, std::max(dedx_e, 1e-6));
                double range_cm = calc.GetCSDARange(E, pdef, mat) / cm;

                double inv_l1 = 0.0;
                if (G4VEmModel* msc_mod = ion_msc[s]->SelectModel(E, 0)) {
                    inv_l1 = msc_mod->CrossSectionPerVolume(mat, pdef, E) * cm / rho_g_cm3;
                }

                double s_inel = hstore->GetInelasticCrossSectionPerVolume(pdef, E, mat) * cm / rho_g_cm3;
                double s_el   = hstore->GetElasticCrossSectionPerVolume(pdef, E, mat) * cm / rho_g_cm3;

                ion_dedx[base + ie]        = static_cast<float>(dedx);
                ion_range[base + ie]       = static_cast<float>(std::max(1e-9, range_cm * rho_g_cm3));
                ion_inv_lambda1[base + ie] = static_cast<float>(std::max(0.0, inv_l1));
                ion_sigma_inel[base + ie]  = static_cast<float>(std::max(0.0, s_inel));
                ion_sigma_el[base + ie]    = static_cast<float>(std::max(0.0, s_el));
            }
        }
        // Print water summary for verification
        uint32_t mw = 26; // G4_WATER
        uint32_t i150 = static_cast<uint32_t>((std::log(150.0) - log_ie_min) / (log_ie_max - log_ie_min) * (N_IE - 1));
        uint32_t i320 = static_cast<uint32_t>((std::log(320.0) - log_ie_min) / (log_ie_max - log_ie_min) * (N_IE - 1));
        size_t bw = (static_cast<size_t>(s) * n_mat + mw) * N_IE;
        std::printf("Ion %-8s (Z=%.0f A=%.0f M=%8.2f MeV) in Water | 150 MeV/u: R=%6.2fcm dEdx=%6.2f sInel=%.4f | 320 MeV/u: R=%6.2fcm dEdx=%6.2f sInel=%.4f\n",
                    ion_names[s], ion_Z[s], ion_A[s], ion_mass_mev[s],
                    ion_range[bw + i150], ion_dedx[bw + i150], ion_sigma_inel[bw + i150],
                    ion_range[bw + i320], ion_dedx[bw + i320], ion_sigma_inel[bw + i320]);
    }

    // Build authoritative Geant4 Nuclear Reaction Product Bank by sampling real QGSP_BIC / BinaryLightIon collisions!
    std::printf("Sampling Geant4 QGSP_BIC / BinaryLightIon nuclear reaction bank (%u x %u x %u x %u = %u collisions)...\n",
                N_SP, N_CAT, N_NE, N_NOUT, N_SP * N_CAT * N_NE * N_NOUT);
    CLHEP::HepRandom::setTheSeed(20261217L);
    G4NistManager* nist_m = G4NistManager::Instance();
    const G4Element* cat_elems[N_CAT] = {
        nist_m->FindOrBuildElement("H"),
        nist_m->FindOrBuildElement("O"),
        nist_m->FindOrBuildElement("Ca"),
    };
    const int cat_Z[N_CAT] = {1, 8, 20};
    const int cat_A[N_CAT] = {1, 16, 40};
    G4Material* water_mat = g4mats[26];

    std::vector<flashmc::NucOutcome> nuc_bank(static_cast<size_t>(N_SP) * N_CAT * N_NE * N_NOUT);
    double log_ne_min = std::log(NE_MIN);
    double log_ne_max = std::log(NE_MAX);

    auto map_charge_to_species = [](int Z, int A) -> int {
        if (Z <= 0 || Z > 6) return -1;
        if (Z == 1) return (A <= 1) ? 0 : 1; // p or d/t
        if (Z == 2) return 2;                // He-3/4 -> He4
        if (Z == 3) return 3;                // Li
        if (Z == 4) return 4;                // Be
        if (Z == 5) return 5;                // B
        return 6;                            // C
    };

    for (uint32_t s = 0; s < N_SP; ++s) {
        const G4ParticleDefinition* pdef = ion_defs[s];
        double A_proj = static_cast<double>(ion_A[s]);
        for (uint32_t c = 0; c < N_CAT; ++c) {
            for (uint32_t ie = 0; ie < N_NE; ++ie) {
                double frac = static_cast<double>(ie) / static_cast<double>(N_NE - 1);
                double Eu_mev = std::exp(log_ne_min + frac * (log_ne_max - log_ne_min));
                double E_tot_k = Eu_mev * A_proj * MeV;

                G4DynamicParticle dp(pdef, G4ThreeVector(0, 0, 1), E_tot_k);
                G4HadProjectile proj(dp);
                G4HadronicInteraction* model = nullptr;
                for (auto* m_cand : ion_inel_proc[s]->GetHadronicInteractionList()) {
                    if (!m_cand) continue;
                    if (E_tot_k >= m_cand->GetMinEnergy() && E_tot_k <= m_cand->GetMaxEnergy()) {
                        model = m_cand;
                        break;
                    }
                }
                if (!model && !ion_inel_proc[s]->GetHadronicInteractionList().empty()) {
                    model = ion_inel_proc[s]->GetHadronicInteractionList().front();
                }

                size_t bank_base = ((static_cast<size_t>(s) * N_CAT + c) * N_NE + ie) * N_NOUT;
                for (uint32_t o = 0; o < N_NOUT; ++o) {
                    flashmc::NucOutcome out_rec{};
                    if (!model || (s == 0 && c == 0 && Eu_mev < 290.0)) {
                        // Below pion threshold, p+H has no inelastic channel; keep surviving projectile cleanly
                        out_rec.n_frags = 1;
                        out_rec.frags[0].species = static_cast<uint8_t>(s);
                        out_rec.frags[0].e_mev_u = static_cast<float>(Eu_mev);
                        out_rec.frags[0].cos_theta = 1.0f;
                        nuc_bank[bank_base + o] = out_rec;
                        continue;
                    }

                    G4Nucleus targ(cat_A[c], cat_Z[c]);
                    G4HadFinalState* fs = model->ApplyYourself(proj, targ);
                    if (!fs) {
                        nuc_bank[bank_base + o] = out_rec;
                        continue;
                    }

                    double local_edep = fs->GetLocalEnergyDeposit() / MeV;
                    double gamma_edep = 0.0;

                    struct CandFrag {
                        int sp;
                        double ek_mev;
                        double e_mev_u;
                        double cos_t;
                    };
                    std::vector<CandFrag> cands;

                    // Include surviving projectile if model left it alive
                    if (fs->GetStatusChange() == isAlive) {
                        double ek = fs->GetEnergyChange() / MeV;
                        if (ek > 0.2) {
                            double ct = std::clamp(fs->GetMomentumChange().z(), -1.0, 1.0);
                            cands.push_back({static_cast<int>(s), ek, ek / A_proj, ct});
                        } else if (ek > 0.0) {
                            local_edep += ek;
                        }
                    }

                    size_t nsec = fs->GetNumberOfSecondaries();
                    for (size_t k = 0; k < nsec; ++k) {
                        const G4DynamicParticle* sp_p = fs->GetSecondary(k)->GetParticle();
                        if (!sp_p) continue;
                        const G4ParticleDefinition* sd = sp_p->GetDefinition();
                        double ek = sp_p->GetKineticEnergy() / MeV;
                        if (ek <= 0.0) continue;
                        int Zs = sd->GetAtomicNumber();
                        int As = sd->GetAtomicMass();
                        double q_ch = sd->GetPDGCharge();
                        if (sd == G4Gamma::GammaDefinition()) {
                            gamma_edep += ek;
                        } else if (std::abs(q_ch) < 1e-6) {
                            // Neutral hadron (neutron / pi0): neutron escapes mostly; ignore local dump
                            continue;
                        } else if (Zs >= 1 && Zs <= 6 && As >= 1) {
                            int msp = map_charge_to_species(Zs, As);
                            if (msp >= 0 && ek > 0.5) {
                                double ct = std::clamp(sp_p->GetMomentumDirection().z(), -1.0, 1.0);
                                // Preserve exact kinetic energy K -> e_mev_u = K / A_rep for exact energy conservation
                                double eu = ek / static_cast<double>(ion_A[msp]);
                                cands.push_back({msp, ek, eu, ct});
                            } else {
                                local_edep += ek;
                            }
                        } else if (Zs >= 7) {
                            // Heavy target recoil (C/N/O/Ca residual): range < 0.1 mm -> deposit locally
                            local_edep += ek;
                        } else {
                            // Charged pion / electron / positron from high-energy nuclear reaction
                            local_edep += ek;
                        }
                    }

                    // Keep highest-energy fragments up to MAX_NUC_FRAGS; deposit any tiny overflow locally
                    std::sort(cands.begin(), cands.end(), [](const CandFrag& a, const CandFrag& b) {
                        return a.ek_mev > b.ek_mev;
                    });
                    uint32_t keep = std::min<uint32_t>(static_cast<uint32_t>(cands.size()), flashmc::MAX_NUC_FRAGS);
                    for (uint32_t k = 0; k < keep; ++k) {
                        out_rec.frags[k].species = static_cast<uint8_t>(cands[k].sp);
                        out_rec.frags[k].e_mev_u = static_cast<float>(cands[k].e_mev_u);
                        out_rec.frags[k].cos_theta = static_cast<float>(cands[k].cos_t);
                    }
                    for (size_t k = keep; k < cands.size(); ++k) {
                        local_edep += cands[k].ek_mev;
                    }
                    out_rec.local_edep_mev = static_cast<float>(std::max(0.0, local_edep));
                    out_rec.gamma_edep_mev = static_cast<float>(std::max(0.0, gamma_edep));
                    out_rec.n_frags = keep;
                    nuc_bank[bank_base + o] = out_rec;

                    fs->Clear();
                }
            }
        }
    }

    // Print sanity summary of C-12 + O-16 @ 320 MeV/u and p + O-16 @ 150 MeV nuclear outcomes
    {
        auto summarize = [&](uint32_t sp, uint32_t cat, double E_target) {
            uint32_t ie = static_cast<uint32_t>(std::lround((std::log(E_target) - log_ne_min) / (log_ne_max - log_ne_min) * (N_NE - 1)));
            ie = std::min(ie, N_NE - 1);
            size_t base = ((static_cast<size_t>(sp) * N_CAT + cat) * N_NE + ie) * N_NOUT;
            double sum_loc = 0.0, sum_nfr = 0.0, cnt_sp[N_SP] = {};
            for (uint32_t o = 0; o < N_NOUT; ++o) {
                const auto& r = nuc_bank[base + o];
                sum_loc += r.local_edep_mev;
                sum_nfr += r.n_frags;
                for (uint32_t k = 0; k < r.n_frags; ++k) cnt_sp[r.frags[k].species] += 1.0;
            }
            std::printf("NucBank %-6s + cat%u @ %5.1f MeV/u: avg_local=%.2f MeV, avg_frags=%.2f (p=%.2f d=%.2f He=%.2f Li=%.2f Be=%.2f B=%.2f C=%.2f)\n",
                        ion_names[sp], cat, std::exp(log_ne_min + ie * (log_ne_max - log_ne_min) / (N_NE - 1)),
                        sum_loc / N_NOUT, sum_nfr / N_NOUT,
                        cnt_sp[0]/N_NOUT, cnt_sp[1]/N_NOUT, cnt_sp[2]/N_NOUT,
                        cnt_sp[3]/N_NOUT, cnt_sp[4]/N_NOUT, cnt_sp[5]/N_NOUT, cnt_sp[6]/N_NOUT);
        };
        summarize(0, 1, 150.0);
        summarize(6, 1, 320.0);
        summarize(6, 0, 320.0);
    }

    flashmc::PhysicsTableHeader hdr{};
    hdr.magic = flashmc::PHYSICS_MAGIC;
    hdr.version = flashmc::PHYSICS_VERSION;
    hdr.n_materials = n_mat;
    hdr.n_energy_bins = N_E;
    hdr.n_q_bins = N_Q;
    hdr.e_min_mev = E_MIN;
    hdr.e_max_mev = E_MAX;
    hdr.q_min_inv_cm = Q_MIN;
    hdr.q_max_inv_cm = Q_MAX;
    hdr.delta_cut_mev = DELTA_CUT_MEV;

    flashmc::IonPhysicsHeader ihdr{};
    ihdr.n_species = N_SP;
    ihdr.n_energy_bins = N_IE;
    ihdr.n_nuc_cat = N_CAT;
    ihdr.n_nuc_e_bins = N_NE;
    ihdr.n_nuc_outcomes = N_NOUT;
    ihdr.e_min_mev_u = IE_MIN;
    ihdr.e_max_mev_u = IE_MAX;
    ihdr.nuc_e_min_mev_u = NE_MIN;
    ihdr.nuc_e_max_mev_u = NE_MAX;

    std::ofstream out(out_path, std::ios::binary);
    if (!out) {
        std::cerr << "ERROR: cannot open output file " << out_path << "\n";
        return 1;
    }
    auto write_vec = [&](const auto& v) {
        out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(v[0])));
    };
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    write_vec(mu_pe);
    write_vec(mu_comp);
    write_vec(mu_rayl);
    write_vec(mu_pair);
    write_vec(e_dedx_tot);
    write_vec(e_dedx_rad);
    write_vec(e_dedx_r);
    write_vec(e_sigma_ioni);
    write_vec(e_sigma_brem);
    write_vec(e_range);
    write_vec(e_inv_lambda1);
    write_vec(mat_x0_g_cm2);
    write_vec(mat_zeff);
    write_vec(mat_k_edge);
    write_vec(sf_norm);
    write_vec(ff2_norm);

    // v3 Ion & Nuclear block
    out.write(reinterpret_cast<const char*>(&ihdr), sizeof(ihdr));
    write_vec(ion_mass_mev);
    write_vec(ion_charge);
    write_vec(ion_nucleons);
    write_vec(mat_ne_per_g);
    write_vec(mat_nuc_cat_w);
    write_vec(ion_dedx);
    write_vec(ion_range);
    write_vec(ion_inv_lambda1);
    write_vec(ion_sigma_inel);
    write_vec(ion_sigma_el);
    write_vec(nuc_bank);
    out.close();

    // Write authoritative material name -> (id, density, elemental mass fractions) index sidecar
    std::string mat_json_path = out_path + ".materials.json";
    std::ofstream jout(mat_json_path);
    jout << "{\n";
    for (uint32_t m = 0; m < n_mat; ++m) {
        double rho_g_cm3 = g4mats[m]->GetDensity() / (g / cm3);
        jout << "  \"" << defs[m].name << "\": {\"id\": " << m << ", \"density_g_cm3\": " << rho_g_cm3
             << ", \"elements\": {";
        const size_t n_el = g4mats[m]->GetNumberOfElements();
        const G4ElementVector* els = g4mats[m]->GetElementVector();
        const G4double* fracs = g4mats[m]->GetFractionVector();
        for (size_t k = 0; k < n_el; ++k) {
            jout << "\"" << (*els)[k]->GetSymbol() << "\": " << fracs[k]
                 << (k + 1 < n_el ? ", " : "");
        }
        jout << "}}" << (m + 1 < n_mat ? ",\n" : "\n");
    }
    jout << "}\n";
    jout.close();

    std::printf("Wrote %s + %s (v%u: %u materials, %u EM E-bins [%.3f..%.0f MeV], %u ion species x %u E-bins [%.2f..%.0f MeV/u])\n",
                out_path.c_str(), mat_json_path.c_str(), hdr.version, n_mat, N_E, E_MIN, E_MAX, N_SP, N_IE, IE_MIN, IE_MAX);
    delete run_manager;
    return 0;
}
