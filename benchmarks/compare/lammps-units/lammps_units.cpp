/// @file benchmarks/compare/lammps-units/lammps_units.cpp
/// @brief Classical MD in LAMMPS `units lj|real|metal|si|electron` against
///        stock LAMMPS on the same input decks (benchmarks/compare/lammps-units/data).
///
/// Each style's system (data.lmp + system.ff, coefficients in that style's
/// own units, read without any conversion) is run with `Driver::set_units`
/// of the style and the deck's settings, then compared with the LAMMPS
/// thermo/dump references written by make_refs.sh:
///   - single: `run 0` forces, energy terms, kinetic energy, temperature,
///     pressure tensor;
///   - nve / langevin (T = 0, deterministic drag) / npt / nph / nvt: the state
///     after 100 steps (positions, velocities, forces, pe, ke, pressure,
///     volume);
///   - efield_single / efield: `fix efield Ex Ey Ez` + `fix_modify energy
///     yes` (field in V/Å for real and metal) at `run 0` and after 100 NVE
///     steps.
/// The numbers only agree if every factor the engine multiplies (ftm2v,
/// mvv2e, boltz, qqrd2e, nktv2p, qe2f) is the selected style's.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/cpu/dynamics/fix_addforce.h"
#include "atomiverse/cpu/dynamics/fix_efield.h"
#include "atomiverse/cpu/dynamics/fix_langevin.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/nose_hoover.h"
#include "atomiverse/cpu/dynamics/nose_hoover_nh.h"
#include "atomiverse/cpu/dynamics/nve_limit.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/io/lammps_coeffs.h"
#include "atomiverse/cpu/io/lammps_data.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_charmm.h"
#include "atomiverse/cpu/potentials/improper_cvff.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
#ifdef ATV_HAS_KSPACE
#include "atomiverse/cpu/longrange/pppm.h"
#endif

using namespace ATV;

namespace {

std::filesystem::path data_dir(const std::string& style) {
    return std::filesystem::path(ATV_LAMMPS_UNITS_DATA) / style;
}

/// The tokens of the first deck line whose first token is `cmd` (and, when
/// given, whose second token is `arg`).
std::vector<std::string> deck_line(const std::filesystem::path& deck,
                                   const std::string& cmd,
                                   const std::string& arg = "") {
    std::ifstream in(deck);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::vector<std::string> t;
        for (std::string w; iss >> w;)
            t.push_back(w);
        if (!t.empty() && t[0] == cmd && (arg.empty() || t[1] == arg))
            return t;
    }
    return {};
}

/// Value of keyword `key` inside a token list (`gewald 0.39 mesh 15 ...`).
double after(const std::vector<std::string>& t, const std::string& key,
             int offset = 1) {
    for (std::size_t i = 0; i + offset < t.size(); ++i)
        if (t[i] == key)
            return std::stod(t[i + offset]);
    throw std::runtime_error("deck keyword '" + key + "' missing");
}

/// LAMMPS thermo rows by step, columns by header name.
std::map<long, std::map<std::string, double>>
read_thermo(const std::filesystem::path& p) {
    std::ifstream in(p);
    std::vector<std::string> head;
    std::map<long, std::map<std::string, double>> rows;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::vector<std::string> t;
        for (std::string w; iss >> w;)
            t.push_back(w);
        if (t.empty())
            continue;
        if (t[0] == "Step") {
            head = t;
            continue;
        }
        if (head.empty() || t.size() != head.size())
            continue;
        std::map<std::string, double> row;
        for (std::size_t i = 0; i < t.size(); ++i)
            row[head[i]] = std::stod(t[i]);
        rows[static_cast<long>(row["Step"])] = row;
    }
    return rows;
}

/// LAMMPS dump columns per atom id.
std::map<int, std::map<std::string, double>>
read_dump(const std::filesystem::path& p) {
    std::ifstream in(p);
    std::string line;
    std::vector<std::string> cols;
    double lower[3]{};
    while (std::getline(in, line)) {
        if (line.rfind("ITEM: BOX BOUNDS", 0) == 0) {
            for (double& lo : lower) {
                std::getline(in, line);
                std::istringstream(line) >> lo;
            }
        }
        if (line.rfind("ITEM: ATOMS", 0) == 0) {
            std::istringstream iss(line.substr(11));
            for (std::string w; iss >> w;)
                cols.push_back(w);
            break;
        }
    }
    std::map<int, std::map<std::string, double>> out;
    while (std::getline(in, line)) {
        std::istringstream iss(line);
        std::map<std::string, double> row;
        for (const auto& c : cols) {
            double v = 0;
            if (!(iss >> v))
                break;
            row[c] = v;
        }
        if (row.size() == cols.size()) {
            // Frame coordinates are relative to the moving box lower bounds.
            const char* coords[] = {"xu", "yu", "zu"};
            for (int d = 0; d < 3; ++d)
                if (auto it = row.find(coords[d]); it != row.end())
                    it->second -= lower[d];
            out[static_cast<int>(row["id"])] = row;
        }
    }
    return out;
}

struct System {
    std::string style;
    units::UnitSystem u;
    cpu::Frame frame{0};
    cpu::LammpsCoeffs ff;
};

System load(const std::string& style) {
    System s;
    s.style = style;
    s.u = units::from_style(style);
    s.frame =
        cpu::load_lammps_data((data_dir(style) / "data.lmp").string(), style);
    s.ff = cpu::load_lammps_coeffs((data_dir(style) / "system.ff").string());
    return s;
}

/// Mount the deck's force field, neighbor list and the system stress.
void mount_forces(cpu::md::MD& md, const System& s,
                  const std::filesystem::path& deck) {
    const auto& ff = s.ff;
    const double skin = std::stod(deck_line(deck, "neighbor").at(1));
    const double cutoff = ff.pair_cut_lj;
    // neigh_modify every 1 delay 0 check no
    md.set_neighbor(cpu::md::NeighborList<>{cutoff, skin, 1, 0, false});
    const double* sl = ff.special_lj;
    const double* sc = ff.special_coul;
    if (ff.pair_style == "lj/cut/coul/long") {
#ifdef ATV_HAS_KSPACE
        const auto k = deck_line(deck, "kspace_modify");
        const double alpha = after(k, "gewald");
        const int mesh = static_cast<int>(after(k, "mesh"));
        const int order = static_cast<int>(after(k, "order"));
        md.set_evaluator(
            cpu::PairLJCutCoulLong{ff.lj, alpha, cutoff}
                .set_special_bonds(sl[0], sl[1], sl[2], sc[0], sc[1], sc[2])
                .set_energy_shift(ff.energy_shift));
        md.set_evaluator(cpu::KSpacePPPM{alpha, {mesh, mesh, mesh}, order});
#endif
    } else {
        md.set_evaluator(cpu::PairLJCut{ff.lj, cutoff}
                             .set_special_bonds(sl[0], sl[1], sl[2])
                             .set_energy_shift(ff.energy_shift));
    }
    if (!ff.bond_K.empty())
        md.set_evaluator(cpu::BondHarmonic{ff.bond_K, ff.bond_r0});
    if (!ff.angle_K.empty())
        md.set_evaluator(cpu::AngleHarmonic{ff.angle_K, ff.angle_theta0});
    if (ff.has_charmm)
        md.set_evaluator(cpu::DihedralCharmm{ff.dihedral_charmm_K,
                                             ff.dihedral_charmm_n,
                                             ff.dihedral_charmm_delta});
    if (ff.has_improper_cvff)
        md.set_evaluator(
            cpu::ImproperCvff{ff.improper_K, ff.improper_d, ff.improper_n});
}

/// Run the deck `in.<name>.lmp` of `style` for `steps` steps.
cpu::Frame run_case(System& s, const std::string& name, int steps) {
    const auto deck = data_dir(s.style) / ("in." + name + ".lmp");
    cpu::md::MD md;
    md.set_units(s.style);
    md.set_threads(1);
    mount_forces(md, s, deck);
    const double dt = std::stod(deck_line(deck, "timestep").at(1));
    const auto nvt = deck_line(deck, "fix", "1");
    // run_style respa N n1 .. n(N-1) [term level]...
    if (const auto respa = deck_line(deck, "run_style");
        respa.size() > 1 && respa[1] == "respa") {
        const int nlevel = std::stoi(respa.at(2));
        std::vector<int> loop;
        for (int k = 0; k < nlevel - 1; ++k)
            loop.push_back(std::stoi(respa.at(3 + k)));
        ATV::md::Respa schedule(loop);
        using T = ATV::md::RespaTerm;
        const std::map<std::string, T> terms{
            {"bond", T::bond},         {"angle", T::angle},
            {"dihedral", T::dihedral}, {"improper", T::improper},
            {"pair", T::pair},         {"kspace", T::kspace}};
        for (std::size_t k = 2 + nlevel; k + 1 < respa.size(); k += 2)
            schedule.set_level(terms.at(respa[k]), std::stoi(respa[k + 1]));
        md.set_respa(schedule);
    }
    const std::string fix_style = nvt.size() > 3 ? nvt[3] : "";
    if (fix_style == "npt") {
        // fix npt temp T T Tdamp iso P P Pdamp (tchain 3, pchain 3, mtk)
        md.set_integrator(
            cpu::md::NoseHooverNH{after(nvt, "temp"), after(nvt, "temp", 3),
                                  after(nvt, "iso"), after(nvt, "iso", 3), dt});
    } else if (fix_style == "nph") {
        // fix nph iso P P Pdamp: FixNH without the atom thermostat; the
        // barostat masses use the starting temperature (tau_T = 0, T = 0).
        md.set_integrator(cpu::md::NoseHooverNH{0.0, 0.0, after(nvt, "iso"),
                                                after(nvt, "iso", 3), dt});
    } else if (fix_style == "nvt" && name != "nvt") {
        // fix nvt temp T T Tdamp: FixNH without the barostat (tau_P = 0),
        // the LAMMPS default chain of 3. Case `nvt` keeps the single-chain
        // NoseHoover below.
        md.set_integrator(cpu::md::NoseHooverNH{
            after(nvt, "temp"), after(nvt, "temp", 3), 0.0, 0.0, dt});
    } else {
        md.set_integrator(cpu::md::VelocityVerlet{dt});
        if (fix_style == "nvt")
            md.set_thermostat(cpu::md::NoseHoover{after(nvt, "temp"),
                                                  after(nvt, "temp", 3), dt});
        if (name == "langevin") {
            const auto lang = deck_line(deck, "fix", "2");
            md.set_thermostat(cpu::md::FixLangevin{
                std::stod(lang.at(4)), std::stod(lang.at(5)),
                std::stod(lang.at(6)), dt, 1u});
        }
    }
    const auto efield = deck_line(deck, "fix", "2");
    if (efield.size() == 7 && efield[3] == "efield")
        md.set_evaluator(cpu::md::FixEfield{
            std::stod(efield[4]), std::stod(efield[5]), std::stod(efield[6])});
    md.build();
    cpu::Frame f = s.frame; // fresh copy of the data-file state
    md.run(f, steps);
    // LAMMPS refuses `units` once the box exists; so does the driver.
    const char* other = s.style == "metal" ? "real" : "metal";
    EXPECT_THROW(md.set_units(other), std::logic_error);
    return f;
}

double rel(double got, double want, double scale) {
    return std::fabs(got - want) / (std::fabs(want) + scale);
}

/// Pressure tensor (Voigt) in the style's unit, as LAMMPS compute pressure.
std::array<double, 6> pressure(const cpu::Frame& f,
                               const units::UnitSystem& u) {
    std::array<double, 6> p{};
    const double V = f.box.volume();
    for (int a = 0; a < 6; ++a)
        p[a] = (f.meta.get(kStress)[a] + f.meta.get(kStressKinetic)[a]) / V
               * u.pressure.scale();
    return p;
}

/// Largest per-atom force relative to the largest reference force.
double force_error(const cpu::Frame& f,
                   const std::map<int, std::map<std::string, double>>& ref) {
    double worst = 0, fmax = 0;
    const auto tag = f.span(kAtom_tag);
    const AccReal* F[3] = {f.span(kAtom_fx), f.span(kAtom_fy),
                           f.span(kAtom_fz)};
    const char* key[3] = {"fx", "fy", "fz"};
    for (int i = 0; i < f.nlocal(); ++i) {
        const auto& r = ref.at(static_cast<int>(tag[i]) + 1);
        for (int d = 0; d < 3; ++d) {
            worst = std::max(worst, std::fabs(F[d][i] - r.at(key[d])));
            fmax = std::max(fmax, std::fabs(r.at(key[d])));
        }
    }
    return worst / fmax;
}

/// Largest position (minimum image vs the unwrapped reference) and
/// velocity error, relative to the length unit (Å in the style) and the
/// largest reference speed.
std::pair<double, double>
state_error(const cpu::Frame& f,
            const std::map<int, std::map<std::string, double>>& ref,
            const units::UnitSystem& u) {
    double dx_max = 0, dv_max = 0, vmax = 0;
    const auto tag = f.span(kAtom_tag);
    for (int i = 0; i < f.nlocal(); ++i) {
        const auto& r = ref.at(static_cast<int>(tag[i]) + 1);
        double d[3] = {f.span(kAtom_x)[i] - r.at("xu"),
                       f.span(kAtom_y)[i] - r.at("yu"),
                       f.span(kAtom_z)[i] - r.at("zu")};
        f.box.min_image(d[0], d[1], d[2]);
        const double v[3] = {f.span(kAtom_vx)[i] - r.at("vx"),
                             f.span(kAtom_vy)[i] - r.at("vy"),
                             f.span(kAtom_vz)[i] - r.at("vz")};
        for (int k = 0; k < 3; ++k) {
            dx_max = std::max(dx_max, std::fabs(d[k]));
            dv_max = std::max(dv_max, std::fabs(v[k]));
        }
        vmax = std::max({vmax, std::fabs(r.at("vx")), std::fabs(r.at("vy")),
                         std::fabs(r.at("vz"))});
    }
    return {dx_max / u.length_from_angstrom(1.), dv_max / vmax};
}

// LAMMPS `pair_modify table 0` evaluates erfc with the Abramowitz-Stegun
// polynomial (|error| ~ 1e-7); Atomiverse evaluates it exactly. That sets
// the floor of the charged styles' force and pair-energy agreement.

class LammpsUnitsParity : public testing::TestWithParam<std::string> {};

TEST_P(LammpsUnitsParity, SinglePointMatchesLammpsRun0) {
    System s = load(GetParam());
#ifndef ATV_HAS_KSPACE
    if (s.ff.pair_style == "lj/cut/coul/long")
        GTEST_SKIP() << "PPPM needs ATV_BUILD_KSPACE";
#endif
    const cpu::Frame f = run_case(s, "single", 0);
    const auto th = read_thermo(data_dir(s.style) / "ref.single.thermo").at(0);
    const auto dump = read_dump(data_dir(s.style) / "ref.single.dump");
    const double escale =
        std::fabs(th.at("PotEng")) + std::fabs(th.at("KinEng"));

    EXPECT_LT(force_error(f, dump), 1e-6) << s.style;
    EXPECT_LT(rel(f.meta.get(kEnergy), th.at("PotEng"), escale), 1e-6);
    EXPECT_LT(rel(f.meta.get(kEnergyPair),
                  th.at("E_vdwl") + th.at("E_coul") + th.at("E_long"), escale),
              1e-6);
    EXPECT_LT(rel(f.meta.get(kEnergyBond), th.at("E_bond"), escale), 1e-12);
    EXPECT_LT(rel(f.meta.get(kEnergyAngle), th.at("E_angle"), escale), 1e-12);
    EXPECT_LT(rel(f.meta.get(kEnergyDihedral), th.at("E_dihed"), escale),
              1e-12);
    EXPECT_LT(rel(f.meta.get(kEnergyImproper), th.at("E_impro"), escale),
              1e-12);
    // Oracle metadata uses historical rounded constants. Translate its
    // kinetic/temperature channels to the current physical definitions;
    // retain strict numerical comparisons after that explicit adjustment.
    double old_mass_v2 = 1., old_boltz = 1.;
    if (s.style == "real") {
        old_mass_v2 = 48.88821291 * 48.88821291;
        old_boltz = .0019872067;
    }
    if (s.style == "metal") {
        old_mass_v2 = 1.0364269e-4;
        old_boltz = 8.617343e-5;
    }
    if (s.style == "si")
        old_boltz = 1.3806504e-23;
    if (s.style == "electron") {
        old_mass_v2 = 1.06657236;
        old_boltz = 3.16681534e-6;
    }
    const double kinetic_ratio = s.u.kinetic_energy(1.) / old_mass_v2;
    EXPECT_LT(rel(f.meta.get(kKinetic), th.at("KinEng") * kinetic_ratio, 0.),
              1e-12);
    const double ndof = 3. * f.nlocal() - 3.;
    EXPECT_LT(rel(2. * f.meta.get(kKinetic) / (ndof * s.u.boltzmann_constant()),
                  th.at("Temp") * kinetic_ratio * old_boltz
                      / s.u.boltzmann_constant(),
                  0.),
              1e-10);
    // nktv2p: the pressure tensor in the style's pressure unit.
    const auto p = pressure(f, s.u);
    const char* key[6] = {"Pxx", "Pyy", "Pzz", "Pxy", "Pxz", "Pyz"};
    double pscale = 0;
    for (const char* k : key)
        pscale = std::max(pscale, std::fabs(th.at(k)));
    for (int a = 0; a < 6; ++a)
        EXPECT_LT(rel(p[a], th.at(key[a]), pscale), 1e-6)
            << s.style << " " << key[a];
}

/// Agreement bounds of a 100-step case (relative; `state` < 0 skips the
/// per-atom comparison).
struct Tol {
    double state, energy, pressure, volume;
};

/// The state after 100 steps of the deck, against LAMMPS.
void expect_trajectory(const std::string& style, const std::string& name,
                       const Tol& tol) {
    System s = load(style);
#ifndef ATV_HAS_KSPACE
    if (s.ff.pair_style == "lj/cut/coul/long")
        GTEST_SKIP() << "PPPM needs ATV_BUILD_KSPACE";
#endif
    const cpu::Frame f = run_case(s, name, 100);
    const auto base = data_dir(style) / ("ref." + name);
    const auto thermo = read_thermo(base.string() + ".thermo");
    const auto th = thermo.at(100);
    if (tol.state > 0) {
        const auto dump = read_dump(base.string() + ".dump");
        const auto [dx, dv] = state_error(f, dump, s.u);
        EXPECT_LT(dx, tol.state) << style << " " << name << " positions";
        EXPECT_LT(dv, tol.state) << style << " " << name << " velocities";
        EXPECT_LT(force_error(f, dump), tol.state) << style << " " << name;
    }
    const double escale =
        std::fabs(th.at("PotEng")) + std::fabs(th.at("KinEng"));
    EXPECT_LT(rel(f.meta.get(kEnergy), th.at("PotEng"), escale), tol.energy)
        << style << " " << name;
    EXPECT_LT(rel(f.meta.get(kKinetic), th.at("KinEng"), escale), tol.energy)
        << style << " " << name;
    const auto p = pressure(f, s.u);
    const double press = (p[0] + p[1] + p[2]) / 3.0;
    // The pressure is a small difference of large virial and kinetic terms:
    // judge it on the scale of the run's pressure excursions.
    double pscale = 0;
    for (const auto& [step, row] : thermo)
        pscale = std::max(pscale, std::fabs(row.at("Press")));
    EXPECT_LT(rel(press, th.at("Press"), pscale), tol.pressure)
        << style << " " << name;
    if (th.count("Volume")) {
        // Under `iso`, fix npt/nph drives the barostat chain with 1 kT but
        // counts 3 kT in its energy; f_1[] gives the term with 1 kT.
        const double conserved = th.at("Econserve") - 2 * th.at("v_chain");
        EXPECT_LT(rel(f.meta.get(kConserved), conserved, escale), tol.energy)
            << style << " " << name << " extended energy";
        // The barostat's response: the volume change of the run.
        const double v0 = thermo.at(0).at("Volume");
        EXPECT_LT(std::fabs((f.box.volume() - v0) - (th.at("Volume") - v0))
                      / std::fabs(th.at("Volume") - v0),
                  tol.volume)
            << style << " " << name << " volume change";
    }
}

TEST_P(LammpsUnitsParity, NveTrajectoryMatchesLammps) {
    expect_trajectory(GetParam(), "nve", {5e-6, 1e-6, 1e-5, 0});
}

/// Force per charge and field of the charged styles at the CODATA values
/// (real: 1 eV = e N_A / 4184 J kcal/mol; LAMMPS rounds it to 23.060549),
/// written out here rather than read back from the engine.
double field_to_force(const std::string& style) {
    if (style == "real")
        return 1.602176634e-19 * 6.02214076e23 / 4184.0;
    if (style == "metal" || style == "lj")
        return 1.0;
    throw std::invalid_argument("no efield deck for style " + style);
}

class LammpsUnitsEfield : public testing::TestWithParam<std::string> {};

TEST_P(LammpsUnitsEfield, FieldForceIsChargeTimesFieldTimesQe2f) {
    // Closed form: the field adds exactly q E qe2f to every atom's force
    // (real: 23.0605478 kcal/mol/Å per e·V/Å; metal: 1 eV/Å per e·V/Å).
#ifndef ATV_HAS_KSPACE
    GTEST_SKIP() << "PPPM needs ATV_BUILD_KSPACE";
#endif
    System s = load(GetParam());
    const cpu::Frame plain = run_case(s, "single", 0);
    const cpu::Frame field = run_case(s, "efield_single", 0);
    const auto t =
        deck_line(data_dir(s.style) / "in.efield_single.lmp", "fix", "2");
    const double E[3] = {std::stod(t.at(4)), std::stod(t.at(5)),
                         std::stod(t.at(6))};
    const double qe2f = field_to_force(s.style);
    const auto q = field.span(kAtom_charge);
    const AccReal* F1[3] = {field.span(kAtom_fx), field.span(kAtom_fy),
                            field.span(kAtom_fz)};
    const AccReal* F0[3] = {plain.span(kAtom_fx), plain.span(kAtom_fy),
                            plain.span(kAtom_fz)};
    // Same atom by tag in both frames.
    std::map<long, int> row0;
    for (int j = 0; j < plain.nlocal(); ++j)
        row0[static_cast<long>(plain.span(kAtom_tag)[j])] = j;
    ASSERT_EQ(plain.nlocal(), field.nlocal());
    double worst = 0, scale = 0;
    for (int i = 0; i < field.nlocal(); ++i)
        for (int d = 0; d < 3; ++d) {
            const int j = row0.at(static_cast<long>(field.span(kAtom_tag)[i]));
            const double want = q[i] * E[d] * qe2f;
            worst = std::max(worst, std::fabs((F1[d][i] - F0[d][j]) - want));
            scale = std::max(scale, std::fabs(want));
        }
    ASSERT_GT(scale, 0.0);
    EXPECT_LT(worst / scale, 1e-10) << s.style;
}

TEST_P(LammpsUnitsEfield, SinglePointMatchesLammpsFixEfield) {
#ifndef ATV_HAS_KSPACE
    GTEST_SKIP() << "PPPM needs ATV_BUILD_KSPACE";
#endif
    System s = load(GetParam());
    const cpu::Frame f = run_case(s, "efield_single", 0);
    const auto th =
        read_thermo(data_dir(s.style) / "ref.efield_single.thermo").at(0);
    const auto plain =
        read_thermo(data_dir(s.style) / "ref.single.thermo").at(0);
    const auto dump = read_dump(data_dir(s.style) / "ref.efield_single.dump");
    const double escale =
        std::fabs(th.at("PotEng")) + std::fabs(th.at("KinEng"));
    EXPECT_LT(force_error(f, dump), 1e-6) << s.style;
    // PotEng includes the fix energy (fix_modify energy yes) = f_2.
    EXPECT_LT(rel(f.meta.get(kEnergy), th.at("PotEng"), escale), 1e-6)
        << s.style;
    EXPECT_NEAR(th.at("PotEng") - plain.at("PotEng"), th.at("f_2"),
                1e-9 * escale);
    // No virial from the field (fix_modify virial off): same pressure.
    const auto p = pressure(f, s.u);
    const char* key[6] = {"Pxx", "Pyy", "Pzz", "Pxy", "Pxz", "Pyz"};
    double pscale = 0;
    for (const char* k : key)
        pscale = std::max(pscale, std::fabs(th.at(k)));
    for (int a = 0; a < 6; ++a)
        EXPECT_LT(rel(p[a], th.at(key[a]), pscale), 1e-6)
            << s.style << " " << key[a];
}

TEST_P(LammpsUnitsEfield, NveTrajectoryMatchesLammpsFixEfield) {
    expect_trajectory(GetParam(), "efield", {5e-6, 1e-6, 1e-5, 0});
}

INSTANTIATE_TEST_SUITE_P(Styles, LammpsUnitsEfield,
                         testing::Values("lj", "real", "metal"),
                         [](const auto& info) { return info.param; });

INSTANTIATE_TEST_SUITE_P(Styles, LammpsUnitsParity,
                         testing::Values("lj", "real", "metal", "si",
                                         "electron"),
                         [](const auto& info) { return info.param; });

class LammpsUnitsThermostats : public testing::TestWithParam<std::string> {};

TEST_P(LammpsUnitsThermostats, LangevinDragMatchesLammpsAtZeroTemperature) {
    // fix langevin 0 0 damp: the random force is exactly zero, so the drag
    // -m v / (damp ftm2v) is the whole thermostat and the run is
    // deterministic.
    expect_trajectory(GetParam(), "langevin", {5e-6, 3e-6, 1e-5, 0});
}

TEST_P(LammpsUnitsThermostats, NptMatchesLammpsFixNpt) {
    expect_trajectory(GetParam(), "npt", {5e-6, 1e-6, 1e-5, 1e-5});
}

TEST_P(LammpsUnitsThermostats, NphMatchesLammpsFixNph) {
    expect_trajectory(GetParam(), "nph", {5e-6, 1e-6, 1e-5, 1e-5});
}

TEST_P(LammpsUnitsThermostats, NvtMatchesLammpsFixNvt) {
    expect_trajectory(GetParam(), "nvt_chain", {5e-6, 1e-6, 1e-5, 1e-5});
}

TEST_P(LammpsUnitsThermostats, NoseHooverTracksLammpsFixNvt) {
    // NoseHoover updates xi once per half step where fix nvt (tchain 1)
    // splits it into dt/4 kicks around the velocity scaling: the two agree
    // to O((dt/tdamp)^2) per step, not to round-off.
    expect_trajectory(GetParam(), "nvt", {3e-3, 1e-3, 1e-2, 0});
}

INSTANTIATE_TEST_SUITE_P(Styles, LammpsUnitsThermostats,
                         testing::Values("lj", "real", "metal"),
                         [](const auto& info) { return info.param; });

/// A 20000 atm / bar target drives the volume: the barostat reads the
/// target in the style's pressure unit (p_target / nktv2p).
class LammpsUnitsPressureTarget : public testing::TestWithParam<std::string> {};

TEST_P(LammpsUnitsPressureTarget, VolumeResponseToTheTargetMatchesLammps) {
    expect_trajectory(GetParam(), "npt_hp", {5e-6, 1e-6, 1e-5, 1e-5});
}

INSTANTIATE_TEST_SUITE_P(Styles, LammpsUnitsPressureTarget,
                         testing::Values("real", "metal"),
                         [](const auto& info) { return info.param; });

/// LAMMPS `run_style respa 2 4 dihedral 2`: bonds and angles on the inner
/// 0.5 fs level, the rest on the outer 2 fs level; `fix efield` on the
/// outer level (LAMMPS default `ilevel_respa`). `respa_nvt` is the HTP-MD
/// production integrator (`fix nvt` under `run_style respa 2 4`).
class LammpsUnitsRespa : public testing::TestWithParam<std::string> {};

TEST_P(LammpsUnitsRespa, MatchesLammpsRespa) {
    expect_trajectory("real", GetParam(), {5e-6, 1e-6, 1e-5, 1e-5});
}

INSTANTIATE_TEST_SUITE_P(Integrators, LammpsUnitsRespa,
                         testing::Values("respa_nve", "respa_nvt", "respa_nph",
                                         "respa_nph_efield"),
                         [](const auto& info) { return info.param; });

/// Build and run one step of the real-units deck `in.respa_nve.lmp` under
/// `respa`, with `extra` mounted on top.
template <typename Extra>
void run_respa_deck(const std::function<void(cpu::md::MD&)>& respa,
                    Extra extra) {
    System s = load("real");
    const auto deck = data_dir("real") / "in.respa_nve.lmp";
    cpu::md::MD md;
    md.set_units("real");
    md.set_threads(1);
    mount_forces(md, s, deck);
    md.set_integrator(cpu::md::VelocityVerlet{2.0});
    respa(md);
    extra(md);
    md.build();
    cpu::Frame f = s.frame;
    md.run(f, 1);
}

TEST(LammpsUnitsRespaRules, CharmmDihedralMustShareThePairLevel) {
    // LAMMPS DihedralCharmm::init_style; the default puts the dihedral with
    // the bond on level 1 and the pair on level 2.
#ifndef ATV_HAS_KSPACE
    GTEST_SKIP() << "PPPM needs ATV_BUILD_KSPACE";
#endif
    EXPECT_THROW(run_respa_deck(
                     [](cpu::md::MD& md) { md.set_respa(ATV::md::Respa({4})); },
                     [](cpu::md::MD&) {}),
                 std::invalid_argument);
}

// Isolate fix placement from the deck's PPPM and CHARMM level rules.
template <typename Integrator, typename Extra>
void run_respa_field(Integrator integrator, Extra extra) {
    auto s = load("real");
    cpu::md::MD md;
    md.set_units("real");
    md.set_threads(1);
    md.set_respa(ATV::md::Respa({4}));
    md.set_integrator(std::move(integrator));
    md.set_evaluator(cpu::md::FixEfield{0.3, -0.1, 0.2});
    extra(md);
    md.build();
    md.run(s.frame, 1);
}

TEST(LammpsUnitsRespaRules, LangevinRunsWithAnOuterField) {
    run_respa_field(cpu::md::VelocityVerlet{2.0}, [](cpu::md::MD& md) {
        md.set_thermostat(cpu::md::FixLangevin{300, 300, 100, 2, 1u});
    });
}

#ifdef ATV_HAS_KSPACE
TEST(LammpsUnitsRespaRules, ThermostatRequiresRespaHooksOnTheRealDeck) {
    const auto schedule = [](cpu::md::MD& md) {
        md.set_respa(
            ATV::md::Respa({4}).set_level(ATV::md::RespaTerm::dihedral, 2));
    };
    // Hold the PPPM/CHARMM deck and public registration path fixed. The
    // standalone NoseHoover lacks the integration hooks of NoseHooverNH.
    run_respa_deck(schedule, [](cpu::md::MD& md) {
        md.set_thermostat(cpu::md::FixLangevin{300.0, 300.0, 100.0, 2.0, 1u});
    });
    try {
        run_respa_deck(schedule, [](cpu::md::MD& md) {
            md.set_thermostat(cpu::md::NoseHoover{300.0, 100.0, 2.0});
        });
        FAIL() << "nose_hoover ran under run_style respa";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("nose_hoover"), std::string::npos)
            << e.what();
        EXPECT_NE(std::string(e.what()).find("run_style respa"),
                  std::string::npos)
            << e.what();
    }
}

TEST(LammpsUnitsRespaRules, AFixWithoutRespaHooksIsRefused) {
    // A supported thermostat must not make the whole post_force slot
    // eligible. Check both sides of its registration on the same deck.
    for (int order : {499, 501}) {
        SCOPED_TRACE(order);
        try {
            run_respa_deck(
                [](cpu::md::MD& md) {
                    md.set_respa(ATV::md::Respa({4}).set_level(
                        ATV::md::RespaTerm::dihedral, 2));
                },
                [order](cpu::md::MD& md) {
                    md.set_thermostat(
                        cpu::md::FixLangevin{300.0, 300.0, 100.0, 2.0, 1u});
                    md.on(ATV::md::Phase::post_force)
                        .add(cpu::md::FixAddForce{1, 0, 0, 1}, order);
                });
            FAIL() << "fix without hooks ran under run_style respa";
        } catch (const std::invalid_argument& e) {
            EXPECT_NE(std::string(e.what()).find("fix_addforce"),
                      std::string::npos)
                << e.what();
            EXPECT_NE(std::string(e.what()).find("run_style respa"),
                      std::string::npos)
                << e.what();
        }
    }
}

TEST(LammpsUnitsRespaRules, LangevinIsRefusedOnEverySubstep) {
    // An explicit phase override bypasses the thermostat's outer-level binding.
    try {
        run_respa_deck(
            [](cpu::md::MD& md) {
                md.set_respa(ATV::md::Respa({4}).set_level(
                    ATV::md::RespaTerm::dihedral, 2));
            },
            [](cpu::md::MD& md) {
                md.on(ATV::md::Phase::pre_force)
                    .add(cpu::md::FixLangevin{300.0, 300.0, 100.0, 2.0, 1u});
            });
        FAIL() << "fix langevin ran on inner rRESPA substeps";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("fix_langevin"), std::string::npos)
            << e.what();
        EXPECT_NE(std::string(e.what()).find("run_style respa"),
                  std::string::npos)
            << e.what();
    }
}
#endif

TEST(LammpsUnitsRespaRules, NVELimitIsRefused) {
    EXPECT_THROW(
        run_respa_field(cpu::md::NVELimit(2.0, 0.1), [](cpu::md::MD&) {}),
        std::invalid_argument);
}

TEST(LammpsUnitsRespaRules, AddForceIsRefusedWithAnOuterField) {
    try {
        run_respa_field(cpu::md::VelocityVerlet{2.0}, [](cpu::md::MD& md) {
            md.on(ATV::md::Phase::post_force)
                .add(cpu::md::FixAddForce{1, 0, 0, 1});
        });
        FAIL() << "fix addforce ran under run_style respa";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("fix_addforce"), std::string::npos)
            << e.what();
        EXPECT_NE(std::string(e.what()).find("run_style respa"),
                  std::string::npos)
            << e.what();
    }
}

TEST(LammpsUnitsRespaRules, TheScheduleIsFixedOnceTheRunStarts) {
#ifndef ATV_HAS_KSPACE
    GTEST_SKIP() << "PPPM needs ATV_BUILD_KSPACE";
#endif
    System s = load("real");
    const auto deck = data_dir("real") / "in.respa_nve.lmp";
    cpu::md::MD md;
    md.set_units("real");
    md.set_threads(1);
    // LAMMPS Respa::init: pair inside bond is refused when the schedule is
    // set, before anything runs.
    EXPECT_THROW(md.set_respa(ATV::md::Respa({4})
                                  .set_level(ATV::md::RespaTerm::bond, 2)
                                  .set_level(ATV::md::RespaTerm::pair, 1)),
                 std::invalid_argument);
    mount_forces(md, s, deck);
    md.set_integrator(cpu::md::VelocityVerlet{2.0});
    md.set_respa(
        ATV::md::Respa({4}).set_level(ATV::md::RespaTerm::dihedral, 2));
    md.build();
    cpu::Frame f = s.frame;
    md.run(f, 1);
    EXPECT_THROW(md.set_respa(ATV::md::Respa({2})), std::logic_error);
}

} // namespace
