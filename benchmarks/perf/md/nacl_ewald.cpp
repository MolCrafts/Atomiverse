/// @file benchmarks/perf/md/nacl_ewald.cpp
/// @brief md.nacl-ewald: CPU MD steps of a small, dense Coulomb system,
///        512-ion molten NaCl (Petravic & Delhommelle, J. Chem. Phys. 118,
///        7477 (2003)) under PairBorn (Tosi–Fumi) + CoulLong + KSpaceEwald,
///        integrated by GearPC with the Gauss isokinetic or the
///        configurational thermostat; the Atomiverse side of
///        benchmarks/compare/nacl-ewald-lammps.
///
/// Variant STATE-SETTING[-config]:
///  - STATE `liquid` (1500 K, L = 25.4904 Å, 1 fs) or `fluid` (3200 K,
///    L = 49.8957 Å, 0.5 fs): the paper's two state points.
///  - SETTING `paper`: κ = 1.8π/L, Born and real-space cutoff L/2,
///    reciprocal sphere |k| ≤ 6·2π/L (accuracy e^{−100/9}), skin 2 Å.
///    `accuracy`: cutoff 8 Å, α = 3/8 Å⁻¹, accuracy 1e-6, skin 0.5 Å (the
///    reciprocal sphere then grows with the volume).
///  - `-config`: the configurational Nosé–Hoover thermostat (eqs. 12a–c,
///    Q = 100 Å²/ps²) instead of the Gauss isokinetic one (eq. 9). It needs
///    ∇²U > 0, which the lattice start has in `liquid` only.
///
/// One warm-up run and one sample are --steps steps (default 200; 50 for
/// -config, whose trajectories stop after ~460 steps) on one
/// continuing trajectory. With --timing scopes the per-step component
/// buckets are metrics (pair, kspace, integrate, thermostat, neigh, other
/// [ms/step]); `thermostat` is the Gauss multiplier and projection, or the
/// curvature evaluation of the configurational thermostat, both inside
/// gear_pc, and `integrate` the rest of gear_pc. Artifacts: `data` (the
/// initial state as LAMMPS data) and `lammps` (the same model and Ewald
/// parameters as LAMMPS commands, included by compare's in.nacl).
///
/// Checks: the Coulomb energy of the initial rock-salt lattice (CoulLong +
/// KSpaceEwald at the variant's setting) against the NaCl Madelung energy;
/// for the Gauss variants, the kinetic energy held over the samples.
#include <cmath>
#include <iomanip>
#include <random>
#include <string>
#include <vector>

#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/profile.h"
#include "atomiverse/core/unit_system.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/gear_pc.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/ewald.h"
#include "atomiverse/cpu/longrange/ewald_sum.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "atomiverse/cpu/potentials/pair_born.h"

namespace {

using namespace ATV;
using namespace atv_perf;

constexpr int kSide = 8; // 8³ simple-cubic sites with alternating charge
constexpr int kN = kSide * kSide * kSide;
constexpr double kMass[2] = {22.9898, 35.453}; // Na, Cl [g/mol]
constexpr double kCharge[2] = {1.0, -1.0};

/// Tosi–Fumi NaCl in eV/Å (PairBorn adds +D/r⁸, so D carries the minus
/// sign of the published −D/r⁸): the published table, as a LAMMPS
/// born/coul/long pair_coeff set uses it.
std::vector<cpu::BornTypeCoeff> tosi_fumi() {
    return {{0, 0, 0.263705848, 0.317, 2.340, 1.048583006, -0.49932529},
            {0, 1, 0.210964679, 0.317, 2.755, 6.99055303, -8.675775756},
            {1, 1, 0.158223509, 0.317, 3.170, 72.40215779, -145.4284714}};
}

struct StatePoint {
    std::string name;
    double length;      ///< cubic edge [Å]
    double temperature; ///< [K]
    double dt;          ///< [ps]
};

struct EwaldSetting {
    std::string name;
    double cutoff; ///< Born and real-space Coulomb cutoff [Å]
    double alpha;  ///< Ewald splitting [1/Å]
    double accuracy;
    double skin; ///< neighbor skin [Å]
};

StatePoint state_point(std::string_view name) {
    if (name == "liquid")
        return {"liquid", 25.4904, 1500.0, 0.001};
    if (name == "fluid")
        return {"fluid", 49.8957, 3200.0, 0.0005};
    throw UsageError("unknown state " + std::string(name));
}

EwaldSetting ewald_setting(std::string_view name, double length) {
    if (name == "paper")
        // κ = 1.8π/L and |k| ≤ 6·2π/L: 2κ·sqrt(−ln δ) = 12π/L ⇔ δ = e^{−100/9}
        // (the repro decision rounds it to 1.4947e-5).
        return {"paper", 0.5 * length, 1.8 * units::pi / length, 1.4947e-5,
                2.0};
    if (name == "accuracy")
        return {"accuracy", 8.0, 3.0 / 8.0, 1e-6, 0.5};
    throw UsageError("unknown Ewald setting " + std::string(name));
}

/// Rock salt (8³ sites, alternating charge), Maxwell velocities at T with
/// zero total momentum.
cpu::Frame rock_salt(const StatePoint& sp, unsigned seed) {
    const units::UnitSystem metal = units::from_style(units::Style::metal);
    const double spacing = sp.length / kSide;
    std::mt19937 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    cpu::Frame f(kN);
    double p[3] = {0, 0, 0}, mass_sum = 0;
    int row = 0;
    for (int i = 0; i < kSide; ++i)
        for (int j = 0; j < kSide; ++j)
            for (int k = 0; k < kSide; ++k, ++row) {
                const int type = (i + j + k) % 2;
                const double m = kMass[type];
                const double sd =
                    std::sqrt(metal.boltzmann_constant() * sp.temperature
                              / (m * metal.kinetic_energy.scale()));
                f.span(kAtom_x)[row] = (i + 0.25) * spacing;
                f.span(kAtom_y)[row] = (j + 0.25) * spacing;
                f.span(kAtom_z)[row] = (k + 0.25) * spacing;
                f.span(kAtom_vx)[row] = sd * gauss(rng);
                f.span(kAtom_vy)[row] = sd * gauss(rng);
                f.span(kAtom_vz)[row] = sd * gauss(rng);
                f.span(kAtom_charge)[row] = kCharge[type];
                f.span(kAtom_mass)[row] = m;
                f.span(kAtom_type)[row] = type;
                f.span(kAtom_tag)[row] = row + 1;
                p[0] += m * f.span(kAtom_vx)[row];
                p[1] += m * f.span(kAtom_vy)[row];
                p[2] += m * f.span(kAtom_vz)[row];
                mass_sum += m;
            }
    for (int i = 0; i < kN; ++i) {
        f.span(kAtom_vx)[i] -= p[0] / mass_sum;
        f.span(kAtom_vy)[i] -= p[1] / mass_sum;
        f.span(kAtom_vz)[i] -= p[2] / mass_sum;
    }
    f.box = cpu::Box::cubic(sp.length);
    f.clear_tag_index();
    f.rebuild_tag_index(0, f.nlocal());
    return f;
}

/// Reciprocal vectors KSpaceEwald keeps for this cell and setting.
std::size_t k_vector_count(const StatePoint& sp, const EwaldSetting& es) {
    longrange::EwaldSum sum(es.alpha, es.accuracy);
    sum.rebuild(cpu::Box::cubic(sp.length).inv_cell());
    return sum.size();
}

/// Radius of the reciprocal sphere in units of 2π/L.
double k_sphere_radius(const StatePoint& sp, const EwaldSetting& es) {
    const double gcut = 2.0 * es.alpha * std::sqrt(-std::log(es.accuracy));
    return gcut * sp.length / (2.0 * units::pi);
}

/// The initial state as LAMMPS data.
void write_data(std::ostream& data, const cpu::Frame& f, const StatePoint& sp) {
    data << std::setprecision(17)
         << "md.nacl-ewald initial state; metal units\n\n"
         << kN << " atoms\n2 atom types\n\n0 " << sp.length << " xlo xhi\n0 "
         << sp.length << " ylo yhi\n0 " << sp.length
         << " zlo zhi\n\nMasses\n\n1 " << kMass[0] << "\n2 " << kMass[1]
         << "\n\nAtoms # charge\n\n";
    for (int i = 0; i < kN; ++i)
        data << f.span(kAtom_tag)[i] << ' ' << f.span(kAtom_type)[i] + 1 << ' '
             << f.span(kAtom_charge)[i] << ' ' << f.span(kAtom_x)[i] << ' '
             << f.span(kAtom_y)[i] << ' ' << f.span(kAtom_z)[i] << '\n';
    data << "\nVelocities\n\n";
    for (int i = 0; i < kN; ++i)
        data << f.span(kAtom_tag)[i] << ' ' << f.span(kAtom_vx)[i] << ' '
             << f.span(kAtom_vy)[i] << ' ' << f.span(kAtom_vz)[i] << '\n';
}

/// The same model as LAMMPS commands. LAMMPS cuts a cubic cell's sphere only
/// at an integer radius in units of 2π/L (kmax/ewald), boundary shell
/// included, so the radius is rounded (paper: 5.99997 → 6); the compare
/// script reports both k-vector counts.
void write_lammps(std::ostream& in, const StatePoint& sp,
                  const EwaldSetting& es) {
    in << std::setprecision(17) << "pair_style born/coul/long " << es.cutoff
       << '\n';
    for (const auto& c : tosi_fumi())
        in << "pair_coeff " << c.type_i + 1 << ' ' << c.type_j + 1 << ' ' << c.A
           << ' ' << c.rho << ' ' << c.sigma << ' ' << c.C << ' ' << c.D
           << '\n';
    const long kmax = std::lround(k_sphere_radius(sp, es));
    in << "pair_modify shift yes\n"
       << "kspace_style ewald " << es.accuracy << '\n'
       << "kspace_modify gewald " << es.alpha << " kmax/ewald " << kmax << ' '
       << kmax << ' ' << kmax << '\n'
       << "neighbor " << es.skin << " bin\n"
       << "neigh_modify every 1 delay 0 check yes\n"
       << "timestep " << sp.dt << '\n'
       << "variable T equal " << sp.temperature << '\n';
}

/// Component wall [s] split into the report's buckets.
struct Buckets {
    double pair = 0, kspace = 0, integrate = 0, thermostat = 0, neigh = 0,
           other = 0;
};

Buckets bucket(const Profile& profile) {
    Buckets b;
    for (std::size_t i = 0; i < profile.size(); ++i) {
        const auto site = static_cast<SiteId>(i);
        const ProfileKey key = profile.key(site);
        const double s = profile.stat(site).total_s;
        if (profile.is_scope(site)) {
            // The thermostat runs inside gear_pc's launches.
            if (key.scope == "gear_pc/gauss"
                || key.scope == "gear_pc/curvature")
                b.thermostat += s;
            continue;
        }
        const std::string& name = key.component;
        if (name == "born" || name == "coul/long")
            b.pair += s;
        else if (name == "ewald")
            b.kspace += s;
        else if (name == "gear_pc")
            b.integrate += s;
        else if (name == "neighbor_list")
            b.neigh += s;
        else
            b.other += s;
    }
    b.integrate -= b.thermostat;
    return b;
}

/// Coulomb energy [eV] of the perfect lattice @p f under CoulLong +
/// KSpaceEwald at setting @p es (Born left out).
double lattice_coulomb_energy(cpu::Frame f, const EwaldSetting& es) {
    cpu::Evaluate eval;
    eval.set_units("metal");
    eval.set_neighbor(cpu::md::NeighborList<>{es.cutoff, es.skin, 1, 0, true});
    eval.set_evaluator(cpu::CoulLong{es.alpha, es.cutoff});
    eval.set_evaluator(cpu::KSpaceEwald{es.alpha, es.accuracy});
    eval.build();
    eval.run(f);
    return f.meta.get(kEnergy);
}

ATV_PERF_CASE(s, {"md.nacl-ewald",
                  Backend::cpu,
                  Scope::steady_loop,
                  "CPU MD steps of 512-ion molten NaCl, Born + CoulLong + "
                  "direct Ewald, GearPC (compare/nacl-ewald-lammps)",
                  {"liquid-paper", "liquid-accuracy", "fluid-paper",
                   "fluid-accuracy", "liquid-paper-config",
                   "liquid-accuracy-config"},
                  0.03,
                  1e-5}) {
    const std::string variant(s.variant());
    const auto dash = variant.find('-');
    const bool config = variant.ends_with("-config");
    const StatePoint sp = state_point(variant.substr(0, dash));
    const EwaldSetting es = ewald_setting(
        variant.substr(dash + 1, (config ? variant.size() - 7 : variant.size())
                                     - dash - 1),
        sp.length);
    // The configurational variants stop after ~460 steps from the lattice
    // (GearPC finds a negative ∇²U; see README.md): 50 steps per run keeps
    // the default warm-up and samples below that.
    const BigInt steps = s.steps(config ? 50 : 200);

    cpu::Frame frame = rock_salt(sp, 20031);
    s.artifact("data", [&](std::ostream& out) { write_data(out, frame, sp); });
    s.artifact("lammps", [&](std::ostream& out) { write_lammps(out, sp, es); });

    // NaCl Madelung constant (rock salt, nearest-neighbour distance r0 =
    // L/8): E = -(N/2) M k_e q² / r0 for the infinite crystal the periodic
    // 8³ cell tiles exactly (charge-neutral, dipole-free cell).
    constexpr double kMadelung = 1.747564594633182;
    const double k_e =
        units::from_style(units::Style::metal).coulomb_constant();
    const double madelung = -0.5 * kN * kMadelung * k_e / (sp.length / kSide);
    // Relative error budget: the real-space truncation erfc(α r_c) plus the
    // reciprocal accuracy, with a factor 3 margin.
    const double rtol = 3.0 * (std::erfc(es.alpha * es.cutoff) + es.accuracy);
    s.check_oracle(
        "madelung_energy", lattice_coulomb_energy(frame, es), madelung, 0.0,
        rtol, "eV",
        "NaCl Madelung constant 1.747564594633 (rock salt; e.g. Kittel, "
        "Introduction to Solid State Physics, ch. 3); rtol = 3 (erfc(alpha "
        "r_c) + Ewald accuracy), the setting's real- plus reciprocal-space "
        "truncation");

    cpu::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor(cpu::md::NeighborList<>{es.cutoff, es.skin, 1, 0, true});
    sim.set_evaluator(cpu::PairBorn{tosi_fumi(), es.cutoff});
    sim.set_evaluator(cpu::CoulLong{es.alpha, es.cutoff});
    sim.set_evaluator(cpu::KSpaceEwald{es.alpha, es.accuracy});
    if (config)
        sim.set_integrator(cpu::md::GearPC{
            sp.dt, cpu::md::ConfigurationalThermostat{sp.temperature, 100.0}});
    else
        sim.set_integrator(cpu::md::GearPC{
            sp.dt, cpu::md::GaussThermostat{cpu::md::GaussKind::Kinetic,
                                            sp.temperature, 0}});
    if (s.threads() > 0)
        sim.set_threads(s.threads());
    sim.build();
    s.instrument(sim);
    sim.run(frame, 0);
    // One untimed step: the Gauss constraint holds from the first step on.
    sim.run(frame, 1);
    s.warmup([&] { sim.run(frame, steps); });
    const double ke0 = frame.meta.get(kKinetic);
    s.measure(static_cast<double>(steps), "step",
              [&] { sim.run(frame, steps); });
    s.attach(sim);
    const double ke1 = frame.meta.get(kKinetic);

    s.metric("k_vectors", static_cast<double>(k_vector_count(sp, es)), "count");
    s.metric("k_sphere_radius", k_sphere_radius(sp, es), "2pi/L");
    s.metric("final_energy", frame.meta.get(kEnergy), "eV");
    if (s.timing() != ProfileLevel::off) {
        const Buckets b = bucket(sim.profile());
        const double to_ms =
            1e3 / static_cast<double>(steps * static_cast<BigInt>(s.repeats()));
        s.metric("pair_ms", b.pair * to_ms, "ms/step");
        s.metric("kspace_ms", b.kspace * to_ms, "ms/step");
        s.metric("integrate_ms", b.integrate * to_ms, "ms/step");
        s.metric("thermostat_ms", b.thermostat * to_ms, "ms/step");
        s.metric("neigh_ms", b.neigh * to_ms, "ms/step");
        s.metric("other_ms", b.other * to_ms, "ms/step");
        s.metric("loop_ms", sim.profile().loop_seconds() * to_ms, "ms/step");
    }
    if (!config)
        s.check_invariant(
            "gauss_kinetic_change", (ke1 - ke0) / ke0, 1e-6, "fraction",
            "the Gauss isokinetic constraint (Petravic eq. 9) holds E_kin "
            "constant; GearPC's corrector leaves a relative drift orders "
            "below 1e-6 over these runs, a broken multiplier does not");
}

} // namespace
