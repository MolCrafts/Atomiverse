/// @file benchmarks/perf/md/residency.cu
/// @brief Steady-state CUDA MD (md.residency) and the CUDA L-BFGS loop
///        (minimize.lbfgs), the cases of the iron-law-10 residency audit
///        (`python -m benchmarks profile nsys --audit residency`).
///
/// md.residency: build one MD driver for the variant, run --warmup warm-up
/// runs of 200 steps, then --repeats samples of --steps steps (default 400)
/// on the same trajectory. --size is the lattice side (side^3 LJ atoms,
/// side^3 molecules for water-settle / ethane-rattle; default 16). The
/// liquids start from a simple cubic lattice at twice the target
/// temperature, so they melt during the warm-up and the steady interval
/// rebuilds its neighbor list. Checks: the initial potential energy of the
/// variant's force field against cpu::Evaluate at the same settings, and the
/// NVE drift for lj-nve. Artifact final_state: positions, velocities,
/// potential and kinetic energy as hexadecimal floats (compare.py compares
/// two bitwise).
///
/// minimize.lbfgs: per-iteration cost of the CUDA L-BFGS loop from a
/// displaced lattice; each sample is a run of 200 + --steps iterations minus
/// a run of 200 (fresh driver and frame each), so setup cancels. Checks:
/// the energy the minimizer leaves on the Frame after the last long run
/// against cpu::Evaluate at those positions, and the energy and largest
/// force decrease from the displaced start.
#include <array>
#include <cmath>
#include <ostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/sllod_flow.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_fourier.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
#include "atomiverse/cuda/dynamics/brownian.cuh"
#include "atomiverse/cuda/dynamics/deform.cuh"
#include "atomiverse/cuda/dynamics/fix_langevin.cuh"
#include "atomiverse/cuda/dynamics/fix_rattle.cuh"
#include "atomiverse/cuda/dynamics/fix_settle.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover.cuh"
#include "atomiverse/cuda/dynamics/nose_hoover_nh.cuh"
#include "atomiverse/cuda/dynamics/nve_limit.cuh"
#include "atomiverse/cuda/dynamics/nvt_sllod.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/pme.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
#include "atomiverse/cuda/potentials/periodic_torsion.cuh"
#include "twin_tolerance.cuh"

using namespace ATV;
using namespace atv_perf;

namespace {

// Argon-like LJ liquid in LAMMPS `units metal` (eV, Å, ps, g/mol, K, bar),
// started from a simple cubic lattice at 2x the target temperature: it melts
// within the warm-up, so the steady interval rebuilds.
constexpr double kEps = 0.0104, kSigma = 3.4, kCutoff = 8.5, kDt = 0.002;
constexpr double kMass = 39.948;
constexpr double kTemperature = 120.0; // [K]
constexpr double kPressure = 1.0;      // [bar]
const units::UnitSystem kUnits = units::from_style("metal");

cpu::Frame make_liquid(int n_side, double density, bool charged) {
    const int n = n_side * n_side * n_side;
    const double box = std::cbrt(double(n) / density);
    const double spacing = box / double(n_side);
    cpu::Frame frame(n);
    std::mt19937_64 rng(20261029);
    std::normal_distribution<double> normal(0.0, 1.0);
    const double sigma_v =
        std::sqrt(kUnits.boltzmann_constant() * 2.0 * kTemperature
                  / (kUnits.kinetic_energy.scale() * kMass));
    double p[3] = {};
    int i = 0;
    for (int ix = 0; ix < n_side; ++ix)
        for (int iy = 0; iy < n_side; ++iy)
            for (int iz = 0; iz < n_side; ++iz, ++i) {
                frame.span(kAtom_x)[i] = (ix + 0.5) * spacing;
                frame.span(kAtom_y)[i] = (iy + 0.5) * spacing;
                frame.span(kAtom_z)[i] = (iz + 0.5) * spacing;
                frame.span(kAtom_mass)[i] = kMass;
                frame.span(kAtom_type)[i] = 0;
                frame.span(kAtom_tag)[i] = i;
                frame.span(kAtom_charge)[i] =
                    charged ? ((ix + iy + iz) % 2 ? 0.5 : -0.5) : 0.0;
                const double v[3] = {normal(rng) * sigma_v,
                                     normal(rng) * sigma_v,
                                     normal(rng) * sigma_v};
                frame.span(kAtom_vx)[i] = v[0];
                frame.span(kAtom_vy)[i] = v[1];
                frame.span(kAtom_vz)[i] = v[2];
                for (int d = 0; d < 3; ++d)
                    p[d] += v[d];
            }
    for (int k = 0; k < n; ++k) { // equal masses: remove the COM velocity
        frame.span(kAtom_vx)[k] -= p[0] / n;
        frame.span(kAtom_vy)[k] -= p[1] / n;
        frame.span(kAtom_vz)[k] -= p[2] / n;
    }
    frame.box = cpu::Box::cubic(box);
    frame.clear_tag_index();
    frame.rebuild_tag_index(0, frame.nlocal());
    return frame;
}

// ── Constrained molecular liquids (2 fs step, PME) ───────────────────────

/// Molecular cases are units metal too: one fs is 1e-3 ps; charges in e.
constexpr double kMolCutoff = 9.0, kMolAlpha = 0.3;
constexpr double kMolTemperature = 300.0; // [K]
constexpr double kDOH = 0.9572, kDHH = 1.5139;
constexpr double kCC = 1.529, kCH = 1.09, kHCC = 1.9321;

std::array<double, 3> rotate(std::array<double, 3> v, double a, double b,
                             double c) {
    v = {v[0], std::cos(a) * v[1] - std::sin(a) * v[2],
         std::sin(a) * v[1] + std::cos(a) * v[2]};
    v = {std::cos(b) * v[0] + std::sin(b) * v[2], v[1],
         -std::sin(b) * v[0] + std::cos(b) * v[2]};
    return {std::cos(c) * v[0] - std::sin(c) * v[1],
            std::sin(c) * v[0] + std::cos(c) * v[1], v[2]};
}

/// Place `side`^3 copies of a rigid molecule (`body`, centre-of-mass frame)
/// on a cubic lattice with jittered orientations and Maxwell velocities at
/// 300 K; tags equal rows. The constraints project the velocities on the
/// first step.
cpu::Frame molecular_lattice(int side, double spacing,
                             const std::vector<std::array<double, 3>>& body,
                             const std::vector<double>& mass,
                             const std::vector<int>& type,
                             const std::vector<double>& charge, double tilt) {
    const int per = static_cast<int>(body.size());
    const int n = side * side * side * per;
    const double L = side * spacing;
    cpu::Frame f(n);
    std::mt19937_64 rng(20261106);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> u(-tilt, tilt);
    double p[3] = {}, m_sum = 0.0;
    int i = 0;
    for (int ix = 0; ix < side; ++ix)
        for (int iy = 0; iy < side; ++iy)
            for (int iz = 0; iz < side; ++iz) {
                const double a = u(rng), b = u(rng), c = u(rng);
                const double com[3] = {(ix + 0.5) * spacing,
                                       (iy + 0.5) * spacing,
                                       (iz + 0.5) * spacing};
                for (int s = 0; s < per; ++s, ++i) {
                    const auto r =
                        rotate(body[static_cast<std::size_t>(s)], a, b, c);
                    const double m = mass[static_cast<std::size_t>(s)];
                    const double sv =
                        std::sqrt(kUnits.boltzmann_constant() * kMolTemperature
                                  / (kUnits.kinetic_energy.scale() * m));
                    const double v[3] = {normal(rng) * sv, normal(rng) * sv,
                                         normal(rng) * sv};
                    f.span(kAtom_x)[i] = std::fmod(com[0] + r[0] + L, L);
                    f.span(kAtom_y)[i] = std::fmod(com[1] + r[1] + L, L);
                    f.span(kAtom_z)[i] = std::fmod(com[2] + r[2] + L, L);
                    f.span(kAtom_vx)[i] = v[0];
                    f.span(kAtom_vy)[i] = v[1];
                    f.span(kAtom_vz)[i] = v[2];
                    f.span(kAtom_mass)[i] = m;
                    f.span(kAtom_type)[i] = type[static_cast<std::size_t>(s)];
                    f.span(kAtom_tag)[i] = i;
                    f.span(kAtom_charge)[i] =
                        charge[static_cast<std::size_t>(s)];
                    for (int d = 0; d < 3; ++d)
                        p[d] += m * v[d];
                    m_sum += m;
                }
            }
    for (int k = 0; k < n; ++k) {
        f.span(kAtom_vx)[k] -= p[0] / m_sum;
        f.span(kAtom_vy)[k] -= p[1] / m_sum;
        f.span(kAtom_vz)[k] -= p[2] / m_sum;
    }
    f.box = cpu::Box::cubic(L);
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    return f;
}

/// Rigid TIP3P water at ~1 g/cm³ (3.104 Å lattice); the O-H bonds and the
/// H-O-H angle exist for the exclusions only.
cpu::Frame make_water(int side) {
    const double half = 0.5 * kDHH, h = std::sqrt(kDOH * kDOH - half * half);
    const double m_o = 15.9994, m_h = 1.008, yo = 2 * m_h * h / (m_o + 2 * m_h);
    auto f = molecular_lattice(
        side, 3.104,
        {{0.0, yo, 0.0}, {-half, yo - h, 0.0}, {half, yo - h, 0.0}},
        {m_o, m_h, m_h}, {0, 1, 1}, {-0.834, 0.417, 0.417}, 0.3);
    for (int k = 0; k < f.nlocal() / 3; ++k) {
        f.add_bond(3 * k, 3 * k + 1, 0);
        f.add_bond(3 * k, 3 * k + 2, 0);
        f.add_angle(3 * k + 1, 3 * k, 3 * k + 2, 0);
    }
    f.build_special_list();
    return f;
}

/// Staggered OPLS-like ethane at the liquid density (4.5 Å lattice).
cpu::Frame make_ethane(int side) {
    const double tp = M_PI - kHCC;
    std::vector<std::array<double, 3>> body(8);
    body[0] = {-0.5 * kCC, 0.0, 0.0};
    body[1] = {0.5 * kCC, 0.0, 0.0};
    for (int k = 0; k < 3; ++k) {
        const double p1 = 2.0 * M_PI * k / 3.0, p2 = p1 + M_PI / 3.0;
        body[2 + k] = {-0.5 * kCC - kCH * std::cos(tp),
                       kCH * std::sin(tp) * std::cos(p1),
                       kCH * std::sin(tp) * std::sin(p1)};
        body[5 + k] = {0.5 * kCC + kCH * std::cos(tp),
                       kCH * std::sin(tp) * std::cos(p2),
                       kCH * std::sin(tp) * std::sin(p2)};
    }
    std::vector<double> mass(8, 1.008), charge(8, 0.06);
    std::vector<int> type(8, 1);
    for (int c = 0; c < 2; ++c) {
        mass[static_cast<std::size_t>(c)] = 12.011;
        charge[static_cast<std::size_t>(c)] = -0.18;
        type[static_cast<std::size_t>(c)] = 0;
    }
    auto f = molecular_lattice(side, 4.5, body, mass, type, charge, M_PI);
    for (int m = 0; m < f.nlocal() / 8; ++m) {
        const int b = 8 * m;
        f.add_bond(b, b + 1, 0);
        for (int h = 0; h < 3; ++h) {
            f.add_bond(b, b + 2 + h, 1);
            f.add_bond(b + 1, b + 5 + h, 1);
            f.add_angle(b + 2 + h, b, b + 1, 0);
            f.add_angle(b + 5 + h, b + 1, b, 0);
            for (int g = h + 1; g < 3; ++g) {
                f.add_angle(b + 2 + h, b, b + 2 + g, 1);
                f.add_angle(b + 5 + h, b + 1, b + 5 + g, 1);
            }
            for (int g = 0; g < 3; ++g)
                f.add_dihedral(b + 2 + h, b, b + 1, b + 5 + g, 0);
        }
    }
    f.build_special_list();
    return f;
}

void write_state(std::ostream& out, const cpu::Frame& f, int rebuilds) {
    out << std::hexfloat << "energy " << f.meta.get(kEnergy) << "\nkinetic "
        << f.meta.get(kKinetic) << "\nrebuilds " << std::dec << rebuilds
        << std::hexfloat << '\n';
    for (int i = 0; i < f.nlocal(); ++i)
        out << f.span(kAtom_x)[i] << ' ' << f.span(kAtom_y)[i] << ' '
            << f.span(kAtom_z)[i] << ' ' << f.span(kAtom_vx)[i] << ' '
            << f.span(kAtom_vy)[i] << ' ' << f.span(kAtom_vz)[i] << '\n';
}

/// Force-field classes of one backend, so the MD driver and both twins of
/// the initial-energy check are assembled by the same code.
struct CpuFF {
    using NeighborList = cpu::md::NeighborList<>;
    using PairLJCut = cpu::PairLJCut;
    using PairLJCutCoulLong = cpu::PairLJCutCoulLong;
    using KSpacePME = cpu::KSpacePME;
    using BondHarmonic = cpu::BondHarmonic;
    using AngleHarmonic = cpu::AngleHarmonic;
    using DihedralFourier = cpu::DihedralFourier;
};
struct CudaFF {
    using NeighborList = cuda::NeighborList;
    using PairLJCut = cuda::PairLJCut;
    using PairLJCutCoulLong = cuda::PairLJCutCoulLong;
    using KSpacePME = cuda::KSpacePME;
    using BondHarmonic = cuda::BondHarmonic;
    using AngleHarmonic = cuda::AngleHarmonic;
    using DihedralFourier = cuda::DihedralFourier;
};

enum class System { liquid, ions, water, ethane };

System system_of(std::string_view v) {
    if (v == "water-settle")
        return System::water;
    if (v == "ethane-rattle")
        return System::ethane;
    if (v == "ion-pme")
        return System::ions;
    return System::liquid;
}

double cutoff_of(System s) {
    return s == System::water || s == System::ethane ? kMolCutoff : kCutoff;
}

/// Edge of the cubic box make_system(s, side) builds [Å].
double box_length(System s, int side) {
    switch (s) {
    case System::water:
        return side * 3.104;
    case System::ethane:
        return side * 4.5;
    case System::ions:
    case System::liquid:
        break;
    }
    return std::cbrt(double(side) * side * side / 0.0177);
}

/// The minimum-image convention needs a box of at least twice the cutoff; a
/// smaller --size is not a smaller benchmark but a different model (an atom
/// meets its own images), so it is refused rather than timed.
void require_minimum_image(System s, int side) {
    const double box = box_length(s, side), need = 2.0 * cutoff_of(s);
    if (side < 1 || box < need)
        throw UsageError(
            "--size " + std::to_string(side) + ": box " + std::to_string(box)
            + " Å is below twice the cutoff (" + std::to_string(need) + " Å)");
}

cpu::Frame make_system(System s, int side) {
    switch (s) {
    case System::water:
        return make_water(side);
    case System::ethane:
        return make_ethane(side);
    case System::ions:
        return make_liquid(side, 0.0177, true);
    case System::liquid:
        break;
    }
    return make_liquid(side, 0.0177, false); // side^3 atoms
}

/// Mount the variant's force field (pair, PME, bonded) on @p d; PME goes
/// to @p kspace_phase.
template <class FF, class D, class P>
void add_force_field(D& d, System s, P kspace_phase) {
    switch (s) {
    case System::liquid:
        d.set_evaluator(typename FF::PairLJCut{kEps, kSigma, kCutoff});
        return;
    case System::ions: {
        constexpr double alpha = 0.3;
        d.set_evaluator(typename FF::PairLJCutCoulLong{
            {{0, 0, kEps, kSigma}}, alpha, kCutoff});
        d.on(kspace_phase).add(typename FF::KSpacePME{alpha, 1.0, 5}, 100);
        return;
    }
    case System::water:
        d.set_evaluator(typename FF::PairLJCutCoulLong{
            {{0, 0, 0.00660, 3.1507}, {1, 1, 0.0, 1.0}, {0, 1, 0.0, 1.0}},
            kMolAlpha,
            kMolCutoff});
        d.on(kspace_phase).add(typename FF::KSpacePME{kMolAlpha, 1.0, 5}, 100);
        return;
    case System::ethane:
        d.set_evaluator(
            typename FF::PairLJCutCoulLong{{{0, 0, 0.002862, 3.5},
                                            {1, 1, 0.001301, 2.5},
                                            {0, 1, 0.001930, 2.958}},
                                           kMolAlpha,
                                           kMolCutoff});
        d.on(kspace_phase).add(typename FF::KSpacePME{kMolAlpha, 1.0, 5}, 100);
        d.set_evaluator(typename FF::BondHarmonic{{11.62, 14.74}, {kCC, kCH}});
        d.set_evaluator(
            typename FF::AngleHarmonic{{1.626, 1.431}, {kHCC, 1.8814}});
        d.set_evaluator(typename FF::DihedralFourier{{{{0.0065, 3, 0.0}}}});
        return;
    }
}

/// Potential energy [eV] of @p frame under the variant's force field.
template <class FF, class Eval>
double single_point(System s, cpu::Frame frame) {
    Eval eval;
    eval.set_units("metal");
    eval.set_neighbor(typename FF::NeighborList{cutoff_of(s)});
    add_force_field<FF>(eval, s, evaluate::Phase::evaluate);
    eval.build();
    eval.run(frame);
    return frame.meta.get(kEnergy);
}

ATV_PERF_CASE(s, {"md.residency",
                  Backend::cuda,
                  Scope::steady_loop,
                  "steady-state CUDA MD steps (LJ, PME, constrained liquids)",
                  {"lj-nve", "lj-nh", "lj-npt", "lj-langevin", "lj-brownian",
                   "lj-deform", "lj-nvelimit", "lj-sllod", "ion-pme",
                   "water-settle", "ethane-rattle"},
                  0.03,
                  2e-5}) {
    const std::string name(s.variant());
    const int side = s.size(16);
    const BigInt steps = s.steps(400);
    constexpr BigInt kWarmSteps = 200;
    const System sys = system_of(name);
    require_minimum_image(sys, side);
    auto frame = make_system(sys, side);

    const double e_cpu = single_point<CpuFF, cpu::Evaluate>(sys, frame);
    const double e_cuda = single_point<CudaFF, cuda::Evaluate>(sys, frame);
    s.check_cpu_twin(
        "initial_potential_energy", e_cuda, e_cpu, 0.0, twin::energy_rtol(),
        "eV",
        "same force field, cutoff, PME grid and order on cpu::Evaluate; "
        "differs by summation order (FP64) or float accumulation");

    // The default reserve measures the initial list: the ordered water
    // lattice packs its clusters tightly, and the melted liquid needs ~6
    // directed cluster-pair entries per atom (74178 at --size 16, step ~730),
    // beyond that headroom. 10 per atom covers the liquid at any size; the
    // count per atom is intensive (density and cutoff only).
    const int reserve = sys == System::water ? 10 * frame.nlocal() : 0;
    cuda::NeighborList neighbor{cutoff_of(sys), -1.0, reserve};
    cuda::md::MD sim;
    sim.set_units("metal");
    sim.set_neighbor_ref(neighbor);
    add_force_field<CudaFF>(sim, sys, md::Phase::force);
    if (sys == System::water || sys == System::ethane) {
        const double dt = 0.002; // ps
        sim.set_integrator(cuda::md::VelocityVerlet{dt});
        if (sys == System::water) {
            cuda::md::FixSettle settle{dt, kDOH, kDHH};
            for (int k = 0; k < frame.nlocal() / 3; ++k)
                settle.add_water(3 * k, 3 * k + 1, 3 * k + 2);
            sim.set_observer(std::move(settle));
        } else {
            cuda::md::FixRattle rattle{dt};
            rattle.constrain_bond(1, kCH);
            sim.set_observer(std::move(rattle));
        }
    } else if (name == "lj-npt") {
        sim.set_integrator(cuda::md::NoseHooverNH{kTemperature, 100 * kDt,
                                                  kPressure, 1000 * kDt, kDt});
    } else if (name == "lj-brownian") {
        sim.set_integrator(cuda::md::Brownian{kDt, 1.0, kTemperature, 5});
    } else if (name == "lj-nvelimit") {
        sim.set_integrator(cuda::md::NVELimit{kDt, 0.05});
    } else if (name == "lj-sllod") {
        sim.set_integrator(cuda::md::NvtSllod{kTemperature, 100 * kDt, kDt,
                                              1e-3, md::kFlowXY, 3});
    } else {
        sim.set_integrator(cuda::md::VelocityVerlet{kDt});
    }
    if (name == "lj-nh")
        sim.set_thermostat(cuda::md::NoseHoover{kTemperature, 100 * kDt, kDt});
    if (name == "lj-langevin")
        sim.set_thermostat(cuda::md::FixLangevin{kTemperature, kTemperature,
                                                 100 * kDt, kDt, 5u});
    if (name == "lj-deform")
        sim.on(md::Phase::initial_integrate)
            .add(cuda::md::Deform{cuda::md::Deform::Mode::erate, 1e-4, kDt, 0},
                 200);
    sim.build();
    s.instrument(sim);

    sim.run(frame, 0); // initial forces and energies on the Frame
    s.warmup([&] { sim.run(frame, kWarmSteps); });
    const double e0 = frame.meta.get(kEnergy) + frame.meta.get(kKinetic);
    const int rebuilds0 = neighbor.rebuild_count();
    s.measure(static_cast<double>(steps), "step",
              [&] { sim.run(frame, steps); });
    s.attach(sim);
    s.metric("neighbor_rebuilds", neighbor.rebuild_count() - rebuilds0,
             "count");
    s.metric("atoms", frame.nlocal(), "count");
    if (name == "lj-nve") {
        const double t_ps = static_cast<double>(s.repeats() * steps) * kDt;
        const double e1 = frame.meta.get(kEnergy) + frame.meta.get(kKinetic);
        s.check_invariant("nve_drift", (e1 - e0) / (frame.nlocal() * t_ps),
                          1e-4, "eV/atom/ps",
                          "velocity Verlet at 2 fs on a truncated LJ liquid "
                          "conserves E_pot + E_kin to a bounded random walk; a "
                          "broken force/integrator pair drifts orders above");
    }
    s.artifact("final_state", [&](std::ostream& out) {
        write_state(out, frame, neighbor.rebuild_count());
    });
}

ATV_PERF_CASE(s,
              {"minimize.lbfgs",
               Backend::cuda,
               Scope::difference,
               "CUDA L-BFGS iterations (forces included), long minus short run",
               {"lbfgs", "lbfgs-ls"},
               0.03,
               2e-5}) {
    const int side = s.size(16);
    const BigInt steps = s.steps(400);
    constexpr BigInt kShort = 200;
    const bool line_search = s.variant() == "lbfgs-ls";
    require_minimum_image(System::liquid, side);
    // The lattice start is a stationary point: displace every row.
    auto displaced = [&] {
        auto f = make_liquid(side, 0.0177, false);
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<double> u(-0.4, 0.4);
        for (int i = 0; i < f.nlocal(); ++i) {
            f.span(kAtom_x)[i] += u(rng);
            f.span(kAtom_y)[i] += u(rng);
            f.span(kAtom_z)[i] += u(rng);
        }
        return f;
    };
    std::vector<BigInt> done;
    done.reserve(static_cast<std::size_t>(2 * s.repeats() + 2));
    cpu::Frame last = displaced(); // the frame of the latest run
    auto minimize = [&](BigInt budget) {
        auto& frame = last;
        frame = displaced();
        cuda::minimizer::Minimize min;
        min.set_units("metal");
        min.set_neighbor(cuda::NeighborList{kCutoff});
        min.set_evaluator(cuda::PairLJCut{kEps, kSigma, kCutoff});
        cuda::minimizer::LBFGS lbfgs{5, 0.01, 10};
        if (line_search)
            lbfgs.line_search();
        min.set_optimizer(std::move(lbfgs));
        min.build();
        done.push_back(min.run(frame, budget));
    };
    s.warmup([&] { minimize(2); }); // context, modules, graph capture
    done.clear();
    s.measure_difference(
        static_cast<double>(steps), "iteration", [&] { minimize(kShort); },
        [&] { minimize(kShort + steps); });
    for (std::size_t i = 0; i + 1 < done.size(); i += 2)
        if (done[i + 1] - done[i] != steps)
            throw std::runtime_error(
                "L-BFGS stopped before its budget: the short run did "
                + std::to_string(done[i]) + " of " + std::to_string(kShort)
                + " iterations, the long run " + std::to_string(done[i + 1])
                + " of " + std::to_string(kShort + steps) + " (lower --steps)");

    auto max_force = [](const cpu::Frame& f) {
        double m = 0;
        for (int i = 0; i < f.nlocal(); ++i)
            m = std::max({m, std::abs(double(f.span(kAtom_fx)[i])),
                          std::abs(double(f.span(kAtom_fy)[i])),
                          std::abs(double(f.span(kAtom_fz)[i]))});
        return m;
    };
    // Energies and forces at a geometry, on cpu::Evaluate.
    auto evaluated = [](cpu::Frame f) {
        cpu::Evaluate eval;
        eval.set_units("metal");
        eval.set_neighbor(CpuFF::NeighborList{kCutoff});
        add_force_field<CpuFF>(eval, System::liquid, evaluate::Phase::evaluate);
        eval.build();
        eval.run(f);
        return f;
    };
    const cpu::Frame at_start = evaluated(displaced());
    // The last measured run is the long one (kShort + steps iterations).
    const cpu::Frame at_end = evaluated(last);
    const double e_start = at_start.meta.get(kEnergy);
    const double e_cpu = at_end.meta.get(kEnergy);
    s.check_cpu_twin("final_potential_energy", last.meta.get(kEnergy), e_cpu,
                     0.0, twin::energy_rtol(), "eV",
                     "cpu::Evaluate at the positions the CUDA minimizer "
                     "committed: its reported energy is that geometry's; "
                     "summation order (FP64) or float arithmetic apart");
    s.check_invariant("energy_increase", std::max(0.0, e_cpu - e_start), 0.0,
                      "eV",
                      "L-BFGS descends from the displaced lattice: a final "
                      "energy above the start is a broken step");
    s.check_invariant(
        "max_force_ratio",
        std::max(0.0, max_force(at_end) / max_force(at_start) - 0.5), 0.0,
        "fraction",
        "200 + --steps L-BFGS iterations from a 0.4 A "
        "displacement leave the largest force well below half "
        "its start; a stalled optimizer does not");
}

} // namespace
