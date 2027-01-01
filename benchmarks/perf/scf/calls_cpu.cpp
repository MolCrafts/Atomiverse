/// @file benchmarks/perf/scf/calls_cpu.cpp
/// @brief One public quantum chemistry call on the CPU, one row each.
///
/// A row becomes the case `scf.<name>-cpu`. To add a method, write one row:
///
///     ATV_CALL(name, molecule, size, { body that returns one number })
///
/// The body gets a fresh `Frame& frame` and builds its methods, so a sample is
/// everything a user waits for. The default --size counts waters 4 Å apart,
/// hydrogen atoms for neutral and cationic chains, or fused rings for acenes.
/// The metric `value` is an energy, excitation or norm to compare with another
/// program. Every case checks that exchanging the axes preserves this value.
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <numbers>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <xtensor-blas/xlinalg.hpp>
#include <xtensor/io/xnpy.hpp>

#include "acene.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/frame/group_mask.h"
#include "atomiverse/cpu/observe/esp_charges.h"
#include "atomiverse/cpu/observe/lowdin.h"
#include "atomiverse/cpu/scf/adc.h"
#include "atomiverse/cpu/scf/bse.h"
#include "atomiverse/cpu/scf/counterpoise.h"
#include "atomiverse/cpu/scf/dhf.h"
#include "atomiverse/cpu/scf/dmet.h"
#include "atomiverse/cpu/scf/f12.h"
#include "atomiverse/cpu/scf/g0w0.h"
#include "atomiverse/cpu/scf/gf2.h"
#include "atomiverse/cpu/scf/mbd.h"
#include "atomiverse/cpu/scf/methods.h"
#include "atomiverse/cpu/scf/response.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "atomiverse/cpu/scf/tkatchenko_scheffler.h"
#include "atomiverse/cpu/scf/uhf.h"
#include "pentadienyl.h"
#include "polyglycine.h"
#include "uhf_tda.h"
#include "water_chain.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;
using cpu::Frame;
using cpu::xc::XCType;

Frame hcl_chain(int count)
{
    Frame frame(2 * count);
    frame.box = cpu::Box::cubic(20.0 + 4.0 * count);
    for (int i = 0; i < 2 * count; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i % 2 ? 1 : 17;
        const int molecule = i / 2;
        frame.span(kAtom_x)[i] = 4.0 * molecule;
        frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = i % 2 ? 1.35 : 0.;
    }
    return frame;
}

Frame waters(int count) { return water_chain::make(count); }

Frame methanols(int count)
{
    constexpr int numbers[]{6, 8, 1, 1, 1, 1};
    constexpr double mass[]{12.011, 15.999, 1.008, 1.008, 1.008, 1.008};
    constexpr double xyz[][3] = {{.02, .18, .1},       {2.61, .53, .48},   {-.84, 1.89, -.25},
                                 {-.38, -1.16, -1.51}, {-.93, -.36, 1.84}, {3.38, -1.1, .72}};
    Frame frame(6 * count);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int atom = i % 6;
        const int molecule = i / 6;
        frame.span(kAtom_atomic_number)[i] = numbers[atom];
        frame.span(kAtom_mass)[i] = mass[atom];
        frame.span(kAtom_x)[i] = xyz[atom][0] * units::kBohrInAngstrom;
        frame.span(kAtom_y)[i] = xyz[atom][1] * units::kBohrInAngstrom;
        frame.span(kAtom_z)[i] = (xyz[atom][2] + 9.0 * molecule) * units::kBohrInAngstrom;
    }
    return frame;
}

/// Center the 1.40 Å rings and 1.08 Å C-H bonds at the origin for exact inversion partners.
Frame centered_acene(int rings)
{
    cpu::Frame frame(6 * rings + 6);
    frame.box = cpu::Box::cubic(1000.);
    int atom = 0;
    auto add = [&](int z, double x, double y) {
        frame.span(kAtom_atomic_number)[atom] = z;
        frame.span(kAtom_x)[atom] = x;
        frame.span(kAtom_y)[atom] = y;
        frame.span(kAtom_z)[atom] = 0;
        ++atom;
    };
    for (int i = 0; i <= 2 * rings; ++i)
    {
        const double x = .7 * std::numbers::sqrt3 * (i - rings);
        for (int sign : {1, -1})
        {
            const double y = .7 * (1 + i % 2) * sign;
            add(6, x, y);
            if (i % 2)
            {
                add(1, x, y + sign * 1.08);
            }
            else if (i == 0 || i == 2 * rings)
            {
                add(1, x + std::copysign(.54 * std::numbers::sqrt3, x), y + sign * .54);
            }
        }
    }
    return frame;
}

/// Alternating 1.4 and 2.8 bohr bonds. Each consecutive triple forms a fragment.
Frame hydrogen_chain(int count)
{
    if (count % 2 != 0 || count > 3 * std::numeric_limits<int>::digits)
        throw UsageError("DMET needs an even --size with one positive group bit per fragment");
    Frame frame(count);
    frame.box = cpu::Box::cubic(150.0);
    frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
    for (int i = 0; i < count; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_mass)[i] = 1.008;
        frame.span(kAtom_x)[i] = 0;
        frame.span(kAtom_y)[i] = 0;
        const int pair_index = i / 2;
        frame.span(kAtom_z)[i] = (4.2 * pair_index + 1.4 * (i % 2)) / units::kAngstromInBohr;
        frame.span(cpu::kAtomGroupMask)[i] = 1 << (i / 3);
    }
    return frame;
}

/// Zigzag C_n H_2n O chain in Å. Each oracle pin fixes the carbon count.
template <int carbons>
Frame alkanal(int count)
{
    if (count != carbons)
        throw UsageError("the alkanal benchmark requires its default --size");
    Frame frame(3 * carbons + 1);
    frame.box = cpu::Box::cubic(20.);
    int row = 0;
    auto atom = [&](int z, double x, double y, double height) {
        frame.span(kAtom_atomic_number)[row] = z;
        frame.span(kAtom_mass)[row] = z == 6 ? 12. : z == 8 ? 16. : 1.;
        frame.span(kAtom_x)[row] = x;
        frame.span(kAtom_y)[row] = y;
        frame.span(kAtom_z)[row] = height;
        ++row;
    };
    atom(6, 0., 0., 0.);
    atom(8, -.64, 1.028, .01);
    atom(1, -.58, -.94, -.02);
    double x = 0.;
    double y = 0.;
    for (int j = 1; j < carbons; ++j)
    {
        const bool odd = j % 2 != 0;
        x += odd ? 1.51 : .54;
        y += odd ? 0. : 1.43;
        atom(6, x, y, 0.);
        for (double height : {.89, -.89})
            atom(1, x + (odd ? .36 : -.36), y + (odd ? -.52 : .52), height);
    }
    const bool odd = carbons % 2 != 0;
    atom(1, x + (odd ? 1.09 : .38), y + (odd ? 0. : 1.02), .02);
    return frame;
}

/// Replace the last water with OH pointing along negative x.
Frame waters_with_oh(int count)
{
    Frame frame = waters(count);
    frame.set_nlocal(frame.nlocal() - 1);
    const int h = frame.nlocal() - 1;
    frame.span(kAtom_x)[h] -= 0.96;
    frame.span(kAtom_y)[h] = 0.0;
    frame.span(kAtom_z)[h] = frame.span(kAtom_z)[h - 1];
    return frame;
}

/// OH (1.83 bohr along z) 4 Å before the first of count parallel waters.
Frame parallel_oh(int count)
{
    auto frame = waters(count + 1);
    frame.set_nlocal(frame.nlocal() - 1);
    const int oxygen_site = frame.nlocal() - 2;
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_x)[oxygen_site + i] = -4.0;
        frame.span(kAtom_y)[oxygen_site + i] = 0.0;
        frame.span(kAtom_z)[oxygen_site + i] = i * 1.83 / units::kAngstromInBohr;
    }
    return frame;
}

Frame solvated(int solute_atoms, int count)
{
    const Frame chain = waters(count);
    Frame frame(solute_atoms + chain.nlocal());
    frame.box = chain.box;
    for (int i = 0; i < chain.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i + solute_atoms] = chain.span(kAtom_atomic_number)[i];
        frame.span(kAtom_mass)[i + solute_atoms] = chain.span(kAtom_mass)[i];
        for (const auto& key : {kAtom_x, kAtom_y, kAtom_z})
            frame.span(key)[i + solute_atoms] = chain.span(key)[i];
    }
    return frame;
}

/// Two atoms along z, 6 Å beside `count` waters.
Frame diatomic(int number, double bond, int count)
{
    Frame frame = solvated(2, count);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = number;
        frame.span(kAtom_mass)[i] = 2.0 * number;
        frame.span(kAtom_x)[i] = -6;
        frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = i * bond;
    }
    return frame;
}

Frame hydrogen_triangle(int count)
{
    Frame frame = solvated(3, count);
    const double radius = 4 * units::kBohrInAngstrom / std::numbers::sqrt3;
    for (int i = 0; i < 3; ++i)
    {
        const double angle = 2 * std::numbers::pi * i / 3;
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_mass)[i] = 1.008;
        frame.span(kAtom_x)[i] = -6.;
        frame.span(kAtom_y)[i] = radius * std::cos(angle);
        frame.span(kAtom_z)[i] = radius * std::sin(angle);
    }
    return frame;
}

/// Cl at the origin and count HCl molecules staggered along z at 4 Å intervals.
Frame chlorine_cluster(int count)
{
    Frame frame(2 * count + 1);
    frame.box = cpu::Box::cubic(20.0 + 4.0 * count);
    const auto atom = [&](int i, int number, double x, double y, double z) {
        frame.span(kAtom_atomic_number)[i] = number;
        frame.span(kAtom_mass)[i] = number == 17 ? 35.45 : 1.008;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = z;
    };
    atom(0, 17, 0, 0, 0);
    for (int j = 0; j < count; ++j)
    {
        const double dy = 0.8 * (j % 2);
        atom(2 * j + 1, 1, 2.27, 0.41 + dy, -0.19 + 4.0 * j);
        atom(2 * j + 2, 17, 3.42, 0.91 + dy, 0.16 + 4.0 * j);
    }
    return frame;
}

Frame axial_hydroxyl(int count)
{
    Frame frame = diatomic(8, 0.97, count);
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_x)[i] = -2.1;
        frame.span(kAtom_z)[i] += 0.1;
    }
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_mass)[0] = 15.999;
    frame.span(kAtom_mass)[1] = 1.008;
    return frame;
}

/// LiH at the minimum singlet gap with a chain of water molecules.
Frame lithium_hydride(int count)
{
    auto frame = diatomic(1, 2.78, count);
    frame.span(kAtom_atomic_number)[0] = 3;
    frame.span(kAtom_mass)[0] = 6.94;
    frame.span(kAtom_mass)[1] = 1.008;
    return frame;
}

/// OH radical hydrogen bonded to a water, followed by waters 3.7 Å apart.
Frame hydrated_oh(int count)
{
    Frame frame(2 + 3 * count);
    frame.box = cpu::Box::cubic(20.0 + 3.7 * count);
    const auto atom = [&](int i, int number, double x, double y, double z) {
        frame.span(kAtom_atomic_number)[i] = number;
        frame.span(kAtom_mass)[i] = number == 8 ? 16 : 1;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_y)[i] = y;
        frame.span(kAtom_z)[i] = z;
    };
    atom(0, 8, 0, 0, 0);
    atom(1, 1, 0.88, 0.36, 0.20);
    for (int j = 0; j < count; ++j)
    {
        const double dx = 3.7 * j;
        atom(2 + 3 * j, 8, 2.66 + dx, 0.69, 0.41);
        atom(3 + 3 * j, 1, 3.03 + dx, 1.55, 0.63);
        atom(4 + 3 * j, 1, 3.20 + dx, 0.03, 0.85);
    }
    return frame;
}

Frame hydrogen_fluoride_chain(int count)
{
    Frame frame(2 * count);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = i % 2 ? 1 : 9;
        const int molecule = i / 2;
        frame.span(kAtom_x)[i] = 3.5 * molecule + .917 * (i % 2);
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0.;
    }
    return frame;
}

Frame oxygen(int count) { return diatomic(8, 1.207, count); } ///< triplet
// Hydrogen-bonded chain with one O-H directed at the next oxygen (2.8 Å).
// The triplet starts with an O2 molecule, which stays in place.
template <Frame (*molecule)(int)>
Frame bonded_waters(int count)
{
    auto frame = molecule(count);
    const int first_water = frame.nlocal() - 3 * count;
    for (int water = 0; water < count; ++water)
    {
        const int i = first_water + 3 * water;
        const double x = 2.8 * water;
        frame.span(kAtom_x)[i] = x;
        frame.span(kAtom_x)[i + 1] = x + 0.9572;
        frame.span(kAtom_x)[i + 2] = x - 0.2399872;
        frame.span(kAtom_y)[i] = frame.span(kAtom_y)[i + 1] = 0;
        frame.span(kAtom_y)[i + 2] = 0.927297;
        frame.span(kAtom_z)[i] = frame.span(kAtom_z)[i + 1] = frame.span(kAtom_z)[i + 2] = 0;
    }
    return frame;
}

Frame stretched_oxygen(int count)
{
    if (count > 32)
        throw UsageError("--size must be in [1, 32]");
    return diatomic(8, 1.8, count);
}
Frame iodine(int count) { return diatomic(53, 2.666, count); }

/// OH radical beside asymmetric waters to break the monomer mirror planes.
Frame hydroxyl(int count)
{
    Frame frame(3 * count + 2);
    frame.box = cpu::Box::cubic(std::max(40., 4. * count + 20.));
    constexpr double xyz[5][3] = {
        {-2.77, .23, .39}, {-1.81, .16, .26}, {.05, .02, .11}, {.03, .80, -.47}, {-.06, -.72, -.51}};
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const int site = i < 2 ? i : 2 + (i - 2) % 3;
        const int molecule = i < 2 ? 0 : (i - 2) / 3;
        const bool is_oxygen = site == 0 || site == 2;
        frame.span(kAtom_atomic_number)[i] = is_oxygen ? 8 : 1;
        frame.span(kAtom_mass)[i] = is_oxygen ? 15.999 : 1.008;
        frame.span(kAtom_x)[i] = 4. * molecule + xyz[site][0];
        frame.span(kAtom_y)[i] = xyz[site][1];
        frame.span(kAtom_z)[i] = xyz[site][2];
    }
    return frame;
}

/// Add waters in shell order around a doublet OH (coordinates in Å).
Frame hydroxyl_shells(int count)
{
    constexpr double xyz[][3] = {{0, 0, 0},          {0, 0, .97},         {2.78, 0, .24},     {1.83, 0, .16},
                                 {3.11, 0, -.66},    {-2.9, 0, .41},      {-1.96, 0, .21},    {-3.22, 0, -.49},
                                 {.34, 0, 3.81},     {1.23, 0, 4.17},     {-.24, 0, 4.57},    {.21, 0, -2.85},
                                 {.12, 0, -1.9},     {1.13, 0, -3.1},     {5.56, 0, .41},     {4.61, 0, .32},
                                 {5.89, 0, 1.3},     {-5.68, 0, .29},     {-4.73, 0, .36},    {-6.04, 0, 1.17},
                                 {.05, 3.70, .11},   {.03, 4.48, -.47},   {-.06, 2.96, -.51}, {.05, -3.70, .11},
                                 {.03, -4.48, -.47}, {-.06, -2.96, -.51}, {8.34, 0, .24},     {7.39, 0, .16},
                                 {8.67, 0, -.66},    {-8.46, 0, .41},     {-7.52, 0, .21},    {-8.78, 0, -.49}};
    if (count > (static_cast<int>(std::size(xyz)) - 2) / 3)
        throw UsageError("too many waters for the hydroxyl hydration shells");
    Frame frame(3 * count + 2);
    frame.box = cpu::Box::cubic(40.);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const bool oxygen = i == 0 || i % 3 == 2;
        frame.span(kAtom_atomic_number)[i] = oxygen ? 8 : 1;
        frame.span(kAtom_mass)[i] = oxygen ? 15.999 : 1.008;
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    return frame;
}

/// Replace the first water by OH with a 0.96966 Å bond along the dipole axis.
Frame hydroxyl_chain(int count)
{
    if (count > 64 || water_chain::planned_bytes(7 * count - 1) > 128.0 * (1ULL << 30))
        throw UsageError("water chain outside 128 GiB dense workspace budget");
    auto frame = water_chain::aligned(count);
    for (int i = 3; i < frame.nlocal(); ++i)
        frame.copy_row(i - 1, i);
    frame.set_nlocal(frame.nlocal() - 1);
    frame.span(kAtom_y)[1] = 0;
    frame.span(kAtom_z)[1] = -0.85236;
    return frame;
}

/// Spin-up and spin-down electrons of `oxygen`.
std::pair<int, int> triplet(const Frame& frame)
{
    const int waters = (frame.nlocal() - 2) / 3;
    return {5 * waters + 9, 5 * waters + 7};
}

template <class Method>
Method ready(Method method)
{
    method.set_convergence(1e-10, 1e-7);
    method.set_max_iter(200);
    return method;
}

RHF rhf(BasisSet basis = BasisSet::STO3G) { return ready(RHF{basis}); }

RKS rks(XCType functional) { return ready(RKS{BasisSet::STO3G, functional}); }

UKS uks(const Frame& frame, XCType functional)
{
    const auto [up, down] = triplet(frame);
    return ready(UKS{BasisSet::STO3G, up, down, functional});
}

/// The method after its SCF.
template <class Method>
Method solved(Method method, Frame& frame)
{
    method.calc_energy(frame);
    if (!method.converged())
        throw std::runtime_error("the SCF did not converge");
    return method;
}

/// Doublet cation of C_n H_2n O (8n + 7 electrons).
UKS alkanal_cation(Frame& frame)
{
    const int carbons = (frame.nlocal() - 1) / 3;
    const int alpha = 4 * carbons + 4;
    UKS mf{BasisSet::STO3G, alpha, alpha - 1, XCType::LSDA, 1};
    mf.set_init_guess(InitGuess::MINAO);
    mf.set_max_iter(200);
    mf.set_convergence(1e-11, 1e-9);
    mf.set_grid(99, 770);
    return solved(std::move(mf), frame);
}

/// Hartree energy of a method, or of a density functional.
template <class Method>
double energy(Method method, Frame& frame)
{
    return solved(std::move(method), frame).energy();
}

template <class Method>
double cpcm_energy(Method method, Frame& frame)
{
    method.set_convergence(1e-11, 1e-9);
    method.set_max_iter(200);
    method.set_damping(0);
    method.set_diis(8, 1);
    WithSolvent sol{std::move(method), SolventModel::CPCM, 78.4};
    const auto result = sol.calc_energy(frame);
    if (!result.converged)
        throw std::runtime_error("SCF in C-PCM did not converge");
    return result.energy_ha;
}

template <class Numbers>
double magnitude(const Numbers& numbers)
{
    return std::sqrt(std::inner_product(numbers.begin(), numbers.end(), numbers.begin(), 0.0));
}

template <class Method>
double spherical_hessian(Method hf, Frame& frame)
{
    hf.set_convergence(1e-11, 1e-8);
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_diis(12, 1);
    hf.set_damping(0.15);
    return magnitude(Hessian{hf}.run(frame).hessian);
}

template <class Method>
double m06_force_norm(Method ks, Frame& frame)
{
    ks.set_grid(GridLevel::Fine);
    ks.set_init_guess(InitGuess::MINAO);
    ks.set_damping(0);
    ks.set_diis(8, 1);
    ks.set_convergence(1e-11, 1e-8);
    ks.set_max_iter(200);
    const auto gradient = ks.calc_forces(frame);
    if (!ks.converged())
        throw std::runtime_error("M06-2X did not converge");
    return magnitude(gradient.forces);
}

template <class Method>
double force_norm(Method& method, Frame& frame, InitGuess guess)
{
    method.set_init_guess(guess);
    method.set_damping(0.0);
    method.set_diis(8, 1);
    method.set_convergence(1e-11, 1e-8);
    method.set_max_iter(200);
    const double norm = magnitude(method.calc_forces(frame).forces);
    // These geometries are off equilibrium. A zero vector would pass the axis check.
    if (!method.converged() || !std::isfinite(method.energy()) || !std::isfinite(norm) || norm == 0.0)
    {
        throw std::runtime_error(method.x2c() ? "Invalid UHF X2C force calculation"
                                              : "Invalid RI-JK force calculation");
    }
    return norm;
}

/// The electrons and orbitals of one water: four of each around the gap.
constexpr int kActive = 4;

/// `call` gets the frame, and as an optional second argument whether its axes were exchanged.
double measure(Session& s, auto molecule, int size, const auto& call,
               const std::function<void(Session&, int, double)>& check = {})
{
    const int count = s.size(size);
    if (count < 1)
        throw UsageError("--size must be >= 1");
    const Frame start = molecule(count);
    const auto number = [&call](Frame& frame, bool exchanged) -> double {
        if constexpr (std::is_invocable_v<decltype(call), Frame&, bool>)
        {
            return call(frame, exchanged);
        }
        else
        {
            return call(frame);
        }
    };
    double value = 0;
    const auto run = [&] {
        Frame frame = start;
        value = number(frame, false);
    };
    s.warmup(run);
    s.measure(1, "call", run);
    Frame turned = start;
    const std::array axes{kAtom_x, kAtom_y, kAtom_z};
    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const auto from = start.span(axes[axis]);
        auto to = turned.span(axes[(axis + 1) % 3]);
        for (int i = 0; i < start.nlocal(); ++i)
            to[i] = from[i];
    }
    s.metric("atoms", start.nlocal(), "count");
    s.metric("value", value, "");
    if (check)
        check(s, count, value);
    s.check_invariant("turned", number(turned, true) - value, 1e-6 * std::max(1.0, std::abs(value)), "",
                      "the same molecules with x, y and z exchanged give the same number");
    return value;
}

#define ATV_CALL(NAME, MOLECULE, SIZE, ...)                                                                            \
    ATV_PERF_CASE(s, {"scf." NAME "-cpu", Backend::cpu, Scope::warm_e2e, #MOLECULE, {"default"}, 0.03, 1e-4})          \
    {                                                                                                                  \
        measure(s, MOLECULE, SIZE, [](Frame& frame)->double __VA_ARGS__);                                              \
    }                                                                                                                  \
    static_assert(true)

double mbd_energy(MBD model, const Frame& frame)
{
    const double value = model.calc_energy(frame);
    if (!std::isfinite(value) || value >= 0 ||
        model.screened_alpha().size() != static_cast<std::size_t>(frame.nlocal()))
        throw std::runtime_error("Invalid MBD result");
    for (double alpha : model.screened_alpha())
    {
        if (!std::isfinite(alpha) || alpha <= 0)
            throw std::runtime_error("Invalid MBD polarizability");
    }
    return value;
}

// atv_perf run --case scf.mbd-cpu --size 420 --threads 1 --warmup 1 --repeats 1
// 420 waters (1260 atoms), 4 Å spacing, fixed ratios, beta=.83, a=6, 15 nodes.
// AMD EPYC 9655, one thread each, best of five alternating measurements.
// Atomiverse 5.15599 s, libMBD 0.16.0 cmbd_mbd_scs_energy 40.7176 s.
ATV_CALL("mbd", waters, 420, {
    frame.box = {};
    frame.block("atoms").insert(cpu::kAtomHirshfeldRatio.key, cpu::kHirshfeldRatioColumn);
    const auto ratios = frame.span(cpu::kAtomHirshfeldRatio);
    // The first OHH of the molecular TS dimer, fixed for each monomer.
    constexpr double volume[]{.28265308500306546, .38946966823297374, .3441629368290025};
    for (int i = 0; i < frame.nlocal(); ++i)
        ratios[i] = volume[i % 3];
    return mbd_energy(MBD{}, frame);
});

// atv_perf run --case scf.mbd-density-cpu --size 15 --threads 1 --warmup 1 --repeats 1
// 15 methanols (90 atoms), 9 Bohr spacing, RHF/STO-3G thresholds 1e-11 and 1e-12, beta=.83, a=6, 15 nodes.
// AMD EPYC 9655, one thread each, best of five alternating measurements. Atomiverse 9.03382 s,
// PySCF 2.15.1 with signed level 3, HORTON 2.3.5 neutral tables and libMBD 0.16.0 rsSCS 66.7663 s.
ATV_PERF_CASE(
    s, {"scf.mbd-density-cpu", Backend::cpu, Scope::warm_e2e, "RHF/STO-3G density and MBD@rsSCS on methanol", {"pbe"}})
{
    measure(
        s, methanols, 15,
        [&](Frame& frame) {
            RHF hf{BasisSet::STO3G, 0, 1e-11, 150};
            hf.set_convergence(1e-11, 1e-12);
            if (s.threads() > 0)
                hf.set_threads(s.threads());
            return mbd_energy(MBD{hf}, frame);
        },
        [](Session& session, int count, double value) {
            if (count == 4)
            {
                session.check_oracle(
                    "dispersion", value, -0.0065021312271618115, 1e-8, 0, "Ha",
                    "PySCF 2.15.1 RHF/STO-3G level 3, HORTON 2.3.5 neutral tables, libMBD 0.16.0 rsSCS");
            }
        });
}

// atv_perf run --case scf.mbd-forces-cpu --size 9 --threads 1 --warmup 0 --repeats 1
// Nine methanols (54 atoms), 9 Bohr spacing, RHF/STO-3G (1e-11 Ha, 1e-9 residual),
// signed level 3, beta=.83, a=6, 15 nodes. After a one-molecule warm-up, best of five
// alternating calls on one AMD EPYC 9655 thread, load 13–104. Atomiverse 42.1047 s,
// PySCF 2.15.1 (analytic gradients, dense singlet response) + libMBD 0.16.0 96.0592 s.
ATV_CALL("mbd-forces", methanols, 9, {
    RHF hf{BasisSet::STO3G, 0, 1e-11, 200};
    hf.set_convergence(1e-11, 1e-9);
    return magnitude(MBD{hf}.calc_forces(frame).forces);
});

// Hartree-Fock and its options
// Ten HF molecules (20 atoms), 6-31G. Alternate the following call and PySCF once to warm up,
// then five times, pooling the five native JSON samples for suite.py add.
// atv_perf run --case scf.dhf-point-cpu --size 10 --threads 1 --warmup 0 --repeats 1 --json sample.json
// PySCF 2.15.1 DHF.kernel(dm0=init_guess_by_1e()), full metric at 1e-9, direct_scf_tol=1e-15,
// conv_check=False, energy/gradient thresholds 1e-11/1e-8 Ha. AMD EPYC 9655, one thread each.
// Best times including the core guess were 8.95478 s for Atomiverse and 67.4508 s for PySCF.
ATV_PERF_CASE(s, {"scf.dhf-point-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Dirac–Coulomb energy of a 6-31G HF chain with point nuclei",
                  {"hf-chain"},
                  0.03,
                  1e-4})
{
    measure(
        s,
        [](int count) {
            Frame frame(2 * count);
            for (int i = 0; i < 2 * count; ++i)
            {
                frame.span(kAtom_atomic_number)[i] = i % 2 ? 1 : 9;
                const int molecule = i / 2;
                frame.span(kAtom_x)[i] = 7.5 * molecule * units::kBohrInAngstrom;
                frame.span(kAtom_y)[i] = 0.;
                frame.span(kAtom_z)[i] = 1.73 * (i % 2) * units::kBohrInAngstrom;
            }
            return frame;
        },
        10,
        [](Frame& frame, bool) {
            DHF method{BasisSet::Pople631G, 0, 1e-11, 200, {}, 1e-8};
            return method.calc_energy(frame).energy_ha;
        },
        [](Session& session, int count, double value) {
            if (count == 10)
            {
                session.check_oracle("energy", value, -1000.721272551297, 1e-8, 0., "Ha",
                                     "PySCF 2.15.1 full Dirac–Coulomb, full metric at 1e-9, core guess");
            }
        });
}

// atv_perf run --case scf.dhf-forces-cpu --size 11 --threads 1 --warmup 0 --repeats 1
// 11 HF (22 atoms), STO-3G, point nuclei, core guess, full Coulomb, 1e-11 Ha and 1e-8 orbital residual.
// AMD EPYC 9655, one thread each, best of five alternating calls after warmup at load 82–220.
// Native 7.00015 s, PySCF 2.15.1 DHF kernel plus analytic gradient 85.5166 s.
ATV_CALL("dhf-forces", hydrogen_fluoride_chain, 11, {
    DHF method{BasisSet::STO3G, 0, 1e-11, 200, {}, 1e-8};
    const double norm = magnitude(method.calc_forces(frame).forces);
    if (!std::isfinite(norm) || norm == 0.)
        throw std::runtime_error("Invalid DHF force norm");
    return norm;
});

// atv_perf run --case scf.ao-cross-overlap-cpu --size 128 --threads 1 --warmup 0 --repeats 1 --param occupied=C.npy
// H-(Gly)128-OH, 899 atoms, 5389 to 9112 AOs. Both programs use the same 1925 occupied
// 6-31G RHF columns (energy tolerance 1e-11 Ha, residual 1e-8 Ha). Omit occupied and pass
// --artifacts DIR to solve once and save occupied.npy for replay and projected.npy for comparison.
// One warm-up pair then five alternating pairs with PySCF 2.15.1 project_mo_nr2nr.
// AMD EPYC 9655, one thread each, best times 11.9991 s here and 71.0011 s for PySCF.
ATV_PERF_CASE(s, {"scf.ao-cross-overlap-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Project occupied polyglycine RHF orbitals from 6-31G to distorted def2-SVP",
                  {"default"}})
{
    const int residues = s.size(128);
    auto [source, target] = polyglycine::chain(residues);
    const OrbitalProjection transfer(BasisSet::Pople631G, BasisSet::Def2SVP);
    RealMatrix occupied;
    const auto path = s.param("occupied", "");
    if (path.empty())
    {
        auto hf = rhf(transfer.source_basis());
        hf.set_convergence(1e-11, 1e-8);
        const auto reference = solved(std::move(hf), source);
        occupied = cpu::scf::internal::gather_occupied_columns(reference.determinant(), SlaterDeterminant::Spin::alpha);
    }
    else
    {
        const auto columns = xt::load_npy<double>(path);
        if (columns.dimension() != 2)
            throw UsageError("Expected a matrix of occupied RHF orbitals");
        occupied = columns;
    }
    const OrbitalProjection square(transfer.source_basis(), transfer.source_basis());
    const int count = 15 * residues + 5;
    if (occupied.shape(1) != static_cast<size_t>(count))
        throw UsageError("Expected all occupied neutral RHF orbitals");
    {
        using xt::linalg::dot;
        const auto metric = square.cross_overlap(source, source);
        if (occupied.shape(0) != metric.shape(0))
            throw UsageError("Expected one row per source AO");
        const auto gram = dot(xt::transpose(occupied), dot(metric, occupied));
        s.check_invariant("orthonormality", xt::amax(xt::abs(gram - xt::eye<double>(count)))(), 1e-9, "1",
                          "C^T S C = I");
    }
    OrbitalProjection::Result result{};
    const auto run = [&] { result = transfer.project(source, target, occupied); };
    s.warmup(run);
    s.measure(1, "call", run);
    polyglycine::check(s, transfer, source, target, occupied, result);
    if (path.empty())
        s.artifact("occupied.npy", [&](std::ostream& out) { out << xt::dump_npy(occupied); });
    s.artifact("projected.npy", [&](std::ostream& out) { out << xt::dump_npy(result.coefficients); });
}

ATV_CALL("hf-damping", waters, 16, {
    auto hf = rhf();
    hf.set_damping(0.2);
    return energy(std::move(hf), frame);
});

ATV_PERF_CASE(s, {"scf.hf-diis-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "cold RHF/STO-3G water chain with eight CDIIS slots",
                  {"default", "plus", "intact", "minus"},
                  0.03,
                  1e-4})
{
    if (s.variant() == "default")
    {
        measure(s, waters, 16, [](Frame& frame, bool) {
            auto hf = rhf();
            hf.set_diis(8, 1);
            return energy(std::move(hf), frame);
        });
        return;
    }

    const int count = s.size(12);
    if (count < 2)
        throw UsageError("--size must be at least 2 waters");
    const double shift = s.variant() == "intact" ? 0.0 : (s.variant() == "plus" ? 1.e-4 : -1.e-4);
    constexpr double residual = 1.e-8;
    double energy = 0;
    double error = 0;
    int iterations = 0;
    auto solve = [&] {
        auto frame = water_chain::make(count);
        frame.span(kAtom_z)[3] += shift * units::kBohrInAngstrom;
        RHF method{BasisSet::STO3G, 0, 1.e-11, water_chain::kMaxIterations};
        method.set_diis(8, 1);
        method.set_convergence(method.tol(), residual);
        if (s.threads() > 0)
            method.set_threads(s.threads());
        const auto result = method.calc_energy(frame);
        if (!result.converged || !std::isfinite(result.energy_ha))
            throw std::runtime_error("RHF water chain did not converge");
        energy = result.energy_ha;
        iterations = result.iterations;
        error = method.diis_error();
    };
    s.warmup(solve);
    s.measure(1, "call", solve);
    s.metric("scf_iterations", iterations, "count");
    s.metric("energy", energy, "Ha");
    s.metric("diis_error", error, "Ha");
    s.check_invariant("commutator", error, residual, "Ha", "RHF residual at the accepted iteration");
    if (count == 88 && s.variant() == "plus")
    {
        s.check_oracle("energy", energy, -6596.62656420259, 1.e-8, 0, "Ha",
                       "PySCF 2.15.1 RHF.kernel(), 88 waters, atom 3 z +1e-4 Bohr, Cartesian STO-3G, MINAO, "
                       "CDIIS(8) from 1 with EVD, energy 1e-11, gradient 1e-8");
    }
}

ATV_CALL("hf-level-shift", waters, 10, {
    auto hf = rhf(BasisSet::Def2SVP);
    hf.set_level_shift(0.3);
    return energy(std::move(hf), frame);
});
ATV_CALL("hf-ecp", iodine, 1, {
    auto hf = rhf(BasisSet::Def2SVP);
    hf.set_ecp("def2-ECP");
    return energy(std::move(hf), frame);
});
// atv_perf run --case scf.hf-x2c-hessian-cpu --size 5 --threads 1 --repeats 1
// Five HCl (10 atoms, 75 Cartesian 6-31G AOs), AMD EPYC 9655, one busy thread.
// Best of five alternating fresh solves: native 18.2088 s, Python 17.7891 s,
// PySCF 2.15.1 RHF.sfx2c1e + Hessian 57.9975 s, xuncontract=False,
// opposite-leg pVp axes in bra,ket order, SCF 1e-11/1e-8 and CPHF 1e-12.
ATV_CALL("hf-x2c-hessian", hcl_chain, 5, {
    RHF hf{BasisSet::Pople631G, 0, 1e-11, 200};
    hf.set_convergence(1e-11, 1e-8);
    hf.set_x2c(true);
    return magnitude(Hessian{hf}.run(frame).hessian);
});
ATV_CALL("hf-x2c", waters, 16, {
    auto hf = rhf();
    hf.set_x2c(true);
    return energy(std::move(hf), frame);
});
// atv_perf run --case scf.uhf-x2c-cpu --size 5 --threads 1 --warmup 0 --repeats 1
// Cl·(HCl)5, 11 atoms, 124 Cartesian 6-31G* AOs, contracted spin-free X2C-1e.
// AMD EPYC 9655, one thread, best of five alternating calls after warm-up.
// Native 5.51645 s, Python 6.04916 s, PySCF 2.15.1 UHF.sfx2c1e (xuncontract=False) 17.4552 s.
ATV_CALL("uhf-x2c", chlorine_cluster, 5, {
    const int up = 9 * (1 + frame.nlocal() / 2);
    UHF method{BasisSet::Pople631Gs, up, up - 1};
    method.set_x2c(true);
    return force_norm(method, frame, InitGuess::MINAO);
});
ATV_CALL("hf-stability", waters, 8, {
    const auto hf = solved(rhf(), frame);
    return Stability{hf}.run().internal_eigenvalue;
});
// atv_perf run --case scf.rohf-stability-cpu --size 8 --threads 1 --warmup 1 --repeats 1
// Triplet O2 + 8 waters, 26 atoms, 220 spherical def2-SVP AOs. SCF excluded, one root at 1e-7 Ha residual.
// AMD EPYC 9655, one thread, best of five alternating samples after warm-up. Native 5.72282 s,
// Python 5.67411 s, PySCF 2.15.1 rohf_stability 71.2680 s (tol 1e-14, space 80, 500 cycles, lindep 1e-20).
ATV_PERF_CASE(s, {"scf.rohf-stability-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Real internal curvature of triplet O2 beside a def2-SVP water chain",
                  {"default"}})
{
    const int count = s.size(8);
    if (count < 1)
        throw UsageError("--size must be at least one water");
    auto frame = oxygen(count);
    const auto [up, down] = triplet(frame);
    ROHF mf(BasisSet::Def2SVP, up, down);
    mf.set_init_guess(InitGuess::Hcore);
    mf.set_max_iter(200);
    mf.set_convergence(1e-11, 1e-8);
    mf.set_damping(0.);
    mf.set_diis(12, 1);
    mf.set_max_memory_mb(4000.);
    if (s.threads() > 0)
        mf.set_threads(s.threads());
    mf.calc_energy(frame);
    double root = 0.;
    const auto sample = [&] { root = Stability<ROHF>(mf).run().internal_eigenvalue; };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("internal", root, "Ha");
    if (count == 8)
    {
        s.check_oracle("internal", root, -0.02457532142712276, 1e-6, 0., "Ha",
                       "PySCF 2.15.1 rohf_stability, spherical def2-SVP, one root, residual 1e-7 Ha");
    }
    else
    {
        s.check_invariant("repeat", root - Stability<ROHF>(mf).run().internal_eigenvalue, 1e-7, "Ha",
                          "Repeated analysis leaves the reference unchanged");
    }
}

ATV_CALL("rhf-gradient", waters, 16, { return magnitude(rhf().calc_forces(frame).forces); });
// atv_perf run --case scf.rhf-ri-jk-cpu --size 12 --threads 1 --warmup 0 --repeats 1
// 12 waters, def2-SVP, AMD EPYC 9655, best of five after warm-up. Native 8.10969 s, Python 8.33759 s,
// PySCF 2.15.1 density_fit with def2-universal-jkfit and auxiliary response 21.3303 s.
ATV_CALL("rhf-ri-jk", waters, 4, {
    RHF method{BasisSet::Def2SVP};
    method.set_density_fitting(RI::JK);
    return force_norm(method, frame, InitGuess::Hcore);
});
// atv_perf run --case scf.uhf-ri-jk-cpu --size 11 --threads 1 --warmup 0 --repeats 1
// 10 waters and OH, def2-SVP, AMD EPYC 9655, best of five after warm-up. Native 14.5527 s, Python 13.1731 s,
// PySCF 2.15.1 density_fit with def2-universal-jkfit and auxiliary response 31.4541 s.
ATV_CALL("uhf-ri-jk", waters_with_oh, 4, {
    const int up = 5 * ((frame.nlocal() + 1) / 3);
    UHF method{BasisSet::Def2SVP, up, up - 1};
    method.set_density_fitting(RI::JK);
    return force_norm(method, frame, InitGuess::MINAO);
});
ATV_CALL("rhf-hessian", waters, 4, {
    auto hf = rhf();
    return magnitude(Hessian{hf}.run(frame).hessian);
});
ATV_CALL("rhf-hessian-svp", waters, 2, { return spherical_hessian(RHF{BasisSet::Def2SVP, 0, 1e-11, 200}, frame); });
ATV_CALL("uhf-hessian-sto3g", hydroxyl_shells, 6, {
    const int up = 5 * ((frame.nlocal() + 1) / 3);
    UHF hf{BasisSet::STO3G, up, up - 1, 0, 1e-12, 200};
    hf.set_convergence(1e-12, 1e-10);
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_diis(8, 1);
    hf.set_damping(0.);
    return magnitude(Hessian{hf}.run(frame).hessian);
});
ATV_CALL("uhf-hessian-svp", hydroxyl, 2, {
    const int pairs = 5 * ((frame.nlocal() - 2) / 3) + 4;
    return spherical_hessian(UHF{BasisSet::Def2SVP, pairs + 1, pairs, 0, 1e-11, 200}, frame);
});
ATV_CALL("rhf-polarizability", waters, 22, {
    auto hf = solved(rhf(), frame);
    return magnitude(Polarizability{hf}.run());
});
// Neutral singlet, exact Cartesian 6-31G, MINAO and CDIIS from cycle 1.
// atv_perf run --case scf.rhf-symmetry-cpu --size 5 --param b1u=6 --threads 1 --warmup 0 --repeats 1
// Pentacene (36 atoms), AMD EPYC 9655, one thread, best of five alternating samples after warm-up.
// Native 14.5023 s, Python calc_energy 15.3542 s, PySCF 2.15.1 RHF.kernel 43.7109 s.
// Both use 4000 MB, 1e-11 Ha energy and 1e-8 Ha residual thresholds, no shift or damping.
ATV_PERF_CASE(
    s, {"scf.rhf-symmetry-cpu", Backend::cpu, Scope::warm_e2e, "Constrained closed-shell acene energy", {"acene"}})
{
    const int rings = s.size(5);
    const double requested = s.param_number("b1u", 6);
    if (rings < 2 || requested < 0 || requested > 26. * rings + 16 || std::fmod(requested, 2) != 0)
    {
        throw UsageError("Use at least two fused rings and an even B1u population");
    }
    const int count = static_cast<int>(requested);
    double residual = 0;
    int cycles = 0;
    const double energy = measure(s, centered_acene, rings, [&](Frame& frame, bool turned) {
        // The cyclic exchange moves z (B1u) to x (B3u).
        const char* irrep = turned ? "B3u" : "B1u";
        RHF h{BasisSet::Pople631G, 0, 1e-11, 200};
        h.set_symmetry("D2h", {{irrep, count}});
        h.set_diis(8, 1);
        h.set_convergence(h.tol(), 1e-8);
        h.set_max_memory_mb(4000);
        if (s.threads() > 0)
            h.set_threads(s.threads());
        const auto result = h.calc_energy(frame);
        if (!result.converged || h.irrep_populations().at(irrep) != count || !(h.diis_error() <= 1e-8))
            throw std::runtime_error("Constrained RHF failed");
        if (!turned)
        {
            cycles = result.iterations;
            residual = h.diis_error();
        }
        return result.energy_ha;
    });
    if (rings == 5 && count == 6)
    {
        s.check_oracle("energy", energy, -840.9538186449136, 1e-8, 0., "Ha",
                       "PySCF 2.15.1 D2h pentacene 6-31G RHF, ground-state B1u=6, kernel()");
    }
    s.metric("energy", energy, "Ha");
    s.metric("cycles", cycles, "count");
    s.check_invariant("residual", residual, 1e-8, "Ha", "Orthonormal density commutator");
}

// atv_perf run --case scf.uhf-polarizability-cpu --size 1 --threads 1
// OH·H2O (5 atoms, 73 spherical AOs), aug-cc-pVDZ, MINAO, 12 DIIS vectors.
// AMD EPYC 9655, best of five on one thread: native 1.44427 s, public Python 1.40565 s,
// PySCF 2.15.1 UHF + ucphf.solve with residual refinement 38.9127 s.
ATV_CALL("uhf-polarizability", hydrated_oh, 1, {
    const int up = 5 + 5 * ((frame.nlocal() - 2) / 3);
    UHF hf(BasisSet::AugCcPVDZ, up, up - 1, 0, 1e-11, 300);
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_diis(12, 1);
    hf.set_convergence(1e-11, 1e-8);
    hf.set_max_memory_mb(4000);
    hf.calc_energy(frame);
    return magnitude(Polarizability{hf}.run());
});

// Density functionals
void set_triangle_density(GKS& method, const Frame& frame, double azimuth)
{
    const std::size_t n = 3 + 7 * ((frame.nlocal() - 3) / 3);
    cpu::linalg::CplxMatrix seed({2 * n, 2 * n});
    seed.fill(0.);
    for (std::size_t i = 0; i < 3; ++i)
    {
        seed(i, i) = seed(i + n, i + n) = 0.5;
        seed(i, i + n) = std::polar(0.5, -azimuth - 2 * std::numbers::pi * i / 3);
        seed(i + n, i) = std::conj(seed(i, i + n));
    }
    constexpr std::array occupations{1., 1., 2. / 3., 2. / 3., 2. / 3., 0.5, 0.5};
    for (std::size_t i = 3; i < n; ++i)
        seed(i, i) = seed(i + n, i + n) = occupations[(i - 3) % occupations.size()];
    method.set_initial_density(seed);
}

// atv_perf run --case scf.gks-cpu --size 8 --threads 1 --warmup 1 --repeats 1 (27 atoms, 59 spatial AOs).
// AMD EPYC 9655, one busy thread each, one-minute load 111–195. Five alternating warm rounds with
// PySCF 2.15.1 GKS.kernel. Best times were 3.83129 s for the driver, 3.70487 s for calc_energy
// and 92.1653 s for PySCF.
// STO-3G, noncollinear LSDA, level 3, no density pruning, energy 1e-11 Ha, gradient 1e-8 Ha, 200 steps maximum.
// Equilateral H3 (side 4 Bohr), with one xy spin per hydrogen at
// azimuths 0, 120 and 240 degrees. Neutral, unpolarized atoms in the waters.
ATV_CALL("gks", hydrogen_triangle, 8, {
    GKS method(BasisSet::STO3G);
    set_triangle_density(method, frame, 0.);
    return method.calc_energy(frame).energy_ha;
});
// OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=1 atv_perf run --case scf.gks-multicollinear-pbe-cpu
//   --size 1 --warmup 1 --repeats 1
// H3 (azimuth offset 15 degrees) + H2O, 6 atoms, 10 STO-3G AOs, multi-collinear PBE, Fine/level 3,
// 770 spin directions, no density pruning, energy 1e-11 Ha, gradient 1e-8 Ha, at most 200 steps.
// AMD EPYC 9655, 24 workers each, one-minute load 96–179. OMP_WAIT_POLICY=PASSIVE, GOMP_SPINCOUNT=0.
// Best of five alternating warm rounds, calc_energy 0.465258 s and PySCF 2.15.1 GKS.kernel 47.8447 s
// (lib.num_threads(24), OMP_NUM_THREADS=1 for mcfun 0.3.0 workers, LibXC 7.2.2).
ATV_CALL("gks-multicollinear-pbe", hydrogen_triangle, 1, {
    GKS method(BasisSet::STO3G, 0, 1e-11, 200, XCType::PBE, 770);
    set_triangle_density(method, frame, std::numbers::pi / 12);
    return method.calc_energy(frame).energy_ha;
});
// atv_perf run --case scf.rks-cpu --variant def2-msvp --size 32 --threads 8
// AMD EPYC 9655, 8 threads, best of five alternating warm runs per system.
// PBE with Hcore, exact J, Fine/level 3, 1e-11 Ha energy and 1e-8 residual.
// 32 waters (96 atoms, 608 spherical AOs): atv_perf 14.874 s, Atomiverse 0.1.0
// RKS.calc_energy 7.562 s, PySCF 2.15.1 RKS.kernel 25.158 s.
// Separately, RKS.calc_energy(_alkane_frame(21)) from python/tests/test_gil_release.py,
// all-trans C21H44 (65 atoms, 403 AOs): 40.520 s before and 37.886 s after,
// PySCF 2.15.1 RKS.kernel 105.569 s. One-minute load ranged from 113 to 218.
ATV_PERF_CASE(
    s, {"scf.rks-cpu", Backend::cpu, Scope::warm_e2e, "waters", {"default", "def2-msvp", "def2-mtzvp"}, 0.03, 1e-4})
{
    if (s.variant() == "default")
    {
        measure(s, waters, 16, [](Frame& frame, bool) { return energy(rks(XCType::PBE), frame); });
        return;
    }
    const bool triple_zeta = s.variant() == "def2-mtzvp";
    measure(
        s, waters, triple_zeta ? 4 : 32,
        [triple_zeta](Frame& frame, bool) {
            RKS method{triple_zeta ? BasisSet::Def2mTZVP : BasisSet::Def2MSVP, XCType::PBE};
            method.set_grid(GridLevel::Fine);
            method.set_init_guess(InitGuess::Hcore);
            method.set_max_iter(water_chain::kMaxIterations);
            method.set_convergence(1e-11, 1e-8);
            return energy(std::move(method), frame);
        },
        [](Session& session, int count, double value) {
            if (session.variant() == "def2-mtzvp")
            {
                if (count == 1)
                {
                    session.check_oracle("energy", value, -76.36965851773238, 1e-8, 0, "Ha",
                                         "PySCF 2.15.1 PBE/def2-mTZVP, level 3, water chain monomer, Hcore guess");
                }
                else if (count == 11)
                {
                    session.check_oracle("energy", value, -840.0538467564929, 1e-8, 0, "Ha",
                                         "PySCF 2.15.1 PBE/def2-mTZVP, level 3, 11 waters 4 Å apart, Hcore guess");
                }
            }
            else if (count == 1)
            {
                session.check_oracle("energy", value, -76.3137755729656, 1e-8, 0, "Ha",
                                     "PySCF 2.15.1 PBE/def2-mSVP, level 3, water chain monomer, Hcore guess");
            }
            else if (count == 32)
            {
                session.check_oracle("energy", value, -2441.981330033552, 1e-8, 0, "Ha",
                                     "PySCF 2.15.1 PBE/def2-mSVP, level 3, 32 waters 4 Å apart, Hcore guess");
            }
        });
}
ATV_CALL("rks-pbesol", waters, 16, { return energy(rks(XCType::PBEsol), frame); });
// atv_perf run --case scf.rks-pbe0-cpu --variant exchange --size 15 --threads 1 --warmup 0 --repeats 1
// Both chains use def2-SVP, Fine, MINAO, 0.40 HF + 0.75 PBE-X + PBE-C, 1e-11 Ha and 1e-8 residual.
// 15 hydrogen-bonded waters (45 atoms), AMD EPYC 9655, best of five alternating runs after warm-up.
// Native 34.3478 s, RKS.calc_energy 28.9696 s, PySCF 2.15.1 RKS.kernel 66.9038 s.
ATV_PERF_CASE(s, {"scf.rks-pbe0-cpu", Backend::cpu, Scope::warm_e2e, "waters", {"default", "exchange"}, 0.03, 1e-4})
{
    if (s.variant() == "default")
    {
        measure(s, waters, 16, [](Frame& frame) { return energy(rks(XCType::PBE0), frame); });
        return;
    }
    measure(s, bonded_waters<waters>, 15, [](Frame& frame) {
        RKS ks(BasisSet::Def2SVP, XCType::PBE0);
        ks.set_exact_exchange(0.40);
        ks.set_max_iter(200);
        ks.set_convergence(1e-11, 1e-8);
        return energy(std::move(ks), frame);
    });
}
// atv_perf run --case scf.uks-pbe0-cpu --size 8 --threads 1 --warmup 0 --repeats 1
// Triplet O2 and 8 hydrogen-bonded waters (26 atoms), def2-SVP, same protocol on AMD EPYC 9655.
// Native 23.1703 s, UKS.calc_energy 21.7903 s, PySCF 2.15.1 UKS.kernel 95.0347 s.
ATV_CALL("uks-pbe0", bonded_waters<oxygen>, 8, {
    const auto [up, down] = triplet(frame);
    UKS ks(BasisSet::Def2SVP, up, down, XCType::PBE0);
    ks.set_init_guess(InitGuess::MINAO);
    ks.set_exact_exchange(0.40);
    ks.set_max_iter(200);
    ks.set_convergence(1e-11, 1e-8);
    return energy(std::move(ks), frame);
});
ATV_CALL("rks-pw86pbe", waters, 10, { return energy(rks(XCType::PW86PBE), frame); });
// OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 atv_perf run --case scf.rks-m06-2x-cpu --size 18 --warmup 0 --repeats 1
// Same command for scf.uks-m06-2x-cpu --size 14. Fresh def2-SVP SCF and forces, Fine grid with grid response.
// AMD EPYC 9655, eight threads each, single-threaded BLAS, best of five alternating runs after warm-up.
// PySCF 2.15.1 level 3, grid_response=True. 18 waters (54 atoms, 432 AOs) took 7.80363 s here and 82.9246 s there.
// Doublet OH + 14 waters (44 atoms, 355 AOs) took 8.72833 s here and 72.5907 s in PySCF.
ATV_CALL("rks-m06-2x", waters, 18, { return m06_force_norm(RKS{BasisSet::Def2SVP, XCType::M062X}, frame); });
ATV_CALL("uks-m06-2x", parallel_oh, 14, {
    const int up = 5 * ((frame.nlocal() + 1) / 3);
    return m06_force_norm(UKS{BasisSet::Def2SVP, up, up - 1, XCType::M062X}, frame);
});
ATV_CALL("rks-optb88", waters, 16, { return energy(rks(XCType::OptB88VdW), frame); });
ATV_CALL("rks-ts", waters, 28, {
    frame.box = {};
    RKS ks(BasisSet::STO3G, XCType::PBE);
    ks.set_grid(GridLevel::Fine);
    ks.set_convergence(1e-11, 1e-10);
    ks.set_max_iter(150);
    TkatchenkoScheffler ts(ks, 0.94, 20.);
    return ts.calc_energy(frame).energy_ha;
});
// atv_perf run --case scf.rks-ts-forces-cpu --size 2 --threads 1
// Two waters 4 Å apart, PBE/STO-3G Fine. Best of five on one AMD EPYC 9655 thread
// (load 62–133): 0.772847 s in C++, 0.779888 s in Python, 74.5911 s for PySCF 2.15.1
// with HORTON 2.3.5 and libMBD 0.16.0 (moving-grid gradient plus four-point TS
// energies at h = 0.0005 Bohr, displaced solves seeded with the central density).
ATV_CALL("rks-ts-forces", waters, 2, {
    frame.box = {};
    RKS ks(BasisSet::STO3G, XCType::PBE);
    ks.set_grid(GridLevel::Fine);
    ks.set_convergence(1e-11, 1e-10);
    ks.set_max_iter(150);
    TkatchenkoScheffler ts(ks, 0.94, 20.);
    return magnitude(ts.calc_forces(frame).forces);
});
ATV_CALL("rks-wb97m", waters, 4, { return energy(rks(XCType::WB97M), frame); });
ATV_CALL("wb97x", waters, 4, {
    RKS ks(BasisSet::Def2SVP, XCType::WB97X);
    ks.set_grid(GridLevel::Fine);
    ks.set_init_guess(InitGuess::MINAO);
    ks.set_damping(0);
    ks.set_convergence(1e-11, 1e-8);
    ks.set_max_iter(200);
    const auto result = ks.calc_forces(frame);
    if (!ks.converged() || !std::isfinite(ks.energy()))
        throw std::runtime_error("ωB97X did not converge");
    for (int d = 0; d < 3; ++d)
    {
        double sum = 0;
        for (int i = 0; i < frame.nlocal(); ++i)
            sum += result.forces(i, d);
        if (!std::isfinite(sum) || std::abs(sum) > 1e-6)
            throw std::runtime_error("ωB97X net force exceeds 1e-6 eV/Å");
    }
    return ks.energy();
});
ATV_CALL("roks", oxygen, 16, {
    const auto [up, down] = triplet(frame);
    return energy(ready(ROKS{BasisSet::STO3G, up, down, XCType::PBE}), frame);
});
ATV_CALL("ks-hessian", waters, 2, {
    auto ks = rks(XCType::PBE);
    return magnitude(Hessian{ks}.run(frame).hessian);
});

// atv_perf run --case scf.uks-lsda-hessian-cpu --size 3 --threads 1 (doublet OH + 3 waters, 11 atoms, 27 AOs).
// AMD EPYC 9655, one busy thread each, best of five alternating warm runs, one-minute load 31 to 53.
// LSDA/STO-3G, Fine/level 3, MINAO, fixed points and weights. SCF + analytic Hessian took 5.92613 s.
// PySCF 2.15.1 UKS LDA_X,LDA_C_VWN Newton SCF + Hessian.kernel (0.1 Ha response shift) took 64.31860 s.
// SCF tolerances 1e-11 Ha and 1e-9 residual, Newton ah_lindep=1e-24 and ah_conv_tol=1e-18, CPSCF 1e-11.
// The reference lacks analytic grid response. Its four-water response solve was singular.
ATV_CALL("uks-lsda-hessian", hydrated_oh, 3, {
    const int up = 5 + 5 * ((frame.nlocal() - 2) / 3);
    UKS ks(BasisSet::STO3G, up, up - 1, XCType::LSDA);
    ks.set_grid(GridLevel::Fine);
    ks.set_convergence(1e-11, 1e-9);
    ks.set_init_guess(InitGuess::MINAO);
    // Follow the occupied beta subspace through a negative orbital gap.
    ks.set_level_shift(0.008);
    ks.set_damping(0.5);
    ks.set_diis(0);
    ks.set_max_iter(500);
    return magnitude(Hessian{ks, false}.run(frame).hessian);
});

// Correlated ground states
// atv_perf run --case scf.f12-pairs-cpu --size 7 --threads 1
// Cartesian 6-31G RHF, STO-3G complement, projected linear and bare kinetic terms at zeta=1/Bohr.
// PySCF 2.15.1 find_cabs and int2e_yp/stg with explicit amplitude contractions. For ssss primitives
// beyond T=19682.99 replace the saturated contribution with the Gaussian limit in the MP2 tutorial.
// Seven waters on AMD EPYC 9655, one thread each, best of five alternating samples after warm-up.
// Native 8.52319 s, Python 9.31198 s, PySCF 2.15.1 with the distant Gaussian correction 97.1753 s.
ATV_CALL(
    "f12-pairs", waters, 7,
    {
        // 13 orbital and 7 auxiliary functions per water.
        const int count = frame.nlocal() / 3;
        if (count > 64 || water_chain::planned_bytes(20 * count) > 128.0 * (1ULL << 30))
            throw UsageError("water chain outside 128 GiB dense workspace budget");
        RHF hf{BasisSet::Pople631G, 0, 1e-12, water_chain::kMaxIterations};
        hf.set_diis(8, 1);
        hf.set_init_guess(InitGuess::Hcore);
        hf.set_convergence(1e-12, 1e-10);
        hf.calc_energy(frame);
        return F12Pairs(hf, 1.).pair_terms(BasisSet::STO3G).total();
    },
    [](Session& session, int count, double value) {
        if (count == 2 || count == 7)
        {
            const double expected = count == 2 ? -0.5489732961283069 : -1.921578799536425;
            session.check_oracle("total", value, expected, 1e-9, 0., "Ha",
                                 "PySCF 2.15.1 plus distant Gaussian limit, water chain, 6-31G/STO-3G, zeta=1/Bohr");
        }
    });
// atv_perf run --case scf.ump2-hessian-cpu --size 4 --threads 1 --warmup 0 --repeats 1
// OH + four waters (14 atoms), Cartesian STO-3G (25α,24β), ±1e-4 Bohr, best of five alternating calls.
// PySCF 2.15.1 used Newton UHF for displacements and a Krylov residual below 1e-12 for the response.
// AMD EPYC 9655, one thread each. Native 50.4896 s, Python 53.8097 s, PySCF 54.1026 s.
ATV_CALL("ump2-hessian", axial_hydroxyl, 4, {
    const int waters = (frame.nlocal() - 2) / 3;
    UHF hf{BasisSet::STO3G, 5 * waters + 5, 5 * waters + 4};
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_convergence(1e-12, 1e-12);
    hf.set_diis(2, 1);
    hf.set_damping(0);
    hf.set_max_iter(1300);
    MP2 mp{hf};
    return magnitude(Hessian{mp}.run(frame).hessian);
});
// atv_perf run --case scf.mp2-density-cpu --size 22 --threads 1
// AMD EPYC 9655, Cartesian STO-3G, best of five on one thread. Native RHF, 22 waters at 4 Å, 8.514 s.
// Python calc_density(order=2) including copies vs PySCF 2.15.1 fresh HF, MP2 and both AO densities,
// alternating at the thresholds below. RHF (154 AOs) 11.391 vs 25.392 s. Replacing the first water
// by doublet OH (0.9697 Å along z, 153 AOs) gives UHF 28.276 vs 80.662 s.
ATV_CALL("mp2-density", waters, 18, {
    auto hf = rhf();
    hf.set_convergence(1e-12, 1e-10);
    return MP2{hf}.calc_density(frame, 2).energy.e_tot;
});
ATV_CALL("mp2-frozen-core", waters, 11, {
    auto hf = rhf();
    MP2 mp2{hf};
    mp2.set_frozen(frame.nlocal() / 3);
    return mp2.calc_energy(frame).e_tot;
});
// atv_perf run --case scf.romp2-cpu --size 29 --threads 1 (OH + 28 waters, 86 atoms, 202 AOs).
// Fresh Python calls with the settings below, best of five alternating pairs after warm-up,
// AMD EPYC 9655, one thread each. Atomiverse 0.1.0 ROMP2.calc_energy took 12.042749 s,
// PySCF 2.15.1 ROHF.kernel + mp.ROMP2.kernel(with_t2=False) took 106.291700 s.
ATV_CALL("romp2", hydroxyl_chain, 8, {
    const int alpha = 5 * ((frame.nlocal() + 1) / 3);
    ROHF hf{BasisSet::STO3G, alpha, alpha - 1};
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_damping(0);
    hf.set_diis(12, 1);
    hf.set_convergence(1e-12, 1e-10);
    hf.set_max_iter(water_chain::kMaxIterations);
    MP2 mp2{hf};
    mp2.set_semicanonical(true);
    const auto result = mp2.calc_energy(frame);
    const double sum = result.e_corr_os + result.e_corr_ss + result.e_corr_singles;
    if (!std::isfinite(sum) || !std::isfinite(result.e_corr) || !std::isfinite(result.e_tot) ||
        !std::isfinite(hf.energy()) || std::abs(result.e_corr - sum) > 1e-10 ||
        std::abs(result.e_tot - hf.energy() - sum) > 1e-10)
        throw std::runtime_error("inconsistent semicanonical ROMP2 energy");
    return result.e_tot;
});
// atv_perf run --case scf.romp2-gradient-cpu --size 10 --threads 1 (OH + 9 waters, 29 atoms, STO-3G).
// AMD EPYC 9655, one thread each, best of five after warm-up. Native 23.269856 s.
// Alternating Python ROMP2.calc_forces (20.026082 s) and PySCF 2.15.1 ROHF + UMP2.set(exclude_t1=True)
// (83.563609 s). Shared orbitals, ±1e-4 Bohr, central spin seeds, displaced CDIIS errors scaled by 1e5.
ATV_CALL("romp2-gradient", hydroxyl_chain, 5, {
    const int alpha = 5 * ((frame.nlocal() + 1) / 3);
    ROHF hf{BasisSet::STO3G, alpha, alpha - 1};
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_damping(0);
    hf.set_diis(12, 1);
    hf.set_convergence(1e-12, 1e-10);
    hf.set_max_iter(water_chain::kMaxIterations);
    return magnitude(MP2{hf}.calc_forces(frame).forces);
});
ATV_CALL("scs-mp2", waters, 16, {
    auto hf = rhf();
    MP2 mp2{hf};
    mp2.set_spin_scaling(6.0 / 5, 1.0 / 3);
    return mp2.calc_energy(frame).e_tot;
});
ATV_CALL("ri-mp2", waters, 8, {
    auto hf = rhf(BasisSet::Def2SVP);
    hf.set_density_fitting(RI::JK);
    return MP2{hf}.calc_energy(frame).e_tot;
});
ATV_CALL(
    "mp4", waters, 8,
    {
        RHF hf{BasisSet::STO3G, 0, 1e-12, water_chain::kMaxIterations};
        hf.set_convergence(hf.tol(), 1e-8);
        hf.set_init_guess(InitGuess::Hcore);
        hf.set_diis(8, 1);
        hf.set_damping(0);
        const auto result = MP4{hf}.calc_energy(frame);
        if (!std::isfinite(result.e_tot) || std::abs(result.e_tot - hf.energy() - result.e_corr) > 1e-10)
            throw std::runtime_error("inconsistent MP4 energy");
        return result.e_tot;
    },
    [](Session& session, int count, double value) {
        if (count == 14)
            session.check_oracle("e_tot", value, -1050.1399132573765, 1e-8, 0., "Ha",
                                 "PySCF 2.15.1, 14 waters 4 A apart, STO-3G, RHF and MP4 via RCCSD moments");
    });
// atv_perf run --case scf.df-uccsd-cpu --size 1 --threads 1 --warmup 0 --repeats 1
// Triplet O2 + H2O (5 atoms), spherical def2-SVP and def2-universal-jkfit. Fresh UHF + UCCSD.
// AMD EPYC 9655, one thread each, best of five alternating trials after warm-up.
// Atomiverse 0.1.0 took 8.846303 s native and 8.953714 s via Python, PySCF 2.15.1 took 21.602254 s.
// Same settings on hydroxyl_chain(8), doublet OH + 7 waters (23 atoms), 55 STO-3G orbitals.
// atv.scf.UCCSD(mf).calc_energy(frame) took 26.795653 s. UHF + dfuccsd.UCCSD.kernel took 31.586081 s.
ATV_CALL("df-uccsd", oxygen, 1, {
    const auto [up, down] = triplet(frame);
    UHF hf{BasisSet::Def2SVP, up, down};
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_damping(0);
    hf.set_diis(8, 1);
    hf.set_convergence(1e-12, 1e-9);
    hf.set_max_iter(200);
    hf.set_density_fitting(RI::JK);
    CCSD cc{hf};
    cc.set_max_iter(200);
    return cc.calc_energy(frame).e_tot;
});
// atv_perf run --case scf.ri-ump2-cpu --size 9 --threads 1 --warmup 1 --repeats 1 --json -
// O2 + 9 waters (29 atoms), spherical def2-SVP and def2-universal-jkfit, AMD EPYC 9655.
// Alternate five warmed calls per program, one busy thread each. PySCF 2.15.1 uses UHF + DFUMP2(with_t2=False).
// Native best 82.1284 s vs PySCF 89.7498 s.
// Python MP2(fitted_uhf).calc_energy on OH + 22 waters (68 atoms), doublet STO-3G with the same fit and SCF settings.
// Set OH along z (0.97 Å) at x = -6 Å beside the same water chain. Best 36.9922 s vs PySCF 71.5588 s.
ATV_CALL("ri-ump2", oxygen, 9, {
    const auto [up, down] = triplet(frame);
    UHF hf{BasisSet::Def2SVP, up, down};
    hf.set_density_fitting(RI::JK);
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_damping(0.);
    hf.set_level_shift(0.);
    hf.set_diis(12, 5);
    hf.set_max_iter(200);
    hf.set_convergence(1e-12, 1e-10);
    return MP2{hf}.calc_energy(frame).e_tot;
});
ATV_CALL("cc2", waters, 4, {
    auto hf = rhf();
    return CC2{hf}.calc_energy(frame).e_tot;
});
ATV_CALL("ccsd", waters, 4, {
    auto hf = rhf();
    return CCSD{hf}.calc_energy(frame).e_tot;
});
// Nine STO-3G waters 4 Å apart (27 atoms, 63 AOs), fresh RHF through both AO densities.
// atv_perf run --case scf.ccsd-density-cpu --size 9 --threads 1 --warmup 0 --repeats 1
// AMD EPYC 9655, best of five alternating trials after warm-up, one busy thread each.
// Native 17.0381 s, Python including NumPy copies 17.7957 s, PySCF 2.15.1 39.9279 s.
ATV_CALL("ccsd-density", waters, 4, {
    RHF hf{BasisSet::STO3G, 0, 1e-12, water_chain::kMaxIterations};
    hf.set_init_guess(InitGuess::Hcore);
    hf.set_convergence(1e-12, 1e-9);
    CCSD method{hf};
    method.set_convergence(1e-11);
    method.set_max_iter(100);
    method.set_diis(8);
    return method.calc_density(frame).e_tot;
});
ATV_CALL("ccsd-t", waters, 4, {
    auto hf = rhf();
    return CCSD{hf}.ccsd_t(frame).e_tot;
});
// Nine waters 4 Å apart (27 atoms, 63 STO-3G AOs), fresh RHF, CCSD(T) energy and analytic forces.
// atv_perf run --case scf.ccsd-t-gradient-cpu --size 9 --threads 1 --warmup 0 --repeats 1
// AMD EPYC 9655, one busy thread each, best of five alternating trials after warm-up.
// Native 23.5461 s, Python calc_forces(triples=True) 23.3247 s, PySCF 2.15.1 (async_io=False) 56.2724 s.
ATV_CALL("ccsd-t-gradient", waters, 4, {
    auto hf = rhf();
    hf.set_init_guess(InitGuess::Hcore);
    hf.set_convergence(1e-12, 1e-10);
    hf.set_diis(8, 1);
    hf.set_damping(0.);
    CCSD method{hf};
    method.set_convergence(1e-10);
    return magnitude(method.calc_forces(frame, true).forces);
});
ATV_CALL("fci", waters, 1, {
    auto hf = rhf();
    return FCI{hf}.calc_energy(frame).e_fci;
});
ATV_CALL("casci", waters, 8, {
    auto hf = rhf();
    return CASCI{hf}.calc_energy(frame, kActive, kActive).e_casci;
});
// Alternate five atv_perf run --case scf.df-casci-cpu --size 36 --threads 1 --repeats 1
// calls with PySCF 2.15.1 DFCASCI. Each uses a fresh MINAO RHF, DIIS 8 from cycle 1,
// no damping and one CAS(4e,4o) root. On 36 waters (108 atoms), AMD EPYC 9655,
// one thread, best of five alternating calls per comparison (seconds):
// Native 35.712 vs PySCF 80.257. Same protocol, Python CASCI(rhf).calc_energy(frame, 6, 6)
// on 176 H in 6-31G, 32.128 vs PySCF 87.508. For zero-based i, positions in Å are
// (2.63 floor(i/2) + (i mod 2)(0.755 + 0.024 sin(1.49i)), 0.047 sin(0.49i), 0.032 cos(1.14i)).
ATV_CALL(
    "df-casci", waters, 16,
    {
        auto hf = rhf();
        hf.set_init_guess(InitGuess::MINAO);
        hf.set_diis(8, 1);
        hf.set_damping(0);
        hf.set_convergence(1e-12, 1e-10);
        hf.set_density_fitting(RI::JK);
        return CASCI{hf}.calc_energy(frame, kActive, kActive).e_casci;
    },
    [](Session& session, int count, double value) {
        if (count == 36)
            session.check_oracle("total", value, -2698.624203989855, 1e-8, 0., "Ha",
                                 "PySCF 2.15.1 STO-3G/def2-universal-jkfit RHF + DFCASCI(4e,4o), 1e-12/1e-10");
    });

/// A linear chain of H2 units with a bond length increasing along the chain.
Frame asymmetric_hydrogen(int atoms)
{
    if (atoms < 8 || atoms % 2 != 0)
        throw UsageError("--size must be even and at least 8 for inactive and external orbitals");
    Frame frame(atoms);
    frame.box = cpu::Box::cubic(2.0 * atoms + 20.0);
    for (int i = 0; i < atoms; ++i)
    {
        const int pair = i / 2;
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_mass)[i] = 1.008;
        frame.span(kAtom_x)[i] = 2.1 * pair + (i % 2) * (0.78 + 0.001 * pair);
        frame.span(kAtom_y)[i] = 0;
        frame.span(kAtom_z)[i] = 0;
    }
    return frame;
}

template <int Active>
double casci_force_norm(Frame& frame)
{
    auto hf = rhf(BasisSet::Pople631G);
    hf.set_convergence(1e-12, 1e-10);
    return magnitude(CASCI{hf}.calc_forces(frame, Active, Active).forces);
}

// atv_perf run --case scf.casci-gradient-cpu --size 86 --variant cas6 --threads 1 --warmup 0 --repeats 1
// AMD EPYC 9655, one busy thread each. Discard one warm-up round, then alternate five rounds.
// Fresh MINAO RHF (1e-12 Ha, residual 1e-10), fixed orbitals, one root, analytic forces including RHF.
// H86, 172 Cartesian 6-31G AOs. Best seconds for native, Python calc_forces and PySCF 2.15.1 (range).
// cas4: 4.26994, 4.17144, 76.7962 (76.796–95.667), one-minute load 123–228.
// cas6: 5.88348, 5.06143, 73.298 (73.298–109.932), one-minute load 109–290.
// CAS(4,4) and (6,6) have 36 and 400 determinants. CAS(8,8) needs 4900, above the dense CI limit of 2000.
ATV_PERF_CASE(s, {"scf.casci-gradient-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF + CASCI forces on an asymmetric H chain / 6-31G",
                  {"cas6", "cas4"},
                  0.03,
                  1e-4})
{
    measure(s, asymmetric_hydrogen, 86, s.variant() == "cas4" ? casci_force_norm<4> : casci_force_norm<6>);
}

ATV_CALL("casscf", waters, 1, {
    auto hf = rhf();
    return CASSCF{hf, kActive, kActive}.calc_energy(frame).e_casscf;
});
// atv_perf run --case scf.open-casscf-cpu --size 10 --threads 1
// Fresh ROHF and CASSCF(8,6) through the spin-summed density. See results.csv for the matched Python calls.
ATV_CALL(
    "open-casscf", stretched_oxygen, 10,
    {
        const auto [up, down] = triplet(frame);
        ROHF ref{BasisSet::STO3G, up, down};
        ref.set_init_guess(InitGuess::MINAO);
        ref.set_diis(12, 1);
        ref.set_damping(0);
        ref.set_convergence(1e-12, 1e-8);
        ref.set_max_iter(200);
        CASSCF method{ref, 6, 8};
        method.set_convergence(1e-8);
        method.set_max_iter(200);
        return method.calc_energy(frame).e_casscf;
    },
    [](Session& session, int count, double value) {
        if (count == 8 || count == 10)
        {
            const double expected = count == 8 ? -747.3306431933122 : -897.253945323729;
            session.check_oracle(
                "total", value, expected, 1e-8, 0., "Ha",
                "PySCF 2.15.1 ROHF CASSCF(8,6), triplet O2 at 1.8 Å with water chain, STO-3G, gradient 1e-8");
        }
    });
ATV_CALL("casscf-gradient", waters, 1, {
    auto hf = rhf();
    return magnitude(CASSCF{hf, kActive, kActive}.calc_forces(frame).forces);
});
ATV_CALL("sa-casscf", waters, 1, {
    auto hf = rhf();
    return CASSCF{hf, kActive, kActive, {0.5, 0.5}}.calc_energy(frame).e_casscf;
});
// atv_perf run --case scf.qd-nevpt2-cpu --variant hydrogen --size 6 --threads 1 --repeats 1
// H8, 6-31G CAS(6,6), roots 1 and 2. Best of five alternating warm calls on one AMD EPYC 9655 thread.
// Native 0.174927 s and Python QDNEVPT2.calc_energy 0.215479 s vs PySCF 2.15.1
// SA-CASSCF with polarized SC norms 1.77483 s, including RHF in each call.
// For the hydrogen chain --size is the half-filled active space. Two more H atoms
// supply one inactive orbital. In 6-31G there are size + 3 external orbitals.
ATV_PERF_CASE(s, {"scf.qd-nevpt2-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "QD-NEVPT2 on LiH with waters or an asymmetric hydrogen chain",
                  {"default", "hydrogen"},
                  0.03,
                  1e-4})
{
    if (s.variant() == "hydrogen")
    {
        const auto chain = [](int active) {
            if (active < 4 || active > 6 || active % 2 != 0)
                throw UsageError("hydrogen requires --size 4 or 6 (CAS(8,8) exceeds 2000 determinants)");
            Frame frame(active + 2);
            frame.box = cpu::Box::cubic(40.);
            for (int i = 0; i < frame.nlocal(); ++i)
            {
                frame.span(kAtom_atomic_number)[i] = 1;
                frame.span(kAtom_mass)[i] = 1.008;
                frame.span(kAtom_x)[i] = 0;
                frame.span(kAtom_y)[i] = 0;
                frame.span(kAtom_z)[i] = 1.15 * i + 0.015 * i * i;
            }
            return frame;
        };
        measure(s, chain, 4, [](Frame& frame, bool) {
            const int active = frame.nlocal() - 2;
            RHF hf{BasisSet::Pople631G, 0, 1e-12, 200};
            // Roots 1 and 2 are triplets with nonzero coupling for both sizes.
            return QDNEVPT2{hf, active, active, {0.0, 0.5, 0.5}}.calc_energy(frame).energies.front();
        });
        return;
    }
    measure(s, lithium_hydride, 8, [](Frame& frame, bool) {
        RHF hf{BasisSet::STO3G, 0, 1e-12, 200};
        return QDNEVPT2{hf, 2, 2, {0.5, 0.0, 0.5}}.calc_energy(frame).energies.front();
    });
}
ATV_CALL("nevpt2", waters, 1, {
    auto hf = rhf();
    return NEVPT2{hf}.calc_energy(frame, kActive, kActive).e_nevpt2;
});

// Excited states: the lowest one
ATV_CALL("cis", waters, 8, {
    const auto hf = solved(rhf(), frame);
    return TDA{hf}.solve(1).energy_ev.front();
});
ATV_CALL("cis-gradient", waters, 1, {
    const auto hf = solved(rhf(), frame);
    return magnitude(TDA{hf}.calc_forces(frame));
});
ATV_CALL("td-amplitudes", acene, 2, {
    auto hf = rhf(BasisSet::Pople631Gs);
    hf.set_convergence(1e-11, 1e-9);
    hf.calc_energy(frame);
    if (!hf.converged())
        throw std::runtime_error("the SCF did not converge");
    const auto roots = TDHF{hf}.solve(3);
    if (!roots.amplitudes)
        throw std::runtime_error("missing TDHF amplitudes");
    const auto& [x, y] = *roots.amplitudes;
    for (int root = 0; root < 3; ++root)
    {
        double metric = 0;
        for (int spin = 0; spin < 2; ++spin)
        {
            for (std::size_t i = 0; i < x[spin].shape()[1]; ++i)
            {
                for (std::size_t a = 0; a < x[spin].shape()[2]; ++a)
                {
                    const double u = x[spin](root, i, a);
                    const double v = y[spin](root, i, a);
                    metric += u * u - v * v;
                }
            }
        }
        if (!(std::abs(metric - 1) <= 1e-9))
            throw std::runtime_error("invalid TDHF amplitude metric");
    }
    return roots.energy_ev.front();
});
ATV_CALL("tda-nac", waters, 1, {
    const auto hf = solved(rhf(), frame);
    return TDA{hf}.nac_strength(frame);
});
ATV_CALL("tdhf", waters, 7, {
    const auto hf = solved(rhf(), frame);
    return TDHF{hf}.solve(1).energy_ev.front();
});

// Triplet C6H8, 14 atoms, Cartesian 6-31G* (106 AOs), 1955 forward and 1743 reverse flips.
// atv_perf run --case scf.sf-tda-cpu --threads 1 --warmup 0 --repeats 1 --json -
// atv_perf run --case scf.sf-tdhf-cpu --threads 1 --warmup 0 --repeats 1 --json -
// Best of five alternating calls after warm-up on one AMD EPYC 9655 thread, including UHF and five roots.
// SfTDA took 2.82759 s vs 3.93084 s and SfTDHF took 5.50566 s vs 17.2019 s. The reference uses
// PySCF 2.15.1 UHF and ao2mo.incore.general, then direct diagonalization of A or JH.
template <class Solver>
void measure_spin_flip(Session& s, const std::array<double, 5>& ev)
{
    constexpr double left[][2] = {{-.67, 0.},      {-1.40, -1.2644}, {-2.74, -1.2644}, {-1.21, .935},
                                  {-.86, -2.1994}, {-3.28, -.3294},  {-3.28, -2.1994}};
    Frame start(14);
    start.box = cpu::Box::cubic(20.);
    for (int i = 0; i < start.nlocal(); ++i)
    {
        const int site = i % 7;
        const double sign = i < 7 ? 1. : -1.;
        start.span(kAtom_atomic_number)[i] = site < 3 ? 6 : 1;
        start.span(kAtom_mass)[i] = site < 3 ? 12.011 : 1.008;
        start.span(kAtom_x)[i] = sign * left[site][0];
        start.span(kAtom_y)[i] = sign * left[site][1];
        start.span(kAtom_z)[i] = 0.;
    }

    ExcitedStatesResult result;
    double energy_ha = 0.;
    const auto sample = [&] {
        Frame frame = start;
        UHF mf(BasisSet::Pople631Gs, 23, 21, 0, 1e-11, 200);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_convergence(1e-11, 1e-10);
        const auto hf = solved(std::move(mf), frame);
        energy_ha = hf.energy();
        result = Solver{hf}.solve(static_cast<int>(ev.size()));
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("atoms", start.nlocal(), "count");
    constexpr auto source = "PySCF 2.15.1 UHF and integrals, direct spin-flip diagonalization";
    s.check_oracle("uhf", energy_ha, -231.73050200213933, 1e-7, 0., "Ha", source);
    for (std::size_t i = 0; i < ev.size(); ++i)
    {
        const auto label = std::to_string(i + 1);
        s.check_oracle("energy_" + label, result.energy_ev.at(i), ev[i], 1e-5, 0., "eV", source);
        s.check_invariant("residual_" + label, result.residual_norm_ha.at(i), 1e-9, "Ha", "full eigenpair residual");
    }
}

ATV_PERF_CASE(s,
              {"scf.sf-tda-cpu", Backend::cpu, Scope::warm_e2e, "C6H8 UHF and five spin-flip TDA roots", {"default"}})
{
    measure_spin_flip<SfTDA<UHF>>(
        s, {-2.29885099653541, .86865202299237, 2.46138368006479, 3.01414560384543, 5.90305177366287});
}
ATV_PERF_CASE(s,
              {"scf.sf-tdhf-cpu", Backend::cpu, Scope::warm_e2e, "C6H8 UHF and five spin-flip TDHF roots", {"default"}})
{
    measure_spin_flip<SfTDHF<UHF>>(
        s, {2.16336736101564, 2.83335575263615, 5.78225373296066, 5.86463741964754, 6.02149727220141});
}

ATV_CALL("rks-tda", waters, 4, {
    const auto ks = solved(rks(XCType::PBE), frame);
    return TDA{ks}.solve(1).energy_ev.front();
});
ATV_CALL("rks-tddft", waters, 4, {
    const auto ks = solved(rks(XCType::PBE), frame);
    return TDDFT{ks}.solve(1).energy_ev.front();
});
ATV_CALL("rks-tda-cam-b3lyp", waters, 4, {
    const auto ks = solved(rks(XCType::CAMB3LYP), frame);
    return TDA{ks}.solve(1).energy_ev.front();
});
// atv_perf run --case scf.uks-beta-imom-cpu --size 7 --threads 1 --warmup 0 --repeats 1
// Seven aligned waters (+1), 49 AOs, beta 33 to 34, wB97X/STO-3G, Fine/level 3, thresholds 1e-11 and 1e-8.
// AMD EPYC 9655, one thread, best of five alternating warm calls against PySCF 2.15.1 UKS.kernel + mom_occ_.
// Native 13.0178 s vs 62.3525 s. Separate Python UKS.delta_scf comparison 13.8451 s vs 58.1303 s.
ATV_CALL(
    "uks-beta-imom", water_chain::aligned, 7,
    {
        const int beta = 5 * (frame.nlocal() / 3) - 1;
        UKS method{BasisSet::STO3G, beta + 1, beta, XCType::WB97X, 1};
        method.set_grid(GridLevel::Fine);
        method.set_convergence(1e-11, 1e-8);
        method.set_max_iter(water_chain::kMaxIterations);
        method.set_init_guess(InitGuess::MINAO);
        method.set_damping(0.);
        method.set_diis(8, 1);
        const auto result = method.delta_scf(frame, beta - 1, beta, SlaterDeterminant::Spin::beta);
        const double gap = (result.e_excited - result.e_ground) * units::kHartreeInEv;
        if (!(std::abs(result.delta_e_ev - gap) <= 1e-10))
            throw std::runtime_error("UKS vertical gap disagrees with the total energies");
        return result.delta_e_ev;
    },
    [](Session& session, int count, double value) {
        if (count == 7)
            session.check_oracle("gap", value, 2.9092483453456497, 1e-6, 0., "eV",
                                 "PySCF 2.15.1, seven aligned waters, charge +1, wB97X/STO-3G level 3, beta 33 to 34");
    });
ATV_CALL("uks-tda", oxygen, 2, {
    const auto ks = solved(uks(frame, XCType::LSDA), frame);
    return TDA{ks}.solve(1).energy_ev.front();
});
// atv_perf run --case scf.uks-tddft-cpu --variant pentadienyl --threads 1 --warmup 0 --repeats 1 --json out.json
// C5H7 (12 atoms), fresh STO-3G LSDA 99x770 and three roots. After warm-up, best of five alternating calls
// on one AMD EPYC 9655 thread: 14.7614 s here and 70.5901 s for PySCF 2.15.1 UKS + CasidaTDDFT.
ATV_PERF_CASE(s, {"scf.uks-tddft-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "UKS LSDA spectrum of oxygen or pentadienyl",
                  {"default", "pentadienyl"},
                  0.03,
                  1e-4})
{
    if (s.variant() == "default")
    {
        measure(s, oxygen, 2, [](Frame& frame, bool) {
            const auto ks = solved(uks(frame, XCType::LSDA), frame);
            return TDDFT{ks}.solve(1).energy_ev.front();
        });
        return;
    }

    const Frame start = pentadienyl();
    ExcitedStatesResult result;
    const auto sample = [&] {
        Frame frame = start;
        UKS mf(BasisSet::STO3G, 19, 18, XCType::LSDA);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_max_iter(200);
        mf.set_convergence(1e-11, 1e-9);
        mf.set_grid(99, 770);
        const auto ks = solved(std::move(mf), frame);
        result = TDDFT{ks}.solve(3);
    };
    s.warmup(sample);
    s.measure(1, "call", sample);
    s.metric("atoms", start.nlocal(), "count");
    constexpr std::array ev{3.0755059629604595, 5.168529253654912, 5.703524795354906};
    constexpr std::array strength{0.0019356703804044406, 0.00014295123101053814, 0.09611221655263531};
    constexpr auto source = "PySCF 2.15.1 C5H7 STO-3G LDA_X,LDA_C_VWN MINAO 99x770 unpruned Treutler/Becke "
                            "SCF 1e-11/1e-9 CasidaTDDFT 1e-11 length gauge";
    for (std::size_t i = 0; i < ev.size(); ++i)
    {
        const auto label = std::to_string(i + 1);
        s.check_oracle("energy_" + label, result.energy_ev.at(i), ev[i], 1e-5, 0., "eV", source);
        s.check_oracle("strength_" + label, result.oscillator_strength.at(i), strength[i], 1e-6, 0., "", source);
    }
}
// atv_perf run --case scf.cvs-ip-adc2x-cpu --size 20 --threads 1 --warmup 1 --repeats 1
// 20 waters 4 Å apart, Cartesian STO-3G, RHF (1e-11 Ha, residual 1e-9), 20 core orbitals, three roots.
// AMD EPYC 9655, one thread, best of five alternating warm calls per program.
// Native 48.4983 s vs PySCF 2.15.1 72.0620 s. Separate Python series 44.6387 s vs PySCF 2.15.1 72.5447 s.
// Both series used PySCF kernel_gs, RADCIPCVS.gen_matvec in sqrt(2I-P) coordinates and davidson1
// with 20 core guesses, max_space=512, residual 1e-9 Ha, no properties and approximate transition moments.
ATV_CALL("cvs-ip-adc2x", waters, 20, {
    RHF reference{BasisSet::STO3G, 0, 1e-11, 200};
    reference.set_convergence(1e-11, 1e-9);
    const auto hf = solved(std::move(reference), frame);
    const auto roots = ADC{hf}.cvs_ip_adc2x(frame.nlocal() / 3, 3);
    return roots.energy_ev.at(0) + roots.energy_ev.at(1) + roots.energy_ev.at(2);
});

// AMD EPYC 9655, one thread, best of five after warm-up. Fresh UKS and four
// roots, alternating Python calls with PySCF 2.15.1 UKS and frozen get_ab.
// Pentanal cation (16 atoms): TDDFT.cvs(4, 1) 38.6684 s, PySCF 81.6230 s.
// Native case: atv_perf run --case scf.uks-cvs-cpu --threads 1 --repeats 5
ATV_PERF_CASE(
    s, {"scf.uks-cvs-cpu", Backend::cpu, Scope::warm_e2e, "Pentanal cation, 16 atoms, one core per spin", {"pentanal"}})
{
    measure(
        s, alkanal<5>, 5,
        [](Frame& frame) {
            const auto ks = alkanal_cation(frame);
            return TDDFT{ks}.cvs(4, 1).energy_ev.at(0);
        },
        [](Session& session, int, double value) {
            session.check_oracle("first", value, 500.5767887351887, 1e-5, 0., "eV",
                                 "PySCF 2.15.1 pentanal cation, STO-3G UKS LSDA 99 x 770, frozen get_ab");
        });
}

// AMD EPYC 9655, one thread, best of five after warm-up. Fresh UKS and four
// roots, alternating Python calls with PySCF 2.15.1 UKS and projected get_ab.
// Butanal cation (13 atoms): TDDFT.rew(4, 275, 292) 24.0392 s, PySCF 41.2890 s.
// Native case: atv_perf run --case scf.uks-rew-cpu --threads 1 --repeats 5
ATV_PERF_CASE(s, {"scf.uks-rew-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Butanal cation, 13 atoms, orbital gaps 275 to 292 eV",
                  {"butanal"}})
{
    measure(
        s, alkanal<4>, 4,
        [](Frame& frame) {
            const auto ks = alkanal_cation(frame);
            return TDDFT{ks}.rew(4, 275., 292.).energy_ev.at(0);
        },
        [](Session& session, int, double value) {
            session.check_oracle("first", value, 274.8416073647133, 1e-5, 0., "eV",
                                 "PySCF 2.15.1 butanal cation, STO-3G UKS LSDA 99 x 770, projected get_ab");
        });
}

ATV_CALL("ea-adc2", waters, 4, {
    const auto hf = solved(rhf(), frame);
    return ADC{hf}.ea_adc2().energy_ev.front();
});
// atv_perf run --case scf.ea-adc3-cpu --size 14 --threads 1 --warmup 0 --repeats 1
// 14 waters, Cartesian STO-3G, MINAO RHF (1e-11/1e-9), three roots (1e-9 Ha), full moments.
// AMD EPYC 9655, one warm-up then best of five alternating calls, one thread each.
// Native 8.6228 s and Python 8.7665 s vs PySCF 2.15.1 52.6832 s (Davidson lindep 1e-24).
ATV_CALL("ea-adc3", waters, 14, {
    auto mf = rhf();
    mf.set_init_guess(InitGuess::MINAO);
    mf.set_convergence(1e-11, 1e-9);
    mf.calc_energy(frame);
    const auto result = ADC{mf}.ea_adc3(3);
    if (result.energy_ev.size() != 3 || !std::ranges::is_sorted(result.energy_ev) || result.spec_factor.size() != 3 ||
        result.residual_norm_ha.size() != 3)
        throw std::runtime_error("incomplete EA-ADC(3) spectrum");
    for (std::size_t i = 0; i < 3; ++i)
    {
        if (!std::isfinite(result.energy_ev[i]) || !std::isfinite(result.spec_factor[i]) || result.spec_factor[i] < 0 ||
            !(result.residual_norm_ha[i] <= 1e-9))
            throw std::runtime_error("invalid EA-ADC(3) root");
    }
    return result.energy_ev.front();
});
ATV_CALL("ee-adc2", waters, 4, {
    const auto hf = solved(rhf(), frame);
    return ADC{hf}.adc2().energy_ev.front();
});
// atv_perf run --case scf.ip-adc2-density-cpu --size 22 --threads 1 --warmup 0 --repeats 1
// 22 parallel waters 4 Å apart, Cartesian STO-3G, fresh MINAO RHF (1e-11 Ha, gradient 1e-10)
// and three unrelaxed IP densities. Both runs reached full residuals <= 1e-11 Ha.
// Best of five alternating calls on AMD EPYC 9655 with one thread each, 13.4875 s in atv_perf,
// 13.6923 s via RHF.calc_energy and ADC.ip_adc2_density(3),
// and 76.4028 s for PySCF 2.15.1 RADCIP.make_rdm1 (exact amplitudes, Davidson max_space=96, lindep=1e-26).
ATV_CALL("ip-adc2-density", waters, 22, {
    auto hf = rhf();
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_convergence(1e-11, 1e-10);
    hf.calc_energy(frame);
    constexpr int roots = 3;
    const auto result = ADC{hf}.ip_adc2_density(roots);
    const auto& dm = result.density_mo;
    if (dm.shape(0) != roots || dm.shape(1) != dm.shape(2) || result.spectrum.energy_ev.size() != roots)
        throw std::runtime_error("Incomplete IP-ADC(2) density result");
    const int electrons = hf.determinant().n_electrons_total() - 1;
    for (int k = 0; k < roots; ++k)
    {
        double trace = 0;
        for (std::size_t i = 0; i < dm.shape(1); ++i)
            trace += dm(k, i, i);
        if (!(std::abs(trace - electrons) <= 1e-10) || !std::isfinite(result.spectrum.energy_ev[k]))
            throw std::runtime_error("Invalid IP-ADC(2) density or ionization energy");
    }
    return magnitude(dm);
});
// atv_perf run --case scf.eom-ee-ccsd-cpu --size 9 --threads 1 --warmup 0 --repeats 1
// Nine waters, Cartesian STO-3G, fresh RHF + CCSD + three singlets, AMD EPYC 9655.
// After a two-water warmup, best of five alternating calls on one thread,
// native 28.149 s, Python 27.126 s, PySCF 2.15.1 EOMEESinglet.kernel 48.848 s.
// RHF energy 1e-11 Ha, gradient 1e-9, CCSD amplitudes 1e-10, right residuals <= 1e-9 Ha.
ATV_CALL("eom-ee-ccsd", waters, 9, {
    auto hf = rhf();
    hf.set_convergence(1e-11, 1e-9);
    const auto result = CCSD{hf}.eom_ee_ccsd(frame, 3);
    return std::accumulate(result.energy_ev.begin(), result.energy_ev.end(), 0.);
});

/// Neutral doublet H(2p+1) with alternating 0.74 and 1.50 Å separations.
Frame hydrogen_doublet(int pairs)
{
    if (pairs > 32)
        throw UsageError("hydrogen doublet supports 1 to 32 pairs");
    Frame frame(2 * pairs + 1);
    frame.box = cpu::Box::cubic(200.);
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_mass)[i] = 1.008;
        frame.span(kAtom_x)[i] = 0;
        frame.span(kAtom_y)[i] = 0;
        const int pair = i / 2;
        frame.span(kAtom_z)[i] = pair * 2.24 + (i % 2) * 0.74;
    }
    return frame;
}

// atv_perf run --case scf.ueom-ea-ccsd-cpu --size 23 --threads 1 --warmup 0 --repeats 1
// H47 doublet, STO-3G, four roots. Best of five alternating rounds after warm-up,
// AMD EPYC 9655, one thread each. Atomiverse 0.1.0 took 31.736884 s and PySCF 2.15.1
// (UHF + UCCSD + EOMEA with a 1e-9 Ha right residual) took 24.051397 s.
// Same settings on H55 with three roots, UCCSD.eom_ea_ccsd(frame, n_states=3)
// took 56.185963 s in Python and PySCF 2.15.1 took 60.050078 s.
ATV_CALL("ueom-ea-ccsd", hydrogen_doublet, 7, {
    const int pairs = frame.nlocal() / 2;
    UHF hf(BasisSet::STO3G, pairs + 1, pairs, 0, 1e-11, 200);
    hf.set_init_guess(InitGuess::MINAO);
    hf.set_convergence(1e-11, 1e-8);
    CCSD cc{hf};
    cc.set_max_iter(200);
    const auto result = cc.eom_ea_ccsd(frame, 4);
    if (result.energy_ev.size() != 4 || !std::ranges::is_sorted(result.energy_ev) ||
        !std::ranges::all_of(result.residual_norm_ha, [](double r) { return r < 1e-9; }))
        throw std::runtime_error("Invalid attachment roots");
    return std::accumulate(result.energy_ev.begin(), result.energy_ev.end(), 0.);
});
// atv_perf run --case scf.uadc3-ee-cpu --size 28 --threads 1 --repeats 5
// H28+, Cartesian STO-3G, four spin-conserving roots. The suite compares
// with PySCF 2.15.1 UADCEE.gen_matvec and davidson1 (lindep=1e-22).
ATV_CALL("uadc3-ee", uhf_tda::hydrogen_chain, 32, {
    const int alpha = frame.nlocal() / 2;
    UHF mf{BasisSet::STO3G, alpha, alpha - 1, 1, 1e-11, 200};
    mf.set_init_guess(InitGuess::MINAO);
    mf.set_convergence(1e-11, 1e-10);
    mf.calc_energy(frame);
    const auto result = ADC<UHF>{mf}.solve(4);
    const auto& e = result.energy_ev;
    if (e.size() != 4 || !std::ranges::is_sorted(e) ||
        !std::ranges::all_of(e, [](double v) { return std::isfinite(v); }))
        throw std::runtime_error("invalid neutral ADC(3) spectrum");
    if (result.residual_norm_ha.size() != e.size() ||
        !std::ranges::all_of(result.residual_norm_ha, [](double r) { return r >= 0 && r <= 1e-9; }))
        throw std::runtime_error("invalid neutral ADC(3) full residual in Hartree");
    return e.front();
});
ATV_CALL("eom-ip-ea-ccsd", waters, 2, {
    auto hf = rhf();
    CCSD cc{hf};
    return cc.eom_ip_ccsd(frame).energy_ev.front() + cc.eom_ea_ccsd(frame).energy_ev.front();
});
// Fresh UHF through four right ionizations of an aligned (H2O)n+ chain.
// atv_perf run --case scf.ueom-ip-ccsd-cpu --size 8 --threads 1 --warmup 0 --repeats 1
// PySCF 2.15.1 UHF, UCCSD and EOMIP with the same MO integrals reused.
// Rescale the DIIS vectors by 1e5 before extrapolation and undo it afterward
// to keep the absolute dependence cutoff below the 1e-10 increment threshold.
// Davidson residual 1e-9 Ha, dependence cutoff 1e-24, subspace 40 in PySCF.
// Best of five alternating samples after one warm-up, AMD EPYC 9655, 24 atoms, one thread.
// Four roots, 24 atoms: native 31.4760 s, PySCF 52.9678 s.
// With three roots, 24 atoms: native 30.8883 s, PySCF 51.4089 s.
// With three roots and --size 9, 27 atoms: native 53.9592 s, PySCF 76.3632 s.
ATV_PERF_CASE(s, {"scf.ueom-ip-ccsd-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "UHF and four EOM-IP-CCSD roots of (H2O)n+ in STO-3G",
                  {"cold"}})
{
    const auto chain = [](int count) {
        if (count > 10)
            throw UsageError("choose 1 to 10 waters for the in-core calculation");
        return water_chain::aligned(count);
    };
    EOMIPCCSDResult result;
    const auto call = [&result](Frame& frame) {
        const int waters = frame.nlocal() / 3;
        UHF mf(BasisSet::STO3G, 5 * waters, 5 * waters - 1, 1, 1e-11, 200);
        mf.set_init_guess(InitGuess::MINAO);
        mf.set_convergence(1e-11, 1e-8);
        mf.set_damping(0.);
        mf.set_diis(8, 1);
        CCSD<UHF> method(mf);
        method.set_max_iter(200);
        method.set_convergence(1e-10);
        method.set_diis(8);
        result = method.eom_ip_ccsd(frame, 4);
        return result.energy_ev.at(0);
    };
    measure(s, chain, 6, call, [&result](Session& session, int count, double first_ip) {
        const auto& e = result.energy_ev;
        const auto& residual = result.residual_norm_ha;
        const bool valid = result.converged && e.size() == 4 && std::ranges::is_sorted(e) &&
                           std::ranges::all_of(e, [](double x) { return std::isfinite(x); }) && residual.size() == 4 &&
                           std::ranges::all_of(residual, [](double x) { return x >= 0 && x < 1e-9; });
        session.check_invariant("spectrum", valid ? 0. : 1., 0., "1",
                                "Four ordered roots with normalized residuals below 1e-9 Ha");
        session.metric("first_ip", first_ip, "eV");
        constexpr double roots[][4] = {{8.830492624597817, 8.830492624654415, 9.423793153478936, 9.423793153486454},
                                       {8.635868484025329, 8.635868484181326, 9.100963937055528, 9.100963937087533},
                                       {8.5058903330176, 8.505890333324064, 8.906549170538186, 8.906549170614335},
                                       {8.412951245414652, 8.412951245828893, 8.776697214421437, 8.776697214445022}};
        const int row = count - 5;
        if (row >= 0 && row < std::ssize(roots))
        {
            for (int k = 0; k < 4; ++k)
            {
                session.check_oracle("ip_" + std::to_string(k + 1), e.at(k), roots[row][k], 1e-5, 0., "eV",
                                     "PySCF 2.15.1, (H2O)" + std::to_string(count) + "+");
            }
        }
    });
}
ATV_CALL("cvs-eom-ip-ccsd", waters, 2, {
    auto hf = rhf();
    return CCSD{hf}.cvs_eom_ip_ccsd(frame, frame.nlocal() / 3).energy_ev.front();
});
// atv_perf run --case scf.bse-cpu --size 15 --threads 1 --warmup 1 --repeats 1
// 15 STO-3G waters at 4 Å, RHF (1e-11, 1e-9) through five full singlet strengths.
// AMD EPYC 9655, one thread, five alternating pairs. Native best 9.01843 s,
// PySCF 2.15.1 best 80.3481 s (RKS HF, all dRPA poles, GWExact, exact ERI
// factors, BSE.kernel, 225 trial vectors, residual 1e-9 Ha).
ATV_CALL("bse", waters, 15, {
    auto reference = rhf();
    reference.set_convergence(1e-11, 1e-9);
    const auto hf = solved(std::move(reference), frame);
    const auto states = BSE<RHF>{hf}.solve(5);
    const auto& f = states.oscillator_strength;
    return std::sqrt(std::inner_product(f.begin(), f.end(), f.begin(), 0.));
});
ATV_CALL("g0w0", waters, 4, {
    const auto hf = solved(rhf(), frame);
    return G0W0{hf}.run().ip_ev;
});
// atv_perf run --case scf.g0w0-cd-cpu --size 6 --threads 1
// Six STO-3G waters, RHF + nonlinear contour deformation through LUMO (31 levels).
// AMD EPYC 9655, one thread, best of five native calls 1.34898 s. Best of five
// alternating Python calls with Atomiverse 1.02838 s and PySCF 2.15.1 RHF + GWCD
// 60.4005 s (100 nodes, 0.001 Ha, spherical JK fit).
ATV_CALL("g0w0-cd", waters, 6, {
    auto reference = rhf();
    reference.set_convergence(1e-11, 1e-9);
    const auto hf = solved(std::move(reference), frame);
    std::vector<int> targets(5 * (frame.nlocal() / 3) + 1);
    std::iota(targets.begin(), targets.end(), 0);
    const auto qp = G0W0{hf}.solve_cd(targets);
    if (qp.size() != targets.size() || !std::ranges::all_of(qp, [](double e) { return std::isfinite(e); }))
        throw std::runtime_error("invalid contour-deformation G0W0 spectrum");
    return (qp.back() - qp[qp.size() - 2]) * units::kHartreeInEv;
});
ATV_CALL("g0w0-linearized", waters, 16, {
    const int count = frame.nlocal() / 3;
    if (count > 32)
        throw UsageError("--size must be in [1, 32]");
    auto reference = rhf();
    reference.set_convergence(1e-11, 1e-9);
    const auto hf = solved(std::move(reference), frame);
    const auto spectrum = G0W0{hf, true}.run();
    const auto& qp = spectrum.qp_energy_ha;
    const auto finite = [](double x) { return std::isfinite(x); };
    if (!spectrum.converged || spectrum.n_occ != 5 * count || qp.size() != std::size_t{7} * count ||
        !spectrum.z_factors || spectrum.z_factors->size() != qp.size() || !std::ranges::all_of(qp, finite) ||
        !std::ranges::all_of(*spectrum.z_factors, finite))
        throw std::runtime_error("invalid linearized G0W0 spectrum");
    const auto lumo = static_cast<std::size_t>(spectrum.n_occ);
    const double gap = (qp[lumo] - qp[lumo - 1]) * units::kHartreeInEv;
    if (!(std::abs(spectrum.gap_ev - gap) <= 1e-12))
        throw std::runtime_error("linearized G0W0 gap disagrees with LUMO minus HOMO");
    return spectrum.gap_ev;
});
// Five Cartesian STO-3G waters, 4 Å apart. Native case: atv_perf run --case scf.gf2-cpu --threads 1.
// RHF.calc_energy(frame) + GF2(rhf).solve() vs PySCF 2.15.1 RHF + uncompressed RAGF2
// (build_se, eig, chemical potential, pole assignments, energy_mp2). AMD EPYC 9655, one thread,
// best of five alternating calls after warm-up. Atomiverse took 41.871 s and PySCF took 71.5491 s.
ATV_CALL("gf2", waters, 5, {
    auto hf = rhf();
    hf.set_convergence(1e-11, 1e-9);
    const auto reference = solved(std::move(hf), frame);
    return GF2{reference}.solve().gap_ev;
});

// Charges and surroundings
ATV_CALL("dmet", hydrogen_chain, 92, {
    RHF hf{BasisSet::STO3G, 0, 1e-12};
    hf.set_convergence(1e-12, 1e-9);
    return DMET{hf}.calc_energy(frame).e_tot;
});
// atv_perf run --case scf.counterpoise-cpu --variant ions --size 42 --threads 1
// Proton transfer in 42 waters (126 atoms, 294 AOs), five cold RHF/STO-3G solves per call.
// AMD EPYC 9655, one thread, best of five: native 10.0551 s, Python 11.1545 s, PySCF 2.15.1 87.9353 s.
ATV_PERF_CASE(s, {"scf.counterpoise-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "RHF/STO-3G water chain in two fragments",
                  {"default", "ions"},
                  0.03,
                  1e-4})
{
    const bool ions = s.variant() == "ions";
    const auto fragments = [ions](int count) {
        if (count < 2)
            throw UsageError("counterpoise requires at least two waters");
        auto frame = waters(count);
        frame.block("atoms").insert(cpu::kAtomGroupMask.key,
                                    cpu::ColumnSpec{ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
        const int split = ions ? 3 * (count / 2) : 3;
        auto groups = frame.span(cpu::kAtomGroupMask);
        for (int i = 0; i < frame.nlocal(); ++i)
            groups[i] = i < split ? 1 : 2;
        if (ions)
        {
            // Move the first H of the right fragment to the last O of the left one.
            const int h = split + 1;
            frame.span(kAtom_x)[h] = frame.span(kAtom_x)[split - 3] + 0.95;
            frame.span(kAtom_y)[h] = 0.0;
            frame.span(kAtom_z)[h] = frame.span(kAtom_z)[split - 3] + 0.25;
            groups[h] = 1;
        }
        return frame;
    };
    measure(s, fragments, 8, [ions](Frame& frame, bool) {
        if (!ions)
        {
            auto hf = rhf();
            return Counterpoise{}.run(frame, hf).e_int_cp;
        }
        RHF hf{BasisSet::STO3G, 0, 1.e-11, water_chain::kMaxIterations};
        hf.set_convergence(hf.tol(), 1.e-8);
        hf.set_diis(8, 1);
        hf.set_max_memory_mb(4000);
        return Counterpoise{}.run(frame, hf, {1, -1}).e_int_cp;
    });
}
// atv_perf run --case scf.cpcm-cpu --threads 1, four waters (12 atoms), RHF/STO-3G.
// AMD EPYC 9655, best of five, native 0.229225 s, Python 0.229868 s, PySCF 2.15.1 PCM 5.15109 s.
ATV_CALL("cpcm", waters, 4, {
    WithSolvent hf{rhf(), SolventModel::CPCM, 78.3553};
    return hf.calc_energy(frame).energy_ha;
});
// atv_perf run --case scf.vertical-cpcm-cpu --threads 1 --repeats 5, five waters (15 atoms), STO-3G to 6-31G.
// AMD EPYC 9655, one thread, native best of five 0.736458 s. Alternating best of three after warm-up:
// Python 0.760710 s, PySCF 2.15.1 PCM with frozen slow charges in the core Hamiltonian 45.1608 s.
ATV_CALL("vertical-cpcm", waters, 5, {
    WithSolvent reference{RHF{BasisSet::STO3G, 0, 1e-10, 150}, SolventModel::CPCM, 78.4};
    WithSolvent target{RHF{BasisSet::Pople631G, 0, 1e-10, 150}, SolventModel::CPCM, 78.4};
    for (auto* method : {&reference, &target})
    {
        method->mf().set_convergence(1e-10, 1e-8);
        method->mf().set_diis(8, 1);
    }
    if (!reference.calc_energy(frame).converged)
        throw std::runtime_error("Equilibrium C-PCM did not converge");
    target.set_nonequilibrium(reference, 1.78);
    const auto result = target.calc_energy(frame);
    if (!result.converged)
        throw std::runtime_error("Vertical C-PCM did not converge");
    return result.energy_ha;
});
// atv_perf run --case scf.cpcm-rks-cpu --threads 1, 10 waters (30 atoms), PBE/STO-3G, Fine.
// AMD EPYC 9655, one thread each, alternating after warm-up with PySCF 2.15.1 solvent.PCM(mf).kernel().
// Best of five runs took 2.80206 s native and 73.8059 s in PySCF.
// Best of three Python calls took 2.65162 s with calc_energy and 76.8860 s in PySCF.
ATV_CALL("cpcm-rks", waters, 10, { return cpcm_energy(RKS{BasisSet::STO3G, XCType::PBE}, frame); });
// atv_perf run --case scf.cpcm-uhf-cpu --threads 1, triplet O2 + three waters (11 atoms), UHF/STO-3G.
// AMD EPYC 9655, best of five, native 0.795161 s, Python 0.625921 s, PySCF 2.15.1 PCM 60.2427 s.
ATV_CALL("cpcm-uhf", oxygen, 3, {
    const auto [up, down] = triplet(frame);
    return cpcm_energy(UHF{BasisSet::STO3G, up, down}, frame);
});
// atv_perf run --case scf.cpcm-uks-cpu --threads 1, OH + 4 waters (14 atoms), PBE/STO-3G, Fine.
// AMD EPYC 9655, one thread each, alternating after warm-up with PySCF 2.15.1 solvent.PCM(mf).kernel().
// Best of five runs took 3.86706 s native and 37.9420 s in PySCF.
// Best of three Python calls took 4.98900 s with calc_energy and 41.8610 s in PySCF.
ATV_CALL("cpcm-uks", hydroxyl_chain, 5, {
    const int alpha = 5 * ((frame.nlocal() + 1) / 3);
    return cpcm_energy(UKS{BasisSet::STO3G, alpha, alpha - 1, XCType::PBE}, frame);
});
ATV_CALL("esp-charges", waters, 8, {
    const auto hf = solved(rhf(), frame);
    return magnitude(cpu::ChelpgCharges{}.fit(hf.result_handle(), frame));
});
ATV_CALL("lowdin", waters, 16, {
    const auto hf = solved(rhf(), frame);
    return magnitude(cpu::lowdin_charge(hf.result_handle(), frame));
});

} // namespace
