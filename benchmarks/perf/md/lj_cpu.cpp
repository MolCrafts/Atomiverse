/// @file benchmarks/perf/md/lj_cpu.cpp
/// @brief md.lj-cpu: CPU MD steps of an LJ, EAM or SW+LJ crystal.
///
/// Variants (models): `lj` distorted simple cubic lattice at 0.8 Å⁻³,
/// ε = 1 eV, σ = 1 Å, m = 1 amu, cutoff 2.5 Å (shifted), dt = 0.005 reduced;
/// `eam` Sutton–Chen FCC Cu, a = 3.61 Å, cutoff 5.5 Å, dt = 1 fs;
/// `sw-lj` Stillinger–Weber diamond Si plus a shifted LJ overlay
/// (ε = 0.01 eV, σ = 2 Å), dt = 0.5 fs. eam and sw-lj need ATV_BUILD_MOLPY.
/// --size is the lattice side in unit cells (default 6). Velocity Verlet,
/// NVE, skin 0.3 Å, energy and virial every step.
///
/// Options: --param tilt=XY,XZ,YZ (Å; a triclinic cell, default 0,0,0),
/// --param nested=1 (the same MD mounted inside a generic outer Driver).
///
/// One warm-up run and one sample are --steps steps each (default 100) on
/// one continuing trajectory: LAMMPS reproduces it with
/// WARM = warmup·steps and STEPS = repeats·steps. Artifacts (--artifacts):
/// `data` (LAMMPS data of the initial state), `eam`/`sw` (the same
/// potential as LAMMPS tables) and per-rank owner snapshots
/// `initial.rank<r>.csv` (after the initial force call) and
/// `final.rank<r>.csv` (after the samples).
///
/// Checks (one rank): NVE energy conservation over the samples; the final
/// energy and forces against a fresh cpu::Evaluate at the final positions
/// (neighbor list rebuilt from scratch); for lj also the initial forces of
/// up to 64 atoms against a direct sum over every periodic image.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/timer.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/dynamics/brownian.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/internal/open_positions.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "snapshot.h"
#ifdef ATV_HAS_MPI
#include <mpi.h>
#endif
#ifdef ATV_HAS_MOLPY
#include "atomiverse/cpu/potentials/eam.h"
#include "atomiverse/cpu/potentials/sw.h"
#include "atomiverse/potentials/internal/sw_tables.h"
#endif

namespace
{
using namespace ATV;
using namespace atv_perf;

/// A generic outer workflow: native nested Driver/ScopedPlan execution of the
/// same MD, without a second MD implementation or another force path.
class NestedWorkflow : public cpu::Driver<scf::Phase>
{
  public:
    void run(cpu::Frame& frame)
    {
        setup_pass(frame);
        step_once(0);
        teardown_pass();
    }

  protected:
    void validate_components() const override {}
};

class Snapshot : public cpu::Component
{
  public:
    explicit Snapshot(std::function<void(const cpu::Frame&)> write) : write_(std::move(write)) {}
    [[nodiscard]] std::string name() const override { return "BenchmarkSnapshot"; }
    void launch(const cpu::LaunchContext& ctx) override { write_(ctx.frame); }

  private:
    std::function<void(const cpu::Frame&)> write_;
};

struct Model
{
    std::string name;
    std::string units;
    int basis_size;
    double spacing, mass, thermal_energy, dt, cutoff;
};

Model model_of(std::string_view v)
{
    const double kb_300 = 300.0 * 8.617333262145e-5;
    if (v == "lj")
    {
        return {"lj", "lj", 1, std::cbrt(1.0 / 0.8), 1.0, 1.0, 0.005, 2.5};
    }
#ifdef ATV_HAS_MOLPY
    if (v == "eam")
        return {"eam", "metal", 4, 3.61, 63.546, kb_300, 0.001, 5.5};
    if (v == "sw-lj")
    {
        return {"sw-lj", "metal", 8,      5.43,
                28.0855, kb_300,  0.0005, cpu::SWPotential(molrs::Element::Si, "stillinger-weber").cutoff()};
    }
#endif
    throw UsageError("md.lj-cpu variant " + std::string(v) + " needs ATV_BUILD_MOLPY=ON");
}

std::array<double, 3> parse_tilt(const std::string& text)
{
    std::array<double, 3> t{};
    std::stringstream ss(text);
    std::string item;
    for (int k = 0; k < 3; ++k)
    {
        if (!std::getline(ss, item, ','))
            throw UsageError("--param tilt needs XY,XZ,YZ");
        std::size_t end = 0;
        try
        {
            t[k] = std::stod(item, &end);
        }
        catch (const std::exception&)
        {
            end = 0;
        }
        if (end != item.size() || !std::isfinite(t[k]))
            throw UsageError("--param tilt: bad number '" + item + "'");
    }
    if (std::getline(ss, item))
        throw UsageError("--param tilt needs exactly three values");
    return t;
}

/// The distorted crystal with Maxwell velocities (zero total momentum).
cpu::Frame make_crystal(const Model& m, int side, const std::array<double, 3>& tilt)
{
    const int n = side * side * side * m.basis_size;
    const double length = side * m.spacing;
    constexpr double basis[8][3] = {{0, 0, 0},       {0, .5, .5},     {.5, 0, .5},     {.5, .5, 0},
                                    {.25, .25, .25}, {.25, .75, .75}, {.75, .25, .75}, {.75, .75, .25}};
    cpu::Frame frame(n);
    Mat3 cell = Mat3::cubic(length);
    cell(0, 1) = tilt[0];
    cell(0, 2) = tilt[1];
    cell(1, 2) = tilt[2];
    frame.box.set_cell(cell);
    std::mt19937 random(87287);
    std::normal_distribution<double> velocity(
        0.0, std::sqrt(m.thermal_energy * units::from_style(m.units).velocity_impulse.scale() / m.mass));
    double mean[3]{};
    const bool lj = m.name == "lj";
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_tag)[i] = i + 1;
        frame.span(kAtom_type)[i] = 1;
        frame.span(kAtom_mass)[i] = m.mass;
        const int c = i / m.basis_size;
        const int b = i % m.basis_size;
        const int plane = c / (side * side);
        const double offset = lj ? 0.5 : 0.05;
        const double distortion = lj ? 0.01 : 0.001;
        // Small deterministic distortions make the force checks meaningful.
        const double s[3] = {(plane + basis[b][0] + offset + distortion * std::sin(i * 1.7)) / side,
                             ((c / side) % side + basis[b][1] + offset + distortion * std::sin(i * 2.3)) / side,
                             (c % side + basis[b][2] + offset + distortion * std::sin(i * 3.1)) / side};
        const auto r = frame.box.to_cartesian({s[0], s[1], s[2]});
        frame.span(kAtom_x)[i] = r[0];
        frame.span(kAtom_y)[i] = r[1];
        frame.span(kAtom_z)[i] = r[2];
        mean[0] += frame.span(kAtom_vx)[i] = velocity(random);
        mean[1] += frame.span(kAtom_vy)[i] = velocity(random);
        mean[2] += frame.span(kAtom_vz)[i] = velocity(random);
    }
    for (int i = 0; i < n; ++i)
    {
        frame.span(kAtom_vx)[i] -= mean[0] / n;
        frame.span(kAtom_vy)[i] -= mean[1] / n;
        frame.span(kAtom_vz)[i] -= mean[2] / n;
    }
    return frame;
}

void write_data(std::ostream& data, const cpu::Frame& frame, const Model& m, double length,
                const std::array<double, 3>& tilt)
{
    const int n = frame.nlocal();
    data << std::setprecision(17) << "Shared ATV/LAMMPS CPU state; " << m.units << " units\n\n"
         << n << " atoms\n1 atom types\n\n0 " << length << " xlo xhi\n0 " << length << " ylo yhi\n0 " << length
         << " zlo zhi\n";
    if (tilt[0] != 0 || tilt[1] != 0 || tilt[2] != 0)
        data << tilt[0] << ' ' << tilt[1] << ' ' << tilt[2] << " xy xz yz\n";
    data << "\nMasses\n\n1 " << m.mass << "\n\nAtoms # atomic\n\n";
    for (int i = 0; i < n; ++i)
    {
        data << frame.span(kAtom_tag)[i] << " 1 " << frame.span(kAtom_x)[i] << ' ' << frame.span(kAtom_y)[i] << ' '
             << frame.span(kAtom_z)[i] << '\n';
    }
    data << "\nVelocities\n\n";
    for (int i = 0; i < n; ++i)
    {
        data << frame.span(kAtom_tag)[i] << ' ' << frame.span(kAtom_vx)[i] << ' ' << frame.span(kAtom_vy)[i] << ' '
             << frame.span(kAtom_vz)[i] << '\n';
    }
}

template <class D, class Phase>
void add_model(D& d, const Model& m, Phase force_phase)
{
    if (m.name == "lj")
    {
        d.set_evaluator(cpu::PairLJCut{1., 1., m.cutoff});
        return;
    }
#ifdef ATV_HAS_MOLPY
    if (m.name == "eam")
    {
        d.set_evaluator(cpu::EAM{cpu::EAMPotential{molrs::Element::Cu, "sutton-chen"}, m.cutoff});
        return;
    }
    d.set_evaluator(cpu::StillingerWeber{cpu::SWPotential(molrs::Element::Si, "stillinger-weber")});
    d.on(force_phase).add(cpu::PairLJCut{0.01, 2.0, m.cutoff});
#else
    (void)force_phase;
#endif
}

/// Forces of rows @p rows by a direct shifted-LJ sum (ε = σ = 1) over every
/// atom and every periodic image within the cutoff; @p cell columns are the
/// lattice vectors.
std::vector<double> direct_lj_forces(const cpu::Frame& f, const Mat3& cell, double rc, const std::vector<int>& rows)
{
    const int n = f.nlocal();
    double width = cell(0, 0);
    for (int d = 0; d < 3; ++d)
        width = std::min(width, cell(d, d));
    const double skew = std::abs(cell(0, 1)) + std::abs(cell(0, 2)) + std::abs(cell(1, 2));
    const int m = static_cast<int>(std::ceil(rc / std::max(width - skew, 1e-3))) + 1;
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    std::vector<double> out;
    out.reserve(3 * rows.size());
    for (const int i : rows)
    {
        double fi[3] = {};
        const double xi[3] = {x[i], y[i], z[i]};
        for (int j = 0; j < n; ++j)
        {
            const double xj[3] = {x[j], y[j], z[j]};
            for (int a = -m; a <= m; ++a)
            {
                for (int b = -m; b <= m; ++b)
                {
                    for (int c = -m; c <= m; ++c)
                    {
                        if (j == i && a == 0 && b == 0 && c == 0)
                            continue;
                        double d[3];
                        for (int k = 0; k < 3; ++k)
                            d[k] = xi[k] - xj[k] - a * cell(k, 0) - b * cell(k, 1) - c * cell(k, 2);
                        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if (r2 >= rc * rc)
                            continue;
                        const double s6 = 1.0 / (r2 * r2 * r2);
                        const double g = 24.0 * (2.0 * s6 * s6 - s6) / r2;
                        for (int k = 0; k < 3; ++k)
                            fi[k] += g * d[k];
                    }
                }
            }
        }
        out.insert(out.end(), fi, fi + 3);
    }
    return out;
}

/// Records the component with the largest |v - ref| (all are within atol
/// iff that one is).
void check_worst(Session& s, std::string_view name, const std::vector<double>& v, const std::vector<double>& ref,
                 double atol, std::string_view unit, std::string_view why)
{
    std::size_t worst = 0;
    for (std::size_t k = 0; k < v.size(); ++k)
    {
        if (!(std::abs(v[k] - ref[k]) <= std::abs(v[worst] - ref[worst])))
            worst = k;
    }
    s.check_cpu_twin(name, v[worst], ref[worst], atol, 0.0, unit, why);
}

/// Forces in tag order (drivers may sort rows spatially).
std::vector<double> forces_by_tag(const cpu::Frame& f)
{
    const int n = f.nlocal();
    std::vector<double> out(3 * static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        const auto t = static_cast<std::size_t>(f.span(kAtom_tag)[i] - 1);
        if (t >= static_cast<std::size_t>(n))
            throw std::runtime_error("md.lj-cpu: tags are not 1..N");
        out[3 * t] = f.span(kAtom_fx)[i];
        out[3 * t + 1] = f.span(kAtom_fy)[i];
        out[3 * t + 2] = f.span(kAtom_fz)[i];
    }
    return out;
}

ATV_PERF_CASE(s, {"md.brownian-lj-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "Overdamped Brownian dynamics of a shifted LJ crystal",
                  {"lj"},
                  0.03,
                  1e-5})
{
    const Model m = model_of("lj");
    const int side = s.size(37);
    if (side < 6 || side > 200)
        throw UsageError("--size must be in [6, 200] to fit twice the neighbor radius");
    cpu::Frame frame = make_crystal(m, side, {});
    s.metric("atoms", frame.nlocal(), "count");
    s.artifact("data", [&](std::ostream& out) { write_data(out, frame, m, side * m.spacing, {}); });
    const auto suffix = ".rank" + std::to_string(mpi_rank()) + ".csv";
    cpu::md::MD sim;
    sim.set_units(m.units);
    sim.set_integrator(cpu::md::Brownian{0.0001, 0.125, 1.25, 271828});
    sim.set_neighbor(cpu::NeighborList<>{m.cutoff, 0.3});
    add_model(sim, m, md::Phase::force);
    if (s.threads() > 0)
        sim.set_threads(s.threads());
    const cpu::Frame initial = frame;
    sim.build();
    sim.run(frame, 0);
    s.artifact("initial" + suffix, [&](std::ostream& out) { write_snapshot(out, frame); }, true);
    Timer timer(s, sim, frame, s.steps(100));
    timer.warmup();
    timer.measure();
    s.artifact("final" + suffix, [&](std::ostream& out) { write_snapshot(out, frame); }, true);
    s.metric("final_energy", frame.meta.get(kEnergy), "LJ");
    // The initial crystal has zero images and one-based tags in row order.
    const auto images = std::as_const(frame).span(kAtom_image);
    std::array<double, 3> totals{};
    auto& [owners, displacement2, change] = totals;
    owners = frame.nlocal();
    for (int i = 0; i < frame.nlocal(); ++i)
    {
        const TagInt tag = frame.span(kAtom_tag)[i];
        if (tag < 1 || tag > initial.nlocal())
        {
            // All ranks must enter the reduction even if one owner has a bad tag.
            change = std::numeric_limits<double>::infinity();
            break;
        }
        const auto row = static_cast<LocalInt>(tag - 1);
        const Vec3 delta{frame.span(kAtom_x)[i] - initial.span(kAtom_x)[row],
                         frame.span(kAtom_y)[i] - initial.span(kAtom_y)[row],
                         frame.span(kAtom_z)[i] - initial.span(kAtom_z)[row]};
        displacement2 += (delta + cpu::internal::image_offset(frame.box, images, i)).norm_squared();
        for (const auto key : {kAtom_vx, kAtom_vy, kAtom_vz})
        {
            const double dv = frame.span(key)[i] - initial.span(key)[row];
            change += dv * dv;
        }
    }
#ifdef ATV_HAS_MPI
    MPI_Allreduce(MPI_IN_PLACE, totals.data(), totals.size(), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    if (!std::isfinite(change))
        throw std::runtime_error("Brownian dynamics returned an unknown atom tag or non-finite velocity change");
    if (owners != initial.nlocal())
        throw std::runtime_error("Brownian dynamics changed the global atom count");
    if (!std::isfinite(displacement2) || displacement2 <= 0)
        throw std::runtime_error("Brownian dynamics requires a finite positive total squared displacement");
    s.check_invariant("velocity_change", change, 0.0, "LJ velocity squared",
                      "overdamped Brownian translation preserves velocities by tag");
}

ATV_PERF_CASE(s, {"md.lj-cpu",
                  Backend::cpu,
                  Scope::steady_loop,
                  "CPU MD steps: LJ, EAM or SW+LJ crystal",
                  {"lj", "eam", "sw-lj"},
                  0.03,
                  1e-5})
{
    const Model m = model_of(s.variant());
    const int side = s.size(6);
    const BigInt steps = s.steps(100);
    const auto tilt = parse_tilt(s.param("tilt", "0,0,0"));
    const bool nested = s.param("nested", "0") == "1";
    if (side < 1 || side > 200)
        throw UsageError("--size must be in [1, 200]");
    const double length = side * m.spacing;
    // A box below twice the interaction range is a different model (atoms
    // meet their own images), not a smaller benchmark.
    if (length - std::abs(tilt[0]) - std::abs(tilt[1]) - std::abs(tilt[2]) < 2.0 * (m.cutoff + 0.3))
        throw UsageError("--size " + std::to_string(side) + ": the cell is below twice cutoff + skin");
    cpu::Frame frame = make_crystal(m, side, tilt);
    Mat3 cell = Mat3::cubic(length);
    cell(0, 1) = tilt[0];
    cell(0, 2) = tilt[1];
    cell(1, 2) = tilt[2];
    const int rank = mpi_rank();
    const bool one_rank = mpi_size() == 1;
    s.artifact("data", [&](std::ostream& out) { write_data(out, frame, m, length, tilt); });
#ifdef ATV_HAS_MOLPY
    if (m.name == "eam")
    {
        s.artifact("eam", [&](std::ostream& table) {
            // The analytic potential as a LAMMPS setfl table; fine grids bound
            // the interpolation error; only the unused r < 1 Å is regularized.
            const cpu::EAMPotential potential(molrs::Element::Cu, "sutton-chen");
            constexpr double cutoff = 5.5;
            constexpr double dr = 0.0001;
            constexpr double drho = 0.005;
            constexpr int nr = 55001;
            constexpr int nrho = 200001;
            table << std::setprecision(17) << "Sutton-Chen Cu; DOI 10.1080/09500839008206493\n"
                  << "Analytic ATV parameters sampled for LAMMPS eam/alloy\n"
                  << "r<1 A regularized; benchmark never enters that interval\n"
                  << "1 Cu\n"
                  << nrho << ' ' << drho << ' ' << nr << ' ' << dr << ' ' << cutoff << "\n29 " << m.mass
                  << " 3.61 FCC\n";
            for (int i = 0; i < nrho; ++i)
                table << potential.F(i * drho) << '\n';
            for (int i = 0; i < nr; ++i)
                table << potential.f(std::max(1.0, i * dr)) << '\n';
            for (int i = 0; i < nr; ++i)
                table << i * dr * (potential.phi(std::max(1.0, i * dr)) - potential.phi(cutoff)) << '\n';
        });
    }
    if (m.name == "sw-lj")
    {
        s.artifact("sw", [&](std::ostream& table) {
            const auto& p = potentials::internal::si;
            table << std::setprecision(17) << "# Original Si SW; DOI 10.1103/PhysRevB.31.5262\nSi Si Si " << p.eps
                  << ' ' << p.sigma << ' ' << p.a << ' ' << p.lambda << ' ' << p.gamma << ' ' << p.cos_theta0 << ' '
                  << p.A << ' ' << p.B << ' ' << ATV::potentials::internal::SWParameters::p << ' '
                  << ATV::potentials::internal::SWParameters::q << " 0.0\n";
        });
    }
#endif
    const std::string suffix = ".rank" + std::to_string(rank) + ".csv";
    auto snapshot = [&](const cpu::Frame& state, const char* stage) {
        s.artifact(stage + suffix, [&](std::ostream& out) { write_snapshot(out, state); }, true);
    };

    cpu::md::MD sim;
    add_model(sim, m, md::Phase::force);
    sim.set_neighbor(cpu::NeighborList<>{m.cutoff, 0.3, 1, 0, true});
    sim.set_units(m.units);
    sim.set_integrator(cpu::md::VelocityVerlet{m.dt});
    if (s.threads() > 0)
        sim.set_threads(s.threads());
    std::vector<double> direct;
    std::vector<double> initial;
    auto initial_checks = [&](const cpu::Frame& state) {
        snapshot(state, "initial");
        if (m.name != "lj" || !one_rank)
            return;
        std::vector<int> rows;
        const int stride = std::max(1, state.nlocal() / 64);
        for (int i = 0; i < state.nlocal(); i += stride)
            rows.push_back(i);
        direct = direct_lj_forces(state, cell, m.cutoff, rows);
        const auto fx = state.span(kAtom_fx);
        const auto fy = state.span(kAtom_fy);
        const auto fz = state.span(kAtom_fz);
        for (const int i : rows)
        {
            initial.push_back(fx[i]);
            initial.push_back(fy[i]);
            initial.push_back(fz[i]);
        }
    };

    NestedWorkflow workflow;
    workflow.set_units(m.units);
    double e0 = 0;
    if (nested)
    {
        // One continuous child trajectory per outer run; the snapshot
        // component records the child's initial forces on the first run.
        bool first = true;
        workflow.on(scf::Phase::fock).add_ref(sim, 0, 0);
        workflow.on(scf::Phase::mix).add(Snapshot{[&](const cpu::Frame& st) {
            if (std::exchange(first, false))
            {
                initial_checks(st);
            }
        }});
        workflow.on(scf::Phase::diagonalize).add_ref(sim, 0, steps);
        if (s.threads() > 0)
            workflow.set_threads(s.threads());
        workflow.build();
        s.warmup([&] { workflow.run(frame); });
        if (first)
            throw UsageError("--param nested=1 needs --warmup >= 1");
        e0 = frame.meta.get(kEnergy) + frame.meta.get(kKinetic);
        s.measure(static_cast<double>(steps), "step", [&] { workflow.run(frame); });
    }
    else
    {
        sim.build();
        sim.run(frame, 0);
        initial_checks(frame);
        Timer timer(s, sim, frame, steps);
        timer.warmup();
        e0 = frame.meta.get(kEnergy) + frame.meta.get(kKinetic);
        timer.measure();
    }
    snapshot(frame, "final");
    s.metric("atoms", frame.nlocal(), "count");
    s.metric("final_energy", frame.meta.get(kEnergy), "eV");
    if (!one_rank)
        return; // the checks below need every atom on this rank

    const double e1 = frame.meta.get(kEnergy) + frame.meta.get(kKinetic);
    const double ke = frame.meta.get(kKinetic);
    // EAM's Sutton–Chen density and pair functions are cut at 5.5 Å without
    // smoothing (f(r_c) = 0.08), so every pair crossing the cutoff makes the
    // energy jump: a random walk, measured at 0.3% of E_kin over the default
    // runs, an order above the smooth models.
    const bool eam = m.name == "eam";
    s.check_invariant("nve_energy_change", (e1 - e0) / ke, eam ? 2e-2 : 2e-3, "fraction of E_kin",
                      eam ? "velocity Verlet NVE with Sutton-Chen cut at 5.5 A unsmoothed: "
                            "E_pot + E_kin random-walks by the cutoff-crossing jumps (0.3% "
                            "of E_kin measured over the default runs); a force that is not "
                            "the energy's gradient drifts far above 2%"
                          : "velocity Verlet NVE: E_pot + E_kin stays within an O(dt^2) "
                            "bounded error (cutoff crossings of the shifted potential "
                            "included); a force that is not the energy's gradient drifts "
                            "far above 0.2% of E_kin over these runs");
    if (!direct.empty())
    {
        check_worst(s, "initial_direct_force", initial, direct, 1e-9, "eV/A",
                    "independent direct sum over every atom and periodic "
                    "image (no neighbor list, no pair kernel); equal up to "
                    "summation order");
    }
    cpu::Frame fresh = frame;
    cpu::Evaluate eval;
    eval.set_units(m.units);
    add_model(eval, m, evaluate::Phase::evaluate);
    eval.set_neighbor(cpu::NeighborList<>{m.cutoff, 0.3, 1, 0, true});
    eval.build();
    eval.run(fresh);
    const char* why = "fresh cpu::Evaluate at the final positions: the MD "
                      "loop's skin-reused neighbor list is rebuilt from "
                      "scratch; equal up to pair summation order";
    s.check_cpu_twin("final_energy", frame.meta.get(kEnergy), fresh.meta.get(kEnergy), 1e-9 * frame.nlocal(), 0.0, "eV",
                     why);
    check_worst(s, "final_force", forces_by_tag(frame), forces_by_tag(fresh), 1e-9, "eV/A", why);
}

} // namespace
