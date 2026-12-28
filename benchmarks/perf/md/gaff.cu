/// @file benchmarks/perf/md/gaff.cu
/// @brief md.gaff-pme: GAFF (LJ + PME Coulomb with Amber 1-4 scaling,
///        harmonic bonds and angles, multi/harmonic dihedrals) velocity-
///        Verlet NVE steps on CUDA.
///
/// --param input=PATH reads the prepared system written by that compare's
/// compare.py (prepare()): eV / Å / e / amu, times in fs; the default is
/// md/gaff_fragment.input, the two-chain fragment of the compare (its
/// fragment.data / fragment.ff at alpha 0.35, cutoff 9, spacing 1, order 5,
/// dt 0.25 fs). The variant selects the force terms (all, nonbonded, bond,
/// angle, dihedral). One warm-up run and one sample are --steps steps
/// (default 100). --param drift_every=K (default 0: off) adds an untimed
/// NVE run of --param drift_steps (default --steps) steps from the input
/// state, sampling "step potential kinetic" [eV] every K steps into the
/// drift artifact. --param twin=0 skips the CPU twin.
///
/// Artifacts: forces (initial energy line, then fx fy fz per atom, eV/Å,
/// from cuda::Evaluate), final (positions after the samples), drift.
/// Checks: the initial energy and forces against cpu::Evaluate with the
/// same terms; for the default input and variant "all" also against the
/// OpenMM values in gaff_fragment.reference.txt; NVE energy conservation over
/// the samples.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <string>
#include <type_traits>
#include <vector>

#include "../harness/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/longrange/pme.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/angle_harmonic.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cpu/potentials/dihedral_multi_harmonic.h"
#include "atomiverse/cpu/potentials/pair_lj_cut_coul_long.h"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/longrange/pme.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/angle_harmonic.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include "atomiverse/cuda/potentials/dihedral_multi_harmonic.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut_coul_long.cuh"
#include "twin_tolerance.cuh"

namespace
{
using namespace ATV;
using namespace atv_perf;

constexpr double kFsPerPs = 1000.0;
constexpr const char* kDefaultInput = "benchmarks/perf/md/gaff_fragment.input";

/// The prepared system of compare.py.
struct System
{
    cpu::Frame frame{0};
    std::vector<LJTypeCoeff> lj;
    std::vector<double> bk, br, ak, at;
    std::vector<std::array<double, 5>> dc;
    double alpha = 0, cutoff = 0, spacing = 0, dt_fs = 0;
    int order = 0;
};

System read_system(const std::string& path)
{
    std::ifstream in(path);
    if (!in)
        throw UsageError("--param input: cannot open " + path);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    System sys;
    int n = 0;
    int nt = 0;
    int nbt = 0;
    int nat = 0;
    int ndt = 0;
    int nb = 0;
    int na = 0;
    int nd = 0;
    int nv = 0;
    double lx = 0;
    double ly = 0;
    double lz = 0;
    double xy = 0;
    double xz = 0;
    double yz = 0;
    in >> n >> lx >> ly >> lz >> xy >> xz >> yz >> nt >> nbt >> nat >> ndt >> nb >> na >> nd >> sys.alpha >>
        sys.cutoff >> sys.spacing >> sys.order >> sys.dt_fs >> nv;
    if (nv != 0 && nv != n)
        throw std::runtime_error(path + ": velocity rows must be 0 or N");
    // Diagonal rows only: unlisted pairs mix Lorentz-Berthelot, which keeps
    // the per-atom fast tile path.
    for (int i = 0; i < nt; ++i)
    {
        double eps = 0;
        double sig = 0;
        in >> eps >> sig;
        sys.lj.push_back({i, i, eps, sig});
    }
    sys.bk.resize(nbt);
    sys.br.resize(nbt);
    for (int i = 0; i < nbt; ++i)
        in >> sys.bk[i] >> sys.br[i];
    sys.ak.resize(nat);
    sys.at.resize(nat);
    for (int i = 0; i < nat; ++i)
        in >> sys.ak[i] >> sys.at[i];
    sys.dc.resize(ndt);
    for (auto& c : sys.dc)
    {
        for (double& v : c)
            in >> v;
    }
    cpu::Frame& f = sys.frame;
    f = cpu::Frame(n);
    // LAMMPS-form H (lattice vectors are the columns): a = (lx,0,0),
    // b = (xy,ly,0), c = (xz,yz,lz).
    Mat3 cell = Mat3::diagonal(lx, ly, lz);
    cell(0, 1) = xy;
    cell(0, 2) = xz;
    cell(1, 2) = yz;
    f.box.set_cell(cell);
    for (int i = 0; i < n; ++i)
    {
        in >> f.span(kAtom_x)[i] >> f.span(kAtom_y)[i] >> f.span(kAtom_z)[i] >> f.span(kAtom_charge)[i] >>
            f.span(kAtom_type)[i] >> f.span(kAtom_mass)[i];
        f.span(kAtom_tag)[i] = i;
    }
    f.clear_tag_index();
    f.rebuild_tag_index(0, n);
    for (int b = 0; b < nb; ++b)
    {
        int i = 0;
        int j = 0;
        int t = 0;
        in >> i >> j >> t;
        f.add_bond(i, j, t);
    }
    for (int a = 0; a < na; ++a)
    {
        int i = 0;
        int j = 0;
        int k = 0;
        int t = 0;
        in >> i >> j >> k >> t;
        f.add_angle(i, j, k, t);
    }
    for (int d = 0; d < nd; ++d)
    {
        int i = 0;
        int j = 0;
        int k = 0;
        int l = 0;
        int t = 0;
        in >> i >> j >> k >> l >> t;
        f.add_dihedral(i, j, k, l, t);
    }
    // 1-2/1-3/1-4 lists of the Amber special weights (the CPU pair reads
    // them from the Frame).
    f.build_special_list();
    // eV / Å / e / amu with times in fs: LAMMPS metal apart from its
    // picosecond clock, converted here at the boundary.
    for (int i = 0; i < nv; ++i)
    { // initial velocities [Å/fs]
        double vx = 0;
        double vy = 0;
        double vz = 0;
        in >> vx >> vy >> vz;
        f.span(kAtom_vx)[i] = vx * kFsPerPs;
        f.span(kAtom_vy)[i] = vy * kFsPerPs;
        f.span(kAtom_vz)[i] = vz * kFsPerPs;
    }
    return sys;
}

bool has(std::string_view term, std::string_view part) { return term == "all" || term == part; }

/// Forces in tag order (tags 0..N-1; drivers may sort rows).
std::vector<double> forces_by_tag(const cpu::Frame& f)
{
    const int n = f.nlocal();
    std::vector<double> out(3 * static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
    {
        const auto t = static_cast<std::size_t>(f.span(kAtom_tag)[i]);
        out[3 * t] = f.span(kAtom_fx)[i];
        out[3 * t + 1] = f.span(kAtom_fy)[i];
        out[3 * t + 2] = f.span(kAtom_fz)[i];
    }
    return out;
}

/// Worst component of @p got against @p want as one check.
template <class Check>
void check_forces(const std::vector<double>& got, const std::vector<double>& want, double atol, Check check)
{
    std::size_t worst = 0;
    for (std::size_t k = 0; k < got.size(); ++k)
    {
        if (!(std::abs(got[k] - want[k]) <= std::abs(got[worst] - want[worst])))
            worst = k;
    }
    check(got.empty() ? 0.0 : got[worst], want.empty() ? 0.0 : want[worst], atol);
}

double largest(const std::vector<double>& v)
{
    double m = 0;
    for (const double x : v)
        m = std::max(m, std::abs(x));
    return m;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one case reads best from setup to result.
ATV_PERF_CASE(s, {"md.gaff-pme",
                  Backend::cuda,
                  Scope::steady_loop,
                  "GAFF + PME velocity-Verlet NVE steps (compare/gaff-peo-openmm)",
                  {"all", "nonbonded", "bond", "angle", "dihedral"},
                  0.03,
                  2e-5})
{
    const std::string input = s.param("input", source_path(kDefaultInput));
    const bool default_input = input == source_path(kDefaultInput);
    const BigInt steps = s.steps(100);
    const int drift_every = static_cast<int>(s.param_number("drift_every", 0));
    const auto drift_steps = static_cast<BigInt>(s.param_number("drift_steps", static_cast<double>(steps)));
    if (drift_every < 0 || drift_steps < 1)
        throw UsageError("--param drift_every >= 0 and drift_steps >= 1");
    const bool twin = s.param_number("twin", 1) != 0;
    const std::string term{s.variant()};
    System sys = read_system(input);
    cpu::Frame& f = sys.frame;
    const int n = f.nlocal();
    const cpu::Frame initial = f;

    auto bind = [&](auto& sim, auto phase) {
        if (has(term, "nonbonded"))
        {
            sim.set_neighbor(cuda::NeighborList{sys.cutoff, 0.08 * sys.cutoff});
            auto shifted = cuda::PairLJCutCoulLong{sys.lj, sys.alpha, sys.cutoff};
            shifted.set_special_bonds_amber();
            shifted.set_energy_shift(false);
            sim.set_evaluator(std::move(shifted));
            sim.on(phase).add(cuda::KSpacePME{sys.alpha, sys.spacing, sys.order}, 100);
        }
        if (has(term, "bond"))
            sim.set_evaluator(cuda::BondHarmonic{sys.bk, sys.br});
        if (has(term, "angle"))
            sim.set_evaluator(cuda::AngleHarmonic{sys.ak, sys.at});
        if (has(term, "dihedral"))
            sim.set_evaluator(cuda::DihedralMultiHarmonic{sys.dc});
    };

    // Initial energy and forces: CUDA, its CPU twin, the OpenMM pin.
    cpu::Frame gpu0 = initial;
    {
        cuda::Evaluate eval;
        eval.set_units("metal");
        bind(eval, evaluate::Phase::evaluate);
        eval.build();
        eval.run(gpu0);
    }
    s.artifact("forces", [&](std::ostream& out) {
        out << std::setprecision(17) << gpu0.meta.get(kEnergy) << '\n';
        for (int i = 0; i < n; ++i)
            out << gpu0.span(kAtom_fx)[i] << ' ' << gpu0.span(kAtom_fy)[i] << ' ' << gpu0.span(kAtom_fz)[i] << '\n';
    });
    cpu::Frame cpu0 = initial;
    if (twin)
    {
        cpu::Evaluate eval;
        eval.set_units("metal");
        if (has(term, "nonbonded"))
        {
            eval.set_neighbor(cpu::md::NeighborList<>{sys.cutoff, 0.08 * sys.cutoff, 1, 0, true});
            auto shifted2 = cpu::PairLJCutCoulLong{sys.lj, sys.alpha, sys.cutoff};
            shifted2.set_special_bonds_amber();
            shifted2.set_energy_shift(false);
            eval.set_evaluator(std::move(shifted2));
            eval.set_evaluator(cpu::KSpacePME{sys.alpha, sys.spacing, sys.order});
        }
        if (has(term, "bond"))
            eval.set_evaluator(cpu::BondHarmonic{sys.bk, sys.br});
        if (has(term, "angle"))
            eval.set_evaluator(cpu::AngleHarmonic{sys.ak, sys.at});
        if (has(term, "dihedral"))
        {
            std::vector<std::vector<double>> dc;
            dc.reserve(sys.dc.size());
            for (const auto& c : sys.dc)
                dc.emplace_back(c.begin(), c.end());
            eval.set_evaluator(cpu::DihedralMultiHarmonic{dc});
        }
        eval.build();
        eval.run(cpu0);
    }
    const auto f_gpu = forces_by_tag(gpu0);
    if (twin)
    {
        const auto f_cpu = forces_by_tag(cpu0);
        s.check_cpu_twin("initial_energy", gpu0.meta.get(kEnergy), cpu0.meta.get(kEnergy), 1e-12 * n,
                         twin::energy_rtol(), "eV", twin::kWhy);
        check_forces(f_gpu, f_cpu, twin::force_rtol() * std::max(largest(f_cpu), 1.0),
                     [&](double got, double want, double atol) {
                         s.check_cpu_twin("initial_force", got, want, atol, 0.0, "eV/A", twin::kWhy);
                     });
    }
    if (default_input && term == "all")
    {
        std::ifstream pin(source_path("benchmarks/perf/md/gaff_fragment.reference.txt"));
        pin.exceptions(std::ios::failbit | std::ios::badbit);
        double e_pin = 0.0;
        pin >> e_pin;
        std::vector<double> f_pin(3 * static_cast<std::size_t>(n));
        for (double& v : f_pin)
            pin >> v;
        // The regression's tolerance: OpenMM CUDA double against the
        // same model; float forces carry 1e-7 relative rounding.
        const double tol = std::is_same_v<cuda::force_t, float> ? 5e-4 : 5e-5;
        constexpr const char* src = "OpenMM CUDA double, the fragment's GAFF model";
        s.check_oracle("openmm_energy", gpu0.meta.get(kEnergy), e_pin, tol, 0.0, "eV", src);
        check_forces(f_gpu, f_pin, tol, [&](double got, double want, double a) {
            s.check_oracle("openmm_force", got, want, a, 0.0, "eV/A", src);
        });
    }

    // MD keeps the nonbonded pieces by reference so their rebuild and tile
    // statistics can be reported; declared first, they outlive the driver.
    cuda::NeighborList md_neighbor{sys.cutoff, 0.08 * sys.cutoff};
    auto md_pair = cuda::PairLJCutCoulLong{sys.lj, sys.alpha, sys.cutoff};
    md_pair.set_special_bonds_amber();
    md_pair.set_energy_shift(false);
    cuda::md::MD md;
    md.set_units("metal");
    if (has(term, "nonbonded"))
    {
        md.set_neighbor_ref(md_neighbor);
        md.set_evaluator_ref(md_pair);
        md.on(ATV::md::Phase::force).add(cuda::KSpacePME{sys.alpha, sys.spacing, sys.order}, 100);
    }
    if (has(term, "bond"))
        md.set_evaluator(cuda::BondHarmonic{sys.bk, sys.br});
    if (has(term, "angle"))
        md.set_evaluator(cuda::AngleHarmonic{sys.ak, sys.at});
    if (has(term, "dihedral"))
        md.set_evaluator(cuda::DihedralMultiHarmonic{sys.dc});
    md.set_integrator(cuda::md::VelocityVerlet{sys.dt_fs / kFsPerPs});
    md.build();
    s.instrument(md);

    const double ke_scale = units::from_style("metal").kinetic_energy.scale();
    auto kinetic = [&](const cpu::Frame& x) {
        double ke = 0;
        for (int i = 0; i < x.nlocal(); ++i)
        {
            ke += 0.5 * ke_scale * x.span(kAtom_mass)[i] *
                  (x.span(kAtom_vx)[i] * x.span(kAtom_vx)[i] + x.span(kAtom_vy)[i] * x.span(kAtom_vy)[i] +
                   x.span(kAtom_vz)[i] * x.span(kAtom_vz)[i]);
        }
        return ke;
    };
    if (drift_every > 0)
    {
        // NVE energy series from t = 0: "step potential kinetic" [eV]. run(0)
        // prepares forces and energy only; KE at t = 0 is evaluated here from
        // the input velocities (later records come from MD).
        cpu::Frame d = initial;
        md.run(d, 0);
        const double ke0 = kinetic(d);
        std::vector<std::array<double, 3>> series;
        for (BigInt done = 0;; done += drift_every)
        {
            series.push_back({static_cast<double>(done), d.meta.get(kEnergy), done == 0 ? ke0 : d.meta.get(kKinetic)});
            if (done >= drift_steps)
                break;
            md.run(d, drift_every);
        }
        s.artifact("drift", [&](std::ostream& out) {
            out << std::setprecision(17);
            for (const auto& r : series)
                out << static_cast<BigInt>(r[0]) << ' ' << r[1] << ' ' << r[2] << '\n';
        });
    }

    md.run(f, 0);
    const double e_start = f.meta.get(kEnergy) + kinetic(f);
    s.warmup([&] { md.run(f, steps); });
    s.measure(static_cast<double>(steps), "step", [&] { md.run(f, steps); });
    s.attach(md);
    const double e_end = f.meta.get(kEnergy) + f.meta.get(kKinetic);
    for (int i = 0; i < n; ++i)
    {
        if (!std::isfinite(f.span(kAtom_x)[i]) || !std::isfinite(f.span(kAtom_y)[i]) ||
            !std::isfinite(f.span(kAtom_z)[i]))
            throw std::runtime_error("md.gaff-pme: non-finite final position");
    }
    s.artifact("final", [&](std::ostream& out) {
        out << std::setprecision(17);
        for (int i = 0; i < n; ++i)
            out << f.span(kAtom_x)[i] << ' ' << f.span(kAtom_y)[i] << ' ' << f.span(kAtom_z)[i] << '\n';
    });
    s.metric("atoms", n, "count");
    s.metric("final_energy", f.meta.get(kEnergy), "eV");
    s.metric("real_bytes", sizeof(cuda::pos_t), "bytes");
    s.metric("work_bytes", sizeof(cuda::force_t), "bytes");
    s.metric("accum_bytes", sizeof(cuda::acc_t), "bytes");
    s.metric("mixed_bytes", sizeof(cuda::mixed_t), "bytes");
    if (has(term, "nonbonded"))
    {
        s.metric("rebuilds", md_neighbor.rebuild_count(), "count");
        s.metric("candidate_tiles", md_neighbor.candidate_tiles(), "count");
        s.metric("valid_tiles", md_pair.valid_tiles(), "count");
        s.metric("packed_tiles", md_pair.packed_tiles(), "count");
    }
    s.check_invariant("nve_energy_change_per_atom", (e_end - e_start) / n, 1e-3, "eV",
                      "velocity Verlet at the input dt (0.25 fs default) conserves "
                      "E_pot + E_kin to an O(dt^2) bounded error far below 1 meV/atom over "
                      "these runs; a force that is not the energy's gradient, or a PME "
                      "grid inconsistency, drifts past it");
}

} // namespace
