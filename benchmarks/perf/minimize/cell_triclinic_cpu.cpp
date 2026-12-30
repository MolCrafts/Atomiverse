#include "../core/perf.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case minimize.cell-triclinic-cpu --threads 1 --size 37 --steps 100
// Public Python Minimize.run(frame, 100) on fresh 50,653-site Frames (303,918 springs),
// one busy thread, AMD EPYC 9655, load 165–166. Best of five after warm-up 0.727016 s.
// Closed-form Hooke energy and virial at the final cell have no timed optimizer.
ATV_PERF_CASE(s, {"minimize.cell-triclinic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Selected normal and shear pressures on a periodic spring lattice",
                  {"springs"},
                  0.03,
                  1e-5})
{
    const int side = s.size(37);
    if (side < 4 || side > 512)
        throw UsageError("Spring lattice side must be in [4,512]");
    const int n = side * side * side;
    const BigInt budget = s.steps(100);
    Mat3 basis = Mat3::identity();
    basis(0, 1) = 0.08;
    basis(0, 2) = -0.04;
    basis(1, 2) = 0.06;
    cpu::Frame lattice(n);
    lattice.box.set_cell(basis * side);
    for (int i = 0; i < n; ++i)
    {
        const int layer = i / (side * side);
        const auto r = basis * Vec3(layer, (i / side) % side, i % side);
        lattice.span(kAtom_tag)[i] = i + 1;
        lattice.span(kAtom_mass)[i] = 1;
        lattice.span(kAtom_type)[i] = 0;
        lattice.span(kAtom_x)[i] = r.x();
        lattice.span(kAtom_y)[i] = r.y();
        lattice.span(kAtom_z)[i] = r.z();
    }
    lattice.clear_tag_index();
    lattice.rebuild_tag_index(0, n);
    lattice.grow_bond_per_atom(6);
    constexpr int offsets[6][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {1, 0, 1}, {0, 1, 1}};
    for (int i = 0; i < n; ++i)
    {
        for (const auto& d : offsets)
        {
            const int x = (i / (side * side) + d[0]) % side;
            const int y = (i / side + d[1]) % side;
            const int z = (i + d[2]) % side;
            lattice.add_bond(i + 1, (x * side + y) * side + z + 1, d[0] + d[1] + d[2] - 1);
        }
    }

    cpu::minimizer::Minimize opt;
    opt.set_units("lj");
    if (s.threads() > 0)
        opt.set_threads(s.threads());
    const cpu::StressTarget target(cpu::StressTarget::Components{0.01, -0.02, 0.015, 0.006, -0.004, 0.003});
    opt.set_optimizer(cpu::minimizer::TriclinicCellRelax{target, 0.02, 0.02, 1});
    opt.add_criterion(cpu::StressConverged{std::nullopt, 1e-12});
    opt.set_evaluator(cpu::BondHarmonic{{1., 1.}, {1., std::numbers::sqrt2}});
    opt.build();
    s.warmup([&] {
        auto frame = lattice;
        opt.run(frame, budget);
    });
    std::vector<cpu::Frame> frames(s.repeats(), lattice);
    std::size_t next = 0;
    BigInt done = 0;
    s.measure(1, "run", [&] { done = opt.run(frames[next++], budget); });
    s.metric("atoms", n, "count");
    s.metric("completed", done, "count");
    s.check_invariant("missing_steps", budget - done, 0, "count", "the imposed stresses require the full budget");
    // Affine motion leaves one distinct vector per bond orientation. Opposite
    // springs cancel at every site and each orientation contributes N times.
    const auto& frame = frames.back();
    double max_force = 0;
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
    {
        const auto forces = frame.span(key);
        for (int i = 0; i < n; ++i)
            max_force = std::max(max_force, std::abs(forces[i]));
    }
    s.check_invariant("peak_force", max_force, 1e-12, "lj", "opposite springs cancel at each lattice site");
    double energy = 0;
    MetaF64x6 virial{};
    for (const auto& d : offsets)
    {
        const Vec3 u(d[0], d[1], d[2]);
        const auto r = frame.box.cell() * u / side;
        const double delta = r.norm() - u.norm();
        energy += n * delta * delta;
        const double w = -2 * n * delta / r.norm();
        const MetaF64x6 products{r.x() * r.x(), r.y() * r.y(), r.z() * r.z(),
                                 r.x() * r.y(), r.x() * r.z(), r.y() * r.z()};
        for (std::size_t k = 0; k < 6; ++k)
            virial[k] += w * products[k];
    }
    s.check_oracle("energy", frame.meta.get(kEnergy), energy, 1e-12, 1e-8, "lj", "six Hooke springs per lattice site");
    for (std::size_t k = 0; k < 6; ++k)
    {
        s.check_oracle("virial_" + std::to_string(k), frame.meta.get(kStress)[k], virial[k], 1e-12, 1e-8, "lj",
                       "affine derivative of the six spring energies");
    }
}
} // namespace
