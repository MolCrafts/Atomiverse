#include "../core/perf.h"
#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/path/neb.h"
#include "atomiverse/cpu/path/path_driver.h"
#include "atomiverse/cpu/path/string_method.h"
#include "atomiverse/cpu/potentials/class2/bond_class2.h"

#include <bit>
#include <cmath>
#include <cstdint>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case 'path.fixed-*-cpu' --threads 1 --warmup 1 --repeats 5
// Each group has one mobile atom, displaced 0.02 Å off the bond axis,
// and three anchors. With no transverse offset E = (x²-3/4)²-9/16.
// The algebraic stationary points have no iterative reference timing.
const std::vector<BondClass2Coeff> terms{{1, 4, -2, 0, 1}, {2, 2, .25, 0, 0}};

class FixedImages
{
  public:
    static constexpr int groups = 256;
    static constexpr int images = 17;
    static constexpr BigInt budget = 12;

    [[nodiscard]] const cpu::Frame& initial() const { return start; }
    [[nodiscard]] const cpu::Frame& product() const { return end; }

    FixedImages()
    {
        start.box = cpu::Box::cubic(64.);
        start.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0, kColNone, kDynamicFieldId});
        const double x[] = {8 - std::sqrt(.75), 4, 6, 10};
        for (int i = 0; i < start.nlocal(); ++i)
        {
            const int g = i / 4;
            const int layer = g / 16;
            start.span(kAtom_x)[i] = x[i % 4];
            start.span(kAtom_y)[i] = 1 + 3 * (g % 16) + (i % 4 == 0 ? .02 : 0.);
            start.span(kAtom_z)[i] = 1 + 3 * layer;
            start.span(kAtom_tag)[i] = i + 1;
            start.span(kAtom_mass)[i] = 1;
            start.span(kAtom_type)[i] = 1;
            start.span(minimizer::kAtomFixed)[i] = static_cast<int>(i % 4 != 0);
        }
        start.clear_tag_index();
        start.rebuild_tag_index(0, start.nlocal());
        for (int i = 1; i <= start.nlocal(); i += 4)
        {
            for (int j = 1; j <= 3; ++j)
                start.add_bond(i, i + j, j == 1 ? 1 : 2);
        }
        end = start;
        for (int i = 0; i < end.nlocal(); i += 4)
            end.span(kAtom_x)[i] = 8 + std::sqrt(.75);
    }

    void check(Session& s, const cpu::Frame& peak, BigInt updates, BigInt evaluations) const
    {
        int moved = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
        {
            const auto initial = start.span(key);
            const auto final = peak.span(key);
            for (int i = 0; i < start.nlocal(); ++i)
            {
                if (i % 4 != 0 && std::bit_cast<std::uint64_t>(initial[i]) != std::bit_cast<std::uint64_t>(final[i]))
                    ++moved;
            }
        }
        s.metric("atoms", start.nlocal(), "count");
        s.metric("bonds", groups * 3, "count");
        s.metric("images", images, "count");
        s.metric("updates", updates, "count");
        s.metric("evaluations", evaluations, "count");
        s.check_invariant("locks", moved, 0, "count", "All three anchors per group retain their exact positions");
        s.check_invariant("budget", updates - budget, 0, "count", "Fixed update budget");
        // The two quadratic stretches are O(y²/4), the quartic stretch O(y²/8).
        s.check_invariant("peak", peak.meta.get(kEnergy) / groups, 1e-6, "eV", "Near the zero-energy saddle at x=0");
    }

  private:
    cpu::Frame start{4 * groups};
    cpu::Frame end;
};

ATV_PERF_CASE(s, {"path.fixed-string-cpu", Backend::cpu, Scope::warm_e2e, "String on fixed atoms", {"class2"}})
{
    FixedImages f;
    cpu::path::StringMethod string(FixedImages::images, .01, FixedImages::budget, 0.);
    string.set_units("metal");
    string.set_evaluator(cpu::BondClass2(terms));
    BigInt updates = 0;
    auto run = [&] { updates = string.run(f.initial(), f.product()); };
    s.warmup(run);
    s.measure(FixedImages::budget, "update", run);
    cpu::Frame peak;
    string.image(FixedImages::images / 2, peak);
    f.check(s, peak, updates, (updates + 1) * FixedImages::images);
}
// atv_perf run --case path.fixed-neb-cpu --threads 1 --warmup 2 --repeats 1
// AMD EPYC 9655, best of three alternating runs, 17 images of 256 mobile
// and 768 fixed sites, 12 updates. Reading the row count once per image
// reduced the time from 6.779 ms to 5.283 ms. The reference is analytic.
ATV_PERF_CASE(s, {"path.fixed-neb-cpu", Backend::cpu, Scope::warm_e2e, "Climbing band on fixed atoms", {"class2"}})
{
    FixedImages f;
    cpu::LinearInterpolation expansion(f.product(), FixedImages::images);
    cpu::PathDriver driver;
    driver.set_units("metal");
    driver.set_threads(s.threads());
    driver.on(path::Phase::force).add(cpu::ZeroStress{}, -998).add(cpu::BondClass2(terms));
    driver.on(path::Phase::couple).add(cpu::path::NebCoupling(2, true, 5));
    cpu::path::BandLBFGS optimizer(8, .05, 1e-14);
    driver.on(path::Phase::search_direction).add_ref(optimizer);
    driver.on(path::Phase::convergence_check).add_ref(optimizer);
    s.instrument(driver);
    driver.build();
    cpu::Frame peak;
    BigInt updates = 0;
    auto run = [&] {
        peak = f.initial();
        updates = driver.run(peak, expansion, FixedImages::budget);
    };
    s.warmup(run);
    s.measure(FixedImages::budget, "update", run);
    s.attach(driver);
    f.check(s, peak, updates, updates * FixedImages::images);
}
} // namespace
