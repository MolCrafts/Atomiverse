#include "atomiverse/cpu/potentials/improper_umbrella.h"
#include "host.h"
#include <numbers>

namespace
{
using namespace atv_perf;
using namespace atv_perf::component;

// Use each elementary cube's x and y edges for the plane and its body
// diagonal for IL. The lattice distortion keeps both types far from the floors.
ATV_PERF_CASE(s, {"component.improper.umbrella-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Ordered umbrella impropers on a distorted lattice",
                  {"default"}})
{
    const auto cubes = [](int side) {
        auto frame = crystal(side);
        frame.rebuild_tag_index(0, frame.nlocal());
        for (int z = 0; z < side - 1; ++z)
        {
            for (int y = 0; y < side - 1; ++y)
            {
                for (int x = 0; x < side - 1; ++x)
                {
                    const int i = x + side * (y + side * z);
                    frame.add_improper(i, i + 1, i + side, i + 1 + side + side * side, (x + y + z) % 2);
                }
            }
        }
        return frame;
    };
    const auto umbrella = [] { return ATV::cpu::ImproperUmbrella{{1.5, 2.25}, {0., 37 * std::numbers::pi / 180}}; };
    measure<Cpu>(s, {cubes, 36, 100, kChains.dt}, umbrella, umbrella);
}
} // namespace
