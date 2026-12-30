#pragma once

#include <vector>

namespace atv_perf::component
{
/// Even samples of a function, for the tabulated terms.
struct Samples
{
    std::vector<double> x, energy, force;

    template <class Energy, class Force>
    Samples(double from, double to, int count, Energy energy_of, Force force_of)
    {
        for (int i = 0; i < count; ++i)
        {
            x.push_back(from + (to - from) * i / (count - 1));
            energy.push_back(energy_of(x.back()));
            force.push_back(force_of(x.back()));
        }
    }
};
} // namespace atv_perf::component
