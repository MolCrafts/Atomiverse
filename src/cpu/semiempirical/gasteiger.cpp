#include "atomiverse/cpu/semiempirical/gasteiger.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include <algorithm>
#include <cmath>

namespace ATV::cpu::semiempirical
{
void GasteigerCharges::build(const BuildContext& ctx)
{
    auto& f = ctx.frame;
    if (!f.has_bonded() || !f.has("atoms", kAtom_type.key))
        throw std::invalid_argument("Gasteiger requires GAS type_id and explicit bonds");
    const auto types = f.span(kAtom_type);
    const auto count = f.span(kAtom_num_bond);
    const auto partners = f.span(kAtom_bond_atom);
    const auto& index = f.meta.get(kTagIndex);
    std::vector<int> first;
    std::vector<int> second;
    for (int i = 0; i < f.nlocal(); ++i)
    {
        for (int k = 0; k < count[i]; ++k)
        {
            first.push_back(i);
            second.push_back(index.at(partners(i, k)));
        }
    }
    graph_ = ATV::semiempirical::internal::GasGraph(std::vector<int>(types.data(), types.data() + f.nlocal()), first,
                                                    second);
    q_.resize(f.nlocal());
    chi_.resize(f.nlocal());
}

void GasteigerCharges::launch(const LaunchContext& ctx)
{
    using ATV::semiempirical::internal::gas;
    const auto& [types, offsets, neighbors] = graph_;
    const auto n = types.size();
    for (std::size_t i = 0; i < n; ++i)
        q_[i] = gas.rows[types[i]].seed;
    double damping = 0.5;
    for (int sweep = 0; sweep < 500; ++sweep, damping *= 0.5)
    {
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto& row = gas.rows[types[i]];
            const double q = q_[i];
            const double value = row.a + row.b * q + row.c * q * q;
            chi_[i] = value == 0.0 ? 1e-10 : value;
        }
        double squared = 0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const double previous = q_[i];
            for (auto k = offsets[i]; k < offsets[i + 1]; ++k)
            {
                const auto j = neighbors[k];
                const auto donor = chi_[i] <= chi_[j] ? i : j;
                q_[i] += (chi_[j] - chi_[i]) / gas.rows[types[donor]].divisor * damping;
            }
            squared += (q_[i] - previous) * (q_[i] - previous);
        }
        if (std::sqrt(squared / n) <= 1e-5)
            break;
    }
    std::ranges::transform(q_, ctx.frame.span(kAtom_charge).data(), ctx.runtime.units.charge_from_electron);
}
} // namespace ATV::cpu::semiempirical
