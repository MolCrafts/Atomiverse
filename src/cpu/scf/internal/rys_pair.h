#pragma once

#include "atomiverse/cpu/scf/internal/shell_pair.h"
#include <vector>

namespace ATV::cpu::scf::internal
{

// Gaussian products in canonical angular order. The original shells retain
// the caller's AO order for the output permutation.
struct RysPair
{
    struct Primitive
    {
        double exponent, center[3], coefficient, alpha[2];
    };
    const native::ShellBlock &a, &b;
    std::vector<Primitive> products;

    RysPair(const native::ShellBlock& first, const native::ShellBlock& second, double schwarz);
    void accumulate(const RysPair& ket, double* out, double omega) const;
};

// Both cached and streamed Coulomb builds index this workspace in the
// current shell-pair order. Attenuated integrals use the erf evaluator.
struct RysProducts
{
    std::vector<RysPair> pairs;
    static void reserve_scratch(const ShellBlockPairList& shells);

    RysProducts(const ShellBlockPairList& shells, double omega)
    {
        // Preserve every primitive in the attenuated evaluator.
        pairs.reserve(shells.pairs.size());
        for (const auto& pair : shells.pairs)
            pairs.emplace_back(shells.blocks[pair.si], shells.blocks[pair.sj], omega > 0. ? 0. : pair.schwarz);
    }
};

} // namespace ATV::cpu::scf::internal
