#include "atomiverse/cpu/potentials/dihedral_helix.h"

#include <numbers>
#include <stdexcept>

namespace ATV::cpu
{
namespace
{
std::vector<std::vector<TorsionTerm>> helix_terms(const std::vector<double>& A, const std::vector<double>& B,
                                                  const std::vector<double>& C)
{
    if (A.size() != B.size() || A.size() != C.size())
        throw std::invalid_argument("DihedralHelix: supply equally sized A, B and C");
    std::vector<std::vector<TorsionTerm>> terms(A.size());
    for (std::size_t t = 0; t < A.size(); ++t)
        terms[t] = {{A[t], 1, std::numbers::pi}, {B[t], 3, 0}, {C[t], 1, -std::numbers::pi / 4}};
    return terms;
}
} // namespace

DihedralHelix::DihedralHelix(const std::vector<double>& A, const std::vector<double>& B, const std::vector<double>& C)
    : set_(helix_terms(A, B, C), md::PeriodicTorsionSet::Topology::Dihedral, "DihedralHelix")
{
    set_.projection_ = md::PeriodicTorsionSet::Projection::Helix;
}

std::vector<double> DihedralHelix::amplitudes(int harmonic) const
{
    const auto& table = set_.table_;
    std::vector<double> values(table.n_types());
    for (int t = 0; t < table.n_types(); ++t)
        values[t] = table.K[table.offset[t] + harmonic];
    return values;
}
} // namespace ATV::cpu
