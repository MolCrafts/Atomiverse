#pragma once
#include <vector>

namespace ATV::cpu::scf::internal
{
// Compact, geometry-independent molecular data for device staging.
struct D4Basis
{
    struct Element
    {
        double cov, en, rad, eta, chi, kcn, r4r2, zeff, gamma;
        int offset, count;
    };
    struct Reference
    {
        double cn, charge, neutral;
        int multiplicity;
    };
    std::vector<Element> elements;
    std::vector<int> species;
    std::vector<Reference> states;
    std::vector<double> coefficients;
    D4Basis(const std::vector<int>& numbers, double ga, double gc);
};
} // namespace ATV::cpu::scf::internal
