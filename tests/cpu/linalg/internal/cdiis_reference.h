// CDIIS sequences (Fock, density, error, mixed Fock, Gram matrix), PySCF 2.15.1.
#pragma once
#include "../../../support/reference.h"
#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "atomiverse/cpu/scf/internal/level_shift.h"
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaussian_cdiis_fixture
{
using ATV::cpu::linalg::RealMatrix;
using ATV::cpu::linalg::RealVector;
using ATV::cpu::linalg::internal::DIISMixer;
struct Step
{
    unsigned event{}, head{}, count{}, projected{};
    std::vector<unsigned> slots;
    std::vector<RealMatrix> p, f, errors, mixed, shifted, working;
    RealMatrix gram, coefficients, eigenvalues;
    void read(atv_test::Reference& in)
    {
        in(event, p, f, errors, mixed, shifted, working, gram, coefficients, eigenvalues, head, count, projected,
           slots);
    }
};
struct Record
{
    std::string name, group;
    unsigned depth{}, rollback{}, start{}, channels{};
    double damp{}, shift{};
    RealMatrix s, x;
    std::vector<Step> steps;
    void read(atv_test::Reference& in) { in(name, group, depth, rollback, start, channels, damp, shift, s, x, steps); }
};
inline std::vector<Record> load() { return atv_test::Reference::load<std::vector<Record>>("cdiis"); }
inline double difference(const RealMatrix& a, const RealMatrix& b)
{
    if (a.shape() != b.shape())
        throw std::runtime_error("CDIIS comparison shape");
    double e = 0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        if (!std::isfinite(a.data()[i]))
            throw std::runtime_error("CDIIS nonfinite output");
        e = std::max(e, std::abs(a.data()[i] - b.data()[i]));
    }
    return e;
}
struct Errors
{
    double physical = 0, fock = 0, gram = 0, coefficients = 0, spectrum = 0;
};
// NOLINTNEXTLINE(readability-function-cognitive-complexity): a reference written as one plain sequence of steps
inline Errors run(const Record& r)
{
    DIISMixer d(static_cast<int>(r.depth), static_cast<int>(r.rollback), r.damp);
    Errors maximum;
    d.prepare(r.s.shape(0), r.x.size() ? r.x.shape(1) : r.s.shape(0));
    RealMatrix shift_product;
    if (std::abs(r.shift) * (r.channels == 1 ? 1 : 2) > 1e-4)
        shift_product.resize(r.s.shape());
    for (unsigned i = 0; i < r.steps.size(); ++i)
    {
        const auto& s = r.steps[i];
        if (s.event == 1)
            d.reset();
        std::vector<RealMatrix> errors;
        std::vector<RealMatrix> mixed = s.f;
        for (unsigned k = 0; k < r.channels; ++k)
        {
            errors.emplace_back();
            d.error_into(s.f[k], s.p[k], r.s, r.x.size() ? &r.x : nullptr, errors.back());
            maximum.physical = std::max(maximum.physical, difference(errors.back(), s.errors[k]));
        }
        if (i >= r.start && s.event != 2)
        {
            const RealMatrix* prev = i ? r.steps[i - 1].f.data() : nullptr;
            if (r.channels == 1)
            {
                mixed[0] = d.step(s.f[0], errors[0], prev);
            }
            else
            {
                auto pair = d.step(s.f[0], errors[0], s.f[1], errors[1], prev, i ? &r.steps[i - 1].f[1] : nullptr);
                mixed[0] = std::move(pair.first);
                mixed[1] = std::move(pair.second);
            }
        }
        for (unsigned k = 0; k < r.channels; ++k)
        {
            maximum.fock = std::max(maximum.fock, difference(mixed[k], s.mixed[k]));
            RealMatrix shifted = mixed[k];
            if (s.event != 2 && std::abs(r.shift) * (r.channels == 1 ? 1 : 2) > 1e-4)
            {
                RealMatrix density = s.p[k];
                if (r.channels == 1)
                    density *= .5;
                shifted = ATV::cpu::scf::internal::apply_level_shift(mixed[k], r.s, density, r.shift, r.channels == 2,
                                                                     &shift_product);
            }
            maximum.fock = std::max(maximum.fock, difference(shifted, s.shifted[k]));
            RealMatrix working = shifted;
            if (r.x.size())
            {
                working = d.working_fock(shifted, r.x);
            }
            maximum.fock = std::max(maximum.fock, difference(working, s.working[k]));
        }
        if (static_cast<unsigned>(d.head()) != s.head || static_cast<unsigned>(d.size()) != s.count ||
            d.projected() != static_cast<bool>(s.projected))
        {
            throw std::runtime_error("CDIIS source head/count/branch mismatch: " + r.name + " step " +
                                     std::to_string(i));
        }
        if (std::vector<unsigned>(d.slots().begin(), d.slots().end()) != s.slots)
            throw std::runtime_error("CDIIS physical-slot bookkeeping mismatch: " + r.name);
        if (s.count)
        {
            maximum.gram = std::max(maximum.gram, difference(d.gram(), s.gram));
            for (unsigned k = 0; k < s.count; ++k)
            {
                maximum.coefficients =
                    std::max(maximum.coefficients, std::abs(d.coefficients()(k) - s.coefficients(k, 0)));
            }
            for (unsigned k = 0; k <= s.count; ++k)
                maximum.spectrum = std::max(maximum.spectrum, std::abs(d.eigenvalues()(k) - s.eigenvalues(k, 0)));
            double reference_sum = 0;
            double sum = 0;
            for (unsigned k = 0; k < s.count; ++k)
            {
                reference_sum += s.coefficients(k, 0);
                sum += d.coefficients()(k);
            }
            if (std::abs(reference_sum - 1) < 1e-12 && std::abs(sum - 1) > 1e-12)
                throw std::runtime_error("CDIIS coefficient unit-sum gate: " + r.name);
        }
    }
    if (maximum.physical > 1e-8 || maximum.fock > 1e-8 ||
        (r.group != "singular" && (maximum.gram > 1e-10 || maximum.coefficients > 1e-10)))
    {
        throw std::runtime_error("CDIIS pin gate: " + r.name + " physical=" + std::to_string(maximum.physical) +
                                 " fock=" + std::to_string(maximum.fock) +
                                 " coefficients=" + std::to_string(maximum.coefficients));
    }
    d.reset();
    if (d.size() || d.head() || !d.slots().empty() || d.gram().size() || d.coefficients().size())
        throw std::runtime_error("CDIIS reset did not release history");
    return maximum;
}
} // namespace gaussian_cdiis_fixture
