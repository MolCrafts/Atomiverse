// Core-Hamiltonian derivative blocks and responses, PySCF 2.15.1 / libcint 6.2.0,
// Hartree and Bohr.
#pragma once
#include "../../../support/reference.h"
#include "atomiverse/cpu/scf/internal/core_derivatives.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
namespace core_derivatives_fixture
{
using Engine = ATV::cpu::scf::internal::CoreDerivatives;
using ATV::cpu::scf::native::Atom;
struct Shell
{
    int l{}, atom{};
    std::array<double, 3> xyz{};
    std::vector<double> alpha, coeff;
    void read(atv_test::Reference& in) { in(l, atom, xyz, alpha, coeff); }
};
struct Nucleus : Atom
{
    void read(atv_test::Reference& in) { in(Z, pos); }
};
struct Record
{
    std::string name;
    bool spherical{};
    int nao{};
    std::vector<Shell> shell_data;
    std::vector<Nucleus> centers;
    std::vector<double> density, outputs, response;
    std::vector<Atom> nuclei; // the centers as the engine takes them
    void read(atv_test::Reference& in)
    {
        in(name, spherical, nao, shell_data, centers, density, outputs, response);
        nuclei.assign(centers.begin(), centers.end());
    }
    [[nodiscard]] std::vector<ATV::cpu::scf::native::ShellBlock> shells() const
    {
        std::vector<ATV::cpu::scf::native::ShellBlock> result;
        int ao = 0;
        for (const auto& s : shell_data)
        {
            const int nc = (s.l + 1) * (s.l + 2) / 2;
            result.push_back({static_cast<int>(s.alpha.size()),
                              s.alpha.data(),
                              s.coeff.data(),
                              {s.xyz[0], s.xyz[1], s.xyz[2]},
                              s.l,
                              nc,
                              ao});
            ao += nc;
        }
        return result;
    }
};
inline std::vector<Record> load() { return atv_test::Reference::load<std::vector<Record>>("core_derivatives"); }
inline std::vector<double> flatten(const Engine::Response& r)
{
    std::vector<double> v{r.kinetic_energy, r.attraction_energy, r.nuclear_energy};
    for (const auto* x : {&r.kinetic_basis, &r.attraction_basis, &r.attraction_operator, &r.nuclear, &r.combined})
        v.insert(v.end(), x->begin(), x->end());
    return v;
}
struct Errors
{
    double value = 0, derivative = 0, energy = 0, response = 0, translation = 0, cpu = 0, cpu_energy = 0;
    // NOLINTNEXTLINE(readability-function-cognitive-complexity): one comparison loop per property
    void check(const Record& r, const std::vector<Engine::Pair>& pairs, const std::vector<double>& blocks,
               const std::vector<double>& result, const std::vector<double>* cpu_blocks = nullptr,
               const std::vector<double>* cpu_result = nullptr)
    {
        if (blocks.size() != r.outputs.size() || result.size() != r.response.size() ||
            (cpu_blocks && cpu_blocks->size() != blocks.size()) || (cpu_result && cpu_result->size() != result.size()))
            throw std::runtime_error("core dimensions");
        auto difference = [](double a, double b) {
            double e = std::abs(a - b);
            if (!std::isfinite(e))
                throw std::runtime_error("nonfinite core output");
            return e;
        };
        for (const auto& q : pairs)
        {
            const int n = q.rows * q.cols;
            for (int c = 0; c < 14 + 3 * static_cast<int>(r.nuclei.size()); ++c)
            {
                for (int k = 0; k < n; ++k)
                {
                    auto at = q.offset + static_cast<std::size_t>(c) * n + k;
                    double e = difference(blocks[at], r.outputs[at]);
                    auto& maximum = c < 2 ? value : derivative;
                    maximum = std::max(maximum, e);
                    if (cpu_blocks)
                    {
                        const double err = difference(blocks[at], (*cpu_blocks)[at]);
                        cpu = std::max(cpu, err);
                        if (err > (c < 2 ? 1e-8 : 3e-6))
                            throw std::runtime_error("core CPU block tolerance " + r.name);
                    }
                }
            }
            for (int x = 0; x < 3; ++x)
            {
                for (int k = 0; k < n; ++k)
                {
                    auto at = [&](int c) { return blocks[q.offset + static_cast<std::size_t>(c) * n + k]; };
                    translation = std::max(translation, std::abs(at(2 + x) + at(5 + x)));
                    double sum = at(8 + x) + at(11 + x);
                    for (std::size_t c = 0; c < r.nuclei.size(); ++c)
                        sum += at(static_cast<int>(14 + 3 * c + x));
                    translation = std::max(translation, std::abs(sum));
                }
            }
        }
        for (std::size_t k = 0; k < result.size(); ++k)
        {
            const double err = difference(result[k], r.response[k]);
            auto& maximum = k < 3 ? energy : response;
            maximum = std::max(maximum, err);
            if (cpu_result)
            {
                const double error = difference(result[k], (*cpu_result)[k]);
                cpu = std::max(cpu, error);
                if (k < 3)
                    cpu_energy = std::max(cpu_energy, error);
            }
        }
        std::size_t base = result.size() - 3 * (r.shell_data.size() + r.nuclei.size());
        for (int x = 0; x < 3; ++x)
        {
            double sum = 0;
            for (std::size_t k = base + x; k < result.size(); k += 3)
                sum += result[k];
            translation = std::max(translation, std::abs(sum));
        }
        if (value > 1e-8 || derivative > 3e-6 || energy > 1e-8 || response > 3e-6 || cpu > 3e-6 || cpu_energy > 1e-8 ||
            translation > 1e-10)
        {
            throw std::runtime_error("core tolerance " + r.name + " value=" + std::to_string(value) + " derivative=" +
                                     std::to_string(derivative) + " response=" + std::to_string(response) +
                                     " translation=" + std::to_string(translation));
        }
    }
};
} // namespace core_derivatives_fixture
