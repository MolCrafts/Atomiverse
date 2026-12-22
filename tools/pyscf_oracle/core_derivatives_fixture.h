// Reader for offline PySCF 2.15.1/libcint 6.2.0 core pins; no oracle runtime.
#pragma once
#include "atomiverse/cpu/scf/internal/core_derivatives.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace core_derivatives_fixture {
using Engine = ATV::cpu::scf::internal::CoreDerivatives;
using Atom = ATV::cpu::scf::native::Atom;
struct Shell {
    int l, atom;
    std::array<double, 3> xyz;
    std::vector<double> alpha, coeff;
};
struct Record {
    std::string name;
    bool spherical;
    int nao;
    std::vector<Shell> shell_data;
    std::vector<Atom> nuclei;
    std::vector<double> density, outputs, response;
    std::vector<ATV::cpu::scf::native::ShellBlock> shells() const {
        std::vector<ATV::cpu::scf::native::ShellBlock> result;
        int ao = 0;
        for (const auto& s : shell_data) {
            const int nc = (s.l + 1) * (s.l + 2) / 2;
            result.push_back({int(s.alpha.size()),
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
inline std::filesystem::path path(bool spice = false) {
    return std::filesystem::path(__FILE__).parent_path() / "pins"
           / (spice ? "core_derivatives_spice.bin" : "core_derivatives.bin");
}
inline std::vector<Record> read(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("missing core pin: " + path.string());
    auto bytes = [&](void* p, std::size_t n) {
        in.read(static_cast<char*>(p), n);
        if (!in)
            throw std::runtime_error("truncated core pin");
    };
    auto uint = [&]() {
        std::uint32_t v;
        bytes(&v, 4);
        return v;
    };
    auto doubles = [&](std::size_t n) {
        if (n > 100000000)
            throw std::runtime_error("invalid core pin count");
        std::vector<double> v(n);
        bytes(v.data(), n * sizeof(double));
        return v;
    };
    char magic[8];
    bytes(magic, 8);
    if (std::memcmp(magic, "ATVCOR01", 8))
        throw std::runtime_error("core pin version");
    const auto count = uint();
    if (count > 1000)
        throw std::runtime_error("invalid core record count");
    std::vector<Record> result;
    for (unsigned r = 0; r < count; ++r) {
        Record v;
        const auto length = uint();
        if (length > 1024)
            throw std::runtime_error("invalid core pin name");
        v.name.resize(length);
        bytes(v.name.data(), length);
        const auto ns = uint(), nn = uint();
        v.nao = uint();
        v.spherical = uint();
        if (ns > 10000 || nn > 10000 || v.nao <= 0 || v.nao > 10000)
            throw std::runtime_error("invalid core pin dimensions");
        for (unsigned s = 0; s < ns; ++s) {
            Shell sh;
            sh.l = uint();
            const auto n = uint();
            sh.atom = uint();
            bytes(sh.xyz.data(), 24);
            sh.alpha = doubles(n);
            sh.coeff = doubles(n);
            v.shell_data.push_back(std::move(sh));
        }
        for (unsigned c = 0; c < nn; ++c) {
            Atom a;
            a.Z = uint();
            bytes(a.pos, 24);
            v.nuclei.push_back(a);
        }
        v.density = doubles(std::size_t(v.nao) * v.nao);
        std::uint64_t n;
        bytes(&n, 8);
        v.outputs = doubles(n);
        v.response = doubles(uint());
        result.push_back(std::move(v));
    }
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("trailing core pin data");
    return result;
}
inline std::vector<double> flatten(const Engine::Response& r) {
    std::vector<double> v{r.kinetic_energy, r.attraction_energy,
                          r.nuclear_energy};
    for (const auto* x : {&r.kinetic_basis, &r.attraction_basis,
                          &r.attraction_operator, &r.nuclear, &r.combined})
        v.insert(v.end(), x->begin(), x->end());
    return v;
}
struct Errors {
    double value = 0, derivative = 0, energy = 0, response = 0, translation = 0,
           cpu = 0, cpu_energy = 0;
    void check(const Record& r, const std::vector<Engine::Pair>& pairs,
               const std::vector<double>& blocks,
               const std::vector<double>& result,
               const std::vector<double>* cpu_blocks = nullptr,
               const std::vector<double>* cpu_result = nullptr) {
        if (blocks.size() != r.outputs.size()
            || result.size() != r.response.size()
            || (cpu_blocks && cpu_blocks->size() != blocks.size())
            || (cpu_result && cpu_result->size() != result.size()))
            throw std::runtime_error("core dimensions");
        auto difference = [](double a, double b) {
            double e = std::abs(a - b);
            if (!std::isfinite(e))
                throw std::runtime_error("nonfinite core output");
            return e;
        };
        for (const auto& q : pairs) {
            const int n = q.rows * q.cols;
            for (int c = 0; c < 14 + 3 * int(r.nuclei.size()); ++c)
                for (int k = 0; k < n; ++k) {
                    auto at = q.offset + c * n + k;
                    double e = difference(blocks[at], r.outputs[at]);
                    auto& maximum = c < 2 ? value : derivative;
                    maximum = std::max(maximum, e);
                    if (cpu_blocks) {
                        const double err =
                            difference(blocks[at], (*cpu_blocks)[at]);
                        cpu = std::max(cpu, err);
                        if (err > (c < 2 ? 1e-8 : 3e-6))
                            throw std::runtime_error("core CPU block tolerance "
                                                     + r.name);
                    }
                }
            for (int x = 0; x < 3; ++x)
                for (int k = 0; k < n; ++k) {
                    auto at = [&](int c) {
                        return blocks[q.offset + c * n + k];
                    };
                    translation =
                        std::max(translation, std::abs(at(2 + x) + at(5 + x)));
                    double sum = at(8 + x) + at(11 + x);
                    for (std::size_t c = 0; c < r.nuclei.size(); ++c)
                        sum += at(14 + 3 * c + x);
                    translation = std::max(translation, std::abs(sum));
                }
        }
        for (std::size_t k = 0; k < result.size(); ++k) {
            const double err = difference(result[k], r.response[k]);
            auto& maximum = k < 3 ? energy : response;
            maximum = std::max(maximum, err);
            if (cpu_result) {
                const double error = difference(result[k], (*cpu_result)[k]);
                cpu = std::max(cpu, error);
                if (k < 3)
                    cpu_energy = std::max(cpu_energy, error);
            }
        }
        std::size_t base =
            result.size() - 3 * (r.shell_data.size() + r.nuclei.size());
        for (int x = 0; x < 3; ++x) {
            double sum = 0;
            for (std::size_t k = base + x; k < result.size(); k += 3)
                sum += result[k];
            translation = std::max(translation, std::abs(sum));
        }
        if (value > 1e-8 || derivative > 3e-6 || energy > 1e-8
            || response > 3e-6 || cpu > 3e-6 || cpu_energy > 1e-8
            || translation > 1e-10)
            throw std::runtime_error(
                "core tolerance " + r.name + " value=" + std::to_string(value)
                + " derivative=" + std::to_string(derivative)
                + " response=" + std::to_string(response)
                + " translation=" + std::to_string(translation));
    }
};
} // namespace core_derivatives_fixture
