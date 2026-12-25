// Fixed-input CDIIS oracle reader, shared by pure-call units and benchmarks.
// Oracle: PySCF 2.15.1 scf/diis.py and lib/diis.py, Apache-2.0.
#pragma once
#include "atomiverse/cpu/linalg/internal/diis_mixer.h"
#include "atomiverse/cpu/scf/internal/level_shift.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gaussian_cdiis_fixture {
using ATV::cpu::linalg::RealMatrix;
using ATV::cpu::linalg::RealVector;
using ATV::cpu::linalg::internal::DIISMixer;
struct Step {
    unsigned event, head, count, projected;
    std::vector<unsigned> slots;
    std::vector<RealMatrix> p, f, errors, mixed, shifted, working;
    RealMatrix gram, coefficients, eigenvalues;
};
struct Record {
    std::string name, group;
    unsigned depth, rollback, start, channels;
    double damp, shift;
    RealMatrix s, x;
    std::vector<Step> steps;
};
inline std::vector<Record> read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    auto uint = [&]() {
        std::uint32_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 4);
        if (!in)
            throw std::runtime_error("CDIIS fixture truncated: " + path);
        return v;
    };
    auto real = [&]() {
        double v = 0;
        in.read(reinterpret_cast<char*>(&v), 8);
        return v;
    };
    auto text = [&]() {
        auto n = uint();
        if (n > 4096)
            throw std::runtime_error("CDIIS fixture string");
        std::string s(n, '\0');
        in.read(s.data(), n);
        return s;
    };
    auto matrix = [&]() {
        auto n = uint(), m = uint();
        if (n > 20000 || m > 20000)
            throw std::runtime_error("CDIIS fixture shape");
        RealMatrix a = RealMatrix::from_shape({n, m});
        in.read(reinterpret_cast<char*>(a.data()), a.size() * 8);
        if (!in)
            throw std::runtime_error("CDIIS fixture matrix truncated");
        return a;
    };
    char magic[8]{};
    in.read(magic, 8);
    if (std::string(magic, 8) != "ATVCDI01")
        throw std::runtime_error("CDIIS fixture magic");
    auto n = uint();
    if (n > 1000)
        throw std::runtime_error("CDIIS fixture records");
    std::vector<Record> out;
    for (unsigned k = 0; k < n; ++k) {
        Record r;
        r.name = text();
        r.group = text();
        r.depth = uint();
        r.rollback = uint();
        r.start = uint();
        r.channels = uint();
        r.damp = real();
        r.shift = real();
        r.s = matrix();
        r.x = matrix();
        const auto count = uint();
        if (count > 1000 || r.channels < 1 || r.channels > 2)
            throw std::runtime_error("CDIIS fixture sequence");
        for (unsigned j = 0; j < count; ++j) {
            Step s;
            s.event = uint();
            for (auto* v :
                 {&s.p, &s.f, &s.errors, &s.mixed, &s.shifted, &s.working})
                for (unsigned c = 0; c < r.channels; ++c)
                    v->push_back(matrix());
            s.gram = matrix();
            s.coefficients = matrix();
            s.eigenvalues = matrix();
            s.head = uint();
            s.count = uint();
            s.projected = uint();
            auto length = uint();
            if (length > 1000)
                throw std::runtime_error("CDIIS fixture slots");
            for (unsigned c = 0; c < length; ++c)
                s.slots.push_back(uint());
            r.steps.push_back(std::move(s));
        }
        out.push_back(std::move(r));
    }
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("CDIIS fixture trailing bytes");
    return out;
}
inline double difference(const RealMatrix& a, const RealMatrix& b) {
    if (a.shape() != b.shape())
        throw std::runtime_error("CDIIS comparison shape");
    double e = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a.data()[i]))
            throw std::runtime_error("CDIIS nonfinite output");
        e = std::max(e, std::abs(a.data()[i] - b.data()[i]));
    }
    return e;
}
struct Errors {
    double physical = 0, fock = 0, gram = 0, coefficients = 0, spectrum = 0;
};
inline Errors run(const Record& r) {
    DIISMixer d(r.depth, r.rollback, r.damp);
    Errors maximum;
    d.prepare(r.s.shape(0), r.x.size() ? r.x.shape(1) : r.s.shape(0));
    RealMatrix shift_product;
    if (std::abs(r.shift) * (r.channels == 1 ? 1 : 2) > 1e-4)
        shift_product.resize(r.s.shape());
    for (unsigned i = 0; i < r.steps.size(); ++i) {
        const auto& s = r.steps[i];
        if (s.event == 1)
            d.reset();
        std::vector<RealMatrix> errors, mixed = s.f;
        for (unsigned k = 0; k < r.channels; ++k) {
            errors.emplace_back();
            d.error_into(s.f[k], s.p[k], r.s, r.x.size() ? &r.x : nullptr,
                         errors.back());
            maximum.physical = std::max(maximum.physical,
                                        difference(errors.back(), s.errors[k]));
        }
        if (i >= r.start && s.event != 2) {
            const RealMatrix* prev = i ? &r.steps[i - 1].f[0] : nullptr;
            if (r.channels == 1)
                mixed[0] = d.step(s.f[0], errors[0], prev);
            else {
                auto pair = d.step(s.f[0], errors[0], s.f[1], errors[1], prev,
                                   i ? &r.steps[i - 1].f[1] : nullptr);
                mixed[0] = std::move(pair.first);
                mixed[1] = std::move(pair.second);
            }
        }
        for (unsigned k = 0; k < r.channels; ++k) {
            maximum.fock =
                std::max(maximum.fock, difference(mixed[k], s.mixed[k]));
            RealMatrix shifted = mixed[k];
            if (s.event != 2
                && std::abs(r.shift) * (r.channels == 1 ? 1 : 2) > 1e-4) {
                RealMatrix density = s.p[k];
                if (r.channels == 1)
                    density *= .5;
                shifted = ATV::cpu::scf::internal::apply_level_shift(
                    mixed[k], r.s, density, r.shift, r.channels == 2,
                    &shift_product);
            }
            maximum.fock =
                std::max(maximum.fock, difference(shifted, s.shifted[k]));
            RealMatrix working = shifted;
            if (r.x.size()) {
                working = d.working_fock(shifted, r.x);
            }
            maximum.fock =
                std::max(maximum.fock, difference(working, s.working[k]));
        }
        if (static_cast<unsigned>(d.head()) != s.head
            || static_cast<unsigned>(d.size()) != s.count
            || d.projected() != bool(s.projected))
            throw std::runtime_error("CDIIS source head/count/branch mismatch: "
                                     + r.name + " step " + std::to_string(i));
        if (std::vector<unsigned>(d.slots().begin(), d.slots().end())
            != s.slots)
            throw std::runtime_error(
                "CDIIS physical-slot bookkeeping mismatch: " + r.name);
        if (s.count) {
            maximum.gram = std::max(maximum.gram, difference(d.gram(), s.gram));
            for (unsigned k = 0; k < s.count; ++k)
                maximum.coefficients = std::max(
                    maximum.coefficients,
                    std::abs(d.coefficients()(k) - s.coefficients(k, 0)));
            for (unsigned k = 0; k <= s.count; ++k)
                maximum.spectrum =
                    std::max(maximum.spectrum, std::abs(d.eigenvalues()(k)
                                                        - s.eigenvalues(k, 0)));
            double reference_sum = 0, sum = 0;
            for (unsigned k = 0; k < s.count; ++k) {
                reference_sum += s.coefficients(k, 0);
                sum += d.coefficients()(k);
            }
            if (std::abs(reference_sum - 1) < 1e-12
                && std::abs(sum - 1) > 1e-12)
                throw std::runtime_error("CDIIS coefficient unit-sum gate: "
                                         + r.name);
        }
    }
    if (maximum.physical > 1e-8 || maximum.fock > 1e-8
        || (r.group != "singular"
            && (maximum.gram > 1e-10 || maximum.coefficients > 1e-10)))
        throw std::runtime_error(
            "CDIIS pin gate: " + r.name
            + " physical=" + std::to_string(maximum.physical)
            + " fock=" + std::to_string(maximum.fock)
            + " coefficients=" + std::to_string(maximum.coefficients));
    d.reset();
    if (d.size() || d.head() || !d.slots().empty() || d.gram().size()
        || d.coefficients().size())
        throw std::runtime_error("CDIIS reset did not release history");
    return maximum;
}
} // namespace gaussian_cdiis_fixture
