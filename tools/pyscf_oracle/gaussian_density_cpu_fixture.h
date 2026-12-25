// Offline density fixture reader shared by scoped units and perf harness.
// PySCF 2.15.1 scf/{hf,uhf}.py make_rdm1 pins; Apache-2.0.
#pragma once
#include "atomiverse/cpu/scf/slater_determinant.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace gaussian_density_cpu_fixture {
struct Record {
    std::string name;
    int n, ma, mb;
    std::vector<double> ca, fa, cb, fb, pa, pb, total;
};
inline std::vector<Record> read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    auto integer = [&]() {
        std::uint32_t x = 0;
        in.read(reinterpret_cast<char*>(&x), 4);
        return x;
    };
    auto values = [&](std::size_t n) {
        std::vector<double> v(n);
        in.read(reinterpret_cast<char*>(v.data()), n * 8);
        return v;
    };
    char magic[8]{};
    in.read(magic, 8);
    if (std::string(magic, 8) != "ATVDEN01")
        throw std::runtime_error("density fixture magic");
    auto count = integer();
    std::vector<Record> rows;
    for (unsigned k = 0; k < count; ++k) {
        Record r;
        auto len = integer();
        r.name.resize(len);
        in.read(r.name.data(), len);
        r.n = integer();
        r.ma = integer();
        r.mb = integer();
        r.ca = values(std::size_t(r.n) * r.ma);
        r.fa = values(r.ma);
        r.cb = values(std::size_t(r.n) * r.mb);
        r.fb = values(r.mb);
        auto nn = std::size_t(r.n) * r.n;
        r.pa = values(nn);
        r.pb = values(nn);
        r.total = values(nn);
        if (!in)
            throw std::runtime_error("density fixture truncated");
        rows.push_back(std::move(r));
    }
    return rows;
}
using ATV::cpu::scf::RealMatrix;
using ATV::cpu::scf::RealVector;
using ATV::cpu::scf::SlaterDeterminant;
inline RealMatrix matrix(const std::vector<double>& v, int n, int m) {
    RealMatrix c = RealMatrix::from_shape({std::size_t(n), std::size_t(m)});
    std::copy(v.begin(), v.end(), c.data());
    return c;
}
inline SlaterDeterminant determinant(const Record& r) {
    RealVector fa = RealVector::from_shape({std::size_t(r.ma)}),
               fb = RealVector::from_shape({std::size_t(r.mb)});
    double na = 0, nb = 0;
    for (int i = 0; i < r.ma; ++i) {
        fa(i) = r.fa[i];
        na += r.fa[i];
    }
    for (int i = 0; i < r.mb; ++i) {
        fb(i) = r.fb[i];
        nb += r.fb[i];
    }
    return SlaterDeterminant(matrix(r.ca, r.n, r.ma), xt::zeros<double>({r.ma}),
                             fa, int(std::lround(na)), matrix(r.cb, r.n, r.mb),
                             xt::zeros<double>({r.mb}), fb,
                             int(std::lround(nb)));
}
} // namespace gaussian_density_cpu_fixture
