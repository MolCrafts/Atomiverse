#pragma once
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "atomiverse/cpu/bias/harmonic_bias.h"
#include "atomiverse/cpu/bias/rmsd_cv.h"

namespace replay {
using namespace ATV;

inline void read(cpu::Frame& reference, cpu::Frame& current) {
    for (auto* f : {&reference, &current}) {
        f->box = cpu::Box::cubic(50);
        for (int i = 0; i < f->nlocal(); ++i) {
            std::cin >> f->span(kAtom_tag)[i] >> f->span(kAtom_x)[i]
                >> f->span(kAtom_y)[i] >> f->span(kAtom_z)[i];
            f->span(kAtom_mass)[i] = 1;
            f->span(kAtom_type)[i] = 0;
        }
    }
    std::cin.exceptions(std::ios::badbit);
}

inline void write(const std::string& name, double rmsd,
                  const cpu::Frame& current) {
    const int n = current.nlocal();
    std::vector<int> rows(n);
    std::iota(rows.begin(), rows.end(), 0);
    const auto tags = current.span(kAtom_tag);
    std::sort(rows.begin(), rows.end(),
              [&](int a, int b) { return tags[a] < tags[b]; });
    std::cout << "{\"case\":\"" << name << "\",\"rmsd\":" << rmsd
              << ",\"energy\":" << current.meta.get(kEnergy) << ",\"tags\":[";
    for (int i : rows)
        std::cout << (i == rows.front() ? "" : ",") << tags[i];
    std::cout << "]";
    auto vectors = [&](const char* field, auto x, auto y, auto z) {
        std::cout << ",\"" << field << "\":[";
        for (int i : rows)
            std::cout << (i == rows.front() ? "" : ",") << "["
                      << current.span(x)[i] << "," << current.span(y)[i] << ","
                      << current.span(z)[i] << "]";
        std::cout << "]";
    };
    vectors("forces", kAtom_fx, kAtom_fy, kAtom_fz);
    std::cout << ",\"virial\":[";
    const auto& v = current.meta.get(kStress);
    for (int j = 0; j < 6; ++j)
        std::cout << (j ? "," : "") << v[j];
    std::cout << "]";
    vectors("positions", kAtom_x, kAtom_y, kAtom_z);
    vectors("velocities", kAtom_vx, kAtom_vy, kAtom_vz);
    std::cout << "}\n";
}
} // namespace replay
