#pragma once
#include "atomiverse/core/fixed_atoms.h"
#include "atomiverse/cpu/frame/frame.h"
#include <bit>
#include <iomanip>
#include <iostream>
#include <string>

using namespace ATV;
namespace {
void print(cpu::Frame& f, const char* stage) {
    std::cout << stage << ' ' << f.meta.get(kEnergy);
    for (double v : f.meta.get(kStress))
        std::cout << ' ' << v;
    for (int i = 0; i < f.nlocal(); ++i)
        for (auto key : {kAtom_x, kAtom_y, kAtom_z})
            std::cout << ' ' << f.span(key)[i];
    for (int i = 0; i < f.nlocal(); ++i)
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            std::cout << ' ' << f.span(key)[i];
    std::cout << '\n';
}
int check_replay(auto& eval, cpu::Frame& f, int anchors,
                 const double initial[][3]) {
    for (int i = 0; i < anchors; ++i) {
        int d = 0;
        for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
            if (std::bit_cast<uint64_t>(double(f.span(key)[i]))
                    != std::bit_cast<uint64_t>(initial[i][d])
                || f.span(kAtom_image)(i, d) != i + d)
                return 4;
            ++d;
        }
    }
    eval.run(f);
    print(f, "replay");
    return 0;
}
int replay(auto run) {
    std::cout << std::setprecision(17);
    std::string name;
    int n, anchors;
    while (std::cin >> name >> n >> anchors) {
        if ((n != 4 && n != 6) || anchors < 0 || anchors > n)
            return 2;
        cpu::Frame f(n);
        f.box = cpu::Box::cubic(20);
        f.block("atoms").insert("fixed", {ColDType::Int, 1, ColGroup::Core, 0,
                                          kColNone, kDynamicFieldId});
        TagInt tags[] = {17, 3, 9, 42, 1, 6};
        double initial[6][3];
        for (int i = 0; i < n; ++i) {
            f.span(kAtom_tag)[i] = tags[i];
            f.span(kAtom_mass)[i] = 12;
            f.span(kAtom_type)[i] = 0;
            f.span(minimizer::kAtomFixed)[i] = i < anchors;
            int d = 0;
            for (auto key : {kAtom_x, kAtom_y, kAtom_z}) {
                if (!(std::cin >> initial[i][d]))
                    return 2;
                f.span(key)[i] = initial[i][d];
                f.span(kAtom_image)(i, d) = i + d;
                ++d;
            }
        }
        f.clear_tag_index();
        f.rebuild_tag_index(0, n);
        for (int i = 0; i < 3; ++i)
            f.add_bond(tags[i], tags[i + 1], 0);
        if (name == "redundant")
            f.add_bond(17, 9, 1);
        if (name == "duplicate")
            f.add_bond(9, 42, 0);
        if (n == 6)
            f.add_bond(1, 6, 0);
        f.add_angle(17, 3, 9, 0);
        f.add_angle(3, 9, 42, 0);
        f.add_dihedral(17, 3, 9, 42, 0);
        f.build_special_list();
        if (int status = run(f, name, anchors, initial))
            return status;
    }
    return 0;
}
} // namespace
