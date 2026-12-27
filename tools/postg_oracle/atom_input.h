#pragma once
#include "atomiverse/cpu/scf/xdm.h"
#include <fstream>

namespace postg_oracle {
/// Read export_atoms.f90 output for the standalone client and native benchmark.
inline std::vector<ATV::cpu::scf::XDM::Reference>
read_atoms(const std::string& path) {
    std::ifstream input(path);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<ATV::cpu::scf::XDM::Reference> refs(2);
    for (auto& ref : refs) {
        int count;
        input >> ref.z >> ref.volume >> ref.alpha >> count;
        if (count != (ref.z == 1 ? 201 : 401))
            throw std::invalid_argument("unexpected postg spline size");
        ref.spline.resize(count);
        for (auto& row : ref.spline)
            for (double& v : row)
                input >> v;
    }
    return refs;
}
} // namespace postg_oracle
