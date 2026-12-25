#pragma once
#include "atomiverse/cpu/scf/basis_set.h"
#include <array>
#include <vector>
namespace ATV::cpu {
class Frame;
}
namespace ATV::cuda::scf::internal {
struct RTMoments {
    std::array<double, 3> nuclear{};
    std::vector<double> position;
    RTMoments(const cpu::Frame&, cpu::scf::BasisSet, int charge);
};
} // namespace ATV::cuda::scf::internal
