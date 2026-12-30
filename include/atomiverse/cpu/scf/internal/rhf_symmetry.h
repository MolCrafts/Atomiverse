/// @file cpu/scf/internal/rhf_symmetry.h
/// @brief Real Abelian symmetry spaces and restricted pair selection.
#pragma once
#include "atomiverse/cpu/scf/dense_matrix.h"
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ATV::cpu::scf::internal
{
struct IntegralView;

class RhfSymmetry
{
  public:
    using Counts = std::map<std::string, int>;
    RhfSymmetry(std::string group, Counts fixed);
    [[nodiscard]] const std::string& group() const { return group_; }
    [[nodiscard]] const Counts& fixed() const { return fixed_; }
    RealMatrix prepare(const IntegralView& ints, double cutoff);
    void check_seed(const RealMatrix& density, const RealMatrix& overlap) const;
    void solve(const RealMatrix& fock, RealVector& energies, RealMatrix& coefficients);
    [[nodiscard]] Counts populations() const;
    [[nodiscard]] std::vector<std::string> labels() const;
    [[nodiscard]] RealMatrix projector(const std::string& name, bool occupied_only, const RealMatrix& coefficients,
                                       const RealMatrix& overlap) const;

  private:
    using Column = std::vector<std::pair<int, double>>;
    struct Block
    {
        std::string name;
        std::vector<Column> basis;
        RealMatrix x, projected, temp, vectors;
        RealVector values;
        std::vector<double> work;
        int rank = 0;
    };
    struct Orbital
    {
        int block, index;
        double key;
        bool occupied;
    };
    std::string group_;
    Counts fixed_;
    std::vector<Block> blocks_;
    std::vector<Orbital> order_;
    int free_pairs_ = 0;
    void project_orbits(const IntegralView& ints);
    void check_blocks(const RealMatrix& matrix) const;
};
} // namespace ATV::cpu::scf::internal
