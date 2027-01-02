#pragma once

#include <array>
#include <span>
#include <vector>

#include "atomiverse/cpu/neighbor/pair_list.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"

namespace ATV::cpu::semiempirical::internal
{
// Domain decomposition on overlapping spheres, followed by the aqueous
// segment free energy. All SCC quantities are in atomic units.
class Conductor
{
  public:
    using Position = std::array<double, 3>;
    explicit Conductor(std::size_t atoms);
    static constexpr double cutoff = 12.; // Angstrom
    void prepare(const PairList* pairs, std::span<const int> owners, double angstrom, std::span<const int> numbers,
                 std::span<const Position> xyz);
    double polarize(std::span<const double> q, std::span<double> shift);
    double correction();

  private:
    static constexpr std::size_t order = 49;
    struct Coupling
    {
        std::size_t target, source;
        std::array<double, order> projection;
    };
    struct Segment
    {
        Position point;
        std::size_t site;
        double weight, area, potential, density;
    };
    std::size_t n_;
    std::span<const Position> xyz_;
    std::span<const int> numbers_;
    std::vector<std::size_t> adjacent_, starts_;
    std::vector<double> radii_, outer_, smd_;
    std::vector<Coupling> links_;
    std::vector<Segment> surface_;
    std::vector<std::size_t> offsets_;
    std::vector<double> coulomb_, rhs_, direct_, adjoint_, trial_, grid_;
    std::vector<int> visited_, ring_;
    ChargeMixer mixer_{1., 8};
    double cavity_ = 0.;
    void solve(std::vector<double>& solution, bool transpose);
    void index_neighbors(const PairList& pairs, std::span<const int> owners);
    void add_sphere(std::size_t i);
    [[nodiscard]] double tension(std::size_t i) const;
    bool cycle(std::size_t start, std::size_t prev, std::size_t atom, int depth);
    int ring_count();

    template <class F>
    void neighbors(std::size_t i, F visit) const
    {
        for (auto p = starts_[i]; p < starts_[i + 1]; ++p)
            visit(adjacent_[p]);
    }
};
} // namespace ATV::cpu::semiempirical::internal
