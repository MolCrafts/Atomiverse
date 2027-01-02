#pragma once

#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"
#include <optional>

namespace ATV::cpu::semiempirical::internal
{
class Dftb2Filling;

// Per-geometry Bloch matrices and accepted orbitals. Only the lower triangle
// of each Hermitian matrix is stored in the authoritative half of the buffer.
class Dftb3KMesh
{
  public:
    using Image = std::array<int, 3>;
    using Block = std::array<double, 81>;
    Dftb3KMesh(int n, double occupied, const std::vector<cpu::electronic::KPoint>& points, const Box& box,
               double reach);
    [[nodiscard]] bool fits(int n, int occupied, const Box& box, double reach) const;
    [[nodiscard]] double eigenvalue_sum() const;
    void reset(const linalg::RealMatrix& onsite);
    void add_block(Image image, int a, int b, int na, int nb, const linalg::RealMatrix& h, const linalg::RealMatrix& s);
    void factor();
    void solve(const std::vector<double>& half_shift, Dftb2Filling* thermal = nullptr);
    void populations(std::vector<double>& diag) const;
    [[nodiscard]] double band_energy() const;
    [[nodiscard]] std::size_t occupation_count() const { return points_.size() * n_; }
    // Write unweighted occupations and return their weighted sum [e].
    double store_occupations(std::vector<double>& out) const;
    void weight_density();
    void project(Image image, int a, int b, int na, int nb, Block& p, Block& w) const;

  private:
    using Complex = std::complex<double>;
    template <class T>
    struct Matrices
    {
        using Matrix = xt::xtensor<T, 2, xt::layout_type::column_major>;
        Matrix h0, s, c, p;
        explicit Matrices(std::size_t n);
    };
    struct Point
    {
        double weight;
        std::vector<Complex> phases;
        std::variant<Matrices<double>, Matrices<Complex>> matrices;
        std::optional<FactoredOrbitals> real;
        std::vector<Complex> lower, tau;
        linalg::RealVector eps;
        std::vector<double> filling, transformed_diagonal;
        int count = 0;
        Point(std::size_t n, const cpu::electronic::KPoint& k, Image extent);
        void density(int n, bool weighted);
    };
    struct Level
    {
        double energy;
        Point* point;
        int band;
    };
    int n_;
    double occupied_;
    Image extent_{};
    std::vector<Point> points_;
    std::vector<Level> levels_;
    std::vector<Complex> work_;
    std::vector<double> rwork_;
    std::vector<int> iwork_;
    [[nodiscard]] std::size_t index(Image image) const;
    void fill();
    void fill(Dftb2Filling& thermal);
};
} // namespace ATV::cpu::semiempirical::internal
