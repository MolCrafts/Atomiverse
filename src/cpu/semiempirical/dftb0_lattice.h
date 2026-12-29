/// @file src/cpu/semiempirical/dftb0_lattice.h
/// @brief Geometry and one-k scratch for non-self-consistent Bloch sums.
#pragma once

#include <array>
#include <complex>
#include <memory>
#include <vector>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"

namespace ATV::cpu::semiempirical::internal
{

class Dftb0Lattice
{
  public:
    using Image = std::array<int, 3>;
    using Vector = std::array<double, 3>;
    using Tensor = std::array<double, 6>;
    using Row = basis_data::DftbElementRow;
    Dftb0Lattice(const std::vector<const Row*>& elements, const std::vector<int>& offsets, int occupied,
                 const ATV::electronic::MonkhorstPack& mesh);
    void reserve(const Frame& frame, double reach);
    static double cutoff();
    static bool representative(int a, int b, const Image& n);
    static void add_virial(Tensor& virial, const Vector& g, const Vector& d);
    double solve(const LaunchContext& ctx, double length, bool derivatives, std::vector<double>& charges,
                 std::vector<double>& fx, std::vector<double>& fy, std::vector<double>& fz);
    [[nodiscard]] const auto& bands() const { return bands_; }
    [[nodiscard]] const auto& virial() const { return virial_; }

  private:
    using Complex = std::complex<double>;
    struct Bond
    {
        int a, b;
        std::size_t translation;
        Vector d;
        double r;
        std::array<double, 16> h, s, p, w;
    };
    struct Worker
    {
        linalg::RealMatrix dh[3], ds[3];
        std::vector<Vector> forces;
        Tensor virial;
    };
    struct RealSolve
    {
        explicit RealSolve(std::size_t n);
        FactoredOrbitals solver;
        linalg::RealVector eps;
        linalg::RealMatrix h, s, p;
    };
    struct ComplexSolve
    {
        explicit ComplexSolve(std::size_t n);
        std::vector<Complex> h, s, p, work;
        std::vector<double> rwork;
        std::vector<int> iwork;
        void diagonalize(int n, int occupied, double* eps);
    };
    double assemble(const LaunchContext& ctx, double length);
    template <class T>
    void project(std::size_t ik, T* h, T* s, T* p, bool derivatives, std::vector<double>& charges);
    void differentiate(std::vector<double>& fx, std::vector<double>& fy, std::vector<double>& fz);
    const std::vector<const Row*>& el_;
    const std::vector<int>& offsets_;
    int occupied_;
    std::vector<cpu::electronic::KPoint> points_;
    std::vector<std::vector<double>> bands_;
    std::unique_ptr<RealSolve> real_;
    std::unique_ptr<ComplexSolve> complex_;
    std::vector<Bond> bonds_;
    std::vector<Image> images_;
    std::vector<Complex> phases_;
    std::vector<Worker> workers_;
    Tensor virial_{};
};
} // namespace ATV::cpu::semiempirical::internal
