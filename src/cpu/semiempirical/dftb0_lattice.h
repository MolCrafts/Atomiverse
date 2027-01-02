/// @file src/cpu/semiempirical/dftb0_lattice.h
/// @brief Geometry and orbital storage for non-self-consistent Bloch sums.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/electronic/k_points.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_mio_tables.h"
#include "atomiverse/cpu/semiempirical/dftb_sk_set.h"
#include "atomiverse/cpu/semiempirical/internal/dftb2_filling.h"
#include "atomiverse/cpu/semiempirical/internal/factored_orbitals.h"

namespace ATV::cpu::semiempirical::basis_data
{
struct Dftb3obElement;
}

namespace ATV::cpu::semiempirical::internal
{

class Dftb0Lattice
{
  public:
    using Image = std::array<int, 3>;
    using Vector = std::array<double, 3>;
    using Tensor = std::array<double, 6>;
    using Row = basis_data::DftbElementRow;
    Dftb0Lattice(const std::vector<const Row*>& elements, const std::vector<const basis_data::Dftb3obElement*>& threeob,
                 const std::vector<int>& offsets, int electrons, const ATV::electronic::MonkhorstPack& mesh,
                 double width_ev);
    void reserve(const Frame& frame, double reach, const PairList* snapshot = nullptr);
    static double cutoff(DftbSkSet set = DftbSkSet::MioSketch);
    static bool representative(int a, int b, const Image& n);
    // Pack the lower Hermitian triangle into a real directed image density.
    template <class T>
    static double image_density(const T* data, int n, int row, int col, std::complex<double> phase)
    {
        if constexpr (std::is_same_v<T, double>)
        {
            return data[std::max(row, col) + n * std::min(row, col)] * std::copysign(1., phase.real());
        }
        else
        {
            return std::real(phase * (col >= row ? data[col + n * row] : std::conj(data[row + n * col])));
        }
    }
    static void add_virial(Tensor& virial, const Vector& g, const Vector& d);
    double solve(const LaunchContext& ctx, double length, double frame_cutoff, bool derivatives,
                 std::vector<double>& charges, std::vector<double>& fx, std::vector<double>& fy,
                 std::vector<double>& fz);
    [[nodiscard]] const auto& filling() const { return filling_; }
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
        Tensor virial{};
    };
    struct RealSolve
    {
        RealSolve(std::size_t n, std::size_t slots);
        FactoredOrbitals solver;
        linalg::RealVector eps;
        std::vector<linalg::RealMatrix> h;
        linalg::RealMatrix s, p;
    };
    struct ComplexSolve
    {
        ComplexSolve(std::size_t n, std::size_t slots);
        std::vector<std::vector<Complex>> h;
        std::vector<Complex> s, p, work;
        std::vector<double> rwork;
        std::vector<int> iwork;
        void diagonalize(Complex* matrix, int n, int columns, double* eps);
    };
    double assemble(const LaunchContext& ctx, double length, double frame_cutoff);
    void set_phases(std::size_t ik);
    template <class T>
    void unpack(T* h, T* s);
    template <class T>
    void project(std::size_t ik, T* h, T* s, T* p, bool derivatives, std::vector<double>& charges);
    void differentiate(std::vector<double>& fx, std::vector<double>& fy, std::vector<double>& fz);
    // The populated table and offsets follow the current Frame row order.
    const std::vector<const Row*>& el_;
    const std::vector<const basis_data::Dftb3obElement*>& threeob_;
    const std::vector<int>& offsets_;
    int electrons_;
    std::optional<Dftb2Filling> filling_;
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
