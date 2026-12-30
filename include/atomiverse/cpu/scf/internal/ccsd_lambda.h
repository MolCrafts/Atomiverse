#pragma once
#include "atomiverse/cpu/scf/ccsd_density.h"
#include "atomiverse/cpu/scf/internal/ccsd_spatial.h"

namespace ATV::cpu::scf::internal
{
/// Fixed-T restricted Lagrangian. Its Hamiltonian derivatives at the current
/// left iterate also give the singles gradient, so keep them for the AO readout.
class CcsdLambda
{
    using Matrix = xt::xtensor<double, 2>;
    using Tensor = xt::xtensor<double, 4>;

  public:
    explicit CcsdLambda(const CcsdSpatialCycle& right, const TriplesResponse* response = nullptr);
    double update(const Matrix& singles, const Tensor& doubles);
    void mix(Matrix& singles, Tensor& doubles, CcAmplitudeDiis* diis) const;
    [[nodiscard]] CCSDDensityResult density(const Matrix& coefficients, int frozen) const;

  private:
    const CcsdSpatialCycle& t_;
    const TriplesResponse* response_;
    int o_, v_, n_;
    Matrix f_, loo_, lvv_, one_, grad_;
    Tensor g_, two_, y_, dt_, integral_, ladder_, hole_, particle_, virtual_dual_, direct_, crossed_, theta_, pair_,
        swap_, w_, x_;
    Tensor dual_, exchange_, dw_, dx_, work_, other_;
    std::vector<double> next_, delta_;
    bool evaluated_ = false;

    void dress();
    void dress_ladders();
    void ladders();
    void rings();
    void fock(const Matrix& singles);
    void orbital_derivative();
};
} // namespace ATV::cpu::scf::internal
