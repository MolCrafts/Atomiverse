/// @file python/src/bindings/xc_provider.h
/// @brief Batched Python density functionals for molecular Kohn-Sham methods.
#pragma once

#include "atomiverse/electronic/xc_functional.h"
#include "owned_buffer.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace ATV::python
{

class PythonXc final : public electronic::XcFunctional
{
    using Ingredients = electronic::XcIngredients;
    using Order = electronic::XcOrder;
    using Spin = electronic::XcSpin;
    using Channel = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

  public:
    PythonXc(nb::callable callback, const std::string& ingredients) : callback_(std::move(callback))
    {
        if (ingredients == "rho_sigma")
        {
            ingredients_ = Ingredients::Rho | Ingredients::Sigma;
        }
        else if (ingredients != "rho")
        {
            throw std::invalid_argument("XC ingredients must be 'rho' or 'rho_sigma'");
        }
    }

    [[nodiscard]] const nb::callable& callback() const noexcept { return callback_; }
    int traverse(visitproc visit, void* arg) const
    {
        Py_VISIT(callback_.ptr());
        Py_VISIT(array_type_.ptr());
        return 0;
    }
    void clear()
    {
        callback_.reset();
        array_type_.reset();
    }

    [[nodiscard]] Ingredients ingredients() const noexcept override { return ingredients_; }
    [[nodiscard]] bool supports(Spin spin, Order order) const noexcept override
    {
        return (spin == Spin::Restricted || spin == Spin::Collinear) &&
               (order == Order::Energy || order == Order::First);
    }

  private:
    nb::callable callback_;
    nb::object array_type_ = nb::module_::import_("numpy").attr("ndarray");
    Ingredients ingredients_ = Ingredients::Rho;

    void evaluate_batch(const electronic::XcBatch& in, Order order, electronic::XcOutput& out) const override
    {
        nb::gil_scoped_acquire acquire;
        // A callback can retain its arguments past the lifetime of the grid scratch.
        const auto channel = [](std::span<const double> values) {
            return to_owned_array<Channel>(values, {values.size()});
        };
        const bool sigma = ingredients_ != Ingredients::Rho;
        const auto a = channel(in.rho_alpha);
        const auto b = channel(in.rho_beta);
        const nb::object result =
            sigma ? callback_(a, b, channel(in.sigma_aa), channel(in.sigma_ab), channel(in.sigma_bb)) : callback_(a, b);
        if (!nb::isinstance<nb::tuple>(result) || nb::len(result) != (sigma ? 6u : 3u))
        {
            throw std::invalid_argument(sigma ? "XC callback must return a tuple (f, va, vb, vaa, vab, vbb)"
                                              : "XC callback must return a tuple (f, va, vb)");
        }
        const auto values = nb::borrow<nb::tuple>(result);
        const auto copy = [&](std::size_t index, const char* name, std::span<double> dest) {
            Channel data;
            if (!nb::isinstance(values[index], array_type_) || !nb::try_cast(values[index], data, false) ||
                data.shape(0) != dest.size())
            {
                throw std::invalid_argument(std::string("XC callback output ") + name +
                                            " must be a contiguous float64 NumPy vector of batch length");
            }
            std::copy_n(data.data(), dest.size(), dest.data());
        };
        copy(0, "f", out.energy_density);
        if (order == Order::Energy)
            return;
        copy(1, "va", out.vrho_alpha);
        copy(2, "vb", out.vrho_beta);
        if (sigma)
        {
            copy(3, "vaa", out.vsigma_aa);
            copy(4, "vab", out.vsigma_ab);
            copy(5, "vbb", out.vsigma_bb);
        }
        if (in.spin == Spin::Restricted)
        {
            // RKS builds one potential. Leave nonfinite outputs to XcFunctional::evaluate.
            const auto symmetric = [](double x, double y) { return x == y || !std::isfinite(x) || !std::isfinite(y); };
            if (!std::ranges::equal(out.vrho_alpha, out.vrho_beta, symmetric) ||
                (sigma && !std::ranges::equal(out.vsigma_aa, out.vsigma_bb, symmetric)))
                throw std::invalid_argument("RKS requires va == vb and, for rho_sigma, vaa == vbb");
        }
    }
};

} // namespace ATV::python
