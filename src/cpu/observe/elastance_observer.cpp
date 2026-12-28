/// @file cpu/observe/elastance_observer.cpp
#include "atomiverse/cpu/observe/elastance_observer.h"
#include "atomiverse/cpu/dynamics/const_pot_bo.h"
#include "atomiverse/cpu/linalg/internal/lapack.h"

#include <algorithm>
#include <limits>

namespace ATV::cpu
{

void ElastanceObserver::build(const BuildContext& /*ctx*/)
{
    const int n = conp_->n_electrode();
    if (!conp_->matrix_ready_ || n < 1 || n > std::numeric_limits<int>::max() / 3)
    {
        throw std::runtime_error("ElastanceObserver requires a built "
                                 "ConstPotBO with a valid matrix size");
    }
    matrix_.resize(conp_->A_.size());
    eigenvalues_.resize(n);
    work_.resize(std::size_t{3} * n);
    generation_ = 0;
}

void ElastanceObserver::launch(const LaunchContext& /*ctx*/)
{
    if (generation_ != conp_->matrix_generation_)
    {
        int n = conp_->n_electrode();
        if (matrix_.size() != conp_->A_.size() || n < 1)
            throw std::runtime_error("ElastanceObserver: rebuild after electrode count changes");
        // Symmetry makes the row-major copy valid column-major LAPACK input.
        if (conp_->alpha_ != 0)
        {
            if (n == 1)
            {
                last_cond_ = 1;
                generation_ = conp_->matrix_generation_;
                last_C_ = conp_->capacitance();
                return;
            }
            conp_->project_slab_(matrix_.data(), work_.data());
            --n;
        }
        else
        {
            std::ranges::copy(conp_->A_, matrix_.begin());
        }
        const int lwork = static_cast<int>(work_.size());
        int info = 0;
        dsyev_("N", "U", &n, matrix_.data(), &n, eigenvalues_.data(), work_.data(), &lwork, &info);
        if (info || !(eigenvalues_.front() > 0))
            throw std::runtime_error("ElastanceObserver requires positive definite elastance");
        last_cond_ = eigenvalues_[n - 1] / eigenvalues_.front();
        generation_ = conp_->matrix_generation_;
    }
    last_C_ = conp_->capacitance();
}

} // namespace ATV::cpu
