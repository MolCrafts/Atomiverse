#pragma once

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"
#include "atomiverse/cpu/semiempirical/internal/scc_mixer.h"
#include "atomiverse/cpu/semiempirical/internal/scc_stages.h"
#include "atomiverse/cpu/semiempirical/scc_method.h"

namespace ATV::cpu::semiempirical
{
struct DFTB3::Molecular
{
    internal::Dftb3Density density;
    std::vector<double> q, next;
    internal::ChargeMixer mixer;
    double residual = 0, tolerance = 0;
    internal::SccResidual criterion{residual, tolerance};
    std::array<internal::SccStep, 5> stages{
        {{scc::Phase::shift, "scc_shift", [this] { density.shift(q); }},
         {scc::Phase::diagonalize, "scc_diagonalize", [this] { density.diagonalize(); }},
         {scc::Phase::charges, "scc_charges", [this] { residual = density.populations(q, next); }},
         {scc::Phase::mix, "scc_mix", [this] { q = criterion.accepts() ? next : mixer.next(q, next); }},
         {scc::Phase::check, "scc_check", {}}}};
    std::optional<Runtime> standalone;
    Runtime* host;
    SccDriver driver;

    Molecular(Frame& f, Runtime* parent, const DFTB3& method, bool need_forces)
        : density(f, method, need_forces), q(f.nlocal()), next(f.nlocal()), mixer(method.mix_beta(), 6), host(parent)
    {
        mixer.reset(q.size(), method.mix_beta());
        for (int i = 0; i < 5; ++i)
            driver.on(static_cast<scc::Phase>(i)).add_ref(stages[i]);
        driver.add_criterion_ref(criterion);
        if (!host)
        {
            host = &standalone.emplace();
            host->init();
            host->set_frame(f);
        }
        driver.build_on(*host);
        // ScopedPlan registers the nested profile sites on first activation.
        Runtime::ScopedPlan register_sites(*host, *driver.execution_plan());
    }

    ~Molecular()
    {
        if (standalone)
            driver.destroy_on(*standalone);
    }
    // The stages hold the address of this object.
    Molecular(const Molecular&) = delete;
    Molecular& operator=(const Molecular&) = delete;

    std::pair<double, int> solve(Frame& f, const DFTB3& method, const std::array<double, 96>& derivatives,
                                 const internal::DftbImages* images)
    {
        const double rep = density.prepare_geometry(f, method, derivatives, images);
        std::ranges::fill(q, -static_cast<double>(method.charge()) / static_cast<double>(q.size()));
        mixer.reset(q.size(), method.mix_beta());
        tolerance = method.tol();
        const auto iterations = driver.run_nested(host->context(), host->frame(), method.max_iter());
        return {rep, static_cast<int>(iterations)};
    }

    void require_convergence() const
    {
        if (!driver.converged())
            throw std::runtime_error("DFTB3: SCC did not converge; raise max_iter or lower the mixing fraction");
    }
};
} // namespace ATV::cpu::semiempirical
