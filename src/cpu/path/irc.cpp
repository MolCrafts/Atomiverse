/// @file src/cpu/path/irc.cpp
#include "atomiverse/cpu/path/irc.h"

#include <algorithm>
#include <array>
#include <cblas.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/cpu/driver/criteria.h"
#include "atomiverse/cpu/minimize/internal/fixed_atoms.h"
#include "atomiverse/cpu/minimize/lbfgs_history.h"
#include "atomiverse/cpu/vibration/hessian_result.h"

namespace ATV::cpu::path
{
namespace
{
using Vector = std::vector<double>;

double dot(const Vector& a, const Vector& b)
{
    return cblas_ddot(static_cast<int>(a.size()), a.data(), 1, b.data(), 1);
}
double norm(const Vector& a) { return cblas_dnrm2(static_cast<int>(a.size()), a.data(), 1); }

// Energy changes below this cannot be told from rounding.
double noise(double energy) { return 32 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(energy)); }
} // namespace

/// Steepest descent of one branch in mass-weighted displacements from the
/// saddle, q = sqrt(m) (x - x_saddle).
class Irc::Path
{
    struct Point
    {
        Vector q, tangent; // tangent = -g/|g|
        double energy = 0, gradient = 0;
    };

    Irc& irc_;
    const Frame& saddle_;
    Frame frame_;
    int n_;
    Vector weight_; // 1/sqrt(m), zero for fixed atoms
    Point here_, next_, trial_;
    Vector pivot_, projected_, direction_;

    // Largest angle between the converged tangent and the arc it belongs to.
    static constexpr double kAngle = 1e-4;
    static constexpr int kMaxOptimizations = 50, kMaxHalvings = 64;

    // Returns false if no coordinate of the Frame changed.
    bool place(const Vector& q)
    {
        bool moved = false;
        for (int d = 0; d < 3; ++d)
        {
            auto x = frame_.span(internal::kPosition[d]);
            const auto x0 = saddle_.span(internal::kPosition[d]);
            for (int i = 0; i < n_; ++i)
            {
                const StorageReal to = x0[i] + weight_[i] * q[3 * i + d];
                moved |= to != x[i];
                x[i] = to;
            }
        }
        return moved;
    }

    void sample(Point& p)
    {
        irc_.evaluate(frame_);
        p.energy = frame_.meta.get(kEnergy);
        const std::array f{frame_.span(kAtom_fx), frame_.span(kAtom_fy), frame_.span(kAtom_fz)};
        for (int i = 0; i < n_; ++i)
        {
            for (int d = 0; d < 3; ++d)
                p.tangent[3 * i + d] = weight_[i] * f[d][i];
        }
        p.gradient = norm(p.tangent);
        if (!std::isfinite(p.gradient))
            throw std::domain_error("Irc: nonfinite gradient");
        if (p.gradient > 0)
            cblas_dscal(3 * n_, 1 / p.gradient, p.tangent.data(), 1);
    }

    // The pivot lies half a step down the old gradient. Minimize the energy
    // on the sphere of half a step around it, starting straight ahead.
    // On return next_ holds the endpoint. False asks for a shorter step.
    bool advance(double step)
    {
        const double radius = step / 2;
        const int dim = 3 * n_;
        for (int j = 0; j < dim; ++j)
        {
            pivot_[j] = here_.q[j] + radius * here_.tangent[j];
            next_.q[j] = here_.q[j] + step * here_.tangent[j];
        }
        if (!place(next_.q))
            throw std::runtime_error("Irc: displacement below coordinate resolution");
        sample(next_);
        minimizer::LbfgsHistory history(8, dim, [](double x) { return x; });
        for (int k = 0; k < kMaxOptimizations; ++k)
        {
            if (next_.gradient == 0)
                return true;
            // Gradient within the sphere, u = (q - pivot)/radius.
            double along = 0;
            for (int j = 0; j < dim; ++j)
                along += next_.tangent[j] * (next_.q[j] - pivot_[j]) / radius;
            for (int j = 0; j < dim; ++j)
                projected_[j] = next_.gradient * (along * (next_.q[j] - pivot_[j]) / radius - next_.tangent[j]);
            // Uphill along the sphere's axis: the step has passed a minimum.
            if (along <= 0)
                return false;
            if (norm(projected_) <= kAngle * next_.gradient)
                return true;
            history.push(next_.q.data(), projected_.data(), dim);
            history.save(next_.q.data(), projected_.data(), dim);
            history.direction(projected_.data(), direction_.data(), dim);
            // Without curvature go where the present tangent would end the arc.
            if (!history.stored())
                cblas_dscal(dim, radius / next_.gradient, direction_.data(), 1);
            const double length = norm(direction_);
            double scale = std::min(1.0, radius / (2 * length));
            for (bool rejected = false;; scale /= 2, rejected = true)
            {
                for (int j = 0; j < dim; ++j)
                    trial_.q[j] = next_.q[j] + scale * direction_[j] - pivot_[j];
                const double shrink = radius / norm(trial_.q);
                for (int j = 0; j < dim; ++j)
                    trial_.q[j] = pivot_[j] + shrink * trial_.q[j];
                if (!place(trial_.q))
                {
                    // Converged to the last bit. The Frame must show next_.
                    if (rejected && place(next_.q))
                        sample(next_);
                    return true;
                }
                sample(trial_);
                if (trial_.energy <= next_.energy + noise(next_.energy))
                    break;
            }
            std::swap(next_, trial_);
        }
        return false;
    }

    // Record here_ and let the criteria decide. True ends the branch.
    bool record(Branch& branch, double coordinate)
    {
        branch.energies.push_back(here_.energy);
        branch.coordinates.push_back(coordinate);
        const auto append = [&](const auto& keys) {
            for (auto key : keys)
            {
                const auto column = frame_.span(key);
                branch.samples.insert(branch.samples.end(), column.data(), column.data() + n_);
            }
        };
        append(internal::kPosition);
        append(internal::kForce);
        if (irc_.writes_charges())
        {
            const auto charges = frame_.span(kAtom_charge);
            branch.charges.insert(branch.charges.end(), charges.data(), charges.data() + n_);
        }
        const auto image = static_cast<BigInt>(branch.energies.size()) - 1;
        irc_.measure(frame_, image == 0);
        branch.max_force = irc_.metrics().max_force;
        const Verdict verdict = irc_.judge(image, frame_);
        branch.converged = verdict == Verdict::Converged;
        return verdict != Verdict::Continue;
    }

  public:
    Path(Irc& irc, const Frame& saddle) : irc_(irc), saddle_(saddle), frame_(saddle), n_(saddle.nlocal()), weight_(n_)
    {
        const auto mobile = cpu::minimizer::internal::mobile_count(saddle, false);
        const auto mass = saddle.span(kAtom_mass);
        for (int i = 0; i < n_; ++i)
        {
            if (mobile && saddle.span(ATV::minimizer::kAtomFixed)[i])
                continue;
            if (!(mass[i] > 0) || !std::isfinite(mass[i]))
                throw std::invalid_argument("Irc: supply positive finite atoms.mass");
            weight_[i] = 1 / std::sqrt(mass[i]);
        }
        const size_t dim = size_t{3} * n_;
        for (auto* p : {&here_, &next_, &trial_})
        {
            p->q.resize(dim);
            p->tangent.resize(dim);
        }
        for (auto* v : {&pivot_, &projected_, &direction_})
            v->resize(dim);
    }

    double saddle_energy()
    {
        sample(here_);
        return here_.energy;
    }

    [[nodiscard]] Vector normalized(std::span<const double> mode) const
    {
        if (mode.size() != weight_.size() * 3)
            throw std::invalid_argument("Irc: supply three mode components per atom");
        Vector unit(mode.begin(), mode.end());
        double largest = 0;
        for (size_t j = 0; j < unit.size(); ++j)
        {
            if (!std::isfinite(unit[j]))
                throw std::invalid_argument("Irc: supply a finite mode");
            if (weight_[j / 3] == 0 && unit[j] != 0)
                throw std::invalid_argument("Irc: the mode moves an atom marked in atoms.fixed");
            largest = std::max(largest, std::abs(unit[j]));
        }
        if (largest == 0)
            throw std::invalid_argument("Irc: supply a nonzero mode");
        for (double& v : unit)
            v /= largest;
        const double length = norm(unit);
        for (double& v : unit)
            v /= length;
        return unit;
    }

    void follow(const Vector& mode, double sign, double top, Branch& branch)
    {
        frame_ = saddle_;
        for (size_t j = 0; j < mode.size(); ++j)
            here_.q[j] = sign * irc_.kick_ * mode[j];
        if (!place(here_.q))
            throw std::runtime_error("Irc: displacement below coordinate resolution");
        sample(here_);
        if (here_.energy - top > noise(top))
        {
            throw std::invalid_argument("Irc: the energy rises along the mode. Supply the mode of "
                                        "negative curvature at the saddle, or a smaller kick");
        }
        double coordinate = irc_.kick_;
        double step = irc_.step_;
        if (record(branch, coordinate))
            return;
        for (BigInt s = 0; s < irc_.max_steps_ && here_.gradient > 0; ++s)
        {
            for (int halvings = 0;; step /= 2)
            {
                if (advance(step))
                {
                    const double change = next_.energy - here_.energy;
                    const double limit = noise(next_.energy);
                    // Near a minimum the energy change can round away.
                    if (dot(next_.tangent, here_.tangent) >= 0 && change <= limit &&
                        (change < -limit || next_.gradient < here_.gradient))
                        break;
                }
                if (++halvings > kMaxHalvings)
                    throw std::runtime_error("Irc: downhill step stagnated");
                place(here_.q);
            }
            coordinate += step;
            std::swap(here_, next_);
            if (record(branch, coordinate))
                return;
            step = std::min(irc_.step_, 2 * step);
        }
    }
};

Irc::Irc(double step, BigInt max_steps, double f_tol, double kick)
    : step_(step), f_tol_(f_tol), kick_(kick), max_steps_(max_steps)
{
    for (double v : {step, f_tol, kick})
    {
        if (!std::isfinite(v) || v <= 0)
            throw std::invalid_argument("Irc: step, f_tol and kick must be finite and positive");
    }
    if (max_steps < 1)
        throw std::invalid_argument("Irc: max_steps must be positive");
}

void Irc::install_defaults()
{
    StaticForces::install_defaults();
    constexpr double any = std::numeric_limits<double>::infinity();
    if (!has_convergence_criterion())
        add_criterion(ForceConverged{f_tol_, any, any, any, any});
}

const Irc::Result& Irc::result_() const
{
    if (!result_data_)
        throw std::runtime_error("Irc: run first");
    return *result_data_;
}

void Irc::image_(const Branch& branch, BigInt i, cpu::Frame& out) const
{
    const auto image = static_cast<size_t>(i);
    const double energy = branch.energies.at(image);
    out = result_().saddle;
    out.meta.get(kEnergy) = energy;
    const size_t n = out.nlocal();
    const double* column = branch.samples.data() + 6 * n * image;
    const auto extract = [&](const auto& keys) {
        for (auto key : keys)
        {
            std::copy_n(column, n, out.span(key).data());
            column += n;
        }
    };
    extract(internal::kPosition);
    extract(internal::kForce);
    if (!branch.charges.empty())
        std::copy_n(branch.charges.data() + image * n, n, out.span(kAtom_charge).data());
}

void Irc::run(const cpu::Frame& saddle, std::span<const double> mode)
{
    if (saddle.nlocal() < 1)
        throw std::invalid_argument("Irc: empty saddle");
    auto next = std::make_shared<Result>();
    next->saddle = saddle;
    Path path(*this, next->saddle);
    const Vector unit = path.normalized(mode);
    Session session(*this, saddle);
    next->energy = path.saddle_energy();
    path.follow(unit, 1, next->energy, next->forward);
    path.follow(unit, -1, next->energy, next->backward);
    session.close();
    result_data_ = std::move(next);
}

void Irc::run(const cpu::Frame& saddle, const vib::HessianResult& hessian)
{
    if (hessian.n_imaginary != 1)
    {
        throw std::invalid_argument("Irc: the Hessian has " + std::to_string(hessian.n_imaginary) +
                                    " imaginary modes. A first-order saddle has one");
    }
    // Ascending wavenumbers list the imaginary mode first.
    const auto& modes = hessian.normal_modes;
    Vector mode(modes.shape(0));
    for (size_t j = 0; j < mode.size(); ++j)
        mode[j] = modes(j, 0);
    run(saddle, mode);
}

} // namespace ATV::cpu::path
