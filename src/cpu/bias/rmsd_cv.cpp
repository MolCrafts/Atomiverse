#include "atomiverse/cpu/bias/rmsd_cv.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <xsimd/xsimd.hpp>

#include "../../core/bias/internal/rmsd_fit.h"
#include "atomiverse/cpu/potentials/force_scratch.h"

namespace ATV::cpu::bias
{

RmsdCV::RmsdCV(const Frame& reference)
{
    const int n = reference.nlocal();
    if (!n)
        throw std::invalid_argument("RmsdCV: provide a nonempty reference Frame");
    const auto tags = std::as_const(reference).span(kAtom_tag);
    const auto x = reference.span(kAtom_x);
    const auto y = reference.span(kAtom_y);
    const auto z = reference.span(kAtom_z);
    for (auto& axis : reference_)
        axis.resize(n);
    selection_.reserve(n);
    // Sum offsets so a large common translation does not dominate the centroid.
    const double origin[] = {x[0], y[0], z[0]};
    double center[3]{};
    for (int i = 0; i < n; ++i)
    {
        if (!selection_.emplace(tags[i], i).second)
            throw std::invalid_argument("RmsdCV: provide unique reference tags");
        reference_[0][i] = x[i] - origin[0];
        reference_[1][i] = y[i] - origin[1];
        reference_[2][i] = z[i] - origin[2];
        for (int j = 0; j < 3; ++j)
            center[j] += reference_[j][i];
    }
    for (double& v : center)
        v /= n;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            reference_[j][i] -= center[j];
            reference_norm2_ += reference_[j][i] * reference_[j][i];
        }
    }
    if (!std::isfinite(reference_norm2_))
        throw std::invalid_argument("RmsdCV: provide finite reference positions");
}

void RmsdCV::build(const Frame& frame)
{
    rows_.resize(reference_[0].size());
    resolved_tags_.reserve(frame.nlocal());
    resolve(frame);
}

void RmsdCV::resolve(const Frame& frame) const
{
    revision_ = 0;
    resolve_tags({std::as_const(frame).span(kAtom_tag).data(), static_cast<std::size_t>(frame.nlocal())});
    revision_ = frame.row_revision();
}

void RmsdCV::resolve_tags(std::span<const TagInt> tags) const
{
    // A fresh Frame can have the same row order. Compare every owned tag
    // so a new duplicate outside the selection cannot go unnoticed.
    if (std::ranges::equal(tags, resolved_tags_) && !tags.empty())
        return;
    resolved_tags_.clear();
    std::ranges::fill(rows_, -1);
    const int n = static_cast<int>(tags.size());
    for (int i = 0; i < n; ++i)
    {
        auto it = selection_.find(tags[i]);
        if (it == selection_.end())
            continue;
        int& row = rows_[it->second];
        if (row != -1)
            throw std::invalid_argument("RmsdCV: selected tag occurs twice in current Frame");
        row = i;
    }
    if (std::ranges::find(rows_, -1) != rows_.end())
        throw std::invalid_argument("RmsdCV: all reference tags must be locally owned");
    contiguous_ = true;
    for (std::size_t a = 1; a < rows_.size(); ++a)
    {
        if (rows_[a] != rows_[a - 1] + 1)
        {
            contiguous_ = false;
            break;
        }
    }
    // Only build may grow storage.
    if (tags.size() <= resolved_tags_.capacity())
        resolved_tags_.assign(tags.begin(), tags.end());
}

double RmsdCV::evaluate(const Frame& frame, double* grad) const
{
    const double rmsd = residuals(frame, grad);
    const double n = rows_.size();
    if (grad)
    {
        const double factor = rmsd == 0 ? 0 : 1 / (n * rmsd);
        for (int i : rows_)
        {
            for (int j = 0; j < 3; ++j)
                grad[3 * i + j] *= factor;
        }
    }
    return rmsd;
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one kernel; its lambdas are the batch and scalar loops
double RmsdCV::residuals(const Frame& frame, double* grad, bool packed) const
{
    if (rows_.empty())
        throw std::logic_error("RmsdCV: call build before evaluate");
    if (revision_ != frame.row_revision())
        resolve(frame);
    const auto x = frame.span(kAtom_x);
    const auto y = frame.span(kAtom_y);
    const auto z = frame.span(kAtom_z);
    const auto n = rows_.size();
    const int first = rows_.front();
    const double origin[] = {x[first], y[first], z[first]};
    double center[3]{};
    for (int i : rows_)
    {
        center[0] += x[i] - origin[0];
        center[1] += y[i] - origin[1];
        center[2] += z[i] - origin[2];
    }
    for (double& v : center)
        v /= n;
    // Consecutive selections can stream both geometries by axis. Reordered
    // selections and the tail use the same contractions one site at a time.
    using B = xsimd::batch<double>;
    const auto end = contiguous_ ? n - n % B::size : 0;
    const auto load = [&]<class T>(const auto* data, std::size_t i) {
        if constexpr (std::is_same_v<T, double>)
        {
            return double(data[i]);
        }
        else
        {
            return B::load_unaligned(data + i);
        }
    };
    const auto centered = [&]<class T>(std::size_t a) {
        const auto i = rows_[a];
        return std::array<T, 3>{load.template operator()<T>(x.data(), i) - origin[0] - center[0],
                                load.template operator()<T>(y.data(), i) - origin[1] - center[1],
                                load.template operator()<T>(z.data(), i) - origin[2] - center[2]};
    };
    double c[3][3]{};
    if (reference_norm2_ > 0)
    {
        const auto accumulate = [&]<class T>(T(&cov)[3][3], std::size_t a) {
            const auto p = centered.template operator()<T>(a);
            for (int j = 0; j < 3; ++j)
            {
                const T r = load.template operator()<T>(reference_[j].data(), a);
                for (int k = 0; k < 3; ++k)
                    cov[k][j] += p[k] * r;
            }
        };
        if (end)
        {
            B cov[3][3];
            for (auto& row : cov)
            {
                for (auto& v : row)
                    v = B(0.);
            }
            for (std::size_t a = 0; a < end; a += B::size)
                accumulate(cov, a);
            for (int k = 0; k < 3; ++k)
            {
                for (int j = 0; j < 3; ++j)
                    c[k][j] = xsimd::reduce_add(cov[k][j]);
            }
        }
        for (auto a = end; a < n; ++a)
            accumulate(c, a);
    }
    double rotation[3][3];
    if (!ATV::bias::internal::rmsd_fit(c, rotation))
        throw std::runtime_error("RmsdCV: nonfinite covariance or unconverged rotation");
    if (grad && !packed && n < static_cast<std::size_t>(frame.nlocal()))
        std::fill_n(grad, 3 * frame.nlocal(), 0.0);
    // Direct residual avoids cancellation near rigid fits. Bias evaluators
    // consume selected rows by axis. Public gradients retain Frame row order.
    const auto residual = [&]<class T>(T& sum, std::size_t a) {
        const auto p = centered.template operator()<T>(a);
        T r[3];
        for (int j = 0; j < 3; ++j)
            r[j] = load.template operator()<T>(reference_[j].data(), a);
        for (int j = 0; j < 3; ++j)
        {
            const auto& q = rotation[j];
            const T d = p[j] - (q[0] * r[0] + q[1] * r[1] + q[2] * r[2]);
            sum += d * d;
            if (!grad)
                continue;
            if constexpr (std::is_same_v<T, double>)
            {
                grad[packed ? j * n + a : 3 * rows_[a] + j] = d;
            }
            else
            {
                d.store_unaligned(grad + j * n + a);
            }
        }
    };
    double sum = 0;
    std::size_t a = 0;
    if (end && (packed || !grad))
    {
        B squares(0.);
        for (; a < end; a += B::size)
            residual(squares, a);
        sum = xsimd::reduce_add(squares);
    }
    for (; a < n; ++a)
        residual(sum, a);
    if (!std::isfinite(sum))
        throw std::runtime_error("RmsdCV: nonfinite residual");
    return ATV::bias::internal::rmsd_from_mean_square(sum / n);
}

// At the fitted translation and rotation, stationarity leaves ds/dx_i = residual_i / (N s).
// Fold -dV/ds into that normalization. The net force vanishes, so the first site is a
// valid virial origin. SIMD and scalar sums agree to 1e-10 eV on the dilation pin.
// NOLINTNEXTLINE(readability-function-cognitive-complexity): specialize one scatter for each requested output
void RmsdCV::add_bias(const Frame& f, const double* residual, double rmsd, double scale, md::ForceRows out,
                      MetaF64x6* stress) const
{
    if (rmsd == 0 || scale == 0)
        return;
    const double factor = scale / (rows_.size() * rmsd);
    const auto x = f.span(kAtom_x);
    const auto y = f.span(kAtom_y);
    const auto z = f.span(kAtom_z);
    const int first = rows_.front();
    auto contract = [&]<bool Force, bool Stress> {
        md::Voigt6 virial;
        std::size_t a = 0;
        using B = xsimd::batch<double>;
        const auto n = rows_.size();
        if (contiguous_ && n >= B::size)
        {
            B sums[6];
            if constexpr (Stress)
            {
                for (auto& v : sums)
                    v = B(0.);
            }
            for (; a + B::size <= n; a += B::size)
            {
                const auto i = first + a;
                const auto fx = factor * B::load_unaligned(residual + a);
                const auto fy = factor * B::load_unaligned(residual + n + a);
                const auto fz = factor * B::load_unaligned(residual + 2 * n + a);
                if constexpr (Stress)
                {
                    const auto dx = B::load_unaligned(x.data() + i) - x[first];
                    const auto dy = B::load_unaligned(y.data() + i) - y[first];
                    const auto dz = B::load_unaligned(z.data() + i) - z[first];
                    sums[0] += dx * fx;
                    sums[1] += dy * fy;
                    sums[2] += dz * fz;
                    sums[3] += dx * fy;
                    sums[4] += dx * fz;
                    sums[5] += dy * fz;
                }
                if constexpr (Force)
                {
                    (B::load_unaligned(out.fx + i) + fx).store_unaligned(out.fx + i);
                    (B::load_unaligned(out.fy + i) + fy).store_unaligned(out.fy + i);
                    (B::load_unaligned(out.fz + i) + fz).store_unaligned(out.fz + i);
                }
            }
            if constexpr (Stress)
            {
                for (int j = 0; j < 6; ++j)
                    virial.v[j] = xsimd::reduce_add(sums[j]);
            }
        }
        for (; a < n; ++a)
        {
            const int i = rows_[a];
            const double fx = factor * residual[a];
            const double fy = factor * residual[n + a];
            const double fz = factor * residual[2 * n + a];
            if constexpr (Stress)
                virial.add_pair(x[i] - x[first], y[i] - y[first], z[i] - z[first], fx, fy, fz);
            if constexpr (Force)
            {
                out.fx[i] += fx;
                out.fy[i] += fy;
                out.fz[i] += fz;
            }
        }
        if constexpr (Stress)
            virial.flush_to(*stress);
    };
    if (!stress)
    {
        contract.template operator()<true, false>();
    }
    else if (out.fx)
    {
        contract.template operator()<true, true>();
    }
    else
    {
        contract.template operator()<false, true>();
    }
}

} // namespace ATV::cpu::bias
