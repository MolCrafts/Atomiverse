/// @file cuda/record/density_recorder.cuh
/// @brief DensityRecorder -- header-only electron density grid recorder (an
///        asynchronous consumer of the shared capture buffer) writing one
///        Gaussian cube file per sampled step.
///
/// @see cpu::eval_density_grid (cpu/observe/density.h)
#pragma once

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/observe/density.h"
#include "atomiverse/cuda/asynchronous/async_consumer.cuh"

#ifdef ATV_HAS_HF

#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/record/cube.h"
#include "atomiverse/cpu/units/frame.h"
#include "atomiverse/cuda/scf/scf_evaluator.cuh"

namespace ATV {
namespace cuda {

/// @brief Evaluate and store electron density rho(r) on a uniform grid.
///
/// Registers on a `cuda::Evaluate` driver alongside a
/// `cuda::scf::SCF`; it runs in the `evaluate::Phase::finalize`
/// pass, after the inner `the concrete method (cuda::scf::RHF) private cycle` has converged the density.
///
/// The converged density matrix is no longer carried on `cuda::Frame`; the
/// recorder holds a reference to the `cuda::scf::SCF` and reads the
/// density from its SCF workspace. Register the evaluator borrowed (lvalue
/// `add`) so the reference stays valid for the whole run.
///
/// Each captured step freezes positions [Angstrom] and P; the host consumer
/// evaluates rho(r) on the STO-3G AOs and writes
/// `<prefix>.step-<step>.cube` (a trailing `.cube` on the given path is
/// dropped; missing parent directories are created at build). Z comes from
/// the device frame's atomic_number column.
///
/// @code{.cpp}
/// cuda::scf::SCF scf{n_occ, alpha, tol, max_iter};
/// cuda::Evaluate eval;
/// eval.set_evaluator_ref(scf);                     // borrowed
/// eval.on(evaluate::Phase::finalize).add(
///     DensityRecorder{"out/density", scf, 20, 20, 20});
/// @endcode
class DensityRecorder : public AsyncRecorder {
  public:
    /// @brief Construct an electron-density grid recorder.
    /// @param store_path Output file prefix (one cube file per sampled step).
    /// @param evaluator  SCF evaluator whose converged workspace supplies
    ///                    the density matrix (borrowed -- must outlive this).
    /// @param nx,ny,nz   Grid dimensions.
    /// @param padding    Bounding-box padding [Angstrom].
    /// @param every      Sampling stride in steps.
    DensityRecorder(std::string store_path, const scf::SCF& evaluator, int nx,
                    int ny, int nz, double padding = double(2.0), int every = 1)
        : store_path_(std::move(store_path)), evaluator_(&evaluator), nx_(nx),
          ny_(ny), nz_(nz), every_(every), padding_(padding) {}

    ~DensityRecorder() override = default;
    DensityRecorder(DensityRecorder&&) noexcept = default;
    DensityRecorder& operator=(DensityRecorder&&) noexcept = default;

    std::string name() const override { return "density_recorder"; }
    int frequency() const override { return every_; }
    /// @brief The density pointer is resolved per launch: never graphed.
    bool graph_capturable() const override { return false; }
    /// @brief Positions of the captured step; P is the payload block.
    CaptureColumns capture_columns() const override {
        CaptureColumns c;
        c.positions = true;
        return c;
    }
    std::uint64_t payload_bytes(const BuildContext&) const override {
        const auto nb = static_cast<std::uint64_t>(evaluator_->workspace().n);
        return nb * nb * sizeof(double);
    }

  protected:
    void on_build(const BuildContext& ctx) override {
        n_basis_ = evaluator_->workspace().n;
        if (!ctx.frame.atoms.atomic_number)
            throw std::invalid_argument(
                std::string("cuda::DensityRecorder: device frame has no "
                            "species column; ")
                + atom_field_how_to("atomic_number"));
        auto prefix = std::filesystem::path(store_path_);
        if (prefix.extension() == ".cube")
            prefix.replace_extension();
        if (prefix.has_parent_path())
            std::filesystem::create_directories(prefix.parent_path());
        prefix_ = prefix.string();
    }

    bool can_run(const LaunchContext&) const override {
        return evaluator_->workspace().P != nullptr && n_basis_ > 0;
    }

    const void* payload_source(const LaunchContext&) const override {
        return evaluator_->workspace().P;
    }

    void consume(const CaptureView& v) override {
        const auto na = static_cast<std::size_t>(v.n_atoms);
        species_.assign(v.atomic_number, v.atomic_number + na);
        hx_.assign(v.x, v.x + na);
        hy_.assign(v.y, v.y + na);
        hz_.assign(v.z, v.z + na);
        const auto grid = cpu::eval_density_grid(
            species_, hx_, hy_, hz_, reinterpret_cast<const double*>(v.payload),
            n_basis_, nx_, ny_, nz_, padding_);
        if (grid.empty())
            throw std::runtime_error(
                "cuda::DensityRecorder: atomic numbers / AO count are not "
                "covered by the STO-3G density evaluator");
        cpu::Frame geometry(v.n_atoms);
        auto z_col = geometry.span(kAtom_atomic_number);
        auto gx = geometry.span(kAtom_x);
        auto gy = geometry.span(kAtom_y);
        auto gz = geometry.span(kAtom_z);
        for (std::size_t i = 0; i < na; ++i) {
            z_col[i] = species_[i];
            gx[i] = static_cast<StorageReal>(hx_[i]);
            gy[i] = static_cast<StorageReal>(hy_[i]);
            gz[i] = static_cast<StorageReal>(hz_[i]);
        }
        units::annotate(geometry, "metal"); // positions are Angstrom
        const auto step = std::to_string(v.step);
        cpu::recorder::write_cube(prefix_ + ".step-" + step + ".cube",
                                  "Electron density from Atomiverse",
                                  "rho(r) in e/Bohr^3; step " + step, geometry,
                                  grid);
    }

  private:
    std::string store_path_;
    std::string prefix_; ///< store_path_ without `.cube` (set at build).
    const scf::SCF* evaluator_ =
        nullptr; ///< Borrowed SCF evaluator (density source).
    int nx_, ny_, nz_, every_;
    double padding_;

    int n_basis_ = 0;
    std::vector<int> species_;
    std::vector<double> hx_, hy_, hz_;
};

} // namespace cuda
} // namespace ATV

#endif // ATV_HAS_HF
