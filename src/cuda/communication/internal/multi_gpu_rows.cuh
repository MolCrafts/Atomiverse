/// @file cuda/communication/internal/multi_gpu_rows.cuh
/// @brief Row bookkeeping shared by the halo, the migration and the setup of
///        MultiGpu: the device count words of a subdomain, the layout of a
///        transfer blob, and the row selections.
#pragma once

#include "atomiverse/cuda/frame/frame.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/types.cuh"
#include <atomiverse/cuda/device/compat/cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ATV::cuda::md::internal
{

constexpr int kBlock = 256;
inline int blocks_for(long long n) { return n > 0 ? static_cast<int>((n + kBlock - 1) / kBlock) : 1; }
// Column segments start on the widest element of a row: the FP64 force words
// are 16 byte aligned.
inline std::size_t align_segment(std::size_t bytes)
{
    static_assert(alignof(fixed_t) <= 16);
    return (bytes + 15) & ~static_cast<std::size_t>(15);
}
constexpr std::size_t kHeaderBytes = 16; // live row count, padded

// Device count words of one subdomain (MultiGpu::counts_).
constexpr int kOwned = 0; // owned rows [0, owned)
constexpr int kAll = 1;   // owned + ghost rows
constexpr int kSend = 2;  // kSend + axis: sendable rows at that axis' start
constexpr int kKeep = 5;  // migration: owned rows that stay
constexpr int kCountWords = 8;

// A reserve a transfer or a subdomain outgrew: freezes the run.
__device__ inline void raise_reserve_fault(ForceFault* fault, long long required)
{
    if (fault == nullptr)
        return;
    atomicMax(&fault->required, required);
    atomicOr(&fault->kinds, ForceFault::kDomainReserve);
}

__device__ inline int header_rows(const char* blob) { return *reinterpret_cast<const int*>(blob); }

// Select rows below the axis' sendable snapshot within cutoff of a subdomain
// boundary along the axis. mode 0: near the low boundary, 1: near the high
// one, 2: near EITHER, sent once (both face-neighbors are the same GPU,
// dims == 2: one raw-position ghost serves every periodic image under the
// min-image force kernels, so a second copy would double its force).
// Selection reads the primary (force-path) coordinate.
struct NearFace
{
    const pos_t* coordinate;
    const int* sendable;
    double low, high, cutoff;
    int mode;
    __device__ bool operator()(int i) const
    {
        if (i >= *sendable)
            return false;
        const pos_t q = coordinate[i];
        const bool near_low = q < low + cutoff;
        const bool near_high = q > high - cutoff;
        return mode == 0 ? near_low : mode == 1 ? near_high : near_low || near_high;
    }
};

struct OwnerIs
{
    const int* owner;
    int slot;
    __device__ bool operator()(int i) const { return owner[i] == slot; }
};
// Leavers inside the kept prefix: the rows a tail keeper fills.
struct HoleOf
{
    const int* owner;
    const int* c;
    int slot;
    __device__ bool operator()(int i) const { return i < c[kKeep] && owner[i] != slot; }
};
// Keepers past the kept prefix: they move into the holes.
struct FillerOf
{
    const int* owner;
    const int* c;
    int slot;
    __device__ bool operator()(int i) const { return i >= c[kKeep] && i < c[kOwned] && owner[i] == slot; }
};

// Every per-atom column migration moves (null: absent in this build).
struct MigCols
{
    pos_t *x, *y, *z, *xc, *yc, *zc;
    mixed_t *vx, *vy, *vz, *mass;
    fixed_t *fx, *fy, *fz;
    force_t* charge;
    int* type;
    std::int64_t* tag;
    ImageInt* image;
    int *num_bond, *bond_type, *num_angle, *angle_type, *num_dihedral, *dihedral_type, *nspecial;
    std::int64_t *bond_atom, *angle_atom, *dihedral_atom, *special;
    int MB, MA, MD, MS;
};

inline MigCols columns_of(const cuda::Frame& f)
{
    const auto& a = f.atoms;
    return MigCols{a.x,
                   a.y,
                   a.z,
                   a.x_corr,
                   a.y_corr,
                   a.z_corr,
                   a.vx,
                   a.vy,
                   a.vz,
                   a.mass,
                   a.fx,
                   a.fy,
                   a.fz,
                   a.charge,
                   a.type,
                   a.tag,
                   a.image,
                   a.num_bond,
                   a.bond_type,
                   a.num_angle,
                   a.angle_type,
                   a.num_dihedral,
                   a.dihedral_type,
                   a.nspecial,
                   a.bond_atom,
                   a.angle_atom,
                   a.dihedral_atom,
                   a.special,
                   a.bond_per_atom,
                   a.angle_per_atom,
                   a.dihedral_per_atom,
                   a.maxspecial};
}

// X(column, pointer, width) over every migrated column.
#define ATV_MIG_COLUMNS(X, c)                                                                                          \
    X(0, (c).x, 1)                                                                                                     \
    X(1, (c).y, 1)                                                                                                     \
    X(2, (c).z, 1)                                                                                                     \
    X(3, (c).xc, 1)                                                                                                    \
    X(4, (c).yc, 1)                                                                                                    \
    X(5, (c).zc, 1)                                                                                                    \
    X(6, (c).vx, 1)                                                                                                    \
    X(7, (c).vy, 1)                                                                                                    \
    X(8, (c).vz, 1)                                                                                                    \
    X(9, (c).mass, 1)                                                                                                  \
    X(10, (c).fx, 1)                                                                                                   \
    X(11, (c).fy, 1)                                                                                                   \
    X(12, (c).fz, 1)                                                                                                   \
    X(13, (c).charge, 1)                                                                                               \
    X(14, (c).type, 1)                                                                                                 \
    X(15, (c).tag, 1)                                                                                                  \
    X(16, (c).image, 3)                                                                                                \
    X(17, (c).num_bond, 1)                                                                                             \
    X(18, (c).bond_atom, (c).MB)                                                                                       \
    X(19, (c).bond_type, (c).MB)                                                                                       \
    X(20, (c).num_angle, 1)                                                                                            \
    X(21, (c).angle_atom, 2 * (c).MA)                                                                                  \
    X(22, (c).angle_type, (c).MA)                                                                                      \
    X(23, (c).num_dihedral, 1)                                                                                         \
    X(24, (c).dihedral_atom, 3 * (c).MD)                                                                               \
    X(25, (c).dihedral_type, (c).MD)                                                                                   \
    X(26, (c).nspecial, 3)                                                                                             \
    X(27, (c).special, (c).MS)
constexpr int kMigColumns = 28;

// Byte offset of each column segment in a migration blob of `rows` rows.
struct MigLayout
{
    int rows = 0;
    std::size_t offset[kMigColumns] = {};
    std::size_t bytes = 0;
};

inline MigLayout migration_layout(const MigCols& c, int rows)
{
    MigLayout layout;
    layout.rows = rows;
    std::size_t at = kHeaderBytes;
    auto add = [&](int column, const auto* p, int width) {
        layout.offset[column] = at;
        if (p != nullptr && width > 0)
            at += align_segment(static_cast<std::size_t>(rows) * width * sizeof(*p));
    };
#define ATV_MIG_ADD(i, p, w) add(i, p, w);
    ATV_MIG_COLUMNS(ATV_MIG_ADD, c)
#undef ATV_MIG_ADD
    layout.bytes = at;
    return layout;
}

} // namespace ATV::cuda::md::internal
