/// @file tests/cpu/communication/test_comm_brick.cpp
/// @brief Serial (mpi_size == 1) unit tests of `cpu::comm::CommBrick`
///        (cpu/communication/comm_brick.h): `borders` builds the periodic
///        self-images and their owner map; `forward_comm` / `reverse_comm`
///        move coordinates, forces and packer fields along the same corner
///        cascade. The communicator is obtained from a `cpu::Runtime`, the
///        only way users reach it. No MD run.

#include <gtest/gtest.h>

#include <array>
#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/mat3.h"
#include "atomiverse/cpu/communication/comm.h"
#include "atomiverse/cpu/communication/comm_brick.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/communication/domain_runtime.h"
#include "atomiverse/cpu/component/comm.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/driver/runtime.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace
{

cpu::Frame make_8_atom_cube()
{
    cpu::Frame frame(8);
    int idx = 0;
    for (int ix = 0; ix < 2; ++ix)
    {
        for (int iy = 0; iy < 2; ++iy)
        {
            for (int iz = 0; iz < 2; ++iz)
            {
                frame.span(kAtom_x)[idx] = (static_cast<double>(ix) + 0.5) * 10.0;
                frame.span(kAtom_y)[idx] = (static_cast<double>(iy) + 0.5) * 10.0;
                frame.span(kAtom_z)[idx] = (static_cast<double>(iz) + 0.5) * 10.0;
                frame.span(kAtom_mass)[idx] = 1.0;
                ++idx;
            }
        }
    }
    frame.box = cpu::Box::cubic(20.0);
    return frame;
}

/// One atom at fractional (0.05, 0.05, 0.05) of a 20 Å cell with every
/// tilt set; a 2 Å ghost cutoff gives it its seven corner self-images.
cpu::Frame triclinic_single_atom()
{
    cpu::Frame frame(1);
    Mat3 cell = Mat3::diagonal(20.0, 20.0, 20.0);
    cell(0, 1) = 4.0;
    cell(1, 0) = 2.0;
    cell(0, 2) = -2.0;
    cell(2, 0) = 1.0;
    cell(1, 2) = 3.0;
    cell(2, 1) = -1.0;
    frame.box.set_cell(cell);
    const Vec3 owner = frame.box.to_cartesian({0.05, 0.05, 0.05});
    frame.span(kAtom_x)[0] = owner[0];
    frame.span(kAtom_y)[0] = owner[1];
    frame.span(kAtom_z)[0] = owner[2];
    return frame;
}

/// Serial Runtime bound to `frame`; shut down on scope exit.
struct BoundRuntime
{
    cpu::Runtime backend;
    explicit BoundRuntime(cpu::Frame& frame)
    {
        backend.init();
        backend.set_frame(frame);
    }
    BoundRuntime(const BoundRuntime&) = delete;
    BoundRuntime& operator=(const BoundRuntime&) = delete;
    BoundRuntime(BoundRuntime&&) = delete;
    BoundRuntime& operator=(BoundRuntime&&) = delete;
    ~BoundRuntime() { backend.shutdown(); }
};

/// A bound Runtime whose communicator is set up and has built its borders
/// at `cutoff`.
struct SerialHalo : BoundRuntime
{
    cpu::Comm* comm;
    cpu::LaunchContext ctx;

    SerialHalo(cpu::Frame& frame, double cutoff)
        : BoundRuntime(frame), comm(backend.context().md.comm), ctx{backend.context(), frame, 0, 0}
    {
        comm->set_ghost_cutoff(cutoff);
        comm->setup(ctx);
        comm->borders(ctx);
    }
};

/// EAM-style intermediate values carried by a forward + reverse packer.
struct Field : cpu::ForwardPacker, cpu::ReversePacker
{
    std::array<double, 8> values{};
    [[nodiscard]] int comm_forward() const override { return 1; }
    [[nodiscard]] int comm_reverse() const override { return 1; }
    int pack_forward_comm(int n, const int* list, double* out, int /*pbc_flag*/, const int* /*pbc*/) override
    {
        for (int i = 0; i < n; ++i)
            out[i] = values[list[i]];
        return n;
    }
    void unpack_forward_comm(int n, int first, const double* in) override
    {
        for (int i = 0; i < n; ++i)
            values[first + i] = in[i];
    }
    int pack_reverse_comm(int n, int first, double* out) override
    {
        for (int i = 0; i < n; ++i)
            out[i] = values[first + i];
        return n;
    }
    void unpack_reverse_comm(int n, const int* list, const double* in) override
    {
        for (int i = 0; i < n; ++i)
            values[list[i]] += in[i];
    }
};

/// Forward packer that only counts how often the communicator calls it.
class CountingPacker : public cpu::ForwardPacker
{
  public:
    int n_pack = 0;
    int n_unpack = 0;
    int pack_forward_comm(int n, const int* list, double* buf, int pbc_flag, const int* pbc) override
    {
        (void)n;
        (void)list;
        (void)buf;
        (void)pbc_flag;
        (void)pbc;
        ++n_pack;
        return 0;
    }
    void unpack_forward_comm(int n, int first, const double* buf) override
    {
        (void)n;
        (void)first;
        (void)buf;
        ++n_unpack;
    }
};

} // namespace

// ── borders ──────────────────────────────────────────────────────────────

/// mpi_size == 1: a 6 Å cutoff in a 20 Å box of eight atoms on a 10 Å grid
/// builds 56 periodic images; a zero cutoff builds none.
TEST(CommBrick, BordersBuildsSerialImagesOnlyForPositiveCutoff)
{
    for (double cutoff : {6.0, 0.0})
    {
        SCOPED_TRACE(::testing::Message() << "cutoff " << cutoff);
        auto frame = make_8_atom_cube();
        cpu::Runtime backend;
        backend.init();
        backend.set_frame(frame);
        ASSERT_EQ(backend.context().mpi_size, 1);
        cpu::Comm* comm = backend.context().md.comm;
        ASSERT_NE(comm, nullptr);
        comm->set_ghost_cutoff(cutoff);
        cpu::LaunchContext lctx{backend.context(), frame, 0, 0};
        comm->setup(lctx);
        comm->borders(lctx);
        ASSERT_NE(backend.context().md.dd, nullptr);
        EXPECT_EQ(frame.nghost(), cutoff > 0.0 ? 56 : 0);
        backend.shutdown();
    }
}

/// Corner ghosts are copies of earlier swaps' ghosts: the owner map must
/// resolve those chains to the owned row with the same tag, at a lattice
/// vector from it. No halo, no map.
TEST(CommBrick, BordersMapsEveryImageToItsOwnedRow)
{
    auto frame = make_8_atom_cube();
    for (int i = 0; i < 8; ++i)
        frame.span(kAtom_tag)[i] = 101 + i;
    SerialHalo halo(frame, 6.0);
    const auto& md = halo.backend.context().md;
    ASSERT_EQ(frame.nghost(), 56);
    ASSERT_NE(md.image_owner, nullptr);
    ASSERT_EQ(md.image_owner_rows, frame.n_total());
    for (int r = 0; r < frame.n_total(); ++r)
    {
        const int o = md.image_owner[r];
        ASSERT_GE(o, 0);
        ASSERT_LT(o, frame.nlocal()) << "row " << r;
        if (r < frame.nlocal())
        {
            EXPECT_EQ(o, r);
        }
        EXPECT_EQ(frame.span(kAtom_tag)[r], frame.span(kAtom_tag)[o]);
        for (const auto axis : {kAtom_x, kAtom_y, kAtom_z})
        {
            const double d = (frame.span(axis)[r] - frame.span(axis)[o]) / 20.0;
            EXPECT_NEAR(d, std::nearbyint(d), 1e-12) << "row " << r;
        }
    }
    halo.comm->set_ghost_cutoff(0.0);
    halo.comm->borders(halo.ctx);
    EXPECT_EQ(md.image_owner, nullptr) << "no halo, no map";
}

/// The seven corner self-images of one atom in a general cell, each at a
/// distinct lattice shift in {0, 1}^3; removing the tilt keeps all seven.
TEST(CommBrick, BordersBuildsCornerSelfImagesInTriclinicCell)
{
    auto frame = triclinic_single_atom();
    SerialHalo halo(frame, 2.0);
    ASSERT_EQ(frame.nlocal(), 1);
    ASSERT_EQ(frame.nghost(), 7);
    unsigned images = 0;
    for (int i = 1; i < 8; ++i)
    {
        const Vec3 fractional =
            frame.box.to_fractional({frame.span(kAtom_x)[i], frame.span(kAtom_y)[i], frame.span(kAtom_z)[i]});
        int mask = 0;
        for (int d = 0; d < 3; ++d)
        {
            const int shift = static_cast<int>(std::lround(fractional[d] - 0.05));
            ASSERT_TRUE(shift == 0 || shift == 1);
            EXPECT_NEAR(fractional[d], 0.05 + shift, 1e-13);
            mask |= shift << d;
        }
        images |= 1u << mask;
    }
    EXPECT_EQ(images, 0xfeu);

    // Removing tilt preserves the periodic-image transport contract.
    frame.box = cpu::Box::cubic(20.0);
    halo.backend.context().md.dd->compute_sublo_subhi(frame.box);
    halo.comm->borders(halo.ctx);
    EXPECT_EQ(frame.nghost(), 7);
}

// ── forward_comm ─────────────────────────────────────────────────────────

TEST(CommBrick, ForwardCommMovesTriclinicImagesWithTheirOwner)
{
    auto frame = triclinic_single_atom();
    SerialHalo halo(frame, 2.0);
    ASSERT_EQ(frame.nghost(), 7);
    frame.span(kAtom_x)[0] += 0.125;
    halo.comm->forward_comm(halo.ctx);
    for (int i = 1; i < 8; ++i)
    {
        const Vec3 delta{frame.span(kAtom_x)[i] - frame.span(kAtom_x)[0],
                         frame.span(kAtom_y)[i] - frame.span(kAtom_y)[0],
                         frame.span(kAtom_z)[i] - frame.span(kAtom_z)[0]};
        const Vec3 fractional = frame.box.to_fractional(delta);
        for (int d = 0; d < 3; ++d)
            EXPECT_NEAR(fractional[d], std::nearbyint(fractional[d]), 1e-13);
    }
}

/// EAM-style intermediate values traverse the same corner cascade.
TEST(CommBrick, ForwardCommOfPackerCopiesOwnerValueToEveryImage)
{
    auto frame = triclinic_single_atom();
    SerialHalo halo(frame, 2.0);
    ASSERT_EQ(frame.nghost(), 7);
    Field field;
    field.values[0] = 3.5;
    halo.comm->forward_comm(field);
    for (double value : field.values)
        EXPECT_DOUBLE_EQ(value, 3.5);
}

/// The communicator `DomainRuntime::allocate` installs on a single rank has
/// no swaps before `setup` / `borders`: the packer is never called.
TEST(CommBrick, ForwardCommOfPackerIsNoOpWithoutSwaps)
{
    cpu::Context ctx;
    cpu::communication::DomainRuntime domain;
    domain.allocate(ctx);
    ASSERT_NE(ctx.md.comm, nullptr);
    CountingPacker packer;
    ctx.md.comm->forward_comm(packer);
    EXPECT_EQ(packer.n_pack, 0);
    EXPECT_EQ(packer.n_unpack, 0);
}

// ── reverse_comm ─────────────────────────────────────────────────────────

TEST(CommBrick, ReverseCommFoldsEveryImageForceOntoOwner)
{
    auto frame = triclinic_single_atom();
    SerialHalo halo(frame, 2.0);
    ASSERT_EQ(frame.nghost(), 7);
    for (int i = 1; i < 8; ++i)
        frame.span(kAtom_fx)[i] = 1.0;
    frame.span(kAtom_fx)[0] = 0.0;
    halo.comm->reverse_comm(halo.ctx);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_fx)[0], 7.0);
}

TEST(CommBrick, ReverseCommOfPackerFoldsEveryImageValueOntoOwner)
{
    auto frame = triclinic_single_atom();
    SerialHalo halo(frame, 2.0);
    ASSERT_EQ(frame.nghost(), 7);
    Field field;
    field.values.fill(1.0);
    field.values[0] = 0.0;
    halo.comm->reverse_comm(field);
    EXPECT_DOUBLE_EQ(field.values[0], 7.0);
}
