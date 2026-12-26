#pragma once

#include "atomiverse/cuda/minimize/cell_relax.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "cuda/minimize/image_flag_helpers.h"

namespace atv_test::minimize {

template <class Cell>
void expect_cell_update(Cell& cell, double x, double z_length) {
    using namespace ATV;
    auto host = edge_atom(1);
    EdgeDevice dev(host);
    dev.set_energy(0);
    cuda::minimizer::internal::Batch batch;
    batch.prepare(false, nullptr);
    cuda::minimizer::internal::State state{};
    ATV_CUDA_CHECK(cudaMemcpy(batch.device, &state, sizeof(state),
                              cudaMemcpyHostToDevice));
    dev.context.opt.batch = &batch;
    // Zero virial and target -1 give a positive strain capped at 1/8.
    cell.bulk_mod = 1;
    cell.max_scale = 0.125;
    cell.build({dev.context, dev.frame});
    cell.launch(dev.at(minimizer::Phase::search_direction));
    cell.launch(dev.at(minimizer::Phase::line_search));
    dev.retrieve(host);
    cell.destroy({dev.context, dev.frame});
    EXPECT_EQ(host.box.length(0), 11.25);
    EXPECT_EQ(host.box.length(1), 11.25);
    EXPECT_EQ(host.box.length(2), z_length);
    EXPECT_EQ(host.span(kAtom_x)[0], x);
    EXPECT_EQ(host.span(kAtom_y)[0], 5.625);
    EXPECT_EQ(host.span(kAtom_z)[0], z_length / 2);
}

} // namespace atv_test::minimize
