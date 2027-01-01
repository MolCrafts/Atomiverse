/// @file cpu/observe/rdf.cpp
/// @brief CPU async RDF observer — streams each snapshot into the molpy
/// g(r) accumulator (bounded memory; all binning + normalization in molpy).

#include "atomiverse/cpu/observe/rdf.h"

#include <stdexcept>

namespace ATV
{

RDF::RDF(double r_max, int n_bins, int freq)
    : freq_(freq), acc_(cpu::compute::RDF{n_bins, r_max, /*r_min=*/0.0}.accumulator())
{
}

void RDF::on_snapshot(const cpu::FrameSnapshot& snap)
{
    const int n = snap.n_owned;
    if (n < 2)
        throw std::invalid_argument("a pair distribution needs two atoms");
    gate_.require(n);

    cpu::pack_blocked(scratch_, snap.x, snap.y, snap.z, n);
    acc_.push(scratch_, cpu::cell_matrix(snap.box));
    ++n_frames_;
}

void RDF::finalize()
{
    outcome_.evaluate("rdf", [this] {
        if (n_frames_ == 0)
            throw std::runtime_error("RDF: the run captured no frame");
        // All binning + shell-volume normalization happened in molpy.
        const cpu::compute::RDFResult result = acc_.finish();
        gr_ = result.rdf;
        bin_centers_ = result.bin_centers;
    });
}

} // namespace ATV
