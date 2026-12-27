#include "atomiverse/cuda/observe/esp_charges.cuh"
#include "atomiverse/cuda/observe/resp_charges.cuh"
#include "cpu/observe/resp_charges_helpers.h"

using ATV::cuda::RESPCharges;

TEST(RESPCharges, ConstructorRejectsInvalidWeights) {
    check_ConstructorRejectsInvalidWeights<RESPCharges>();
}

TEST(RESPCharges,
     FitPotentialSolvesHyperbolicStationarityWithHydrogenExemption) {
    check_FitPotentialSolvesHyperbolicStationarityWithHydrogenExemption<
        RESPCharges>();
}

TEST(RESPCharges, FitPotentialPreservesIonChargeAcrossFrameUnits) {
    check_FitPotentialPreservesIonChargeAcrossFrameUnits<RESPCharges>();
}

TEST(RESPCharges, FitPotentialUsesUnrestrainedMinimumNorm) {
    check_FitPotentialUsesUnrestrainedMinimumNorm<RESPCharges,
                                                  ATV::cuda::MKCharges>();
}

TEST(RESPCharges, FitPotentialRejectsInvalidInputs) {
    check_FitPotentialRejectsInvalidInputs<RESPCharges>();
}

TEST(RESPCharges, FitPotentialReportsSingularExemptSites) {
    check_FitPotentialReportsSingularExemptSites<RESPCharges>();
}

TEST(RESPCharges, FitPotentialReportsIterationLimit) {
    check_FitPotentialReportsIterationLimit<RESPCharges>();
}
