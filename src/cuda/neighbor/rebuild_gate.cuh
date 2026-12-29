#pragma once

// Keep the conditional-node CUDA kernel signatures and bodies unchanged.
#ifdef ATV_GPU_HIP
#define ATV_REBUILD_GATE_PARAM , const int* rebuild_gate
#define ATV_REBUILD_GATE_DEFAULT , const int* rebuild_gate = nullptr
#define ATV_REBUILD_GATE_ARG , rebuild_gate
#define ATV_REBUILD_GATE_RETURN                                                                                        \
    if (rebuild_gate != nullptr && *rebuild_gate == 0)                                                                 \
    return
#else
#define ATV_REBUILD_GATE_PARAM
#define ATV_REBUILD_GATE_DEFAULT
#define ATV_REBUILD_GATE_ARG
#define ATV_REBUILD_GATE_RETURN
#endif
