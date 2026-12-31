#pragma once

#ifdef ATV_GPU_HIP
#include <atomiverse/cuda/device/conditional_graph.cuh>
#include <cstddef>
#include <hip/hip_runtime.h>
#include <tuple>
#include <type_traits>
#include <utility>

#define cudaDevAttrCooperativeLaunch hipDeviceAttributeCooperativeLaunch
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceProp hipDeviceProp_t
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled
#define cudaError_t hipError_t
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaEventQuery hipEventQuery
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEvent_t hipEvent_t
#define cudaFree hipFree
#define cudaFreeHost hipHostFree
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaGetErrorString hipGetErrorString
#define cudaGetLastError hipGetLastError
#define cudaGraphAddChildGraphNode hipGraphAddChildGraphNode
#define cudaGraphAddKernelNode hipGraphAddKernelNode
#define cudaGraphCreate hipGraphCreate
#define cudaGraphEventRecordNodeGetEvent hipGraphEventRecordNodeGetEvent
#define cudaGraphExecEventRecordNodeSetEvent hipGraphExecEventRecordNodeSetEvent
#define cudaGraphExec_t hipGraphExec_t
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphGetRootNodes hipGraphGetRootNodes
#define cudaGraphKernelNodeGetParams hipGraphKernelNodeGetParams
#define cudaGraphNodeGetType hipGraphNodeGetType
#define cudaGraphNodeType hipGraphNodeType
#define cudaGraphNodeTypeEmpty hipGraphNodeTypeEmpty
#define cudaGraphNodeTypeEventRecord hipGraphNodeTypeEventRecord
#define cudaGraphNodeTypeMemAlloc hipGraphNodeTypeMemAlloc
#define cudaGraphNodeTypeMemFree hipGraphNodeTypeMemFree
#define cudaGraphNode_t hipGraphNode_t
#define cudaGraph_t hipGraph_t
#define cudaHostAlloc hipHostMalloc
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaKernelNodeParams hipKernelNodeParams
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaMalloc hipMalloc
#define cudaMallocHost hipHostMalloc
#define cudaMallocManaged hipMallocManaged
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpy2D hipMemcpy2D
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyPeer hipMemcpyPeer
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaProfilerStart hipProfilerStart
#define cudaProfilerStop hipProfilerStop
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaSetDevice hipSetDevice
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamBeginCaptureToGraph hipStreamBeginCaptureToGraph
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamDefault hipStreamDefault
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamPerThread hipStreamPerThread
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSetCaptureDependencies hipStreamSetCaptureDependencies
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStream_t hipStream_t
#define cudaSuccess hipSuccess

// The CUDA API level these headers stand in for: 12.4 added the graph calls in use.
#define CUDART_VERSION 12040

// The types of the arguments are needed to keep them for a replay.
template <class... Args>
hipError_t cudaLaunchCooperativeKernel(void (*kernel)(Args...), unsigned blocks, unsigned threads, void** args,
                                       std::size_t dynamic_shared, hipStream_t stream)
{
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        std::tuple<std::remove_cv_t<Args>...> values{*static_cast<const Args*>(args[I])...};
        return ATV::cuda::graph_capture::submit_or_record(stream, [=](hipStream_t target) mutable {
            void* pointers[] = {static_cast<void*>(&std::get<I>(values))...};
            return hipLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), dim3(blocks), dim3(threads),
                                              pointers, dynamic_shared, target);
        });
    }(std::index_sequence_for<Args...>{});
}

// The edge data of the CUDA signatures; HIP graphs have none.
inline hipError_t cudaStreamGetCaptureInfo(hipStream_t stream, hipStreamCaptureStatus* status,
                                           unsigned long long* id = nullptr, hipGraph_t* graph = nullptr,
                                           const hipGraphNode_t** dependencies = nullptr,
                                           std::nullptr_t /*edges*/ = nullptr, std::size_t* count = nullptr)
{
    return hipStreamGetCaptureInfo_v2(stream, status, id, graph, dependencies, count);
}
inline hipError_t cudaStreamUpdateCaptureDependencies(hipStream_t stream, hipGraphNode_t* dependencies,
                                                      std::nullptr_t /*edges*/, std::size_t count, unsigned flags)
{
    return hipStreamUpdateCaptureDependencies(stream, dependencies, count, flags);
}

// A plain HIP record leaves no node in a capture; the external one adds it here.
inline constexpr unsigned cudaEventRecordExternal = 1;
inline hipError_t cudaEventRecordWithFlags(hipEvent_t event, hipStream_t stream, unsigned flags)
{
    hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
    hipGraph_t graph = nullptr;
    const hipGraphNode_t* tails = nullptr;
    std::size_t count = 0;
    hipError_t code = cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &tails, nullptr, &count);
    if (code != hipSuccess)
        return code;
    if (status != hipStreamCaptureStatusActive || flags != cudaEventRecordExternal)
        return hipEventRecord(event, stream);
    hipGraphNode_t node = nullptr;
    code = hipGraphAddEventRecordNode(&node, graph, tails, count, event);
    if (code != hipSuccess)
        return code;
    return hipStreamUpdateCaptureDependencies(stream, &node, 1, hipStreamSetCaptureDependencies);
}

template <class T>
inline hipError_t cudaHostGetDevicePointer(T** device, void* host, unsigned flags)
{
    return hipHostGetDevicePointer(reinterpret_cast<void**>(device), host, flags);
}
#else
#include <cuda_runtime.h>
#endif
