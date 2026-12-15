// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#ifndef STAGE_TRACE_HOST_H
#define STAGE_TRACE_HOST_H
#include "stage_trace_layout.h"
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <acl/acl_rt.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>
#include <unistd.h>
namespace StageTrace {
struct Pending { at::Tensor tensor; aclrtStream stream; std::string op; uint64_t sequence; };
inline std::vector<Pending>& PendingList() { static std::vector<Pending> list; return list; }
inline std::mutex& Mutex() { static std::mutex mutex; return mutex; }
inline void Capture(const at::Tensor& workspace, aclrtStream stream, const char* op)
{
    if (!std::getenv("STAGE_TRACE_DIR") || !workspace.defined()) return;
    TORCH_CHECK(op && *op && !std::strchr(op, '/') && !std::strchr(op, '\\'),
        "stage trace requires an operator name without path separators");
    TORCH_CHECK(workspace.scalar_type() == at::kByte && workspace.is_contiguous(),
        "stage trace workspace must be a contiguous byte tensor");
    const char* filter = std::getenv("STAGE_TRACE_OP");
    if (filter && *filter && !std::strstr(op, filter)) return;
    const char* limit = std::getenv("STAGE_TRACE_MAX_LAUNCHES");
    const uint64_t maximum = limit ? std::strtoull(limit, nullptr, 10) : 8;
    std::lock_guard<std::mutex> lock(Mutex());
    static uint64_t sequence = 0;
    if (sequence >= maximum) return;
    // Keeping this tensor alive prevents the allocator from reusing the records before flush.
    PendingList().push_back({workspace, stream, op, sequence++});
}
inline int64_t Flush()
{
    const char* directory = std::getenv("STAGE_TRACE_DIR");
    TORCH_CHECK(directory, "Ascend stage trace is not active");
    std::vector<Pending> pending;
    { std::lock_guard<std::mutex> lock(Mutex()); pending.swap(PendingList()); }
    int64_t lanes = 0;
    for (const auto& item : pending) {
        c10::OptionalDeviceGuard guard(item.tensor.device());
        TORCH_CHECK(aclrtSynchronizeStream(item.stream) == 0, "Ascend stage trace stream synchronize failed");
        const auto cpu = item.tensor.cpu().contiguous();
        const auto* bytes = cpu.data_ptr<uint8_t>();
        const uint64_t length = cpu.numel();
        const char* rankEnv = std::getenv("RANK");
        const uint64_t rank = rankEnv ? std::strtoull(rankEnv, nullptr, 10) : 0;
        const std::string path = std::string(directory) + "/rank" + std::to_string(rank) +
            "_pid" + std::to_string(getpid()) + "_dev" + std::to_string(item.tensor.device().index()) +
            "_launch" + std::to_string(item.sequence) + "_" + item.op + ".bin";
        std::ofstream file;
        for (uint64_t pos = 0; pos + HEADER_BYTES <= length; pos += 8) {
            uint64_t h[HEADER_WORDS];
            std::memcpy(h, bytes + pos, HEADER_BYTES);
            if (h[0] != MAGIC || h[1] != VERSION || !ValidLaneSize(h[2], h[3], h[4], length - pos) ||
                h[6] < 1 || h[6] > 2 || h[11] > UINT32_MAX ||
                h[7] >= (h[6] == 1 ? h[11] : 2 * h[11]) ||
                h[12] != (h[6] == 1 ? h[7] : h[11] + h[7]) ||
                h[13] != RECORD_BYTES || h[14] != HEADER_BYTES ||
                h[15] != (MAGIC ^ h[4] ^ h[8] ^ h[12])) continue;
            if (!file.is_open()) { file.open(path, std::ios::binary); TORCH_CHECK(file, "Cannot write ", path); }
            // Save only headers and valid trace records, never the operator's workspace contents.
            file.write(reinterpret_cast<const char*>(bytes + pos), HEADER_BYTES + h[4] * RECORD_BYTES);
            TORCH_CHECK(file, "Cannot write ", path);
            ++lanes;
            pos += h[2] - 8;
        }
    }
    return lanes;
}
}
#endif
