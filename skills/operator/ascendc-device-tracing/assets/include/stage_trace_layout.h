// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#ifndef STAGE_TRACE_LAYOUT_H
#define STAGE_TRACE_LAYOUT_H
#include <cstdint>
#ifndef STAGE_TRACE_ENABLED
#define STAGE_TRACE_ENABLED 0
#endif
#ifndef STAGE_TRACE_EVENTS_PER_LANE
#define STAGE_TRACE_EVENTS_PER_LANE 256
#endif
#if defined(__CCE_AICORE__)
#define STAGE_TRACE_HD __aicore__
#define STAGE_TRACE_CHAR __gm__
#else
#define STAGE_TRACE_HD
#define STAGE_TRACE_CHAR
#endif
namespace StageTrace {
constexpr uint64_t MAGIC = 0x3130454341525453ULL;
constexpr uint64_t VERSION = 1;
constexpr uint64_t MIN_CAPACITY = 2;
constexpr uint64_t MAX_CAPACITY = UINT32_MAX;
static_assert(STAGE_TRACE_EVENTS_PER_LANE >= MIN_CAPACITY && STAGE_TRACE_EVENTS_PER_LANE <= MAX_CAPACITY,
    "STAGE_TRACE_EVENTS_PER_LANE must fit uint32_t and allow both kernel events");
constexpr uint64_t CAPACITY = STAGE_TRACE_EVENTS_PER_LANE;
constexpr uint64_t HEADER_WORDS = 16;
constexpr uint64_t RECORD_WORDS = 4;
constexpr uint64_t HEADER_BYTES = HEADER_WORDS * 8;
constexpr uint64_t RECORD_BYTES = RECORD_WORDS * 8;
constexpr uint64_t ALIGNMENT = 512;
STAGE_TRACE_HD constexpr uint64_t Align(uint64_t n) { return (n + (ALIGNMENT - 1)) / ALIGNMENT * ALIGNMENT; }
STAGE_TRACE_HD constexpr uint64_t LaneBytes(uint64_t capacity)
{
    return Align(HEADER_BYTES + capacity * RECORD_BYTES);
}
constexpr uint64_t LANE_BYTES = LaneBytes(CAPACITY);
#if !defined(__CCE_AICORE__)
inline bool ValidLaneSize(uint64_t stride, uint64_t capacity, uint64_t count, uint64_t bytesAvailable)
{
    return capacity >= MIN_CAPACITY && capacity <= MAX_CAPACITY && count <= capacity &&
           stride == LaneBytes(capacity) && stride <= bytesAvailable;
}
#endif
STAGE_TRACE_HD constexpr uint64_t LabelHash(const STAGE_TRACE_CHAR char* text)
{
    uint64_t hash = 14695981039346656037ULL;
    for (; *text; ++text) hash = (hash ^ static_cast<unsigned char>(*text)) * 1099511628211ULL;
    return hash;
}
// The argument is the operator's USER allocation, excluding the SDK system area.
STAGE_TRACE_HD constexpr uint64_t UserBytes(uint64_t original, uint64_t cubeCores)
{
    return STAGE_TRACE_ENABLED ? Align(original) + 3 * cubeCores * LANE_BYTES : original;
}

#if !defined(__CCE_AICORE__)
inline bool TryWorkspaceBytes(uint64_t system, uint64_t original, uint32_t cubeCores, uint64_t& total)
{
    const uint64_t available = UINT64_MAX - system;
    if (!STAGE_TRACE_ENABLED) {
        if (original > available) return false;
        total = system + original;
        return true;
    }
    if (original > UINT64_MAX - (ALIGNMENT - 1)) return false;
    const uint64_t aligned = Align(original);
    if (aligned > available || 3ULL * cubeCores > (available - aligned) / LANE_BYTES) return false;
    total = system + UserBytes(original, cubeCores);
    return true;
}
#endif
}
#define STAGE_TRACE_USER_BYTES(original, cores) ::StageTrace::UserBytes((original), (cores))
#endif
