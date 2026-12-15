// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under the CANN Open Software License Agreement Version 2.0.
#ifndef STAGE_TRACE_DEVICE_H
#define STAGE_TRACE_DEVICE_H
#include "stage_trace_layout.h"
#if STAGE_TRACE_ENABLED
#include "kernel_operator.h"
namespace StageTrace {
class Recorder;
#if defined(SPLIT_CORE_CUBE)
__BLOCK_LOCAL__ __inline__ Recorder* cubeRecorder;
#define STAGE_TRACE_RECORDER ::StageTrace::cubeRecorder
#elif defined(SPLIT_CORE_VEC)
__BLOCK_LOCAL__ __inline__ Recorder* vectorRecorder;
#define STAGE_TRACE_RECORDER ::StageTrace::vectorRecorder
#else
__BLOCK_LOCAL__ __inline__ Recorder* recorder;
#define STAGE_TRACE_RECORDER ::StageTrace::recorder
#endif
class Recorder {
public:
    __aicore__ inline void Init(__gm__ uint8_t* user, uint64_t original, uint32_t cores)
    {
        count_ = 0; dropped_ = 0;
        entry_ = AscendC::GetSystemCycle();
        original_ = original; cores_ = cores;
        block_ = AscendC::GetBlockIdx();
        kind_ = g_coreType == AscendC::AIC ? 1 : 2;
        slot_ = kind_ == 1 ? block_ : cores + block_;
        const uint64_t blockLimit = kind_ == 1 ? cores : 2ULL * cores;
        valid_ = user != nullptr && block_ < blockLimit;
        if (valid_) {
            dst_ = user + Align(original) + slot_ * LANE_BYTES;
            records_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(dst_));
            Append(LabelHash("kernel"), 0, 0);
        }
        STAGE_TRACE_RECORDER = this;
    }
    __aicore__ inline void Record(uint64_t label, uint64_t phase, uint64_t index)
    {
        if (!valid_) return;
        // Keep the final entry available for the automatic kernel END.
        if (count_ >= CAPACITY - 1) { ++dropped_; return; }
        Append(label, phase, index);
    }
    __aicore__ inline void Finish()
    {
        if (!valid_) { STAGE_TRACE_RECORDER = nullptr; return; }
        Append(LabelHash("kernel"), 1, 0);
        AscendC::GlobalTensor<uint64_t> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(dst_));
        // Records use each lane's independent GM area; do not reserve a large
        // local array that can conflict with a high-level Matmul resource plan.
        // No pipeline barrier at probes; publish/flush outside the measured interval.
        out(0) = MAGIC; out(1) = VERSION; out(2) = LANE_BYTES; out(3) = CAPACITY;
        out(4) = count_; out(5) = dropped_; out(6) = kind_; out(7) = block_;
        out(8) = entry_;
#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510
        out(9) = 1000000000ULL;
#else
        out(9) = 50000000ULL;
#endif
        out(10) = original_; out(11) = cores_; out(12) = slot_;
        out(13) = RECORD_BYTES; out(14) = HEADER_BYTES;
        out(15) = MAGIC ^ count_ ^ entry_ ^ slot_;
        AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(out);
        STAGE_TRACE_RECORDER = nullptr;
    }
private:
    __aicore__ inline void Append(uint64_t label, uint64_t phase, uint64_t index)
    {
        const uint64_t now = AscendC::GetSystemCycle();
        const uint64_t pos = count_++ * RECORD_WORDS;
        records_(HEADER_WORDS + pos) = now;
        records_(HEADER_WORDS + pos + 1) = label;
        records_(HEADER_WORDS + pos + 2) = phase;
        records_(HEADER_WORDS + pos + 3) = index;
    }
    AscendC::GlobalTensor<uint64_t> records_;
    uint64_t count_, dropped_, entry_, original_, cores_, block_, kind_, slot_;
    bool valid_;
    __gm__ uint8_t* dst_;
};
__aicore__ inline uint64_t Index() { return 0; }
__aicore__ inline uint64_t Index(uint64_t value) { return value; }
__aicore__ inline void Record(uint64_t label, uint64_t phase, uint64_t index)
{
    if (STAGE_TRACE_RECORDER != nullptr) STAGE_TRACE_RECORDER->Record(label, phase, index);
}
}
#define STAGE_TRACE_INIT(workspace, bytes, cores) \
    ::StageTrace::Recorder stageTraceRecorder; \
    stageTraceRecorder.Init(AscendC::GetUserWorkspace((workspace)), (bytes), (cores))
#define STAGE_TRACE_FINISH() stageTraceRecorder.Finish()
#define STAGE_TRACE_POINT(label, phase, index) do { \
    constexpr uint64_t stageTraceLabel = ::StageTrace::LabelHash(label); \
    ::StageTrace::Record(stageTraceLabel, phase, index); } while (0)
#define STAGE_TRACE_BEGIN(label, ...) STAGE_TRACE_POINT(label, 0, ::StageTrace::Index(__VA_ARGS__))
#define STAGE_TRACE_END(label, ...) STAGE_TRACE_POINT(label, 1, ::StageTrace::Index(__VA_ARGS__))
// Opt-in completion fences; ordinary probes never alter operator synchronization.
#define STAGE_TRACE_BEGIN_SYNC(label, ...) do { AscendC::PipeBarrier<PIPE_ALL>(); STAGE_TRACE_BEGIN(label, ##__VA_ARGS__); } while (0)
#define STAGE_TRACE_END_SYNC(label, ...) do { AscendC::PipeBarrier<PIPE_ALL>(); STAGE_TRACE_END(label, ##__VA_ARGS__); } while (0)
#else
#define STAGE_TRACE_INIT(...) do {} while (0)
#define STAGE_TRACE_FINISH() do {} while (0)
#define STAGE_TRACE_BEGIN(...) do {} while (0)
#define STAGE_TRACE_END(...) do {} while (0)
#define STAGE_TRACE_BEGIN_SYNC(...) do {} while (0)
#define STAGE_TRACE_END_SYNC(...) do {} while (0)
#endif
#endif
