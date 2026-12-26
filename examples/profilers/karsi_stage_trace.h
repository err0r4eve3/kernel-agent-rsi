/*
 * karsi_stage_trace.h — Compile-time zero-overhead warp/stage & phase-cycle timestamp
 * instrumentation (portable across CUDA, ROCm HIP, and MetaX MACA device kernels).
 *
 * Timed benchmark builds leave KARSI_ENABLE_STAGE_TRACE undefined: every macro expands to
 * ((void)0), emitting zero instructions, zero registers, and zero shared memory, while
 * remaining 100% compliant with default T0 karsi-verify KP09/KP15 kernel lint policies.
 */
#ifndef KARSI_STAGE_TRACE_H_
#define KARSI_STAGE_TRACE_H_

#include <stdint.h>

typedef struct KarsiStageTraceRecord {
  uint32_t task_id;
  uint32_t worker_id;
  uint32_t queue_index;
  uint32_t opcode;
  uint32_t physical_page;
  uint32_t dep_wait_begin_ns;
  uint32_t dep_ready_ns;
  uint32_t controller_dispatch_ns;
  uint32_t signal_publish_ns;
  uint32_t page_wait_begin_ns;
  uint32_t page_ready_ns;
  uint32_t page_release_end_ns;
} KarsiStageTraceRecord;

typedef struct KarsiPhaseCycleRecord {
  uint64_t prologue_cycles;
  uint64_t gmem_wait_cycles;
  uint64_t shmem_wait_cycles;
  uint64_t compute_issue_cycles;
  uint64_t epilogue_cycles;
  uint64_t total_cycles;
} KarsiPhaseCycleRecord;

#ifdef KARSI_ENABLE_STAGE_TRACE

#if defined(__MACA_ARCH__)
__device__ __forceinline__ uint64_t karsi_read_device_clock64(void) {
  return (uint64_t)__builtin_mxc_get_time();
}
#elif defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ uint64_t karsi_read_device_clock64(void) {
  return (uint64_t)clock64();
}
#else
static inline uint64_t karsi_read_device_clock64(void) {
  return 0ULL;
}
#endif

#define KARSI_STAGE_TRACE_ORIGIN(origin_var) \
  uint64_t origin_var = karsi_read_device_clock64()

#define KARSI_STAGE_TRACE_MARK_U32(origin_var, dst_field) \
  do { \
    uint64_t _now = karsi_read_device_clock64(); \
    (dst_field) = (_now >= (origin_var)) ? (uint32_t)(_now - (origin_var)) : 0u; \
  } while (0)

#define KARSI_PHASE_TRACE_BEGIN(t0_var, t_cur_var) \
  uint64_t t0_var = karsi_read_device_clock64(); \
  uint64_t t_cur_var = (t0_var)

#define KARSI_PHASE_TRACE_STEP(t_cur_var, accum_field) \
  do { \
    uint64_t _now = karsi_read_device_clock64(); \
    if (_now >= (t_cur_var)) { \
      (accum_field) += (_now - (t_cur_var)); \
    } \
    (t_cur_var) = _now; \
  } while (0)

#define KARSI_PHASE_TRACE_TOTAL(t0_var, total_field) \
  do { \
    uint64_t _now = karsi_read_device_clock64(); \
    (total_field) = (_now >= (t0_var)) ? (_now - (t0_var)) : 0ULL; \
  } while (0)

#else /* !KARSI_ENABLE_STAGE_TRACE — 100% zero overhead in timed benchmarks */

#define KARSI_STAGE_TRACE_ORIGIN(origin_var) ((void)0)
#define KARSI_STAGE_TRACE_MARK_U32(origin_var, dst_field) ((void)0)
#define KARSI_PHASE_TRACE_BEGIN(t0_var, t_cur_var) ((void)0)
#define KARSI_PHASE_TRACE_STEP(t_cur_var, accum_field) ((void)0)
#define KARSI_PHASE_TRACE_TOTAL(t0_var, total_field) ((void)0)

#endif /* KARSI_ENABLE_STAGE_TRACE */

#endif /* KARSI_STAGE_TRACE_H_ */
