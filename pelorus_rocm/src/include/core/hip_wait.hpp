#pragma once

#include <hip/hip_runtime.h>
#include <sys/prctl.h>
#include <time.h>

// Waits until the work queued on `stream` so far has finished, like
// hipStreamSynchronize, but with less CPU. HIP spins a core for the first
// ~0.3 ms of every wait, and most waits here are shorter than that. Polling an
// event every 20 us instead takes about a tenth of the CPU and returns as soon.
// The thread's timer slack drops to 1 us during the wait: the default 50 us
// would stretch each sleep to ~70 us.
inline hipError_t pelorus_wait_stream(hipStream_t stream) {
  thread_local hipEvent_t event = [] {
    hipEvent_t e = nullptr;
    (void)hipEventCreateWithFlags(&e, hipEventDisableTiming);
    return e;
  }();
  if (event == nullptr)
    return hipStreamSynchronize(stream);
  // A query that finds the event pending leaves hipErrorNotReady as the
  // thread's last error, which later hipGetLastError checks would report.
  // Clear it, but return an error that was pending before the wait instead.
  const hipError_t pending = hipPeekAtLastError();
  hipError_t err = hipEventRecord(event, stream);
  if (err != hipSuccess)
    return err;
  err = hipEventQuery(event);
  if (err != hipErrorNotReady) {
    (void)hipGetLastError();
    return pending != hipSuccess ? pending : err;
  }
  const int slack = prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0);
  if (slack > 1000)
    prctl(PR_SET_TIMERSLACK, 1000, 0, 0, 0);
  const timespec interval{0, 20000};
  do {
    nanosleep(&interval, nullptr);
    err = hipEventQuery(event);
  } while (err == hipErrorNotReady);
  if (slack > 1000)
    prctl(PR_SET_TIMERSLACK, slack, 0, 0, 0);
  (void)hipGetLastError();
  return pending != hipSuccess ? pending : err;
}
