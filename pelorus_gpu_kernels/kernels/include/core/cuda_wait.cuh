#pragma once

#include <core/gpu_compat.cuh>
#include <sys/prctl.h>
#include <time.h>

// Waits until the work queued on `stream` so far has finished, like
// cudaStreamSynchronize, but with less CPU. A spinning wait takes a whole core,
// and blocking sync wakes up late. Polling an event every 20 us takes about a
// tenth of a core and returns about as soon as spinning. The thread's timer
// slack drops to 1 us during the wait. The default 50 us would stretch each
// sleep to about 70 us.
inline cudaError_t pelorus_wait_stream(cudaStream_t stream) {
  thread_local cudaEvent_t event = [] {
    cudaEvent_t e = nullptr;
    (void)cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    return e;
  }();
  if (event == nullptr)
    return cudaStreamSynchronize(stream);
  // A query that finds the event pending leaves cudaErrorNotReady as the
  // thread's last error, which later cudaGetLastError checks would report.
  // Clear it, but return an error that was pending before the wait.
  const cudaError_t pending = cudaPeekAtLastError();
  cudaError_t err = cudaEventRecord(event, stream);
  if (err != cudaSuccess)
    return err;
  err = cudaEventQuery(event);
  if (err != cudaErrorNotReady) {
    (void)cudaGetLastError();
    return pending != cudaSuccess ? pending : err;
  }
  const int slack = prctl(PR_GET_TIMERSLACK, 0, 0, 0, 0);
  if (slack > 1000)
    prctl(PR_SET_TIMERSLACK, 1000, 0, 0, 0);
  const timespec interval{0, 20000};
  do {
    nanosleep(&interval, nullptr);
    err = cudaEventQuery(event);
  } while (err == cudaErrorNotReady);
  if (slack > 1000)
    prctl(PR_SET_TIMERSLACK, slack, 0, 0, 0);
  (void)cudaGetLastError();
  return pending != cudaSuccess ? pending : err;
}
