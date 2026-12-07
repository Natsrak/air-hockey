#pragma once
#include <stdint.h>

enum class ArrivalOutcome { Pending, Measured, Faulted, Unmeasurable };

// Core 1 only. Observe the rounded endpoint after pulse servicing and
// confirm at a segment boundary while retaining the original arrival time.
struct ArrivalTiming {
  uint64_t plannedUs = 0, reachedUs = 0;
  int32_t targetA = 0, targetB = 0;

  void observe(int32_t a, int32_t b, uint64_t now) {
    if (a != targetA || b != targetB) reachedUs = 0;
    else if (!reachedUs) reachedUs = now;
  }

  ArrivalOutcome finishSegment(uint64_t end, bool faulted) const {
    if (faulted) return ArrivalOutcome::Faulted;
    if (reachedUs && end >= plannedUs) return ArrivalOutcome::Measured;
    if (end >= plannedUs + 50000) return ArrivalOutcome::Unmeasurable;
    return ArrivalOutcome::Pending;
  }
};
