#pragma once
#include <stdint.h>

enum class ArrivalOutcome { Pending, Measured, Faulted, Unmeasurable };

// Core 1 only. Observe the rounded endpoint after pulse servicing and
// confirm at a segment boundary while retaining the original arrival time.
struct ArrivalTiming {
  uint64_t plannedUs = 0, reachedUs = 0;
  int32_t targetA = 0, targetB = 0;

  // Record when motors A/B first sit on the target steps; reset if they leave.
  void observe(int32_t a, int32_t b, uint64_t now) {
    if (a != targetA || b != targetB) reachedUs = 0;  // off target
    else if (!reachedUs) reachedUs = now;
  }

  // Classify the arrival at a segment boundary; give up 50 ms past the plan.
  ArrivalOutcome finishSegment(uint64_t end, bool faulted) const {
    // Fault first, then reached on time, then too late to measure
    if (faulted) return ArrivalOutcome::Faulted;
    if (reachedUs && end >= plannedUs) return ArrivalOutcome::Measured;
    if (end >= plannedUs + 50000) return ArrivalOutcome::Unmeasurable;
    return ArrivalOutcome::Pending;
  }
};
