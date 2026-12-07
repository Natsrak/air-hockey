#include <cassert>
#include "../refactor-movement/gantry/arrival_timing.h"

int main() {
  ArrivalTiming early{10000, 0, 10, -20};
  early.observe(10, -19, 7000);
  early.observe(10, -20, 7500);
  assert(early.finishSegment(8000, false) == ArrivalOutcome::Pending);
  early.observe(10, -20, 9500);
  assert(early.finishSegment(10000, false) == ArrivalOutcome::Measured);
  assert(early.reachedUs == 7500);

  ArrivalTiming late{10000, 0, 10, -20};
  late.observe(10, -20, 7500);
  late.observe(10, -19, 9500); // A transient match is not arrival.
  assert(late.finishSegment(10000, false) == ArrivalOutcome::Pending);
  late.observe(10, -20, 12050);
  assert(late.finishSegment(13000, false) == ArrivalOutcome::Measured);
  assert(late.reachedUs == 12050);
  assert(late.finishSegment(13000, true) == ArrivalOutcome::Faulted);

  ArrivalTiming absent{10000, 0, 10, -20};
  assert(absent.finishSegment(60000, false) == ArrivalOutcome::Unmeasurable);
}
