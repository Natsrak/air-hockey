#include "../refactor-movement/gantry/goal_detector.h"
#include <assert.h>

int main() {
  GoalDetector d;
  assert(!d.update(757, 0));
  assert(!d.update(757, 100)); // blocked at startup is not a goal
  d.update(181, 101);
  d.update(181, 301);
  assert(d.armed);
  assert(!d.update(757, 302));
  assert(!d.update(181, 303)); // short spike cancelled
  assert(!d.update(757, 310));
  assert(d.update(757, 313));
  // A long enough clear and another blockage during cooldown must not score.
  assert(!d.update(181, 314));
  assert(!d.update(181, 600));
  assert(!d.update(757, 601));
  assert(!d.update(757, 610));
  assert(!d.armed);
  assert(!d.update(757, 1313)); // held blocked beyond cooldown
  d.update(181, 1400);
  d.update(181, 1599);
  assert(!d.armed);
  d.update(400, 1600); // intermediate voltage cancels clear debounce
  d.update(181, 1601);
  d.update(181, 1800);
  assert(!d.armed);
  d.update(181, 1801);
  assert(d.armed);
  d.update(757, 1802);
  assert(d.update(757, 1805));
  GoalDetector wrap;
  wrap.update(181, UINT32_MAX - 200);
  wrap.update(181, UINT32_MAX);
  assert(wrap.armed);
  wrap.update(757, UINT32_MAX);
  assert(wrap.update(757, 2));
  assert(!wrap.update(181, 1001)); // cooldown still active across wrap
  assert(!wrap.update(181, 1002));
  assert(!wrap.update(181, 1201));
  assert(!wrap.armed);
  wrap.update(181, 1202);
  assert(wrap.armed);
  GoalDetector other;
  other.update(181, 1806);
  other.update(181, 2006);
  other.update(757, 2007);
  assert(other.update(757, 2010)); // independent of first sensor cooldown
}
