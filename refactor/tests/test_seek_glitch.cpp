#include <cassert>
#include "limit_safety.h"

using limit_safety::HomeGlitch;
using Result = limit_safety::HomeGlitchResult;

int main() {
  constexpr uint32_t window=5000;
  constexpr uint32_t left=1u<<17, right=1u<<13;
  HomeGlitch transient;
  assert(transient.update(0,window,left,left)==Result::Hold);
  // A second input can chatter while stopped. Both must settle.
  assert(transient.update(1000,window,right,0)==Result::Hold);
  assert(transient.update(5999,window,0,0)==Result::Hold);
  assert(transient.update(6000,window,0,0)==Result::Cleared);
  assert(transient.mask==(left|right));
  assert(transient.update(7000,window,left,0)==Result::Hold);
  assert(transient.update(12000,window,0,0)==Result::Cleared);
  assert(transient.mask==left);

  HomeGlitch persistent;
  assert(persistent.update(0,window,0,right)==Result::Hold);
  assert(persistent.update(10000,window,0,right)==Result::Timeout);

  HomeGlitch disabled;
  assert(disabled.update(0,0,right,0)==Result::Fault);
}
