#include <cassert>
#include "limit_safety.h"

using limit_safety::SeekGlitch;
using Result = limit_safety::SeekGlitchResult;

int main() {
  constexpr uint32_t window=5000;
  constexpr uint32_t reference=1u<<16;
  constexpr uint32_t burst=(1u<<17)|(1u<<13)|(1u<<10)|(1u<<12)|(1u<<11);
  SeekGlitch transient;
  assert(transient.update(0,window,true,burst,burst,burst)==Result::Hold);
  assert(transient.update(1000,window,true,0,0,0)==Result::Hold);
  assert(transient.update(5999,window,true,0,0,0)==Result::Hold);
  assert(transient.update(6000,window,true,0,0,0)==Result::Cleared);
  assert(transient.update(7000,window,true,burst,burst,0)==Result::Repeated);

  SeekGlitch persistent;
  assert(persistent.update(0,window,true,burst,burst,burst)==Result::Hold);
  assert(persistent.update(10000,window,true,0,0,burst)==Result::Timeout);

  constexpr uint32_t bottomRight=1u<<12;
  SeekGlitch chatter;
  assert(chatter.update(0,window,true,bottomRight,bottomRight,0,true)==Result::Hold);
  assert(chatter.update(2000,window,true,bottomRight,bottomRight,0,true)==Result::Hold);
  assert(chatter.update(6999,window,true,0,0,0,true)==Result::Hold);
  assert(chatter.update(7000,window,true,0,0,0,true)==Result::Cleared);
  assert(chatter.update(8000,window,true,bottomRight,bottomRight,0,true)==Result::Repeated);

  SeekGlitch continuousChatter;
  assert(continuousChatter.update(0,window,true,bottomRight,bottomRight,0,true)==Result::Hold);
  assert(continuousChatter.update(5000,window,true,bottomRight,bottomRight,0,true)==Result::Hold);
  assert(continuousChatter.update(10000,window,true,bottomRight,bottomRight,0,true)==Result::Timeout);

  SeekGlitch differentInput;
  assert(differentInput.update(0,window,true,bottomRight,bottomRight,0,true)==Result::Hold);
  assert(differentInput.update(1000,window,true,reference,0,0,true)==Result::Fault);

  SeekGlitch expected;
  assert(expected.update(0,window,true,burst|reference,burst,0)==Result::Fault);
  SeekGlitch laterExpected;
  assert(laterExpected.update(0,window,true,burst,burst,0)==Result::Hold);
  assert(laterExpected.update(1000,window,true,reference,0,0)==Result::Fault);

  SeekGlitch outsideSeek;
  assert(outsideSeek.update(0,window,false,burst,burst,0)==Result::Fault);
  SeekGlitch disabled;
  assert(disabled.update(0,0,true,burst,burst,0)==Result::Fault);
}
