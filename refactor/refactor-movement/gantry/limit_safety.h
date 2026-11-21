// Shared, hardware-independent policy. A normal switch edge cancels the move;
// recovery attempts HOME once and never automatically parks or retries a fault.
#pragma once
#include <stdint.h>
#include "movement_config_generated.h"

namespace limit_safety {
static constexpr uint32_t NORMAL_DEBOUNCE_US=GANTRY_NORMAL_DEBOUNCE_US;
struct ActiveDebounce {
  uint32_t pending=0;
  uint32_t since[32]={};
  void edge(unsigned pin,bool active,uint32_t now) {
    uint32_t bit=1u<<pin;
    if (active) { pending|=bit; since[pin]=now; }
    else pending &= ~bit;
  }
  uint32_t update(uint32_t inputs,uint32_t now) {
    uint32_t ready=0;
    for (unsigned pin=0;pin<32;pin++) {
      uint32_t bit=1u<<pin;
      if (!(inputs&bit)) { pending &= ~bit; continue; }
      if (!(pending&bit)) edge(pin,true,now);
      if (uint32_t(now-since[pin])>=NORMAL_DEBOUNCE_US) ready|=bit;
    }
    return ready;
  }
};
enum class Settled { Waiting, Ready, Timeout };
enum class SeekGlitchResult { Idle, Hold, Cleared, Fault, Repeated, Timeout };

// At most one burst per HOME. The caller stops pulses before this check and
// keeps the axis stationary while the raw inputs are being qualified.
struct SeekGlitch {
  bool used=false, holding=false, clearing=false;
  uint32_t began=0, clearSince=0, mask=0;

  SeekGlitchResult update(uint32_t now, uint32_t window, bool seeking,
                         uint32_t edges, uint32_t unexpected, uint32_t inputs,
                         bool allowSingleInputChatter=false) {
    if (!holding) {
      if (!unexpected) return SeekGlitchResult::Idle;
      mask=unexpected;
      if (!window || !seeking || edges!=unexpected || (inputs&~unexpected))
        return SeekGlitchResult::Fault;
      if (used) return SeekGlitchResult::Repeated;
      used=holding=true;
      began=now;
    } else {
      const bool singleInput=(mask&(mask-1))==0;
      const bool permittedChatter=allowSingleInputChatter && singleInput && !(edges&~mask);
      if ((edges && !permittedChatter) || (inputs&~mask)) {
        mask|=unexpected;
        return SeekGlitchResult::Fault;
      }
      if (edges) clearing=false;
    }

    if (uint32_t(now-began)>=2*window) return SeekGlitchResult::Timeout;
    if (inputs) clearing=false;
    else {
      if (!clearing) { clearing=true; clearSince=now; }
      if (uint32_t(now-clearSince)>=window) {
        holding=false;
        return SeekGlitchResult::Cleared;
      }
    }
    return SeekGlitchResult::Hold;
  }
};

struct InputSettle {
  uint32_t began=0, unchangedSince=0, previous=0;
  void start(uint32_t now,uint32_t levels) { began=unchangedSince=now; previous=levels; }
  Settled update(uint32_t now,uint32_t levels) {
    if (levels!=previous) { previous=levels; unchangedSince=now; }
    if (uint32_t(now-began)>=1000) return Settled::Timeout;
    return uint32_t(now-unchangedSince)>=50?Settled::Ready:Settled::Waiting;
  }
};
inline bool shouldRecover(bool alreadyRecovering, bool recoveryFailed, uint32_t faults) {
  return !alreadyRecovering && !recoveryFailed && faults == 0;
}
inline bool blocksPulse(uint32_t trip, uint32_t homeEdges, bool homing) {
  return trip != 0 || (homing && homeEdges != 0);
}
}
