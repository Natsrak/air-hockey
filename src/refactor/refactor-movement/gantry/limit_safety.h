// Shared, hardware-independent policy. A normal switch edge cancels the move;
// recovery tries one bounded backoff and pauses if the inputs conflict.
#pragma once
#include <stdint.h>
#include "movement_config_generated.h"

namespace limit_safety {
static constexpr uint32_t NORMAL_DEBOUNCE_US=GANTRY_NORMAL_DEBOUNCE_US;
// Per-GPIO timers: a switch input counts only after staying active NORMAL_DEBOUNCE_US.
struct ActiveDebounce {
  uint32_t pending=0;
  uint32_t since[32]={};
  // Start timing a pin that went active; forget one that went inactive.
  void edge(unsigned pin,bool active,uint32_t now) {
    uint32_t bit=1u<<pin;
    if (active) { pending|=bit; since[pin]=now; }  // restart the debounce timer
    else pending &= ~bit;
  }
  // Return the mask of active inputs that have been stable long enough.
  uint32_t update(uint32_t inputs,uint32_t now) {
    uint32_t ready=0;
    // Check every GPIO bit
    for (unsigned pin=0;pin<32;pin++) {
      uint32_t bit=1u<<pin;
      if (!(inputs&bit)) { pending &= ~bit; continue; }  // inactive: clear its timer
      if (!(pending&bit)) edge(pin,true,now);  // active without a timer: start one
      if (uint32_t(now-since[pin])>=NORMAL_DEBOUNCE_US) ready|=bit;  // qualified trip
    }
    return ready;
  }
};
enum class Settled { Waiting, Ready, Timeout };
enum class HomeGlitchResult { Idle, Hold, Cleared, Fault, Timeout };

// The caller holds position while unexpected inputs are being qualified.
// Expected reference edges do not interrupt qualification.
struct HomeGlitch {
  bool holding=false, clearing=false;
  uint32_t began=0, clearSince=0, mask=0;

  // Hold until unexpected inputs stay clear for `window` us; fault on zero window,
  // time out after 2 * window.
  HomeGlitchResult update(uint32_t now, uint32_t window,
                         uint32_t unexpectedEdges, uint32_t unexpectedInputs) {
    uint32_t unexpected=unexpectedEdges|unexpectedInputs;
    // Start holding on the first unexpected input; a new edge restarts the clear timer
    if (!holding) {
      if (!unexpected) return HomeGlitchResult::Idle;  // nothing unexpected
      mask=unexpected;
      if (!window) return HomeGlitchResult::Fault;  // no glitch tolerance configured
      holding=true;
      clearing=false;
      began=now;
    } else if (unexpectedEdges) {
      clearing=false;
    }
    mask|=unexpected;

    // Still active: keep holding. Inactive: time how long it stays clear
    if (unexpectedInputs) clearing=false;
    else {
      if (!clearing) { clearing=true; clearSince=now; }  // just went clear
      if (uint32_t(now-clearSince)>=window) {  // clear for a full window
        holding=false;
        return HomeGlitchResult::Cleared;
      }
    }
    if (uint32_t(now-began)>=2*window) return HomeGlitchResult::Timeout;  // never settled
    return HomeGlitchResult::Hold;
  }
};

// Waits (in ms) for switch levels to stop changing after a limit trip.
struct InputSettle {
  uint32_t began=0, unchangedSince=0, previous=0;
  // Begin settling from the current switch levels.
  void start(uint32_t now,uint32_t levels) { began=unchangedSince=now; previous=levels; }
  // Ready after 50 ms unchanged; Timeout if not settled within 1 s.
  Settled update(uint32_t now,uint32_t levels) {
    if (levels!=previous) { previous=levels; unchangedSince=now; }  // changed: restart
    if (uint32_t(now-began)>=1000) return Settled::Timeout;  // inputs never settled
    return uint32_t(now-unchangedSince)>=50?Settled::Ready:Settled::Waiting;
  }
};
// Attempt one automatic recovery only if none is running or failed and steps are clean.
inline bool shouldRecover(bool alreadyRecovering, bool recoveryFailed, uint32_t faults) {
  return !alreadyRecovering && !recoveryFailed && faults == 0;
}
// True if the trip and all active inputs belong to one endpoint's switches.
inline bool matchesBackoffEndpoint(uint32_t trip, uint32_t inputs, uint32_t endpoint) {
  return trip && !((trip | inputs) & ~endpoint);
}
// No step pulses after a limit trip, or after a raw switch edge while homing.
inline bool blocksPulse(uint32_t trip, uint32_t homeEdges, bool homing) {
  return trip != 0 || (homing && homeEdges != 0);
}
}
