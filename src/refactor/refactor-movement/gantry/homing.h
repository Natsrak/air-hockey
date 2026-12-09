// Portable homing state machine. No Arduino calls or GPIO writes.
// The motion layer must stop immediately on a relevant raw switch edge;
// this engine debounces only while stopped, then requests the next action.
#pragma once
#include <stdint.h>
namespace homing {
enum class Phase { Idle, Seek, Release, Latch, PullOff, Clear, Done, Error };
struct Config {
  int direction;              // -1 for min reference, +1 for max
  float triggerMm;
  float seekSpeed, latchSpeed, backoffSpeed; // positive mm/s
  float seekTravel, releaseTravel, latchTravel, clearance; // positive mm
  uint32_t timeoutMs, debounceMs;
};
struct Output {
  float velocity;             // signed axis velocity request, mm/s
  bool setCoordinate;         // pulse on successful latch only
  float coordinateMm;
  bool done;
  const char *error;
};
class Axis {
 public:
  bool start(const Config &config, bool pressed, float position, uint32_t now,
             bool clearOnly=false);
  Output update(bool pressed, bool oppositePressed, float position, uint32_t now);
  bool hold(uint32_t now);
  void cancel();
  Phase phase() const { return phase_; }  // current homing phase
  const char *error() const { return error_; }  // failure reason, or null
 private:
  Config c_{};
  Phase phase_=Phase::Idle;
  float start_=0;
  uint32_t began_=0, edgeSince_=0;
  bool edgeWaiting_=false;
  bool clearOnly_=false;
  const char *error_=nullptr;
  void enter(Phase phase, float position, uint32_t now);
  Output fail(const char *reason);
};
}
