#include "homing.h"
#include <cmath>
namespace homing {
// True for a finite, strictly positive setting.
static bool positive(float x) { return std::isfinite(x) && x>0; }
// Switch phase, restarting its travel origin and timeout clock.
void Axis::enter(Phase phase,float position,uint32_t now) {
  phase_=phase; start_=position; began_=now; edgeWaiting_=false;
}
// Enter Error with a reason and request a stop.
Output Axis::fail(const char *reason) {
  phase_=Phase::Error; error_=reason;
  return {0,false,0,false,error_};
}
// Abort homing as an error.
void Axis::cancel() { fail("cancelled"); }
// Validate the config and begin seeking (or releasing if already pressed).
bool Axis::start(const Config &c,bool pressed,float position,uint32_t now,bool clearOnly) {
  if (phase_!=Phase::Idle && phase_!=Phase::Done && phase_!=Phase::Error) return false;  // busy
  error_=nullptr;
  // Speeds and travels positive, latch no faster than seek, debounce < timeout
  if ((c.direction!=-1 && c.direction!=1) || !std::isfinite(c.triggerMm) ||
      !std::isfinite(position) || !positive(c.seekSpeed) || !positive(c.latchSpeed) ||
      !positive(c.backoffSpeed) || c.latchSpeed>c.seekSpeed ||
      !positive(c.seekTravel) || !positive(c.releaseTravel) ||
      !positive(c.latchTravel) || !positive(c.clearance) ||
      c.clearance>=c.releaseTravel || !c.timeoutMs || !c.debounceMs ||
      c.debounceMs>=c.timeoutMs) {
    fail("invalid_config"); return false;
  }
  c_=c;
  clearOnly_=clearOnly;
  enter(pressed?Phase::Release:Phase::Seek,position,now);
  return true;
}
// Pause while stopped (debounce reset); false once the phase timeout passes.
bool Axis::hold(uint32_t now) {
  edgeWaiting_=false;
  return phase_==Phase::Idle || uint32_t(now-began_)<c_.timeoutMs;
}
// Advance the phase from switch states and position; return the velocity request.
Output Axis::update(bool pressed,bool oppositePressed,float position,uint32_t now) {
  // Terminal and idle phases request no motion
  if (phase_==Phase::Error) return {0,false,0,false,error_};
  if (phase_==Phase::Done) return {0,false,0,true,nullptr};
  if (phase_==Phase::Idle) return {0,false,0,false,nullptr};
  // Fault checks: bad position, both switches, phase timeout
  if (!std::isfinite(position)) return fail("invalid_position");
  if (pressed && oppositePressed) return fail("conflicting_switches");
  if (uint32_t(now-began_)>=c_.timeoutMs) return fail("phase_timeout");
  const bool approaching=phase_==Phase::Seek || phase_==Phase::Latch;
  const float sign=approaching?float(c_.direction):float(-c_.direction);
  if (oppositePressed && !approaching) return fail("opposite_limit");  // backed into the far switch
  float distance=(position-start_)*sign;
  if (distance < -0.5f) return fail("wrong_step_direction");  // moved backward > 0.5 mm
  float maximum=phase_==Phase::Seek?c_.seekTravel:
                phase_==Phase::Latch?c_.latchTravel:c_.releaseTravel;
  if (distance>=maximum) return fail("travel_limit");  // switch never changed state
  // Final back-off: the switch must stay released for the clearance distance
  if (phase_==Phase::Clear) {
    if (pressed) return fail("switch_reactivated");
    if (distance>=c_.clearance) {  // cleared: homing done
      phase_=Phase::Done; return {0,false,0,true,nullptr};
    }
    return {sign*c_.backoffSpeed,false,0,false,nullptr};
  }
  const bool targetState=approaching?pressed:!pressed;
  // Switch reached the state this phase looks for (pressed when approaching)
  if (targetState) {
    // Stop immediately, and require a stable edge before changing phase.
    if (!edgeWaiting_) { edgeWaiting_=true; edgeSince_=now; }  // edge just seen
    if (uint32_t(now-edgeSince_)<c_.debounceMs) return {0,false,0,false,nullptr};  // debouncing
    // Seek -> Release -> Latch -> PullOff -> Clear (Release -> Clear if clearOnly)
    if (phase_==Phase::Seek) enter(Phase::Release,position,now);
    else if (phase_==Phase::Release) enter(clearOnly_?Phase::Clear:Phase::Latch,position,now);
    else if (phase_==Phase::PullOff) enter(Phase::Clear,position,now);
    else {
      // Integration must apply coordinate reset before the next update.
      enter(Phase::PullOff,c_.triggerMm,now);
      return {0,true,c_.triggerMm,false,nullptr};
    }
    return {0,false,0,false,nullptr};
  }
  edgeWaiting_=false;
  float speed=phase_==Phase::Seek?c_.seekSpeed:
              phase_==Phase::Latch?c_.latchSpeed:c_.backoffSpeed;
  return {sign*speed,false,0,false,nullptr};
}
}
