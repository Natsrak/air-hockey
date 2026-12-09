#include <Arduino.h>
#include <hardware/gpio.h>
#include <pico/critical_section.h>
#include <pico/time.h>
#include <hardware/sync.h>
#include <hardware/irq.h>
#include "config.h"
#include "motion.h"
#include "limit_safety.h"
#ifdef COREXY_BENCH_MOTION_TIMING
#include "arrival_timing.h"
#endif

struct Axis {
  uint8_t pul, dir;
  int dirSign;               // current DIR pin: +1 high, -1 low, 0 unset
  bool high;                 // PUL is high
  uint64_t pulseOffUs;       // drop PUL at this time
  uint64_t lowUntilUs;       // earliest next rising edge
  uint64_t nextQ16;          // next step time, us << 16
  uint64_t intervalQ16;
  int32_t remaining;         // steps left this segment
  volatile int32_t count;    // step position, written only by core 1
};

static Axis axA, axB;

static critical_section_t lock;
static Trajectory pending;          // guarded by lock
static volatile bool hasPending = false;
static Trajectory active;           // core 1 only
static uint64_t segStart;           // core 1 only
static volatile bool ready = false;
static volatile uint32_t faults = 0;
static volatile uint32_t limitTrip = 0;  // written only by core 1
static limit_safety::ActiveDebounce normalDebounce;
static volatile uint32_t qualifiedInputs=0;

#ifdef COREXY_BENCH_MOTION_TIMING
static long pendingArrivalId = -1; // under lock
static MotionArrival arrivalResult{-1, 0, nullptr}; // under lock
static long arrivalId = -1; // core 1 only
static uint32_t arrivalFaults;
static ArrivalTiming arrivalTiming;

// Core 1: hand the arrival outcome to core 0 and stop tracking it.
static void publishArrival(const char *status) {
  critical_section_enter_blocking(&lock);
  arrivalResult = {arrivalId, arrivalTiming.reachedUs, status};
  critical_section_exit(&lock);
  arrivalId = -1;
}

// Core 0: take the latest arrival result, if any (consumes it).
bool motionTakeArrival(MotionArrival &result) {
  critical_section_enter_blocking(&lock);
  result = arrivalResult;
  arrivalResult.id = -1;
  critical_section_exit(&lock);
  return result.id >= 0;
}
#endif

// Shared mailbox fields are guarded by lock; homing engine is core-1 only.
static HomeSnapshot homeState={HomeStatus::Idle,0,homing::Phase::Idle,nullptr,{0,0}};
static bool homeStartRequested=false, homeStopRequested=false;
static bool limitBackoffRequested=false, limitBackoffOnly=false;
static uint32_t backoffContact=0;
static volatile bool homeActive=false;
static volatile uint32_t homeIrqEdges=0;
static uint32_t homeInitialContacts=0;
static uint32_t homeReleasedSince[NUM_LIMIT_SWITCHES]={};
static uint32_t homeUnexpectedMask=0;
static limit_safety::HomeGlitch homeGlitch;
static homing::Axis homeAxis;
static uint8_t homeAxisIndex=0;
static bool clearingHomeInputs=false;
static bool backingOffOpposite=false;
static uint64_t backoffStarted=0;
static Vec2 homeTarget={0,0};
static uint32_t homeFaultBaseline=0;

// Raw GPIO mask of enabled switches currently tripped (pressed or open wire).
uint32_t motionSwitchInputs() {
  uint32_t levels=gpio_get_all(), result=0;
  for (int i=0;i<NUM_LIMIT_SWITCHES;i++) {
    const auto &s=LIMIT_SWITCHES[i];
    if (s.on && bool(levels & (1u<<s.pin))==s.activeHigh) result|=1u<<s.pin;  // enabled and active
  }
  return result;
}

// Normal motion qualifies inputs for 5 ms. HOME retains immediate raw-edge stops.
static void __not_in_flash_func(limitEdge)(uint pin, uint32_t events) {
  // Find the enabled switch on this pin
  for (int i=0;i<NUM_LIMIT_SWITCHES;i++) {
    const auto &s=LIMIT_SWITCHES[i];
    if (!s.on || s.pin!=pin) continue;  // not this switch
    bool active=(gpio_get_all()&(1u<<pin))!=0;
    active=active==s.activeHigh;
    normalDebounce.edge(pin,active,uint32_t(time_us_64()));
    qualifiedInputs &= ~(1u<<pin);
    // Outside HOME, or not an activating edge: leave it to the debounce
    if (!homeActive || !(events & (s.activeHigh ? GPIO_IRQ_EDGE_RISE : GPIO_IRQ_EDGE_FALL))) return;
    homeIrqEdges |= 1u<<pin;
    gpio_put_masked((1u<<PIN_A_PUL)|(1u<<PIN_B_PUL),0);
    return;
  }
}
// Core 0: copy of the homing status, optionally clearing the reported warning.
HomeSnapshot motionHomeSnapshot(bool consumeWarning) {
  critical_section_enter_blocking(&lock);
  HomeSnapshot result=homeState;
  if (consumeWarning) homeState.warningMask=0;  // report each warning once
  critical_section_exit(&lock);
  return result;
}
// Core 0: queue a full HOME or a limit back-off; false if homing is busy or disabled.
bool motionHomeStart(bool backoffOnly) {
  if (!home_settings::ENABLED) return false;  // no switches configured
  critical_section_enter_blocking(&lock);
  bool ok=homeState.status!=HomeStatus::Running && homeState.status!=HomeStatus::Queued;
  if (ok) {  // post the request for core 1
    homeStartRequested=true;
    limitBackoffRequested=backoffOnly;
    homeStopRequested=false;
    homeState={HomeStatus::Queued,0,homing::Phase::Idle,nullptr,{0,0}};
  }
  critical_section_exit(&lock);
  return ok;
}
// Core 0: ask core 1 to cancel homing.
void motionHomeStop() {
  critical_section_enter_blocking(&lock);
  homeStopRequested=true;
  critical_section_exit(&lock);
}

// ---------- kinematics

// Table-frame mm to motor A/B steps (unrounded).
void xyToSteps(Vec2 p, float *a, float *b) {
  float px = p.x * X_SIGN, py = p.y * Y_SIGN;
  float mx = SWAP_XY ? py : px;
  float my = SWAP_XY ? px : py;
  *a = (mx + my) * STEPS_PER_MM;  // CoreXY: A = x + y, B = x - y
  *b = (mx - my) * STEPS_PER_MM;
}

// Motor A/B step counts to table-frame mm (inverse of xyToSteps).
Vec2 stepsToXY(int32_t a, int32_t b) {
  float mx = (a + b) / (2.0f * STEPS_PER_MM);
  float my = (a - b) / (2.0f * STEPS_PER_MM);
  float px = SWAP_XY ? my : mx;
  float py = SWAP_XY ? mx : my;
  return {px * X_SIGN, py * Y_SIGN};
}

// Homing axis whose single endpoint explains the trip, or -1 if ambiguous.
static int backoffAxis(uint32_t trip, uint32_t inputs) {
  // Try the X then Y homing axis
  for (int i=0;i<2;++i) {
    const auto &axis=home_settings::AXES[i];
    const uint32_t mask=(trip & axis.referenceMask)?axis.referenceMask:axis.oppositeMask;
    if (limit_safety::matchesBackoffEndpoint(trip,inputs,mask)) return i;  // all inputs on this end
  }
  return -1;
}

// True if a tripped limit can be recovered by backing off one endpoint.
bool motionCanBackOffLimit(uint32_t trip, uint32_t inputs) {
  return backoffAxis(trip,inputs)>=0;
}

// ---------- core 0 side

// True once core 1 has finished setup.
bool motionReady() { return ready; }

// Core 0: queue a trajectory for core 1 to adopt at t.startUs.
void motionSubmit(const Trajectory &t, long arrivalId) {
  critical_section_enter_blocking(&lock);
  pending = t;
  #ifdef COREXY_BENCH_MOTION_TIMING
  pendingArrivalId = arrivalId;
  #else
  (void)arrivalId;
  #endif
  hasPending = true;
  critical_section_exit(&lock);
}

// Current motor A/B step counts.
void motionReadSteps(int32_t *a, int32_t *b) {
  *a = axA.count;
  *b = axB.count;
}

// Count of clamped or late step segments.
uint32_t motionFaults() { return faults; }

// Latched GPIO mask of switches that stopped motion.
uint32_t motionLimitTrip() { return limitTrip; }
// Debounced switch inputs from the last check.
uint32_t motionQualifiedSwitchInputs() { return qualifiedInputs; }

// Debounce switch inputs; outside HOME a qualified input latches a trip and drops PUL.
static void qualifyNormalLimits(uint64_t now) {
  uint32_t saved=save_and_disable_interrupts();
  qualifiedInputs=normalDebounce.update(motionSwitchInputs(),uint32_t(now));
  if (!homeActive && qualifiedInputs) {  // trip: stop stepping now
    limitTrip |= qualifiedInputs;
    gpio_put_masked((1u<<PIN_A_PUL)|(1u<<PIN_B_PUL),0);
  }
  restore_interrupts(saved);
}

// ---------- core 1 side

// Configure one motor's STEP and DIR pins as outputs held LOW.
static void initAxis(Axis &ax, uint8_t pul, uint8_t dir) {
  ax.pul = pul;
  ax.dir = dir;
  // Preload LOW before enabling the output; retain an internal pull-down.
  // Firmware pulls cannot protect these lines before startup or during reset.
  gpio_init(ax.pul);
  gpio_pull_down(ax.pul);
  gpio_put(ax.pul, 0);
  gpio_set_dir(ax.pul, GPIO_OUT);
  gpio_init(ax.dir);
  gpio_pull_down(ax.dir);
  gpio_put(ax.dir, 0);
  gpio_set_dir(ax.dir, GPIO_OUT);
}

// Core 1: set up motor pins, switch inputs and IRQs, and start holding at (0, 0).
void motionCore1Setup() {
  initAxis(axA, PIN_A_PUL, PIN_A_DIR);
  initAxis(axB, PIN_B_PUL, PIN_B_DIR);
  // Enabled switches are pulled-up inputs (NC to GND)
  for (int i = 0; i < NUM_LIMIT_SWITCHES; i++) {
    if (!LIMIT_SWITCHES[i].on) continue;  // unwired
    gpio_init(LIMIT_SWITCHES[i].pin);
    gpio_set_dir(LIMIT_SWITCHES[i].pin, GPIO_IN);
    gpio_pull_up(LIMIT_SWITCHES[i].pin);
  }
  critical_section_init(&lock);
  gpio_set_irq_callback(limitEdge);
  irq_set_enabled(IO_IRQ_BANK0,true);
  // Interrupt on both edges of every enabled switch
  for (int i=0;i<NUM_LIMIT_SWITCHES;i++) {
    const auto &s=LIMIT_SWITCHES[i];
    if (s.on) gpio_set_irq_enabled(s.pin,GPIO_IRQ_EDGE_RISE|GPIO_IRQ_EDGE_FALL,true);
  }
  planHold({0, 0}, &active);
  active.startUs = 0;
  active.resetSteps = false;
  segStart = (time_us_64() / SEG_US + 1) * SEG_US;
  ready = true;
}

// Schedules |delta| steps evenly across the segment starting at segStart
static void startAxis(Axis &ax, int32_t delta) {
  // Clamp to the 50 steps/ms hard cap and count it as a fault
  if (delta > MAX_STEPS_PER_SEG)  { delta = MAX_STEPS_PER_SEG;  faults++; }
  if (delta < -MAX_STEPS_PER_SEG) { delta = -MAX_STEPS_PER_SEG; faults++; }
  ax.remaining = delta > 0 ? delta : -delta;
  if (delta == 0) return;  // nothing to step this segment

  uint64_t first = segStart;
  int sign = delta > 0 ? 1 : -1;
  if (sign != ax.dirSign) {  // direction reversal
    // Finish any pulse in flight, then give DIR its setup time
    if (ax.high) {
      while (time_us_64() < ax.pulseOffUs) {}  // wait out the pulse width
      gpio_put(ax.pul, 0);
      ax.high = false;
    }
    gpio_put(ax.dir, sign > 0);
    ax.dirSign = sign;
    uint64_t now = time_us_64();
    first = (now > segStart ? now : segStart) + DIR_SETUP_US;
  }
  ax.intervalQ16 = ((uint64_t)SEG_US << 16) / ax.remaining;
  ax.nextQ16 = (segStart << 16) + ax.intervalQ16 / 2;
  if (ax.nextQ16 < (first << 16)) ax.nextQ16 = first << 16;  // not before DIR setup ends
}

// Busy-loop step service: end a pulse when due, or start the next one if allowed.
static inline void __not_in_flash_func(service)(Axis &ax, uint64_t now) {
  // A pulse is high: drop it after PULSE_US. Otherwise maybe raise the next.
  if (ax.high) {
    if (now >= ax.pulseOffUs) {  // pulse width met
      gpio_put(ax.pul, 0);
      ax.high = false;
      ax.lowUntilUs = now + MIN_LOW_US;
    }
  } else if (ax.remaining > 0 && now >= ax.lowUntilUs && (now << 16) >= ax.nextQ16) {
    uint32_t saved=save_and_disable_interrupts();
    // Re-check the limit latch with interrupts off so no step slips past a trip
    if (limit_safety::blocksPulse(limitTrip,homeIrqEdges,homeActive)) {
      ax.remaining=0;
      restore_interrupts(saved);
      return;
    }
    gpio_put(ax.pul, 1);
    ax.high = true;
    ax.pulseOffUs = now + PULSE_US;
    ax.count += ax.dirSign;
    #ifdef COREXY_BENCH_MOTION_TIMING
    if (arrivalId >= 0) {  // timing an arrival: note when the endpoint is reached
      bool atEndpoint = axA.count == arrivalTiming.targetA && axB.count == arrivalTiming.targetB;
      arrivalTiming.observe(axA.count, axB.count, atEndpoint ? time_us_64() : now);
    }
    #endif
    ax.remaining--;
    ax.nextQ16 += ax.intervalQ16;
    restore_interrupts(saved);
  }
}

// Table position implied by the step counters.
static Vec2 countedPosition() { return stepsToXY(axA.count,axB.count); }
// Core 1: publish homing status for core 0.
static void publishHome(HomeStatus status,const char *error=nullptr,Vec2 velocity={0,0}) {
  critical_section_enter_blocking(&lock);
  homeState.status=status;
  homeState.axisIndex=homeAxisIndex;
  homeState.phase=homeAxis.phase();
  homeState.error=error;
  homeState.velocity=velocity;
  homeState.unexpectedSwitchMask=homeUnexpectedMask;
  critical_section_exit(&lock);
}
// Core 1: flag switches that glitched during homing but settled.
static void warnHome(uint32_t mask) {
  critical_section_enter_blocking(&lock);
  homeState.warningMask|=mask;
  homeState.warningAxis=homeAxisIndex;
  homeState.warningPhase=homeAxis.phase();
  critical_section_exit(&lock);
}
// End homing (error null on success) and hold where the steps stopped.
static void finishHome(const char *error) {
  homeActive=false;
  axA.remaining=axB.remaining=0;
  homeTarget=countedPosition();
  planHold(homeTarget,&active);
  active.startUs=segStart;
  active.resetSteps=false;
  publishHome(error?HomeStatus::Error:HomeStatus::Done,error);
}
// Start the homing state machine on the current axis (X first, then Y).
static bool beginHomeAxis(uint64_t now) {
  const auto &h=home_settings::AXES[homeAxisIndex];
  homeAxis=homing::Axis();
  Vec2 p=countedPosition();
  return homeAxis.start(h.motion,(motionSwitchInputs()&h.referenceMask)!=0,
                        h.axis=='x'?p.x:p.y,uint32_t(now/1000));
}
// Start a clear-only back-off away from whichever switch on this axis is pressed.
static bool beginBackoff(uint64_t now,uint32_t inputs) {
  const auto &h=home_settings::AXES[homeAxisIndex];
  backingOffOpposite=(inputs&h.oppositeMask)!=0;
  auto config=h.motion;
  if (backingOffOpposite) config.direction=-config.direction;  // move away from the far switch
  Vec2 p=countedPosition();
  return homeAxis.start(config,true,h.axis=='x'?p.x:p.y,uint32_t(now/1000),true);
}
// Move on from clearing this axis's switches: to the next axis, or begin homing X.
static void advanceBackoff(uint64_t now) {
  const auto &h=home_settings::AXES[homeAxisIndex];
  homeInitialContacts &= ~(h.referenceMask|h.oppositeMask);
  // Both axes cleared: start the real homing sequence
  if (++homeAxisIndex==2) {
    clearingHomeInputs=false;
    homeAxisIndex=0;
    if (!beginHomeAxis(now)) { finishHome("invalid_home_config"); return; }
  } else {
    homeAxis=homing::Axis();
    backoffStarted=now;
  }
  homeTarget=countedPosition();
  publishHome(HomeStatus::Running);
}
// Core 1, once per segment: run homing; true if this segment is homing-controlled.
static bool processHoming(uint64_t now,Vec2 *velocity,uint32_t *blockMask) {
  bool start=false, stop=false, backoffOnly=false;
  critical_section_enter_blocking(&lock);
  start=homeStartRequested; homeStartRequested=false;
  stop=homeStopRequested; homeStopRequested=false;
  backoffOnly=limitBackoffRequested;
  if (start) hasPending=false;  // HOME discards any queued MOVE
  critical_section_exit(&lock);
  if (stop && (homeActive || start)) {  // cancel requested
    homeAxis.cancel(); finishHome("cancelled"); return true;
  }
  // New request: reset state; first clear any switches already pressed
  if (start) {
    homeUnexpectedMask=0;
    homeGlitch={};
    homeInitialContacts=motionSwitchInputs();
    for (auto &released:homeReleasedSince) released=0;  // reset release timers
    clearingHomeInputs=true;
    backingOffOpposite=false;
    backoffStarted=now;
    homeAxis=homing::Axis();
    limitBackoffOnly=backoffOnly;
    homeAxisIndex=0;
    // Limit recovery: back off only the axis whose switch tripped
    if (backoffOnly) {
      int axis=backoffAxis(limitTrip,homeInitialContacts);
      if (axis<0) { finishHome("limit_backoff_reference_changed"); return true; }  // inputs changed since the trip
      homeAxisIndex=axis;
      backoffContact=limitTrip;
    }
    homeActive=true; limitTrip=0;
    homeIrqEdges=0;
    axA.remaining=axB.remaining=0;
    homeFaultBaseline=faults; homeTarget=countedPosition();
  }
  if (!homeActive) return false;  // normal motion this segment
  if (faults!=homeFaultBaseline) { finishHome("step_timing_fault"); return true; }  // missed steps
  uint32_t saved=save_and_disable_interrupts();
  uint32_t edges=homeIrqEdges;
  homeIrqEdges=0;
  uint32_t inputs=motionSwitchInputs();
  restore_interrupts(saved);
  if (edges) homeTarget=countedPosition();  // an edge stopped the steps: hold there

  const auto &h=home_settings::AXES[homeAxisIndex];
  // Waiting too long between back-off stages
  if (clearingHomeInputs && homeAxis.phase()==homing::Phase::Idle &&
      now-backoffStarted>=uint64_t(h.motion.timeoutMs)*1000) {
    finishHome("phase_timeout"); return true;
  }
  // Forget initial contacts once released for 50 ms
  for (int i=0;i<NUM_LIMIT_SWITCHES;i++) {
    uint32_t bit=1u<<LIMIT_SWITCHES[i].pin;
    if (!(homeInitialContacts&bit)) continue;  // was not pressed at start
    uint32_t stamp=uint32_t(now);
    // Pressed resets the timer; released starts it; 50 ms released clears the contact
    if (inputs&bit) homeReleasedSince[i]=0;
    else if (!homeReleasedSince[i]) homeReleasedSince[i]=stamp;
    else if (uint32_t(stamp-homeReleasedSince[i])>=50000) homeInitialContacts &= ~bit;
  }
  uint32_t contact=clearingHomeInputs && backingOffOpposite?h.oppositeMask:h.referenceMask;
  uint32_t allowed=clearingHomeInputs?homeInitialContacts:contact;
  // Which switch inputs are expected right now; anything else is a glitch
  if (limitBackoffOnly) {
    allowed=homeInitialContacts|backoffContact;
  } else if (clearingHomeInputs && homeAxis.phase()!=homing::Phase::Idle) {
    allowed &= ~(h.referenceMask|h.oppositeMask);
    allowed |= contact;
  }
  if (homeAxis.phase()==homing::Phase::Clear) allowed &= ~contact;  // contact must stay released
  uint32_t conflicts=0;
  // Both ends of one axis pressed at once is impossible: flag it
  for (const auto &axis:home_settings::AXES) {
    if ((inputs&axis.referenceMask) && (inputs&axis.oppositeMask))
      conflicts |= inputs&(axis.referenceMask|axis.oppositeMask);
  }
  // Keep both motors still until an ambiguous or out-of-phase input settles.
  const auto glitch=homeGlitch.update(uint32_t(now),home_settings::UNEXPECTED_HOME_GLITCH_US,
                                     edges&~allowed,(inputs&~allowed)|conflicts);
  // Unsettled or disallowed input: abort homing
  if (glitch==limit_safety::HomeGlitchResult::Fault ||
      glitch==limit_safety::HomeGlitchResult::Timeout) {
    homeUnexpectedMask=homeGlitch.mask;
    finishHome(conflicts?"conflicting_switches":
               glitch==limit_safety::HomeGlitchResult::Timeout?
               "unexpected_switch_did_not_settle":"unexpected_switch_during_homing");
    return true;
  }
  // Glitch being qualified (or just cleared): hold still this segment
  if (glitch==limit_safety::HomeGlitchResult::Hold || glitch==limit_safety::HomeGlitchResult::Cleared) {
    if (glitch==limit_safety::HomeGlitchResult::Cleared) warnHome(homeGlitch.mask);  // report it
    if (!homeAxis.hold(uint32_t(now/1000))) { finishHome("phase_timeout"); return true; }  // held too long
    homeTarget=countedPosition();
    publishHome(HomeStatus::Running);
    return true;
  }
  // Between back-off stages: check the reference, skip a clear axis, or start backing off
  if (clearingHomeInputs && homeAxis.phase()==homing::Phase::Idle) {
    if (limitBackoffOnly && backoffAxis(backoffContact,inputs)!=homeAxisIndex)
      finishHome("limit_backoff_reference_changed");
    else if (!limitBackoffOnly && !(inputs&(h.referenceMask|h.oppositeMask))) advanceBackoff(now);
    else if (!beginBackoff(now,limitBackoffOnly?backoffContact:inputs)) finishHome("invalid_home_config");
    else publishHome(HomeStatus::Running);
    return true;
  }
  Vec2 p=countedPosition();
  auto previousPhase=homeAxis.phase();
  auto out=homeAxis.update((inputs&contact)!=0,(inputs&~contact&(h.referenceMask|h.oppositeMask))!=0,
                           h.axis=='x'?p.x:p.y,uint32_t(now/1000));
  if (out.error) { finishHome(out.error); return true; }  // state machine failed
  // Strict mode requires both; first-pressed mode accepts any reference input.
  if (home_settings::REQUIRE_ALL_REFERENCE && ((previousPhase==homing::Phase::Seek && homeAxis.phase()==homing::Phase::Release) || out.setCoordinate) &&
      (inputs&h.referenceMask) && (inputs&h.referenceMask)!=h.referenceMask) {
    finishHome("paired_switch_mismatch"); return true;
  }
  // Latched: redefine this axis's position and the step counters
  if (out.setCoordinate) {
    if (h.axis=='x') p.x=out.coordinateMm; else p.y=out.coordinateMm;  // only the homed axis
    float a,b; xyToSteps(p,&a,&b);
    axA.count=lroundf(a); axB.count=lroundf(b);
    homeTarget=countedPosition();
  }
  // Axis finished: end recovery, advance the back-off, or home the next axis
  if (out.done) {
    // Recovery back-off ends with switches clear and the mallet inside the walls
    if (limitBackoffOnly) {
      p=countedPosition();
      if (inputs || p.x<home_settings::XMIN || p.x>home_settings::XMAX ||  // pressed or outside
          p.y<home_settings::YMIN || p.y>home_settings::YMAX) finishHome("limit_backoff_outside_workspace");
      else finishHome(nullptr);
      return true;
    }
    if (clearingHomeInputs) { advanceBackoff(now); return true; }  // pre-home clearing step
    // Y done too: homing succeeds only inside the workspace
    if (++homeAxisIndex==2) {
      homeAxisIndex=1;
      p=countedPosition();
      if (p.x<home_settings::XMIN || p.x>home_settings::XMAX ||  // outside the workspace
               p.y<home_settings::YMIN || p.y>home_settings::YMAX) finishHome("home_outside_workspace");
      else finishHome(nullptr);
      return true;
    }
    homeTarget=countedPosition();
    if (!beginHomeAxis(now)) finishHome("invalid_home_config");  // start homing Y
    else publishHome(HomeStatus::Running);
    return true;
  }
  *velocity={0,0};
  if (h.axis=='x') velocity->x=out.velocity; else velocity->y=out.velocity;  // homed axis only
  // Stopped: hold at the counted position. Moving: advance the target one segment
  if (out.velocity==0) homeTarget=countedPosition();
  else {
    if (h.axis=='x') homeTarget.x+=out.velocity*(SEG_US*1e-6f);
    else homeTarget.y+=out.velocity*(SEG_US*1e-6f);
  }
  // Block switches that guard the direction of travel
  for (int i=0;i<NUM_LIMIT_SWITCHES;i++) {
    const auto &sw=LIMIT_SWITCHES[i];
    float v=sw.axis=='x'?velocity->x:velocity->y;
    if (sw.on && v*sw.dir>0) *blockMask|=1u<<sw.pin;  // moving toward this switch
  }
  publishHome(HomeStatus::Running,nullptr,*velocity);
  return true;
}

// Core 1: one 1 ms segment. Adopt any due trajectory, sample it, then step.
void __not_in_flash_func(motionCore1Loop)() {
  // More than half a segment late
  if (time_us_64() > segStart + SEG_US / 2) {
    // Fell behind (shouldn't happen): rejoin the segment grid
    segStart = time_us_64() / SEG_US * SEG_US;
    faults++;
  }
  uint64_t segEnd = segStart + SEG_US;

  Vec2 homeVelocity={0,0};
  uint32_t homeBlockMask=0;
  bool homingSegment=processHoming(time_us_64(),&homeVelocity,&homeBlockMask);

  // Adopt a submitted trajectory once its start time arrives
  if (!homingSegment && hasPending) {
    bool adopted = false;
    critical_section_enter_blocking(&lock);
    if (hasPending && pending.startUs <= segStart) {  // due this segment
      // A limit latch can only be cleared by bounded recovery, never SET_POS.
      if (!limitTrip) {
        active = pending;
        adopted = true;
        #ifdef COREXY_BENCH_MOTION_TIMING
        arrivalId = pendingArrivalId;
        #endif
      }
      hasPending = false;
    }
    critical_section_exit(&lock);
    #ifdef COREXY_BENCH_MOTION_TIMING
    // Benchmark: record the planned arrival time and endpoint in steps
    if (adopted && arrivalId >= 0) {
      Vec2 endpoint, velocity;
      float a, b;
      active.eval(active.arriveS, &endpoint, &velocity);
      xyToSteps(endpoint, &a, &b);
      arrivalTiming.plannedUs = active.startUs + uint64_t(active.arriveS * 1e6f);
      arrivalTiming.reachedUs = 0;
      arrivalTiming.targetA = lroundf(a);
      arrivalTiming.targetB = lroundf(b);
      arrivalFaults = faults;
      if (axA.count == arrivalTiming.targetA && axB.count == arrivalTiming.targetB)  // already there
        publishArrival("unmeasurable");
    }
    #endif
    if (adopted && active.resetSteps) {  // adopted a SET_POS hold
      // SET_POS: redefine where we are, no motion
      Vec2 p, v;
      float a, b;
      active.eval(0, &p, &v);
      xyToSteps(p, &a, &b);
      axA.count = lroundf(a);
      axB.count = lroundf(b);
      active.resetSteps = false;
    }
  }

  // Where the trajectory says we should be at the end of this segment
  float t = segEnd > active.startUs ? (segEnd - active.startUs) * 1e-6f : 0;
  Vec2 p, v;
  float a, b;
  if (homingSegment) { p=homeTarget; v=homeVelocity; }  // homing drives the target directly
  else active.eval(t, &p, &v);
  xyToSteps(p, &a, &b);
  startAxis(axA, lroundf(a) - axA.count);
  startAxis(axB, lroundf(b) - axB.count);
  qualifyNormalLimits(time_us_64());

  // Limit switches guarding the direction we're moving this segment
  uint32_t blockMask = homeBlockMask;
  for (int i = 0; i < NUM_LIMIT_SWITCHES; i++) {
    const LimitSwitch &s = LIMIT_SWITCHES[i];
    float d = s.axis == 'x' ? v.x : v.y;
    if (s.on && d * s.dir > 0) blockMask |= 1u << s.pin;  // moving toward this switch
  }

  // Steps left over at the end are picked up next segment, since the next
  // delta is measured from the actual count
  for (;;) {
    uint64_t now = time_us_64();
    if (now >= segEnd) break;  // segment over
    qualifyNormalLimits(now);
    // Limit tripped in normal motion: cancel steps and hold where we are
    if (!homingSegment && limitTrip) {
      axA.remaining=axB.remaining=0;
      gpio_put_masked((1u<<PIN_A_PUL)|(1u<<PIN_B_PUL),0);
      axA.high=axB.high=false;
      planHold(countedPosition(),&active);
      active.startUs=segStart; active.resetSteps=false;
    }
    // Homing: stop stepping as soon as a cancel arrives
    if (homingSegment) {
      critical_section_enter_blocking(&lock);
      bool cancelled=homeStopRequested;
      critical_section_exit(&lock);
      if (cancelled) axA.remaining=axB.remaining=0;  // drop this segment's steps
    }
    // Homing into a guarded switch: stop and hold
    if (homingSegment && blockMask && (motionSwitchInputs() & blockMask)) {
      // Moving into a pressed (or disconnected) switch: no more steps, hold here
      if (!homingSegment) limitTrip = motionSwitchInputs() & blockMask;
      axA.remaining = axB.remaining = 0;
      planHold(stepsToXY(axA.count, axB.count), &active);
      active.startUs = segStart;
      active.resetSteps = false;
      if (homingSegment) homeTarget=countedPosition();  // keep homing's target at the stop
      blockMask = 0;
    }
    service(axA, now);
    service(axB, now);
  }
  #ifdef COREXY_BENCH_MOTION_TIMING
  // Benchmark: publish the arrival outcome once it is known
  if (arrivalId >= 0) {
    switch (arrivalTiming.finishSegment(segEnd, faults != arrivalFaults || limitTrip)) {
      case ArrivalOutcome::Faulted: publishArrival("faulted"); break;
      case ArrivalOutcome::Measured: publishArrival("measured"); break;
      case ArrivalOutcome::Unmeasurable: publishArrival("unmeasurable"); break;
      case ArrivalOutcome::Pending: break;
    }
  }
  #endif
  segStart = segEnd;
}
