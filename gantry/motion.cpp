#include <Arduino.h>
#include <hardware/gpio.h>
#include <pico/critical_section.h>
#include <pico/time.h>
#include "config.h"
#include "motion.h"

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

// Shared mailbox fields are guarded by lock; homing engine is core-1 only.
static HomeSnapshot homeState={HomeStatus::Idle,0,homing::Phase::Idle,nullptr,{0,0}};
static bool homeStartRequested=false, homeStopRequested=false;
static bool homeActive=false;
static homing::Axis homeAxis;
static uint8_t homeAxisIndex=0;
static Vec2 homeTarget={0,0};
static uint32_t homeFaultBaseline=0;

uint32_t motionSwitchInputs() {
  uint32_t levels=gpio_get_all(), result=0;
  for (int i=0;i<NUM_LIMIT_SWITCHES;i++) {
    const auto &s=LIMIT_SWITCHES[i];
    if (s.on && bool(levels & (1u<<s.pin))==s.activeHigh) result|=1u<<s.pin;
  }
  return result;
}
HomeSnapshot motionHomeSnapshot() {
  critical_section_enter_blocking(&lock);
  HomeSnapshot result=homeState;
  critical_section_exit(&lock);
  return result;
}
bool motionHomeStart() {
  if (!home_settings::ENABLED) return false;
  critical_section_enter_blocking(&lock);
  bool ok=homeState.status!=HomeStatus::Running && homeState.status!=HomeStatus::Queued;
  if (ok) {
    homeStartRequested=true;
    homeStopRequested=false;
    homeState={HomeStatus::Queued,0,homing::Phase::Idle,nullptr,{0,0}};
  }
  critical_section_exit(&lock);
  return ok;
}
void motionHomeStop() {
  critical_section_enter_blocking(&lock);
  homeStopRequested=true;
  critical_section_exit(&lock);
}

// ---------- kinematics

void xyToSteps(Vec2 p, float *a, float *b) {
  float px = p.x * X_SIGN, py = p.y * Y_SIGN;
  float mx = SWAP_XY ? py : px;
  float my = SWAP_XY ? px : py;
  *a = (mx + my) * STEPS_PER_MM;  // CoreXY: A = x + y, B = x - y
  *b = (mx - my) * STEPS_PER_MM;
}

Vec2 stepsToXY(int32_t a, int32_t b) {
  float mx = (a + b) / (2.0f * STEPS_PER_MM);
  float my = (a - b) / (2.0f * STEPS_PER_MM);
  float px = SWAP_XY ? my : mx;
  float py = SWAP_XY ? mx : my;
  return {px * X_SIGN, py * Y_SIGN};
}

// ---------- core 0 side

bool motionReady() { return ready; }

void motionSubmit(const Trajectory &t) {
  critical_section_enter_blocking(&lock);
  pending = t;
  hasPending = true;
  critical_section_exit(&lock);
}

void motionReadSteps(int32_t *a, int32_t *b) {
  *a = axA.count;
  *b = axB.count;
}

uint32_t motionFaults() { return faults; }

uint32_t motionLimitTrip() { return limitTrip; }

// ---------- core 1 side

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

void motionCore1Setup() {
  initAxis(axA, PIN_A_PUL, PIN_A_DIR);
  initAxis(axB, PIN_B_PUL, PIN_B_DIR);
  for (int i = 0; i < NUM_LIMIT_SWITCHES; i++) {
    if (!LIMIT_SWITCHES[i].on) continue;
    gpio_init(LIMIT_SWITCHES[i].pin);
    gpio_set_dir(LIMIT_SWITCHES[i].pin, GPIO_IN);
    gpio_pull_up(LIMIT_SWITCHES[i].pin);
  }
  critical_section_init(&lock);
  planHold({0, 0}, &active);
  active.startUs = 0;
  active.resetSteps = false;
  segStart = (time_us_64() / SEG_US + 1) * SEG_US;
  ready = true;
}

// Schedules |delta| steps evenly across the segment starting at segStart
static void startAxis(Axis &ax, int32_t delta) {
  if (delta > MAX_STEPS_PER_SEG)  { delta = MAX_STEPS_PER_SEG;  faults++; }
  if (delta < -MAX_STEPS_PER_SEG) { delta = -MAX_STEPS_PER_SEG; faults++; }
  ax.remaining = delta > 0 ? delta : -delta;
  if (delta == 0) return;

  uint64_t first = segStart;
  int sign = delta > 0 ? 1 : -1;
  if (sign != ax.dirSign) {
    // Finish any pulse in flight, then give DIR its setup time
    if (ax.high) {
      while (time_us_64() < ax.pulseOffUs) {}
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
  if (ax.nextQ16 < (first << 16)) ax.nextQ16 = first << 16;
}

static inline void __not_in_flash_func(service)(Axis &ax, uint64_t now) {
  if (ax.high) {
    if (now >= ax.pulseOffUs) {
      gpio_put(ax.pul, 0);
      ax.high = false;
      ax.lowUntilUs = now + MIN_LOW_US;
    }
  } else if (ax.remaining > 0 && now >= ax.lowUntilUs && (now << 16) >= ax.nextQ16) {
    gpio_put(ax.pul, 1);
    ax.high = true;
    ax.pulseOffUs = now + PULSE_US;
    ax.count += ax.dirSign;
    ax.remaining--;
    ax.nextQ16 += ax.intervalQ16;
  }
}

static Vec2 countedPosition() { return stepsToXY(axA.count,axB.count); }
static void publishHome(HomeStatus status,const char *error=nullptr,Vec2 velocity={0,0}) {
  critical_section_enter_blocking(&lock);
  homeState={status,homeAxisIndex,homeAxis.phase(),error,velocity};
  critical_section_exit(&lock);
}
static void finishHome(const char *error) {
  homeActive=false;
  axA.remaining=axB.remaining=0;
  homeTarget=countedPosition();
  planHold(homeTarget,&active);
  active.startUs=segStart;
  active.resetSteps=false;
  publishHome(error?HomeStatus::Error:HomeStatus::Done,error);
}
static bool beginHomeAxis(uint64_t now) {
  const auto &h=home_settings::AXES[homeAxisIndex];
  homeAxis=homing::Axis();
  Vec2 p=countedPosition();
  return homeAxis.start(h.motion,(motionSwitchInputs()&h.referenceMask)!=0,
                        h.axis=='x'?p.x:p.y,uint32_t(now/1000));
}
static bool processHoming(uint64_t now,Vec2 *velocity,uint32_t *blockMask) {
  bool start=false, stop=false;
  critical_section_enter_blocking(&lock);
  start=homeStartRequested; homeStartRequested=false;
  stop=homeStopRequested; homeStopRequested=false;
  if (start) hasPending=false;
  critical_section_exit(&lock);
  if (stop && (homeActive || start)) {
    homeAxis.cancel(); finishHome("cancelled"); return true;
  }
  if (start) {
    homeActive=true; homeAxisIndex=0; limitTrip=0;
    homeFaultBaseline=faults; homeTarget=countedPosition();
    if (!beginHomeAxis(now)) { finishHome("invalid_home_config"); return true; }
  }
  if (!homeActive) return false;
  if (faults!=homeFaultBaseline) { finishHome("step_timing_fault"); return true; }
  uint32_t inputs=motionSwitchInputs();
  // Opposite endpoint pairs must never be active together, on either axis.
  for (const auto &h:home_settings::AXES) {
    if ((inputs&h.referenceMask) && (inputs&h.oppositeMask)) {
      finishHome("conflicting_switches"); return true;
    }
  }
  const auto &h=home_settings::AXES[homeAxisIndex];
  Vec2 p=countedPosition();
  auto previousPhase=homeAxis.phase();
  auto out=homeAxis.update((inputs&h.referenceMask)!=0,(inputs&h.oppositeMask)!=0,
                           h.axis=='x'?p.x:p.y,uint32_t(now/1000));
  if (out.error) { finishHome(out.error); return true; }
  // Strict mode requires both; first-pressed mode accepts any reference input.
  if (home_settings::REQUIRE_ALL_REFERENCE && ((previousPhase==homing::Phase::Seek && homeAxis.phase()==homing::Phase::Release) || out.setCoordinate) &&
      (inputs&h.referenceMask) && (inputs&h.referenceMask)!=h.referenceMask) {
    finishHome("paired_switch_mismatch"); return true;
  }
  if (out.setCoordinate) {
    if (h.axis=='x') p.x=out.coordinateMm; else p.y=out.coordinateMm;
    float a,b; xyToSteps(p,&a,&b);
    axA.count=lroundf(a); axB.count=lroundf(b);
    homeTarget=countedPosition();
  }
  if (out.done) {
    if (++homeAxisIndex==2) {
      homeAxisIndex=1;
      p=countedPosition();
      if (motionSwitchInputs()) finishHome("switch_still_active");
      else if (p.x<home_settings::XMIN || p.x>home_settings::XMAX ||
               p.y<home_settings::YMIN || p.y>home_settings::YMAX) finishHome("home_outside_workspace");
      else finishHome(nullptr);
      return true;
    }
    homeTarget=countedPosition();
    if (!beginHomeAxis(now)) finishHome("invalid_home_config");
    else publishHome(HomeStatus::Running);
    return true;
  }
  *velocity={0,0};
  if (h.axis=='x') velocity->x=out.velocity; else velocity->y=out.velocity;
  if (out.velocity==0) homeTarget=countedPosition();
  else {
    if (h.axis=='x') homeTarget.x+=out.velocity*(SEG_US*1e-6f);
    else homeTarget.y+=out.velocity*(SEG_US*1e-6f);
  }
  for (int i=0;i<NUM_LIMIT_SWITCHES;i++) {
    const auto &sw=LIMIT_SWITCHES[i];
    float v=sw.axis=='x'?velocity->x:velocity->y;
    if (sw.on && v*sw.dir>0) *blockMask|=1u<<sw.pin;
  }
  publishHome(HomeStatus::Running,nullptr,*velocity);
  return true;
}

void __not_in_flash_func(motionCore1Loop)() {
  if (time_us_64() > segStart + SEG_US / 2) {
    // Fell behind (shouldn't happen): rejoin the segment grid
    segStart = time_us_64() / SEG_US * SEG_US;
    faults++;
  }
  uint64_t segEnd = segStart + SEG_US;

  Vec2 homeVelocity={0,0};
  uint32_t homeBlockMask=0;
  bool homingSegment=processHoming(time_us_64(),&homeVelocity,&homeBlockMask);

  if (!homingSegment && hasPending) {
    bool adopted = false;
    critical_section_enter_blocking(&lock);
    if (hasPending && pending.startUs <= segStart) {
      // After a limit trip, only SET_POS (resetSteps) is accepted
      if (!limitTrip || pending.resetSteps) {
        active = pending;
        adopted = true;
      }
      hasPending = false;
    }
    critical_section_exit(&lock);
    if (adopted && active.resetSteps) {
      // SET_POS: redefine where we are, no motion
      Vec2 p, v;
      float a, b;
      active.eval(0, &p, &v);
      xyToSteps(p, &a, &b);
      axA.count = lroundf(a);
      axB.count = lroundf(b);
      active.resetSteps = false;
      limitTrip = 0;
    }
  }

  // Where the trajectory says we should be at the end of this segment
  float t = segEnd > active.startUs ? (segEnd - active.startUs) * 1e-6f : 0;
  Vec2 p, v;
  float a, b;
  if (homingSegment) { p=homeTarget; v=homeVelocity; }
  else active.eval(t, &p, &v);
  xyToSteps(p, &a, &b);
  startAxis(axA, lroundf(a) - axA.count);
  startAxis(axB, lroundf(b) - axB.count);

  // Limit switches guarding the direction we're moving this segment
  uint32_t blockMask = homeBlockMask;
  for (int i = 0; i < NUM_LIMIT_SWITCHES; i++) {
    const LimitSwitch &s = LIMIT_SWITCHES[i];
    float d = s.axis == 'x' ? v.x : v.y;
    if (s.on && d * s.dir > 0) blockMask |= 1u << s.pin;
  }

  // Steps left over at the end are picked up next segment, since the next
  // delta is measured from the actual count
  for (;;) {
    uint64_t now = time_us_64();
    if (now >= segEnd) break;
    if (homingSegment) {
      critical_section_enter_blocking(&lock);
      bool cancelled=homeStopRequested;
      critical_section_exit(&lock);
      if (cancelled) axA.remaining=axB.remaining=0;
    }
    if (blockMask && (motionSwitchInputs() & blockMask)) {
      // Moving into a pressed (or disconnected) switch: no more steps, hold here
      if (!homingSegment) limitTrip = motionSwitchInputs() & blockMask;
      axA.remaining = axB.remaining = 0;
      planHold(stepsToXY(axA.count, axB.count), &active);
      active.startUs = segStart;
      active.resetSteps = false;
      if (homingSegment) homeTarget=countedPosition();
      blockMask = 0;
    }
    service(axA, now);
    service(axB, now);
  }
  segStart = segEnd;
}
