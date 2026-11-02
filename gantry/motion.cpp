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
  gpio_init(ax.pul);
  gpio_set_dir(ax.pul, GPIO_OUT);
  gpio_put(ax.pul, 0);
  gpio_init(ax.dir);
  gpio_set_dir(ax.dir, GPIO_OUT);
  gpio_put(ax.dir, 0);
}

void motionCore1Setup() {
  initAxis(axA, PIN_A_PUL, PIN_A_DIR);
  initAxis(axB, PIN_B_PUL, PIN_B_DIR);
  for (int i = 0; i < NUM_LIMIT_SWITCHES; i++) {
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

void __not_in_flash_func(motionCore1Loop)() {
  if (time_us_64() > segStart + SEG_US / 2) {
    // Fell behind (shouldn't happen): rejoin the segment grid
    segStart = time_us_64() / SEG_US * SEG_US;
    faults++;
  }
  uint64_t segEnd = segStart + SEG_US;

  if (hasPending) {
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
  active.eval(t, &p, &v);
  xyToSteps(p, &a, &b);
  startAxis(axA, lroundf(a) - axA.count);
  startAxis(axB, lroundf(b) - axB.count);

  // Limit switches guarding the direction we're moving this segment
  uint32_t blockMask = 0;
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
    if (blockMask && (gpio_get_all() & blockMask)) {
      // Moving into a pressed (or disconnected) switch: no more steps, hold here
      limitTrip = gpio_get_all() & blockMask;
      axA.remaining = axB.remaining = 0;
      planHold(stepsToXY(axA.count, axB.count), &active);
      active.startUs = segStart;
      active.resetSteps = false;
      blockMask = 0;
    }
    service(axA, now);
    service(axB, now);
  }
  segStart = segEnd;
}
