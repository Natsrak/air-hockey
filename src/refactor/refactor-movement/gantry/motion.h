// Step generation on core 1, plus the handoff of trajectories from core 0.
//
// Core 1 does nothing but this: every SEG_US it samples the active trajectory
// at the end of the segment, converts to motor steps, and spreads the steps
// needed to get there evenly across the segment, busy-waiting on the
// microsecond timer. Nothing else runs on core 1, so serial traffic and JSON
// parsing on core 0 can't cause step jitter.
#pragma once
#include <stdint.h>
#include "trajectory.h"
#include "homing.h"

// Table-frame position <-> motor steps (applies SWAP_XY / X_SIGN / Y_SIGN)
void xyToSteps(Vec2 p, float *a, float *b);
Vec2 stepsToXY(int32_t a, int32_t b);

// Core 0 side
bool motionReady();                          // true once core 1 has started
void motionSubmit(const Trajectory &t, long arrivalId = -1); // adopts at t.startUs
#ifdef COREXY_BENCH_MOTION_TIMING
struct MotionArrival {
  long id;
  uint64_t observedUs;
  const char *status;
};
bool motionTakeArrival(MotionArrival &result);
#endif
void motionReadSteps(int32_t *a, int32_t *b);
uint32_t motionFaults();                     // count of clamped or late segments
// GPIO mask of the limit switch(es) that stopped motion, 0 if none. Stays set
// (and core 1 ignores new trajectories) until bounded recovery starts. SET_POS cannot clear it.
uint32_t motionLimitTrip();
uint32_t motionQualifiedSwitchInputs();

// Core 1 side
void motionCore1Setup();
void motionCore1Loop();                      // runs one segment

// Core-1 homing mailbox. Requests never send normal MOVE trajectories.
enum class HomeStatus { Idle, Queued, Running, Done, Error };
struct HomeSnapshot {
  HomeStatus status;
  uint8_t axisIndex;
  homing::Phase phase;
  const char *error;
  Vec2 velocity;
  uint32_t unexpectedSwitchMask=0;
  uint32_t warningMask=0;
  uint8_t warningAxis=0;
  homing::Phase warningPhase=homing::Phase::Idle;
};
bool motionHomeStart(bool backoffOnly=false);
bool motionCanBackOffLimit(uint32_t trip, uint32_t inputs);
void motionHomeStop();
HomeSnapshot motionHomeSnapshot(bool consumeWarning=false);
uint32_t motionSwitchInputs();  // GPIO mask of active configured switches
