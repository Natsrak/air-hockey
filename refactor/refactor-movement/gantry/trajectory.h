// Trajectory planning for the CoreXY gantry. Plain C++, no Arduino calls, so
// it also builds on a PC for tests (see gantry/test/).
//
// A move goes from the current state (position, velocity) to a goal state
// (position, velocity) in a given time, as one cubic Hermite per axis. If it
// arrives moving, a braking piece follows that stops along a straight line at
// full deceleration, then the mallet holds. A new command replaces the
// trajectory from the commanded state at the handoff time, so motion stays
// continuous in position and velocity.
//
// Limits are checked per motor (A = x + y, B = x - y), which is what the
// motors care about, and the whole path, braking included, must stay inside
// the soft walls.
#pragma once

struct Vec2 {
  float x, y;
};

struct Limits {
  float vMax, aMax;                // per motor
  float xMin, xMax, yMin, yMax;    // mallet center
  float axMax = 1e30f, ayMax = 1e30f; // optional Cartesian acceleration limits
  bool strictYMin = false;         // optional per-MOVE lower path bound
};

// p(s) = c[0] + c[1] s + c[2] s^2 + c[3] s^3, s = t - t0, for t0 <= t < t1
struct Piece {
  float t0, t1;
  Vec2 c[4];
};

struct Trajectory {
  static const int MAX_PIECES = 3;
  Piece piece[MAX_PIECES];
  int n;
  float arriveS;   // time the goal state is reached
  float endS;      // time motion ends (after braking)
  // Set by the caller, not the planner:
  unsigned long long startUs;  // trajectory t = 0 on the Pico's microsecond clock
  bool resetSteps;             // core 1: set step counters to match this hold

  void eval(float t, Vec2 *pos, Vec2 *vel) const;
};

enum PlanResult {
  PLAN_OK = 0,
  PLAN_OUT_OF_BOUNDS,   // path or braking leaves the soft walls
  PLAN_TOO_FAST,        // a motor would exceed vMax
  PLAN_TOO_HARD,        // a motor would exceed aMax
  PLAN_BAD_TIME,        // T is not positive / too small to be meaningful
  PLAN_NO_SOLUTION,     // fastest-time search found nothing feasible
};

const char *planResultName(PlanResult r);

// Hold still at p.
void planHold(Vec2 p, Trajectory *out);

// (p0, v0) -> (p1, v1) in T seconds, then brake to a stop.
// T <= 0 means "as fast as the limits allow" (searched).
PlanResult planMove(Vec2 p0, Vec2 v0, Vec2 p1, Vec2 v1, float T,
                    const Limits &lim, Trajectory *out);

// Brake from (p0, v0) to a stop in a straight line at full deceleration.
PlanResult planStop(Vec2 p0, Vec2 v0, const Limits &lim, Trajectory *out);
