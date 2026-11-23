#include "trajectory.h"
#include <math.h>

static const float FOREVER   = 1e30f;
static const float LIMIT_TOL = 1.001f;  // float slop on vel/accel checks
static const float BOUND_TOL = 0.5f;    // mm

const char *planResultName(PlanResult r) {
  switch (r) {
    case PLAN_OK:            return "ok";
    case PLAN_OUT_OF_BOUNDS: return "out_of_bounds";
    case PLAN_TOO_FAST:      return "too_fast";
    case PLAN_TOO_HARD:      return "too_hard";
    case PLAN_BAD_TIME:      return "bad_time";
    case PLAN_NO_SOLUTION:   return "no_solution";
  }
  return "unknown";
}

void Trajectory::eval(float t, Vec2 *pos, Vec2 *vel) const {
  int i = 0;
  while (i < n - 1 && t >= piece[i].t1) i++;
  const Piece &pc = piece[i];
  float s = t - pc.t0;
  if (s < 0) s = 0;
  const Vec2 *c = pc.c;
  pos->x = c[0].x + s * (c[1].x + s * (c[2].x + s * c[3].x));
  pos->y = c[0].y + s * (c[1].y + s * (c[2].y + s * c[3].y));
  vel->x = c[1].x + s * (2 * c[2].x + 3 * c[3].x * s);
  vel->y = c[1].y + s * (2 * c[2].y + 3 * c[3].y * s);
}

// ---------- checks on one cubic: m[0] + m[1] s + m[2] s^2 + m[3] s^3, s in [0, L]

static float cubicAt(const float m[4], float s) {
  return m[0] + s * (m[1] + s * (m[2] + s * m[3]));
}

static float derivAt(const float m[4], float s) {
  return m[1] + s * (2 * m[2] + 3 * m[3] * s);
}

static float maxAbsVel(const float m[4], float L) {
  float best = fmaxf(fabsf(m[1]), fabsf(derivAt(m, L)));
  if (m[3] != 0) {
    float s = -m[2] / (3 * m[3]);  // velocity extremum
    if (s > 0 && s < L) best = fmaxf(best, fabsf(derivAt(m, s)));
  }
  return best;
}

// Acceleration is linear in s, so the extremes are at the ends
static float maxAbsAcc(const float m[4], float L) {
  return fmaxf(fabsf(2 * m[2]), fabsf(2 * m[2] + 6 * m[3] * L));
}

static bool inside(float v, float lo, float hi, float lowerTol) {
  return v >= lo - lowerTol && v <= hi + BOUND_TOL;
}

// Checks the ends and every interior turning point (roots of p'(s) = 0)
static bool inRange(const float m[4], float L, float lo, float hi, float lowerTol=BOUND_TOL) {
  if (!inside(cubicAt(m, 0), lo, hi, lowerTol) ||
      !inside(cubicAt(m, L), lo, hi, lowerTol)) return false;
  float qa = 3 * m[3], qb = 2 * m[2], qc = m[1];
  float roots[2];
  int nr = 0;
  if (qa == 0) {
    if (qb != 0) roots[nr++] = -qc / qb;
  } else {
    float disc = qb * qb - 4 * qa * qc;
    if (disc >= 0) {
      // Numerically stable form of the quadratic formula
      float q = -0.5f * (qb + copysignf(sqrtf(disc), qb));
      roots[nr++] = q / qa;
      if (q != 0) roots[nr++] = qc / q;
    }
  }
  for (int i = 0; i < nr; i++) {
    float s = roots[i];
    if (s > 0 && s < L && !inside(cubicAt(m, s), lo, hi, lowerTol)) return false;
  }
  return true;
}

static PlanResult checkPiece(const Piece &pc, const Limits &lim) {
  float L = pc.t1 - pc.t0;
  float mx[4], my[4], mA[4], mB[4];
  for (int k = 0; k < 4; k++) {
    mx[k] = pc.c[k].x;
    my[k] = pc.c[k].y;
    mA[k] = mx[k] + my[k];  // CoreXY: A = x + y, B = x - y
    mB[k] = mx[k] - my[k];
  }
  if (maxAbsVel(mA, L) > lim.vMax * LIMIT_TOL || maxAbsVel(mB, L) > lim.vMax * LIMIT_TOL)
    return PLAN_TOO_FAST;
  if (maxAbsAcc(mA, L) > lim.aMax * LIMIT_TOL || maxAbsAcc(mB, L) > lim.aMax * LIMIT_TOL)
    return PLAN_TOO_HARD;
  if (maxAbsAcc(mx, L) > lim.axMax * LIMIT_TOL || maxAbsAcc(my, L) > lim.ayMax * LIMIT_TOL)
    return PLAN_TOO_HARD;
  if (!inRange(mx, L, lim.xMin, lim.xMax) ||
      !inRange(my, L, lim.yMin, lim.yMax, lim.strictYMin ? 0.001f : BOUND_TOL))
    return PLAN_OUT_OF_BOUNDS;
  return PLAN_OK;
}

// ---------- building pieces

// Straight-line stop respecting both motor and Cartesian acceleration limits.
// All velocity components scale together. Returns pieces added.
static int addBrake(Vec2 p, Vec2 v, float t0, const Limits &lim, Piece *pc) {
  float vm = fmaxf(fabsf(v.x + v.y), fabsf(v.x - v.y));  // fastest motor
  if (vm < 1e-3f) return 0;
  float Tb = fmaxf(vm / lim.aMax,
                   fmaxf(fabsf(v.x) / lim.axMax, fabsf(v.y) / lim.ayMax));
  pc->t0 = t0;
  pc->t1 = t0 + Tb;
  pc->c[0] = p;
  pc->c[1] = v;
  pc->c[2] = {-v.x / (2 * Tb), -v.y / (2 * Tb)};
  pc->c[3] = {0, 0};
  return 1;
}

static void setHold(Piece *pc, float t0, Vec2 p) {
  pc->t0 = t0;
  pc->t1 = FOREVER;
  pc->c[0] = p;
  pc->c[1] = pc->c[2] = pc->c[3] = {0, 0};
}

// Appends brake + hold after piece[n-1], which must end at (p, v), then checks
// every moving piece.
static PlanResult finish(Trajectory *out, Vec2 p, Vec2 v, const Limits &lim) {
  float t = out->n ? out->piece[out->n - 1].t1 : 0;
  out->arriveS = t;
  if (addBrake(p, v, t, lim, &out->piece[out->n])) {
    const Piece &b = out->piece[out->n];
    float Tb = b.t1 - b.t0;
    p = {p.x + v.x * Tb / 2, p.y + v.y * Tb / 2};
    t = b.t1;
    out->n++;
  }
  out->endS = t;
  setHold(&out->piece[out->n++], t, p);
  for (int i = 0; i < out->n - 1; i++) {
    PlanResult r = checkPiece(out->piece[i], lim);
    if (r != PLAN_OK) return r;
  }
  return PLAN_OK;
}

static PlanResult build(Vec2 p0, Vec2 v0, Vec2 p1, Vec2 v1, float T,
                        const Limits &lim, Trajectory *out) {
  // Cubic Hermite: matches position and velocity at both ends
  Vec2 D = {p1.x - p0.x, p1.y - p0.y};
  Piece &h = out->piece[0];
  h.t0 = 0;
  h.t1 = T;
  h.c[0] = p0;
  h.c[1] = v0;
  h.c[2] = {(3 * D.x - (2 * v0.x + v1.x) * T) / (T * T),
            (3 * D.y - (2 * v0.y + v1.y) * T) / (T * T)};
  h.c[3] = {(-2 * D.x + (v0.x + v1.x) * T) / (T * T * T),
            (-2 * D.y + (v0.y + v1.y) * T) / (T * T * T)};
  out->n = 1;
  return finish(out, p1, v1, lim);
}

void planHold(Vec2 p, Trajectory *out) {
  out->n = 0;
  out->arriveS = out->endS = 0;
  setHold(&out->piece[out->n++], 0, p);
}

PlanResult planMove(Vec2 p0, Vec2 v0, Vec2 p1, Vec2 v1, float T,
                    const Limits &lim, Trajectory *out) {
  if (T > 0) {
    if (T < 1e-3f) return PLAN_BAD_TIME;
    return build(p0, v0, p1, v1, T, lim, out);
  }
  // Fastest feasible T: coarse geometric scan, then bisect between the last
  // failure and the first success. Feasibility isn't monotonic in T when the
  // goal velocity is nonzero, so this finds the first window, not every one.
  const float T_START = 0.01f, T_LIMIT = 5.0f, STEP = 1.25f;
  float lo = 0, hi = 0;
  for (float t = T_START; t <= T_LIMIT; t *= STEP) {
    if (build(p0, v0, p1, v1, t, lim, out) == PLAN_OK) { hi = t; break; }
    lo = t;
  }
  if (hi == 0) return PLAN_NO_SOLUTION;
  if (lo > 0) {
    for (int i = 0; i < 8; i++) {
      float mid = 0.5f * (lo + hi);
      if (build(p0, v0, p1, v1, mid, lim, out) == PLAN_OK) hi = mid; else lo = mid;
    }
  }
  return build(p0, v0, p1, v1, hi, lim, out);
}

PlanResult planStop(Vec2 p0, Vec2 v0, const Limits &lim, Trajectory *out) {
  out->n = 0;
  return finish(out, p0, v0, lim);
}
