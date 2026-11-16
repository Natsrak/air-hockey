// PC test for the planner in ../trajectory.cpp (arduino-cli ignores this folder).
//   macOS:   clang++ -std=c++17 -I.. test_trajectory.cpp ../trajectory.cpp -o t && ./t
//   Windows: pip install ziglang, then
//            python -m ziglang c++ -std=c++17 -I.. test_trajectory.cpp ../trajectory.cpp -o t.exe && t.exe
#include <math.h>
#include <initializer_list>
#include <stdio.h>
#include "trajectory.h"

static int failures = 0;
#define CHECK(cond, ...)                                       \
  do {                                                         \
    if (!(cond)) {                                             \
      failures++;                                              \
      printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);   \
      printf(__VA_ARGS__);                                     \
      printf("\n");                                            \
    }                                                          \
  } while (0)

// Game-ish limits and the soft walls from config.h
static const Limits LIM = {2000, 20000, 54.5f, 600.5f, 54.5f, 600};

static float dist(Vec2 a, Vec2 b) { return hypotf(a.x - b.x, a.y - b.y); }

// Samples the whole trajectory: per-motor speed and accel within limits,
// position inside the walls, eval's velocity matches the position's slope.
static void checkSampled(const Trajectory &tr, const char *name) {
  const float dt = 1e-4f;
  float worstV = 0, worstA = 0;
  Vec2 pPrev, vPrev;
  tr.eval(0, &pPrev, &vPrev);
  for (float t = dt; t <= tr.endS + 0.05f; t += dt) {
    Vec2 p, v;
    tr.eval(t, &p, &v);
    float vA = v.x + v.y, vB = v.x - v.y;
    worstV = fmaxf(worstV, fmaxf(fabsf(vA), fabsf(vB)));
    // Finite-difference accel, skipping the piece boundaries
    float aA = ((v.x + v.y) - (vPrev.x + vPrev.y)) / dt;
    float aB = ((v.x - v.y) - (vPrev.x - vPrev.y)) / dt;
    bool nearJoint = false;
    for (int i = 0; i < tr.n; i++)
      if (fabsf(t - tr.piece[i].t0) < 2 * dt) nearJoint = true;
    if (!nearJoint) worstA = fmaxf(worstA, fmaxf(fabsf(aA), fabsf(aB)));
    float slope = dist(p, pPrev) / dt, speed = hypotf(v.x, v.y);
    CHECK(fabsf(slope - speed) < 0.02f * speed + 5, "%s t=%.4f slope %.1f vs v %.1f", name, t, slope, speed);
    CHECK(p.x >= LIM.xMin - 0.6f && p.x <= LIM.xMax + 0.6f && p.y >= LIM.yMin - 0.6f &&
              p.y <= LIM.yMax + 0.6f,
          "%s t=%.4f out of walls (%.1f, %.1f)", name, t, p.x, p.y);
    pPrev = p;
    vPrev = v;
  }
  CHECK(worstV <= LIM.vMax * 1.002f, "%s motor speed %.1f", name, worstV);
  CHECK(worstA <= LIM.aMax * 1.01f, "%s motor accel %.1f", name, worstA);
  Vec2 pEnd, vEnd;
  tr.eval(tr.endS + 1, &pEnd, &vEnd);
  CHECK(hypotf(vEnd.x, vEnd.y) == 0, "%s still moving at the end", name);
  printf("  %-28s arrive %6.1f ms  stop %6.1f ms  peak motor v %6.0f  a %6.0f\n", name,
         tr.arriveS * 1e3f, tr.endS * 1e3f, worstV, worstA);
}

static void checkArrival(const Trajectory &tr, Vec2 p1, Vec2 v1, const char *name) {
  Vec2 p, v;
  tr.eval(tr.arriveS, &p, &v);
  CHECK(dist(p, p1) < 0.01f, "%s arrives at (%.2f, %.2f)", name, p.x, p.y);
  CHECK(dist(v, v1) < 0.5f, "%s arrival velocity (%.1f, %.1f)", name, v.x, v.y);
}

int main() {
  Trajectory tr;
  const Vec2 ZERO = {0, 0};

  printf("rest to rest, fastest\n");
  {
    Vec2 p0 = {100, 100}, p1 = {400, 300};
    CHECK(planMove(p0, ZERO, p1, ZERO, 0, LIM, &tr) == PLAN_OK, "plan");
    checkArrival(tr, p1, ZERO, "diag-ish 360 mm");
    checkSampled(tr, "diag-ish 360 mm");
    // Fastest really is near-minimal: 3% faster must fail
    Trajectory t2;
    CHECK(planMove(p0, ZERO, p1, ZERO, tr.arriveS * 0.97f, LIM, &t2) != PLAN_OK, "not minimal");
  }

  printf("axis vs diagonal (diagonal should be ~1.19x slower)\n");
  {
    Trajectory ax, dg;
    planMove({200, 200}, ZERO, {400, 200}, ZERO, 0, LIM, &ax);
    planMove({200, 200}, ZERO, {341.42f, 341.42f}, ZERO, 0, LIM, &dg);
    checkSampled(ax, "200 mm along x");
    checkSampled(dg, "200 mm diagonal");
    float ratio = dg.arriveS / ax.arriveS;
    CHECK(ratio > 1.15f && ratio < 1.23f, "ratio %.3f", ratio);
  }

  printf("arrive moving, then brake\n");
  {
    Vec2 p0 = {300, 100}, p1 = {300, 400}, v1 = {0, 800};
    CHECK(planMove(p0, ZERO, p1, v1, 0.4f, LIM, &tr) == PLAN_OK, "plan");
    checkArrival(tr, p1, v1, "strike +y 800 mm/s");
    checkSampled(tr, "strike +y 800 mm/s");
    Vec2 pEnd, vEnd;
    tr.eval(10, &pEnd, &vEnd);
    // Both motors at 800 mm/s, decel 20000: Tb = 40 ms, 16 mm
    CHECK(fabsf(pEnd.y - 416) < 0.1f, "stopped at y=%.2f", pEnd.y);

    float h = 0.6f;  // diagonal-ish strike
    Vec2 v2 = {1000 * cosf(h), 1000 * sinf(h)};
    CHECK(planMove({200, 150}, ZERO, {350, 350}, v2, 0, LIM, &tr) == PLAN_OK, "plan");
    checkArrival(tr, {350, 350}, v2, "strike 1000 mm/s @0.6 rad");
    checkSampled(tr, "strike 1000 mm/s @0.6 rad");
  }

  printf("rejections\n");
  {
    // 20 mm in 30 ms: peak speed 1000 is fine, accel 6D/T^2 = 133k is not
    CHECK(planMove({100, 100}, ZERO, {120, 100}, ZERO, 0.03f, LIM, &tr) == PLAN_TOO_HARD, "too hard");
    CHECK(planMove({100, 100}, ZERO, {700, 300}, ZERO, 1.0f, LIM, &tr) == PLAN_OUT_OF_BOUNDS, "past x wall");
    // Arrives 10 mm from the y limit at 1500 mm/s: braking needs ~56 mm
    CHECK(planMove({300, 200}, ZERO, {300, 590}, {0, 1500}, 0.5f, LIM, &tr) == PLAN_OUT_OF_BOUNDS,
          "braking overruns");
    Limits slow = LIM;
    slow.aMax = 1e6f;
    slow.vMax = 300;
    CHECK(planMove({100, 100}, ZERO, {500, 100}, ZERO, 0.5f, slow, &tr) == PLAN_TOO_FAST, "too fast");
    CHECK(planMove({100, 100}, ZERO, {500, 100}, {0, 0}, 0.0005f, LIM, &tr) == PLAN_BAD_TIME, "bad T");
    // Arrive at a wall going into it: no T works
    CHECK(planMove({300, 300}, ZERO, {600, 300}, {1500, 0}, 0, LIM, &tr) == PLAN_NO_SOLUTION,
          "no solution");
  }

  printf("replanning mid-move is continuous\n");
  {
    Trajectory a, b;
    planMove({100, 100}, ZERO, {500, 400}, ZERO, 0, LIM, &a);
    float th = a.arriveS * 0.4f;
    Vec2 p, v;
    a.eval(th, &p, &v);
    CHECK(planMove(p, v, {150, 450}, ZERO, 0, LIM, &b) == PLAN_OK, "replan");
    Vec2 pb, vb;
    b.eval(0, &pb, &vb);
    CHECK(dist(p, pb) < 1e-3f && dist(v, vb) < 1e-3f, "jump at handoff");
    checkSampled(b, "replan to (150, 450)");
  }

  printf("stop\n");
  {
    Vec2 p = {300, 300}, v = {-700, 900};
    CHECK(planStop(p, v, LIM, &tr) == PLAN_OK, "stop");
    checkSampled(tr, "stop from 1138 mm/s");
    CHECK(planStop({300, 590}, {0, 1500}, LIM, &tr) == PLAN_OUT_OF_BOUNDS, "stop into wall");
    planHold({200, 200}, &tr);
    Vec2 ph, vh;
    tr.eval(3, &ph, &vh);
    CHECK(dist(ph, {200, 200}) == 0 && vh.x == 0 && vh.y == 0, "hold");
  }

  printf("independent Cartesian acceleration limits\n");
  {
    Limits axes = LIM; axes.axMax=10000; axes.ayMax=2500;
    Trajectory x, y;
    CHECK(planMove({200,200}, ZERO, {300,200}, ZERO, 0, axes, &x)==PLAN_OK, "X plan");
    CHECK(planMove({200,200}, ZERO, {200,300}, ZERO, 0, axes, &y)==PLAN_OK, "Y plan");
    CHECK(y.arriveS > x.arriveS*1.98f && y.arriveS < x.arriveS*2.02f, "axis timing");
    CHECK(planMove({200,200}, ZERO, {200,300}, ZERO, x.arriveS, axes, &tr)==PLAN_TOO_HARD, "Y limit enforced");
    CHECK(planStop({200,200}, {400,400}, axes, &tr)==PLAN_OK, "axis brake");
    CHECK(fabsf(tr.endS-0.16f)<1e-5f, "Y controls brake duration");
    CHECK(planMove({200,200}, ZERO, {300,300}, ZERO, 0, axes, &tr)==PLAN_OK, "diagonal");
    for (int i=0; i<tr.n-1; ++i) {
      const Piece &pc=tr.piece[i];
      for (float t : {0.0f, pc.t1-pc.t0}) {
        float ax=2*pc.c[2].x+6*pc.c[3].x*t;
        float ay=2*pc.c[2].y+6*pc.c[3].y*t;
        CHECK(fabsf(ax)<=axes.axMax*1.002f && fabsf(ay)<=axes.ayMax*1.002f, "axis bounds");
        CHECK(fabsf(ax+ay)<=axes.aMax*1.002f && fabsf(ax-ay)<=axes.aMax*1.002f, "motor bounds");
      }
    }
  }

  printf("tuned robot limits and diagonal braking\n");
  {
    Limits tuned = {1500, 11000, 54.5f, 600.5f, 54.5f, 600, 11000, 7000};
    Trajectory x, y, diagonal;
    CHECK(planMove({300,300}, ZERO, {350,300}, ZERO, 0, tuned, &x)==PLAN_OK, "tuned X");
    CHECK(planMove({300,300}, ZERO, {300,350}, ZERO, 0, tuned, &y)==PLAN_OK, "tuned Y");
    CHECK(planMove({300,300}, ZERO, {350,350}, ZERO, 0, tuned, &diagonal)==PLAN_OK, "tuned diagonal");
    CHECK(x.endS < y.endS && y.endS < diagonal.endS, "tuned directional timing");
    CHECK(planStop({300,300}, {400,400}, tuned, &tr)==PLAN_OK, "tuned brake");
    CHECK(fabsf(tr.endS-800.0f/11000)<1e-5f, "motor limit controls diagonal brake");
  }

  printf(failures ? "\n%d FAILED\n" : "\nall passed\n", failures);
  return failures != 0;
}
