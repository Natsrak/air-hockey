// Air hockey gantry controller: Raspberry Pi Pico W (RP2040) + 2x DM542T/TE
// through a 74AHCT125.
// Board: Earle Philhower arduino-pico, --fqbn rp2040:rp2040:rpipicow (no FreeRTOS)
// Library: ArduinoJson (v7)
//
// Core 0 (this file): serial protocol, planning, state reports.
// Core 1 (motion.cpp): step generation only.
// Protocol: JSON lines over USB serial, see docs/serial-protocol.md.
// Wire units are mm, ms, mm/ms, mm/ms^2. Inside (planner, config.h) speeds are
// mm/s and times s; the conversion happens only in this file.

// Floats print as 123.45, not 123.450001. (ArduinoJson token-pastes this
// macro, so no comment on the #define line.)
#define ARDUINOJSON_USE_DOUBLE 0
#include <ArduinoJson.h>
#include "config.h"
#include "trajectory.h"
#include "motion.h"

// No SysTick interrupt on core 1: nothing should interrupt step timing
bool core1_disable_systick = true;

static Limits lim = {DEFAULT_V_MAX, DEFAULT_A_MAX, X_MIN, X_MAX, Y_MIN, Y_MAX};

// Core 1 runs `running` until submitted.startUs, then `submitted`
static Trajectory running, submitted;
static long moveId = -1;  // MOVE that `submitted` is carrying out, -1 once DONE
static bool homed = false;
static uint32_t streamPeriodUs = 1000000 / DEFAULT_STREAM_HZ;
static uint64_t nextStreamUs = 0;

static char line[256];
static size_t lineLen = 0;
static bool lineOverflow = false;

// ---------- output

static void send(JsonDocument &d) {
  serializeJson(d, Serial);
  Serial.println();
}

static void reply(long id, const char *status, const char *reason = nullptr) {
  JsonDocument d;
  if (id >= 0) d["id"] = id;
  d["status"] = status;
  if (reason) d["reason"] = reason;
  send(d);
}

static float round2(float v) { return roundf(v * 100) / 100; }
static float round4(float v) { return roundf(v * 10000) / 10000; }

// ---------- trajectory bookkeeping

static const Trajectory &effective(uint64_t now) {
  return now >= submitted.startUs ? submitted : running;
}

static void stateAt(const Trajectory &tr, uint64_t us, Vec2 *p, Vec2 *v) {
  float t = us > tr.startUs ? (us - tr.startUs) * 1e-6f : 0;
  tr.eval(t, p, v);
}

static bool moving(uint64_t now) {
  if (now < submitted.startUs) return true;  // something is about to start
  return now < submitted.startUs + (uint64_t)(submitted.endS * 1e6f);
}

// When the next trajectory takes over, and the commanded state at that moment
static uint64_t handoff(Vec2 *p, Vec2 *v) {
  uint64_t now = time_us_64();
  uint64_t start;
  if (submitted.startUs > now + SEG_US) {
    // Last submission hasn't started: replace it, keeping its start time
    start = submitted.startUs;
  } else {
    running = submitted;
    start = (now / SEG_US + LEAD_SEGS) * SEG_US;
  }
  stateAt(running, start, p, v);
  return start;
}

static void commit(Trajectory &tr, uint64_t start, long id) {
  tr.startUs = start;
  if (moveId >= 0) reply(moveId, "PREEMPTED");
  submitted = tr;
  moveId = id;
  motionSubmit(tr);
}

// ---------- commands

static void cmdMove(JsonDocument &d, long id, uint64_t rxUs) {
  if (!homed) return reply(id, "ERROR", "not_homed");
  if (!d["x_mm"].is<float>() || !d["y_mm"].is<float>()) return reply(id, "ERROR", "missing_xy");
  Vec2 goal = {d["x_mm"].as<float>(), d["y_mm"].as<float>()};
  float speed = (d["v_mm_ms"] | 0.0f) * 1e3f;  // mm/s
  float heading = d["angle_rad"] | 0.0f;
  Vec2 vGoal = {speed * cosf(heading), speed * sinf(heading)};
  float tMs = d["t_ms"] | 0.0f;  // after receipt; 0 or absent = as fast as possible

  Vec2 p0, v0;
  uint64_t start = handoff(&p0, &v0);
  float T = 0;
  if (tMs > 0) {
    T = tMs * 1e-3f - (start - rxUs) * 1e-6f;
    if (T <= 0) return reply(id, "ERROR", "too_late");
  }
  Trajectory tr = {};
  PlanResult r = planMove(p0, v0, goal, vGoal, T, lim, &tr);
  if (r != PLAN_OK) return reply(id, "ERROR", planResultName(r));
  commit(tr, start, id);

  JsonDocument out;
  out["id"] = id;
  out["status"] = "ACCEPTED";
  out["t_ms"] = round2((start - rxUs) * 1e-3f + tr.arriveS * 1e3f);  // planned arrival
  send(out);
}

static void cmdStop(long id) {
  Vec2 p, v;
  uint64_t start = handoff(&p, &v);
  Trajectory tr = {};
  if (planStop(p, v, lim, &tr) != PLAN_OK) {
    // Braking straight would hit a wall; the current path already ends
    // stopped inside the walls, so let it finish
    return reply(id, "ERROR", "stop_leaves_bounds");
  }
  if (moveId >= 0) reply(moveId, "ABORTED");
  moveId = -1;
  commit(tr, start, -1);
  reply(id, "ACCEPTED");
}

static void cmdSetPos(JsonDocument &d, long id) {
  if (moving(time_us_64())) return reply(id, "ERROR", "moving");
  if (!d["x_mm"].is<float>() || !d["y_mm"].is<float>()) return reply(id, "ERROR", "missing_xy");
  Vec2 p = {d["x_mm"].as<float>(), d["y_mm"].as<float>()};
  if (p.x < lim.xMin || p.x > lim.xMax || p.y < lim.yMin || p.y > lim.yMax)
    return reply(id, "ERROR", "out_of_bounds");
  Vec2 pIgnored, vIgnored;
  uint64_t start = handoff(&pIgnored, &vIgnored);
  Trajectory tr = {};
  planHold(p, &tr);
  tr.resetSteps = true;
  commit(tr, start, -1);
  homed = true;
  reply(id, "ACCEPTED");
}

static void cmdLimits(JsonDocument &d, long id) {
  if (moving(time_us_64())) return reply(id, "ERROR", "moving");
  if (d["v_mm_ms"].is<float>())
    lim.vMax = constrain(d["v_mm_ms"].as<float>() * 1e3f, 1.0f, HARD_V_MAX);
  if (d["a_mm_ms2"].is<float>())
    lim.aMax = constrain(d["a_mm_ms2"].as<float>() * 1e6f, 1.0f, HARD_A_MAX);
  JsonDocument out;
  if (id >= 0) out["id"] = id;
  out["status"] = "ACCEPTED";
  out["v_mm_ms"] = lim.vMax * 1e-3f;
  out["a_mm_ms2"] = lim.aMax * 1e-6f;
  send(out);
}

static void cmdConfig(long id) {
  JsonDocument d;
  if (id >= 0) d["id"] = id;
  d["status"] = "CONFIG";
  d["v_mm_ms"] = lim.vMax * 1e-3f;
  d["a_mm_ms2"] = lim.aMax * 1e-6f;
  d["x_min"] = lim.xMin;
  d["x_max"] = lim.xMax;
  d["y_min"] = lim.yMin;
  d["y_max"] = lim.yMax;
  d["steps_per_mm"] = STEPS_PER_MM;
  d["homed"] = homed;
  send(d);
}

// A limit switch stopped core 1 dead. Report it once, match core 0's view to
// a hold where the steps stopped, and refuse moves until SET_POS.
static bool tripReported = false;

static void checkLimitTrip() {
  uint32_t trip = motionLimitTrip();
  if (!trip) {
    tripReported = false;
    return;
  }
  if (tripReported) return;
  tripReported = true;

  JsonDocument d;
  if (moveId >= 0) d["id"] = moveId;
  d["status"] = "ERROR";
  d["reason"] = "limit_switch";
  for (int i = 0; i < NUM_LIMIT_SWITCHES; i++)
    if (trip & (1u << LIMIT_SWITCHES[i].pin)) d["switch"] = LIMIT_SWITCHES[i].name;
  send(d);

  int32_t a, b;
  motionReadSteps(&a, &b);
  planHold(stepsToXY(a, b), &running);
  running.startUs = 0;
  running.resetSteps = false;
  submitted = running;
  moveId = -1;
  homed = false;
}

// Bit i set = LIMIT_SWITCHES[i] is enabled and open (pressed or unwired)
static uint32_t limitInputs() {
  uint32_t m = 0;
  for (int i = 0; i < NUM_LIMIT_SWITCHES; i++)
    if (LIMIT_SWITCHES[i].on && digitalRead(LIMIT_SWITCHES[i].pin) == HIGH) m |= 1u << i;
  return m;
}

static void sendState(uint64_t now) {
  int32_t a, b;
  motionReadSteps(&a, &b);
  Vec2 p = stepsToXY(a, b);  // what was actually stepped
  Vec2 pCmd, v;
  stateAt(effective(now), now, &pCmd, &v);  // velocity from the plan

  JsonDocument d;
  d["type"] = "state";
  d["t_ms"] = (uint32_t)(now / 1000);
  d["a"] = a;
  d["b"] = b;
  d["x_mm"] = round2(p.x);
  d["y_mm"] = round2(p.y);
  d["vx_mm_ms"] = round4(v.x * 1e-3f);
  d["vy_mm_ms"] = round4(v.y * 1e-3f);
  d["moving"] = moving(now);
  d["homed"] = homed;
  if (moveId >= 0) d["move_id"] = moveId;
  uint32_t sw = limitInputs();
  if (sw) d["limits"] = sw;
  uint32_t f = motionFaults();
  if (f) d["faults"] = f;
  send(d);
}

static void cmdStream(JsonDocument &d, long id) {
  uint32_t hz = d["hz"] | 0;
  if (hz > 1000) hz = 1000;
  streamPeriodUs = hz ? 1000000 / hz : 0;
  reply(id, "ACCEPTED");
}

static void handleLine(const char *s, uint64_t rxUs) {
  JsonDocument d;
  if (deserializeJson(d, s)) return reply(-1, "ERROR", "bad_json");
  long id = d["id"] | -1L;
  const char *cmd = d["cmd"] | "";

  if      (!strcmp(cmd, "MOVE"))    cmdMove(d, id, rxUs);
  else if (!strcmp(cmd, "STOP"))    cmdStop(id);
  else if (!strcmp(cmd, "SET_POS")) cmdSetPos(d, id);
  else if (!strcmp(cmd, "LIMITS"))  cmdLimits(d, id);
  else if (!strcmp(cmd, "CONFIG"))  cmdConfig(id);
  else if (!strcmp(cmd, "STATE"))   sendState(time_us_64());
  else if (!strcmp(cmd, "STREAM"))  cmdStream(d, id);
  else reply(id, "ERROR", "unknown_cmd");
}

static void pollSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineOverflow) reply(-1, "ERROR", "line_too_long");
      else if (lineLen) {
        line[lineLen] = 0;
        handleLine(line, time_us_64());
      }
      lineLen = 0;
      lineOverflow = false;
    } else if (lineLen < sizeof(line) - 1) {
      line[lineLen++] = c;
    } else {
      lineOverflow = true;
    }
  }
}

// ---------- core 0

void setup() {
  Serial.begin(BAUD);
  while (!motionReady()) {}
  planHold({0, 0}, &running);  // same as core 1's initial trajectory
  running.startUs = 0;
  running.resetSteps = false;
  submitted = running;
}

void loop() {
  checkLimitTrip();
  pollSerial();
  uint64_t now = time_us_64();
  if (moveId >= 0 && now >= submitted.startUs + (uint64_t)(submitted.arriveS * 1e6f)) {
    reply(moveId, "DONE");
    moveId = -1;
  }
  if (streamPeriodUs && now >= nextStreamUs) {
    sendState(now);
    nextStreamUs = now + streamPeriodUs;
  }
}

// ---------- core 1

void setup1() { motionCore1Setup(); }
void loop1() { motionCore1Loop(); }
