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
#include <hardware/gpio.h>
#include "config.h"
#include "trajectory.h"
#include "trajectory_trace.h"
#include "motion.h"
#include "limit_safety.h"
#include "scoreboard_io.h"

// No SysTick interrupt on core 1: nothing should interrupt step timing
bool core1_disable_systick = true;

static Limits lim = {DEFAULT_V_MAX, DEFAULT_A_MAX, X_MIN, X_MAX, Y_MIN, Y_MAX, DEFAULT_AX_MAX, DEFAULT_AY_MAX};
static float activeYFloor = NAN;   // Applies to STOP for the current MOVE too.

// Core 1 runs `running` until submitted.startUs, then `submitted`
static Trajectory running, submitted;
static long moveId = -1;  // MOVE that `submitted` is carrying out, -1 once DONE
static bool homed = false;
static const char *positionSource="unknown";
static long homeCommandId=-1;
static bool homeCommandPending=false;
static bool automaticLimitBackoff=false, recoveryFailed=false;
static bool limitRecoveryPending=false;
static limit_safety::InputSettle recoverySettle;
static const char *recoveryPhase="idle", *lastHomeError=nullptr;
static uint32_t lastLimitMask=0;
static void cmdHome(long id);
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

static bool homeBusy() {
  auto h=motionHomeSnapshot();
  return limitRecoveryPending || homeCommandPending || h.status==HomeStatus::Queued || h.status==HomeStatus::Running;
}

static bool moving(uint64_t now) {
  if (homeBusy()) return true;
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

#ifdef COREXY_BENCH_MOTION_TIMING
static long measuredId = -1;
static uint64_t measuredRx, measuredPlan, measuredRequest, nextArrivalPollUs;

static void reportArrival(const char *outcome, uint64_t observed = 0) {
  if (measuredId < 0) return;
  JsonDocument report;
  report["id"] = measuredId;
  report["status"] = "ARRIVAL";
  report["outcome"] = outcome;
  report["rx_us"] = measuredRx;
  report["planned_arrival_us"] = measuredPlan;
  if (measuredRequest) report["requested_arrival_us"] = measuredRequest;
  if (observed) report["observed_arrival_us"] = observed;
  report["faults"] = motionFaults();
  measuredId = -1;
  send(report);
}

static void readArrival() {
  MotionArrival result;
  if (measuredId >= 0 && motionTakeArrival(result) && result.id == measuredId)
    reportArrival(result.status, result.observedUs);
}
#endif

static void commit(Trajectory &tr, uint64_t start, long id, long arrivalId = -1,
                   const char *previousOutcome = "preempted") {
  #ifdef COREXY_BENCH_MOTION_TIMING
  readArrival();
  reportArrival(previousOutcome);
  #else
  (void)previousOutcome;
  #endif
  tr.startUs = start;
  if (moveId >= 0) reply(moveId, "PREEMPTED");
  submitted = tr;
  moveId = id;
  motionSubmit(tr, arrivalId);
}

// ---------- commands

static void cmdMove(JsonDocument &d, long id, uint64_t rxUs) {
  auto reject = [id, rxUs](const char *reason) {
    #ifdef COREXY_BENCH_MOVE_DECISION
    uint32_t elapsedUs = uint32_t(time_us_64() - rxUs);
    JsonDocument out;
    if (id >= 0) out["id"] = id;
    out["status"] = "ERROR";
    out["reason"] = reason;
    out["decision_elapsed_us"] = elapsedUs;
    send(out);
    #else
    (void)rxUs;
    reply(id, "ERROR", reason);
    #endif
  };
  if (homeBusy()) return reject("homing_busy");
  if (!home_settings::ENABLED) return reject("safety_not_configured");
  if (recoveryFailed) return reject("recovery_requires_home");
  if (motionFaults()) return reject("step_timing_fault");
  if (motionLimitTrip()) return reject("limit_switch");
  if (!homed) return reject("not_homed");
  if (!d["x_mm"].is<float>() || !d["y_mm"].is<float>()) return reject("missing_xy");
  Vec2 goal = {d["x_mm"].as<float>(), d["y_mm"].as<float>()};
  float speed = (d["v_mm_ms"] | 0.0f) * 1e3f;  // mm/s
  float heading = d["angle_rad"] | 0.0f;
  Vec2 vGoal = {speed * cosf(heading), speed * sinf(heading)};
  float tMs = d["t_ms"] | 0.0f;  // after receipt; 0 or absent = as fast as possible
  Limits moveLimits=lim;
  if (!d["min_y_mm"].isNull()) {
    const float floor=d["min_y_mm"].as<float>();
    if (!d["min_y_mm"].is<float>() || !isfinite(floor) || floor<lim.yMin || floor>=lim.yMax)
      return reject("invalid_move_y_floor");
    moveLimits.yMin=floor;
    moveLimits.strictYMin=true;
  }

  Vec2 p0, v0;
  uint64_t start = handoff(&p0, &v0);
  float T = 0;
  if (tMs > 0) {
    T = tMs * 1e-3f - (start - rxUs) * 1e-6f;
    if (T <= 0) return reject("too_late");
  }
  Trajectory tr = {};
  PlanResult r = planMove(p0, v0, goal, vGoal, T, moveLimits, &tr);
  if (r != PLAN_OK) return reject(planResultName(r));
  activeYFloor=moveLimits.strictYMin ? moveLimits.yMin : NAN;
  long arrivalId = -1;
  #ifdef COREXY_BENCH_MOTION_TIMING
  bool measure = id >= 0 && (d["measure_arrival"] | false);
  if (measure && speed == 0 && hypotf(v0.x, v0.y) < .001f) arrivalId = id;
  #endif
  commit(tr, start, id, arrivalId);
  #ifdef COREXY_BENCH_MOVE_DECISION
  uint32_t elapsedUs = uint32_t(time_us_64() - rxUs);
  #endif
  #ifdef COREXY_BENCH_MOTION_TIMING
  if (measure) {
    measuredId = id;
    measuredRx = rxUs;
    measuredPlan = start + uint64_t(tr.arriveS * 1e6f);
    nextArrivalPollUs = measuredPlan;
    measuredRequest = tMs > 0 ? rxUs + uint64_t(tMs * 1000.f) : 0;
    if (arrivalId < 0) reportArrival("unmeasurable");
  }
  #endif

  JsonDocument out;
  out["id"] = id;
  out["status"] = "ACCEPTED";
  out["t_ms"] = round2((start - rxUs) * 1e-3f + tr.arriveS * 1e3f);  // planned arrival
  #ifdef COREXY_BENCH_MOVE_DECISION
  out["decision_elapsed_us"] = elapsedUs;
  #endif
  if (d["trace_trajectory"] | false) {
    JsonObject trace = out["trajectory"].to<JsonObject>();
    trace["version"] = 1;
    trace["rx_us"] = rxUs;
    trace["start_us"] = tr.startUs;
    JsonArray pieces = trace["pieces"].to<JsonArray>();
    // Keep each string alive until send() completes.
    char encoded[Trajectory::MAX_PIECES][81];
    for (int i = 0; i < tr.n; ++i) {
      encodeTracePiece(tr.piece[i], encoded[i]);
      pieces.add(static_cast<const char *>(encoded[i]));
    }
    // Buffer the larger trace reply so USB does not flush each JSON token.
    char frame[512];
    size_t length = serializeJson(out, frame, sizeof(frame));
    if (length < sizeof(frame)) {
      frame[length++] = '\n';
      Serial.write(reinterpret_cast<const uint8_t *>(frame), length);
      return;
    }
    send(out);
    return;
  }
  send(out);
}

static void cmdStop(long id, bool preserveLimitRecovery) {
  if (preserveLimitRecovery && (limitRecoveryPending || automaticLimitBackoff || motionLimitTrip()))
    return reply(id, "ERROR", "limit_recovery_active");
  if (limitRecoveryPending) {
    limitRecoveryPending=false; recoveryFailed=true;
    recoveryPhase="failed"; lastHomeError="cancelled_before_home";
    reply(id,"ACCEPTED"); return;
  }
  if (homeBusy()) { motionHomeStop(); reply(id,"ACCEPTED"); return; }
  Vec2 p, v;
  uint64_t start = handoff(&p, &v);
  Trajectory tr = {};
  Limits stopLimits=lim;
  if (isfinite(activeYFloor)) {
    stopLimits.yMin=activeYFloor;
    stopLimits.strictYMin=true;
  }
  if (planStop(p, v, stopLimits, &tr) != PLAN_OK) {
    // Braking straight would hit a wall; the current path already ends
    // stopped inside the walls, so let it finish
    return reply(id, "ERROR", "stop_leaves_bounds");
  }
  if (moveId >= 0) reply(moveId, "ABORTED");
  moveId = -1;
  commit(tr, start, -1, -1, "aborted");
  reply(id, "ACCEPTED");
}

static void cmdSetPos(JsonDocument &d, long id) {
  if (recoveryFailed) return reply(id,"ERROR","recovery_requires_home");
  if (motionLimitTrip() || motionSwitchInputs()) return reply(id,"ERROR","limit_requires_home");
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
  positionSource="manual_set_pos";
  reply(id, "ACCEPTED");
}

static void cmdLimits(JsonDocument &d, long id) {
  if (moving(time_us_64())) return reply(id, "ERROR", "moving");
  for (const char *key : {"ax_mm_ms2", "ay_mm_ms2"}) {
    if (!d[key].isNull() && (!d[key].is<float>() ||
        !isfinite(d[key].as<float>()) || d[key].as<float>() <= 0 ||
        d[key].as<float>() > HARD_AXIS_A_MAX * 1e-6f))
      return reply(id, "ERROR", "axis_acceleration_range_0_to_0.02");
  }
  if (!d["ax_mm_ms2"].isNull()) lim.axMax = d["ax_mm_ms2"].as<float>() * 1e6f;
  if (!d["ay_mm_ms2"].isNull()) lim.ayMax = d["ay_mm_ms2"].as<float>() * 1e6f;
  if (d["v_mm_ms"].is<float>())
    lim.vMax = constrain(d["v_mm_ms"].as<float>() * 1e3f, 1.0f, HARD_V_MAX);
  if (d["a_mm_ms2"].is<float>())
    lim.aMax = constrain(d["a_mm_ms2"].as<float>() * 1e6f, 1.0f, HARD_A_MAX);
  JsonDocument out;
  if (id >= 0) out["id"] = id;
  out["status"] = "ACCEPTED";
  out["v_mm_ms"] = lim.vMax * 1e-3f;
  out["a_mm_ms2"] = lim.aMax * 1e-6f;
  out["ax_mm_ms2"] = lim.axMax * 1e-6f;
  out["ay_mm_ms2"] = lim.ayMax * 1e-6f;
  send(out);
}

static void cmdConfig(long id) {
  JsonDocument d;
  if (id >= 0) d["id"] = id;
  d["status"] = "CONFIG";
  #ifdef COREXY_BENCH_MOTION_TIMING
  d["move_arrival_result"] = true;
  d["benchmark_clock"] = true;
  #endif
  #ifdef COREXY_BENCH_MOVE_DECISION
  d["move_decision_timing"] = true;
  #endif
  #ifdef COREXY_TEXT_DEMO
  d["firmware"]="corexy_pico";
  #else
  d["firmware"]="gantry";
  #endif
  d["v_mm_ms"] = lim.vMax * 1e-3f;
  d["a_mm_ms2"] = lim.aMax * 1e-6f;
  d["ax_mm_ms2"] = lim.axMax * 1e-6f;
  d["ay_mm_ms2"] = lim.ayMax * 1e-6f;
  d["x_min"] = lim.xMin;
  d["x_max"] = lim.xMax;
  d["y_min"] = lim.yMin;
  d["y_max"] = lim.yMax;
  d["steps_per_mm"] = STEPS_PER_MM;
  d["motor_pulldowns"] = gpio_is_pulled_down(PIN_A_PUL) && gpio_is_pulled_down(PIN_A_DIR) &&
                         gpio_is_pulled_down(PIN_B_PUL) && gpio_is_pulled_down(PIN_B_DIR);
  d["homed"] = homed;
  d["position_source"] = positionSource;
  d["homing_enabled"] = home_settings::ENABLED;
  d["limit_interrupt"] = home_settings::ENABLED;
  d["limit_recovery"] = "backoff_or_pause";
  d["limit_backoff_reference"] = "latched_switch";
  d["limit_safety_revision"] = 2;
  d["limit_debounce_us"] = limit_safety::NORMAL_DEBOUNCE_US;
  d["move_y_floor"] = true;
  d["trajectory_trace_version"] = 1;
  d["homing_config"] = home_settings::DIGEST;
  d["scoreboard_version"] = 2;
  send(d);
}

// A limit switch stopped core 1 dead. Report it once, match core 0's view to
// a hold where the steps stopped, and attempt one bounded recovery.
static bool tripReported = false;
static bool limitBackoffEligible = false;

static void checkLimitTrip() {
  if (homeBusy()) return;
  uint32_t trip = motionLimitTrip();
  if (!trip) {
    tripReported = false;
    return;
  }
  if (tripReported) return;
  tripReported = true;
  #ifdef COREXY_BENCH_MOTION_TIMING
  reportArrival("faulted");
  #endif

  JsonDocument d;
  if (moveId >= 0) d["id"] = moveId;
  d["status"] = "ERROR";
  d["reason"] = "limit_switch";
  for (int i = 0; i < NUM_LIMIT_SWITCHES; i++)
    if (trip & (1u << LIMIT_SWITCHES[i].pin)) d["switch"] = LIMIT_SWITCHES[i].name;
  send(d);

  int32_t a, b;
  motionReadSteps(&a, &b);
  Vec2 stopped=stepsToXY(a,b);
  limitBackoffEligible=homed;
  planHold(stopped, &running);
  running.startUs = 0;
  running.resetSteps = false;
  submitted = running;
  moveId = -1;
  homed = false;
  positionSource="unknown";
  activeYFloor=NAN;
  lastLimitMask=trip;
  if (limit_safety::shouldRecover(homeBusy(),recoveryFailed,motionFaults()) && home_settings::ENABLED) {
    // Keep the latch asserted until the inputs settle and select one endpoint.
    limitRecoveryPending=true; recoveryPhase="settling"; lastHomeError=nullptr;
    recoverySettle.start(millis(),motionSwitchInputs());
    JsonDocument event; event["type"]="safety"; event["event"]="limit_recovery_settling";
    event["switch_mask"]=trip; send(event);
  } else {
    recoveryPhase="blocked";
  }
}

static void processLimitRecovery() {
  if (!limitRecoveryPending) return;
  auto settled=recoverySettle.update(millis(),motionSwitchInputs());
  if (settled==limit_safety::Settled::Waiting) return;
  limitRecoveryPending=false;
  lastLimitMask=motionLimitTrip();
  const uint32_t settledInputs=motionSwitchInputs();
  const bool canBackOff=limitBackoffEligible &&
      motionCanBackOffLimit(lastLimitMask,settledInputs);
  if (settled==limit_safety::Settled::Ready && canBackOff && !motionFaults() && motionHomeStart(true)) {
    automaticLimitBackoff=true; homeCommandPending=true; homeCommandId=-1;
    recoveryPhase="homing";
    JsonDocument event; event["type"]="safety"; event["event"]="limit_recovery_started";
    event["action"]="limit_backoff";
    event["switch_mask"]=lastLimitMask; send(event);
  } else {
    recoveryFailed=true; recoveryPhase="failed";
    lastHomeError=settled==limit_safety::Settled::Timeout?"unstable_switch_inputs":
                  !canBackOff?"ambiguous_limit_reference":"cannot_start_recovery";
    JsonDocument event; event["type"]="safety"; event["event"]="limit_recovery_failed";
    event["reason"]=lastHomeError;
    event["switch_mask"]=lastLimitMask;
    event["settled_switch_mask"]=settledInputs;
    send(event);
  }
}

// Bit i set = LIMIT_SWITCHES[i] is enabled and open (pressed or unwired)
static uint32_t limitInputs() { return motionSwitchInputs(); }

static const char *homePhaseName(homing::Phase phase) {
  switch (phase) {
    case homing::Phase::Seek:return "seek";
    case homing::Phase::Release:return "release";
    case homing::Phase::Latch:return "latch";
    case homing::Phase::PullOff:return "pull_off";
    case homing::Phase::Clear:return "clear";
    case homing::Phase::Done:return "done";
    case homing::Phase::Error:return "error";
    default:return "idle";
  }
}
static void cmdSwitches(long id) {
  JsonDocument d; d["id"]=id; d["status"]="SWITCHES";
  d["homing_enabled"]=home_settings::ENABLED;
  d["limit_interrupt"]=home_settings::ENABLED;
  d["limit_recovery"]="backoff_or_pause";
  uint32_t inputs=motionSwitchInputs();
  JsonArray switches=d["switches"].to<JsonArray>();
  for (int i=0;i<NUM_LIMIT_SWITCHES;i++) {
    const auto &s=LIMIT_SWITCHES[i];
    JsonObject entry=switches.add<JsonObject>();
    entry["name"]=s.name; entry["gpio"]=s.pin; entry["enabled"]=s.on;
    if (s.on) entry["pressed"]=bool(inputs&(1u<<s.pin));
    else entry["pressed"]=nullptr;
  }
  send(d);
}
static void cmdHome(long id) {
  if (!home_settings::ENABLED) return reply(id,"ERROR","homing_not_configured");
  if (moving(time_us_64())) return reply(id,"ERROR","moving");
  if (motionFaults()) return reply(id,"ERROR","step_timing_fault");
  if (!motionHomeStart()) return reply(id,"ERROR","homing_busy");
  #ifdef COREXY_BENCH_MOTION_TIMING
  readArrival();
  reportArrival("aborted");
  #endif
  automaticLimitBackoff=false; recoveryFailed=false;
  activeYFloor=NAN;
  lastHomeError=nullptr; recoveryPhase="manual_homing";
  homed=false; positionSource="unknown"; moveId=-1; homeCommandId=id; homeCommandPending=true;
  reply(id,"ACCEPTED");
}
static void addHomeSwitches(JsonDocument &d,uint32_t mask) {
  d["unexpected_switch_mask"]=mask;
  JsonArray switches=d["unexpected_switches"].to<JsonArray>();
  for (const auto &s:LIMIT_SWITCHES) {
    if (!(mask & (1u<<s.pin))) continue;
    JsonObject entry=switches.add<JsonObject>();
    entry["name"]=s.name; entry["gpio"]=s.pin;
  }
}
static void checkHoming() {
  if (!homeCommandPending) return;
  auto h=motionHomeSnapshot(true);
  static int lastAxis=-1,lastPhase=-1;
  if (h.status==HomeStatus::Queued) { lastAxis=lastPhase=-1; return; }
  if (h.warningMask) {
    JsonDocument d; d["type"]="homing"; d["id"]=homeCommandId;
    d["event"]="unexpected_home_switch_cleared";
    char axis[2]={home_settings::AXES[h.warningAxis].axis,0};
    d["axis"]=axis; d["phase"]=homePhaseName(h.warningPhase);
    addHomeSwitches(d,h.warningMask);
    send(d);
  }
  if (h.status==HomeStatus::Running) {
    if (int(h.axisIndex)!=lastAxis || int(h.phase)!=lastPhase) {
      JsonDocument d; d["type"]="homing"; d["id"]=homeCommandId;
      char axis[2]={home_settings::AXES[h.axisIndex].axis,0};
      d["axis"]=axis; d["phase"]=homePhaseName(h.phase); send(d);
      lastAxis=h.axisIndex; lastPhase=int(h.phase);
    }
    return;
  }
  if (h.status!=HomeStatus::Done && h.status!=HomeStatus::Error) return;
  int32_t a,b; motionReadSteps(&a,&b); Vec2 p=stepsToXY(a,b);
  planHold(p,&running); running.startUs=0; running.resetSteps=false; submitted=running;
  homeCommandPending=false;
  homed=h.status==HomeStatus::Done;
  positionSource=homed?"switch_homing":"unknown";
  lastHomeError=homed?nullptr:(h.error?h.error:"homing_failed");
  recoveryPhase=homed?(automaticLimitBackoff?"backoff_complete":"complete"):"failed";
  if (homed) reply(homeCommandId,"DONE");
  else {
    JsonDocument d; d["id"]=homeCommandId; d["status"]="ERROR";
    d["reason"]=h.error?h.error:"homing_failed";
    char axis[2]={home_settings::AXES[h.axisIndex].axis,0};
    d["axis"]=axis; d["phase"]=homePhaseName(h.phase);
    addHomeSwitches(d,h.unexpectedSwitchMask);
    send(d);
  }
  if (automaticLimitBackoff) {
    recoveryFailed=!homed;
    JsonDocument event; event["type"]="safety";
    event["event"]=homed?"limit_recovery_complete":"limit_recovery_failed";
    event["action"]="limit_backoff"; event["homed"]=homed;
    if (!homed) event["reason"]=h.error?h.error:"homing_failed";
    send(event); automaticLimitBackoff=false;
  } else if (!homed) recoveryFailed=true;
}

static void sendState(uint64_t now,long responseId=-1) {
  int32_t a, b;
  motionReadSteps(&a, &b);
  Vec2 p = stepsToXY(a, b);  // what was actually stepped
  Vec2 pCmd, v;
  stateAt(effective(now), now, &pCmd, &v);  // velocity from the plan
  auto home=motionHomeSnapshot();
  if (homeBusy()) v=home.velocity;

  JsonDocument d;
  d["type"] = "state";
  if (responseId>=0) d["id"]=responseId;
  d["t_ms"] = (uint32_t)(now / 1000);
  d["a"] = a;
  d["b"] = b;
  d["x_mm"] = round2(p.x);
  d["y_mm"] = round2(p.y);
  d["vx_mm_ms"] = round4(v.x * 1e-3f);
  d["vy_mm_ms"] = round4(v.y * 1e-3f);
  d["moving"] = moving(now);
  d["homed"] = homed;
  d["position_source"] = positionSource;
  d["homing"] = homeBusy();
  d["limit_recovery_phase"]=recoveryPhase;
  d["recovery_failed"]=recoveryFailed;
  d["last_limit_mask"]=lastLimitMask;
  if (lastHomeError) d["last_home_error"]=lastHomeError;
  if (homeBusy()) d["home_phase"]=homePhaseName(home.phase);
  if (moveId >= 0) d["move_id"] = moveId;
  uint32_t sw = motionQualifiedSwitchInputs();
  if (sw) d["limits"] = sw;
  uint32_t f = motionFaults();
  if (f) d["faults"] = f;
  if (responseId < 0 && Serial) scoreboardAppendEvent(d.as<JsonObject>());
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
  if (!strcmp(cmd,"SCORE_STATE")) {
    JsonDocument score;
    score["type"] = "scoreboard";
    score["id"] = id;
    scoreboardSnapshot(score.as<JsonObject>());
    return send(score);
  }
  if (!strcmp(cmd, "SCORE_SET")) {
    if (!d["robot"].is<unsigned>() || !d["opponent"].is<unsigned>())
      return reply(id, "ERROR", "bad_score");
    if (!scoreboardRestore(d["robot"].as<unsigned>(), d["opponent"].as<unsigned>()))
      return reply(id, "ERROR", "score_restore_rejected");
    return reply(id, "ACCEPTED");
  }
  if (!strcmp(cmd, "SCORE_RESET")) {
    if (!scoreboardReset()) return reply(id, "ERROR", "score_reset_rejected");
    return reply(id, "ACCEPTED");
  }

  if (!strcmp(cmd, "MOVE")) return cmdMove(d, id, rxUs);
  #ifdef COREXY_BENCH_MOTION_TIMING
  if (!strcmp(cmd, "BENCH_CLOCK")) {
    JsonDocument out;
    out["id"] = id;
    out["status"] = "BENCH_CLOCK";
    out["pico_us"] = rxUs;
    send(out);
    return;
  }
  #endif

  if (homeBusy() && strcmp(cmd,"STOP") && strcmp(cmd,"STATE") && strcmp(cmd,"SWITCHES") && strcmp(cmd,"CONFIG") && strcmp(cmd,"STREAM"))
    return reply(id,"ERROR","homing_busy");

  if      (!strcmp(cmd, "HOME"))    cmdHome(id);
  else if (!strcmp(cmd, "SWITCHES")) cmdSwitches(id);
  else if (!strcmp(cmd, "STOP"))    cmdStop(id, d["preserve_limit_recovery"] | false);
  else if (!strcmp(cmd, "SET_POS")) cmdSetPos(d, id);
  else if (!strcmp(cmd, "LIMITS"))  cmdLimits(d, id);
  else if (!strcmp(cmd, "CONFIG"))  cmdConfig(id);
  else if (!strcmp(cmd, "STATE"))   sendState(time_us_64(),id);
  else if (!strcmp(cmd, "STREAM"))  cmdStream(d, id);
  else reply(id, "ERROR", "unknown_cmd");
}

#ifdef COREXY_TEXT_DEMO
#include "text_demo.h"
#endif

static void pollSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineOverflow) reply(-1, "ERROR", "line_too_long");
      else if (lineLen) {
        line[lineLen] = 0;
        #ifdef COREXY_TEXT_DEMO
        if (line[0]!='{') demoLine(line);
        else handleLine(line,time_us_64());
        #else
        handleLine(line, time_us_64());
        #endif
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
  scoreboardSetup();
  Serial.begin(BAUD);
  while (!motionReady()) {}
  if (home_settings::ENABLED) {
    lim.xMin=home_settings::XMIN; lim.xMax=home_settings::XMAX;
    lim.yMin=home_settings::YMIN; lim.yMax=home_settings::YMAX;
  }
  planHold({0, 0}, &running);  // same as core 1's initial trajectory
  running.startUs = 0;
  running.resetSteps = false;
  submitted = running;
  #ifdef COREXY_TEXT_DEMO
  streamPeriodUs=0;
  demoHelp();
  #endif
}

void loop() {
  scoreboardPoll();
  checkHoming();
  #ifdef COREXY_TEXT_DEMO
  if (motionLimitTrip() || homeBusy()) demoCancel();
  #endif
  checkLimitTrip();
  processLimitRecovery();
  pollSerial();
  uint64_t now = time_us_64();
  #ifdef COREXY_BENCH_MOTION_TIMING
  if (measuredId >= 0 && now >= nextArrivalPollUs) {
    nextArrivalPollUs = now + SEG_US;
    readArrival();
  }
  #endif
  if (moveId >= 0 && now >= submitted.startUs + (uint64_t)(submitted.arriveS * 1e6f)) {
    reply(moveId, "DONE");
    moveId = -1;
  }
  if (streamPeriodUs && now >= nextStreamUs) {
    sendState(now);
    nextStreamUs = now + streamPeriodUs;
  }
  #ifdef COREXY_TEXT_DEMO
  demoService();
  #endif
}

// ---------- core 1

void setup1() { motionCore1Setup(); }
void loop1() { motionCore1Loop(); }
