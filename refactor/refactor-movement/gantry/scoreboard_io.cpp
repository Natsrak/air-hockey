#include <Arduino.h>
#include <hardware/gpio.h>
#include <hardware/sync.h>
#include <hardware/timer.h>
#include "config.h"
#include "movement_config_generated.h"
#include "scoreboard_game.h"
#include "scoreboard_io.h"

#ifndef SCOREBOARD_ROBOT_OFF_EDGE
#define SCOREBOARD_ROBOT_OFF_EDGE -1
#define SCOREBOARD_ROBOT_ON_EDGE -1
#define SCOREBOARD_OPPONENT_OFF_EDGE -1
#define SCOREBOARD_OPPONENT_ON_EDGE -1
#endif

namespace {
using scoreboard::Button;
using scoreboard::Event;
using scoreboard::Power;
using scoreboard::State;

constexpr unsigned RESET_PIN = 18, POWER_PIN = 19, ROBOT_PIN = 26, OPPONENT_PIN = 27;
constexpr uint32_t PRESS_MS = 150, DEBOUNCE_MS = 20;
constexpr scoreboard::PowerBands bands{SCOREBOARD_ROBOT_OFF_EDGE, SCOREBOARD_ROBOT_ON_EDGE,
    SCOREBOARD_OPPONENT_OFF_EDGE, SCOREBOARD_OPPONENT_ON_EDGE};

bool reservedByGantry(unsigned pin) {
  if (pin == PIN_A_PUL || pin == PIN_A_DIR || pin == PIN_B_PUL || pin == PIN_B_DIR) return true;
  for (const auto &limit : home_settings::SWITCHES)
    if (limit.on && limit.pin == pin) return true;
  return false;
}
scoreboard::Game game(bands);
int alarmNumber = -1;
volatile int drivenPin = -1;
uint16_t robotAdc = 0, opponentAdc = 0;
uint32_t lastSample, sequence;

struct ResetButton {
  bool raw = false, held = false, armed = false;
  uint32_t changedAt = 0;

  bool poll(uint32_t now, bool high) {
    if (high != raw) { raw = high; changedAt = now; }
    if (uint32_t(now - changedAt) < DEBOUNCE_MS) return false;
    if (!high) { held = false; armed = true; return false; }
    if (!armed || held) return false;
    held = true;
    return true;
  }
} resetButton;

void releaseButton(unsigned) {
  if (drivenPin >= 0) {
    gpio_set_dir(unsigned(drivenPin), GPIO_IN);
    drivenPin = -1;
  }
}

bool pressButton(Button button) {
  if (alarmNumber < 0 || drivenPin >= 0) return false;
  unsigned pin = button == Button::Reset ? RESET_PIN : POWER_PIN;
  // Prepare HIGH with the output disabled. Enable it only with an armed release alarm.
  const uint32_t interrupts = save_and_disable_interrupts();
  gpio_put(pin, true);
  const bool missed = hardware_alarm_set_target(unsigned(alarmNumber), make_timeout_time_ms(PRESS_MS));
  if (!missed) {
    drivenPin = int(pin);
    gpio_set_dir(pin, GPIO_OUT);
  }
  restore_interrupts(interrupts);
  return !missed;
}

struct Report {
  Event event;
  State state;
  Power power;
  uint32_t sequence, time;
  uint8_t robot, opponent;
  bool known;
};

constexpr unsigned EVENT_COUNT = 8;
Report events[EVENT_COUNT];
unsigned head = 0, count = 0;

Report report(Event event, uint32_t now) {
  return {event, game.state, game.power(), sequence, now, game.robot, game.opponent, game.totalsKnown()};
}

void enqueue(Event event, uint32_t now) {
  if (count == EVENT_COUNT) { head = (head + 1) % EVENT_COUNT; --count; }
  ++sequence;
  events[(head + count++) % EVENT_COUNT] = report(event, now);
}

bool applyAction(scoreboard::Action action, uint32_t now) {
  if (action.button == Button::Reset) resetButton = ResetButton{};
  if (action.button != Button::None && !pressButton(action.button)) {
    game.buttonFault();
    enqueue(Event::ButtonFault, now);
    return false;
  }
  if (action.event != Event::None) enqueue(action.event, now);
  return action.button != Button::None || action.event != Event::None;
}

const char *stateName(State state) {
  switch (state) {
    case State::Uncalibrated: return "uncalibrated";
    case State::Boot: return "boot";
    case State::PowerPulse: return "power_pulse";
    case State::ResetPulse: return "reset_pulse";
    case State::AwaitingRestore: return "awaiting_restore";
    case State::AwaitingReset: return "awaiting_reset";
    case State::Playing: return "playing";
    case State::Won: return "won";
    case State::Offline: return "offline";
    case State::Fault: return "fault";
  }
  return "fault";
}

void serializeReport(JsonObject out, const Report &value) {
  out["version"] = 1;
  out["seq"] = value.sequence;
  out["t_ms"] = value.time;
  out["state"] = stateName(value.state);
  out["power"] = value.power == Power::On ? "on" : value.power == Power::Off ? "off" : "unknown";
  if (value.known) {
    out["robot"] = value.robot;
    out["opponent"] = value.opponent;
  }
  switch (value.event) {
    case Event::GoalRobot: case Event::GoalOpponent:
    case Event::WinRobot: case Event::WinOpponent:
      out["kind"] = value.event == Event::WinRobot || value.event == Event::WinOpponent ? "win" : "goal";
      out["side"] = value.event == Event::GoalRobot || value.event == Event::WinRobot ? "robot" : "opponent";
      break;
    case Event::Reset: out["kind"] = "reset"; break;
    case Event::PowerUnknown: out["kind"] = "power_unknown"; break;
    case Event::PowerOff: out["kind"] = "power_off"; break;
    case Event::AwaitingReset: out["kind"] = "awaiting_reset"; break;
    case Event::AwaitingRestore: out["kind"] = "awaiting_restore"; break;
    case Event::Restored: out["kind"] = "restored"; break;
    case Event::ButtonFault: out["kind"] = "button_fault"; break;
    default: out["kind"] = "snapshot"; break;
  }
}
} // namespace

void scoreboardSetup() {
  lastSample = millis();
  game.begin(lastSample);
  for (unsigned pin : {RESET_PIN, POWER_PIN, ROBOT_PIN, OPPONENT_PIN}) {
    if (reservedByGantry(pin)) {
      game.buttonFault();
      enqueue(Event::ButtonFault, lastSample);
      return;
    }
  }
  for (unsigned pin : {RESET_PIN, POWER_PIN}) {
    gpio_init(pin);
    gpio_disable_pulls(pin);
  }
  analogReadResolution(12);
  if (bands.calibrated()) {
    alarmNumber = hardware_alarm_claim_unused(false);
    if (alarmNumber >= 0) hardware_alarm_set_callback(unsigned(alarmNumber), releaseButton);
    else {
      game.buttonFault();
      enqueue(Event::ButtonFault, lastSample);
    }
  }
}

void scoreboardPoll() {
  if (game.state == State::Fault) return;
  const uint32_t now = millis();
  if (now == lastSample) return;
  const bool gap = uint32_t(now - lastSample) > 5;
  lastSample = now;
  robotAdc = uint16_t(analogRead(ROBOT_PIN));
  opponentAdc = uint16_t(analogRead(OPPONENT_PIN));
  const int activePin = drivenPin;
  // Our own driven HIGH must never appear as a human RESET press.
  bool manualReset = false;
  if (activePin == int(RESET_PIN)) resetButton = ResetButton{};
  else manualReset = resetButton.poll(now, gpio_get(RESET_PIN));
  if (gap) game.sampleGap(now);
  applyAction(game.update(now, robotAdc, opponentAdc, activePin >= 0,
                          manualReset, resetButton.held), now);
}

bool scoreboardRestore(unsigned robot, unsigned opponent) {
  return applyAction(game.restore(robot, opponent), millis());
}

bool scoreboardReset() {
  const uint32_t now = millis();
  return drivenPin < 0 && !resetButton.held && applyAction(game.newGame(now), now);
}

void scoreboardSnapshot(JsonObject out) {
  serializeReport(out, report(Event::Snapshot, millis()));
  out["gp26_adc"] = robotAdc;
  out["gp27_adc"] = opponentAdc;
}

void scoreboardAppendEvent(JsonObject out) {
  if (!count) return;
  serializeReport(out["scoreboard"].to<JsonObject>(), events[head]);
  head = (head + 1) % EVENT_COUNT;
  --count;
}
