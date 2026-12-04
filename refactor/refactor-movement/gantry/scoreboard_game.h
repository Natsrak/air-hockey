#pragma once
#include "goal_detector.h"

namespace scoreboard {

enum class Power { Unknown, Off, On };
enum class Button { None, Power, Reset };
enum class State { Uncalibrated, Boot, PowerPulse, ResetPulse, Playing, Won, Offline, Fault };
enum class Event { None, Snapshot, GoalRobot, GoalOpponent, WinRobot, WinOpponent, Reset,
                   PowerUnknown, PowerOff, AwaitingReset, ButtonFault };

// Each channel has its own measured boundaries. Their order gives the polarity.
struct PowerBands {
  int robotOffEdge, robotOnEdge, opponentOffEdge, opponentOnEdge;
  static bool valid(int off, int on) {
    return off >= 0 && off <= 4095 && on >= 0 && on <= 4095 && off != on;
  }
  bool calibrated() const {
    return valid(robotOffEdge, robotOnEdge) && valid(opponentOffEdge, opponentOnEdge);
  }
  static Power channel(uint16_t adc, int off, int on) {
    if (off < on ? adc <= off : adc >= off) return Power::Off;
    if (off < on ? adc >= on : adc <= on) return Power::On;
    return Power::Unknown;
  }
  Power classify(uint16_t robot, uint16_t opponent) const {
    const Power a = channel(robot, robotOffEdge, robotOnEdge);
    const Power b = channel(opponent, opponentOffEdge, opponentOnEdge);
    return a == b ? a : Power::Unknown;
  }
};

struct Action {
  Button button = Button::None;
  Event event = Event::None;
};

class Game {
 public:
  explicit Game(PowerBands bands) : bands_(bands) {}

  void begin(uint32_t now) {
    bootAt_ = candidateAt_ = now;
    state = bands_.calibrated() ? State::Boot : State::Uncalibrated;
  }

  Action update(uint32_t now, uint16_t robotAdc, uint16_t opponentAdc,
                bool buttonBusy, bool manualReset, bool manualHeld = false) {
    if (state == State::Uncalibrated || state == State::Fault) return {};
    const Power reading = bands_.classify(robotAdc, opponentAdc);
    updatePower(now, reading);
    if (state == State::PowerPulse) {
      if (!buttonBusy) {
        // Read power afresh after releasing the POWER line.
        power_ = candidate_ = Power::Unknown;
        candidateAt_ = now;
        state = State::Boot;
      }
      return {};
    }
    if (state == State::ResetPulse) {
      if (buttonBusy) return {};
      if (power_ == Power::On && reading == Power::On) return reset();
      // RESET can briefly interrupt the goal-sensor supply. Wait for a fresh
      // stable ON reading before declaring that the physical display is synced.
      if (uint32_t(now - resetAt_) < RESET_SETTLE_MS) return {};
      state = State::Offline;
      return {Button::None, power_ == Power::Off ? Event::PowerOff : Event::PowerUnknown};
    }

    if (power_ == Power::On && reading == Power::On && manualReset) return reset();
    if (state == State::Boot) {
      if (power_ == Power::On && reading == Power::On) return requestReset(now);
      if (uint32_t(now - bootAt_) >= BOOT_MS) {
        state = State::Offline;
        return {Button::None, power_ == Power::Off ? Event::PowerOff : Event::PowerUnknown};
      }
      if (power_ == Power::Off && reading == Power::Off && !powerPressed_) {
        powerPressed_ = true;
        state = State::PowerPulse;
        return {Button::Power, Event::None};
      }
      return {};
    }
    if (state == State::Offline) {
      if (power_ == Power::On && !awaitingReset_) {
        awaitingReset_ = true;
        return {Button::None, Event::AwaitingReset};
      }
      if (power_ != Power::On) awaitingReset_ = false;
      return {};
    }
    if (power_ != Power::On) {
      state = State::Offline;
      return {Button::None, power_ == Power::Off ? Event::PowerOff : Event::PowerUnknown};
    }
    if (state == State::Won) {
      if (reading == Power::On && uint32_t(now - wonAt_) >= WIN_HOLD_MS) return requestReset(now);
      return {};
    }
    // A physical button can be held after the scoreboard has reset.
    if (manualHeld) return {};
    if (robotBeam_.update(robotAdc, now)) return goal(true, now);
    if (opponentBeam_.update(opponentAdc, now)) return goal(false, now);
    return {};
  }

  void buttonFault() { state = State::Fault; }
  void sampleGap(uint32_t now) {
    // Time spent stalled in USB or planning is not evidence of a stable sample.
    candidateAt_ = now;
    robotBeam_.timing = opponentBeam_.timing = false;
  }
  bool totalsKnown() const { return state == State::Playing || state == State::Won ||
      (state == State::ResetPulse && winningReset_); }

  State state = State::Uncalibrated;
  uint8_t robot = 0, opponent = 0;
  static constexpr uint32_t POWER_STABLE_MS = 100;
  static constexpr uint32_t BOOT_MS = 8000;
  static constexpr uint32_t WIN_HOLD_MS = 2000;
  static constexpr uint32_t RESET_SETTLE_MS = 3000;

 private:
  void updatePower(uint32_t now, Power reading) {
    if (reading != candidate_) {
      candidate_ = reading;
      candidateAt_ = now;
    }
    if (uint32_t(now - candidateAt_) >= POWER_STABLE_MS) power_ = candidate_;
  }
  Action requestReset(uint32_t now) {
    resetAt_ = now;
    winningReset_ = state == State::Won;
    state = State::ResetPulse;
    return {Button::Reset, Event::None};
  }
  Action reset() {
    robot = opponent = 0;
    robotBeam_ = opponentBeam_ = GoalDetector{};
    state = State::Playing;
    return {Button::None, Event::Reset};
  }
  Action goal(bool robotSide, uint32_t now) {
    uint8_t &score = robotSide ? robot : opponent;
    if (++score == 9) {
      state = State::Won;
      wonAt_ = now;
      return {Button::None, robotSide ? Event::WinRobot : Event::WinOpponent};
    }
    return {Button::None, robotSide ? Event::GoalRobot : Event::GoalOpponent};
  }

  PowerBands bands_;
  Power power_ = Power::Unknown, candidate_ = Power::Unknown;
  GoalDetector robotBeam_, opponentBeam_;
  uint32_t bootAt_ = 0, candidateAt_ = 0, wonAt_ = 0, resetAt_ = 0;
  bool powerPressed_ = false, winningReset_ = false, awaitingReset_ = false;
};

} // namespace scoreboard
