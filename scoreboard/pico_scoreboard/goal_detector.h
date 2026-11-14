#pragma once
#include <stdint.h>

// Require a clear sensor before arming, including at boot and after reset.
struct GoalDetector {
  bool armed = false;
  bool timing = false;
  uint32_t since = 0;
  bool coolingDown = false;
  uint32_t scoredAt = 0;
  static constexpr uint16_t BLOCKED_ADC = 496; // 0.40 V at 3.3 V / 4095
  static constexpr uint16_t CLEAR_ADC = 310;   // 0.25 V
  static constexpr uint32_t BLOCK_MS = 3;
  static constexpr uint32_t CLEAR_MS = 200;
  static constexpr uint32_t COOLDOWN_MS = 1000;

  bool update(uint16_t adc, uint32_t now) {
    // Ignore the whole post-goal transition, then require a fresh stable clear.
    if (coolingDown) {
      if (uint32_t(now - scoredAt) < COOLDOWN_MS) return false;
      coolingDown = false;
      timing = false;
    }
    bool qualifying = armed ? adc >= BLOCKED_ADC : adc <= CLEAR_ADC;
    if (!qualifying) { timing = false; return false; }
    if (!timing) { timing = true; since = now; }
    if (uint32_t(now - since) < (armed ? BLOCK_MS : CLEAR_MS)) return false;
    bool goal = armed;
    if (goal) { coolingDown = true; scoredAt = now; }
    armed = !armed;
    timing = false;
    return goal;
  }
};
