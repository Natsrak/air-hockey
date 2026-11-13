// Gantry configuration: pins, mechanics, limits, table frame.
// All lengths in mm, speeds in mm/s, accelerations in mm/s^2.
#pragma once
#include <stdint.h>

// ===== Pins (Pico W GPIO numbers, each through a 74AHCT125 channel) =====
// Reserved, don't use: GP0/1 UART, GP6-9 encoder I2C, GP10-12 limit switches, GP26-28 analog
const uint8_t PIN_A_PUL = 2, PIN_A_DIR = 3;  // motor A: 1A, 2A
const uint8_t PIN_B_PUL = 4, PIN_B_DIR = 5;  // motor B: 3A, 4A

// ===== Limit switches =====
// NC lever switches: GPIO -> switch (C and NC terminals) -> GND, Pico pull-up.
// Normal (closed) reads LOW. Pressed OR a broken wire reads HIGH: both trip.
// `on`: set true once that switch is wired (an unwired pin reads HIGH).
// axis/dir: the travel it guards, table frame ('x', -1 = the switch at x min).
// A trip while moving toward it stops the steps dead and drops `homed`.
struct LimitSwitch { uint8_t pin; char axis; int8_t dir; bool on; const char *name; bool activeHigh; };
#include "homing_config_generated.h"
static const auto &LIMIT_SWITCHES = home_settings::SWITCHES;
const int NUM_LIMIT_SWITCHES = home_settings::SWITCH_COUNT;

// ===== Mechanics =====
const float STEPS_PER_MM = 20.0f;  // 1600 pulses/rev / (40 teeth x 2 mm)

// Direction fixes, same meaning as in the Uno test sketch
const bool SWAP_XY = false;  // true if table x moves the carriage along y
const int  X_SIGN  = -1;      // -1 if +x goes the wrong way
const int  Y_SIGN  = -1;     // flipped for the rewired gantry

// ===== Table frame =====
// Matches trajectory_planning/: origin at a corner of the playing surface on
// the robot's end, x across the table, y toward the opponent.
// Limits are for the mallet CENTER. Placeholders until measured on the frame.
const float TABLE_W    = 655.0f;  // playing surface width
const float MALLET_R   = 49.5f;   // 99 mm mallet
const float WALL_GAP   = 5.0f;    // keep this far off the walls
const float X_MIN      = MALLET_R + WALL_GAP;
const float X_MAX      = TABLE_W - MALLET_R - WALL_GAP;
const float Y_MIN      = MALLET_R + WALL_GAP;
const float Y_MAX      = 600.0f;  // midline is ~670; stay on the robot's half

// ===== Motion limits, per motor (belt mm) =====
// Defaults are gentle. Raise them at runtime with the LIMITS command while
// measuring stall limits; they can never exceed the hard caps.
const float DEFAULT_V_MAX = 300.0f;
const float DEFAULT_A_MAX = 3000.0f;
const float HARD_V_MAX    = 2500.0f;   // 50k steps/s
const float HARD_A_MAX    = 40000.0f;

// Text demo Cartesian acceleration settings (mm/s^2).
const float DEMO_DEFAULT_AX_MAX = 5000.0f;
const float DEMO_DEFAULT_AY_MAX = 5000.0f;
const float DEMO_HARD_AXIS_A_MAX = 10000.0f; // 0.01 mm/ms^2

// ===== Step generation (core 1) =====
const uint32_t SEG_US       = 1000;  // trajectory sampled once per segment
const uint32_t LEAD_SEGS    = 3;     // new trajectories start this many segments ahead
const uint32_t PULSE_US     = 5;     // DM542: >= 2.5 us high
const uint32_t MIN_LOW_US   = 5;     // low time between pulses
const uint32_t DIR_SETUP_US = 10;    // DM542: DIR >= 5 us before the step edge
// Hard cap on steps per segment: 50 per ms = 2500 mm/s. More means a bug.
const int32_t  MAX_STEPS_PER_SEG = (int32_t)(HARD_V_MAX * STEPS_PER_MM * SEG_US / 1e6f);

// ===== Serial =====
const uint32_t BAUD = 115200;          // ignored by USB CDC, kept for the Uno-style tools
const uint32_t DEFAULT_STREAM_HZ = 100;
