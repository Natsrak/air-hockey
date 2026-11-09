// CoreXY bench test on the Pico W (74AHCT125 -> 2x DM542T/TE), FastAccelStepper.
// Port of the Uno sketch's text commands (gantry_uno_test/), for bring-up and
// ramping speed on the Pico with a known-good step library.
// Board: Earle Philhower arduino-pico, --fqbn rp2040:rp2040:rpipicow:os=freertos
//   (FastAccelStepper's Pico driver needs FreeRTOS; upload.py picks this for you)
// Library: FastAccelStepper (steps come from PIO, not the CPU)
// Serial: USB, line ending "Newline"
//
// Units: mm, mm/ms (= m/s), mm/ms^2. Speeds and accels are per motor (belt).
// Sending anything during a move stops it (decelerating), and that line is dropped.

#ifndef __FREERTOS
#error "Arduino IDE: set Tools > Operating System > FreeRTOS SMP (FastAccelStepper needs it on the Pico). upload.py does this for you."
#endif
#include <FastAccelStepper.h>
#include <hardware/gpio.h>

// ===== Pins (GPIO -> 74AHCT125 -> driver PUL+/DIR+) =====
const uint8_t A_STEP = 2, A_DIR = 3;   // motor A: 1A, 2A
const uint8_t B_STEP = 4, B_DIR = 5;   // motor B: 3A, 4A
const uint8_t MOTOR_SIGNAL_PINS[] = {A_STEP, A_DIR, B_STEP, B_DIR};

// DM542 needs DIR >= 5 us before the next step edge. Without a delay the PIO
// changes DIR ~50 ns before stepping. FastAccelStepper's minimum on the Pico
// is 200 us (smaller values are rounded up), which only pauses reversals.
const uint16_t DIR_DELAY_US = 200;
// Step pulse width isn't settable on the Pico: STEP is a 50% square wave, so
// high time is half the step period (10 us at 50k steps/s, well over 2.5 us).

// ===== Mechanics =====
const float STEPS_PER_MM = 20.0;  // 1600 pulses/rev / (40 teeth x 2 mm)

// ===== Direction fixes (see first-run steps) =====
const bool SWAP_XY = false;  // set true if "x" moves the carriage along Y
const int  X_SIGN  = -1;      // set -1 if X goes the wrong way
const int  Y_SIGN  = 1;      // set -1 if Y goes the wrong way

// ===== Safety: no homing yet, limits are relative to where you start =====
const float LIMIT_X = 400;  // mm each way from the start position
const float LIMIT_Y = 400;

// ===== Limit switches =====
// NC lever switches: GPIO -> switch (C and NC terminals) -> GND, Pico pull-up.
// Normal (closed) reads LOW. Pressed OR a broken wire reads HIGH: both trip.
// `on`: set true once that switch is wired (an unwired pin reads HIGH).
// axis/dir: the carriage travel it guards, in the same x/y as the commands
// ('x', -1 = the switch at the -X end).
struct LimitSwitch { uint8_t pin; char axis; int8_t dir; bool on; const char *name; };
LimitSwitch SWITCHES[] = {
  {10, 'x', -1, false, "X-"},
  {11, 'x', +1, false, "X+"},
  {12, 'y', -1, false, "Y-"},
};
const int NUM_SWITCHES = sizeof(SWITCHES) / sizeof(SWITCHES[0]);

// ===== Motion (start gentle, ramp up by hand) =====
float speedMM = 1.5;    // mm/ms   (3000 mm/s)
float accelMM = 0.005;  // mm/ms^2 (5000 mm/s^2)
const float MAX_SPEED = 2.5, MAX_ACCEL = 0.04;  // 2500 mm/s = 50k steps/s

FastAccelStepperEngine engine;
FastAccelStepper *motA = nullptr;
FastAccelStepper *motB = nullptr;

float curX = 0, curY = 0;
bool limitHalt = false;  // set by a switch trip, ends a sq/d sequence

char line[64];
byte lineLen = 0;

// Motor positions -> carriage position
void updatePos() {
  long a = motA->getCurrentPosition(), b = motB->getCurrentPosition();
  float mx = (a + b) / (2.0 * STEPS_PER_MM);
  float my = (a - b) / (2.0 * STEPS_PER_MM);
  float px = SWAP_XY ? my : mx;
  float py = SWAP_XY ? mx : my;
  curX = px * X_SIGN;
  curY = py * Y_SIGN;
}

// A tripped switch that guards travel in direction (dx, dy), or -1
int blockingSwitch(float dx, float dy) {
  for (int i = 0; i < NUM_SWITCHES; i++) {
    const LimitSwitch &s = SWITCHES[i];
    float d = s.axis == 'x' ? dx : dy;
    if (s.on && d * s.dir > 0 && digitalRead(s.pin) == HIGH) return i;
  }
  return -1;
}

// Straight-line move to absolute (x, y) in mm
void moveTo(float x, float y) {
  if (limitHalt) return;
  if (fabs(x) > LIMIT_X || fabs(y) > LIMIT_Y) {
    Serial.println("Outside test limits, ignored");
    return;
  }
  float dx = x - curX, dy = y - curY;
  int sw = blockingSwitch(dx, dy);
  if (sw >= 0) {
    Serial.print("Limit switch "); Serial.print(SWITCHES[sw].name);
    Serial.println(" is pressed, won't move toward it");
    return;
  }
  float px = x * X_SIGN, py = y * Y_SIGN;
  float mx = SWAP_XY ? py : px;
  float my = SWAP_XY ? px : py;

  // CoreXY: A = x + y, B = x - y
  long a = lround((mx + my) * STEPS_PER_MM);
  long b = lround((mx - my) * STEPS_PER_MM);

  long dA = labs(a - motA->getCurrentPosition());
  long dB = labs(b - motB->getCurrentPosition());
  long dMax = max(dA, dB);
  if (dMax == 0) return;

  // Scale each motor by its share of the move so both start and stop
  // together, which keeps the path straight. Speed in milli-steps/s so the
  // smaller share doesn't lose precision to rounding.
  float v = speedMM * 1e3 * STEPS_PER_MM;   // steps/s
  float acc = accelMM * 1e6 * STEPS_PER_MM; // steps/s^2
  float kA = (float)dA / dMax, kB = (float)dB / dMax;
  motA->setSpeedInMilliHz(max((uint32_t)(v * kA * 1000), (uint32_t)1000));
  motA->setAcceleration(max((int32_t)(acc * kA), (int32_t)1));
  motB->setSpeedInMilliHz(max((uint32_t)(v * kB * 1000), (uint32_t)1000));
  motB->setAcceleration(max((int32_t)(acc * kB), (int32_t)1));
  motA->moveTo(a);
  motB->moveTo(b);

  bool stopped = false;
  while (motA->isRunning() || motB->isRunning()) {
    sw = blockingSwitch(dx, dy);
    if (sw >= 0) {
      // Stop dead: forceStop() would finish ~20 ms of queued steps first.
      // The position may now be off by a few steps (or more, if the motors
      // skipped), so re-zero before trusting it.
      motA->forceStopAndNewPosition(motA->getCurrentPosition());
      motB->forceStopAndNewPosition(motB->getCurrentPosition());
      limitHalt = true;
      Serial.print("Limit switch "); Serial.print(SWITCHES[sw].name);
      Serial.println(" hit, stopped. Position may be off: re-zero.");
      break;
    }
    if (!stopped && Serial.available()) {  // send anything = controlled stop
      while (Serial.available()) Serial.read();
      motA->stopMove();
      motB->stopMove();
      stopped = true;
      Serial.println("Stopping");
    }
    delay(1);  // FreeRTOS: let FastAccelStepper's ramp task and USB run
  }
  updatePos();
}

void square(float s) {
  float x0 = curX, y0 = curY;
  moveTo(x0 + s, y0);
  moveTo(x0 + s, y0 + s);
  moveTo(x0, y0 + s);
  moveTo(x0, y0);
}

// Each diagonal turns only ONE motor: a good check of the belt routing
void diagonals(float s) {
  float x0 = curX, y0 = curY;
  moveTo(x0 + s, y0 + s); moveTo(x0, y0);
  moveTo(x0 + s, y0 - s); moveTo(x0, y0);
}

void printPos() {
  Serial.print("X = "); Serial.print(curX);
  Serial.print("  Y = "); Serial.println(curY);
}

void printHelp() {
  Serial.println("x <mm>       move X relative      e.g. x 20");
  Serial.println("y <mm>       move Y relative");
  Serial.println("g <x> <y>    go to absolute position");
  Serial.println("sq <mm>      square starting here");
  Serial.println("d <mm>       both diagonals out and back (one motor each)");
  Serial.println("v <mm/ms>    set speed (0.05 = 50 mm/s)");
  Serial.println("a <mm/ms^2>  set accel (0.0003 = 300 mm/s^2)");
  Serial.println("z            make current position 0,0");
  Serial.println("p            print position");
  Serial.println("l            print limit switch states");
  Serial.println("send anything during a move = stop");
}

void handleLine(char *s) {
  char *cmd = strtok(s, " ");
  if (!cmd) return;
  char *t1 = strtok(NULL, " ");
  char *t2 = strtok(NULL, " ");
  float n1 = t1 ? atof(t1) : 0;
  float n2 = t2 ? atof(t2) : 0;
  limitHalt = false;

  if (!strcmp(cmd, "l")) {
    for (int i = 0; i < NUM_SWITCHES; i++) {
      const LimitSwitch &s = SWITCHES[i];
      Serial.print(s.name); Serial.print(" GP"); Serial.print(s.pin);
      Serial.print(digitalRead(s.pin) == HIGH ? "  OPEN (pressed or unwired)" : "  closed");
      Serial.println(s.on ? "" : "  [off in config]");
    }
    return;
  }
  if      (!strcmp(cmd, "x"))  moveTo(curX + n1, curY);
  else if (!strcmp(cmd, "y"))  moveTo(curX, curY + n1);
  else if (!strcmp(cmd, "g"))  moveTo(n1, n2);
  else if (!strcmp(cmd, "sq")) square(n1);
  else if (!strcmp(cmd, "d"))  diagonals(n1);
  else if (!strcmp(cmd, "v"))  { speedMM = constrain(n1, 0.001, MAX_SPEED); Serial.print("speed = "); Serial.println(speedMM, 4); }
  else if (!strcmp(cmd, "a"))  { accelMM = constrain(n1, 0.0001, MAX_ACCEL); Serial.print("accel = "); Serial.println(accelMM, 5); }
  else if (!strcmp(cmd, "z"))  { motA->setCurrentPosition(0); motB->setCurrentPosition(0); updatePos(); }
  else if (!strcmp(cmd, "p"))  { }
  else { printHelp(); return; }
  printPos();
}

void setup() {
  // Bias motor signals LOW from firmware startup until PIO takes ownership.
  // Keep physical pull-downs for reset/flashing; software is not active then.
  for (uint8_t pin : MOTOR_SIGNAL_PINS) {
    gpio_init(pin);
    gpio_pull_down(pin);
    gpio_put(pin, 0);
    gpio_set_dir(pin, GPIO_OUT);
  }
  Serial.begin(115200);
  engine.init();
  motA = engine.stepperConnectToPin(A_STEP);
  motB = engine.stepperConnectToPin(B_STEP);
  if (!motA || !motB) {
    // FastAccelStepper needs a whole free PIO block. On the Pico W the radio
    // driver takes part of one, which should leave the other free.
    while (true) {
      Serial.println("FastAccelStepper could not claim a PIO for the steppers. Halted.");
      delay(2000);
    }
  }
  motA->setDirectionPin(A_DIR, true, DIR_DELAY_US);
  motB->setDirectionPin(B_DIR, true, DIR_DELAY_US);
  // Do not call pinMode here: PIO owns the pins. Change only pad pull settings.
  for (uint8_t pin : MOTOR_SIGNAL_PINS) gpio_pull_down(pin);
  for (int i = 0; i < NUM_SWITCHES; i++) pinMode(SWITCHES[i].pin, INPUT_PULLUP);
  Serial.println("CoreXY Pico. Center the carriage by hand BEFORE powering the drivers.");
  Serial.println("GP2-GP5 internal pull-downs enabled; physical reset protection still required.");
  printHelp();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\n' && c != '\r') {
      if (lineLen < sizeof(line) - 1) line[lineLen++] = c;
      continue;
    }
    if (lineLen == 0) continue;
    line[lineLen] = 0;
    lineLen = 0;
    handleLine(line);
  }
  delay(1);
}
