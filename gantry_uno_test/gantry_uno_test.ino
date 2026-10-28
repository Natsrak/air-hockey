// CoreXY gantry test (Arduino Uno + 2x DM542T/TE)
// Library: AccelStepper (Library Manager -> "AccelStepper" by Mike McCauley)
// Serial Monitor: 115200 baud, line ending "Newline"

#include <AccelStepper.h>

// ===== Pins: change to match your wiring =====
const int A_PUL = 9, A_DIR = 8;   // motor A
const int B_PUL = 7, B_DIR = 6;   // motor B

// ===== Mechanics =====
const float STEPS_PER_MM = 20.0;  // 1600 pulses/rev / (40 teeth x 2 mm)

// ===== Direction fixes (see first-run steps) =====
bool SWAP_XY = false;  // set true if "x" moves the carriage along Y
int  X_SIGN  = 1;      // set -1 if X goes the wrong way
int  Y_SIGN  = 1;      // set -1 if Y goes the wrong way

// ===== Safety: no homing yet, limits are relative to where you start =====
const float LIMIT_X = 100;  // mm each way from the start position
const float LIMIT_Y = 100;

// ===== Motion (start gentle; these are per-motor belt speeds) =====
float speedMM = 125;   // mm/s
float accelMM = 2500;  // mm/s^2

AccelStepper motA(AccelStepper::DRIVER, A_PUL, A_DIR);
AccelStepper motB(AccelStepper::DRIVER, B_PUL, B_DIR);

float curX = 0, curY = 0;

// Motor positions -> carriage position
void updatePos() {
  float mx = (motA.currentPosition() + motB.currentPosition()) / (2.0 * STEPS_PER_MM);
  float my = (motA.currentPosition() - motB.currentPosition()) / (2.0 * STEPS_PER_MM);
  float px = SWAP_XY ? my : mx;
  float py = SWAP_XY ? mx : my;
  curX = px * X_SIGN;
  curY = py * Y_SIGN;
}

// Straight-line move to absolute (x, y) in mm
void moveTo(float x, float y) {
  if (fabs(x) > LIMIT_X || fabs(y) > LIMIT_Y) {
    Serial.println(F("Outside test limits, ignored"));
    return;
  }
  float px = x * X_SIGN, py = y * Y_SIGN;
  float mx = SWAP_XY ? py : px;
  float my = SWAP_XY ? px : py;

  // CoreXY: A = x + y, B = x - y
  long a = lround((mx + my) * STEPS_PER_MM);
  long b = lround((mx - my) * STEPS_PER_MM);

  long dA = labs(a - motA.currentPosition());
  long dB = labs(b - motB.currentPosition());
  long dMax = max(dA, dB);
  if (dMax == 0) return;

  // Scale each motor by its share of the move so both start and stop
  // together, which keeps the path straight
  float v = speedMM * STEPS_PER_MM, acc = accelMM * STEPS_PER_MM;
  float kA = (float)dA / dMax, kB = (float)dB / dMax;
  motA.setMaxSpeed(max(v * kA, 1.0f));
  motA.setAcceleration(max(acc * kA, 1.0f));
  motB.setMaxSpeed(max(v * kB, 1.0f));
  motB.setAcceleration(max(acc * kB, 1.0f));
  motA.moveTo(a);
  motB.moveTo(b);

  while (motA.distanceToGo() != 0 || motB.distanceToGo() != 0) {
    if (Serial.available()) {            // send anything = controlled stop
      while (Serial.available()) Serial.read();
      motA.stop();
      motB.stop();
      Serial.println(F("Stopping"));
    }
    motA.run();
    motB.run();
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
  Serial.print(F("X = ")); Serial.print(curX);
  Serial.print(F("  Y = ")); Serial.println(curY);
}

void printHelp() {
  Serial.println(F("x <mm>      move X relative      e.g. x 20"));
  Serial.println(F("y <mm>      move Y relative"));
  Serial.println(F("g <x> <y>   go to absolute position"));
  Serial.println(F("sq <mm>     square starting here"));
  Serial.println(F("d <mm>      both diagonals out and back (one motor each)"));
  Serial.println(F("v <mm/s>    set speed        a <mm/s^2>  set accel"));
  Serial.println(F("z           make current position 0,0"));
  Serial.println(F("p           print position"));
  Serial.println(F("send anything during a move = stop"));
}

void setup() {
  Serial.begin(115200);
  motA.setMinPulseWidth(5);  // DM542 needs >= 2.5 us pulses
  motB.setMinPulseWidth(5);
  Serial.println(F("CoreXY test. Center the carriage by hand BEFORE powering the drivers."));
  printHelp();
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  char buf[40];
  line.toCharArray(buf, sizeof(buf));
  char *cmd = strtok(buf, " ");
  char *t1 = strtok(NULL, " ");
  char *t2 = strtok(NULL, " ");
  float n1 = t1 ? atof(t1) : 0;
  float n2 = t2 ? atof(t2) : 0;

  if      (!strcmp(cmd, "x"))  moveTo(curX + n1, curY);
  else if (!strcmp(cmd, "y"))  moveTo(curX, curY + n1);
  else if (!strcmp(cmd, "g"))  moveTo(n1, n2);
  else if (!strcmp(cmd, "sq")) square(n1);
  else if (!strcmp(cmd, "d"))  diagonals(n1);
  else if (!strcmp(cmd, "v"))  { speedMM = n1; Serial.print(F("speed = ")); Serial.println(speedMM); }
  else if (!strcmp(cmd, "a"))  { accelMM = n1; Serial.print(F("accel = ")); Serial.println(accelMM); }
  else if (!strcmp(cmd, "z"))  { motA.setCurrentPosition(0); motB.setCurrentPosition(0); updatePos(); }
  else if (!strcmp(cmd, "p"))  { }
  else { printHelp(); return; }
  printPos();
}
