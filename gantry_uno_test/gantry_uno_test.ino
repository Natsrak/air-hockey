// CoreXY gantry on an Arduino Uno + 2x DM542T/TE (bench test and go-to-point demo)
// Library: AccelStepper (Library Manager -> "AccelStepper" by Mike McCauley)
// Serial: 115200 baud, line ending "Newline"
//
// Two ways to drive it, one line each:
//  - JSON, same as the Pico (docs/serial-protocol.md), so trajectory_planning/
//    works unchanged: MOVE (x/y only; heading, speed and time are ignored),
//    STOP, SET_POS, STATE, LIMITS
//  - short text commands for debugging by hand: type "?" for the list
//
// Units: mm, ms, mm/ms (= m/s), mm/ms^2.
// Moves block. Sending anything during a move stops it, and that line is dropped.

#include <AccelStepper.h>
#error "Legacy Uno motion disabled: verified limit wiring and bounded homing are unavailable. Use the shared interrupt-protected Pico gantry/demo firmware."

// ===== Pins: change to match your wiring =====
const int A_PUL = 9, A_DIR = 8;   // motor A
const int B_PUL = 7, B_DIR = 6;   // motor B

// ===== Mechanics =====
const float STEPS_PER_MM = 20.0;  // 1600 pulses/rev / (40 teeth x 2 mm)

// ===== Direction fixes (see first-run steps) =====
const bool SWAP_XY = false;  // set true if "x" moves the carriage along Y
const int  X_SIGN  = -1;      // set -1 if X goes the wrong way
const int  Y_SIGN  = -1;      // set -1 if Y goes the wrong way

// ===== Walls =====
// Until SET_POS (or "h"), positions are relative to where the carriage was at
// power-up and moves stay within BENCH_LIMIT of it. After SET_POS, positions are
// table-frame mm and the table walls apply (same values as gantry/config.h).
const float BENCH_LIMIT = 200;
const float X_MIN = 54.5, X_MAX = 600.5;
const float Y_MIN = 54.5, Y_MAX = 600;

// ===== Motion (per-motor belt speed; AccelStepper tops out ~0.125 mm/ms) =====
float speedMM = 0.125;   // mm/ms
float accelMM = 0.0025;  // mm/ms^2 (= 2500 mm/s^2)
const float MAX_SPEED = 0.25, MAX_ACCEL = 0.02;

AccelStepper motA(AccelStepper::DRIVER, A_PUL, A_DIR);
AccelStepper motB(AccelStepper::DRIVER, B_PUL, B_DIR);

float curX = 0, curY = 0;
bool homed = false;

char line[128];
byte lineLen = 0;

// ---------- kinematics

// Table position -> motor steps. CoreXY: A = x + y, B = x - y
void toSteps(float x, float y, long *a, long *b) {
  float px = x * X_SIGN, py = y * Y_SIGN;
  float mx = SWAP_XY ? py : px;
  float my = SWAP_XY ? px : py;
  *a = lround((mx + my) * STEPS_PER_MM);
  *b = lround((mx - my) * STEPS_PER_MM);
}

// Motor positions -> carriage position
void updatePos() {
  float mx = (motA.currentPosition() + motB.currentPosition()) / (2.0 * STEPS_PER_MM);
  float my = (motA.currentPosition() - motB.currentPosition()) / (2.0 * STEPS_PER_MM);
  float px = SWAP_XY ? my : mx;
  float py = SWAP_XY ? mx : my;
  curX = px * X_SIGN;
  curY = py * Y_SIGN;
}

bool inTable(float x, float y) {
  return x >= X_MIN && x <= X_MAX && y >= Y_MIN && y <= Y_MAX;
}

bool inWalls(float x, float y) {
  if (homed) return inTable(x, y);
  return fabs(x) <= BENCH_LIMIT && fabs(y) <= BENCH_LIMIT;
}

void setPosition(float x, float y) {
  long a, b;
  toSteps(x, y, &a, &b);
  motA.setCurrentPosition(a);
  motB.setCurrentPosition(b);
  updatePos();
}

// ---------- motion

// Rough time for the busier motor's trapezoid, in ms
float estimateMs(float x, float y) {
  long a, b;
  toSteps(x, y, &a, &b);
  float d = max(labs(a - motA.currentPosition()), labs(b - motB.currentPosition())) / STEPS_PER_MM;
  if (d >= speedMM * speedMM / accelMM) return d / speedMM + speedMM / accelMM;
  return 2 * sqrt(d / accelMM);
}

// Straight-line move to absolute (x, y). Caller checks the walls.
// Returns false if serial input stopped it.
bool moveTo(float x, float y) {
  long a, b;
  toSteps(x, y, &a, &b);
  long dA = labs(a - motA.currentPosition());
  long dB = labs(b - motB.currentPosition());
  long dMax = max(dA, dB);
  if (dMax == 0) return true;

  // Scale each motor by its share of the move so both start and stop
  // together, which keeps the path straight. AccelStepper wants steps/s.
  float v = speedMM * 1e3 * STEPS_PER_MM, acc = accelMM * 1e6 * STEPS_PER_MM;
  float kA = (float)dA / dMax, kB = (float)dB / dMax;
  motA.setMaxSpeed(max(v * kA, 1.0f));
  motA.setAcceleration(max(acc * kA, 1.0f));
  motB.setMaxSpeed(max(v * kB, 1.0f));
  motB.setAcceleration(max(acc * kB, 1.0f));
  motA.moveTo(a);
  motB.moveTo(b);

  bool stopped = false;
  while (motA.distanceToGo() != 0 || motB.distanceToGo() != 0) {
    if (!stopped && Serial.available()) {  // anything = controlled stop
      while (Serial.available()) Serial.read();
      motA.stop();
      motB.stop();
      stopped = true;
    }
    motA.run();
    motB.run();
  }
  updatePos();
  return !stopped;
}

// ---------- JSON (flat objects only, as json.dumps sends them)

// Points just past `"key":`, or returns NULL
const char *jsonValue(const char *s, const char *key) {
  char pat[16];
  snprintf(pat, sizeof(pat), "\"%s\"", key);
  const char *p = strstr(s, pat);
  if (!p) return NULL;
  p += strlen(pat);
  while (*p == ' ') p++;
  if (*p != ':') return NULL;
  p++;
  while (*p == ' ') p++;
  return p;
}

bool jsonNum(const char *s, const char *key, float *out) {
  const char *p = jsonValue(s, key);
  if (!p) return false;
  char *end;
  double v = strtod(p, &end);
  if (end == p) return false;
  *out = v;
  return true;
}

bool jsonStr(const char *s, const char *key, char *out, size_t n) {
  const char *p = jsonValue(s, key);
  if (!p || *p != '"') return false;
  p++;
  size_t i = 0;
  while (*p && *p != '"' && i < n - 1) out[i++] = *p++;
  out[i] = 0;
  return *p == '"';
}

// Replies are printed in pieces: replyStart, optional fields, replyEnd
void replyStart(long id, const char *status) {
  Serial.print('{');
  if (id >= 0) {
    Serial.print(F("\"id\":"));
    Serial.print(id);
    Serial.print(',');
  }
  Serial.print(F("\"status\":\""));
  Serial.print(status);
  Serial.print('"');
}

void replyEnd() { Serial.println('}'); }

void reply(long id, const char *status) {
  replyStart(id, status);
  replyEnd();
}

void replyError(long id, const char *reason) {
  replyStart(id, "ERROR");
  Serial.print(F(",\"reason\":\""));
  Serial.print(reason);
  Serial.print('"');
  replyEnd();
}

void printPosFields() {
  Serial.print(F(",\"a\":"));      Serial.print(motA.currentPosition());
  Serial.print(F(",\"b\":"));      Serial.print(motB.currentPosition());
  Serial.print(F(",\"x_mm\":"));   Serial.print(curX);
  Serial.print(F(",\"y_mm\":"));   Serial.print(curY);
  Serial.print(F(",\"homed\":"));  Serial.print(homed ? F("true") : F("false"));
}

void handleJson(const char *s) {
  float f, x, y;
  long id = jsonNum(s, "id", &f) ? (long)f : -1;
  char cmd[12];
  if (!jsonStr(s, "cmd", cmd, sizeof(cmd))) return replyError(id, "bad_json");
  bool hasXY = jsonNum(s, "x_mm", &x) && jsonNum(s, "y_mm", &y);

  if (!strcmp(cmd, "MOVE")) {
    if (!homed) return replyError(id, "not_homed");
    if (!hasXY) return replyError(id, "missing_xy");
    if (!inTable(x, y)) return replyError(id, "out_of_bounds");
    replyStart(id, "ACCEPTED");
    Serial.print(F(",\"t_ms\":"));
    Serial.print(estimateMs(x, y));
    replyEnd();
    bool done = moveTo(x, y);
    replyStart(id, done ? "DONE" : "ABORTED");
    printPosFields();
    replyEnd();
  } else if (!strcmp(cmd, "STOP")) {
    reply(id, "ACCEPTED");  // moves block, so there's nothing moving to stop
  } else if (!strcmp(cmd, "SET_POS")) {
    if (!hasXY) return replyError(id, "missing_xy");
    if (!inTable(x, y)) return replyError(id, "out_of_bounds");
    homed = true;
    setPosition(x, y);
    reply(id, "ACCEPTED");
  } else if (!strcmp(cmd, "STATE")) {
    Serial.print(F("{\"type\":\"state\",\"moving\":false"));
    printPosFields();
    replyEnd();
  } else if (!strcmp(cmd, "LIMITS")) {
    if (jsonNum(s, "v_mm_ms", &f)) speedMM = constrain(f, 0.001, MAX_SPEED);
    if (jsonNum(s, "a_mm_ms2", &f)) accelMM = constrain(f, 0.0001, MAX_ACCEL);
    replyStart(id, "ACCEPTED");
    Serial.print(F(",\"v_mm_ms\":"));  Serial.print(speedMM, 4);
    Serial.print(F(",\"a_mm_ms2\":")); Serial.print(accelMM, 5);
    replyEnd();
  } else {
    replyError(id, "unknown_cmd");
  }
}

// ---------- text commands

void goText(float x, float y) {
  if (!inWalls(x, y)) {
    Serial.println(homed ? F("Outside table walls, ignored") : F("Outside bench limits, ignored"));
    return;
  }
  if (!moveTo(x, y)) Serial.println(F("Stopped"));
}

void square(float s) {
  float x0 = curX, y0 = curY;
  goText(x0 + s, y0);
  goText(x0 + s, y0 + s);
  goText(x0, y0 + s);
  goText(x0, y0);
}

// Each diagonal turns only ONE motor: a good check of the belt routing
void diagonals(float s) {
  float x0 = curX, y0 = curY;
  goText(x0 + s, y0 + s); goText(x0, y0);
  goText(x0 + s, y0 - s); goText(x0, y0);
}

void printPos() {
  Serial.print(F("X = ")); Serial.print(curX);
  Serial.print(F("  Y = ")); Serial.print(curY);
  Serial.println(homed ? F("  (table frame)") : F("  (relative to start)"));
}

void printHelp() {
  Serial.println(F("x <mm>       move X relative      e.g. x 20"));
  Serial.println(F("y <mm>       move Y relative"));
  Serial.println(F("g <x> <y>    go to absolute position"));
  Serial.println(F("sq <mm>      square starting here"));
  Serial.println(F("d <mm>       both diagonals out and back (one motor each)"));
  Serial.println(F("v <mm/ms>    set speed (0.125 = 125 mm/s)"));
  Serial.println(F("a <mm/ms^2>  set accel (0.0025 = 2500 mm/s^2)"));
  Serial.println(F("h <x> <y>    I'm at table position x,y (same as SET_POS)"));
  Serial.println(F("z            make current position 0,0, back to bench limits"));
  Serial.println(F("p            print position"));
  Serial.println(F("{...}        JSON command, see docs/serial-protocol.md"));
  Serial.println(F("send anything during a move = stop"));
}

void handleText(char *s) {
  char *cmd = strtok(s, " ");
  if (!cmd) return;
  char *t1 = strtok(NULL, " ");
  char *t2 = strtok(NULL, " ");
  float n1 = t1 ? atof(t1) : 0;
  float n2 = t2 ? atof(t2) : 0;

  if      (!strcmp(cmd, "x"))  goText(curX + n1, curY);
  else if (!strcmp(cmd, "y"))  goText(curX, curY + n1);
  else if (!strcmp(cmd, "g"))  goText(n1, n2);
  else if (!strcmp(cmd, "sq")) square(n1);
  else if (!strcmp(cmd, "d"))  diagonals(n1);
  else if (!strcmp(cmd, "v"))  { speedMM = constrain(n1, 0.001, MAX_SPEED); Serial.print(F("speed = ")); Serial.println(speedMM, 4); }
  else if (!strcmp(cmd, "a"))  { accelMM = constrain(n1, 0.0001, MAX_ACCEL); Serial.print(F("accel = ")); Serial.println(accelMM, 5); }
  else if (!strcmp(cmd, "h")) {
    if (!inTable(n1, n2)) { Serial.println(F("Outside table walls, ignored")); return; }
    homed = true;
    setPosition(n1, n2);
  }
  else if (!strcmp(cmd, "z"))  { homed = false; setPosition(0, 0); }
  else if (!strcmp(cmd, "p"))  { }
  else { printHelp(); return; }
  printPos();
}

// ---------- main

void setup() {
  Serial.begin(115200);
  motA.setMinPulseWidth(5);  // DM542 needs >= 2.5 us pulses
  motB.setMinPulseWidth(5);
  Serial.println(F("CoreXY Uno. Center the carriage by hand BEFORE powering the drivers. ? for help."));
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
    char *s = line;
    while (*s == ' ') s++;
    if (*s == '{') handleJson(s);
    else handleText(s);
  }
}
