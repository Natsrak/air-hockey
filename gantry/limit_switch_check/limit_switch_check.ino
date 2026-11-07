// Standalone INPUT diagnostic. No STEP/DIR generation, motion, or homing.
// Pin map copied from gantry/homing_settings.json when this sketch was created.
// GP numbers, NOT physical header pin numbers. NC -> GND, pull-up enabled.
#include <Arduino.h>
struct SwitchInput {
  const char *name;
  uint8_t pin;
  bool activeHigh;
  bool raw, stable;
  uint32_t changedAt;
};
SwitchInput switches[] = {
  {"top_left", 21, true, false, false, 0},
  {"top_right", 20, true, false, false, 0},
  {"bottom_left", 7, true, false, false, 0},
  {"bottom_right", 15, true, false, false, 0},
  {"top_middle", 22, true, false, false, 0},
  {"bottom_middle", 6, true, false, false, 0},
};
const uint32_t DEBOUNCE_MS=20;
static bool announced=false;
static bool connectedLast=false;

static void printOne(const SwitchInput &s) {
  Serial.print(s.name); Serial.print("  GP"); Serial.print(s.pin);
  Serial.print("  "); Serial.println(s.stable?"PRESSED / OPEN":"released / closed");
}
static void printAll() {
  Serial.println("--- Limit switch inputs ---");
  for (const auto &s:switches) printOne(s);
  Serial.println("NC wiring: PRESSED/OPEN also means disconnected wire. Send ? to list all.");
}
void setup() {
  Serial.begin(115200);
  for (auto &s:switches) {
    pinMode(s.pin,INPUT_PULLUP);
    s.raw=s.stable=(digitalRead(s.pin)==(s.activeHigh?HIGH:LOW));
    s.changedAt=millis();
  }
}
void loop() {
  bool connected=bool(Serial);
  if (connected && !connectedLast) announced=false;
  connectedLast=connected;
  if (connected && !announced) {
    Serial.println("SWITCH CHECK ONLY - no motor pulses. Keep motor power OFF.");
    printAll(); announced=true;
  }
  uint32_t now=millis();
  for (auto &s:switches) {
    bool pressed=(digitalRead(s.pin)==(s.activeHigh?HIGH:LOW));
    if (pressed!=s.raw) { s.raw=pressed; s.changedAt=now; }
    if (s.stable!=s.raw && uint32_t(now-s.changedAt)>=DEBOUNCE_MS) {
      s.stable=s.raw;
      if (connected) printOne(s);
    }
  }
  while (Serial.available()) {
    char ch=Serial.read();
    if (ch=='?' || ch=='p') printAll();
  }
  delay(1);
}
