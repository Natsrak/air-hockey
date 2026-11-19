// Input-only switch viewer with 5 ms stable-input debounce. No motor pulses.
#include <Arduino.h>
#include <hardware/gpio.h>
struct SwitchInput {
  const char *name;
  uint8_t pin;
  bool activeHigh;
  bool raw, stable;
  uint32_t changedAt;
};
#include "switch_inputs_generated.h"

static const uint32_t DEBOUNCE_US=5000;
static volatile bool rawHigh[30];
static volatile uint32_t changedAt[30];
static bool connectedLast=false;

// Every edge restarts the stability window. Never print from the ISR.
static void onEdge(uint pin, uint32_t events) {
  rawHigh[pin]=gpio_get(pin);
  changedAt[pin]=micros();
}

static void printState(const SwitchInput &s, bool high, uint32_t at) {
  Serial.print(at); Serial.print(" us  ");
  Serial.print(s.name); Serial.print("  GP"); Serial.print(s.pin);
  Serial.print(high?"  HIGH  ":"  LOW   ");
  Serial.println(high==s.activeHigh?"PRESSED / OPEN":"released / closed");
}

static void printAll() {
  Serial.println("SWITCH CHECK: 5 ms stable-input debounce; keep motor power OFF.");
  Serial.print("SETTINGS "); Serial.println(SETTINGS_DIGEST);
  for (const auto &s:switches) printState(s,s.stable,micros());
  Serial.println("NC to GND: open/disconnected also reads pressed. ? lists states.");
}

void setup() {
  for (uint8_t pin=2;pin<=5;pin++) pinMode(pin,INPUT_PULLDOWN);
  Serial.begin(115200);
  for (auto &s:switches) {
    pinMode(s.pin,INPUT_PULLUP);
    rawHigh[s.pin]=s.stable=gpio_get(s.pin);
    changedAt[s.pin]=micros();
  }
  for (const auto &s:switches)
    gpio_set_irq_enabled_with_callback(s.pin,GPIO_IRQ_EDGE_RISE|GPIO_IRQ_EDGE_FALL,true,onEdge);
}

void loop() {
  bool connected=bool(Serial);
  if (connected && !connectedLast) printAll();
  connectedLast=connected;
  for (auto &s:switches) {
    bool report=false;
    noInterrupts();
    uint32_t now=micros();
    bool high=rawHigh[s.pin];
    if (high!=s.stable && uint32_t(now-changedAt[s.pin])>=DEBOUNCE_US
        && bool(gpio_get(s.pin))==high) {
      s.stable=high;
      report=true;
    }
    interrupts();
    if (connected && report) printState(s,high,now);
  }
  while (Serial.available()) {
    char c=Serial.read();
    if (c=='?' || c=='p') printAll();
  }
}
