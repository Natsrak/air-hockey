#include <Arduino.h>
#include "goal_detector.h"

const uint8_t OPPONENT_PIN = 27;
const uint8_t ROBOT_PIN = 26;
GoalDetector opponentSensor, robotSensor;
uint32_t opponentScore = 0, robotScore = 0;
uint32_t lastReport = 0;
uint16_t opponentAdc = 0, robotAdc = 0;

void report() {
  if (!Serial) return;
  // Absolute totals allow the display to resynchronize after reconnecting.
  Serial.print("SCORE,1,");
  Serial.print(opponentScore); Serial.print(',');
  Serial.print(robotScore); Serial.print(',');
  // Voltage fields stay in physical pin order: GP26, GP27.
  Serial.print(robotAdc); Serial.print(',');
  Serial.println(opponentAdc);
}

void setup() {
  // Keep the gantry signal lines quiet if using the shared project Pico.
  for (uint8_t pin = 2; pin <= 5; ++pin) pinMode(pin, INPUT_PULLDOWN);
  Serial.begin(115200);
  analogReadResolution(12);
}

void loop() {
  uint32_t now = millis();
  opponentAdc = analogRead(OPPONENT_PIN);
  robotAdc = analogRead(ROBOT_PIN);
  bool changed = false;
  if (opponentSensor.update(opponentAdc, now)) { ++opponentScore; changed = true; }
  if (robotSensor.update(robotAdc, now)) { ++robotScore; changed = true; }
  while (Serial.available()) {
    char command = Serial.read();
    if (command == 'r' || command == 'R') {
      opponentScore = robotScore = 0;
      opponentSensor = GoalDetector{};
      robotSensor = GoalDetector{};
      changed = true;
    }
    if (command == '?') changed = true;
  }
  if (changed || uint32_t(now - lastReport) >= 1000) {
    report(); lastReport = now;
  }
  delay(1);
}
