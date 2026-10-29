// Raspberry Pi Pico, Arduino-Pico core. USB Serial, NOT GPIO UART.
// Communication example only: this sketch does not generate motor pulses.
#include <Arduino.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

bool puckDetected = false;
float puckXcm = 0, puckYcm = 0;
unsigned long lastPacketMs = 0;
const unsigned long LINK_TIMEOUT_MS = 500;
char line[128];
size_t used = 0;
bool discardLine = false;

void invalidatePuck() {
  puckDetected = false;
  puckXcm = puckYcm = 0;
}

void receivePacket(const char *message) {
  unsigned long sequence;
  int detected;
  float x, y;
  char extra;
  // A seventh character match rejects trailing garbage after the six fields.
  if (sscanf(message, "PUCK,1,%lu,%d,%f,%f%c", &sequence, &detected, &x, &y, &extra) != 4 ||
      (detected != 0 && detected != 1) || !isfinite(x) || !isfinite(y)) {
    invalidatePuck();
    return;
  }
  lastPacketMs = millis();
  puckDetected = detected == 1;
  puckXcm = puckDetected ? x : 0;
  puckYcm = puckDetected ? y : 0;
  Serial.print("ACK,");
  Serial.println(sequence);
}

void setup() {
  Serial.begin(115200);
  // Do not wait for a Serial Monitor: the Jetson is the USB host.
  pinMode(LED_BUILTIN, OUTPUT);
}

void loop() {
  // Bound work per iteration so the timeout check remains responsive.
  for (int n = 0; n < 256 && Serial.available(); n++) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      if (!discardLine) {
        line[used] = '\0';
        receivePacket(line);
      } else {
        invalidatePuck();
      }
      used = 0;
      discardLine = false;
    } else if (!discardLine) {
      if (used < sizeof(line)-1) line[used++] = c;
      else discardLine = true;
    }
  }
  if (millis()-lastPacketMs > LINK_TIMEOUT_MS) invalidatePuck();
  digitalWrite(LED_BUILTIN, puckDetected ? HIGH : LOW);
  // Future control code may consume puckDetected/puckXcm/puckYcm here.
}
