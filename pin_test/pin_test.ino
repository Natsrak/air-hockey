// 74AHCT125 check for the Pico W, before the drivers are connected.
// Board: Earle Philhower arduino-pico, --fqbn rp2040:rp2040:rpipicow
// Serial: any baud, USB
//
// Drives GP2..GP5 high one at a time (2 s high, 2 s low) and prints which one
// is high. With a multimeter on each buffer output (1Y..4Y, to GND) expect
// ~5 V on the matching output only, ~0 V on the others.

struct Line {
  uint8_t pin;
  const char *name;
};

const Line LINES[] = {
  {2, "GP2  motor A STEP -> 1A, check 1Y"},
  {3, "GP3  motor A DIR  -> 2A, check 2Y"},
  {4, "GP4  motor B STEP -> 3A, check 3Y"},
  {5, "GP5  motor B DIR  -> 4A, check 4Y"},
};
const int N = sizeof(LINES) / sizeof(LINES[0]);
const unsigned long HOLD_MS = 2000;

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < N; i++) {
    pinMode(LINES[i].pin, OUTPUT);
    digitalWrite(LINES[i].pin, LOW);
  }
}

void loop() {
  for (int i = 0; i < N; i++) {
    digitalWrite(LINES[i].pin, HIGH);
    Serial.print("HIGH  ");
    Serial.println(LINES[i].name);
    delay(HOLD_MS);

    digitalWrite(LINES[i].pin, LOW);
    Serial.println("all LOW");
    delay(HOLD_MS);
  }
}
