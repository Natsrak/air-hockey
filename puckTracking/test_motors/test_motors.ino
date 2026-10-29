const int PUL1 = 9, PUL2 = 7, DIR1 = 8, DIR2 = 6;
const long STEPS_PER_REV = 1600;

void move(long steps, bool dir, float revPerSec) {
  digitalWrite(DIR1, dir);
  digitalWrite(DIR2, dir);
  delayMicroseconds(10); // let DIR settle before stepping
  // 1,000,000 us/s / (rev/s * steps/rev) = full_period us/step, 500k to get half the period of a step
  unsigned long halfStepPeriod = 500000.0 / (revPerSec * STEPS_PER_REV);
  for (long i = 0; i < steps; i++) {
    digitalWrite(PUL1, HIGH); digitalWrite(PUL2, HIGH); delayMicroseconds(halfStepPeriod);
    digitalWrite(PUL1, LOW);  digitalWrite(PUL2, LOW);  delayMicroseconds(halfStepPeriod);
  }
}

void setup() {
  pinMode(PUL1, OUTPUT);
  pinMode(PUL2, OUTPUT);
  pinMode(DIR1, OUTPUT);
  pinMode(DIR2, OUTPUT);
}

void loop() {
  move(STEPS_PER_REV, HIGH, 1.0);
  delay(500);
  move(STEPS_PER_REV, LOW, 1.0);
  delay(500);
}