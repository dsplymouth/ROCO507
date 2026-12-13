/*
 * zero_servos.ino — Center & Test 4 Wall-E Servos via Adafruit_PWMServoDriver
 *
 * Channels: 0 = Left Eye (L), 1 = Right Eye (R), 2 = Left Brow (BL), 3 = Right Brow (BR)
 * External 5V-6V PSU -> PCA9685 green V+ / GND; ESP32 3V3/GND/SDA(21)/SCL(22) -> PCA9685.
 */

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

#define PCA9685_ADDR 0x40
Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(PCA9685_ADDR);

#define SERVO_MIN  130
#define SERVO_MAX  520

// Channel assignments
#define CH_EYE_L   0
#define CH_EYE_R   1
#define CH_BROW_L  2
#define CH_BROW_R  3

const char* NAMES[4] = {"L", "R", "BL", "BR"};

// Helper: set a servo to a 0-180 deg position
void setServo(int channel, int degrees) {
  degrees = constrain(degrees, 0, 180);
  int pos = SERVO_MIN + (degrees * (SERVO_MAX - SERVO_MIN)) / 180;
  pwm.setPWM(channel, 0, pos);
}

void setup() {
  Serial.begin(115200);
  Wire.begin();
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);

  // Center all 4 servos to 90 deg
  for (int ch = 0; ch < 4; ch++) {
    setServo(ch, 90);
  }
  Serial.println("All 4 servos centered to 90 deg.");
  Serial.println("Type a number (e.g. 75, 90, 105) or <CH>:<DEG> (e.g. L:75, BL:110):");
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  int colon = line.indexOf(':');
  if (colon > 0) {
    String ch = line.substring(0, colon);
    ch.trim();
    ch.toUpperCase();
    int deg = constrain(line.substring(colon + 1).toInt(), 0, 180);
    for (int i = 0; i < 4; i++) {
      if (ch == NAMES[i]) {
        setServo(i, deg);
        Serial.printf("%s (ch %d) -> %d deg\n", NAMES[i], i, deg);
        return;
      }
    }
    Serial.println("Unknown channel. Use L, R, BL, or BR.");
  } else {
    int deg = constrain(line.toInt(), 0, 180);
    for (int i = 0; i < 4; i++) {
      setServo(i, deg);
    }
    Serial.printf("All (ch 0..3) -> %d deg\n", deg);
  }
}
