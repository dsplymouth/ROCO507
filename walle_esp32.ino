/*
 * walle_esp32.ino — ESP32 + PCA9685 4-Servo Controller for Wall-E (ROCO507)
 *
 * Receives 50 Hz 4-channel angle packets over USB Serial from walle_brain.py:
 *   L:90.0,R:90.0,BL:90.0,BR:90.0\n
 *
 * PCA9685 channels (viewer perspective): 0 = eye_right (R), 1 = eye_left (L), 2 = brow_right (BR), 3 = brow_left (BL).
 */

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

// Set to true to echo parsed angles back over Serial Monitor (disable at 50 Hz for speed)
const bool DEBUG_ECHO = false;

#define PCA9685_ADDR 0x40
Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(PCA9685_ADDR);

#define SERVO_MIN 130
#define SERVO_MAX 520

// Mechanical safety bounds — update to match SERVO_CONFIG in walle_brain.py once deployed
struct Channel {
  const char* key;
  float minDeg;
  float neutralDeg;
  float maxDeg;
  float angle;
};

Channel channels[4] = {
  {"R",  90.0f, 90.0f,  100.0f, 90.0f},   // 0: eye_right  (viewer right, 90..100, neutral 90)
  {"L",  80.0f, 95.0f,  95.0f,  95.0f},   // 1: eye_left   (viewer left,  80..95,  neutral 95)
  {"BR", 90.0f, 90.0f,  100.0f, 90.0f},   // 2: brow_right (viewer right, 90..100, neutral 90)
  {"BL", 80.0f, 90.0f,  90.0f,  90.0f}    // 3: brow_left  (viewer left,  80..90,  neutral 90)
};

String rxLine;
unsigned long lastPacketMs = 0;
bool receivedAnyPacket = false;

void applyServos() {
  for (int i = 0; i < 4; i++) {
    int pos = SERVO_MIN + (int)((channels[i].angle * (SERVO_MAX - SERVO_MIN)) / 180.0f);
    pwm.setPWM(i, 0, pos);
  }
}

void resetToNeutral() {
  for (int i = 0; i < 4; i++) {
    channels[i].angle = channels[i].neutralDeg;
  }
  applyServos();
}

void parsePacket(const String& line) {
  if (line == "PING") {
    Serial.println("PONG");
    return;
  }

  int start = 0;
  while (start < (int)line.length()) {
    int comma = line.indexOf(',', start);
    String token = (comma == -1) ? line.substring(start) : line.substring(start, comma);
    int colon = token.indexOf(':');
    if (colon > 0) {
      String key = token.substring(0, colon);
      key.trim();
      float val = token.substring(colon + 1).toFloat();
      for (int i = 0; i < 4; i++) {
        if (key == channels[i].key) {
          channels[i].angle = constrain(val, channels[i].minDeg, channels[i].maxDeg);
          break;
        }
      }
    }
    if (comma == -1) break;
    start = comma + 1;
  }

  applyServos();
  lastPacketMs = millis();
  receivedAnyPacket = true;

  if (DEBUG_ECHO) {
    Serial.printf("OK R:%.1f L:%.1f BR:%.1f BL:%.1f\n",
                  channels[0].angle, channels[1].angle,
                  channels[2].angle, channels[3].angle);
  }
}

void setup() {
  Serial.begin(115200);
  rxLine.reserve(96);

  Wire.begin();
  pwm.begin();
  pwm.setOscillatorFrequency(27000000);
  pwm.setPWMFreq(50);

  resetToNeutral();
  Serial.println("WALLE_ESP32_READY (4-SERVO PCA9685)");
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      rxLine.trim();
      if (rxLine.length() > 0) {
        parsePacket(rxLine);
      }
      rxLine = "";
    } else if (c != '\r' && rxLine.length() < 90) {
      rxLine += c;
    }
  }

  // Failsafe: return to neutral if laptop disconnects for >5 seconds
  if (receivedAnyPacket && (millis() - lastPacketMs > 5000UL)) {
    resetToNeutral();
    receivedAnyPacket = false;
  }
}
