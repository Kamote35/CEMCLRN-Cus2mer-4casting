// Door counter template: one ESP32 reads two IR obstacle modules, decides ENTRY or EXIT,
// queues each event, and uploads it to Supabase over HTTPS with a UTC timestamp.
//
// Setup: put secrets.h in the same folder (see the template), run supabase_setup.sql once.

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <time.h>
#include <sys/time.h>
#include "secrets.h"

// This type must stay above every function, or the Arduino IDE reports "'Event' does not name a type".
struct Event {
  uint32_t millisAt;   // when it happened, in millis()
  bool isEntry;
  uint32_t gapMs;      // time between the two triggers
};

// ---------------- Settings (edit these) ----------------
const int SENSOR_A_PIN = 34;               // sensor A (outer side) OUT
const int SENSOR_B_PIN = 35;               // sensor B (inner side) OUT
const uint32_t PAIR_WINDOW_US = 1500000;   // max gap between the two triggers (1.5 s), tune on site
const unsigned long COOLDOWN_MS = 800;     // ignore triggers right after an event
const char *NTP_SERVER = "pool.ntp.org";
const unsigned long WIFI_RETRY_MS = 10000;
const unsigned long UPLOAD_RETRY_MS = 5000;
const int LED_ENTRY_PIN = 23;
const int LED_EXIT_PIN  = 22;
const unsigned long LED_ON_MS = 300;   // how long the LED stays lit
unsigned long ledOffAt = 0;

// ---------------- Direction detection ----------------
volatile uint32_t tA = 0, tB = 0;          // time of the latest trigger, microseconds
volatile bool newA = false, newB = false;

char firstSensor = 0;                      // 'A' or 'B' once one sensor has triggered
uint32_t firstTime = 0;
unsigned long lastEventMs = 0;
int entries = 0, exits = 0;

// Change FALLING to RISING in setup() if your module outputs HIGH on detection.
void IRAM_ATTR onSensorA() {
  uint32_t now = micros();
  if (now - tA < 50000) return;            // 50 ms debounce
  tA = now;
  newA = true;
}

void IRAM_ATTR onSensorB() {
  uint32_t now = micros();
  if (now - tB < 50000) return;
  tB = now;
  newB = true;
}

// ---------------- Event queue (kept in RAM; lost if the board resets) ----------------
const int QUEUE_SIZE = 100;
Event eventQueue[QUEUE_SIZE];
int qHead = 0, qCount = 0;                 // oldest event is at qHead

void queuePush(bool isEntry, uint32_t gapMs) {
  if (qCount == QUEUE_SIZE) {              // full: drop the oldest
    qHead = (qHead + 1) % QUEUE_SIZE;
    qCount--;
    Serial.println("Queue full, dropped the oldest event");
  }
  int tail = (qHead + qCount) % QUEUE_SIZE;
  eventQueue[tail] = Event{millis(), isEntry, gapMs};
  qCount++;
}

// Local time (Philippines) for the Serial Monitor only. Uploaded times stay in UTC.
void localTimeString(char *out, size_t len) {
  time_t now = time(nullptr);
  struct tm t;
  localtime_r(&now, &t);
  strftime(out, len, "%Y-%m-%d %H:%M:%S", &t);
}

void logEvent(bool isEntry, uint32_t gapUs) {
  uint32_t gapMs = gapUs / 1000;
  if (isEntry) entries++; else exits++;
  char stamp[24] = "clock not set";
  if (timeIsSet()) localTimeString(stamp, sizeof(stamp));
  Serial.printf("[%s] %s  (gap %u ms)   entries=%d  exits=%d  queued=%d\n",
                stamp, isEntry ? "ENTRY" : "EXIT", (unsigned)gapMs, entries, exits, qCount + 1);
  queuePush(isEntry, gapMs);
  lastEventMs = millis();
  digitalWrite(isEntry ? LED_ENTRY_PIN : LED_EXIT_PIN, HIGH);
  ledOffAt = millis() + LED_ON_MS;
}

void handleTrigger(char sensor, uint32_t t) {
  if (millis() - lastEventMs < COOLDOWN_MS) return;      // still in cooldown

  if (firstSensor == 0) {                                // first trigger of a crossing
    firstSensor = sensor;
    firstTime = t;
    return;
  }
  if (sensor == firstSensor) {                           // same sensor again: restart the wait
    firstTime = t;
    return;
  }
  uint32_t gap = t - firstTime;                          // the other sensor triggered
  if (gap <= PAIR_WINDOW_US) {
    logEvent(firstSensor == 'A', gap);                   // A first = entry, B first = exit
  }
  firstSensor = 0;
}

// ---------------- Time and upload ----------------
bool timeIsSet() {
  return time(nullptr) > 1700000000;       // true once NTP has set the clock
}

// UTC time string for an event that happened ageMs milliseconds ago
void isoTimeAgo(uint32_t ageMs, char *out, size_t len) {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  int64_t ms = (int64_t)tv.tv_sec * 1000 + tv.tv_usec / 1000 - (int64_t)ageMs;
  time_t secs = (time_t)(ms / 1000);
  int msPart = (int)(ms % 1000);
  struct tm t;
  gmtime_r(&secs, &t);
  snprintf(out, len, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
           t.tm_year + 1900, t.tm_mon + 1, t.tm_mday, t.tm_hour, t.tm_min, t.tm_sec, msPart);
}

bool uploadEvent(const Event &e) {
  char ts[32];
  isoTimeAgo(millis() - e.millisAt, ts, sizeof(ts));

  char body[180];
  snprintf(body, sizeof(body),
           "{\"device_id\":\"%s\",\"ts\":\"%s\",\"direction\":\"%s\",\"gap_ms\":%u}",
           DEVICE_ID, ts, e.isEntry ? "in" : "out", (unsigned)e.gapMs);

  WiFiClientSecure client;
  client.setInsecure();                    // template only: skips certificate checking (see notes)
  HTTPClient http;
  http.setTimeout(4000);
  String url = String(SUPABASE_URL) + "/rest/v1/door_events";
  if (!http.begin(client, url)) return false;
  http.addHeader("Content-Type", "application/json");
  http.addHeader("apikey", SUPABASE_ANON_KEY);
  http.addHeader("Authorization", String("Bearer ") + SUPABASE_ANON_KEY);
  http.addHeader("Prefer", "return=minimal");
  int code = http.POST((uint8_t *)body, strlen(body));
  http.end();

  Serial.printf("Upload %s -> HTTP %d\n", body, code);
  return (code == 201 || code == 409);     // 201 = stored, 409 = already stored earlier
}

void serviceNetwork() {
  static unsigned long lastWifiTry = 0;
  static unsigned long nextUpload = 0;
  static bool wasConnected = false;
  static bool timeReported = false;

  bool nowConnected = (WiFi.status() == WL_CONNECTED);
  if (nowConnected && !wasConnected) {
    Serial.print("Wi-Fi connected, IP address: ");
    Serial.println(WiFi.localIP());
  }
  if (!nowConnected && wasConnected) {
    Serial.println("Wi-Fi connection lost");
  }
  wasConnected = nowConnected;

  if (nowConnected && !timeReported && timeIsSet()) {
    timeReported = true;
    char now[32];
    isoTimeAgo(0, now, sizeof(now));
    Serial.printf("Clock synced (UTC): %s\n", now);
  }

  if (WiFi.status() != WL_CONNECTED) {
    if (millis() - lastWifiTry > WIFI_RETRY_MS) {
      lastWifiTry = millis();
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      Serial.println("Connecting to Wi-Fi...");
    }
    return;
  }

  if (qCount == 0 || !timeIsSet()) return;
  if (firstSensor != 0) return;                          // do not block in the middle of a crossing
  if (millis() < nextUpload) return;

  if (uploadEvent(eventQueue[qHead])) {
    qHead = (qHead + 1) % QUEUE_SIZE;
    qCount--;
    nextUpload = 0;
  } else {
    nextUpload = millis() + UPLOAD_RETRY_MS;
  }
}

// ---------------- Arduino entry points ----------------
void setup() {
  Serial.begin(115200);
  pinMode(SENSOR_A_PIN, INPUT);
  pinMode(SENSOR_B_PIN, INPUT);
  pinMode(LED_ENTRY_PIN, OUTPUT);
  pinMode(LED_EXIT_PIN, OUTPUT);
  attachInterrupt(digitalPinToInterrupt(SENSOR_A_PIN), onSensorA, FALLING);
  attachInterrupt(digitalPinToInterrupt(SENSOR_B_PIN), onSensorB, FALLING);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  configTime(0, 0, NTP_SERVER);            // the clock stays in UTC; the database stores UTC
  setenv("TZ", "PST-8", 1);                // display timezone UTC+8 (Philippines); POSIX writes it as -8
  tzset();
  Serial.println("Door counter started");
}

void loop() {
  bool a = newA, b = newB;
  uint32_t ta = tA, tb = tB;
  if (a) newA = false;
  if (b) newB = false;

  if (a && b) {                                          // both pending: handle the earlier one first
    if ((int32_t)(ta - tb) <= 0) { handleTrigger('A', ta); handleTrigger('B', tb); }
    else                         { handleTrigger('B', tb); handleTrigger('A', ta); }
  } else if (a) {
    handleTrigger('A', ta);
  } else if (b) {
    handleTrigger('B', tb);
  }

  // A trigger with no partner inside the window is a false count: discard it.
  if (firstSensor != 0 && (uint32_t)(micros() - firstTime) > PAIR_WINDOW_US) {
    firstSensor = 0;
  }
  if (ledOffAt && (long)(millis() - ledOffAt) >= 0) {
    digitalWrite(LED_ENTRY_PIN, LOW);
    digitalWrite(LED_EXIT_PIN, LOW);
    ledOffAt = 0;
  }
  serviceNetwork();
}