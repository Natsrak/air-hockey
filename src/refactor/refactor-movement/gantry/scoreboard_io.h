#pragma once
#define ARDUINOJSON_USE_DOUBLE 0
#include <ArduinoJson.h>

void scoreboardSetup();
void scoreboardPoll();
void scoreboardSnapshot(JsonObject out);
void scoreboardAppendEvent(JsonObject out);
bool scoreboardRestore(unsigned robot, unsigned opponent);
bool scoreboardReset();
