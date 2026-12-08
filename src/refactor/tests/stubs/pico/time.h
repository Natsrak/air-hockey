#pragma once
#include <stdint.h>
extern uint64_t fakeTime;
inline uint64_t time_us_64(){return fakeTime++;}
