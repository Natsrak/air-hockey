#pragma once
#include "gpio.h"
inline uint32_t save_and_disable_interrupts(){bool old=fakeInterrupts;fakeInterrupts=false;return old;}
inline void restore_interrupts(uint32_t old){fakeInterrupts=old;fakeDispatch();}
