// Text demo using the SAME interrupt-protected motion/homing engine as gantry.
// Build via upload.py or puckIntercept/deploy.py; prepare_demo.py supplies the
// canonical sources. This intentionally replaces the unprotected PIO demo.
// No FreeRTOS: core 1 owns step generation and raw limit GPIO interrupts.
#define COREXY_TEXT_DEMO
const float LIMIT_X = 400;  // relative to the display origin, AND table bounds
const float LIMIT_Y = 400;
#include "gantry_firmware.h"
