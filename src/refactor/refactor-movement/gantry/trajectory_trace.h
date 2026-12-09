#pragma once

#include "trajectory.h"
#include <stdint.h>
#include <string.h>

// Ten binary32 values as eight hex digits each: t0, t1, then each XY coefficient.
// This keeps the reply compact and preserves the committed floats exactly.
inline void encodeTracePiece(const Piece &piece, char (&encoded)[81]) {
  static_assert(sizeof(float) == sizeof(uint32_t), "Trace requires binary32 floats");
  const float values[] = {piece.t0, piece.t1, piece.c[0].x, piece.c[0].y,
                          piece.c[1].x, piece.c[1].y, piece.c[2].x, piece.c[2].y,
                          piece.c[3].x, piece.c[3].y};
  const char digits[] = "0123456789abcdef";
  char *next = encoded;
  // Append each float's raw bits as hex
  for (float value : values) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    for (int shift = 28; shift >= 0; shift -= 4) {  // most significant nibble first
      *next++ = digits[(bits >> shift) & 0xf];
    }
  }
  *next = '\0';
}
