#pragma once

#include <cstddef>
#include <cstdint>

// Carrot Vision only. Make the decision before submitting a picture to the
// codec so we never discard an encoded reference frame from the H.264 chain.
class RoadStreamPacer {
public:
  bool accept(uint32_t frame, uint64_t eof, uint64_t now, size_t pending, bool free_input) {
    if (!free_input || eof == 0 || now < eof || now - eof > 100'000'000ULL) return false;
    // Two outstanding pictures already span two camera periods. Leave one
    // slot between submissions until VIDC catches up, but keep feeding it.
    if (started && pending >= 2 && frame - last_frame < 2U) return false;
    started = true;
    last_frame = frame;
    return true;
  }

private:
  bool started = false;
  uint32_t last_frame = 0;
};
