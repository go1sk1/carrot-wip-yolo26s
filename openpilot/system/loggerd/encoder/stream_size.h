#pragma once

#include <algorithm>
#include <cassert>
#include <utility>

// Fit the complete camera image within the road-stream bandwidth budget.
// Both encoders must use the same size: stretching OS04C10 to the AR/OX
// aspect ratio changes projection coordinates and fails native YOLO ingress.
inline std::pair<int, int> road_stream_size(int width, int height) {
  assert(width >= 2 && height >= 2);
  const double scale = std::min({1.0, 964.0 / width, 604.0 / height});
  // YUV420 needs even dimensions. Round only after applying a uniform scale.
  return {std::max(2, 2 * static_cast<int>(width * scale / 2 + 0.5)),
          std::max(2, 2 * static_cast<int>(height * scale / 2 + 0.5))};
}
