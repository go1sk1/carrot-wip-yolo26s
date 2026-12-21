#include <stddef.h>
#include <stdint.h>

static inline double block(const uint8_t *src, size_t stride, int w, int h, int x, int y, const uint8_t *lut) {
  if (x < 0 || x >= w || y < 0 || y >= h) return 0.;
  const uint8_t *p = src + (2U * (size_t)y) * stride + 2U * (size_t)x;
  return lut[p[0] + p[1] + p[stride] + p[stride + 1]];
}

// Match SideStrips' NumPy corner order, double precision and final rounding.
// Read only the 2x2 blocks touched by the calibration grid.
#ifdef _WIN32
__declspec(dllexport)
#endif
void sample_strips(const uint8_t *src, size_t stride, int w, int h, const double *grid,
                   const uint8_t *lut, uint8_t *out, size_t count) {
  for (size_t i = 0; i < count; i++) {
    const double u = grid[2*i], v = grid[2*i + 1];
    if (!(u > -1. && u < w && v > -1. && v < h)) {
      out[i] = 0;
      continue;
    }
    const int x = u < 0. ? -1 : (int)u, y = v < 0. ? -1 : (int)v;
    const double fx = u - x, fy = v - y;
    double value = .5;
    // Almost all samples read a single 4x4 patch. Check it once, retaining
    // the original corner order and independent black padding on the edge.
    if (x >= 0 && x + 1 < w && y >= 0 && y + 1 < h) {
      const uint8_t *a = src + 2U * (size_t)y * stride + 2U * (size_t)x;
      const uint8_t *b = a + stride, *c = b + stride, *d = c + stride;
      value += lut[a[0] + a[1] + b[0] + b[1]] * ((1. - fx) * (1. - fy));
      value += lut[a[2] + a[3] + b[2] + b[3]] * (fx * (1. - fy));
      value += lut[c[0] + c[1] + d[0] + d[1]] * ((1. - fx) * fy);
      value += lut[c[2] + c[3] + d[2] + d[3]] * (fx * fy);
      out[i] = (uint8_t)value;
      continue;
    }
    value += block(src, stride, w, h, x,     y,     lut) * ((1. - fx) * (1. - fy));
    value += block(src, stride, w, h, x + 1, y,     lut) * (fx * (1. - fy));
    value += block(src, stride, w, h, x,     y + 1, lut) * ((1. - fx) * fy);
    value += block(src, stride, w, h, x + 1, y + 1, lut) * (fx * fy);
    out[i] = (uint8_t)value;
  }
}

// All byte offsets are supplied by a private, read-only QCOM sampling map.
// Validate the full plane before the first source read, including prefetches.
#ifdef _WIN32
__declspec(dllexport)
#endif
int gather_warp(const uint8_t *src, size_t size, const uint32_t *indices, uint8_t *out, size_t count) {
  if (!size || !count || (count % 8) != 0) return -1;
  uint32_t limit = 0;
  for (size_t i = 0; i < count; ++i) {
    if (indices[i] > limit) limit = indices[i];
  }
  if (limit >= size) return -1;
  for (size_t i = 0; i < count; i += 8) {
#if defined(__GNUC__)
    if (count - i > 96) __builtin_prefetch(src + indices[i + 96], 0, 0);
#endif
    for (size_t j = 0; j < 8; ++j) out[i + j] = src[indices[i + j]];
  }
  return 0;
}
