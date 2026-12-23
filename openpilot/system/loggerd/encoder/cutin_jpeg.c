// Encode the detector's existing, tightly packed NV12 preview. All supported
// dimensions are complete 4:2:0 MCU blocks. No access to a VisionIPC buffer.
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <jpeglib.h>

struct preview_error {
  struct jpeg_error_mgr mgr;
  jmp_buf escape;
};

static void encode_failed(j_common_ptr info) {
  struct preview_error *error = (struct preview_error *)info->err;
  longjmp(error->escape, 1);
}

struct preview_output {
  struct jpeg_destination_mgr mgr;
  uint8_t *data;
  size_t capacity;
};

static void begin_output(j_compress_ptr cinfo) {
  struct preview_output *out = (struct preview_output *)cinfo->dest;
  out->mgr.next_output_byte = out->data;
  out->mgr.free_in_buffer = out->capacity;
}

static boolean overflow(j_compress_ptr cinfo) {
  struct preview_error *error = (struct preview_error *)cinfo->err;
  longjmp(error->escape, 2);
  return FALSE;
}

static void end_output(j_compress_ptr cinfo) {}

// Return zero on a libjpeg error or unsupported input, -1 for a size retry.
int cutin_jpeg(const uint8_t *in, size_t length, int width, int height, int quality,
               uint8_t *dest, size_t capacity) {
  const int center = width == 352 && height == 240;
  if (!in || !dest || !(center || (width == 384 && height == 240) || (width == 640 && height == 400)) ||
      length != (size_t)width * height * 3 / 2 || capacity != (size_t)(center ? 12 : 20) * 1024 + 1 ||
      quality < 1 || quality > 100) return 0;
  struct jpeg_compress_struct jpg = {0};
  struct preview_error error;
  struct preview_output out = {
    .mgr = {.init_destination = begin_output, .empty_output_buffer = overflow, .term_destination = end_output},
    .data = dest, .capacity = capacity,
  };
  jpg.err = jpeg_std_error(&error.mgr);
  error.mgr.error_exit = encode_failed;
  switch (setjmp(error.escape)) {
    case 0: break;
    case 2: jpeg_destroy_compress(&jpg); return -1;
    default: jpeg_destroy_compress(&jpg); return 0;
  }
  jpeg_create_compress(&jpg);
  jpg.dest = &out.mgr;
  jpg.image_width = width;
  jpg.image_height = height;
  jpg.input_components = 3;
  jpg.in_color_space = JCS_YCbCr;
  jpeg_set_defaults(&jpg);
  jpeg_set_quality(&jpg, quality, TRUE);
  jpg.raw_data_in = TRUE;
  jpeg_start_compress(&jpg, TRUE);

  JSAMPROW y[16], u[8], v[8];
  JSAMPARRAY planes[] = {y, u, v};
  uint8_t cb[8][320], cr[8][320];
  for (int row = 0; row < height; row += 16) {
    for (int i = 0; i < 16; ++i) y[i] = (JSAMPROW)(in + (row + i) * width);
    for (int i = 0; i < 8; ++i) {
      const uint8_t *uv = in + (height + row / 2 + i) * width;
      for (int x = 0; x < width / 2; ++x) {
        cb[i][x] = uv[2*x];
        cr[i][x] = uv[2*x+1];
      }
      u[i] = cb[i];
      v[i] = cr[i];
    }
    if (jpeg_write_raw_data(&jpg, planes, 16) != 16) encode_failed((j_common_ptr)&jpg);
  }
  jpeg_finish_compress(&jpg);
  int used = (int)(capacity - out.mgr.free_in_buffer);
  jpeg_destroy_compress(&jpg);
  return used;
}
