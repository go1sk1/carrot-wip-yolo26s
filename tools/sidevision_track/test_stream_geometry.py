"""Production stream sizing -> H.264 pixels -> calibrated native ingress."""
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess

import av
import numpy as np
import pytest

from openpilot.selfdrive.modeld.sidevision_track.geometry import CAMERAS, Geometry
from test_track import BASE, CONFIG, HASHES, add_sources, jetson, source_path
from test_track import setup as setup


@pytest.fixture(scope='module')
def stream_size(tmp_path_factory):
  root = Path(__file__).resolve().parents[2]
  folder = tmp_path_factory.mktemp('stream-size')
  source = folder / 'size.cc'
  source.write_text('''#include <iostream>
#include "system/loggerd/encoder/stream_size.h"
int main() {
  int w, h;
  while (std::cin >> w >> h) {
    const auto [ow, oh] = road_stream_size(w, h);
    std::cout << ow << " " << oh << std::endl;
  }
}
''')
  compiler = shutil.which('c++')
  assert compiler, 'A C++ compiler is required to test the production encoder sizing'
  program = folder / 'size'
  subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(root / 'openpilot'),
                  str(source), '-o', str(program)], check=True, capture_output=True, text=True)

  def calculate(width, height):
    result = subprocess.run([str(program)], input=f'{width} {height}\n', check=True, capture_output=True, text=True)
    return tuple(map(int, result.stdout.split()))
  return calculate


@pytest.mark.parametrize('source,expected', [
  ((1928, 1208), (964, 604)), ((1344, 760), (964, 546)), ((2688, 1520), (964, 546)),
  ((960, 602), (960, 602)), ((640, 480), (640, 480)), ((760, 1344), (342, 604)),
])
def test_full_frame_size_preserves_aspect_and_bandwidth(stream_size, source, expected):
  width, height = stream_size(*source)
  assert (width, height) == expected
  assert width % 2 == height % 2 == 0
  assert width <= min(964, source[0]) and height <= min(604, source[1])
  assert abs(width / height - source[0] / source[1]) < .005


def packet(width, height, fid, detections=()):
  record = {'width': width, 'height': height, 'session': 'stream-geometry', 'source_frame_id': fid,
            'source_timestamp_eof_ns': BASE + fid * 50_000_000, 'detections': list(detections)}
  return jetson.pack_packet(record, np.zeros((2, height, width), dtype=np.bool_), HASHES, False)


def test_js19_stretched_os04c10_rejection_and_corrected_stream(setup, stream_size):
  ingress, _, _ = setup
  add_sources(ingress.cache, 1, BASE + 50_000_000, sensor='os04c10')
  with pytest.raises(ValueError, match='cropped_or_invalid_image'):
    ingress.accept(packet(964, 604, 1), CONFIG['token'], BASE + 200_000_000)
  assert not (ingress.runtime / 'observation.json').exists()
  corrected = packet(*stream_size(1344, 760), 1)
  result = ingress.accept(corrected, CONFIG['token'], BASE + 200_000_000)
  assert (result['width'], result['height']) == (964, 546)
  assert ingress.last_delivery['accepted']
  # The producer is repaired; incompatible and expired inputs still fail closed.
  add_sources(ingress.cache, 2, BASE + 100_000_000, sensor='os04c10')
  with pytest.raises(ValueError, match='stale_or_future_source'):
    ingress.accept(packet(964, 546, 2), CONFIG['token'], BASE + 300_000_001)
  assert not (ingress.runtime / 'observation.json').exists()


@pytest.mark.parametrize('sensor', CAMERAS)
def test_encoded_full_frame_pixels_keep_projection_and_reach_ingress(setup, stream_size, sensor):
  ingress, _, _ = setup
  sw, sh, _ = CAMERAS[sensor]
  width, height = stream_size(sw, sh)
  calibration = {'sensor': sensor, 'rpy': [0., 0., 0.], 'height': 1.2}
  original, resized = Geometry(calibration, sw, sh), Geometry(calibration, width, height)
  u, v = original.project(10., .7, 0.)
  rgb = np.full((sh, sw, 3), 30, dtype=np.uint8)
  rgb[int(v)-80:int(v), int(u)-40:int(u)+40] = [20, 240, 20]
  # Border patches prove that resizing retains the entire field of view.
  rgb[:24, :24] = rgb[-24:, -24:] = [240, 20, 20]
  rgb[:24, -24:] = rgb[-24:, :24] = [20, 20, 240]
  frame = av.VideoFrame.from_ndarray(rgb, format='rgb24').reformat(width, height, format='yuv420p')
  frame.pts = 0
  encoder = av.CodecContext.create('libx264', 'w')
  encoder.width, encoder.height, encoder.pix_fmt, encoder.time_base = width, height, 'yuv420p', Fraction(1, 20)
  encoder.options = {'preset': 'ultrafast', 'tune': 'zerolatency', 'profile': 'baseline', 'crf': '18'}
  encoded = encoder.encode(frame) + encoder.encode(None)
  decoder = av.CodecContext.create('h264', 'r')
  frames = [f for p in encoded for f in decoder.decode(av.Packet(bytes(p)))] + decoder.decode(None)
  assert len(frames) == 1
  decoded = frames[0].to_ndarray(format='rgb24')
  assert (frames[0].width, frames[0].height) == (width, height)
  for y, x, color in ((3, 3, 0), (-4, -4, 0), (3, -4, 2), (-4, 3, 2)):
    assert decoded[y, x, color] > 180
  green = (decoded[:, :, 1] > 180) & (decoded[:, :, 0] < 80) & (decoded[:, :, 2] < 80)
  rows, columns = np.nonzero(green)
  box = [int(columns.min()), int(rows.min()), int(columns.max()) + 1, int(rows.max()) + 1]
  foot = ((box[0] + box[2]) / 2, box[3])
  assert foot == pytest.approx(resized.project(10., .7, 0.), abs=2)
  assert resized.ground(*foot, source_path()) == pytest.approx((10., .7), abs=.2)
  detections = [{'track_id': 1, 'class_id': 2, 'confidence': .9, 'box': box}]
  for fid in range(1, 21):
    stamp = BASE + fid * 50_000_000
    add_sources(ingress.cache, fid, stamp, sensor=sensor)
    result = ingress.accept(packet(width, height, fid, detections), CONFIG['token'], stamp + 150_000_000)
    assert result['detections'] == detections
    assert ingress.last_delivery['accepted'] and ingress.reason == 'receiving'
