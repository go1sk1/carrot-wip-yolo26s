"""NetworkManager's human-readable frequency must keep the AP on the uplink channel."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.mark.parametrize('scan, expected', [
  ('*:2412 MHz', ('bg', 1)),
  ('*:2462 MHz', ('bg', 11)),
  ('*:2472 MHz', ('bg', 13)),
  ('*:2412', ('bg', 1)),
  ('*:5745 MHz', ('a', 149)),
  ('*:5200 MHz', ('a', 40)),
  (' :5180 MHz\n*:2437 MHz', ('bg', 6)),
  (' *: 2412 MHz  ', ('bg', 1)),
  (' :2412 MHz', ('a', 36)),
  ('*:unknown', ('a', 36)),
  ('*:5955 MHz', ('a', 36)),
])
def test_active_uplink_frequency_without_rescanning(monkeypatch, scan, expected):
  if sys.platform == 'win32':
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace())
  import wifi_direct
  query = Mock(return_value=scan)
  monkeypatch.setattr(wifi_direct, 'nm', query)
  assert wifi_direct.channel() == expected
  query.assert_called_once_with('-t', '-f', 'IN-USE,FREQ', 'device', 'wifi', 'list',
                                'ifname', 'wlan0', '--rescan', 'no')
