"""Viewer leases and phone URL validation use no vehicle runtime."""
import unittest
from openpilot.common.sidevision_viewer import SCHEMA, ViewerRegistry
from openpilot.selfdrive.ui.jetson_viewer import parse_status, ViewerPoller
import threading

def announcement(addresses=None, port=8787):
    return {'schema': SCHEMA, 'port': port, 'wifi_ipv4': ['10.145.202.115'] if addresses is None else addresses}

class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.registry = ViewerRegistry(lambda: self.now)

    def test_no_persisted_address_on_boot(self):
        self.assertEqual(parse_status(self.registry.snapshot()), ('waiting', ()))

    def test_current_wifi_url_and_configured_port(self):
        self.registry.receive(announcement(port=8888))
        self.assertEqual(parse_status(self.registry.snapshot()), ('ready', ('http://10.145.202.115:8888/',)))

    def test_expiry_and_clock_rollback_hide_qr(self):
        for now in [9., 22., 100.]:
            self.now = 10.; self.registry.receive(announcement()); self.now = now
            self.assertEqual(parse_status(self.registry.snapshot()), ('expired', ()))

    def test_disconnect_and_reconnect_replace_old_ip(self):
        self.registry.receive(announcement())
        self.registry.receive(announcement([]))
        self.assertEqual(parse_status(self.registry.snapshot()), ('wifi_disconnected', ()))
        self.registry.receive(announcement(['172.20.10.2']))
        self.assertEqual(parse_status(self.registry.snapshot()), ('ready', ('http://172.20.10.2:8787/',)))

    def test_invalid_announcements_rejected_without_extending_lease(self):
        self.registry.receive(announcement())
        bad = [None, [], {}, announcement(['https://evil.test/']), announcement(['127.0.0.1']),
               announcement(['192.168.60.213']), announcement(['8.8.8.8']), announcement(['10.1.2.3'] * 5),
               announcement(port=True), announcement(port=80), {**announcement(), 'control': 'on'}]
        for value in bad:
            self.now = 15.
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)): self.registry.receive(value)
        self.now = 22.
        self.assertEqual(self.registry.snapshot()['state'], 'expired')

    def test_ui_rejects_malformed_or_expired_server_data(self):
        self.registry.receive(announcement()); original = self.registry.snapshot()
        for change in [{'schema': 'other'}, {'state': 'other'}, {'age_seconds': float('nan')},
                       {'age_seconds': 12.}, {'age_seconds': -1.}, {'wifi_ipv4': []},
                       {'wifi_ipv4': ['javascript:alert(1)']}, {'state': 'waiting'}]:
            with self.subTest(change=change), self.assertRaises(ValueError): parse_status({**original, **change})

class PollerTests(unittest.TestCase):
    def test_offline_fetch_clears_previous_qr_and_stop_is_nonblocking(self):
        now = [10.]
        fetched = threading.Event()
        def fetch():
            fetched.set()
            return 'ready', ('http://10.145.202.115:8787/',)
        poller = ViewerPoller(fetch, lambda: now[0]); poller.start()
        self.assertTrue(fetched.wait(1))
        poller._thread.join(.02)
        self.assertEqual(poller.snapshot()[0], 'ready')
        now[0] = 14.
        self.assertEqual(poller.snapshot(), ('expired', ()))
        poller.stop(); self.assertEqual(poller.snapshot(), ('closed', ()))
        poller._thread.join(1); self.assertFalse(poller._thread.is_alive())

    def test_fetch_error_is_display_state_and_no_thread_crash(self):
        def fetch(): raise OSError('unavailable')
        poller = ViewerPoller(fetch); poller.start(); poller._thread.join(.02)
        self.assertEqual(poller.snapshot(), ('unavailable', ()))
        poller.stop(); poller._thread.join(1)

