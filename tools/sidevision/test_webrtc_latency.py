"""Real RTP reorder/loss and H.264 tests for the pinned receiver adapter."""
import asyncio
from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np
from aiortc import MediaStreamTrack, RTCConfiguration, RTCPeerConnection, RTCRtpSender
from aiortc.jitterbuffer import JitterBuffer
from aiortc.rtp import RtpPacket

from .live_protocol import rtp_timestamp
from .webrtc_latency import install_frame_end_receiver


def buffer():
    receiver = SimpleNamespace(_RTCRtpReceiver__jitter_buffer=JitterBuffer(128, is_video=True))
    return install_frame_end_receiver(receiver)


def packet(seq, ts=100, marker=0):
    value = RtpPacket(sequence_number=seq, timestamp=ts, marker=marker)
    value._data = bytes([seq % 256])
    return value


class FrameEndTests(unittest.TestCase):
    def test_complete_picture_does_not_wait_for_the_next_camera_frame(self):
        q = buffer()
        self.assertIsNone(q.add(packet(1))[1])
        frame = q.add(packet(2, marker=1))[1]
        self.assertEqual((frame.timestamp, frame.data), (100, b'\x01\x02'))
        # Upstream holds this very same complete picture for another 50ms at 20Hz.
        old = JitterBuffer(128, is_video=True)
        old.add(packet(1))
        self.assertIsNone(old.add(packet(2, marker=1))[1])

    def test_gap_waits_for_retransmission_even_when_marker_arrives_first(self):
        q = buffer()
        q.add(packet(65534))
        self.assertIsNone(q.add(packet(0, marker=1))[1])
        frame = q.add(packet(65535))[1]
        self.assertEqual(frame.data, b'\xfe\xff\x00')
        self.assertIsNone(q.add(packet(65535))[1])  # late duplicate
        self.assertEqual(q.add(packet(1, 200, 1))[1].timestamp, 200)

    def test_missing_start_of_next_picture_cannot_be_skipped(self):
        q = buffer()
        q.add(packet(10, marker=1))
        self.assertIsNone(q.add(packet(12, 200, 1))[1])
        self.assertEqual(q.add(packet(11, 200))[1].data, b'\x0b\x0c')

    def test_markerless_fallback_and_timestamp_wrap_preserve_identity(self):
        q = buffer()
        q.add(packet(1, 0xfffffff0))
        frame = q.add(packet(2, 20))[1]
        self.assertEqual(frame.timestamp, 0xfffffff0)
        self.assertEqual(q.add(packet(3, 20, 1))[1].timestamp, 20)
        self.assertEqual(q.boundary_frames, 1)

    def test_loss_overflow_requests_keyframe_and_remains_bounded(self):
        q = buffer()
        q.add(packet(1))
        pli, _ = q.add(packet(200, 200, 1))
        self.assertTrue(pli)
        self.assertEqual(len(q._packets), 128)
        self.assertIsNone(q.add(packet(2))[1])

    def test_adapter_cannot_replace_an_active_or_audio_buffer(self):
        for q in (JitterBuffer(16), JitterBuffer(128, is_video=True)):
            q.add(packet(1))
            with self.assertRaises(RuntimeError):
                install_frame_end_receiver(SimpleNamespace(_RTCRtpReceiver__jitter_buffer=q))


class RealVideoTests(unittest.IsolatedAsyncioTestCase):
    @patch('aioice.ice.get_host_addresses', lambda **_: ['127.0.0.1'])
    async def test_real_h264_frame_decodes_without_another_frame_being_sent(self):
        class Camera(MediaStreamTrack):
            kind = 'video'

            def __init__(self):
                super().__init__()
                self.packets = asyncio.Queue()

            async def recv(self):
                return await self.packets.get()

        left, right = [RTCPeerConnection(RTCConfiguration(iceServers=[])) for _ in range(2)]
        camera = Camera()
        left.addTrack(camera)
        transceiver = right.addTransceiver('video', direction='recvonly')
        transceiver.setCodecPreferences([c for c in RTCRtpSender.getCapabilities('video').codecs if c.mimeType == 'video/H264'])
        q = install_frame_end_receiver(transceiver.receiver)
        try:
            await right.setLocalDescription(await right.createOffer())
            await left.setRemoteDescription(right.localDescription)
            await left.setLocalDescription(await left.createAnswer())
            await right.setRemoteDescription(left.localDescription)
            for _ in range(200):
                if left.connectionState == 'connected':
                    break
                await asyncio.sleep(.01)
            self.assertEqual(left.connectionState, 'connected')
            codec = av.CodecContext.create('libx264', 'w')
            codec.width, codec.height, codec.pix_fmt = 160, 96, 'yuv420p'
            codec.time_base = Fraction(1, 20)
            codec.options = {'preset': 'ultrafast', 'tune': 'zerolatency', 'crf': '0'}
            timestamps = []
            for i in range(4):
                pixels = np.full((96, 160, 3), 40 + i * 30, np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format='bgr24')
                frame.pts, frame.time_base = 1000 + i, Fraction(1, 20)
                for encoded in codec.encode(frame):
                    await camera.packets.put(encoded)
                # Do not send the next picture until this one is decoded.
                # A timestamp-boundary-only receiver times out here.
                decoded = await asyncio.wait_for(transceiver.receiver.track.recv(), 1)
                self.assertLess(abs(float(decoded.to_ndarray(format='bgr24').mean()) - (40 + i * 30)), 5)
                timestamps.append(rtp_timestamp(transceiver.receiver, decoded))
            self.assertEqual([(b-a) % 2**32 for a,b in zip(timestamps,timestamps[1:])], [4500]*3)
            self.assertEqual(q.marker_frames, 4)
            self.assertEqual(list(q.completed), timestamps)
        finally:
            await left.close()
            await right.close()


if __name__ == '__main__':
    unittest.main()
