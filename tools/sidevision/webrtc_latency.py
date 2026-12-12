"""Release complete H.264 pictures without waiting for the next camera frame.

Scoped to the observer's pinned aiortc receiver. Sequence gaps still wait for
retransmission; markerless streams keep upstream timestamp-boundary behavior.
"""


def install_frame_end_receiver(receiver):
    import aiortc
    from aiortc.jitterbuffer import JitterBuffer, JitterFrame

    if aiortc.__version__ != '1.15.0':
        raise RuntimeError('Frame-end adapter requires tested aiortc 1.15.0')
    name = '_RTCRtpReceiver__jitter_buffer'
    original = getattr(receiver, name, None)
    if (type(original) is not JitterBuffer or not original._is_video
            or original._prefetch != 0 or original._origin is not None):
        raise RuntimeError('Frame-end adapter requires an unstarted video receiver')

    class FrameEndBuffer(JitterBuffer):
        marker_frames = 0
        boundary_frames = 0

        def _remove_frame(self, sequence_number):
            packets = []
            timestamp = None
            for count in range(self.capacity):
                packet = self._packets[(self._origin + count) % self.capacity]
                if packet is None:
                    break  # Never decode across a missing RTP packet.
                if timestamp is None:
                    timestamp = packet.timestamp
                elif packet.timestamp != timestamp:
                    break
                packets.append(packet)
                if packet.marker:
                    frame = JitterFrame(b''.join(p._data for p in packets), timestamp)
                    self.remove(count + 1)
                    self.marker_frames += 1
                    return frame
            # Preserve upstream startup, overflow, and markerless-stream
            # behavior. H.264 decoding still requires its original keyframe.
            frame = super()._remove_frame(sequence_number)
            if frame is not None:
                self.boundary_frames += 1
            return frame

    buffer = FrameEndBuffer(original.capacity, is_video=True)
    setattr(receiver, name, buffer)
    return buffer
