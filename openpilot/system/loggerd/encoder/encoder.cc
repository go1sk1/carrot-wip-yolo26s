#include "system/loggerd/encoder/encoder.h"
#include "system/loggerd/encoder/stream_size.h"

#include <cstring>
#include <tuple>

VideoEncoder::VideoEncoder(const EncoderInfo &encoder_info, int in_width, int in_height)
    : encoder_info(encoder_info), in_width(in_width), in_height(in_height) {

  const EncoderSettings encoder_settings = encoder_info.get_settings(in_width);
  out_width = encoder_settings.frame_width > 0
                ? encoder_settings.frame_width
                : (encoder_info.frame_width > 0 ? encoder_info.frame_width : in_width);
  out_height = encoder_settings.frame_height > 0
                 ? encoder_settings.frame_height
                 : (encoder_info.frame_height > 0 ? encoder_info.frame_height : in_height);

  if (strcmp(encoder_info.publish_name, "livestreamRoadEncodeData") == 0) {
    std::tie(out_width, out_height) = road_stream_size(in_width, in_height);
  }

  pm.reset(new PubMaster(std::vector{encoder_info.publish_name}));
}

void VideoEncoder::publisher_publish(int segment_num, uint32_t idx, VisionIpcBufExtra &extra,
                                     unsigned int flags, kj::ArrayPtr<capnp::byte> header, kj::ArrayPtr<capnp::byte> dat) {
  const bool road_stream = strcmp(encoder_info.publish_name, "livestreamRoadEncodeData") == 0;
  // Keep the owned H.264 data, header and event metadata together, including
  // keyframes larger than the default first segment. Allow for word padding.
  const unsigned int words = road_stream ? 64 + (dat.size() + header.size()) / sizeof(capnp::word)
                                         : capnp::SUGGESTED_FIRST_SEGMENT_WORDS;
  MessageBuilder msg(words);
  auto event = msg.initEvent(true);
  auto edat = (event.*(encoder_info.init_encode_data_func))();
  auto edata = edat.initIdx();
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
  edat.setUnixTimestampNanos((uint64_t)ts.tv_sec*1000000000 + ts.tv_nsec);
  edata.setFrameId(extra.frame_id);
  edata.setTimestampSof(extra.timestamp_sof);
  edata.setTimestampEof(extra.timestamp_eof);
  edata.setType(encoder_info.get_settings(in_width).encode_type);
  edata.setEncodeId(cnt++);
  edata.setSegmentNum(segment_num);
  edata.setSegmentId(idx);
  edata.setFlags(flags);
  edata.setLen(dat.size());
  if (road_stream) {
    // Give the standby road stream an owned byte list. In particular, do not
    // expose an external V4L2 segment through a double-far Data pointer to
    // the Python reader. Other encoders retain their zero-copy path.
    edat.setData(dat);
  } else {
    edat.adoptData(msg.getOrphanage().referenceExternalData(dat));
  }
  edat.setWidth(out_width);
  edat.setHeight(out_height);
  if (flags & V4L2_BUF_FLAG_KEYFRAME) edat.setHeader(header);

  uint32_t bytes_size = capnp::computeSerializedSizeInWords(msg) * sizeof(capnp::word);
  if (msg_cache.size() < bytes_size) {
    msg_cache.resize(bytes_size);
  }
  kj::ArrayOutputStream output_stream(kj::ArrayPtr<capnp::byte>(msg_cache.data(), bytes_size));
  capnp::writeMessage(output_stream, msg);
  pm->send(encoder_info.publish_name, msg_cache.data(), bytes_size);
}
