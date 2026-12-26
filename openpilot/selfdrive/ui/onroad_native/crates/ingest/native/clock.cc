#include "shim.h"

#include <ctime>

IngestNow ingest_now() {
  timespec monotonic = {};
  clock_gettime(CLOCK_MONOTONIC, &monotonic);
  // 주행 중에 시간대가 정해질 수 있어 매번 다시 읽는다.
  tzset();
  const time_t wall = time(nullptr);
  tm local = {};
  localtime_r(&wall, &local);
  return {
    .monotonic_s = static_cast<double>(monotonic.tv_sec) + static_cast<double>(monotonic.tv_nsec) / 1e9,
    .hour = static_cast<uint8_t>(local.tm_hour),
    .minute = static_cast<uint8_t>(local.tm_min),
    .month = static_cast<uint8_t>(local.tm_mon + 1),
    .day = static_cast<uint8_t>(local.tm_mday),
    .weekday = static_cast<uint8_t>(local.tm_wday),
  };
}

uint64_t ingest_boottime_ns() {
  timespec ts = {};
#ifdef CLOCK_BOOTTIME
  constexpr auto clock = CLOCK_BOOTTIME;
#else
  constexpr auto clock = CLOCK_MONOTONIC;
#endif
  if (clock_gettime(clock, &ts) != 0) return 0;
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}
