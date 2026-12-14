# distutils: language = c++
# cython: language_level = 3
"""Compact JSON for the recorder's finite, array-heavy snapshots only."""
from json.encoder import encode_basestring_ascii
from libcpp.string cimport string


cdef extern from *:
  """
  #include <charconv>
  #include <cmath>
  #include <cstring>

  // Older libstdc++ versions only implement integer to_chars. In that case
  // let the caller use the original Python encoder for the entire response.
  static int write_double(char *buf, double value) {
  #if defined(_GLIBCXX_RELEASE) && _GLIBCXX_RELEASE >= 11
    if (!std::isfinite(value)) return 0;
    // Match Python repr: shortest round-trip digits, fixed for exponents
    // -4 through 15, and a decimal point even for signed zero/integral floats.
    const double x = std::abs(value);
    const bool fixed = x == 0 || (x >= 1e-4 && x < 1e16);
    const auto format = fixed ? std::chars_format::fixed : std::chars_format::scientific;
    auto result = std::to_chars(buf, buf + 30, value, format);
    if (result.ec != std::errc()) return 0;
    if (fixed && !std::memchr(buf, '.', result.ptr - buf)) {
      *result.ptr++ = '.';
      *result.ptr++ = '0';
    }
    return result.ptr - buf;
  #else
    return 0;
  #endif
  }
  """
  int write_double(char *, double) noexcept


cdef bint emit(string& out, object value, int depth) except -1:
  cdef char buf[32]
  cdef int length
  cdef bint first = True
  cdef object key, item
  if depth > 24:
    return False
  if type(value) is float:
    length = write_double(buf, <double>value)
    if length == 0:
      return False
    out.append(buf, length)
  elif type(value) is dict:
    out.push_back(b'{')
    for key, item in (<dict>value).items():
      if type(key) is not str:
        return False
      if not first:
        out.push_back(b',')
      first = False
      out.append(<bytes>encode_basestring_ascii(key).encode('ascii'))
      out.push_back(b':')
      if not emit(out, item, depth + 1):
        return False
    out.push_back(b'}')
  elif type(value) is list:
    out.push_back(b'[')
    for item in <list>value:
      if not first:
        out.push_back(b',')
      first = False
      if not emit(out, item, depth + 1):
        return False
    out.push_back(b']')
  elif type(value) is str:
    out.append(<bytes>encode_basestring_ascii(value).encode('ascii'))
  elif type(value) is int:
    out.append(<bytes>str(value).encode('ascii'))
  elif value is True:
    out.append(b'true')
  elif value is False:
    out.append(b'false')
  elif value is None:
    out.append(b'null')
  else:
    return False
  return True


def encode_finite(value):
  """Return None to defer unsupported or non-finite data to the strict path."""
  cdef string out
  out.reserve(65536)
  if emit(out, value, 0):
    return out.decode('ascii')
  return None
