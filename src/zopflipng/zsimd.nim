## Small SIMD kernel layer used by the filter and deflate hot loops.
##
## The kernels are written as inline C helpers so the package has no extra
## simulator dependency and can use NEON on ARM / SSE2 on x86_64. Every kernel
## has a scalar fallback for other targets.

{.emit: """
#include <stdint.h>
#include <string.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if !defined(ZF_DISABLE_SIMD)
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define ZF_NEON 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define ZF_SSE2 1
#endif
#endif

static inline unsigned zf_ctz32(uint32_t v) {
#if defined(_MSC_VER)
  unsigned long idx;
  _BitScanForward(&idx, v);
  return (unsigned)idx;
#else
  return (unsigned)__builtin_ctz(v);
#endif
}

static inline unsigned zf_ctz64(uint64_t v) {
#if defined(_MSC_VER)
#if defined(_M_X64)
  unsigned long idx;
  _BitScanForward64(&idx, v);
  return (unsigned)idx;
#else
  uint32_t lo = (uint32_t)v;
  unsigned long idx;
  if (lo != 0) {
    _BitScanForward(&idx, lo);
    return (unsigned)idx;
  }
  _BitScanForward(&idx, (uint32_t)(v >> 32));
  return 32u + (unsigned)idx;
#endif
#else
  return (unsigned)__builtin_ctzll(v);
#endif
}

#ifdef ZF_NEON
static inline uint32_t zf_hsum_u32(uint32x4_t v) {
#if defined(__aarch64__)
  return vaddvq_u32(v);
#else
  uint32x2_t s = vpadd_u32(vget_low_u32(v), vget_high_u32(v));
  return vget_lane_u32(s, 0) + vget_lane_u32(s, 1);
#endif
}
#endif

#ifdef ZF_SSE2
static inline uint64_t zf_sse_low64(__m128i v) {
#if defined(__x86_64__) || defined(_M_X64)
  return (uint64_t)_mm_cvtsi128_si64(v);
#else
  return (uint64_t)(uint32_t)_mm_cvtsi128_si32(v) |
         ((uint64_t)(uint32_t)_mm_cvtsi128_si32(_mm_srli_si128(v, 4)) << 32);
#endif
}

static inline uint64_t zf_sse_high64(__m128i v) {
  return zf_sse_low64(_mm_srli_si128(v, 8));
}

static inline int32_t zf_hsum_epi32(__m128i v) {
  v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
  v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
  return _mm_cvtsi128_si32(v);
}
#endif

static inline uint8_t zf_paeth_scalar(int a, int b, int c) {
  int pa = b - c; if (pa < 0) pa = -pa;
  int pb = a - c; if (pb < 0) pb = -pb;
  int pc = a + b - c - c; if (pc < 0) pc = -pc;
  if (pc < pa && pc < pb) return (uint8_t)c;
  if (pb < pa) return (uint8_t)b;
  return (uint8_t)a;
}

static int zf_match_len(const uint8_t* a, const uint8_t* b, int max_len) {
  int i = 0;
  if (max_len <= 0) return 0;
#if defined(ZF_NEON) && (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
  while (i + 16 <= max_len) {
    uint64_t x0, y0, x1, y1;
    memcpy(&x0, a + i, 8);
    memcpy(&y0, b + i, 8);
    uint64_t d0 = x0 ^ y0;
    if (d0 != 0) return i + (int)(zf_ctz64(d0) >> 3);
    memcpy(&x1, a + i + 8, 8);
    memcpy(&y1, b + i + 8, 8);
    uint64_t d1 = x1 ^ y1;
    if (d1 != 0) return i + 8 + (int)(zf_ctz64(d1) >> 3);
    i += 16;
  }
  while (i + 8 <= max_len) {
    uint64_t x0, y0;
    memcpy(&x0, a + i, 8);
    memcpy(&y0, b + i, 8);
    uint64_t d0 = x0 ^ y0;
    if (d0 != 0) return i + (int)(zf_ctz64(d0) >> 3);
    i += 8;
  }
#elif defined(ZF_SSE2)
  while (i + 16 <= max_len) {
    __m128i va = _mm_loadu_si128((const __m128i*)(const void*)(a + i));
    __m128i vb = _mm_loadu_si128((const __m128i*)(const void*)(b + i));
    uint32_t neq = ((uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) ^ 0xFFFFu);
    if (neq != 0) return i + (int)zf_ctz32(neq);
    i += 16;
  }
#endif
  while (i < max_len && a[i] == b[i]) ++i;
  return i;
}

static int zf_count_zeros(const uint8_t* p, int max_len) {
  int i = 0;
  if (max_len <= 0 || p[0] != 0) return 0;
#ifdef ZF_NEON
#if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  uint8x16_t zero = vdupq_n_u8(0);
  while (i + 16 <= max_len) {
    uint64x2_t eq = vreinterpretq_u64_u8(vceqq_u8(vld1q_u8(p + i), zero));
    uint64_t lo = vgetq_lane_u64(eq, 0);
    if (lo != ~(uint64_t)0)
      return i + (int)(zf_ctz64(~lo) >> 3);
    uint64_t hi = vgetq_lane_u64(eq, 1);
    if (hi != ~(uint64_t)0)
      return i + 8 + (int)(zf_ctz64(~hi) >> 3);
    i += 16;
  }
#endif
#elif defined(ZF_SSE2)
  __m128i zero = _mm_setzero_si128();
  while (i + 16 <= max_len) {
    __m128i eq = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*)(const void*)(p + i)), zero);
    uint32_t nz = ((uint32_t)_mm_movemask_epi8(eq) ^ 0xFFFFu);
    if (nz != 0) return i + (int)zf_ctz32(nz);
    i += 16;
  }
#endif
  while (i < max_len && p[i] == 0) ++i;
  return i;
}

static void zf_filter_sub(uint8_t* dst, const uint8_t* cur, int bw, int len) {
  int i;
  if (len <= 0) return;
  if (bw >= len) { memcpy(dst, cur, (size_t)len); return; }
  memcpy(dst, cur, (size_t)bw);
  i = bw;
#ifdef ZF_NEON
  for (; i + 16 <= len; i += 16) {
    uint8x16_t x = vld1q_u8(cur + i);
    uint8x16_t l = vld1q_u8(cur + i - bw);
    vst1q_u8(dst + i, vsubq_u8(x, l));
  }
#elif defined(ZF_SSE2)
  for (; i + 16 <= len; i += 16) {
    __m128i x = _mm_loadu_si128((const __m128i*)(const void*)(cur + i));
    __m128i l = _mm_loadu_si128((const __m128i*)(const void*)(cur + i - bw));
    _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_sub_epi8(x, l));
  }
#endif
  for (; i < len; ++i) dst[i] = (uint8_t)(cur[i] - cur[i - bw]);
}

static void zf_filter_up(uint8_t* dst, const uint8_t* cur, const uint8_t* prev, int len) {
  int i = 0;
#ifdef ZF_NEON
  for (; i + 16 <= len; i += 16) {
    vst1q_u8(dst + i, vsubq_u8(vld1q_u8(cur + i), vld1q_u8(prev + i)));
  }
#elif defined(ZF_SSE2)
  for (; i + 16 <= len; i += 16) {
    __m128i x = _mm_loadu_si128((const __m128i*)(const void*)(cur + i));
    __m128i u = _mm_loadu_si128((const __m128i*)(const void*)(prev + i));
    _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_sub_epi8(x, u));
  }
#endif
  for (; i < len; ++i) dst[i] = (uint8_t)(cur[i] - prev[i]);
}

#ifdef ZF_SSE2
static inline __m128i zf_sse_shr1_u8(__m128i v) {
  return _mm_and_si128(_mm_srli_epi16(v, 1), _mm_set1_epi8(0x7F));
}

static inline __m128i zf_sse_avg_floor(__m128i a, __m128i b) {
  return _mm_add_epi8(_mm_and_si128(a, b),
                      zf_sse_shr1_u8(_mm_xor_si128(a, b)));
}
#endif

static void zf_filter_avg(uint8_t* dst, const uint8_t* cur, const uint8_t* prev,
                          int bw, int len, int has_prev) {
  int i;
  if (len <= 0) return;
  int head = bw < len ? bw : len;
  if (!has_prev) {
    memcpy(dst, cur, (size_t)head);
    i = head;
#ifdef ZF_NEON
    for (; i + 16 <= len; i += 16) {
      uint8x16_t x = vld1q_u8(cur + i);
      uint8x16_t l = vshrq_n_u8(vld1q_u8(cur + i - bw), 1);
      vst1q_u8(dst + i, vsubq_u8(x, l));
    }
#elif defined(ZF_SSE2)
    for (; i + 16 <= len; i += 16) {
      __m128i x = _mm_loadu_si128((const __m128i*)(const void*)(cur + i));
      __m128i l = zf_sse_shr1_u8(_mm_loadu_si128((const __m128i*)(const void*)(cur + i - bw)));
      _mm_storeu_si128((__m128i*)(void*)(dst + i), _mm_sub_epi8(x, l));
    }
#endif
    for (; i < len; ++i) dst[i] = (uint8_t)(cur[i] - (cur[i - bw] >> 1));
  } else {
    for (i = 0; i < head; ++i) dst[i] = (uint8_t)(cur[i] - (prev[i] >> 1));
#ifdef ZF_NEON
    for (; i + 16 <= len; i += 16) {
      uint8x16_t x = vld1q_u8(cur + i);
      uint8x16_t a = vld1q_u8(cur + i - bw);
      uint8x16_t b = vld1q_u8(prev + i);
      uint8x16_t avg = vaddq_u8(vandq_u8(a, b), vshrq_n_u8(veorq_u8(a, b), 1));
      vst1q_u8(dst + i, vsubq_u8(x, avg));
    }
#elif defined(ZF_SSE2)
    for (; i + 16 <= len; i += 16) {
      __m128i x = _mm_loadu_si128((const __m128i*)(const void*)(cur + i));
      __m128i a = _mm_loadu_si128((const __m128i*)(const void*)(cur + i - bw));
      __m128i b = _mm_loadu_si128((const __m128i*)(const void*)(prev + i));
      _mm_storeu_si128((__m128i*)(void*)(dst + i),
                       _mm_sub_epi8(x, zf_sse_avg_floor(a, b)));
    }
#endif
    for (; i < len; ++i) dst[i] = (uint8_t)(cur[i] - ((cur[i - bw] + prev[i]) >> 1));
  }
}

#ifdef ZF_SSE2
static inline __m128i zf_sse_absdiff16(__m128i a, __m128i b) {
  __m128i d = _mm_sub_epi16(a, b);
  __m128i neg = _mm_sub_epi16(_mm_setzero_si128(), d);
  return _mm_max_epi16(d, neg);
}

static inline __m128i zf_sse_le16(__m128i a, __m128i b) {
  /* a <= b  <=>  min(a, b) == a */
  return _mm_cmpeq_epi16(_mm_min_epi16(a, b), a);
}
#endif

static void zf_filter_paeth(uint8_t* dst, const uint8_t* cur, const uint8_t* prev,
                            int bw, int len, int has_prev) {
  int i;
  if (len <= 0) return;
  if (!has_prev) {
    zf_filter_sub(dst, cur, bw, len);
    return;
  }
  int head = bw < len ? bw : len;
  for (i = 0; i < head; ++i) dst[i] = (uint8_t)(cur[i] - prev[i]);
  i = head;
  if (i < bw) {
    /* only possible when bw > len, already fully handled above */
    return;
  }
#ifdef ZF_NEON
  for (; i + 8 <= len; i += 8) {
    int16x8_t a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(cur + i - bw)));
    int16x8_t b = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(prev + i)));
    int16x8_t c = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(prev + i - bw)));
    int16x8_t x = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(cur + i)));

    int16x8_t pa = vabsq_s16(vsubq_s16(b, c));
    int16x8_t pb = vabsq_s16(vsubq_s16(a, c));
    int16x8_t pc = vabsq_s16(vsubq_s16(vsubq_s16(vaddq_s16(a, b), c), c));

    uint16x8_t maskA = vandq_u16(vmvnq_u16(vcgtq_s16(pa, pb)),
                                vmvnq_u16(vcgtq_s16(pa, pc)));
    uint16x8_t maskB = vmvnq_u16(vcgtq_s16(pb, pc));

    uint16x8_t va = vreinterpretq_u16_s16(a);
    uint16x8_t vb = vreinterpretq_u16_s16(b);
    uint16x8_t vc = vreinterpretq_u16_s16(c);
    uint16x8_t predB = vorrq_u16(vandq_u16(maskB, vb),
                                 vandq_u16(vmvnq_u16(maskB), vc));
    uint16x8_t pred = vorrq_u16(vandq_u16(maskA, va),
                                vandq_u16(vmvnq_u16(maskA), predB));

    int16x8_t diff = vsubq_s16(x, vreinterpretq_s16_u16(pred));
    uint16x8_t masked = vandq_u16(vreinterpretq_u16_s16(diff), vdupq_n_u16(0x00FF));
    vst1_u8(dst + i, vmovn_u16(masked));
  }
#elif defined(ZF_SSE2)
  __m128i zero = _mm_setzero_si128();
  __m128i mask00ff = _mm_set1_epi16(0x00FF);
  for (; i + 8 <= len; i += 8) {
    __m128i a = _mm_unpacklo_epi8(
      _mm_loadl_epi64((const __m128i*)(const void*)(cur + i - bw)), zero);
    __m128i b = _mm_unpacklo_epi8(
      _mm_loadl_epi64((const __m128i*)(const void*)(prev + i)), zero);
    __m128i c = _mm_unpacklo_epi8(
      _mm_loadl_epi64((const __m128i*)(const void*)(prev + i - bw)), zero);
    __m128i x = _mm_unpacklo_epi8(
      _mm_loadl_epi64((const __m128i*)(const void*)(cur + i)), zero);

    __m128i pa = zf_sse_absdiff16(b, c);
    __m128i pb = zf_sse_absdiff16(a, c);
    __m128i pc = zf_sse_absdiff16(_mm_add_epi16(a, b), _mm_add_epi16(c, c));

    __m128i maskA = _mm_and_si128(zf_sse_le16(pa, pb), zf_sse_le16(pa, pc));
    __m128i maskB = zf_sse_le16(pb, pc);

    __m128i predB = _mm_or_si128(_mm_and_si128(maskB, b),
                                 _mm_andnot_si128(maskB, c));
    __m128i pred = _mm_or_si128(_mm_and_si128(maskA, a),
                                _mm_andnot_si128(maskA, predB));
    __m128i diff = _mm_and_si128(_mm_sub_epi16(x, pred), mask00ff);
    __m128i packed = _mm_packus_epi16(diff, diff);
    _mm_storel_epi64((__m128i*)(void*)(dst + i), packed);
  }
#endif
  for (; i < len; ++i) {
    dst[i] = (uint8_t)(cur[i] - zf_paeth_scalar(cur[i - bw], prev[i], prev[i - bw]));
  }
}

static uint64_t zf_sum_unsigned(const uint8_t* p, int len) {
  uint64_t total = 0;
  int i = 0;
#if defined(ZF_NEON) || defined(ZF_SSE2)
  int end = i + (len - i);
  while (i + 16 <= end) {
#ifdef ZF_NEON
    uint32x4_t acc = vdupq_n_u32(0);
    int blockEnd = end;
    if (blockEnd - i > 65536) blockEnd = i + 65536;
    for (; i + 16 <= blockEnd; i += 16) {
      uint16x8_t s16 = vpaddlq_u8(vld1q_u8(p + i));
      acc = vaddq_u32(acc, vpaddlq_u16(s16));
    }
    total += zf_hsum_u32(acc);
#else
    __m128i acc = _mm_setzero_si128();
    __m128i zero = _mm_setzero_si128();
    int blockEnd = end;
    if (blockEnd - i > 65536) blockEnd = i + 65536;
    for (; i + 16 <= blockEnd; i += 16) {
      acc = _mm_add_epi64(acc, _mm_sad_epu8(
        _mm_loadu_si128((const __m128i*)(const void*)(p + i)), zero));
    }
    total += zf_sse_low64(acc) + zf_sse_high64(acc);
#endif
  }
#endif
  for (; i < len; ++i) total += p[i];
  return total;
}

static uint64_t zf_sum_signed(const uint8_t* p, int len) {
  uint64_t total = 0;
  int i = 0;
#if defined(ZF_NEON) || defined(ZF_SSE2)
  int end = len;
  while (i + 16 <= end) {
#ifdef ZF_NEON
    uint32x4_t acc = vdupq_n_u32(0);
    uint8x16_t all255 = vdupq_n_u8(255);
    int blockEnd = end;
    if (blockEnd - i > 65536) blockEnd = i + 65536;
    for (; i + 16 <= blockEnd; i += 16) {
      uint8x16_t v = vld1q_u8(p + i);
      uint8x16_t m = vminq_u8(v, vsubq_u8(all255, v));
      uint16x8_t s16 = vpaddlq_u8(m);
      acc = vaddq_u32(acc, vpaddlq_u16(s16));
    }
    total += (uint64_t)zf_hsum_u32(acc);
#else
    __m128i acc = _mm_setzero_si128();
    __m128i zero = _mm_setzero_si128();
    __m128i all255 = _mm_set1_epi8((char)255);
    int blockEnd = end;
    if (blockEnd - i > 65536) blockEnd = i + 65536;
    for (; i + 16 <= blockEnd; i += 16) {
      __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(p + i));
      __m128i m = _mm_min_epu8(v, _mm_sub_epi8(all255, v));
      acc = _mm_add_epi64(acc, _mm_sad_epu8(m, zero));
    }
    total += zf_sse_low64(acc) + zf_sse_high64(acc);
#endif
  }
#endif
  for (; i < len; ++i) {
    uint8_t v = p[i];
    uint64_t s = v < 128 ? (uint64_t)v : (uint64_t)(255 - v);
    total += s;
  }
  return total;
}


static inline int zf_find_match(const uint8_t* data,
                                 const uint16_t* chain,
                                 const uint16_t* val,
                                 const uint16_t* chainz,
                                 const uint16_t* zeros,
                                 int pos, int insize, int wpos, int hashpos,
                                 int hashval, int windowSize, int windowMask,
                                 int maxchainlength, int nicematch, int numzeros,
                                 int* outOffset) {
  int length = 0;
  int offset = 0;
  int prev_offset = 0;
  int chainlength = 0;
  const int lastptr = (insize <= pos + 258) ? insize : pos + 258;
  const int zeroMode = (numzeros >= 3);
  if (insize - pos < 3) {
    *outOffset = 0;
    return 0;
  }

  while (hashpos != wpos) {
    if (chainlength >= maxchainlength) break;
    ++chainlength;
    int current_offset = (wpos - hashpos) & windowMask;
    if (current_offset < prev_offset) break;
    prev_offset = current_offset;

    int foreptr = pos;
    int backptr = pos - current_offset;
    int skip = 0;
    if (zeroMode) {
      int z = (int)zeros[hashpos];
      skip = (numzeros < z) ? numzeros : z;
    }

    int tryMatch = 1;
    if (skip <= length) {
      if (pos + length >= lastptr) {
        tryMatch = 0;
      } else if (length >= 3) {
        uint32_t a, b;
        memcpy(&a, data + backptr + length - 3, 4);
        memcpy(&b, data + pos + length - 3, 4);
        if (a != b) tryMatch = 0;
      } else if (length >= 1) {
        uint16_t a, b;
        memcpy(&a, data + backptr + length - 1, 2);
        memcpy(&b, data + pos + length - 1, 2);
        if (a != b) tryMatch = 0;
      } else {
        uint32_t a, b;
        memcpy(&a, data + backptr, 4);
        memcpy(&b, data + pos, 4);
#if !defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        if (((a ^ b) & 0xFFFFFFu) != 0) tryMatch = 0;
#else
        if (((a ^ b) & 0xFFFFFF00u) != 0) tryMatch = 0;
#endif
      }
    }

    if (tryMatch) {
      backptr += skip;
      foreptr += skip;
      int maxMatch = lastptr - foreptr;
      if (maxMatch > 0) {
        foreptr += zf_match_len(data + backptr, data + foreptr, maxMatch);
      }
    }

    int current_length = foreptr - pos;
    if (current_length > length) {
      length = current_length;
      offset = current_offset;
      if (current_length >= nicematch) break;
    }

    int chainNext = (int)chain[hashpos];
    if (hashpos == chainNext) break;

    if (zeroMode && length > numzeros) {
      hashpos = (int)chainz[hashpos];
      if ((int)zeros[hashpos] != numzeros) break;
    } else {
      hashpos = chainNext;
      if ((int)val[hashpos] != hashval) break;
    }
  }
  *outOffset = offset;
  return length;
}

static void zf_hist4_u16(const uint8_t* p, int len, uint16_t* counts) {
  int i = 0;
  for (; i + 3 < len; i += 4) {
    counts[p[i]]++;
    counts[256 + p[i + 1]]++;
    counts[512 + p[i + 2]]++;
    counts[768 + p[i + 3]]++;
  }
  for (; i < len; ++i) counts[p[i]]++;
}

static inline uint32_t zf_len_info(uint32_t length) {
  static const uint16_t table[256] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 264, 9, 265, 10, 266, 11, 267,
    12, 268, 524, 780, 13, 269, 525, 781, 14, 270, 526, 782, 15, 271, 527, 783,
    16, 272, 528, 784, 1040, 1296, 1552, 1808, 17, 273, 529, 785, 1041, 1297, 1553, 1809,
    18, 274, 530, 786, 1042, 1298, 1554, 1810, 19, 275, 531, 787, 1043, 1299, 1555, 1811,
    20, 276, 532, 788, 1044, 1300, 1556, 1812, 2068, 2324, 2580, 2836, 3092, 3348, 3604, 3860,
    21, 277, 533, 789, 1045, 1301, 1557, 1813, 2069, 2325, 2581, 2837, 3093, 3349, 3605, 3861,
    22, 278, 534, 790, 1046, 1302, 1558, 1814, 2070, 2326, 2582, 2838, 3094, 3350, 3606, 3862,
    23, 279, 535, 791, 1047, 1303, 1559, 1815, 2071, 2327, 2583, 2839, 3095, 3351, 3607, 3863,
    24, 280, 536, 792, 1048, 1304, 1560, 1816, 2072, 2328, 2584, 2840, 3096, 3352, 3608, 3864,
    4120, 4376, 4632, 4888, 5144, 5400, 5656, 5912, 6168, 6424, 6680, 6936, 7192, 7448, 7704, 7960,
    25, 281, 537, 793, 1049, 1305, 1561, 1817, 2073, 2329, 2585, 2841, 3097, 3353, 3609, 3865,
    4121, 4377, 4633, 4889, 5145, 5401, 5657, 5913, 6169, 6425, 6681, 6937, 7193, 7449, 7705, 7961,
    26, 282, 538, 794, 1050, 1306, 1562, 1818, 2074, 2330, 2586, 2842, 3098, 3354, 3610, 3866,
    4122, 4378, 4634, 4890, 5146, 5402, 5658, 5914, 6170, 6426, 6682, 6938, 7194, 7450, 7706, 7962,
    27, 283, 539, 795, 1051, 1307, 1563, 1819, 2075, 2331, 2587, 2843, 3099, 3355, 3611, 3867,
    4123, 4379, 4635, 4891, 5147, 5403, 5659, 5915, 6171, 6427, 6683, 6939, 7195, 7451, 7707, 28
  };
  uint32_t v = table[length - 3u];
  uint32_t idx = v & 0xFFu;
  uint32_t extra = (v >> 8) & 0xFFu;
  return idx | (extra << 8);
}

static inline uint32_t zf_dist_info(uint32_t dist) {
  uint32_t x = dist - 1u;
  uint32_t code, extraBits, extraVal, base;
  if (x < 4u) {
    code = x;
    extraBits = 0;
    extraVal = 0;
  } else {
    uint32_t n;
#if defined(_MSC_VER)
    unsigned long idx;
    _BitScanReverse(&idx, x);
    n = (uint32_t)idx;
#else
    n = 31u - (uint32_t)__builtin_clz(x);
#endif
    code = 2u * n + ((x >> (n - 1u)) & 1u);
    extraBits = n - 1u;
    base = ((2u + (code & 1u)) << (n - 1u)) + 1u;
    extraVal = dist - base;
  }
  return code | (extraVal << 8) | (extraBits << 24);
}

static uint32_t zf_adler32(uint32_t adler, const uint8_t* data, int len) {
  uint32_t s1 = adler & 0xFFFFu;
  uint32_t s2 = (adler >> 16) & 0xFFFFu;
  int i = 0;
  while (i < len) {
    int chunk = len - i;
    if (chunk > 5536) chunk = 5536;
    int end = i + chunk;
#if defined(ZF_NEON)
    static const uint8_t zfw[16] = {16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1};
    uint8x8_t wLo = vld1_u8(zfw);
    uint8x8_t wHi = vld1_u8(zfw + 8);
    for (; i + 16 <= end; i += 16) {
      uint8x16_t v = vld1q_u8(data + i);
      uint16x8_t plo = vmull_u8(vget_low_u8(v), wLo);
      uint16x8_t phi = vmull_u8(vget_high_u8(v), wHi);
      uint32x4_t wsum = vaddq_u32(vpaddlq_u16(plo), vpaddlq_u16(phi));
      uint32_t weighted = zf_hsum_u32(wsum);
      uint32_t sumB = zf_hsum_u32(vpaddlq_u16(vpaddlq_u8(v)));
      s2 += 16u * s1 + weighted;
      s1 += sumB;
    }
#elif defined(ZF_SSE2)
    __m128i zero = _mm_setzero_si128();
    __m128i wLo = _mm_setr_epi16(16,15,14,13,12,11,10,9);
    __m128i wHi = _mm_setr_epi16(8,7,6,5,4,3,2,1);
    for (; i + 16 <= end; i += 16) {
      __m128i v = _mm_loadu_si128((const __m128i*)(const void*)(data + i));
      __m128i lo = _mm_unpacklo_epi8(v, zero);
      __m128i hi = _mm_unpackhi_epi8(v, zero);
      __m128i w = _mm_add_epi32(_mm_madd_epi16(lo, wLo), _mm_madd_epi16(hi, wHi));
      uint32_t weighted = (uint32_t)zf_hsum_epi32(w);
      __m128i sad = _mm_sad_epu8(v, zero);
      uint32_t sumB = (uint32_t)(zf_sse_low64(sad) + zf_sse_high64(sad));
      s2 += 16u * s1 + weighted;
      s1 += sumB;
    }
#endif
    for (; i < end; ++i) {
      s1 += data[i];
      s2 += s1;
    }
    s1 %= 65521u;
    s2 %= 65521u;
  }
  return (s2 << 16) | s1;
}
static inline int zf_hash_ptr(const uint8_t* data, int size, int pos) {
  if (pos + 2 < size) {
    return ((int)data[pos] ^ ((int)data[pos + 1] << 4) ^
            ((int)data[pos + 2] << 8)) & 0xFFFF;
  }
  if (pos >= size) return 0;
  int amount = size - pos;
  int h = 0;
  int i;
  for (i = 0; i < amount; ++i)
    h ^= (int)data[pos + i] << (i * 8);
  return h & 0xFFFF;
}

static int zf_encode_lz77(const uint8_t* data, int inpos, int insize,
                          int windowSize, int minmatch, int nicematchIn,
                          int lazymatchEnabled,
                          int16_t* head, uint16_t* chain, uint16_t* val,
                          int16_t* headz, uint16_t* chainz, uint16_t* zeros,
                          uint16_t* out, int* outLen) {
  if (windowSize == 0 || windowSize > 32768 ||
      (windowSize & (windowSize - 1)) != 0) return -1;
  const int windowMask = windowSize - 1;
  const int maxchainlength = (windowSize >= 8192) ? windowSize : (windowSize >> 3);
  const int maxlazymatch = (windowSize >= 8192) ? 258 : 64;
  const int nicematch = (nicematchIn < 258) ? nicematchIn : 258;

  int numzeros = 0;
  int lazy = 0;
  int lazylength = 0;
  int lazyoffset = 0;
  int hashval = 0;
  int offset = 0;
  int length = 0;
  int hashpos = 0;
  int pos = inpos;
  int n = 0;

  while (pos < insize) {
    int wpos = pos & windowMask;
    hashval = zf_hash_ptr(data, insize, pos);

    if (hashval == 0) {
      if (numzeros == 0) {
        int remain = insize - pos;
        int limit = (remain < 258) ? remain : 258;
        numzeros = zf_count_zeros(data + pos, limit);
      } else if ((pos + numzeros > insize) || (data[pos + numzeros - 1] != 0)) {
        --numzeros;
      }
    } else {
      numzeros = 0;
    }

    val[wpos] = (uint16_t)hashval;
    int oldHead = (int)head[hashval];
    if (oldHead != -1) chain[wpos] = (uint16_t)oldHead;
    head[hashval] = (int16_t)wpos;
    zeros[wpos] = (uint16_t)numzeros;
    if (numzeros >= 3) {
      int hz = (int)headz[numzeros];
      if (hz != -1) chainz[wpos] = (uint16_t)hz;
      headz[numzeros] = (int16_t)wpos;
    }

    length = 0;
    offset = 0;
    hashpos = (oldHead != -1) ? oldHead : (int)chain[wpos];
    int lastptr = (insize <= pos + 258) ? insize : pos + 258;

    int foundOffset = 0;
    length = zf_find_match(data, chain, val, chainz, zeros,
                           pos, insize, wpos, hashpos, hashval,
                           windowSize, windowMask, maxchainlength,
                           nicematch, numzeros, &foundOffset);
    offset = foundOffset;

    if (lazymatchEnabled) {
      if (lazy == 0 && length >= 3 && length <= maxlazymatch && length < 258) {
        lazy = 1;
        lazylength = length;
        lazyoffset = offset;
        ++pos;
        continue;
      }
      if (lazy != 0) {
        lazy = 0;
        if (pos == 0) return -2;
        if (length > lazylength + 1) {
          out[n++] = (uint16_t)data[pos - 1];
        } else {
          length = lazylength;
          offset = lazyoffset;
          head[hashval] = -1;
          if (numzeros >= 3) headz[numzeros] = -1;
          --pos;
        }
      }
    }

    if (length >= 3 && offset > windowSize) return -3;

    if (length < 3) {
      out[n++] = (uint16_t)data[pos];
    } else if (length < minmatch || (length == 3 && offset > 4096)) {
      out[n++] = (uint16_t)data[pos];
    } else {
      uint32_t li = zf_len_info((uint32_t)length);
      uint32_t di = zf_dist_info((uint32_t)offset);
      out[n++] = (uint16_t)((int)(li & 0xFFu) + 257);
      out[n++] = (uint16_t)((li >> 8) & 0xFFu);
      out[n++] = (uint16_t)(di & 0xFFu);
      out[n++] = (uint16_t)((di >> 8) & 0xFFFFu);
      int i = 1;
      while (i < length) {
        ++pos;
        int wp = pos & windowMask;
        hashval = zf_hash_ptr(data, insize, pos);
        if (hashval == 0) {
          if (numzeros == 0) {
            int remain = insize - pos;
            int limit = (remain < 258) ? remain : 258;
            numzeros = zf_count_zeros(data + pos, limit);
          } else if ((pos + numzeros > insize) || (data[pos + numzeros - 1] != 0)) {
            --numzeros;
          }
        } else {
          numzeros = 0;
        }
        val[wp] = (uint16_t)hashval;
        int h = (int)head[hashval];
        if (h != -1) chain[wp] = (uint16_t)h;
        head[hashval] = (int16_t)wp;
        zeros[wp] = (uint16_t)numzeros;
        if (numzeros >= 3) {
          int hz = (int)headz[numzeros];
          if (hz != -1) chainz[wp] = (uint16_t)hz;
          headz[numzeros] = (int16_t)wp;
        }
        ++i;
      }
    }
    ++pos;
  }
  *outLen = n;
  return 0;
}

""".}

type
  PfU8 = ptr UncheckedArray[uint8]

proc zfFilterSub(dst, cur: pointer; bw, len: cint) {.importc: "zf_filter_sub", nodecl.}
proc zfFilterUp(dst, cur, prev: pointer; len: cint) {.importc: "zf_filter_up", nodecl.}
proc zfFilterAvg(dst, cur, prev: pointer; bw, len, hasPrev: cint) {.importc: "zf_filter_avg", nodecl.}
proc zfFilterPaeth(dst, cur, prev: pointer; bw, len, hasPrev: cint) {.importc: "zf_filter_paeth", nodecl.}
proc zfSumUnsigned(p: pointer; len: cint): uint64 {.importc: "zf_sum_unsigned", nodecl.}
proc zfSumSigned(p: pointer; len: cint): uint64 {.importc: "zf_sum_signed", nodecl.}
proc zfAdler32(adler: uint32; data: pointer; len: cint): uint32 {.importc: "zf_adler32", nodecl.}
proc zfHist4U16(p: pointer; len: cint; counts: pointer) {.importc: "zf_hist4_u16", nodecl.}
proc zfEncodeLZ77(data: pointer; inpos, insize, windowSize, minmatch, nicematch,
                  lazymatchEnabled: cint;
                  head, chain, val, headz, chainz, zeros: pointer;
                  outBuf: pointer; outLen: ptr cint): cint {.importc: "zf_encode_lz77", nodecl.}
