# Adapted from nimPNG (https://github.com/guzba/nimPNG), MIT License,
# Copyright (c) 2015-2016 Andri Lim. See nimPNG.nim for the full license text.
#
## SIMD accelerated PNG scanline filtering.
##
## Included after nimPNG in zopflipng.nim so the PNG types are in scope.
## Produces the same bytes / filter choices as nimPNG's scalar implementation.

template zfpPtr(s: string; off: int): PfU8 =
  cast[PfU8](cast[uint](unsafeAddr s[0]) + uint(off))

template zfpAdd(p: PfU8; off: int): PfU8 =
  cast[PfU8](cast[uint](p) + uint(off))

proc fastFilterZero(output: var string; input: string; lineTs, h: int) =
  if h <= 0: return
  if lineTs <= 0:
    for y in 0..<h:
      output[y] = '\0'
    return
  let outBase = zfpPtr(output, 0)
  let inBase = zfpPtr(input, 0)
  for y in 0..<h:
    let outRow = zfpAdd(outBase, y * (lineTs + 1))
    outRow[0] = 0
    copyMem(cast[pointer](zfpAdd(outRow, 1)),
            cast[pointer](zfpAdd(inBase, y * lineTs)), lineTs)

proc fastFilterMinsum(output: var string; input: string; w, h, bpp: int) =
  let lineTs = (w * bpp + 7) div 8
  let byteWidth = (bpp + 7) div 8
  if h <= 0: return
  if lineTs <= 0:
    for y in 0..<h:
      output[y] = '\0'
    return
  let inBase = zfpPtr(input, 0)
  let outBase = zfpPtr(output, 0)
  var attempts = newString(5 * lineTs)
  let attBase = zfpPtr(attempts, 0)
  let len = cint(lineTs)
  let bw = cint(byteWidth)

  for y in 0..<h:
    let cur = zfpAdd(inBase, y * lineTs)
    let prev = if y > 0: zfpAdd(inBase, (y - 1) * lineTs) else: nil
    let hasPrev = cint(if y > 0: 1 else: 0)
    var bestType = 0
    var smallest = high(uint64)

    for f in 0..4:
      let dst = zfpAdd(attBase, f * lineTs)
      case f
      of 0:
        copyMem(cast[pointer](dst), cast[pointer](cur), lineTs)
      of 1:
        zfFilterSub(cast[pointer](dst), cast[pointer](cur), bw, len)
      of 2:
        if y == 0: copyMem(cast[pointer](dst), cast[pointer](cur), lineTs)
        else: zfFilterUp(cast[pointer](dst), cast[pointer](cur), cast[pointer](prev), len)
      of 3:
        zfFilterAvg(cast[pointer](dst), cast[pointer](cur), cast[pointer](prev), bw, len, hasPrev)
      else:
        zfFilterPaeth(cast[pointer](dst), cast[pointer](cur), cast[pointer](prev), bw, len, hasPrev)

      let sum = if f == 0: zfSumUnsigned(cast[pointer](dst), len)
                else: zfSumSigned(cast[pointer](dst), len)
      if f == 0 or sum < smallest:
        bestType = f
        smallest = sum

    let outRow = zfpAdd(outBase, y * (lineTs + 1))
    outRow[0] = uint8(bestType)
    let bestSrc = zfpAdd(attBase, bestType * lineTs)
    copyMem(cast[pointer](zfpAdd(outRow, 1)), cast[pointer](bestSrc), lineTs)

proc fastFilterEntropy(output: var string; input: string; w, h, bpp: int) =
  let lineTs = (w * bpp + 7) div 8
  let byteWidth = (bpp + 7) div 8
  if h <= 0: return
  if lineTs <= 0:
    for y in 0..<h:
      output[y] = '\0'
    return
  let inBase = zfpPtr(input, 0)
  let outBase = zfpPtr(output, 0)
  var attempts = newString(5 * lineTs)
  let attBase = zfpPtr(attempts, 0)
  let len = cint(lineTs)
  let bw = cint(byteWidth)

  # p = count / (lineTs + 1) is the same for every row and every filter, so
  # the entropy contribution only needs to be evaluated lineTs+1 times.
  let denom = float(lineTs + 1)
  var table = newSeq[float](lineTs + 2)
  table[0] = 0.0
  for c in 1..lineTs + 1:
    let p = float(c) / denom
    table[c] = log2(1 / p) * p

  var counts4: array[4 * 256, uint16]
  let c4 = cast[ptr UncheckedArray[uint16]](addr counts4[0])
  var counts: array[256, int]

  for y in 0..<h:
    let cur = zfpAdd(inBase, y * lineTs)
    let prev = if y > 0: zfpAdd(inBase, (y - 1) * lineTs) else: nil
    let hasPrev = cint(if y > 0: 1 else: 0)
    var bestType = 0
    var smallest = 0.0

    for f in 0..4:
      let dst = zfpAdd(attBase, f * lineTs)
      case f
      of 0:
        copyMem(cast[pointer](dst), cast[pointer](cur), lineTs)
      of 1:
        zfFilterSub(cast[pointer](dst), cast[pointer](cur), bw, len)
      of 2:
        if y == 0: copyMem(cast[pointer](dst), cast[pointer](cur), lineTs)
        else: zfFilterUp(cast[pointer](dst), cast[pointer](cur), cast[pointer](prev), len)
      of 3:
        zfFilterAvg(cast[pointer](dst), cast[pointer](cur), cast[pointer](prev), bw, len, hasPrev)
      else:
        zfFilterPaeth(cast[pointer](dst), cast[pointer](cur), cast[pointer](prev), bw, len, hasPrev)

      var total = 0.0
      if lineTs <= 65534:
        zeroMem(addr counts4[0], sizeof(counts4))
        zfHist4U16(cast[pointer](dst), len, addr counts4[0])
        c4[f] = c4[f] + 1'u16
        for x in 0..255:
          total += table[int(c4[x]) + int(c4[256 + x]) +
                         int(c4[512 + x]) + int(c4[768 + x])]
      else:
        zeroMem(addr counts[0], sizeof(counts))
        for x in 0..<lineTs:
          inc counts[int(dst[x])]
        inc counts[f]
        for x in 0..255:
          total += table[counts[x]]

      if f == 0 or total < smallest:
        bestType = f
        smallest = total

    let outRow = zfpAdd(outBase, y * (lineTs + 1))
    outRow[0] = uint8(bestType)
    let bestSrc = zfpAdd(attBase, bestType * lineTs)
    copyMem(cast[pointer](zfpAdd(outRow, 1)), cast[pointer](bestSrc), lineTs)

proc fastFilterPredefined(output: var string; input: string; w, h, bpp: int;
                          predefinedFilters: openArray[PNGFilter]) =
  let lineTs = (w * bpp + 7) div 8
  let byteWidth = (bpp + 7) div 8
  if h <= 0: return
  if lineTs <= 0:
    for y in 0..<h:
      let f = if y < predefinedFilters.len: ord(predefinedFilters[y]) else: 0
      output[y] = char(f)
    return
  let inBase = zfpPtr(input, 0)
  let outBase = zfpPtr(output, 0)
  let len = cint(lineTs)
  let bw = cint(byteWidth)

  for y in 0..<h:
    let fType = int(predefinedFilters[y])
    let cur = zfpAdd(inBase, y * lineTs)
    let prev = if y > 0: zfpAdd(inBase, (y - 1) * lineTs) else: nil
    let outRow = zfpAdd(outBase, y * (lineTs + 1))
    let dst = cast[pointer](zfpAdd(outRow, 1))
    outRow[0] = uint8(fType)
    case fType
    of 0: copyMem(dst, cast[pointer](cur), lineTs)
    of 1: zfFilterSub(dst, cast[pointer](cur), bw, len)
    of 2:
      if y == 0: copyMem(dst, cast[pointer](cur), lineTs)
      else: zfFilterUp(dst, cast[pointer](cur), cast[pointer](prev), len)
    of 3:
      zfFilterAvg(dst, cast[pointer](cur), cast[pointer](prev), bw, len,
                  cint(if y > 0: 1 else: 0))
    else:
      zfFilterPaeth(dst, cast[pointer](cur), cast[pointer](prev), bw, len,
                    cint(if y > 0: 1 else: 0))

proc fastFilter(output: var string; input: string; w, h: int;
                modeOut: PNGColorMode; state: PNGEncoder) =
  let bpp = getBPP(modeOut)
  var strategy = state.filterStrategy
  if state.filterPaletteZero and
      (modeOut.colorType == LCT_PALETTE or modeOut.bitDepth < 8):
    strategy = LFS_ZERO

  let lineTs = (w * bpp + 7) div 8
  case strategy
  of LFS_ZERO:
    fastFilterZero(output, input, lineTs, h)
  of LFS_MINSUM:
    fastFilterMinsum(output, input, w, h, bpp)
  of LFS_ENTROPY:
    fastFilterEntropy(output, input, w, h, bpp)
  of LFS_PREDEFINED:
    fastFilterPredefined(output, input, w, h, bpp, state.predefinedFilters)
  of LFS_BRUTE_FORCE:
    filter(output, input, w, h, modeOut, state)
