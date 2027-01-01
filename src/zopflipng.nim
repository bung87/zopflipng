include nimPNG
include nimPNG/nimz

include ./zopflipng/zsimd
include ./zopflipng/fastfilter
include ./zopflipng/fastcodec
include ./zopflipng/fastdecode

const UseTaskPools = compileOption("threads") and (defined(gcOrc) or defined(gcArc))

when UseTaskPools:
  import taskpools

const WindowSizeTry = 8192

proc makeOptEncoder(filterStrategy: PNGFilterStrategy; modeIn: PNGColorMode;
    predefinedFilters: seq[PNGFilter]; autoConvert = true;
    modeOut: PNGColorMode = newColorMode()): PNGEncoder =
  var s = new PNGEncoder
  s.filterPaletteZero = true
  s.filterStrategy = filterStrategy
  s.autoConvert = autoConvert
  s.modeIn = modeIn
  s.modeOut = modeOut
  s.forcePalette = false
  if filterStrategy == LFS_PREDEFINED:
    s.predefinedFilters = predefinedFilters
    s.filterPaletteZero = false
  else:
    s.predefinedFilters = @[]
  s.addID = false
  s.textCompression = true
  s.interlaceMethod = IM_NONE
  result = s

proc compressFiltered(filtered: string; windowSize: int;
    btype: nzCompMode = nzDynamic): string =
  var nz = nzStream(
    btype: btype,
    use_lz77: true,
    windowsize: windowSize,
    minmatch: 3,
    nicematch: 258,
    lazymatching: true,
    ignoreAdler32: false)
  nz.data = filtered
  nz.bits.data = ""
  nz.bits.bitpointer = 0
  nz.mode = nzsDeflate
  result = zlibCompressFast(nz)

when UseTaskPools:
  type RawBytes = object
    data: pointer
    len: int

  proc makeRawBytes(s: string): RawBytes =
    result.len = s.len
    result.data = alloc(s.len)
    if s.len > 0:
      copyMem(result.data, unsafeAddr s[0], s.len)

  proc rawToString(rb: RawBytes): string {.inline.} =
    result = newString(rb.len)
    if rb.len > 0:
      copyMem(addr result[0], rb.data, rb.len)

  proc compressRawBytes(input: RawBytes): RawBytes {.raises: [].} =
    try:
      let src = rawToString(input)
      let comp = compressFiltered(src, WindowSizeTry)
      result.len = comp.len
      result.data = alloc(comp.len)
      if comp.len > 0:
        copyMem(result.data, unsafeAddr comp[0], comp.len)
    except CatchableError:
      let msg = getCurrentExceptionMsg()
      result.len = -msg.len - 1
      result.data = alloc(msg.len)
      if msg.len > 0:
        copyMem(result.data, unsafeAddr msg[0], msg.len)

  proc outputToString(rb: RawBytes): string =
    if rb.len < 0:
      let msgLen = -rb.len - 1
      let msg = rawToString(RawBytes(data: rb.data, len: msgLen))
      dealloc(rb.data)
      raise newException(ValueError, "compression task failed: " & msg)
    result = rawToString(rb)
    dealloc(rb.data)

proc selectBest(compressed, variants: seq[string]): string =
  var bestIdx = 0
  for i in 1..<compressed.len:
    if compressed[i].len < compressed[bestIdx].len:
      bestIdx = i
  result = compressed[bestIdx]
  if result.len > variants[bestIdx].len:
    let stored = compressFiltered(variants[bestIdx], WindowSizeTry, nzNoCompression)
    if stored.len < result.len:
      result = stored

proc compressBest(variants: seq[string]): string =
  when UseTaskPools:
    if variants.len > 1:
      var tp = Taskpool.new()
      var rawInputs: seq[RawBytes] = @[]
      var compressed = newSeq[string](variants.len)
      try:
        for i in 0..<variants.len:
          rawInputs.add makeRawBytes(variants[i])
        var fvs: seq[FlowVar[RawBytes]] = @[]
        for i in 0..<rawInputs.len:
          fvs.add(tp.spawn compressRawBytes(rawInputs[i]))
        for i in 0..<fvs.len:
          compressed[i] = outputToString(sync(fvs[i]))
      finally:
        tp.shutdown()
        for rb in rawInputs:
          dealloc(rb.data)
      return selectBest(compressed, variants)
  var compressed = newSeq[string](variants.len)
  for i in 0..<variants.len:
    compressed[i] = compressFiltered(variants[i], WindowSizeTry)
  result = selectBest(compressed, variants)

proc safeOrigFilters(png: PNG[string]; h: int): seq[PNGFilter] =
  # Decoding may unfilter IDAT in place for sub-byte non-aligned scanlines,
  # so only read filter type bytes that still look like original scanline headers.
  let header = PNGHeader(png.getChunk(IHDR))
  if header == nil or header.interlaceMethod != IM_NONE:
    return @[]
  let idat = PNGData(png.getChunk(IDAT))
  if idat == nil or idat.idat.len == 0:
    return @[]
  let stride = 1 + idatRawSize(header.width, 1, header)
  if stride <= 1 or idat.idat.len != stride * h:
    return @[]
  result = newSeqOfCap[PNGFilter](h)
  for y in 0..<h:
    let b = ord(idat.idat[y * stride])
    if b > 4:
      return @[]
    result.add PNGFilter(b)

proc put32(s: var string; v: int) {.inline.} =
  s.add chr((v shr 24) and 0xff)
  s.add chr((v shr 16) and 0xff)
  s.add chr((v shr 8) and 0xff)
  s.add chr(v and 0xff)

proc appendPngChunk(s: var string; kind: string; data: string) =
  s.put32(data.len)
  s.add kind
  s.add data
  let crc = crc32(crc32(0, kind), data)
  s.add chr(int((crc shr 24) and 0xff))
  s.add chr(int((crc shr 16) and 0xff))
  s.add chr(int((crc shr 8) and 0xff))
  s.add chr(int(crc and 0xff))

proc buildMetaChunks(w, h: int; modeOut: PNGColorMode): seq[tuple[kind: string, data: string]] =
  var metaPng = new(PNG[string])
  metaPng.width = w
  metaPng.height = h
  var encState = makeOptEncoder(LFS_MINSUM, nil, @[], false, modeOut)
  metaPng.settings = encState
  metaPng.addChunkIHDR(w, h, modeOut, encState)
  if modeOut.colorType == LCT_PALETTE:
    metaPng.addChunkPLTE(modeOut)
  if modeOut.colorType == LCT_PALETTE and getPaletteTranslucency(modeOut) != 0:
    metaPng.addChunktRNS(modeOut)
  if modeOut.colorType in {LCT_GREY, LCT_RGB} and modeOut.keyDefined:
    metaPng.addChunktRNS(modeOut)
  result = newSeqOfCap[tuple[kind: string, data: string]](metaPng.chunks.len)
  for chunk in metaPng.chunks:
    if not chunk.validateChunk(metaPng):
      raise PNGFatal("chunk validation error " & $chunk.chunkType)
    if not writeChunk(chunk, metaPng):
      raise PNGFatal("chunk write error " & $chunk.chunkType)
    result.add ($chunk.chunkType, chunk.data)

proc optimizePngBytes[T](png: PNG[T]): string =
  let info = png.getInfo()
  let w = info.width
  let h = info.height
  let modeIn = newColorMode(info.mode)
  let pixels = cast[string](png.pixels)

  var modeOut = newColorMode()
  let profilePng = PNG[string](width: w, height: h, pixels: pixels)
  profilePng.autoChooseColor(modeOut, modeIn)

  var converted: string
  if modeIn != modeOut:
    let size = (w * h * getBPP(modeOut) + 7) div 8
    converted = newString(size)
    convertImpl(converted.toOpenArray(0, converted.len - 1),
      pixels.toOpenArray(0, pixels.len - 1), modeOut, modeIn, w * h)
  else:
    converted = pixels

  let bpp = getBPP(modeOut)
  let lineTs = (w * bpp + 7) div 8
  let needPadding = (bpp < 8) and ((w * bpp) != (lineTs * 8))
  var padded: string
  if needPadding:
    padded = newString(h * lineTs)
    addPaddingBits(padded, converted, lineTs * 8, w * bpp, h)
  let filterInput = if needPadding: padded else: converted

  var filterState = makeOptEncoder(LFS_MINSUM, modeIn, @[], false, modeOut)
  proc makeFiltered(strategy: PNGFilterStrategy; predef: seq[PNGFilter]; fpz: bool): string =
    filterState.filterStrategy = strategy
    filterState.filterPaletteZero = fpz
    filterState.predefinedFilters = predef
    result = newString(h + h * lineTs)
    fastFilter(result, filterInput, w, h, modeOut, filterState)

  var variants: seq[string]
  proc addCandidate(c: sink string) =
    for u in variants:
      if u == c:
        return
    variants.add(move(c))

  addCandidate makeFiltered(LFS_MINSUM, @[], true)
  addCandidate makeFiltered(LFS_ENTROPY, @[], true)
  let origFilters = safeOrigFilters(png, h)
  if origFilters.len == h:
    addCandidate makeFiltered(LFS_PREDEFINED, origFilters, false)
  for f in PNGFilter:
    addCandidate makeFiltered(LFS_PREDEFINED, newSeqWith(h, f), false)

  let bestComp = compressBest(variants)

  let meta = buildMetaChunks(w, h, modeOut)
  result = newStringOfCap(bestComp.len + 64)
  result.add PNGSignature
  for m in meta:
    result.appendPngChunk(m.kind, m.data)
  result.appendPngChunk("IDAT", bestComp)
  result.appendPngChunk("IEND", "")

proc optimizePNG*[T](png: PNG[T]; bsize: int; dest: string) =
  let bestData = optimizePngBytes(png)
  writeFile(dest, bestData)

proc decodePngInput(data: string): PNG[string] =
  result = decodePngFast(data)
  if result == nil:
    result = decodePNG(newStringStream(data))

proc optimizePNGData*(bytes: seq[byte]; dest: string) =
  let data = cast[string](bytes)
  let png = decodePngInput(data)
  writeFile(dest, optimizePngBytes(png))

proc optimizePNG*(src, dest: string) =
  let data = readFile(src)
  let png = decodePngInput(data)
  writeFile(dest, optimizePngBytes(png))

when isMainModule:
  optimizePNG("logo.png", "logo_out.png")
