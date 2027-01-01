discard """
  matrix: "--mm:orc; --threads:on --mm:orc"
"""

import std/[os, streams, unittest]
import nimPNG
import zopflipng

proc pngCrc32(kind, data: string): uint32 =
  result = 0xFFFFFFFF'u32
  for ch in kind & data:
    var c = result xor uint32(ord(ch))
    for k in 0..<8:
      if (c and 1) != 0: c = (c shr 1) xor 0xEDB88320'u32
      else: c = c shr 1
    result = c
  result = not result

proc adler32Data(data: string): uint32 =
  var s1: uint32 = 1
  var s2: uint32 = 0
  for ch in data:
    s1 = (s1 + uint32(ord(ch))) mod 65521'u32
    s2 = (s2 + s1) mod 65521'u32
  result = (s2 shl 16) or s1

proc putBe32(s: var string, v: int) =
  s.add chr((v shr 24) and 0xff)
  s.add chr((v shr 16) and 0xff)
  s.add chr((v shr 8) and 0xff)
  s.add chr(v and 0xff)

proc addChunk(s: var string, kind: string, data: string) =
  s.putBe32(data.len)
  s.add kind
  s.add data
  let crc = pngCrc32(kind, data)
  s.putBe32(int(crc))

proc makeStoredPng(w, h, bitDepth, colorType: int, scanlines: string,
    plte = "", trns = ""): string =
  result = "\x89PNG\r\n\x1a\n"
  var ihdr: string
  ihdr.putBe32(w)
  ihdr.putBe32(h)
  ihdr.add chr(bitDepth)
  ihdr.add chr(colorType)
  ihdr.add "\x00\x00\x00"
  result.addChunk("IHDR", ihdr)
  if plte.len > 0:
    result.addChunk("PLTE", plte)
  if trns.len > 0:
    result.addChunk("tRNS", trns)
  var zlibData = "\x78\x01"
  let n = scanlines.len
  let len16 = n and 0xFFFF
  zlibData.add chr(1) # final stored block
  zlibData.add chr(len16 and 0xff)
  zlibData.add chr((len16 shr 8) and 0xff)
  let nlen = (not n) and 0xFFFF
  zlibData.add chr(nlen and 0xff)
  zlibData.add chr((nlen shr 8) and 0xff)
  zlibData.add scanlines
  zlibData.putBe32(int(adler32Data(scanlines)))
  result.addChunk("IDAT", zlibData)
  result.addChunk("IEND", "")

proc rgbaPixelsOfFile(path: string): string =
  let png = nimPNG.decodePNG(newStringStream(readFile(path)))
  result = nimPNG.convert[string](png, LCT_RGBA, 8).data

proc checkLossless(srcBytes, dest: string) =
  writeFile(dest & ".src.png", srcBytes)
  optimizePNG(dest & ".src.png", dest)
  let expected = rgbaPixelsOfFile(dest & ".src.png")
  doAssert getFileSize(dest) > 0
  doAssert rgbaPixelsOfFile(dest) == expected

  var bytes = newSeq[byte](srcBytes.len)
  if srcBytes.len > 0:
    copyMem(addr bytes[0], unsafeAddr srcBytes[0], srcBytes.len)
  let destData = dest & ".data.png"
  optimizePNGData(bytes, destData)
  doAssert rgbaPixelsOfFile(destData) == expected

  let pngObj = zopflipng.decodePNG(newStringStream(srcBytes))
  optimizePNG(pngObj, srcBytes.len, dest & ".obj.png")
  doAssert rgbaPixelsOfFile(dest & ".obj.png") == expected

suite "optimized png output":
  test "output file size less than original one":
    let src = currentSourcePath().parentDir.parentDir / "logo.png"
    let dir = getTempDir() / "zopflipng_test_logo"
    createDir(dir)
    defer: removeDir(dir)
    let dest = dir / "logo_out.png"
    optimizePNG(src, dest)
    doAssert getFileSize(dest) > 0
    doAssert getFileSize(dest) < getFileSize(src)

  test "rgb and rgba inputs are lossless":
    let dir = getTempDir() / "zopflipng_test"
    createDir(dir)
    defer: removeDir(dir)
    var rgbRaw, rgbaRaw = ""
    for y in 0..<64:
      rgbRaw.add '\x00'
      rgbaRaw.add '\x00'
      for x in 0..<64:
        rgbRaw.add chr((x * 7 + y * 3) and 0xff)
        rgbRaw.add chr((x * 2 + y * 11) and 0xff)
        rgbRaw.add chr((x + y) and 0xff)
        rgbaRaw.add chr((x * 5 + y) and 0xff)
        rgbaRaw.add chr((y * 3) and 0xff)
        rgbaRaw.add chr((x * x) and 0xff)
        rgbaRaw.add chr(if x mod 7 == 0: 128 else: 255)
    let rgbPng = makeStoredPng(64, 64, 8, 2, rgbRaw)
    let rgbaPng = makeStoredPng(64, 64, 8, 6, rgbaRaw)
    checkLossless(rgbPng, dir / "rgb.png")
    checkLossless(rgbaPng, dir / "rgba.png")

  test "palette with trns and sub-byte greyscale are lossless":
    let dir = getTempDir() / "zopflipng_test"
    createDir(dir)
    defer: removeDir(dir)
    var plte = ""
    var trns = ""
    for i in 0..<16:
      plte.add chr(i * 16)
      plte.add chr(255 - i * 16)
      plte.add chr(i * 16)
      trns.add chr(if i == 0: 0 elif i == 1: 128 else: 255)
    var palRaw = ""
    for y in 0..<40:
      palRaw.add '\x00'
      for xByte in 0..<20:
        let hi = ((xByte * 2) div 4 + y div 4) and 0x0f
        let lo = ((xByte * 2 + 1) div 4 + y div 4) and 0x0f
        palRaw.add chr((hi shl 4) or lo)
    checkLossless(makeStoredPng(40, 40, 4, 3, palRaw, plte, trns), dir / "pal.png")

    # width 37 at 1-bit grey: 37 bits per row, padded to 5 bytes (not byte-aligned bits)
    var grey1Raw = ""
    for y in 0..<33:
      grey1Raw.add '\x00'
      for byteIdx in 0..<4:
        grey1Raw.add chr((byteIdx * 53 + y * 29) and 0xff)
      grey1Raw.add chr(((y * 37) and 0x1f) shl 3)
    checkLossless(makeStoredPng(37, 33, 1, 0, grey1Raw), dir / "grey1.png")

  test "tiny incompressible input is lossless":
    let dir = getTempDir() / "zopflipng_test"
    createDir(dir)
    defer: removeDir(dir)
    let tiny = makeStoredPng(1, 1, 8, 6, "\x00\x12\x34\x56\xff")
    checkLossless(tiny, dir / "tiny.png")
