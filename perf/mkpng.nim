import std/[os, random]
import nimPNG

proc makePng(path: string; w, h, kind: int) =
  var r = initRand(12345)
  var pix = newString(w * h * 4)
  for y in 0..<h:
    for x in 0..<w:
      let i = (y * w + x) * 4
      if kind == 0:
        # photo-like smooth gradients + noise, alpha mostly opaque
        let baseR = (x * 255) div w
        let baseG = (y * 255) div h
        let baseB = ((x + y) * 127) div (w + h)
        let n = r.rand(15)
        pix[i] = chr((baseR + n) and 0xff)
        pix[i + 1] = chr((baseG + n) and 0xff)
        pix[i + 2] = chr((baseB + n) and 0xff)
        pix[i + 3] = chr(255)
      elif kind == 1:
        # UI-like: large flat areas with some shapes and text-ish noise
        var v = 240
        if x > w div 8 and x < w * 7 div 8 and y > h div 8 and y < h * 7 div 8:
          if (x div 16 + y div 16) mod 5 == 0: v = 30
          elif x mod 37 == 0 or y mod 41 == 0: v = 120
          else: v = 200
        let n = if r.rand(10) == 0: 20 else: 0
        pix[i] = chr((v + n) and 0xff)
        pix[i + 1] = chr((v - 10 + n) and 0xff)
        pix[i + 2] = chr((v - 20 + n) and 0xff)
        pix[i + 3] = chr(255)
      else:
        # RGBA with varying alpha, colorful noise
        pix[i] = chr(r.rand(255))
        pix[i + 1] = chr(r.rand(255))
        pix[i + 2] = chr(r.rand(255))
        pix[i + 3] = chr(if (x + y) mod 17 == 0: 0 else: 255)
  discard savePNG(path, pix, LCT_RGBA, 8, w, h)

let dir = currentSourcePath().parentDir / "images"
createDir(dir)
makePng(dir / "photo_1024.png", 1024, 1024, 0)
makePng(dir / "ui_1024.png", 1024, 1024, 1)
makePng(dir / "noise_512.png", 512, 512, 2)
echo "generated benchmark images in ", dir
