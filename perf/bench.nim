import std/[algorithm, monotimes, os, strutils, times]
import zopflipng

let perfDir = currentSourcePath().parentDir
let imagesDir = perfDir / "images"
let outDir = perfDir / "out"
if not dirExists(imagesDir):
  echo "No benchmark images found in ", imagesDir, ". Run: nim c -r perf/mkpng.nim"
  quit(QuitFailure)
createDir(outDir)

var files: seq[string]
for kind, path in walkDir(imagesDir):
  if kind == pcFile and path.endsWith(".png"):
    files.add path
files.sort()

for src in files:
  let name = extractFilename(src)
  let dst = outDir / name
  let t0 = getMonoTime()
  optimizePNG(src, dst)
  let t1 = getMonoTime()
  echo name, " in=", getFileSize(src), " out=", getFileSize(dst),
       " ms=", (t1 - t0).inMilliseconds
