# Package

version       = "0.1.11"
author        = "bung87"
description   = "zopflipng-like png optimization"
license       = "MIT"
srcDir        = "src"
skipDirs      = @["tests"]


# Dependencies

requires "nim >= 1.6.0"
requires "nimPNG >= 0.3.6"
requires "taskpools >= 0.1.0"

task test, "Run tests with Testament":
  exec "testament --print pattern \"tests/test*.nim\""
