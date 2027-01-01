# Adapted from nimPNG (https://github.com/guzba/nimPNG), MIT License,
# Copyright (c) 2015-2016 Andri Lim. See nimPNG.nim for the full license text.
#
## SIMD accelerated deflate compressor.
##
## Included after nimPNG/nimz in zopflipng.nim. It reuses nimz' Huffman,
## bitstream and hash-chain implementation, but swaps the byte-by-byte LZ77
## match/zero scanning loops for the SIMD kernels from zsimd.

{.push checks: off.}

proc nzAdler32Fast(adler: uint32, data: string): uint32 =
  if data.len == 0: return adler
  result = zfAdler32(adler, cast[pointer](unsafeAddr data[0]), cint(data.len))


type
  FastBitWriter = object
    data: string
    bitPos: int

  FastHuffTable = object
    codes: array[288, uint16]
    lens: array[288, uint8]

proc growFastWriter(w: var FastBitWriter; need: int) {.inline.} =
  if need > w.data.len:
    let oldLen = w.data.len
    let newLen = max(need, oldLen + 4096)
    w.data.setLen(newLen)
    zeroMem(addr w.data[oldLen], newLen - oldLen)

proc putBitsFast(w: var FastBitWriter; value: uint32; nbits: int) {.inline.} =
  if nbits <= 0: return
  let need = (w.bitPos + nbits + 7) shr 3
  if need > w.data.len: growFastWriter(w, need)
  let dst = cast[ptr UncheckedArray[uint8]](addr w.data[0])
  let pos = w.bitPos shr 3
  let shift = w.bitPos and 7
  let totalBits = shift + nbits
  let v = uint64(value) shl shift
  if shift == 0:
    dst[pos] = uint8(v and 0xFF'u64)
  else:
    dst[pos] = uint8((uint32(dst[pos]) and ((1'u32 shl shift) - 1'u32)) or
                     (v and 0xFF'u64))
  if totalBits > 8:
    dst[pos + 1] = uint8((v shr 8) and 0xFF'u64)
  if totalBits > 16:
    dst[pos + 2] = uint8((v shr 16) and 0xFF'u64)
  w.bitPos += nbits

proc buildFastHuff(tree: HuffmanTree): FastHuffTable =
  for i in 0..<tree.numcodes:
    let n = tree.lengths[i]
    var code = tree.tree1d[i]
    var rev = 0'u16
    for b in 0..<n:
      rev = (rev shl 1) or uint16(code and 1)
      code = code shr 1
    result.codes[i] = rev
    result.lens[i] = uint8(n)

proc putHuffmanFast(w: var FastBitWriter; t: FastHuffTable; val: int) {.inline.} =
  w.putBitsFast(uint32(t.codes[val]), int(t.lens[val]))

proc writeLZ77Fast(w: var FastBitWriter; input: ptr UncheckedArray[uint16];
                   n: int; treeLl, treeD: FastHuffTable) =
  var byteIdx = w.bitPos shr 3
  var accBits = w.bitPos and 7
  var acc: uint64 = 0
  var dst: ptr UncheckedArray[uint8] = nil
  if w.data.len > 0:
    dst = cast[ptr UncheckedArray[uint8]](addr w.data[0])
  if accBits != 0:
    acc = uint64(dst[byteIdx]) and ((1'u64 shl accBits) - 1'u64)

  template appendBits(value: uint32; nbits: int) =
    if nbits > 0:
      acc = acc or (uint64(value) shl accBits)
      accBits += nbits

  template flushBits() =
    while accBits >= 8:
      dst[byteIdx] = uint8(acc and 0xFF'u64)
      inc byteIdx
      acc = acc shr 8
      accBits -= 8

  var i = 0
  while i < n:
    if byteIdx + 8 > w.data.len:
      growFastWriter(w, byteIdx + 16)
      dst = cast[ptr UncheckedArray[uint8]](addr w.data[0])
    let val = int(input[i])
    appendBits(uint32(treeLl.codes[val]), int(treeLl.lens[val]))
    flushBits()
    if val > 256:
      let lengthIndex = val - FIRST_LENGTH_CODE_INDEX
      let nLengthExtra = LENGTHEXTRA[lengthIndex]
      let lengthExtra = int(input[i + 1])
      let distanceCode = int(input[i + 2])
      let nDistanceExtra = DISTANCEEXTRA[distanceCode]
      let distanceExtra = int(input[i + 3])
      inc i, 3
      appendBits(uint32(lengthExtra), nLengthExtra)
      appendBits(uint32(treeD.codes[distanceCode]), int(treeD.lens[distanceCode]))
      appendBits(uint32(distanceExtra), nDistanceExtra)
      flushBits()
    inc i

  if accBits != 0:
    if dst == nil or byteIdx >= w.data.len:
      growFastWriter(w, byteIdx + 1)
      dst = cast[ptr UncheckedArray[uint8]](addr w.data[0])
    dst[byteIdx] = uint8(acc and 0xFF'u64)
  w.bitPos = (byteIdx shl 3) + accBits

proc finishFastWriter(w: var FastBitWriter; s: var BitStream) {.inline.} =
  let bytes = (w.bitPos + 7) shr 3
  if bytes < w.data.len: w.data.setLen(bytes)
  s.data = move(w.data)
  s.bitpointer = w.bitPos

type
  FastHash = object
    head: seq[int16]
    chain: seq[int16]
    val: seq[uint16]
    headz: seq[int16]
    chainz: seq[int16]
    zeros: seq[uint16]

proc initFastHash(windowSize: int): FastHash =
  result.head = newSeq[int16](HASH_NUM_VALUES)
  let hp = cast[ptr UncheckedArray[int16]](addr result.head[0])
  for i in 0..<HASH_NUM_VALUES: hp[i] = -1'i16
  result.chain = newSeq[int16](windowSize)
  result.chainz = newSeq[int16](windowSize)
  let cp = cast[ptr UncheckedArray[int16]](addr result.chain[0])
  let czp = cast[ptr UncheckedArray[int16]](addr result.chainz[0])
  for i in 0..<windowSize:
    cp[i] = int16(i)
    czp[i] = int16(i)
  result.val = newSeq[uint16](windowSize)
  result.zeros = newSeq[uint16](windowSize)
  result.headz = newSeq[int16](MAX_SUPPORTED_DEFLATE_LENGTH + 1)
  let hzp = cast[ptr UncheckedArray[int16]](addr result.headz[0])
  for i in 0..MAX_SUPPORTED_DEFLATE_LENGTH: hzp[i] = -1'i16

proc encodeLZ77Fast(nz: nzStream, hash: var FastHash, inpos, insize: int;
                    outBuf: ptr UncheckedArray[uint16]): int =
  #for large window lengths, assume the user wants no compression loss.
  #Otherwise, max hash chain length speedup.
  let windowSize = nz.windowsize
  if (windowSize == 0) or (windowSize > 32768):
    raise NZFatal("windowsize smaller/larger than allowed")
  if (windowSize and (windowSize - 1)) != 0:
    raise NZFatal("must be power of two")

  let sourceSize = insize - inpos
  if sourceSize <= 0: return 0

  let data = cast[pointer](cast[uint](unsafeAddr nz.data[0]))
  let head = cast[pointer](cast[uint](unsafeAddr hash.head[0]))
  let chain = cast[pointer](cast[uint](unsafeAddr hash.chain[0]))
  let val = cast[pointer](cast[uint](unsafeAddr hash.val[0]))
  let headz = cast[pointer](cast[uint](unsafeAddr hash.headz[0]))
  let chainz = cast[pointer](cast[uint](unsafeAddr hash.chainz[0]))
  let zeros = cast[pointer](cast[uint](unsafeAddr hash.zeros[0]))

  var outLen: cint = 0
  let err = int(zfEncodeLZ77(
    data, cint(inpos), cint(insize), cint(windowSize),
    cint(nz.minmatch), cint(nz.nicematch), cint(ord(nz.lazymatching)),
    head, chain, val, headz, chainz, zeros,
    cast[pointer](outBuf), addr outLen))
  if err == -1:
    raise NZFatal("windowsize smaller/larger than allowed")
  elif err == -2:
    raise NZFatal("lazy matching at pos 0 is impossible")
  elif err == -3:
    raise NZFatal("too big (or overflown negative) offset")
  result = int(outLen)

proc deflateDynamicFast(nz: nzStream, hash: var FastHash, datapos, dataend: int,
                        final: bool; lz77: ptr UncheckedArray[uint16]) =
  #A block is compressed as follows: The PNG data is lz77 encoded, resulting in
  #literal bytes and length/distance pairs. This is then huffman compressed with
  #two huffman trees. One huffman tree is used for the lit and len values ("ll"),
  #another huffman tree is used for the dist values ("d"). These two trees are
  #stored using their code lengths, and to compress even more these code lengths
  #are also run-length encoded and huffman compressed. This gives a huffman tree
  #of code lengths "cl". The code lenghts used to describe this third tree are
  #the code length code lengths ("clcl").

  #The lz77 encoded data, represented with integers
  #since there will also be length and distance codes in it

  var
    tree_ll: HuffmanTree #tree for lit,len values
    tree_d: HuffmanTree #tree for distance codes
    tree_cl: HuffmanTree #tree for encoding the code lengths representing tree_ll and tree_d

    frequencies_cl: seq[int] #frequency of code length codes
    bitlen_lld: seq[int]     #lit,len,dist code lenghts (int bits), literally (without repeat codes).
    bitlen_lld_e: seq[int]   #bitlen_lld encoded with repeat codes (this is a rudemtary run length compression)
    #bitlen_cl is the code length code lengths ("clcl"). The bit lengths of codes to represent tree_cl
    #(these are written as is in the file, it would be crazy to compress these using yet another huffman
    #tree that needs to be represented by yet another set of code lengths)
    bitlen_cl: seq[int]
    datasize = dataend - datapos

  #Due to the huffman compression of huffman tree representations ("two levels"), there are some anologies:
  #bitlen_lld is to tree_cl what data is to tree_ll and tree_d.
  #bitlen_lld_e is to bitlen_lld what lz77_encoded is to data.
  #bitlen_cl is to bitlen_lld_e what bitlen_lld is to lz77_encoded.

  var lzLen: int
  if nz.use_lz77:
    lzLen = nz.encodeLZ77Fast(hash, datapos, dataend, lz77)
  else:
    #no LZ77, but still will be Huffman compressed
    lzLen = datasize
    for i in 0..<datasize: lz77[i] = uint16(ord(nz.data[datapos + i]))

  var frequencies_ll = newSeq[int](286) #frequency of lit,len codes
  var frequencies_d = newSeq[int](30) #frequency of dist codes

  #Count the frequencies of lit, len and dist codes
  var i = 0
  while i < lzLen:
    let symbol = int(lz77[i])
    inc frequencies_ll[symbol]
    if symbol > 256:
      let dist = int(lz77[i + 2])
      inc frequencies_d[dist]
      inc(i, 3)
    inc i

  frequencies_ll[256] = 1 #there will be exactly 1 end code, at the end of the block

  #Make both huffman trees, one for the lit and len codes, one for the dist codes
  HuffmanTree_makeFromFrequencies(tree_ll, frequencies_ll, 257, 15)

  #2, not 1, is chosen for mincodes: some buggy PNG decoders require at least 2 symbols in the dist tree
  HuffmanTree_makeFromFrequencies(tree_d, frequencies_d, 2, 15)

  var numcodes_ll = min(tree_ll.numcodes, 286)
  var numcodes_d  = min(tree_d.numcodes, 30)

  #store the code lengths of both generated trees in bitlen_lld
  bitlen_lld = newSeq[int](numcodes_ll + numcodes_d)
  for i in 0..numcodes_ll-1: bitlen_lld[i] = HuffmanTree_getLength(tree_ll, i)
  for i in 0..numcodes_d-1: bitlen_lld[i+numcodes_ll] = HuffmanTree_getLength(tree_d, i)

  #run-length compress bitlen_ldd into bitlen_lld_e by using repeat codes 16 (copy length 3-6 times),
  #17 (3-10 zeroes), 18 (11-138 zeroes)
  i = 0
  bitlen_lld_e = @[]
  while i < bitlen_lld.len:
    var j = 0 #amount of repetitions
    while(i + j + 1 < bitlen_lld.len) and (bitlen_lld[i + j + 1] == bitlen_lld[i]): inc j

    if (bitlen_lld[i] == 0) and (j >= 2): #repeat code for zeroes
      inc j #include the first zero
      if j <= 10: #repeat code 17 supports max 10 zeroes
        bitlen_lld_e.add 17
        bitlen_lld_e.add(j - 3)
      else: #repeat code 18 supports max 138 zeroes
        if j > 138: j = 138
        bitlen_lld_e.add 18
        bitlen_lld_e.add(j - 11)
      i += (j - 1)
    elif j >= 3: #repeat code for value other than zero
      var num  = j div 6
      var rest = j mod 6
      bitlen_lld_e.add bitlen_lld[i]
      for k in 0..num-1:
        bitlen_lld_e.add 16
        bitlen_lld_e.add(6 - 3)
      if rest >= 3:
        bitlen_lld_e.add 16
        bitlen_lld_e.add(rest - 3)
      else: j -= rest
      i += j
    else: #too short to benefit from repeat code
      bitlen_lld_e.add bitlen_lld[i]
    inc i

  #generate tree_cl, the huffmantree of huffmantrees
  frequencies_cl = newSeq[int](NUM_CODE_LENGTH_CODES)
  i = 0
  while i < bitlen_lld_e.len:
    inc frequencies_cl[bitlen_lld_e[i]]
    #after a repeat code come the bits that specify the number of repetitions,
    #those don't need to be in the frequencies_cl calculation
    if bitlen_lld_e[i] >= 16: inc i
    inc i

  HuffmanTree_makeFromFrequencies(tree_cl, frequencies_cl, frequencies_cl.len, 7)

  bitlen_cl = newSeq[int](tree_cl.numcodes)
  for i in 0..tree_cl.numcodes-1:
    #lenghts of code length tree is in the order as specified by deflate*/
    bitlen_cl[i] = HuffmanTree_getLength(tree_cl, CLCL_ORDER[i])

  while(bitlen_cl[bitlen_cl.high] == 0) and (bitlen_cl.len > 4):
    #remove zeros at the end, but minimum size must be 4
    bitlen_cl.setLen(bitlen_cl.high)

  #Write everything into the output
  #After the BFINAL and BTYPE, the dynamic block consists out of the following:
  #- 5 bits HLIT, 5 bits HDIST, 4 bits HCLEN
  #- (HCLEN+4)*3 bits code lengths of code length alphabet
  #- HLIT + 257 code lenghts of lit/length alphabet (encoded using the code length
  #  alphabet, + possible repetition codes 16, 17, 18)
  #- HDIST + 1 code lengths of distance alphabet (encoded using the code length
  #  alphabet, + possible repetition codes 16, 17, 18)
  #- compressed data
  #- 256 (end code)

  #Write block type and dynamic header using the packed bit writer.
  let fastLl = buildFastHuff(tree_ll)
  let fastD = buildFastHuff(tree_d)
  let fastCl = buildFastHuff(tree_cl)

  var HLIT  = (numcodes_ll - 257)
  var HDIST = (numcodes_d - 1)
  var HCLEN = bitlen_cl.len - 4

  #trim zeroes for HCLEN. HLIT and HDIST were already trimmed at tree creation
  while(bitlen_cl[HCLEN + 4 - 1] == 0) and (HCLEN > 0): dec HCLEN

  var bw = FastBitWriter(data: move(nz.bits.data), bitPos: nz.bits.bitpointer)
  bw.putBitsFast(uint32(if final: 1 else: 0) or (2'u32 shl 1), 3)
  bw.putBitsFast(uint32(HLIT), 5)
  bw.putBitsFast(uint32(HDIST), 5)
  bw.putBitsFast(uint32(HCLEN), 4)

  #write the code lenghts of the code length alphabet
  for i in 0..HCLEN + 4 - 1:
    bw.putBitsFast(uint32(bitlen_cl[i]), 3)

  #write the lenghts of the lit/len AND the dist alphabet
  i = 0
  while i < bitlen_lld_e.len:
    let sym = bitlen_lld_e[i]
    bw.putHuffmanFast(fastCl, sym)
    #extra bits of repeat codes
    if sym == 16:
      inc i
      bw.putBitsFast(uint32(bitlen_lld_e[i]), 2)
    elif sym == 17:
      inc i
      bw.putBitsFast(uint32(bitlen_lld_e[i]), 3)
    elif sym == 18:
      inc i
      bw.putBitsFast(uint32(bitlen_lld_e[i]), 7)
    inc i

  #write the compressed data symbols
  writeLZ77Fast(bw, lz77, lzLen, fastLl, fastD)

  if HuffmanTree_getLength(tree_ll, 256) == 0:
    raise NZFatal("the length of the end code 256 must be larger than 0")

  #write the end code
  bw.putHuffmanFast(fastLl, 256)
  finishFastWriter(bw, nz.bits)


proc deflateFixedFast(nz: nzStream, hash: var FastHash, datapos, dataend: int,
                      final: bool; lz77: ptr UncheckedArray[uint16]) =
  var tree_ll: HuffmanTree
  var tree_d: HuffmanTree
  generateFixedLitLenTree(tree_ll)
  generateFixedDistanceTree(tree_d)
  let fastLl = buildFastHuff(tree_ll)
  let fastD = buildFastHuff(tree_d)

  var bw = FastBitWriter(data: move(nz.bits.data), bitPos: nz.bits.bitpointer)
  bw.putBitsFast(uint32(if final: 1 else: 0) or (1'u32 shl 1), 3)
  if nz.use_lz77:
    let lzLen = nz.encodeLZ77Fast(hash, datapos, dataend, lz77)
    writeLZ77Fast(bw, lz77, lzLen, fastLl, fastD)
  else:
    for i in datapos..dataend-1:
      bw.putHuffmanFast(fastLl, ord(nz.data[i]))
  bw.putHuffmanFast(fastLl, 256)
  finishFastWriter(bw, nz.bits)

proc nzDeflateFast(nz: nzStream) =
  var hash = initFastHash(nz.windowsize)
  var blocksize = 0
  var insize = nz.data.len

  if nz.btype == nzNoCompression:
    nz.deflateNoCompression
    return
  elif nz.btype == nzFixed: blocksize = insize
  else: blocksize = max(insize div 8 + 8, 65535) # deflateDynamic

  var numdeflateblocks = (insize + blocksize - 1) div blocksize
  if numdeflateblocks == 0: numdeflateblocks = 1
  var lz77 = newSeq[uint16](blocksize + (blocksize shr 1) + 64)
  let lzPtr = cast[ptr UncheckedArray[uint16]](cast[uint](unsafeAddr lz77[0]))

  for i in 0..numdeflateblocks-1:
    let final = (i == numdeflateblocks - 1)
    let datapos = i * blocksize
    let dataend = min(datapos + blocksize, insize)

    if nz.btype == nzFixed: nz.deflateFixedFast(hash, datapos, dataend, final, lzPtr)
    elif nz.btype == nzDynamic: nz.deflateDynamicFast(hash, datapos, dataend, final, lzPtr)


proc zlibCompressFast(nz: nzStream): string =
  #zlib data: 1 byte CMF (CM+CINFO),
  #1 byte FLG, deflate data,
  #4 byte ADLER32 checksum of the Decompressed data

  let
    CMF = 120 #0b01111000: CM 8, CINFO 7. With CINFO 7, any window size up to 32768 can be used.
    FLEVEL = 0
    FDICT = 0
  var
    CMFFLG = 256 * CMF + FDICT * 32 + FLEVEL * 64
    FCHECK = 31 - CMFFLG mod 31

  CMFFLG += FCHECK

  nz.bits.data.add chr(CMFFLG div 256)
  nz.bits.data.add chr(CMFFLG mod 256)
  nz.bits.bitpointer += 16

  nz.nzDeflateFast
  nz.bits.add32bitInt nzAdler32Fast(1, nz.data)
  result = nz.nzGetResult

{.pop.}
