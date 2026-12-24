"""Xbox 360 DDX surfaces. DXTQ stores tiled BC data, other formats use raw DEFLATE."""

import struct
import zlib

try:
    import numpy as np
except ImportError:
    np = None

from ..errors import UgxError
from ..formats.ecf import EcfFile, build_ecf_file
from .compression import decode_compressed_to_rgba, encode_compressed_from_rgba
from .dds import downsample_rgba2x
from .dxtq import decode_dxtq
from .header import fourcc

__all__ = ('decode_surface', 'encode_surface', 'HEADER', 'TEXTURE', 'MEMORY')

HEADER = 0x1D8828C6ECAF45F2
TEXTURE = 0x46F1FD3F394348B8
MEMORY = 0x3F74B8E87D2B44BF
_BC = {
    4: 'DXT1',
    5: 'DXT3',
    6: 'DXT5',
    7: 'DXT5',
    8: 'DXT5',
    9: 'ATI2',
    12: 'DXT5',
    14: 'DXT1',
    15: 'DXT5',
    16: 'DXT5',
    17: 'ATI2',
    18: 'DXT5',
}


def _address(x, y, pitch, log):
    """Xenos 2D tile address in bytes. Pitch is measured in 32-element tiles."""
    macro = ((y >> 5) * pitch + (x >> 5)) << (log + 7)
    micro = ((x & 7) + ((y & 6) << 2)) << log
    offset = macro + ((micro & ~15) << 1) + (micro & 15) + ((y & 8) << (3 + log)) + ((y & 1) << 4)
    bank = ((x >> 3) + ((y & 8) >> 2)) & 3
    return ((offset & ~511) << 3) | ((offset & 448) << 2) | (offset & 63) | ((y & 16) << 7) | (bank << 6)


def _swap(data, size):
    out = bytearray(len(data))
    for i in range(size):
        out[i::size] = data[size - 1 - i :: size]
    return out


def _inflate(payload):
    if len(payload) < 12:
        raise UgxError('Truncated DDX memory header.')
    size, check = struct.unpack_from('<II', payload, 4)
    if size > 256 << 20 or len(payload) - 4 != int.from_bytes(payload[:4], 'big'):
        raise UgxError('Invalid DDX memory size.')
    try:
        stream = zlib.decompressobj(-15)
        result = stream.decompress(payload[12:], size + 1)
    except zlib.error as exc:
        raise UgxError('Invalid DDX DEFLATE data.') from exc
    if not stream.eof or len(result) != size or zlib.adler32(result) != check:
        raise UgxError('DDX memory size or checksum mismatch.')
    return result


class _Surface:
    def __init__(self, chunks, editing=False):
        header = chunks[HEADER].data
        if len(header) != 36 or zlib.adler32(header[12:]) != int.from_bytes(header[8:12], 'big'):
            raise UgxError('Invalid DDX header checksum.')
        self.w, self.h, self.mips, platform, self.fmt, resource = struct.unpack_from('>4BII', header, 16)
        self.faces = 6 if resource == 2 else 1
        if max(self.w, self.h) > 13 or self.mips > max(self.w, self.h) or resource > 2:
            raise UgxError('Invalid DDX dimensions or resource type.')
        self.width, self.height = 1 << self.w, 1 << self.h
        if self.fmt not in _BC and self.fmt not in (1, 2):
            raise UgxError(f'Unsupported Xbox DDX format {self.fmt}.')
        self.block = 4 if self.fmt in _BC else 1
        self.log = (3 if _BC.get(self.fmt) == 'DXT1' else 4) if self.block == 4 else 2
        self.unit = 1 << self.log
        if MEMORY not in chunks:
            raise UgxError('Missing Xbox DDX surface data.')
        payload = chunks[MEMORY].data
        if self.fmt >= 14:
            self.texture, self.memory = decode_dxtq(payload, self.fmt, mips=editing)
        elif platform == 1 and TEXTURE in chunks:
            self.texture = chunks[TEXTURE].data
            self.memory = _swap(_inflate(payload), 2 if self.block == 4 else 4)
        else:
            raise UgxError('Missing Xbox DDX texture header.')
        if len(self.texture) != 52 or not self.texture[28] & 128:
            raise UgxError('Expected a tiled Xbox 360 texture.')

    @classmethod
    def new(cls, width, height):
        if any(n <= 0 or n > 8192 or n & (n - 1) for n in (width, height)):
            raise UgxError('Xbox DDX dimensions must be powers of two up to 8192.')
        surface = cls.__new__(cls)
        surface.width, surface.height = width, height
        surface.w, surface.h = width.bit_length() - 1, height.bit_length() - 1
        surface.faces = surface.block = 1
        surface.log = surface.fmt = 2
        surface.unit = 4
        surface.mips = 0
        # Tiled A8B8G8R8 with a single level and 128-pixel pitch units.
        surface.texture = struct.pack(
            '>13I',
            3,
            1,
            0,
            0,
            0,
            0xFFFF0000,
            0xFFFF0000,
            0x80000002 | (((width + 127) // 128) << 24),
            0x86,
            (width - 1) | ((height - 1) << 13),
            0xD10,
            0,
            0x200,
        )
        surface.memory = bytearray(next(surface.levels())[3])
        return surface

    def levels(self):
        # The tail shares one GPU tile once either pixel dimension reaches 16.
        tail = max(0, min(self.w, self.h) - 4) if self.texture[50] & 8 else self.mips + 1
        start = 0
        for level in range(self.mips + 1):
            w, h = max(1, self.width >> level), max(1, self.height >> level)
            x = y = 0
            if level <= tail:
                pitch = (w + self.block * 32 - 1) // (self.block * 32)
                size = pitch * ((h + self.block * 32 - 1) // (self.block * 32)) * 1024 * self.unit
            if level >= tail:
                k = level - tail
                if k < 3:
                    y = 16 >> k
                else:
                    x = max(self.width, self.height) >> (tail + k - 2)
                if self.w <= self.h:
                    x, y = y, x
            yield w, h, start, size, pitch, x // self.block, y // self.block
            if level < tail:
                start += size * self.faces

    def transfer(self, level, face, encoded=None, compare=None):
        w, h, start, size, pitch, left, top = level
        cols, rows = (w + self.block - 1) // self.block, (h + self.block - 1) // self.block
        start += face * size
        if start + size > len(self.memory):
            raise UgxError('DDX surface extends beyond tiled storage.')
        linear = bytearray(cols * rows * self.unit) if encoded is None else encoded
        if np is not None and cols * rows >= 256 and (compare is None or not (w % 4 or h % 4)):
            # Treat each pixel or BC block as one unit. Bound the address grid
            # even for large uncompressed surfaces.
            dtype = np.dtype(f'V{self.unit}')
            tiled = np.frombuffer(self.memory, dtype, size // self.unit, start)
            flat = np.frombuffer(linear, dtype).reshape(rows, cols)
            x = np.arange(left, left + cols, dtype=np.int32)
            batch = max(1, 65536 // cols)
            for y in range(0, rows, batch):
                end = min(rows, y + batch)
                ys = np.arange(top + y, top + end, dtype=np.int32)[:, None]
                indices = _address(x, ys, pitch, self.log) >> self.log
                if indices.max() >= len(tiled):
                    raise UgxError('DDX tile address outside surface.')
                if encoded is None:
                    flat[y:end] = tiled[indices]
                elif compare is None:
                    tiled[indices] = flat[y:end]
                else:
                    # Only the base level needs to preserve untouched BC blocks.
                    before, after = (np.frombuffer(p, '<u4').reshape(h, w)[4 * y : 4 * end] for p in compare)
                    changed = (before != after).reshape(end - y, 4, cols, 4).any(axis=(1, 3))
                    tiled[indices[changed]] = flat[y:end][changed]
            return bytes(linear) if encoded is None else None
        cursor = 0
        for y in range(rows):
            for x in range(cols):
                pos = start + _address(x + left, y + top, pitch, self.log)
                if pos + self.unit > start + size:
                    raise UgxError('DDX tile address outside surface.')
                if encoded is None:
                    linear[cursor : cursor + self.unit] = self.memory[pos : pos + self.unit]
                elif compare is None or _block_changed(compare, x, y, w, h):
                    self.memory[pos : pos + self.unit] = linear[cursor : cursor + self.unit]
                cursor += self.unit
        if encoded is None:
            return bytes(linear)

    def decode(self):
        result = bytearray()
        level = next(self.levels())
        for face in range(self.faces):
            pixels = self.transfer(level, face)
            if self.block == 4:
                pixels = decode_compressed_to_rgba(pixels, self.width, self.height, fourcc(_BC[self.fmt]))
                if pixels is None:
                    raise UgxError('Invalid Xbox block texture.')
            elif self.fmt == 1:
                pixels = _bgra(pixels)
            result.extend(pixels)
        # Present all six cube faces in a vertical strip, in native face order.
        return self.width, self.height * self.faces, bytes(result)


def _block_changed(compare, x, y, width, height):
    # Avoid a second lossy compression pass on untouched BC blocks.
    before, after = compare
    for row in range(y * 4, min(y * 4 + 4, height)):
        start = (row * width + x * 4) * 4
        stop = start + min(4, width - x * 4) * 4
        if before[start:stop] != after[start:stop]:
            return True
    return False


def _bgra(data):
    out = bytearray(data)
    out[0::4], out[2::4] = data[2::4], data[0::4]
    return out


def decode_surface(chunks):
    return _Surface(chunks).decode()


def encode_surface(original, width, height, rgba):
    """Write tiled GPU data, keeping the source format's BC channels and mip count."""
    chunks = EcfFile.parse(original).chunks if original else {}
    if chunks:
        surface = _Surface(chunks, editing=True)
        if (width, height) != (surface.width, surface.height * surface.faces):
            raise UgxError('Xbox DDX edits must preserve the original dimensions.')
        surface.memory = bytearray(surface.memory)
        header = bytearray(chunks[HEADER].data)
    else:
        surface = _Surface.new(width, height)
        header = bytearray(
            struct.pack('>IIIHH4BIIIf', 0xDDBB7738, 36, 0, 7, 6, surface.w, surface.h, 0, 1, 2, 0, 1, 1.0)
        )
    if len(rgba) != width * height * 4:
        raise UgxError('Invalid Xbox DDX pixel count.')
    face_size = width * surface.height * 4
    previous = surface.decode()[2] if surface.block == 4 or surface.faces > 1 else None
    for face in range(surface.faces):
        region = slice(face * face_size, (face + 1) * face_size)
        pixels = rgba[region]
        before = previous[region] if previous else None
        if pixels == before:
            continue
        for index, level in enumerate(surface.levels()):
            w, h = level[:2]
            if surface.block == 4:
                encoded = encode_compressed_from_rgba(pixels, w, h, fourcc(_BC[surface.fmt]))
            else:
                encoded = _bgra(pixels) if surface.fmt == 1 else pixels
            compare = (before, pixels) if index == 0 and surface.block == 4 else None
            surface.transfer(level, face, encoded, compare)
            if index < surface.mips:
                _, _, pixels = downsample_rgba2x(pixels, w, h)

    # DXTQ is a transport codec. Edited maps use the equivalent native DDX format.
    fmt = {14: 4, 15: 6, 16: 12, 17: 9, 18: 8}.get(surface.fmt, surface.fmt)
    struct.pack_into('>BI', header, 19, 1, fmt)
    struct.pack_into('>I', header, 8, zlib.adler32(header[12:]))
    raw = _swap(surface.memory, 2 if surface.block == 4 else 4)
    packed = struct.pack('<II', len(raw), zlib.adler32(raw)) + zlib.compress(raw, wbits=-15)
    payload = struct.pack('>I', len(packed)) + packed
    items = [(HEADER, header), (TEXTURE, surface.texture), (MEMORY, payload)]
    items.extend((key, chunk.data) for key, chunk in chunks.items() if key not in (HEADER, TEXTURE, MEMORY))
    layout = {TEXTURE: (4, 0), MEMORY: (4, 0), 0x714BFE00: (2, 8)}
    return build_ecf_file(items, 0x13CF5D01, layout=layout)
