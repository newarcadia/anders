"""Decode the Xbox DXTQ v3 block dictionaries and tiled index streams."""

import struct
from ..errors import UgxError
from ..formats.ecf import EcfFile

__all__ = ('decode_dxtq',)


class _Bits:
    """Little-endian bit fields with canonical, MSB-first Huffman codes."""

    def __init__(self, data):
        self.end = len(data) * 8
        self.data = data + bytes(3)
        self.pos = 0

    def take(self, width):
        pos = self.pos
        self.pos += width
        if self.pos > self.end:
            raise UgxError('Truncated DXTQ stream.')
        word = struct.unpack_from('<I', self.data, pos >> 3)[0]
        return (word >> (pos & 7)) & ((1 << width) - 1)

    def omega(self):
        value = 1
        while self.take(1):
            if value > 24:
                raise UgxError('Invalid DXTQ run length.')
            width = value
            value = 1
            for _ in range(width):
                value = value * 2 + self.take(1)
        return value - 1

    def table(self):
        count = self.take(self.take(4))
        order = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)
        codes = [0] * 19
        for symbol in order[: self.take(4) + 4]:
            codes[symbol] = self.take(3)
        decoder = _Huffman(codes)
        lengths = []
        while len(lengths) < count:
            symbol = decoder.read(self)
            if symbol < 16:
                lengths.append(symbol)
            else:
                value = lengths[-1] if symbol == 16 and lengths else 0
                repeat = self.take((2, 3, 7)[symbol - 16]) + (11 if symbol == 18 else 3)
                lengths.extend([value] * repeat)
        if len(lengths) != count:
            raise UgxError('Invalid DXTQ code lengths.')
        return _Huffman(lengths)


class _Huffman:
    def __init__(self, lengths):
        self.width = max(lengths, default=0)
        if not self.width:
            raise UgxError('Empty DXTQ Huffman table.')
        self.lookup = [None] * (1 << self.width)
        code = 0
        for width in range(1, self.width + 1):
            code <<= 1
            for symbol, length in enumerate(lengths):
                if length != width:
                    continue
                if code >= 1 << width:
                    raise UgxError('Oversubscribed DXTQ Huffman table.')
                key = int(f'{code:0{width}b}'[::-1], 2)
                self.lookup[key :: 1 << width] = [(symbol, width)] * (1 << (self.width - width))
                code += 1

    def read(self, stream):
        pos = stream.pos
        word = struct.unpack_from('<I', stream.data, pos >> 3)[0]
        entry = self.lookup[(word >> (pos & 7)) & (len(self.lookup) - 1)]
        if entry is None or pos + entry[1] > stream.end:
            raise UgxError('Invalid DXTQ Huffman symbol.')
        stream.pos += entry[1]
        return entry[0]


def _palette(kind, stream, count):
    first = stream.table()
    if kind == 0:
        second = stream.table()
        rgb = [0] * 6
        for _ in range(count):
            for i in range(6):
                green = i % 3 == 1
                rgb[i] += (first if green else second).read(stream) - (63 if green else 31)
            r, g, b, x, y, z = rgb
            yield struct.pack('<HH', (x << 11) | (y << 5) | z, (r << 11) | (g << 5) | b)
    elif kind == 2:
        low = high = 0
        for _ in range(count):
            low += first.read(stream) - 255
            high += first.read(stream) - 255
            yield bytes((high, low))
    else:
        selectors = bytearray(4 if kind == 1 else 6)
        for _ in range(count):
            for i in range(len(selectors)):
                selectors[i] ^= first.read(stream)
            yield bytes(selectors)


def _segment(stream, count, tables, palettes, channels):
    out = bytearray()
    last = b''.join(palettes[i][0] + palettes[i + 1][0] for i in channels)
    while count:
        symbol = tables[channels[0]].read(stream)
        run = 1
        if symbol == 1:
            run = stream.omega() + 2
        elif symbol >= 2:
            block = bytearray()
            for channel, i in enumerate(channels):
                endpoint = symbol if not channel else tables[i].read(stream)
                if endpoint < 2:
                    raise UgxError('Invalid secondary DXTQ endpoint.')
                pair = palettes[i][endpoint - 2] + palettes[i + 1][tables[i + 1].read(stream)]
                if i == 2 and channels[0] == 0:
                    block[:0] = pair
                else:
                    block.extend(pair)
            last = bytes(block)
        if run > count:
            raise UgxError('DXTQ run exceeds block count.')
        out.extend(last * run)
        count -= run
    return bytes(out)


def decode_dxtq(data, fmt, *, mips=False):
    """Return the D3D texture header and tiled BC blocks in little-endian order."""
    try:
        ecf = EcfFile.parse(data)
        header, memory = ecf.chunks[0].data, ecf.chunks[1].data
        if ecf.file_id != 0x1234997E or header[:2] != b'\xed\x03' or len(header) < 84:
            raise UgxError('Unsupported DXTQ container or version.')
        channels = {14: (0,), 15: (0, 2), 16: (0, 2), 17: (2, 2), 18: (0, 2)}[fmt]
        palettes, tables = {}, {}
        _, start, size = struct.unpack_from('>3I', header, 48)
        codes = _Bits(memory[start : start + size])
        for i in range(4):
            start, count, size = struct.unpack_from('>IHH', header, 12 + i * 8)
            if count:
                palettes[i] = list(_palette(i, _Bits(memory[start : start + size]), count))
                tables[i] = codes.table()
        blocks = []
        for pos in (60, 72) if mips else (60,):
            count, start, size = struct.unpack_from('>3I', header, pos)
            if count > 4194304 or start + size > len(memory):
                raise UgxError('Invalid DXTQ segment range.')
            blocks.append(_segment(_Bits(memory[start : start + size]), count, tables, palettes, channels))
        return memory[:52], b''.join(blocks)
    except (ValueError, KeyError, IndexError, struct.error) as exc:
        raise UgxError(f'Invalid DXTQ stream: {exc}') from exc
