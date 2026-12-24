"""Convert Xbox 360 UGX v4 records at the file boundary (HaloWarsDocs UGX.bt)."""

import struct
import zlib

from ..errors import UgxError
from ..formats.bdt import BDT_BE_SIGNATURE, BDT_LE_SIGNATURE, crc16_phoenix_update
from ..formats.ecf import EcfFile, UGX_FILE_ID, build_ecf_file
from ..formats.xbox_granny import convert_granny
from .data import CACHED_SIGNATURE_HW1_PC_BYTES
from .vertices import build_vertex_layout

__all__ = ('convert_ugx', 'XBOX_SIGNATURE')

XBOX_SIGNATURE = b'\xc2\x34\x00\x04'
_NULL = 0xFFFFFFFF


def _swap(data, offset, length, unit):
    if offset < 0 or offset + length > len(data) or length % unit:
        raise UgxError('Invalid Xbox UGX buffer range.')
    end = offset + length
    for i in range(unit // 2):
        a, b = slice(offset + i, end, unit), slice(offset + unit - i - 1, end, unit)
        data[a], data[b] = data[b], data[a]


def _materials(data, xbox):
    """The BDT offsets are 32-bit on both platforms. Swap shared values once."""
    if len(data) < 28 or data[0] != (BDT_LE_SIGNATURE if xbox else BDT_BE_SIGNATURE) or data[1] != 7 or data[3]:
        raise UgxError('Unsupported Xbox UGX material table.')
    src, dst = ('<', '>') if xbox else ('>', '<')
    size, nodes, entries, names, values = struct.unpack_from(src + '5I', data, 8)
    base = (28 + nodes + entries + names + 15) & ~15
    if nodes % 8 or entries % 8 or size != len(data) - 28 or (values and base + values > len(data)):
        raise UgxError('Invalid Xbox UGX material table bounds.')
    out = bytearray(data)
    out[0] = BDT_BE_SIGNATURE if xbox else BDT_LE_SIGNATURE
    _swap(out, 8, 20, 4)
    for pos in range(28, 28 + nodes, 8):
        _swap(out, pos, 6, 2)
    for pos in range(28 + nodes, 28 + nodes + entries, 8):
        value, _, flags = struct.unpack_from(src + 'IHH', data, pos)
        _swap(out, pos, 4, 4)
        _swap(out, pos + 4, 4, 2)
        if flags & 2 or (flags >> 2) & 7 == 0:
            continue
        length, unit = flags >> 9, 1 << ((flags >> 5) & 7)
        start = base + value
        if length == 127:
            if value < 4 or value > values:
                raise UgxError('Invalid Xbox BDT indirect length.')
            length = struct.unpack_from(src + 'I', data, start - 4)[0]
            out[start - 4 : start] = data[start - 4 : start][::-1]
        if unit > 1:
            if value + length > values or length % unit:
                raise UgxError('Invalid Xbox BDT numeric value.')
            for p in range(start, start + length, unit):
                out[p : p + unit] = data[p : p + unit][::-1]
    struct.pack_into(dst + 'I', out, 4, zlib.crc32(out[28:]))
    out[2] = 0
    crc = 0xFFFF
    for byte in out[:28]:
        crc = crc16_phoenix_update(crc, byte)
    out[2] = (~crc) & 255
    return bytes(out)


def _tree(data, xbox):
    """Culling nodes store byte offsets into the runtime array of nodes."""
    source, target = (72, 56) if xbox else (56, 72)
    order = '>' if data[:4] == bytes.fromhex('33440002') else '<'
    tree = bytearray(data)
    version, count = struct.unpack_from(order + 'II', tree)
    if version != 0x33440002 or count > (len(data) - 12) // 48:
        raise UgxError('Invalid UGX culling tree.')
    start = 8
    for _ in range(count):
        for pos in range(start + 24, start + 36, 4):
            ref = struct.unpack_from(order + 'I', tree, pos)[0]
            if ref != _NULL:
                if ref % source or ref // source >= count:
                    raise UgxError('Invalid UGX culling node reference.')
                struct.pack_into(order + 'I', tree, pos, ref // source * target)
        start += 48 + 4 * struct.unpack_from(order + 'I', tree, start + 40)[0]
    if start + 4 != len(tree) or tree[-4:] != tree[:4]:
        raise UgxError('Invalid UGX culling tree trailer.')
    if (order == '<') == xbox:
        _swap(tree, 0, len(tree), 4)
    return bytes(tree)


class _Cache:
    def __init__(self, data, vertices, xbox):
        self.data = data
        self.vertices = bytearray(vertices)
        self.xbox = xbox
        self.src, self.dst = ('<', '>') if xbox else ('>', '<')
        self.source_header = struct.Struct('<I4xQ' if xbox else '>II')
        self.target_header = struct.Struct('>II' if xbox else '<I4xQ')
        self.out = bytearray(208 if xbox else 160)
        self.strings = {}
        self.buffers = set()

    def reserve(self, size):
        if size > 4 * len(self.data) or len(self.out) + size > 8 * len(self.data) + 4096:
            raise UgxError('Invalid Xbox UGX cache size.')
        self.out.extend(bytes(-len(self.out) % 8))
        pos = len(self.out)
        self.out.extend(bytes(size))
        return pos

    def string(self, pos):
        if pos in (0, _NULL, 0xFFFFFFFFFFFFFFFF):
            return _NULL
        if pos not in self.strings:
            end = self.data.find(b'\0', pos)
            if end < 0:
                raise UgxError('Invalid Xbox UGX cache string.')
            self.strings[pos] = len(self.out)
            self.out.extend(self.data[pos : end + 1])
        return self.strings[pos]

    def array(self, a, b, src_size=4, dst_size=4, copy=None):
        count, start = self.source_header.unpack_from(self.data, a)
        if count and (not start or start + count * src_size > len(self.data)):
            raise UgxError('Invalid Xbox UGX cache array.')
        dest = self.reserve(count * dst_size) if count else _NULL
        self.target_header.pack_into(self.out, b, count, dest)
        if copy:
            for index in range(count):
                copy(start + index * src_size, dest + index * dst_size)
        elif count:
            self.out[dest : dest + count * dst_size] = self.data[start : start + count * src_size]
            _swap(self.out, dest, count * src_size, 4)

    def section(self, a, b):
        self.out[b : b + 40] = self.data[a : a + 40]
        _swap(self.out, b, 40, 4)
        self.array(a + 40, b + 40)
        off, size, stride, count = struct.unpack_from(self.src + '4I', self.data, a + 24)
        pack, decl = struct.unpack_from('<QQ' if self.xbox else '>II', self.data, a + (56 if self.xbox else 48))
        struct.pack_into(
            '>II' if self.xbox else '<QQ', self.out, b + (48 if self.xbox else 56), self.string(pack), self.string(decl)
        )
        types = struct.unpack_from(self.src + '17I', self.data, a + (72 if self.xbox else 56))
        struct.pack_into(self.dst + '17I', self.out, b + (56 if self.xbox else 72), *types)
        self.out[b + (124 if self.xbox else 144)] = self.data[a + (144 if self.xbox else 124)]
        if (off, size) in self.buffers:
            return
        self.buffers.add((off, size))
        order = decl if decl not in (0, _NULL, 0xFFFFFFFFFFFFFFFF) else pack
        layout = build_vertex_layout(self.data[order : self.data.index(0, order)].decode('ascii'), '', types)
        if (
            not stride
            or count * stride > size
            or off + size > len(self.vertices)
            or sum(v.size for v in layout) != stride
        ):
            raise UgxError('Invalid Xbox UGX vertex declaration or buffer.')
        for field in layout:
            unit = 2 if field.type_id in (7, 8, 10, 11, 12, 13, 16, 17, 18) else 4
            for j in range(0, field.size, unit):
                for i in range(unit // 2):
                    start = off + field.offset + j
                    stop = off + count * stride
                    x, y = slice(start + i, stop, stride), slice(start + unit - 1 - i, stop, stride)
                    self.vertices[x], self.vertices[y] = self.vertices[y], self.vertices[x]

    def bone(self, a, b):
        name = struct.unpack_from('<Q' if self.xbox else '>I', self.data, a)[0]
        struct.pack_into('>I' if self.xbox else '<Q', self.out, b, self.string(name))
        a += 8 if self.xbox else 4
        b += 4 if self.xbox else 8
        self.out[b : b + 68] = self.data[a : a + 68]
        _swap(self.out, b, 68, 4)

    def accessory(self, a, b):
        self.out[b : b + 8] = self.data[a : a + 8]
        _swap(self.out, b, 8, 4)
        self.array(a + 8, b + 8)

    def convert(self):
        if self.data[:4] != (CACHED_SIGNATURE_HW1_PC_BYTES if self.xbox else XBOX_SIGNATURE):
            raise UgxError('Xbox conversion requires a Halo Wars v4 model.')
        self.out[:60] = self.data[:60]
        _swap(self.out, 0, 48, 4)
        _swap(self.out, 48, 6, 2)
        for i, (pc, console, fn) in enumerate(
            (
                (152, 128, self.section),
                (80, 72, self.bone),
                (24, 16, self.accessory),
                (4, 4, None),
                (12, 12, None),
                (12, 12, None),
            )
        ):
            a, b = 64 + i * 16, 60 + i * 8
            if self.xbox:
                self.array(a, b, pc, console, fn)
            else:
                self.array(b, a, console, pc, fn)
        self.out.extend(bytes(-len(self.out) % 16))
        return bytes(self.out), bytes(self.vertices)


def convert_ugx(data, *, to_xbox=False):
    chunks = {k: c.data for k, c in EcfFile.parse(data).chunks.items()}
    try:
        cache = _Cache(chunks[0x700], chunks[0x702], to_xbox)
        chunks[0x700], chunks[0x702] = cache.convert()
        indices = bytearray(chunks[0x701])
        _swap(indices, 0, len(indices), 2)
        chunks[0x701] = bytes(indices)
        chunks[0x703] = convert_granny(chunks[0x703], to_xbox=to_xbox)
        chunks[0x704] = _materials(chunks[0x704], to_xbox)
        if 0x705 in chunks:
            chunks[0x705] = _tree(chunks[0x705], to_xbox)
    except (KeyError, struct.error, ValueError, IndexError) as exc:
        raise UgxError(f'Invalid Xbox UGX: {exc}') from exc
    return build_ecf_file(list(chunks.items()), UGX_FILE_ID)
