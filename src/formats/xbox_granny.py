"""Transcode Xbox 360 Granny graphs to and from Anders' native in-memory layout."""

import struct
from ..errors import UgxError
from .granny import GRX_SCHEMA_DEFS, GrxWriter, grx_primitive_size
from .granny_layout import validate_granny_layout

__all__ = ('is_xbox_granny', 'convert_granny')


def is_xbox_granny(data):
    if len(data) < 92:
        return False
    offset = struct.unpack_from('>I', data, 8)[0]
    return 92 <= offset < len(data) and data[offset : offset + 7] == b'gr2ugx\0'


class _Graph:
    """Follow typed references, sharing targets and retaining unknown extended data."""

    def __init__(self, data, to_xbox):
        self.data = data
        self.src, self.dst = (8, 4) if to_xbox else (4, 8)
        self.read = struct.Struct('<Q' if to_xbox else '>I')
        self.write = struct.Struct('>I' if to_xbox else '<Q')
        self.order = '<' if to_xbox else '>'
        self.writer = GrxWriter()
        self.out = self.writer.data
        self.targets = {}
        self.schemas = {}
        self.sizes = {}
        self.pending = []

    def check(self, pos, size):
        if pos < 0 or size < 0 or pos + size > len(self.data):
            raise UgxError(f'Granny reference outside input at {pos:#x} ({size} bytes).')

    def reserve(self, size):
        if len(self.out) + size > 16 * len(self.data) + 4096:
            raise UgxError('Invalid Granny graph expansion.')
        return self.writer.reserve(size)

    def number(self, pos):
        self.check(pos, 4)
        return struct.unpack_from(self.order + 'I', self.data, pos)[0]

    def pointer(self, pos):
        self.check(pos, self.src)
        return self.read.unpack_from(self.data, pos)[0]

    def string(self, pos):
        if not pos:
            return 0
        key = ('string', pos)
        if key not in self.targets:
            end = self.data.find(b'\0', pos)
            if end < 0:
                raise UgxError('Unterminated Granny string.')
            self.targets[key] = self.reserve(end + 1 - pos)
            self.out[self.targets[key] :] = self.data[pos : end + 1]
        return self.targets[key]

    def members(self, schema):
        if isinstance(schema, str):
            return GRX_SCHEMA_DEFS[schema]
        if schema not in self.schemas:
            fields = []
            cursor = schema
            while self.number(cursor):
                self.check(cursor, 20 + 3 * self.src)
                fields.append(
                    (
                        self.number(cursor),
                        '',
                        self.pointer(cursor + 4 + self.src),
                        self.number(cursor + 4 + 2 * self.src),
                    )
                )
                cursor += 20 + 3 * self.src
            self.schemas[schema] = fields
        return self.schemas[schema]

    def definition(self, pos):
        if not pos:
            return 0
        key = ('type', pos)
        if key not in self.targets:
            count = len(self.members(pos))
            self.targets[key] = self.reserve((count + 1) * (20 + 3 * self.dst))
            self.pending.append(('type', pos, self.targets[key], count))
        return self.targets[key]

    def copy_type(self, a, b, count):
        for _ in range(count):
            self.out[b : b + 4] = self.data[a : a + 4][::-1]
            self.write.pack_into(self.out, b + 4, self.string(self.pointer(a + 4)))
            self.write.pack_into(self.out, b + 4 + self.dst, self.definition(self.pointer(a + 4 + self.src)))
            for i in range(4):
                x, y = a + 4 + 2 * self.src + 4 * i, b + 4 + 2 * self.dst + 4 * i
                self.out[y : y + 4] = self.data[x : x + 4][::-1]
            a += 20 + 3 * self.src
            b += 20 + 3 * self.dst

    def common_fields(self, schema):
        fields = self.members(schema)
        tail = {'Skeleton': 1, 'Model': 1, 'Animation': 3}.get(schema, 0)
        return fields[:-tail] if tail else fields

    def size(self, schema, ptr):
        key = schema, ptr
        if key not in self.sizes:
            self.sizes[key] = 0
            total = 4 if schema == 'TrackGroup' and ptr == 4 else 0
            fields = self.common_fields(schema) if ptr == 4 else self.members(schema)
            for kind, _, ref, width in fields:
                size = (
                    self.size(ref, ptr)
                    if kind == 1
                    else {
                        2: ptr,
                        3: 4 + ptr,
                        4: 4 + ptr,
                        5: 2 * ptr,
                        7: 4 + 2 * ptr,
                        8: ptr,
                        9: 68,
                        22: ptr,
                    }.get(kind, grx_primitive_size(kind))
                )
                if not size or width > 65536:
                    raise UgxError(f'Invalid Granny field type {kind} or width {width}.')
                total += size * max(width, 1)
            self.sizes[key] = total
        return self.sizes[key]

    def target(self, schema, pos, count=1, references=False):
        if not count:
            return 0
        if not pos or not schema:
            raise UgxError('Missing Granny array or type.')
        key = schema, pos, count, references
        if key not in self.targets:
            stride = self.src if references else self.size(schema, self.src)
            if not stride:
                raise UgxError('Empty Granny element.')
            self.check(pos, count * stride)
            dest = self.reserve(count * (self.dst if references else self.size(schema, self.dst)))
            self.targets[key] = dest
            if references:
                for i in range(count):
                    ref = self.pointer(pos + i * self.src)
                    self.write.pack_into(self.out, dest + i * self.dst, self.target(schema, ref) if ref else 0)
            else:
                self.pending.append((schema, pos, dest, count))
        return self.targets[key]

    def objects(self, schema, a, b, count):
        fields = self.common_fields(schema)
        src_stride = self.size(schema, self.src)
        dst_stride = self.size(schema, self.dst)
        start_a, start_b = a, b
        for index in range(count):
            a = start_a + index * src_stride
            b = start_b + index * dst_stride
            for kind, name, ref, width in fields:
                if schema == 'TrackGroup' and name == 'ExtendedData':
                    # The 360 has an additional root motion reference before the variant.
                    if self.src == 4:
                        if self.pointer(a):
                            raise UgxError('Unsupported Xbox root motion reference.')
                        a += 4
                    else:
                        b += 4
                width = max(1, width)
                if kind == 1:
                    self.objects(ref, a, b, width)
                    a += self.size(ref, self.src) * width
                    b += self.size(ref, self.dst) * width
                    continue
                unit = grx_primitive_size(kind)
                if kind == 9:
                    unit, width = 4, 17 * width
                if unit:
                    for _ in range(width):
                        self.out[b : b + unit] = self.data[a : a + unit][::-1]
                        a += unit
                        b += unit
                    continue
                if kind in (5, 7):
                    ref = self.pointer(a)
                    self.write.pack_into(self.out, b, self.definition(ref))
                    a += self.src
                    b += self.dst
                length = 1
                if kind in (3, 4, 7):
                    length = self.number(a)
                    self.out[b : b + 4] = self.data[a : a + 4][::-1]
                    a += 4
                    b += 4
                pos = self.pointer(a)
                if kind == 8:
                    dest = self.string(pos)
                elif kind == 22:
                    dest = pos
                elif not pos and kind in (2, 5):
                    dest = 0
                else:
                    dest = self.target(ref, pos, length, kind == 4)
                self.write.pack_into(self.out, b, dest)
                a += self.src
                b += self.dst

    def convert(self):
        self.check(0, self.size('FileInfo', self.src))
        self.reserve(self.size('FileInfo', self.dst))
        self.objects('FileInfo', 0, 0, 1)
        while self.pending:
            schema, a, b, count = self.pending.pop()
            if schema == 'type':
                self.copy_type(a, b, count)
            else:
                self.objects(schema, a, b, count)
        self.writer.align()
        return bytes(self.out)


def convert_granny(data, *, to_xbox=False):
    if to_xbox:
        validate_granny_layout(data)
    try:
        result = _Graph(data, to_xbox).convert()
    except (struct.error, RecursionError, OverflowError) as exc:
        raise UgxError(f'Invalid Granny graph: {exc}') from exc
    if not to_xbox:
        validate_granny_layout(result)
    return result
