"""Read and edit nested Granny bone track masks without flattening inheritance."""

import math
import struct

from ..errors import UgxError
from .granny import (
    GRX_BONE_SIZE, GRX_FILE_INFO_MODELS, GRX_FILE_INFO_SKELETONS,
    GRX_MEMBER_REAL32, GRX_MEMBER_REFERENCE, GRX_TYPE_RECORD_SIZE,
    GrxWriter, grx_array_header, grx_ref_array_from_header, grx_u64,
)
from .granny_layout import _PointerGraph, compact_granny_data

# Retail models use two references with the same name. The first holds
# lower/upper body and the second holds points. Keep them distinct.
MASKS = {
    'TrackMaskLowerBody': ('anders_lower_body', 'Lower Body'),
    'TrackMaskUpperBody': ('anders_upper_body', 'Upper Body'),
    'TrackMaskPoints': ('anders_points', 'Points'),
}


class BoneMasks:
    def __init__(self, data):
        self.data = data
        self.graph = _PointerGraph(data)
        models = grx_ref_array_from_header(data, GRX_FILE_INFO_MODELS)
        skeletons = grx_ref_array_from_header(data, GRX_FILE_INFO_SKELETONS)
        skeleton = grx_u64(data, models[0] + 8) if models else next(iter(skeletons), 0)
        self.count, self.start = grx_array_header(data, skeleton + 8) if skeleton else (0, 0)

    def variant(self, index):
        if not 0 <= index < self.count:
            raise UgxError('Track mask bone index is outside the native skeleton.')
        return self.start + index * GRX_BONE_SIZE + 148

    def fields(self, schema, obj):
        if schema and obj:
            for i, member in enumerate(self.graph.layout(schema)[1]):
                yield member, schema + i * GRX_TYPE_RECORD_SIZE, obj + member.offset

    def groups(self, index):
        schema, obj = struct.unpack_from('<QQ', self.data, self.variant(index))
        for member, record, value in self.fields(schema, obj):
            children = None
            if member.name == 'TrackMask' and member.kind == GRX_MEMBER_REFERENCE:
                children = list(self.fields(member.reference, grx_u64(self.data, value)))
            yield (member, record, value), children

    def read(self, index):
        weights = {}
        for _, children in self.groups(index):
            for field, _, value in children or ():
                if field.name in MASKS and field.kind == GRX_MEMBER_REAL32 and field.width == 1:
                    weights.setdefault(field.name, struct.unpack_from('<f', self.data, value)[0])
        return weights


class _MaskWriter:
    """Copy changed records only. Native schemas and values can be shared."""

    def __init__(self, source):
        self.source = source
        self.writer = GrxWriter()
        self.writer.data = bytearray(source.data)
        self.schemas = {}

    def copy_field(self, field):
        member, record, value = field
        data = self.source.data
        return (data[record:record + GRX_TYPE_RECORD_SIZE], '',
                data[value:value + member.width * member.size])

    def record(self, fields):
        key = tuple((raw, name) for raw, name, _ in fields)
        if key not in self.schemas:
            schema = self.writer.reserve((len(fields) + 1) * GRX_TYPE_RECORD_SIZE)
            for i, (raw, name) in enumerate(key):
                pos = schema + i * GRX_TYPE_RECORD_SIZE
                self.writer.data[pos:pos + len(raw)] = raw
                if name:
                    self.writer.string_ref(pos + 4, name)
            self.schemas[key] = schema
        obj = self.writer.reserve(sum(len(value) for _, _, value in fields))
        pos = obj
        for _, _, value in fields:
            self.writer.data[pos:pos + len(value)] = value
            pos += len(value)
        return self.schemas[key], obj

    def group(self, fields):
        schema, obj = self.record(fields)
        return struct.pack('<IQQ', GRX_MEMBER_REFERENCE, 0, schema), 'TrackMask', struct.pack('<Q', obj)

    @staticmethod
    def weight(name, value):
        return struct.pack('<I', GRX_MEMBER_REAL32), name, struct.pack('<f', value)

    def patch(self, index, changes, additions):
        outer = []
        body = ('TrackMaskLowerBody', 'TrackMaskUpperBody')
        for field, children in self.source.groups(index):
            names = {m.name for m, _, _ in children or ()}
            # Re-enable a missing half of a body pair in the same record.
            extra = [key for key in body if key in additions] if names.intersection(body) else []
            if not extra and names.isdisjoint(changes):
                outer.append(self.copy_field(field))
                continue
            nested = []
            for child in children:
                member = child[0]
                name = member.name
                if name not in changes:
                    nested.append(self.copy_field(child))
                    continue
                if member.kind != GRX_MEMBER_REAL32 or member.width != 1:
                    raise UgxError(f'Unsupported Granny track mask type for {name}.')
                if changes[name] is not None:
                    nested.append((self.copy_field(child)[0], '', struct.pack('<f', changes[name])))
            for name in extra:
                nested.append(self.weight(name, changes[name]))
                additions.remove(name)
            if nested:
                outer.append(self.group(nested))
        for names in (body, ('TrackMaskPoints',)):
            added = [self.weight(name, changes[name]) for name in names if name in additions]
            if added:
                outer.append(self.group(added))
        pair = self.record(outer) if outer else (0, 0)
        struct.pack_into('<QQ', self.writer.data, self.source.variant(index), *pair)

    def finish(self):
        self.writer.finish_strings()
        return compact_granny_data(bytes(self.writer.data))


def patch_track_masks(data, edits):
    source = BoneMasks(data)
    writer = None
    for index, weights in edits.items():
        current = source.read(index)
        changes = {name: value for name, value in weights.items() if value != current.get(name)}
        if not changes:
            continue
        if any(name not in MASKS or value is not None and not math.isfinite(value)
               for name, value in changes.items()):
            raise UgxError('Invalid bone track mask.')
        if writer is None:
            writer = _MaskWriter(source)
        writer.patch(index, changes, changes.keys() - current.keys())
    return writer.finish() if writer else data
