"""Refresh retained mesh bindings and culling bounds after geometry edits."""
import struct

from ..errors import UgxError
from ..formats.ecf import EcfFile, replace_ecf_chunk
from .granny import authored_granny_meshes
from .skeleton_order import bone_headers
from .skeleton_patch import patch_granny_skeleton
from .skeleton_resize import refresh_resized_bone_bounds
from .skin import vertex_group_from_section_bone, vertex_group_from_source_bone
from .skin_layout import extend_accessory_bone_range

__all__ = ('patch_edited_mesh_bounds',)


def vertex_influences(model, section, vertex):
    if section.rigid_only:
        bone = vertex_group_from_section_bone(section, section.rigid_bone_index, len(model.bones))
        return {bone if bone is not None else 0: 1.} if model.bones else {}
    result = {}
    for encoded, weight in zip(vertex.bone_indices, vertex.bone_weights):
        if not (weight > 0.0):
            continue
        bone = vertex_group_from_source_bone(section, encoded, len(model.bones))
        if bone is not None:
            result[bone] = result.get(bone, 0.) + weight
    return result


def patch_edited_mesh_bounds(data, source, target, section_mesh_indices, bounds_source=None):
    if not target.bones or len(source.sections) != len(target.sections):
        return data, False
    affected_bones = set()
    mesh_bones = {}
    edited_sections = set()
    for index, (before, after) in enumerate(zip(source.sections, target.sections)):
        different_count = len(before.vertices) != len(after.vertices)
        if before.rigid_only and after.rigid_only and before.vertices and after.vertices:
            # One binding governs the entire rigid section. Stop comparing
            # positions at the first edit; no other bones can be affected.
            old_skin = vertex_influences(source, before, before.vertices[0])
            new_skin = vertex_influences(target, after, after.vertices[0])
            if not different_count and old_skin == new_skin and all(
                    old.pos == new.pos for old, new in zip(before.vertices, after.vertices)):
                continue
            changed_bones = set(old_skin) | set(new_skin)
        else:
            same_palette = (not different_count and not before.rigid_only and not after.rigid_only
                            and before.cache_version == after.cache_version
                            and len(source.bones) == len(target.bones)
                            and before.local_to_global_bones == after.local_to_global_bones)
            changed_bones = set()
            changed = False
            for vertex_index in range(max(len(before.vertices), len(after.vertices))):
                old = before.vertices[vertex_index] if vertex_index < len(before.vertices) else None
                new = after.vertices[vertex_index] if vertex_index < len(after.vertices) else None
                if (same_palette and old.pos == new.pos and old.bone_indices == new.bone_indices
                        and old.bone_weights == new.bone_weights):
                    continue
                old_skin = vertex_influences(source, before, old) if old is not None else {}
                new_skin = vertex_influences(target, after, new) if new is not None else {}
                if not different_count and old.pos == new.pos and old_skin == new_skin:
                    continue
                changed = True
                changed_bones.update(old_skin)
                changed_bones.update(new_skin)
            if not changed:
                continue
        edited_sections.add(index)
        affected_bones.update(changed_bones)
        mesh = section_mesh_indices[index]
        mesh_bones.setdefault(mesh, set()).update(changed_bones)
    if not edited_sections:
        return data, False
    if any(bone.big_endian for bone in target.bones):
        raise UgxError('Editing native mesh bounds requires a PC v4 or v6 UGX.')

    # Explicit bound edits remain authoritative. Other untouched bones keep
    # their native padding rather than being tightened by an unrelated edit.
    bounds_source = source if bounds_source is None else bounds_source
    overrides = {(index, key) for index in range(len(target.bones)) for key in ('low', 'high')
                 if index not in affected_bones or
                 getattr(bounds_source.bones[index], 'bounds_' + key) != getattr(source.bones[index], 'bounds_' + key)}
    for index, key in overrides:
        offset = getattr(target.bones[index], 'bounds_' + key + '_offset')
        if offset:
            struct.pack_into('<3f', data, offset, *getattr(bounds_source.bones[index], 'bounds_' + key))
    refresh_resized_bone_bounds(data, target, overrides)
    file = EcfFile.parse(bytes(data))
    cached_chunk = file.chunks[0x700]
    cached = bytearray(cached_chunk.data)
    _, header = bone_headers(cached, target, cached_chunk.offset)
    accessory_count, _, accessories = struct.unpack_from('<IIQ', cached, header + 16)
    for index in edited_sections:
        section = target.sections[index]
        used = set()
        influences = 0
        for vertex in section.vertices:
            skin = vertex_influences(target, section, vertex)
            used.update(skin)
            influences = max(influences, len(skin))
        if not used:
            continue
        if not section.rigid_only and influences > section.max_bones:
            struct.pack_into('<i', cached, section.max_bones_offset - cached_chunk.offset, influences)
        if 0 <= section.accessory_index < accessory_count:
            offset = accessories + section.accessory_index * 24
            extend_accessory_bone_range(cached, offset, target.cache_version, used)
    data = replace_ecf_chunk(data, 0x700, bytes(cached))

    if target.granny_info.models:
        names = target.granny_info.models[0].mesh_names
        # Include every section of a changed mesh (including other LODs),
        # but leave unrelated mesh bindings entirely untouched.
        required = [None] * len(names)
        for index, bones in mesh_bones.items():
            if not bones or not 0 <= index < len(names):
                continue
            sections = [i for i, mesh in enumerate(section_mesh_indices) if mesh == index]
            mesh, = authored_granny_meshes(target, [names[index]], [sections])
            binding_names = {target.bones[bone].name for bone in bones}
            required[index] = [binding for binding in mesh.bone_bindings if binding.bone_name in binding_names]
        native = file.chunks[0x703].data
        native = patch_granny_skeleton(native, target.bones, target.bones, required, update_bindings=True)
        data = replace_ecf_chunk(data, 0x703, native)
    return data, True
