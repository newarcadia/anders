"""Preserve source terrain surfaces as native Halo Wars scenery meshes."""
import hashlib
import os
import tempfile
import math
import json
import struct
import base64
from dataclasses import dataclass, field

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

from . import anders, terrain_textures


def cache_native_texture(image, payload):
    image["cutter_native_dds"] = base64.b64encode(terrain_textures.native_to_dds(payload)).decode("ascii")
    image["cutter_native_dds_pixels"] = hashlib.sha256(anders.image_rgba_bytes(image)).hexdigest()


def ensure_mip_chain(payload):
    """Add authored mips so large baked textures can enter viewport residency."""
    if payload[:4] != b"DDS " or len(payload) < 128:
        raise ValueError("Preserved mesh texture is not a DDS container")
    height, width = struct.unpack_from("<II", payload, 12)
    if struct.unpack_from("<I", payload, 28)[0] > 1 or max(width, height) <= 256:
        return payload
    decoded = anders.decode_dds_to_rgba(payload)
    if not decoded:
        raise ValueError("Preserved mesh DDS cannot be decoded for mip generation")
    _, _, rgba = decoded
    format_code = struct.unpack_from("<I", payload, 84)[0]
    if format_code not in (anders.fourcc("DXT1"), anders.fourcc("DXT3"), anders.fourcc("DXT5")):
        raise ValueError("Preserved mesh mip generation requires BC1, BC2 or BC3")
    levels, count = bytearray(payload[128:]), 1
    while width > 1 or height > 1:
        width, height, rgba = anders.downsample_rgba2x(rgba, width, height)
        levels.extend(anders.encode_compressed_from_rgba(rgba, width, height, format_code))
        count += 1
    header = bytearray(payload[:128])
    struct.pack_into("<I", header, 28, count)
    struct.pack_into("<I", header, 108, 0x401008)
    return bytes(header) + levels


def authored_name(obj):
    if obj.get("cutter_terrain_mesh_display_name") == obj.name:
        return obj.get("cutter_terrain_mesh_name", obj.name)
    return obj.name


def mesh_signature(obj):
    digest = hashlib.sha256()
    digest.update(authored_name(obj).encode())
    digest.update(np.asarray(obj.matrix_world, dtype="<f4").tobytes())
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=bpy.context.evaluated_depsgraph_get())
    try:
        digest.update(np.asarray([vertex.co[:] for vertex in mesh.vertices], dtype="<f4").tobytes())
        digest.update(np.asarray([(loop.vertex_index,) for loop in mesh.loops], dtype="<i4").tobytes())
        digest.update(np.asarray([(polygon.loop_start, polygon.loop_total, polygon.material_index, polygon.use_smooth) for polygon in mesh.polygons], dtype="<i4").tobytes())
        for uv in mesh.uv_layers:
            digest.update(uv.name.encode())
            digest.update(np.asarray([point.uv[:] for point in uv.data], dtype="<f4").tobytes())
    finally:
        evaluated.to_mesh_clear()
    visited = set()

    def material_tree(tree):
        if not tree or tree in visited:
            return
        visited.add(tree)
        for node in tree.nodes:
            digest.update((node.name + node.type).encode())
            for socket in node.inputs:
                if not socket.is_linked and hasattr(socket, "default_value"):
                    digest.update(str(socket.default_value).encode())
            if node.type == "GROUP": material_tree(node.node_tree)
            if node.type == "TEX_IMAGE" and node.image:
                digest.update(anders.image_rgba_bytes(node.image))
        for link in tree.links:
            digest.update(str((link.from_node.name, link.from_socket.name, link.to_node.name, link.to_socket.name)).encode())

    for material in obj.data.materials:
        if material:
            digest.update(material.name.encode())
            digest.update(str(material.diffuse_color[:]).encode())
            material_tree(material.node_tree)
    return digest.hexdigest()


def import_meshes(context, root, exchange, collection):
    assets = {asset["path"]: asset for asset in exchange["assets"] if asset["usage"] >= 13}
    axis = Matrix(((1,0,0,0), (0,0,-1,0), (0,1,0,0), (0,0,0,1)))
    reflection = Matrix.Diagonal((-1, 1, 1, 1))
    with tempfile.TemporaryDirectory(prefix="surface-import-") as directory:
        for asset in assets.values():
            path = os.path.join(directory, asset["path"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as handle: handle.write(asset["bytes"])
        for instance in exchange.get("meshes", []):
            before = set(bpy.data.objects)
            anders.import_ugx(os.path.join(directory, instance["path"]), expected_cache_version=4)
            imported = set(bpy.data.objects) - before
            surfaces = [obj for obj in imported if obj.type == "MESH"]
            if len(surfaces) != 1:
                raise ValueError("Preserved terrain asset must contain one authored surface mesh")
            obj = surfaces[0]
            world = obj.matrix_world.copy()
            matrix = Matrix(np.asarray(instance["transform"]).reshape(4, 4).T.tolist())
            obj.parent = None
            obj.modifiers.clear()
            obj.matrix_world = Matrix.Identity(4)
            obj.data.transform(axis @ matrix @ axis.inverted() @ reflection @ world)
            _reverse_winding(obj.data)
            for owner in list(obj.users_collection): owner.objects.unlink(obj)
            collection.objects.link(obj)
            for other in imported - {obj}: bpy.data.objects.remove(other, do_unlink=True)
            for material in obj.data.materials:
                if material and material.use_nodes:
                    for node in material.node_tree.nodes:
                        if node.type == "TEX_IMAGE" and node.image:
                            path = node.image.get("hwek_ugx_texture_path", "").replace("\\", "/")
                            if path and not path.startswith("art/"): path = "art/" + path
                            if path in assets: cache_native_texture(node.image, assets[path]["bytes"])
                            if not node.image.packed_file: node.image.pack()
            obj.name = instance["name"]
            obj["cutter_terrain_mesh_name"] = instance["name"]
            obj["cutter_terrain_mesh_display_name"] = obj.name
            obj["cutter_terrain_session"] = root["cutter_terrain_session"]
            obj["cutter_terrain_mesh_instance"] = json.dumps(instance)
            obj["cutter_terrain_mesh_signature"] = mesh_signature(obj)


def collect_surface_edits(context, root, exchange):
    objects = [obj for obj in context.scene.objects if obj.type == "MESH" and obj.get("cutter_terrain_session") == root["cutter_terrain_session"] and "cutter_terrain_mesh_instance" in obj]
    original = {asset["path"]: asset for asset in exchange["assets"] if asset["usage"] >= 13}
    retained, instances = {}, []
    for obj in objects:
        if obj.get("cutter_terrain_mesh_signature") == mesh_signature(obj):
            instance = json.loads(obj["cutter_terrain_mesh_instance"])
            instances.append(instance)
            retained[instance["path"]] = original[instance["path"]]
            # Texture assets can be shared by several surfaces.
            for asset in original.values():
                if asset["usage"] == 14: retained[asset["path"]] = asset
        else:
            assets, meshes = export_meshes(context, [obj])
            retained.update({asset["path"]: asset for asset in assets})
            instances.extend(meshes)
    previous_paths = {asset["path"] for asset in exchange["assets"]}
    exchange["assets"] = [retained.get(asset["path"], asset) for asset in exchange["assets"] if asset["usage"] < 13 or asset["path"] in retained] + [asset for path, asset in retained.items() if path not in previous_paths]
    exchange["meshes"] = instances
    exchange["mesh_mode"] = True


def _default_image_uv(node):
    socket = node.inputs.get("Vector")
    if not socket or not socket.is_linked: return True
    source = socket.links[0].from_node
    output = socket.links[0].from_socket
    if source.type == "TEX_COORD": return output.name == "UV"
    if source.type == "UVMAP": return source.uv_map in ("", "UVMap", "UV0")
    if source.type == "MAPPING":
        if any(source.inputs[name].is_linked or any(abs(a-b)>0.000001 for a,b in zip(source.inputs[name].default_value, expected))
               for name, expected in (("Location", (0,0,0)), ("Rotation", (0,0,0)), ("Scale", (1,1,1)))):
            return False
        return _default_image_uv(source)
    return False


def _color_image(shader):
    socket = shader.inputs.get("Base Color") if shader else None
    if socket is None or not socket.is_linked:
        return None
    node = socket.links[0].from_node
    if node.type == "GAMMA":
        if node.inputs["Gamma"].is_linked or abs(node.inputs["Gamma"].default_value - 1) > 0.00001:
            return False
        node = node.inputs["Color"].links[0].from_node if node.inputs["Color"].is_linked else None
    return node if node and node.type == "TEX_IMAGE" and _default_image_uv(node) else False


def _dds_bc3(rgba: bytes, width: int, height: int) -> bytes:
    code = anders.fourcc("DXT5")
    compressed = anders.encode_compressed_from_rgba(rgba, width, height, code)
    header = terrain_textures.compressed_dds_header(width, height, 1, code, len(compressed))
    return header + compressed


def _texture_bytes(image):
    if image.get("cutter_native_dds"):
        payload = base64.b64decode(image["cutter_native_dds"])
        pixels = anders.image_rgba_bytes(image)
        if hashlib.sha256(pixels).hexdigest() == image["cutter_native_dds_pixels"]:
            return payload
        rgba = anders.flip_rgba_rows_bytes(pixels, *image.size)
        return anders.encode_dds_rgba_copy(payload, rgba)
    # Copy DDS payloads without resampling repeated source UVs.
    if not image.is_dirty and image.packed_file:
        payload = bytes(image.packed_file.data)
        if payload[:4] == b"DDS ":
            return payload
    path = bpy.path.abspath(image.filepath)
    if not image.is_dirty and os.path.isfile(path):
        with open(path, "rb") as handle:
            payload = handle.read()
        if payload[:4] == b"DDS ":
            return payload
    from .terrain import dds_bc1
    rgba = anders.flip_rgba_rows_bytes(anders.image_rgba_bytes(image), *image.size)
    if any(alpha != 255 for alpha in rgba[3::4]):
        return ensure_mip_chain(_dds_bc3(rgba, *image.size))
    return ensure_mip_chain(dds_bc1(rgba, *image.size))


def _constant_texture(shader, material):
    from .terrain import dds_bc1
    socket = shader.inputs.get("Base Color") if shader else None
    color = np.asarray(socket.default_value if socket else material.diffuse_color if material else (0.8, 0.8, 0.8, 1), dtype=np.float32)
    rgb = np.clip(color[:3], 0, 1)
    color[:3] = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return dds_bc1(bytes(np.tile(np.rint(color * 255).astype(np.uint8), 16)), 4, 4)


def _material_texture(material):
    if "hwek_ugx_texture_slots" in material:
        result = {}
        for node in material.node_tree.nodes if material.use_nodes else []:
            usage = node.get("hwek_ugx_usage")
            if node.type == "TEX_IMAGE" and node.image and usage in anders.V4_MATERIAL_MAP_USAGES:
                result[usage] = _texture_bytes(node.image)
        if "diffuse" not in result:
            raise ValueError(f"Native terrain material {material.name} has no diffuse image")
        return result
    shader = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None) if material.use_nodes else None
    channels = {}
    normal = shader.inputs["Normal"].links[0].from_node if shader and shader.inputs["Normal"].is_linked else None
    disabled_normal = normal and normal.type == "NORMAL_MAP" and not normal.inputs["Strength"].is_linked and normal.inputs["Strength"].default_value == 0
    if normal and not disabled_normal:
        color = normal.inputs.get("Color") if normal.type in ("NORMAL_MAP", "GROUP") else None
        node = color.links[0].from_node if color and color.is_linked else None
        if not node or node.type != "TEX_IMAGE" or not _default_image_uv(node):
            raise ValueError(f"Material {material.name} needs normal baking before native mesh export")
        if normal.type == "NORMAL_MAP":
            from .terrain import dds_bc1
            rgba = np.frombuffer(anders.image_rgba_bytes(node.image), dtype=np.uint8).reshape(node.image.size[1], node.image.size[0], 4).copy()
            rgba[:, :, 1] = 255 - rgba[:, :, 1]
            channels["normal"] = ensure_mip_chain(dds_bc1(rgba[::-1].tobytes(), *node.image.size))
        else:
            channels["normal"] = _texture_bytes(node.image)
    if shader and shader.inputs["Alpha"].is_linked:
        link = shader.inputs["Alpha"].links[0]
        if link.from_node.type != "TEX_IMAGE" or link.from_socket.name != "Alpha" or not _default_image_uv(link.from_node):
            raise ValueError(f"Material {material.name} needs opacity baking before native mesh export")
        channels["opacity"] = _texture_bytes(link.from_node.image)
    if shader and any(shader.inputs[name].is_linked for name in ("Emission Color", "Roughness")):
        raise ValueError(f"Material {material.name} needs surface channel baking before native mesh export")
    if shader and shader.inputs["Alpha"].default_value < 1:
        raise ValueError(f"Material {material.name} needs opacity baking before native mesh export")
    if shader and shader.inputs["Emission Strength"].default_value > 0 and any(shader.inputs["Emission Color"].default_value[:3]):
        raise ValueError(f"Material {material.name} needs emission baking before native mesh export")
    image_node = _color_image(shader)
    if image_node is False:
        raise ValueError(f"Material {material.name} needs color baking before native mesh export")
    channels["diffuse"] = _texture_bytes(image_node.image) if image_node and image_node.image else _constant_texture(shader, material)
    return channels


class SurfaceBakeTarget:
    """Read each Cycles pass from a shared image and encode native surface maps."""

    def __init__(self, image, size: int):
        self.image = image
        self.size = size

    def _render(self, kind: str, *, srgb: bool = False, **options) -> np.ndarray:
        result = bpy.ops.object.bake(type=kind, use_selected_to_active=False, margin=8, **options)
        if "FINISHED" not in result:
            raise ValueError(f"Could not bake the {kind} pass for the terrain surface")
        pixels = np.empty(self.size * self.size * 4, dtype=np.float32)
        self.image.pixels.foreach_get(pixels)
        rgba = pixels.reshape(self.size, self.size, 4)
        if srgb:
            rgb = np.clip(rgba[:, :, :3], 0, 1)
            rgba[:, :, :3] = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
        return np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)

    @staticmethod
    def _route_alpha(tree, shader):
        output = next(node for node in tree.nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output)
        emission = tree.nodes.new("ShaderNodeEmission")
        alpha = shader.inputs["Alpha"] if shader else None
        if alpha and alpha.is_linked:
            tree.links.new(alpha.links[0].from_socket, emission.inputs["Color"])
        else:
            value = alpha.default_value if alpha else 1.0
            emission.inputs["Color"].default_value = (value, value, value, 1)
        tree.links.new(emission.outputs[0], output.inputs["Surface"])

    @staticmethod
    def _emits(shader) -> bool:
        color = shader.inputs["Emission Color"]
        return shader.inputs["Emission Strength"].default_value > 0 and (
            color.is_linked or any(color.default_value[:3])
        )

    def encode(self, materials) -> dict[str, bytes]:
        from .terrain import dds_bc1

        pairs = [(m.node_tree, next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None))
                 for m in materials]
        shaders = [shader for _, shader in pairs if shader]
        diffuse = self._render("DIFFUSE", srgb=True, pass_filter={"COLOR"})
        maps = {"diffuse": dds_bc1(diffuse[::-1].tobytes(), self.size, self.size)}
        if any(shader.inputs["Normal"].is_linked for shader in shaders):
            rgba = self._render("NORMAL", normal_space="TANGENT")
            rgba[:, :, 1] = 255 - rgba[:, :, 1]
            maps["normal"] = dds_bc1(rgba[::-1].tobytes(), self.size, self.size)
        if any(self._emits(shader) for shader in shaders):
            rgba = self._render("EMIT", srgb=True)
            maps["emissive"] = dds_bc1(rgba[::-1].tobytes(), self.size, self.size)
        # Rewire only the temporary material copies, after all other passes.
        if any(s.inputs["Alpha"].is_linked or s.inputs["Alpha"].default_value < 1 for s in shaders):
            for tree, shader in pairs:
                self._route_alpha(tree, shader)
            rgba = self._render("EMIT")
            rgba[:, :, 3] = rgba[:, :, 0]
            rgba[:, :, :3] = 255
            maps["opacity"] = _dds_bc3(rgba[::-1].tobytes(), self.size, self.size)
        return maps


def _bake_colors(context, clone, size):
    scene = context.scene
    old_engine, old_samples = scene.render.engine, scene.cycles.samples
    visibility = [(obj, obj.hide_render) for obj in scene.objects if obj != clone]
    materials, groups = [], []
    image = bpy.data.images.new("Terrain Mesh Colors", width=size, height=size, alpha=True, float_buffer=True)
    source_uv = clone.data.uv_layers.active.name if clone.data.uv_layers.active else ""

    def copy_tree(tree):
        for node in list(tree.nodes):
            if node.type == "GROUP" and node.node_tree:
                node.node_tree = node.node_tree.copy()
                groups.append(node.node_tree)
                copy_tree(node.node_tree)
            if source_uv and node.type == "TEX_IMAGE" and not node.inputs["Vector"].is_linked:
                uv = tree.nodes.new("ShaderNodeUVMap")
                uv.uv_map = source_uv
                tree.links.new(uv.outputs["UV"], node.inputs["Vector"])
            if source_uv and node.type == "TEX_COORD":
                uv = tree.nodes.new("ShaderNodeUVMap")
                uv.uv_map = source_uv
                for link in list(node.outputs["UV"].links):
                    tree.links.new(uv.outputs["UV"], link.to_socket)

    try:
        for obj, _ in visibility:
            obj.hide_render = True
        for index, original in enumerate(list(clone.data.materials)):
            material = original.copy() if original else bpy.data.materials.new("Terrain Mesh Surface")
            materials.append(material)
            material.use_nodes = True
            copy_tree(material.node_tree)
            target = material.node_tree.nodes.new("ShaderNodeTexImage")
            target.image = image
            material.node_tree.nodes.active = target
            clone.data.materials[index] = material
        uv_name = clone.data.uv_layers.new(name="CutterMeshColors").name
        clone.data.uv_layers.active = clone.data.uv_layers[uv_name]
        bpy.ops.object.select_all(action="DESELECT")
        clone.select_set(True)
        context.view_layer.objects.active = clone
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.015)
        bpy.ops.object.mode_set(mode="OBJECT")
        clone.data.uv_layers[uv_name].active_render = True
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        maps = SurfaceBakeTarget(image, size).encode(materials)
        # The native diffuse slot reads UV0; the bake UV replaces only the clone's UV0.
        baked_uv = np.empty(len(clone.data.loops) * 2, dtype=np.float32)
        clone.data.uv_layers[uv_name].data.foreach_get("uv", baked_uv)
        if not np.isfinite(baked_uv).all():
            raise ValueError(f"Material bake produced invalid UV coordinates on {clone.name}")
        clone.data.uv_layers[0].data.foreach_set("uv", baked_uv)
        while len(clone.data.uv_layers) > 1:
            clone.data.uv_layers.remove(clone.data.uv_layers[-1])
        clone.data.uv_layers.active_index = 0
        for polygon in clone.data.polygons:
            polygon.material_index = 0
        clone.data.materials.clear()
        return {usage: ensure_mip_chain(payload) for usage, payload in maps.items()}
    finally:
        if clone.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        scene.render.engine = old_engine
        scene.cycles.samples = old_samples
        for obj, hidden in visibility:
            obj.hide_render = hidden
        for material in materials:
            bpy.data.materials.remove(material, do_unlink=True)
        for group in reversed(groups):
            bpy.data.node_groups.remove(group, do_unlink=True)
        bpy.data.images.remove(image)


@dataclass(slots=True)
class NativeSurfaceArchive:
    """Content-addressed native surface resources and ordered placements."""

    assets: dict[str, dict] = field(default_factory=dict)
    instances: list[dict] = field(default_factory=list)

    def store(self, payload: bytes, usage: int, extension: str, suffix: str = "") -> str:
        digest = hashlib.sha256(payload).hexdigest()[:24]
        path = f"art/terrain/cutter/meshes/{digest}{suffix}.{extension}"
        self.assets.setdefault(path, dict(path=path, layer=0, usage=usage, checksum=0, bytes=payload))
        return path

    def add_surface(self, name: str, payload: bytes):
        path = self.store(payload, 13, "ugx")
        self.instances.append(dict(path=path, name=name, transform=np.eye(4).reshape(-1).tolist()))


def _reverse_winding(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
    finally:
        bm.free()


def _remove_degenerate_faces(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        degenerate = [face for face in bm.faces if face.calc_area() <= 1e-12]
        if degenerate:
            bmesh.ops.delete(bm, geom=degenerate, context="FACES_ONLY")
            bm.to_mesh(mesh)
    finally:
        bm.free()


def _validate_materials(source):
    from .terrain import TerrainError
    for material in source.data.materials:
        if not material or not material.use_nodes or "hwek_ugx_texture_slots" in material:
            continue
        shader = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
        if shader is None:
            raise TerrainError(f"Material {material.name} has no supported Principled surface. Convert it before terrain import")
        for name in ("Roughness", "Specular IOR Level"):
            if shader.inputs[name].is_linked:
                raise TerrainError(f"Material {material.name} uses a varying {name} channel that the HW1 terrain mesh compiler cannot preserve")
        for name in ("Metallic", "Transmission Weight", "Coat Weight", "Subsurface Weight"):
            if shader.inputs[name].is_linked or shader.inputs[name].default_value > 0:
                raise TerrainError(f"Material {material.name} uses unsupported {name}. Use native HW1 material channels or import geometry only")


def _has_blended_material(mesh) -> bool:
    for material in mesh.materials:
        if not material:
            continue
        if (getattr(material, "blend_method", "OPAQUE") in ("BLEND", "HASHED") or
                material.get("cutter_rmf_alpha_mode") in ("blend", "pre_multiplied")):
            return True
        if material.use_nodes and any(node.type == "BSDF_PRINCIPLED" and
                                     not node.inputs["Alpha"].is_linked and
                                     node.inputs["Alpha"].default_value < 1
                                     for node in material.node_tree.nodes):
            return True
    return False


@dataclass(slots=True)
class SurfaceMaterialBindings:
    """Preserve native material names, bindings and polygon slot indices."""

    names: list[str]
    slots: list
    attrs: list
    polygon_indices: list[int]

    @classmethod
    def capture(cls, mesh):
        return cls(
            [material.name if material else "Terrain Surface" for material in mesh.materials],
            [anders.v4_material_slots_from_blender(material) for material in mesh.materials],
            [anders.v4_material_attrs_from_blender(material) for material in mesh.materials],
            [polygon.material_index for polygon in mesh.polygons],
        )


class SurfaceCompiler:
    """Own temporary Blender geometry and resources for one native mesh export."""

    def __init__(self, context, archive: NativeSurfaceArchive, bake_size: int, materials: bool):
        self.context = context
        self.archive = archive
        self.bake_size = bake_size
        self.materials = materials
        self.old_active = context.view_layer.objects.active
        self.old_selection = list(context.selected_objects)
        self.created_objects = []
        self.created_meshes = []
        self.created_materials = []
        self.texture_images = {}
        self.depsgraph = context.evaluated_depsgraph_get()
        self.bake_cache = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for obj in self.created_objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in self.created_meshes:
            bpy.data.meshes.remove(mesh)
        for material in self.created_materials:
            bpy.data.materials.remove(material)
        for image in self.texture_images.values():
            bpy.data.images.remove(image)
        bpy.ops.object.select_all(action="DESELECT")
        for obj in self.old_selection:
            obj.select_set(True)
        self.context.view_layer.objects.active = self.old_active

    def clone_surface(self, source):
        mesh = bpy.data.meshes.new_from_object(source.evaluated_get(self.depsgraph),
                                               preserve_all_data_layers=True, depsgraph=self.depsgraph)
        self.created_meshes.append(mesh)
        _remove_degenerate_faces(mesh)
        if not mesh.polygons:
            return None
        clone = bpy.data.objects.new(authored_name(source) + " Native Terrain", mesh)
        self.created_objects.append(clone)
        self.context.scene.collection.objects.link(clone)
        return clone

    def texture_payloads(self, source, clone) -> list[dict[str, bytes]]:
        mesh = clone.data
        try:
            payloads = [_material_texture(material) if material and self.materials else
                        {"diffuse": _constant_texture(None, material if self.materials else None)}
                        for material in mesh.materials]
        except ValueError:
            key = (source.data.as_pointer(), tuple(material.as_pointer() if material else 0
                                                  for material in mesh.materials), self.bake_size) if not source.modifiers else None
            cached = self.bake_cache.get(key) if key else None
            if cached:
                maps, values = cached
                if not mesh.uv_layers:
                    mesh.uv_layers.new(name="UVMap")
                while len(mesh.uv_layers) > 1:
                    mesh.uv_layers.remove(mesh.uv_layers[-1])
                mesh.uv_layers[0].data.foreach_set("uv", values)
                mesh.materials.clear()
                for polygon in mesh.polygons:
                    polygon.material_index = 0
                payloads = [maps]
            else:
                payloads = [_bake_colors(self.context, clone, self.bake_size)]
                if key:
                    values = np.empty(len(mesh.loops) * 2, dtype=np.float32)
                    mesh.uv_layers[0].data.foreach_get("uv", values)
                    self.bake_cache[key] = (payloads[0], values)
        if not payloads:
            from .terrain import dds_bc1
            payloads = [{"diffuse": dds_bc1(bytes((204, 204, 204, 255)) * 16, 4, 4)}]
        return payloads

    def texture_image(self, directory: str, path: str, payload: bytes, usage: str):
        if path not in self.texture_images:
            filename = os.path.join(directory, path)
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            with open(filename, "wb") as handle:
                handle.write(payload)
            image = anders.image_from_ddx(filename, usage not in ("diffuse", "emissive"))
            image["hwek_ugx_texture_path"] = path[4:]
            self.texture_images[path] = image
        return self.texture_images[path]

    def native_material(self, name: str, maps: dict[str, bytes], slots: list, attrs: dict | None,
                        blended: bool, directory: str):
        material = bpy.data.materials.new(name + " Native Terrain")
        self.created_materials.append(material)
        material["hwek_ugx_export_name"] = name
        material["hwek_ugx_cache_version"] = 4
        material.use_nodes = True
        shader = anders.create_hw_shader_node(material, 4)
        if shader is None:
            raise ValueError(f"Could not create native terrain shader for {name}")
        exported_slots = []
        for usage, payload in maps.items():
            suffix = {"diffuse": "df", "normal": "nm", "gloss": "gl", "emissive": "em", "opacity": "op"}.get(usage, usage)
            path = self.archive.store(payload, 14, "dds", "_" + suffix)
            texture_path = path[4:]
            material["hwek_ugx_texture_" + usage] = texture_path
            slot = dict(next((slot for slot in slots if slot["usage"] == usage), {}))
            slot.update(usage=usage, path=texture_path)
            image = self.texture_image(directory, path, payload, usage)
            channel = int(slot.get("channel", 0))
            anders.link_material_texture(material, usage, image, len(exported_slots), texture_path,
                                         f"UV{channel}", channel, int(slot.get("flags", 0)),
                                         str(slot.get("uvwvel", "")), shader_node=shader, cache_version=4)
            exported_slots.append(slot)
        material["hwek_ugx_texture_slots"] = json.dumps(exported_slots)
        anders.connect_hw1_texture_coordinates(material)
        if attrs is not None:
            material["hwek_ugx_v4_attrs"] = json.dumps(attrs)
        if "opacity" in maps and not attrs:
            material["hwek_ugx_v4_attrs"] = json.dumps({
                "BlendType": {"kind": "byte", "direct": True, "raw_value": 2 if blended else 3, "value": str(2 if blended else 3)},
                "Flags": {"kind": "int", "direct": True, "raw_value": 3, "value": "3"},
            })
        return material

    def compile(self, source, output: str, transform=None):
        if self.materials:
            _validate_materials(source)
        clone = self.clone_surface(source)
        if clone is None:
            return
        mesh = clone.data
        blended = _has_blended_material(mesh)
        maps = self.texture_payloads(source, clone)
        bindings = SurfaceMaterialBindings.capture(mesh)
        mesh.materials.clear()
        # Terrain and UGX authoring use opposite Blender X axes. Reflect both
        # vertices and winding so native placement stays aligned.
        world = transform @ source.matrix_world if transform else source.matrix_world
        mesh.transform(Matrix.Diagonal((-1, 1, 1, 1)) @ world)
        _reverse_winding(mesh)
        for index, payloads in enumerate(maps):
            name = bindings.names[index] if index < len(bindings.names) else source.name
            slots = bindings.slots[index] if index < len(bindings.slots) else []
            attrs = bindings.attrs[index] if index < len(bindings.attrs) else None
            mesh.materials.append(self.native_material(name, payloads, slots, attrs, blended, os.path.dirname(output)))
        for polygon, index in zip(mesh.polygons, bindings.polygon_indices):
            polygon.material_index = index
        bpy.ops.object.select_all(action="DESELECT")
        clone.select_set(True)
        self.context.view_layer.objects.active = clone
        anders.export_new_v4_ugx(clone, output)
        with open(output, "rb") as handle:
            self.archive.add_surface(authored_name(source), handle.read())


def export_meshes(context, objects, transform=None, bake_size=2048, materials=True):
    """Export evaluated triangles without projecting or deleting hidden surfaces."""
    archive = NativeSurfaceArchive()
    with SurfaceCompiler(context, archive, bake_size, materials) as compiler:
        with tempfile.TemporaryDirectory(prefix="surface-export-") as directory:
            output = os.path.join(directory, "surface.ugx")
            for source in sorted(objects, key=authored_name):
                compiler.compile(source, output, transform)
    return list(archive.assets.values()), archive.instances


# Preserve the original Python entry points for existing Blender scripts.
update_exchange = collect_surface_edits
texture_mips = ensure_mip_chain
