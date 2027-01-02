"""Cutter terrain authoring and mesh-to-heightfield conversion."""
import copy
import hashlib
import os
import struct
import tempfile
import uuid
import zlib

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from . import terrain_format as exchange_format
from . import anders


class TerrainError(ValueError):
    pass


def get_hide_heightfield(obj):
    return bool(obj.get("cutter_hide_heightfield", False))


def set_hide_heightfield(obj, hidden):
    obj["cutter_hide_heightfield"] = hidden
    obj.hide_render = hidden
    obj.display_type = "WIRE" if hidden else "TEXTURED"


class TerrainSession:
    """A native grid, its companion scene objects and image data.

    The saved exchange remains the baseline. This class reads the current
    Blender state; callers decide separately whether to publish a return file.
    """
    def __init__(self, context, root):
        self.context = context
        self.root = root

    @staticmethod
    def find_root(context):
        active = context.active_object
        if active and active.get("cutter_terrain_source"):
            return active
        session = active.get("cutter_terrain_session") if active else None
        roots = [obj for obj in context.scene.objects
                 if obj.get("cutter_terrain_source") and
                 (session is None or obj.get("cutter_terrain_session") == session)]
        if len(roots) != 1:
            raise TerrainError("Select the Cutter terrain or one of its collision overlays")
        return roots[0]

    @staticmethod
    def images_for(root):
        session = root["cutter_terrain_session"]
        return [image for image in bpy.data.images
                if image.get("cutter_terrain_session") == session]

    def scene_objects(self):
        session = self.root["cutter_terrain_session"]
        return (obj for obj in self.context.scene.objects
                if obj.get("cutter_terrain_session") == session)

    def read_baseline(self):
        path = self.root.get("cutter_baked_exchange") or self.root["cutter_terrain_source"]
        return exchange_format.read(bpy.path.abspath(path))

    def _collect_geometry(self, exchange):
        root, context = self.root, self.context
        if root.mode == "EDIT":
            root.update_from_editmode()
        width = exchange["width"]
        evaluated = root.evaluated_get(context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=context.evaluated_depsgraph_get())
        try:
            ids = mesh.attributes.get("cutter_sample")
            if not ids or len(mesh.vertices) != width * width:
                raise TerrainError("Topology changed. Use Bake Selected Meshes to Cutter Terrain before export")
            indices = np.empty(width * width, dtype=np.int32)
            ids.data.foreach_get("value", indices)
            if not np.array_equal(np.sort(indices), np.arange(width * width)):
                raise TerrainError("Native sample identifiers were removed or duplicated")
            mesh.calc_loop_triangles()
            topology = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", topology)
            if hashlib.sha256(topology).hexdigest() != root["cutter_terrain_topology"]:
                raise TerrainError("Native triangles changed. Bake the edited geometry onto the Cutter grid")
            points = np.empty((width * width, 3), dtype=np.float32)
            mesh.vertices.foreach_get("co", points.reshape(-1))
            if not root.matrix_world.is_identity:
                matrix = np.asarray(root.matrix_world, dtype=np.float32)
                points = points @ matrix[:3, :3].T + matrix[:3, 3]
            native = points[:, [0, 2, 1]]
            native[:, 2] *= -1
            ordered = np.empty_like(native)
            ordered[indices] = native
            original = exchange["positions"].reshape(-1, 3)
            if not np.allclose(ordered[:, [0, 2]], original[:, [0, 2]], rtol=0, atol=0.001):
                raise TerrainError("Terrain moved horizontally. Bake the edited mesh onto the Cutter grid")
            ordered = np.where(np.abs(ordered - original) <= 0.000001, original, ordered)
            exchange["positions"] = ordered.reshape(width, width, 3)
        finally:
            evaluated.to_mesh_clear()

    def _collect_layers(self, exchange, original_layers):
        root, width = self.root, exchange["width"]
        material = root.data.materials[0] if root.data.materials else None
        if material:
            for index, layer in enumerate(exchange["layers"]):
                for key in layer:
                    layer[key] = material.get(f"cutter_layer_{index}_{key}", layer[key])
                tiling = material.node_tree.nodes.get(f"Cutter Tiling {index}")
                if tiling:
                    for axis, key in enumerate(("u_scale", "v_scale")):
                        visible = int(round(tiling.inputs[1].default_value[axis]))
                        if visible != max(1, abs(original_layers[index][key])):
                            layer[key] = visible
        for image in self.images_for(root):
            index = image["cutter_terrain_index"]
            if image["cutter_terrain_role"] == "mask":
                if tuple(image.size) != (width, width):
                    raise TerrainError("Terrain masks must retain the native resolution")
                values = np.empty(width * width * 4, dtype=np.float32)
                image.pixels.foreach_get(values)
                exchange["weights"][:, :, index] = (np.rint(np.clip(values.reshape(width, width, 4)[:, :, 0].T, 0, 1) * 15) * 17).astype(np.uint8)
            elif image["cutter_terrain_role"] == "asset":
                exchange["assets"][index]["bytes"] = encode_asset_image(exchange["assets"][index], image)

    def _refresh_atlas(self, exchange, original_layers, original_weights, original_diffuse, rebuild_atlas):
        if exchange["baked_materials"]:
            refresh_baked_decal(exchange)
        elif original_layers != exchange["layers"] or not np.array_equal(original_weights, exchange["weights"]) or original_diffuse != [asset["bytes"] for asset in exchange["assets"] if asset["usage"] == 0]:
            atlas = next((asset for asset in exchange["assets"] if asset["usage"] == 6), None)
            present = {asset["layer"] for asset in exchange["assets"] if asset["usage"] == 0}
            for index, layer in enumerate(exchange["layers"]):
                if layer["name"] != original_layers[index]["name"]:
                    raise TerrainError("Change texture references in Cutter, then export again; painting existing images is supported here")
                # When the distant atlas is intentionally omitted from the return
                # (resize or newly appended layers), Cutter uses its native texture
                # database, including references unavailable in this Blender session.
                if atlas is not None and rebuild_atlas:
                    if np.any(exchange["weights"][:, :, index]) and index not in present:
                        raise TerrainError(f"Layer {index} has no exported diffuse texture. Resolve its texture in Cutter before painting")
                    if layer["blend_op"] != 0:
                        raise TerrainError("Material rebaking currently requires additive terrain layers (native blend operation 0)")
            if atlas is not None and rebuild_atlas:
                atlas["bytes"] = bake_material_atlas(self.context, [self.root], None, exchange)

    def collect(self, rebuild_atlas=True):
        root = self.root
        exchange = self.read_baseline()
        original_layers = copy.deepcopy(exchange["layers"])
        original_weights = exchange["weights"].copy()
        original_diffuse = [asset["bytes"] for asset in exchange["assets"] if asset["usage"] == 0]
        self._collect_geometry(exchange)
        self._collect_layers(exchange, original_layers)
        self._refresh_atlas(exchange, original_layers, original_weights, original_diffuse, rebuild_atlas)
        exchange["gameplay"] = rasterize_collision(self.context, root, exchange)
        if exchange.get("meshes") or any("cutter_terrain_mesh_instance" in obj for obj in self.scene_objects()):
            from . import terrain_mesh
            terrain_mesh.collect_surface_edits(self.context, root, exchange)
            exchange["hide_heightfield"] = bool(root.get("cutter_hide_heightfield") and exchange["meshes"])
        return exchange


def resolve_root(context):
    return TerrainSession.find_root(context)


def session_images(root):
    return TerrainSession.images_for(root)


@persistent
def pack_edited_terrain_images(_):
    # Blender saves a packed file's old bytes unless edited pixels are packed again.
    from .terrain_fbx import save_image
    with tempfile.TemporaryDirectory(prefix="image-pack-") as directory:
        path = os.path.join(directory, "preview.png")
        for image in list(bpy.data.images):
            if not image.is_dirty or not (image.get("cutter_terrain_session") or image.get("cutter_native_dds")):
                continue
            save_image(image, path)
            with open(path, "rb") as handle:
                payload = handle.read()
            image.pack(data=payload, data_len=len(payload))


def create_float_image(name, values, session, role, index):
    height, width = values.shape[:2]
    image = bpy.data.images.new(name, width=width, height=height, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.use_fake_user = True
    image.pixels.foreach_set(np.asarray(values, dtype=np.float32).reshape(-1))
    image["cutter_terrain_session"] = session
    image["cutter_terrain_role"] = role
    image["cutter_terrain_index"] = index
    if not image.packed_file:
        image.pack()
    return image


def load_texture_image(asset, session, index):
    with tempfile.TemporaryDirectory(prefix="texture-load-") as directory:
        path = os.path.join(directory, os.path.basename(asset["path"]))
        with open(path, "wb") as handle:
            handle.write(asset["bytes"])
        image = anders.image_from_ddx(path, asset["usage"] in (1, 2, 4, 5, 8, 9, 10, 12))
        image["cutter_terrain_session"] = session
        image["cutter_terrain_role"] = "asset"
        image["cutter_terrain_index"] = index
        image["cutter_terrain_pixels_hash"] = hashlib.sha256(anders.image_rgba_bytes(image)).hexdigest()
        image["cutter_terrain_size"] = list(image.size)
        image.use_fake_user = True
        if not image.packed_file:
            image.pack()
        return image


class TerrainMaterialBuilder:
    """Construct the editable preview without changing native material data."""

    CHANNEL_FALLBACKS = {
        1: (0.5, 0.5, 1, 1),
        2: (0, 0, 0, 1),
        3: (0, 0, 0, 1),
    }

    def __init__(self, root, exchange, masks, assets, assign):
        self.exchange = exchange
        self.masks = masks
        self.assets = assets
        self.by_slot = {(exchange["assets"][index]["layer"], exchange["assets"][index]["usage"]): image
                        for index, image in assets.items()}
        self.material = bpy.data.materials.new("Cutter Terrain")
        self.material.use_nodes = True
        if assign:
            root.data.materials.append(self.material)
        self.nodes = self.material.node_tree.nodes
        self.links = self.material.node_tree.links
        self.nodes.clear()
        output = self.nodes.new("ShaderNodeOutputMaterial")
        self.shader = self.nodes.new("ShaderNodeBsdfPrincipled")
        self.shader.inputs["Roughness"].default_value = 0.85
        self._link(self.shader.outputs["BSDF"], output.inputs["Surface"])
        self.tile = self._uv_map("CutterTile")
        self.mask_uv = self._uv_map("CutterMask")
        self.atlas_uv = self._uv_map("CutterAtlas")

    def _link(self, source, target):
        self.links.new(source, target)

    def _uv_map(self, name):
        node = self.nodes.new("ShaderNodeUVMap")
        node.uv_map = name
        return node.outputs["UV"]

    def _image(self, image, name=None, parent=None, coordinates=None):
        node = self.nodes.new("ShaderNodeTexImage")
        if name is not None:
            node.name = name
        node.image = image
        if parent is not None:
            node.parent = parent
        if coordinates is not None:
            self._link(coordinates, node.inputs["Vector"])
        return node

    def _vector_op(self, operation, left, right):
        node = self.nodes.new("ShaderNodeVectorMath")
        node.operation = operation
        self._link(left, node.inputs[0])
        self._link(right, node.inputs[1])
        return node.outputs[0]

    def _multiply_mask(self, color, weight):
        node = self.nodes.new("ShaderNodeMixRGB")
        node.blend_type = "MULTIPLY"
        node.inputs[0].default_value = 1
        self._link(color, node.inputs[1])
        self._link(weight, node.inputs[2])
        return node.outputs["Color"]

    def _layer_coordinates(self, layer, index):
        node = self.nodes.new("ShaderNodeVectorMath")
        node.operation = "MULTIPLY"
        node.name = f"Cutter Tiling {index}"
        node.inputs[1].default_value = (max(1, abs(layer["u_scale"])),
                                       max(1, abs(layer["v_scale"])), 1)
        self._link(self.tile, node.inputs[0])
        return node.outputs["Vector"]

    def _layer_channel(self, index, usage, fallback, frame, coordinates):
        image = self.by_slot.get((index, usage))
        if image:
            node = self._image(image, parent=frame)
            node.name = f"Cutter Channel {index} {usage}"
            self._link(coordinates, node.inputs["Vector"])
        else:
            node = self.nodes.new("ShaderNodeRGB")
            node.outputs[0].default_value = fallback
        return node.outputs[0]

    def _build_layer(self, index, layer):
        frame = self.nodes.new("NodeFrame")
        frame.label = f"Layer {index}: {layer['name']}"
        mask = self._image(self.masks[index], f"Cutter Mask {index}", frame)
        mask.interpolation = "Linear"
        mask.extension = "EXTEND"
        self._link(self.mask_uv, mask.inputs["Vector"])
        weight = mask.outputs["Color"]
        coordinates = self._layer_coordinates(layer, index)
        diffuse = self._image(self.by_slot.get((index, 0)),
                              f"Cutter Diffuse {index}", frame, coordinates)
        colors = {0: self._multiply_mask(diffuse.outputs["Color"], weight)}
        for usage, fallback in self.CHANNEL_FALLBACKS.items():
            color = self._layer_channel(index, usage, fallback, frame, coordinates)
            colors[usage] = self._multiply_mask(color, weight)
        return colors, weight

    def _sum_base_and_weight(self, layers):
        colors, weight = layers[0]
        color = colors[0]
        for colors, sample_weight in layers[1:]:
            color = self._vector_op("ADD", color, colors[0])
            add = self.nodes.new("ShaderNodeMath")
            add.operation = "ADD"
            self._link(weight, add.inputs[0])
            self._link(sample_weight, add.inputs[1])
            weight = add.outputs[0]
        denominator = self.nodes.new("ShaderNodeCombineXYZ")
        for socket in denominator.inputs:
            self._link(weight, socket)
        return color, denominator.outputs[0]

    def _connect_channel(self, usage, channel):
        if usage == 1:
            normal = self.nodes.new("ShaderNodeNormalMap")
            normal.uv_map = "CutterTile"
            self._link(channel, normal.inputs["Color"])
            self._link(normal.outputs[0], self.shader.inputs["Normal"])
        elif usage == 2:
            self._link(channel, self.shader.inputs["Specular IOR Level"])
        elif usage == 3:
            self._link(channel, self.shader.inputs["Emission Color"])
            self.shader.inputs["Emission Strength"].default_value = 1

    def _build_layered(self):
        layers = [self._build_layer(index, layer)
                  for index, layer in enumerate(self.exchange["layers"])]
        if not layers:
            return
        color, denominator = self._sum_base_and_weight(layers)
        self._link(self._vector_op("DIVIDE", color, denominator), self.shader.inputs["Base Color"])
        for usage in self.CHANNEL_FALLBACKS:
            value = layers[0][0][usage]
            for colors, _ in layers[1:]:
                value = self._vector_op("ADD", value, colors[usage])
            self._connect_channel(usage, self._vector_op("DIVIDE", value, denominator))

    def _build_baked(self):
        image = next((self.assets[i] for i, asset in enumerate(self.exchange["assets"])
                      if asset["usage"] == 6), None)
        if image is None:
            raise TerrainError("Baked terrain has no native albedo atlas")
        texture = self._image(image, coordinates=self.atlas_uv)
        self._link(texture.outputs["Color"], self.shader.inputs["Base Color"])

    def _preserve_native_data(self):
        for index, layer in enumerate(self.exchange["layers"]):
            for key, value in layer.items():
                self.material[f"cutter_layer_{index}_{key}"] = value
        self.material["cutter_layer_count"] = len(self.exchange["layers"])
        # Unused native channels remain available for painting and export.
        for index, image in self.assets.items():
            node = self.nodes.new("ShaderNodeTexImage")
            node.name = f"Cutter Asset {index}"
            node.label = self.exchange["assets"][index]["path"]
            node.image = image
        for index, mask in self.masks.items():
            if self.nodes.get(f"Cutter Mask {index}") is None:
                self._image(mask, f"Cutter Mask {index}")

    def build(self):
        if self.exchange["baked_materials"]:
            self._build_baked()
        else:
            self._build_layered()
        self._preserve_native_data()
        return self.material


def build_material(root, exchange, masks, assets, assign=True):
    return TerrainMaterialBuilder(root, exchange, masks, assets, assign).build()


def create_collision_overlays(root, exchange, collection):
    width = exchange["width"]
    positions, gameplay = exchange["positions"], exchange["gameplay"]
    colors = {0: (1, 0.22, 0.14, 0.3), 1: (1, 0.72, 0.18, 0.3), 3: (0.15, 0.78, 1, 0.3)}
    labels = {0: "Obstruction", 1: "No Build", 3: "Movement Collision"}
    for lane in (0, 1, 3):
        vertices, faces = [], []
        for x, z in np.argwhere(gameplay[:, :, lane] != 0):
            x0, z0 = x * exchange["data_scale"], z * exchange["data_scale"]
            step = exchange["data_scale"]
            sx, sz = min(width - 1, int(x0 / exchange["tile_scale"])), min(width - 1, int(z0 / exchange["tile_scale"]))
            height = float(positions[sx, sz, 1]) + 0.15 + lane * 0.03
            start = len(vertices)
            vertices.extend(((x0, -z0, height), (x0 + step, -z0, height), (x0 + step, -(z0 + step), height), (x0, -(z0 + step), height)))
            faces.append((start, start + 3, start + 2, start + 1))
        mesh = bpy.data.meshes.new(labels[lane])
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(labels[lane], mesh)
        collection.objects.link(obj)
        obj["cutter_terrain_session"] = root["cutter_terrain_session"]
        obj["cutter_collision_lane"] = lane
        obj.show_in_front = True
        obj.display_type = "WIRE"
        material = bpy.data.materials.new(labels[lane])
        material.diffuse_color = colors[lane]
        material.use_nodes = True
        shader = material.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = colors[lane]
        shader.inputs["Alpha"].default_value = 0.3
        if hasattr(material, "surface_render_method"):
            material.surface_render_method = "DITHERED"
        elif hasattr(material, "blend_method"):
            material.blend_method = "BLEND"
        obj.data.materials.append(material)


class TerrainImportTransaction:
    """Discard only data created by an unsuccessful terrain import."""

    def __init__(self, context):
        self.context = context
        self.stores = (bpy.data.objects, bpy.data.collections, bpy.data.meshes,
                       bpy.data.curves, bpy.data.materials, bpy.data.images)
        self.before = tuple(set(store) for store in self.stores)
        self.active = context.view_layer.objects.active
        self.selected = tuple(context.selected_objects)
        self.preview = getattr(context.scene, "cutter_world_chunks", None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, _traceback):
        if exc_type is None:
            return False
        for store, previous in zip(self.stores, self.before):
            for item in set(store) - previous:
                store.remove(item, do_unlink=True)
        for obj in tuple(self.context.selected_objects):
            obj.select_set(False)
        for obj in self.selected:
            if self.context.view_layer.objects.get(obj.name) == obj:
                obj.select_set(True)
        self.context.view_layer.objects.active = self.active
        if self.preview is not None:
            self.context.scene.cutter_world_chunks = self.preview
        return False


def import_exchange(context, path):
    with TerrainImportTransaction(context):
        return build_scene_from_exchange(context, path)


def build_scene_from_exchange(context, path):
    exchange = exchange_format.read(path)
    width = exchange["width"]
    session = str(uuid.uuid4())
    collection = bpy.data.collections.new("Cutter Terrain")
    context.scene.collection.children.link(collection)
    points = exchange["positions"].reshape(-1, 3).copy()
    points = points[:, [0, 2, 1]]
    points[:, 1] *= -1
    mesh = bpy.data.meshes.new("Cutter Native Grid")
    mesh.vertices.add(width * width)
    mesh.vertices.foreach_set("co", points.reshape(-1))
    cells = np.arange((width - 1) ** 2, dtype=np.int32)
    a = cells + cells // (width - 1)
    triangles = np.empty((len(a), 6), dtype=np.int32)
    for column, offset in enumerate((0, 1, width, width, 1, width + 1)):
        triangles[:, column] = a + offset
    flat = triangles.reshape(-1)
    mesh.loops.add(len(flat))
    mesh.loops.foreach_set("vertex_index", flat)
    mesh.polygons.add(len(flat) // 3)
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(flat), 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    ids = mesh.attributes.new("cutter_sample", "INT", "POINT")
    ids.data.foreach_set("value", np.arange(width * width, dtype=np.int32))
    chunks = width // 64
    page_indices = np.zeros((chunks, chunks), dtype=np.int32)
    for index, (gx, gz) in enumerate(exchange["atlas_pages"]):
        page_indices[gx, gz] = index
    # Keep only one full UV buffer at a time, even on large maps.
    values = np.empty((len(flat), 2), dtype=np.float32)
    for name in ("CutterMask", "CutterTile", "CutterAtlas"):
        for start in range(0, len(cells), 65536):
            stop = min(start + 65536, len(cells))
            part = slice(6 * start, 6 * stop)
            vx, vz = np.divmod(flat[part], width)
            if name == "CutterMask":
                values[part, 0] = (vx + 0.5) / width
                values[part, 1] = (vz + 0.5) / width
                continue
            cx, cz = np.divmod(a[start:stop], width)
            gx, gz = np.repeat(cx // 64, 6), np.repeat(cz // 64, 6)
            lx, lz = (vx - gx * 64) / 64, (vz - gz * 64) / 64
            if name == "CutterTile":
                values[part, 0], values[part, 1] = lx, 1 - lz
            else:
                page = page_indices[gx, gz]
                values[part, 0] = (page % chunks + lx) / chunks
                values[part, 1] = 1 - (page // chunks + lz) / chunks
        uv = mesh.uv_layers.new(name=name)
        uv.uv.foreach_set("vector", values.reshape(-1))
    del values, flat, cells, a
    root = bpy.data.objects.new("Cutter Terrain", mesh)
    collection.objects.link(root)
    root["cutter_terrain_source"] = os.path.abspath(path)
    root["cutter_terrain_session"] = session
    root["cutter_grid_width"] = width
    blocker, minimum = exchange_format.resize_limits(path, exchange)
    root["cutter_resize_blocker"] = blocker
    root["cutter_minimum_chunks"] = minimum
    root["cutter_tile_scale"] = exchange["tile_scale"]
    if hasattr(context.scene, "cutter_world_chunks"):
        context.scene.cutter_world_chunks = max(2, min(62, width // 64))
    root["cutter_hide_heightfield"] = exchange.get("hide_heightfield", False)
    if root["cutter_hide_heightfield"]:
        root.display_type = "WIRE"
        root.hide_render = True
    root["cutter_terrain_topology"] = hashlib.sha256(triangles).hexdigest()
    del triangles
    masks = {}
    for index in range(len(exchange["layers"])):
        values = np.ones((width, width, 4), dtype=np.float32)
        values[:, :, :3] = exchange["weights"][:, :, index].T[:, :, None] / 255
        masks[index] = create_float_image(f"Cutter Layer {index + 1} Mask", values, session, "mask", index)
    assets = {index: load_texture_image(asset, session, index) for index, asset in enumerate(exchange["assets"]) if asset["usage"] < 13}
    build_material(root, exchange, masks, assets)
    if exchange.get("meshes"):
        from . import terrain_mesh
        terrain_mesh.import_meshes(context, root, exchange, collection)
    create_collision_overlays(root, exchange, collection)
    bpy.ops.object.select_all(action="DESELECT")
    root.select_set(True)
    context.view_layer.objects.active = root
    from . import terrain_fbx
    terrain_fbx.show_footprint(context)
    return root


def collect_evaluated_geometry(context, objects, transform=None):
    vertices, triangles, materials = [], [], []
    depsgraph = context.evaluated_depsgraph_get()
    for obj in objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        try:
            matrix = (transform @ obj.matrix_world) if transform else obj.matrix_world
            start = len(vertices)
            mesh.calc_loop_triangles()
            used = sorted({int(index) for face in mesh.loop_triangles for index in face.vertices})
            indices = {index: start + offset for offset, index in enumerate(used)}
            vertices.extend(matrix @ mesh.vertices[index].co for index in used)
            for face in mesh.loop_triangles:
                triangles.append(tuple(indices[int(i)] for i in face.vertices))
                materials.append((obj, face.polygon_index))
        finally:
            evaluated.to_mesh_clear()
    if not triangles:
        raise TerrainError("Selected meshes contain no triangles")
    return vertices, triangles, materials


def rasterize_collision(context, root, exchange):
    gameplay = exchange["gameplay"].copy()
    objects = [obj for obj in context.scene.objects if obj.get("cutter_terrain_session") == root["cutter_terrain_session"] and "cutter_collision_lane" in obj]
    for lane in (0, 1, 3):
        matching = [obj for obj in objects if obj["cutter_collision_lane"] == lane and len(obj.data.polygons)]
        tree = None
        if matching:
            vertices, faces, _ = collect_evaluated_geometry(context, matching)
            tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
            maximum = max(v.z for v in vertices) + 1
            minimum = min(v.z for v in vertices) - 1
        for x in range(exchange["data_width"]):
            for z in range(exchange["data_width"]):
                covered = False
                if tree:
                    point = Vector(((x + 0.5) * exchange["data_scale"], -(z + 0.5) * exchange["data_scale"], maximum))
                    covered = tree.ray_cast(point, Vector((0, 0, -1)), maximum - minimum)[0] is not None
                if covered != bool(gameplay[x, z, lane]):
                    gameplay[x, z, lane] = (3 if lane == 0 else 255 if lane == 1 else 1) if covered else 0
    return gameplay


def encode_asset_image(asset, image):
    if list(image.size) != list(image.get("cutter_terrain_size", image.size)):
        raise TerrainError("Resize imported textures in Cutter before export; native texture dimensions must be preserved")
    pixels = anders.image_rgba_bytes(image)
    if hashlib.sha256(pixels).hexdigest() == image.get("cutter_terrain_pixels_hash"):
        return asset["bytes"]
    original = asset["bytes"]
    width, height = image.size
    rgba = anders.flip_rgba_rows_bytes(pixels, width, height)
    if original[:4] == b"DDS ":
        return anders.encode_dds_rgba_copy(original, rgba)
    ecf = anders.EcfFile.parse(original)
    header = ecf.chunks.get(anders.DDX_HEADER_CHUNK)
    mip = ecf.chunks.get(anders.DDX_MIP0_CHUNK)
    if not header or not mip:
        raise TerrainError("Editable DDX needs a header and a separate top mip")
    texture_format = anders.normalize_texture_format(struct.unpack_from(">I", header.data, 20)[0])
    payload = anders.encode_dds_rgba_copy(mip.data, rgba) if mip.data[:4] == b"DDS " else anders.encode_compressed_from_rgba(rgba, width, height, texture_format)
    if len(payload) != len(mip.data):
        raise TerrainError("DDX top mip layout is unsupported for editing")
    encoded = anders.replace_ecf_chunk(bytearray(original), anders.DDX_MIP0_CHUNK, payload)
    chain = ecf.chunks.get(anders.DDX_MIPCHAIN_CHUNK)
    if chain:
        levels = bytearray()
        level_width, level_height, values = width, height, rgba
        for _ in range(header.data[18]):
            level_width, level_height, values = anders.downsample_rgba2x(values, level_width, level_height)
            levels.extend(anders.encode_compressed_from_rgba(values, level_width, level_height, texture_format))
        if len(levels) != len(chain.data):
            raise TerrainError("DDX mip chain layout is unsupported for editing")
        encoded = anders.replace_ecf_chunk(encoded, anders.DDX_MIPCHAIN_CHUNK, bytes(levels))
    return bytes(encoded)


def capture_exchange(context, root, rebuild_atlas=True):
    return TerrainSession(context, root).collect(rebuild_atlas)


def export_exchange(context, root, path):
    exchange = capture_exchange(context, root)
    exchange_format.write(path, exchange)
    return exchange


def project_heights(vertices, faces, exchange, policy="REJECT", holes="KEEP"):
    tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
    maximum, minimum = max(v.z for v in vertices) + 1, min(v.z for v in vertices) - 1
    positions = exchange["positions"].copy()
    missing, stacked = 0, 0
    for x in range(exchange["width"]):
        for z in range(exchange["width"]):
            sx, _, sz = positions[x, z]
            origin = Vector((float(sx), -float(sz), maximum))
            hits = []
            for _ in range(128):
                hit, _, _, _ = tree.ray_cast(origin, Vector((0, 0, -1)), maximum - minimum)
                if hit is None or hit.z < minimum:
                    break
                if not hits or abs(hit.z - hits[-1]) > 0.001:
                    hits.append(hit.z)
                origin = hit - Vector((0, 0, 0.001))
            if not hits:
                missing += 1
                continue
            if len(hits) > 1:
                stacked += 1
            positions[x, z, 1] = hits[-1] if policy == "LOWEST" else hits[0]
    if stacked and policy == "REJECT":
        raise TerrainError(f"{stacked} samples intersect multiple floors. Choose Highest or Lowest explicitly; HW1 terrain stores one surface")
    if missing and holes == "REJECT":
        raise TerrainError(f"{missing} samples have no source geometry. Adjust the crop or choose Keep Existing")
    if missing == exchange["width"] ** 2:
        raise TerrainError("Selected geometry does not overlap the Cutter terrain")
    return positions, missing, stacked


def compute_fit_transform(vertices, exchange):
    low = Vector(tuple(min(point[i] for point in vertices) for i in range(3)))
    high = Vector(tuple(max(point[i] for point in vertices) for i in range(3)))
    span = (exchange["width"] - 1) * exchange["tile_scale"]
    if high.x - low.x < 0.001 or high.y - low.y < 0.001:
        raise TerrainError("Selected geometry has no horizontal extent")
    scale = span / max(high.x - low.x, high.y - low.y)
    center = (low + high) / 2
    offset = Vector((span / 2 - center.x * scale, -span / 2 - center.y * scale, -low.z * scale))
    return Matrix.Translation(offset) @ Matrix.Scale(scale, 4)


def dds_bc1(rgba, width, height):
    payload = anders.encode_compressed_from_rgba(rgba, width, height, anders.fourcc("DXT1"))
    header = bytearray(128)
    header[:4] = b"DDS "
    for offset, value in ((4, 124), (8, 0xA1007), (12, height), (16, width), (20, len(payload)), (28, 1), (76, 32), (80, 4), (84, anders.fourcc("DXT1")), (108, 0x1000)):
        struct.pack_into("<I", header, offset, value)
    return bytes(header) + payload


def bake_material_atlas(context, objects, transform, exchange, policy="HIGHEST"):
    scene = context.scene
    old_engine, old_samples = scene.render.engine, scene.cycles.samples
    old_active, old_selection = context.view_layer.objects.active, list(context.selected_objects)
    clones, target, image, material = [], None, None, None
    try:
        depsgraph = context.evaluated_depsgraph_get()
        for obj in objects:
            evaluated = obj.evaluated_get(depsgraph)
            mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
            clone = bpy.data.objects.new("Cutter Bake Source", mesh)
            scene.collection.objects.link(clone)
            clone.matrix_world = transform @ obj.matrix_world if transform else obj.matrix_world
            clones.append(clone)
        bounds, _, _ = collect_evaluated_geometry(context, clones)
        minimum, maximum = min(v.z for v in bounds), max(v.z for v in bounds)
        world = [clone.matrix_world @ vertex.co for clone in clones for vertex in clone.data.vertices]
        extent = exchange["width"] * exchange["tile_scale"]
        mesh = bpy.data.meshes.new("Cutter Bake Plane")
        level = maximum + 1 if policy == "LOWEST" else minimum - 1
        winding = (0, 1, 2, 3) if policy == "LOWEST" else (0, 3, 2, 1)
        mesh.from_pydata([(0, 0, level), (extent, 0, level), (extent, -extent, level), (0, -extent, level)], [], [winding])
        uv = mesh.uv_layers.new(name="Cutter Bake UV")
        for loop in mesh.loops:
            point = mesh.vertices[loop.vertex_index].co
            uv.data[loop.index].uv = (point.x / extent, -point.y / extent)
        target = bpy.data.objects.new("Cutter Bake Target", mesh)
        scene.collection.objects.link(target)
        material = bpy.data.materials.new("Cutter Bake Target")
        material.use_nodes = True
        mesh.materials.append(material)
        size = exchange["width"] * 2
        image = bpy.data.images.new("Cutter Baked Materials", width=size, height=size, alpha=True, float_buffer=True)
        texture = material.node_tree.nodes.new("ShaderNodeTexImage")
        texture.image = image
        material.node_tree.nodes.active = texture
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        bpy.ops.object.select_all(action="DESELECT")
        for clone in clones:
            clone.select_set(True)
        target.select_set(True)
        context.view_layer.objects.active = target
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, use_selected_to_active=True, cage_extrusion=maximum - minimum + 3, max_ray_distance=maximum - minimum + 4, margin=0)
        pixels = np.empty(size * size * 4, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        pixels = pixels.reshape(size, size, 4)
        linear = np.clip(pixels[:, :, :3], 0, 1)
        pixels[:, :, :3] = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
        chunks = exchange["width"] // 64
        atlas = np.ones_like(pixels)
        for page, (gx, gz) in enumerate(exchange["atlas_pages"]):
            px, pz = page % chunks, page // chunks
            atlas[pz * 128:(pz + 1) * 128, px * 128:(px + 1) * 128] = pixels[gz * 128:(gz + 1) * 128, gx * 128:(gx + 1) * 128]
        # Retain the target materials where selected source geometry has no coverage.
        source_faces = []
        start = 0
        for clone in clones:
            clone.data.calc_loop_triangles()
            source_faces.extend(tuple(start + int(index) for index in face.vertices) for face in clone.data.loop_triangles)
            start += len(clone.data.vertices)
        tree = BVHTree.FromPolygons(world, source_faces, all_triangles=True)
        original = next((asset for asset in exchange["assets"] if asset["usage"] == 6), None)
        previous = anders.decode_dds_to_rgba(original["bytes"]) if original else None
        if previous and previous[:2] == (size, size):
            old_pixels = np.frombuffer(previous[2], dtype=np.uint8).reshape(size, size, 4).astype(np.float32) / 255
            for page, (gx, gz) in enumerate(exchange["atlas_pages"]):
                px, pz = page % chunks, page // chunks
                for lx in range(128):
                    for lz in range(128):
                        wx = (gx * 64 + (lx + 0.5) * 0.5) * exchange["tile_scale"]
                        wz = (gz * 64 + (lz + 0.5) * 0.5) * exchange["tile_scale"]
                        covered = tree.ray_cast(Vector((wx, -wz, maximum + 1)), Vector((0, 0, -1)), maximum - minimum + 2)[0] is not None
                        if not covered:
                            atlas[pz * 128 + lz, px * 128 + lx] = old_pixels[pz * 128 + lz, px * 128 + lx]
        atlas[:, :, 3] = 1
        return dds_bc1(np.rint(np.clip(atlas, 0, 1) * 255).astype(np.uint8).tobytes(), size, size)
    finally:
        scene.render.engine = old_engine
        scene.cycles.samples = old_samples
        for obj in clones + ([target] if target else []):
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)
        if image:
            bpy.data.images.remove(image)
        if material:
            bpy.data.materials.remove(material)
        bpy.ops.object.select_all(action="DESELECT")
        for obj in old_selection:
            obj.select_set(True)
        context.view_layer.objects.active = old_active


def refresh_baked_decal(exchange):
    atlas = next(asset for asset in exchange["assets"] if asset["usage"] == 6)
    size, _, rgba = anders.decode_dds_to_rgba(atlas["bytes"])
    atlas_pixels = np.frombuffer(rgba, dtype=np.uint8).reshape(size, size, 4)
    pixels = np.zeros_like(atlas_pixels)
    chunks = exchange["width"] // 64
    # Surface pages use U=X, V=Z. The decal compositor samples U=Z, V=X.
    for page, (gx, gz) in enumerate(exchange["atlas_pages"]):
        px, pz = page % chunks, page // chunks
        pixels[gx * 128:(gx + 1) * 128, gz * 128:(gz + 1) * 128] = atlas_pixels[pz * 128:(pz + 1) * 128, px * 128:(px + 1) * 128].transpose(1, 0, 2)
    target_size = min(4096, 1 << (size - 1).bit_length())
    if target_size != size:
        indices = np.minimum(size - 1, ((np.arange(target_size) + 0.5) * size / target_size).astype(np.int32))
        pixels = pixels[indices[:, None], indices[None, :]]
    diffuse = dds_bc1(pixels.tobytes(), target_size, target_size)
    prefix = f"art/terrain/cutter/baked_{zlib.adler32(diffuse) & 0xffffffff:08x}/surface"
    channels = [("_df", diffuse), ("_op", (255, 255, 255, 255)), ("_nm", (128, 128, 255, 255)),
                ("_sp", (0, 0, 0, 255)), ("_em", (0, 0, 0, 255)), ("_rm", (0, 0, 0, 255))]
    exchange["assets"] = [asset for asset in exchange["assets"] if asset["usage"] < 7]
    for usage, (suffix, value) in enumerate(channels, 7):
        payload = value if isinstance(value, bytes) else dds_bc1(bytes(value) * (128 * 128), 128, 128)
        exchange["assets"].append({"path": prefix + suffix + ".ddx", "layer": 0, "usage": usage, "checksum": 0, "bytes": payload})


def bake_selected_meshes(context, root, policy="REJECT", holes="KEEP", fit=True, materials=True, preserve_meshes=False):
    objects = [obj for obj in context.selected_objects if obj.type == "MESH" and obj != root and "cutter_collision_lane" not in obj]
    if not objects:
        raise TerrainError("Select the source terrain or extracted BSP meshes")
    exchange = exchange_format.read(bpy.path.abspath(root.get("cutter_baked_exchange") or root["cutter_terrain_source"]))
    vertices, faces, _ = collect_evaluated_geometry(context, objects)
    transform = compute_fit_transform(vertices, exchange) if fit else None
    if transform:
        vertices = [transform @ vertex for vertex in vertices]
    positions, missing, stacked = project_heights(vertices, faces, exchange, policy, holes)
    if materials and not preserve_meshes:
        atlas = bake_material_atlas(context, objects, transform, exchange, policy)
        asset = next((value for value in exchange["assets"] if value["usage"] == 6), None)
        if asset is None:
            raise TerrainError("Export a terrain with a native albedo atlas first")
        asset["bytes"] = atlas
        exchange["baked_materials"] = True
        refresh_baked_decal(exchange)
    exchange["positions"] = positions
    if preserve_meshes:
        from . import terrain_mesh
        assets, meshes = terrain_mesh.export_meshes(context, objects, transform, materials=materials)
        exchange["assets"] = [asset for asset in exchange["assets"] if asset["usage"] < 13] + assets
        exchange["meshes"] = meshes
        exchange["mesh_mode"] = True
        exchange["hide_heightfield"] = bool(meshes)
    # Publish the bake only after geometry and material conversion have both succeeded.
    points = positions.reshape(-1, 3)[:, [0, 2, 1]].copy()
    points[:, 1] *= -1
    inverse = root.matrix_world.inverted()
    local = np.asarray([tuple(inverse @ Vector(point)) for point in points], dtype=np.float32)
    baked_path = bpy.path.abspath(root["cutter_terrain_source"]) + "." + str(uuid.uuid4()) + ".baked.hwterrain"
    exchange_format.write(baked_path, exchange)
    root.data.vertices.foreach_set("co", local.reshape(-1))
    root.data.update()
    root["cutter_baked_exchange"] = baked_path
    if preserve_meshes:
        previous = [obj for obj in context.scene.objects if obj.get("cutter_terrain_session") == root["cutter_terrain_session"] and "cutter_terrain_mesh_instance" in obj]
        terrain_mesh.import_meshes(context, root, exchange, root.users_collection[0])
        for obj in objects:
            if obj not in previous:
                obj.hide_set(True)
                obj.hide_render = True
        for obj in previous:
            bpy.data.objects.remove(obj, do_unlink=True)
        root["cutter_hide_heightfield"] = bool(meshes)
        root.display_type = "WIRE"
        root.hide_render = bool(meshes)
    elif materials:
        index = next(i for i, value in enumerate(exchange["assets"]) if value["usage"] == 6)
        for old in session_images(root):
            if old["cutter_terrain_role"] == "asset" and old["cutter_terrain_index"] == index:
                old["cutter_terrain_session"] = ""
        image = load_texture_image(exchange["assets"][index], root["cutter_terrain_session"], index)
        material = root.data.materials[0]
        texture = material.node_tree.nodes.new("ShaderNodeTexImage")
        texture.image = image
        uv = material.node_tree.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "CutterAtlas"
        material.node_tree.links.new(uv.outputs["UV"], texture.inputs["Vector"])
        shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        material.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    return missing, stacked

# Keep the historical module API for scripts importing UI operators and helpers.
# Registration loads widgets only when the extension enables terrain authoring.
_UI_EXPORTS = frozenset({
    "layer_material", "layer_label", "selected_layer", "editable_modes", "panel_root",
    "TerrainSubpanel", "menu_import", "menu_export", "CLASSES",
})


def __getattr__(name):
    if name.startswith("ANDERS_") or name in _UI_EXPORTS:
        from . import terrain_ui
        return getattr(terrain_ui, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register():
    from . import terrain_ui
    terrain_ui.register()
    try:
        if pack_edited_terrain_images not in bpy.app.handlers.save_pre:
            bpy.app.handlers.save_pre.append(pack_edited_terrain_images)
    except Exception:
        terrain_ui.unregister()
        raise


def unregister():
    from . import terrain_ui
    if pack_edited_terrain_images in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(pack_edited_terrain_images)
    terrain_ui.unregister()


# Preserve the original Python entry points for existing Blender scripts.
terrain_root = resolve_root
terrain_images = session_images
float_image = create_float_image
load_asset = load_texture_image
create_collision = create_collision_overlays
import_terrain = import_exchange
create_terrain = build_scene_from_exchange
evaluated_geometry = collect_evaluated_geometry
collision_grid = rasterize_collision
collect_terrain = capture_exchange
export_terrain = export_exchange
projected_heights = project_heights
fit_transform = compute_fit_transform
bake_selected = bake_selected_meshes
