"""FBX terrain packages and native Halo Wars terrain reconstruction."""
import hashlib
import json
import os
from pathlib import Path
from dataclasses import dataclass
import shutil
import tempfile
import textwrap

import bpy
import bmesh
import numpy as np
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from mathutils import Vector

from . import terrain, terrain_mesh, terrain_textures


VERSION = 1
ROLES = {"ground", "surface", "obstruction", "no_build", "movement"}
LANES = {"obstruction": 0, "no_build": 1, "movement": 3}


def resolve_grid_extent(context):
    roots = [obj for obj in context.scene.objects if obj.get("cutter_terrain_source")]
    root = terrain.resolve_root(context) if roots else None
    scale = root.get("cutter_tile_scale", 1.0) if root else 1.0
    chunks = getattr(context.scene, "cutter_world_chunks", root.get("cutter_grid_width", 128) // 64 if root else 2)
    return chunks * 64, scale, root


def update_footprint(scene, context):
    marker = next((obj for obj in scene.objects if obj.get("cutter_terrain_footprint")), None)
    if marker is None:
        return
    roots = [obj for obj in scene.objects if obj.get("cutter_terrain_source")]
    scale = roots[0].get("cutter_tile_scale", 1.0) if len(roots) == 1 else marker.get("cutter_tile_scale", 1.0)
    chunks = getattr(scene, "cutter_world_chunks", roots[0].get("cutter_grid_width", 128) // 64 if len(roots) == 1 else 2)
    extent = chunks * 64 * scale
    points = marker.data.splines[0].points
    for point, coordinate in zip(points, ((0,0,0,1),(extent,0,0,1),(extent,-extent,0,1),(0,-extent,0,1))):
        point.co = coordinate
    if marker.get("cutter_grid_lines", True):
        # The guide is a non-rendering curve, never part of the exported mesh.
        lines = marker.data.splines
        if len(lines) != 2 * chunks - 1:
            while len(lines) > 1:
                lines.remove(lines[-1])
            for _ in range(2 * (chunks - 1)):
                lines.new("POLY").points.add(1)
        for i in range(1, chunks):
            offset = i * 64 * scale
            across = lines[2 * i - 1].points
            across[0].co, across[1].co = (offset, 0, 0, 1), (offset, -extent, 0, 1)
            down = lines[2 * i].points
            down[0].co, down[1].co = (0, -offset, 0, 1), (extent, -offset, 0, 1)
    marker["cutter_tile_scale"] = scale


def show_footprint(context):
    cells, scale, _ = resolve_grid_extent(context)
    marker = next((obj for obj in context.scene.objects if obj.get("cutter_terrain_footprint")), None)
    if marker is None:
        curve = bpy.data.curves.new("Cutter World Footprint", "CURVE")
        curve.dimensions = "3D"
        spline = curve.splines.new("POLY")
        spline.points.add(3)
        spline.use_cyclic_u = True
        marker = bpy.data.objects.new("Cutter World Footprint", curve)
        context.scene.collection.objects.link(marker)
        marker["cutter_terrain_footprint"] = True
        marker.hide_render = True
        marker.show_in_front = True
        marker.hide_select = True
        marker.color = (1, 0.7, 0.05, 1)
    marker["cutter_tile_scale"] = scale
    marker.hide_set(False)
    update_footprint(context.scene, context)
    return marker


def selected_source_meshes(context):
    return [obj for obj in context.selected_objects if obj.type == "MESH" and not obj.get("cutter_terrain_source")
            and "cutter_collision_lane" not in obj]


def exceeds_grid_bounds(points, extent):
    values = np.asarray(points)
    return bool(len(values) and (np.any(values[:,0] < -0.002) or np.any(values[:,0] > extent + 0.002)
                                or np.any(values[:,1] < -extent - 0.002) or np.any(values[:,1] > 0.002)))


def check_bounds(context, objects, exchange, transform=None):
    extent = exchange["width"] * exchange["tile_scale"]
    for obj in objects:
        if not obj.data.polygons and not obj.modifiers:
            continue
        points, _, _ = terrain.collect_evaluated_geometry(context, [obj], transform)
        if exceeds_grid_bounds(points, extent):
            raise terrain.TerrainError(f"{obj.name} extends outside the {extent:g} x {extent:g} world. Fit uniformly or crop in Blender before importing")


def fit_sources(context, objects):
    cells, scale, root = resolve_grid_extent(context)
    ground = [obj for obj in objects if obj.get("cutter_fbx_role") == "ground"]
    if not ground:
        raise terrain.TerrainError("Assign a playable ground role before fitting the selected terrain meshes")
    if any(obj.get("cutter_terrain_source") for obj in objects):
        raise terrain.TerrainError("Use Resize Grid for native terrain. Select source meshes for Fit Uniformly")
    vertices, _, _ = terrain.collect_evaluated_geometry(context, ground)
    transform = terrain.compute_fit_transform(vertices, {"width": cells, "tile_scale": scale})
    for obj in objects:
        obj.matrix_world = transform @ obj.matrix_world
    context.view_layer.update()
    return transform


def crop_sources(context, objects):
    cells, scale, _ = resolve_grid_extent(context)
    extent = cells * scale
    if any(obj.get("cutter_terrain_source") for obj in objects):
        raise terrain.TerrainError("Crop source meshes, rather than the native terrain grid")
    prepared = []
    depsgraph = context.evaluated_depsgraph_get()
    try:
        for obj in objects:
            mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph)
            prepared.append((obj, mesh))
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                bm.transform(obj.matrix_world)
                for point, normal in (((0,0,0),(-1,0,0)),((extent,0,0),(1,0,0)),
                                      ((0,0,0),(0,1,0)),((0,-extent,0),(0,-1,0))):
                    bmesh.ops.bisect_plane(bm, geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                                          plane_co=point, plane_no=normal, dist=0.00001, clear_outer=True)
                bm.transform(obj.matrix_world.inverted())
                bm.to_mesh(mesh)
                mesh.update()
            finally:
                bm.free()
        if not any(mesh.polygons for _, mesh in prepared):
            raise terrain.TerrainError("The crop contains no terrain triangles; geometry was left unchanged")
    except Exception:
        for _, mesh in prepared: bpy.data.meshes.remove(mesh)
        raise
    for obj, mesh in prepared:
        if not mesh.polygons:
            bpy.data.objects.remove(obj, do_unlink=True)
            bpy.data.meshes.remove(mesh)
            continue
        obj.data = mesh
        obj.modifiers.clear()
    context.view_layer.update()


def draw_wrapped_hint(layout, context, message):
    # Fit the native sidebar rather than overflowing a long validation reason.
    width = max(18, int(context.region.width / (7.5 * context.preferences.system.ui_scale)) - 6)
    col = layout.column(align=True)
    for line in textwrap.wrap(message, width=width):
        col.label(text=line)


def draw_world_size(layout, context):
    try:
        cells, scale, root = resolve_grid_extent(context)
    except terrain.TerrainError:
        layout.label(text="Select one terrain session", icon="ERROR")
        return
    if root:
        blocked = root.get("cutter_resize_blocker", "")
        minimum = root.get("cutter_minimum_chunks", 2)
        if root.get("cutter_hide_heightfield"):
            blocked = "Resize before hiding the ground"
        native = root.get("cutter_grid_width", cells)
        count = native // 64
        layout.label(text=f"{native} x {native} samples")
        if scale != 1:
            layout.label(text=f"{native * scale:g} x {native * scale:g} world units")
        if blocked:
            layout.label(text="Original size only", icon="LOCKED")
            draw_wrapped_hint(layout, context, blocked)
        else:
            row = layout.row(align=True)
            row.enabled = context.mode == "OBJECT"
            for delta, caption, icon in ((-1, "Chunk", "REMOVE"), (1, "Chunk", "ADD")):
                item = row.row(align=True)
                item.enabled = minimum <= count + delta <= 62
                item.operator("anders.resize_terrain", text=caption, icon=icon).chunks = count + delta
            layout.label(text="One row and column at a time")
            if context.mode != "OBJECT":
                layout.label(text="Resize in Object Mode", icon="INFO")
            elif minimum > 2:
                layout.label(text=f"Objects require {minimum}+ chunks", icon="INFO")
            layout.label(text=f"Limit: {minimum}ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦ÃƒÂ¢Ã¢â€šÂ¬Ã…â€œ62  |  64 samples/chunk")
        resize = layout.column(align=True)
        resize.enabled = not blocked and context.mode == "OBJECT"
        resize.prop(context.scene, "cutter_world_chunks", text="Preview only", slider=True)
        if native != cells:
            resize.label(text=f"Target: {cells // 64} x {cells // 64} chunks")
            row = resize.row()
            row.enabled = cells >= minimum * 64
            row.operator("anders.resize_terrain", text="Apply Preview Size", icon="MOD_ARRAY").chunks = cells // 64
    else:
        layout.prop(context.scene, "cutter_world_chunks", text="Chunks", slider=True)
        layout.label(text=f"{cells} x {cells} samples")
    marker = next((ob for ob in context.scene.objects if ob.get("cutter_terrain_footprint")), None)
    if marker and not marker.hide_get():
        layout.operator("anders.terrain_world_bounds", text="Hide Chunk Grid", icon="HIDE_ON").operation = "HIDE"
    else:
        layout.operator("anders.terrain_world_bounds", text="Show Chunk Grid", icon="HIDE_OFF").operation = "SHOW"


def draw_selected_meshes(layout, context):
    try:
        cells, scale, root = resolve_grid_extent(context)
    except terrain.TerrainError:
        return
    objects = selected_source_meshes(context)
    if not objects:
        return
    extent = cells * scale
    points = [tuple(obj.matrix_world @ Vector(corner)) for obj in objects for corner in obj.bound_box]
    values = np.asarray(points)
    span = values.max(axis=0) - values.min(axis=0)
    layout.label(text=f"{len(objects)} selected  |  {span[0]:g} x {span[1]:g} units")
    if exceeds_grid_bounds(points, extent):
        layout.label(text="Outside terrain limits", icon="ERROR")
    ground = [obj for obj in objects if obj.get("cutter_fbx_role") == "ground"]
    row = layout.row(align=True)
    row.enabled = context.mode == "OBJECT"
    fit = row.row(align=True)
    fit.enabled = bool(ground)
    fit.operator("anders.terrain_world_bounds", text="Fit", icon="FULLSCREEN_ENTER").operation = "FIT"
    row.operator("anders.terrain_world_bounds", text="Crop", icon="MOD_BOOLEAN").operation = "CROP"
    if not ground:
        layout.label(text="Assign a Ground role to fit", icon="INFO")
    else:
        corners = np.asarray([tuple(obj.matrix_world @ Vector(corner)) for obj in ground for corner in obj.bound_box])
        width = max((corners.max(axis=0) - corners.min(axis=0))[:2])
        if width > 0:
            layout.label(text=f"Fit scale: {(cells - 1) * scale / width:.5g}")


class ANDERS_OT_terrain_world_bounds(bpy.types.Operator):
    bl_idname = "anders.terrain_world_bounds"
    bl_label = "Terrain World Bounds"
    bl_options = {"REGISTER", "UNDO"}
    operation: EnumProperty(items=(("SHOW", "Show", "Show the target world footprint"),
                                  ("HIDE", "Hide", "Hide the world boundary and chunk guides"),
                                  ("FIT", "Fit Uniformly", "Scale all selected source meshes using the playable ground bounds"),
                                  ("CROP", "Crop", "Cut selected source meshes at the target world boundary, preserving UVs")))

    def execute(self, context):
        if self.operation == "HIDE":
            for marker in context.scene.objects:
                if marker.get("cutter_terrain_footprint"):
                    marker.hide_set(True)
            return {"FINISHED"}
        try:
            objects = selected_source_meshes(context)
            if self.operation != "SHOW" and not objects:
                raise terrain.TerrainError("Select source terrain meshes to fit or crop")
            if self.operation == "FIT": fit_sources(context, objects)
            elif self.operation == "CROP": crop_sources(context, objects)
            show_footprint(context)
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest_path(path):
    return Path(path).with_suffix(".terrain.json")


def relative_file(folder, value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
        raise terrain.TerrainError(f"Invalid terrain package path: {value}")
    resolved = (folder / path).resolve()
    if not resolved.is_relative_to(folder.resolve()) or not resolved.is_file():
        raise terrain.TerrainError(f"Missing terrain package file: {value}")
    return resolved


@dataclass(frozen=True, slots=True)
class FbxPackage:
    """Layout and validated metadata for a Cutter terrain FBX companion set."""

    path: Path

    @classmethod
    def at(cls, path):
        return cls(Path(path).absolute())

    @property
    def manifest(self) -> Path:
        return manifest_path(self.path)

    @property
    def baseline_name(self) -> str:
        return self.path.stem + ".hwterrain"

    @property
    def texture_name(self) -> str:
        return self.path.stem + "_textures"

    def member(self, path: str) -> Path:
        return relative_file(self.path.parent, path)

    def new_metadata(self, baseline: Path, exchange: dict) -> dict:
        return dict(version=VERSION, game="hw1", baseline=baseline.name, baseline_sha256=digest(baseline),
                    width=exchange["width"], tile_scale=exchange["tile_scale"],
                    data_width=exchange["data_width"], data_scale=exchange["data_scale"],
                    layers=exchange["layers"], hide_heightfield=exchange.get("hide_heightfield", False),
                    objects=[], images=[])

    def read_metadata(self) -> dict | None:
        location = self.manifest
        if not location.exists():
            return None
        if location.stat().st_size > 16 * 1024 * 1024:
            raise terrain.TerrainError("Terrain FBX manifest exceeds 16 MiB")
        with location.open(encoding="utf-8") as stream:
            data = json.load(stream)
        if data.get("version") != VERSION or data.get("game") != "hw1":
            raise terrain.TerrainError("Unsupported terrain FBX package version or game")
        baseline = self.member(data["baseline"])
        if digest(baseline) != data["baseline_sha256"]:
            raise terrain.TerrainError("Terrain FBX baseline changed or is corrupt")
        identifiers = [item["id"] for item in data["objects"]]
        if len(identifiers) != len(set(identifiers)) or any(item["role"] not in ROLES for item in data["objects"]):
            raise terrain.TerrainError("Invalid terrain mesh identifiers or roles")
        for item in data["images"]:
            self.member(item["file"])
        return data


def read_manifest(path):
    return FbxPackage.at(path).read_metadata()


def load_fbx(path):
    before = set(bpy.data.objects)
    result = bpy.ops.import_scene.fbx(filepath=str(path), use_custom_props=True, use_anim=False,
                                    use_image_search=False, global_scale=1.0)
    objects = [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]
    if "FINISHED" not in result or not objects:
        raise terrain.TerrainError("The FBX contains no terrain meshes")
    return objects


def geometry_signature(context, obj):
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=context.evaluated_depsgraph_get())
    try:
        mesh.calc_loop_triangles()
        positions = np.asarray([tuple(obj.matrix_world @ vertex.co) for vertex in mesh.vertices])
        corners = []
        layers = sorted(mesh.uv_layers, key=lambda layer: layer.name)
        for face in mesh.loop_triangles:
            values = []
            for loop in face.loops:
                corner = list(positions[mesh.loops[loop].vertex_index])
                for layer in layers:
                    corner.extend(layer.data[loop].uv)
                values.append(tuple(np.rint(np.asarray(corner) * 10000).astype(np.int64)))
            # Preserve winding while accepting an arbitrary first corner and face order.
            corners.append(min(tuple(values[i:] + values[:i]) for i in range(3)))
        return hashlib.sha256(repr(sorted(corners)).encode("ascii")).hexdigest()
    finally:
        evaluated.to_mesh_clear()


def material_signature(obj):
    values = []
    for material in obj.data.materials:
        if not material:
            values.append(None)
            continue
        shader = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None) if material.use_nodes else None
        record = {}
        if shader:
            for name in ("Base Color", "Alpha", "Roughness", "Metallic", "Specular IOR Level", "Emission Color", "Emission Strength"):
                socket = shader.inputs[name]
                value = socket.default_value
                record[name] = [round(float(item), 5) for item in value] if hasattr(value, "__len__") else round(float(value), 5)
                if socket.is_linked:
                    node = socket.links[0].from_node
                    record[name + "_link"] = node.type
                    if node.type == "TEX_IMAGE" and node.image:
                        record[name + "_file"] = Path(bpy.path.abspath(node.image.filepath)).name
        values.append(record)
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()


def save_image(image, path):
    duplicate = bpy.data.images.new("Terrain FBX Image", width=image.size[0], height=image.size[1], alpha=True, float_buffer=image.is_float)
    try:
        duplicate.colorspace_settings.name = image.colorspace_settings.name
        pixels = np.empty(len(image.pixels), dtype=np.float32)
        image.pixels.foreach_get(pixels)
        duplicate.pixels.foreach_set(pixels)
        duplicate.update()
        duplicate.filepath_raw = str(path)
        duplicate.file_format = "PNG"
        duplicate.save()
    finally:
        bpy.data.images.remove(duplicate)


def _publish(staging, destination, names):
    backups, published = [], []
    try:
        for name in names:
            target = destination / name
            if target.exists():
                backup = staging / (name + ".previous")
                os.replace(target, backup)
                backups.append((backup, target))
            os.replace(staging / name, target)
            published.append(target)
    except Exception as error:
        failures = []
        for target in reversed(published):
            try:
                if target.is_dir(): shutil.rmtree(target)
                else: target.unlink()
            except OSError as cleanup_error: failures.append(str(cleanup_error))
        for backup, target in reversed(backups):
            try: os.replace(backup, target)
            except OSError as cleanup_error: failures.append(str(cleanup_error))
        if failures:
            recovery = Path(tempfile.mkdtemp(prefix=".terrain-fbx-recovery-", dir=destination))
            # Rename the entire staging tree before its temporary-directory owner cleans up.
            os.rename(staging, recovery / "files")
            raise terrain.TerrainError(f"FBX publication rollback failed. Recovery files: {recovery}. {'; '.join(failures)}") from error
        raise


class BlenderDataCheckpoint:
    """Own only Blender datablocks created after a particular operation began."""

    def __init__(self, stores):
        self.stores = tuple(stores)
        self.originals = tuple(set(store) for store in self.stores)

    def discard_created(self, selection=slice(None), *, unused_only=False):
        for store, previous in zip(self.stores[selection], self.originals[selection]):
            for item in set(store) - previous:
                if unused_only:
                    if item.users == 0:
                        store.remove(item)
                else:
                    store.remove(item, do_unlink=True)


class FbxImportTransaction:
    """Rollback incomplete package imports without touching scene originals."""

    def __init__(self, context):
        self.context = context
        self.data = BlenderDataCheckpoint((bpy.data.objects, bpy.data.collections, bpy.data.meshes,
                                          bpy.data.materials, bpy.data.images, bpy.data.curves))
        self.world_chunks = getattr(context.scene, "cutter_world_chunks", 2)
        self.selected = set(context.selected_objects)
        self.active = context.view_layer.objects.active

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        if error_type is None:
            return
        self.data.discard_created()
        if hasattr(self.context.scene, "cutter_world_chunks"):
            self.context.scene.cutter_world_chunks = self.world_chunks
        self.context.view_layer.update()
        for obj in self.context.view_layer.objects:
            if obj is not None:
                obj.select_set(obj in self.selected)
        self.context.view_layer.objects.active = self.active

    def discard_unused_import_data(self):
        self.data.discard_created(slice(2, 5), unused_only=True)


def _image_nodes(obj):
    for material in obj.data.materials:
        if material and material.use_nodes:
            for node in material.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image:
                    yield node


def _native_texture_path(image) -> str:
    path = image.get("hwek_ugx_texture_path", "")
    if not path:
        return ""
    path = path.replace("\\", "/")
    return "art/" + path if not path.startswith("art/") else path


class FbxExport:
    """Prepare FBX-only copies of a terrain, then publish the complete companion set."""

    def __init__(self, context, root, package: FbxPackage, staging: Path):
        self.context = context
        self.root = root
        self.package = package
        self.staging = staging
        self.texture_folder = staging / package.texture_name
        session = root["cutter_terrain_session"]
        self.sources = [obj for obj in context.scene.objects
                        if obj.type == "MESH" and obj.get("cutter_terrain_session") == session]
        self.sources.sort(key=lambda obj: (obj != root, obj.get("cutter_collision_lane", -1), obj.name))
        self.selected = list(context.selected_objects)
        self.active = context.view_layer.objects.active
        self.clones = []
        self.images = []
        self.materials = []
        self.surface_images = {}
        self.exchange = None
        self.data = None
        self.collection = None

    def write(self):
        self.texture_folder.mkdir()
        self.collection = bpy.data.collections.new("Terrain FBX Export")
        try:
            self.context.scene.collection.children.link(self.collection)
            baseline = self.staging / self.package.baseline_name
            self.exchange = terrain.export_exchange(self.context, self.root, str(baseline))
            check_bounds(self.context, self.sources, self.exchange)
            self.data = self.package.new_metadata(baseline, self.exchange)
            self.export_layer_images()
            self.export_surface_images()
            self.clone_scene()
            self.export_geometry()
            self.publish()
            return self.data
        finally:
            self.cleanup()

    def export_layer_images(self):
        for index, image in enumerate(terrain.session_images(self.root)):
            role = image["cutter_terrain_role"]
            ext = "png" if role == "mask" else "dds"
            name = f"{self.package.texture_name}/image_{index:03d}.{ext}"
            destination = self.staging / name
            slot = image["cutter_terrain_index"]
            if role == "mask":
                save_image(image, destination)
            else:
                payload = self.exchange["assets"][slot]["bytes"]
                destination.write_bytes(terrain_textures.native_to_dds(payload))
            self.data["images"].append(dict(file=name, sha256=digest(destination), role=role, index=slot))

    def export_surface_images(self):
        assets_by_path = {asset["path"]: asset for asset in self.exchange["assets"]}
        for source in self.sources:
            for node in _image_nodes(source):
                image = node.image
                path = _native_texture_path(image)
                if not path or path in self.surface_images:
                    continue
                asset = assets_by_path.get(path)
                if asset is None:
                    payload = terrain_mesh._texture_bytes(image)
                    asset = next((candidate for candidate in self.exchange["assets"]
                                  if candidate["usage"] == 14 and
                                  terrain_textures.native_to_dds(candidate["bytes"]) == payload), None)
                if asset is None:
                    raise terrain.TerrainError(f"Retained surface texture has no native package asset: {path}")
                name = f"{self.package.texture_name}/surface_{len(self.surface_images):03d}.dds"
                destination = self.staging / name
                destination.write_bytes(terrain_textures.native_to_dds(asset["bytes"]))
                self.data["images"].append(dict(file=name, sha256=digest(destination),
                                                role="surface", path=asset["path"]))
                preview = terrain.anders.image_from_ddx(str(destination), image.colorspace_settings.name == "Non-Color")
                self.images.append(preview)
                preview.colorspace_settings.name = image.colorspace_settings.name
                self.surface_images[path] = preview

    def clone_scene(self):
        depsgraph = self.context.evaluated_depsgraph_get()
        for index, source in enumerate(self.sources):
            role = "ground" if source == self.root else next(
                (name for name, lane in LANES.items() if source.get("cutter_collision_lane") == lane), "surface")
            clone = source.copy()
            self.clones.append(clone)
            clone.data = bpy.data.meshes.new_from_object(source.evaluated_get(depsgraph),
                                                        preserve_all_data_layers=True, depsgraph=depsgraph)
            clone.parent = None
            clone.matrix_world = source.matrix_world.copy()
            clone.modifiers.clear()
            clone.hide_render = False
            clone.hide_viewport = False
            clone.hide_set(False)
            self.collection.objects.link(clone)
            identifier = f"terrain_{index}"
            name = terrain_mesh.authored_name(source) if role == "surface" else source.name
            clone["cutter_fbx_id"] = identifier
            clone["cutter_fbx_role"] = role
            clone["cutter_fbx_name"] = name
            item = dict(id=identifier, role=role, name=name)
            if role == "surface":
                item["geometry"] = geometry_signature(self.context, clone)
                item["instance"] = json.loads(source["cutter_terrain_mesh_instance"])
                self.copy_surface_materials(source, clone)
            elif role == "ground":
                self.prepare_ground_preview(clone)
            self.data["objects"].append(item)

    def copy_surface_materials(self, source, clone):
        clone.data.materials.clear()
        for original in source.data.materials:
            if original is None:
                continue
            material = original.copy()
            self.materials.append(material)
            clone.data.materials.append(material)
            if material.use_nodes:
                for node in material.node_tree.nodes:
                    if node.type == "TEX_IMAGE" and node.image:
                        preview = self.surface_images.get(_native_texture_path(node.image))
                        if preview is not None:
                            node.image = preview

    def prepare_ground_preview(self, clone):
        mesh = clone.data
        ids = mesh.attributes.get("cutter_sample")
        if not ids:
            raise terrain.TerrainError("Native ground sample identifiers were removed; resample before FBX export")
        uv = mesh.uv_layers.new(name="CutterSample")
        width = self.exchange["width"]
        indices = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", indices)
        samples = np.empty(len(mesh.vertices), dtype=np.int32)
        ids.data.foreach_get("value", samples)
        samples = samples[indices]
        values = np.column_stack(((samples // width + 0.5) / width,
                                  (samples % width + 0.5) / width)).astype(np.float32)
        uv.data.foreach_set("uv", values.reshape(-1))
        # Standard FBX readers get a preview; Anders restores the native shader.
        atlas = next((asset for asset in self.exchange["assets"] if asset["usage"] == 6), None)
        if not atlas:
            return
        preview = terrain.load_texture_image(atlas, "fbx-preview", 0)
        self.images.append(preview)
        destination = self.texture_folder / "preview.dds"
        destination.write_bytes(terrain_textures.native_to_dds(atlas["bytes"]))
        preview.filepath_raw = str(destination)
        material = bpy.data.materials.new("Terrain Preview")
        self.materials.append(material)
        material.use_nodes = True
        tree = material.node_tree
        shader = tree.nodes.get("Principled BSDF")
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = preview
        uv_node = tree.nodes.new("ShaderNodeUVMap")
        uv_node.uv_map = "CutterAtlas"
        tree.links.new(uv_node.outputs["UV"], node.inputs["Vector"])
        tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
        mesh.materials.clear()
        mesh.materials.append(material)
        mesh.uv_layers.active = mesh.uv_layers.get("CutterAtlas")

    def export_geometry(self):
        destination = self.staging / self.package.path.name
        bpy.ops.object.select_all(action="DESELECT")
        for obj in self.clones:
            obj.select_set(True)
        self.context.view_layer.objects.active = self.clones[0]
        result = bpy.ops.export_scene.fbx(filepath=str(destination), use_selection=True,
                    object_types={"MESH"}, use_mesh_modifiers=True, use_custom_props=True,
                    bake_anim=False, add_leaf_bones=False, axis_forward="-Z", axis_up="Y",
                    global_scale=1.0, apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS",
                    path_mode="COPY", embed_textures=False)
        if "FINISHED" not in result:
            raise terrain.TerrainError("Blender could not export the terrain FBX")
        # Record the material representation FBX actually carries after shader conversion.
        checkpoint = BlenderDataCheckpoint((bpy.data.objects, bpy.data.meshes,
                                            bpy.data.materials, bpy.data.images))
        try:
            proxies = load_fbx(destination)
            signatures = {obj.get("cutter_fbx_id"): material_signature(obj) for obj in proxies}
            for item in self.data["objects"]:
                if item["role"] == "surface":
                    item["material"] = signatures[item["id"]]
        finally:
            checkpoint.discard_created()

    def publish(self):
        manifest = self.staging / self.package.manifest.name
        manifest.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
        read_manifest(self.staging / self.package.path.name)
        # Publish the manifest last, after all its dependencies exist.
        names = [entry.name for entry in self.staging.iterdir() if entry.name != manifest.name]
        _publish(self.staging, self.package.path.parent, names + [manifest.name])

    def cleanup(self):
        for obj in self.clones:
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        if self.collection is not None:
            bpy.data.collections.remove(self.collection)
        for material in self.materials:
            bpy.data.materials.remove(material)
        for image in self.images:
            bpy.data.images.remove(image)
        bpy.ops.object.select_all(action="DESELECT")
        for obj in self.selected:
            if obj.name in self.context.scene.objects:
                obj.select_set(True)
        self.context.view_layer.objects.active = self.active


def export_package(context, root, path):
    package = FbxPackage.at(path)
    if package.path.suffix.lower() != ".fbx":
        raise terrain.TerrainError("Terrain FBX export requires a .fbx filename")
    package.path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".terrain-fbx-", dir=package.path.parent) as temporary:
        return FbxExport(context, root, package, Path(temporary)).write()


def _restore_ground(context, root, source, exchange, resample=False, policy="REJECT", holes="KEEP"):
    mesh = source.evaluated_get(context.evaluated_depsgraph_get()).to_mesh()
    try:
        samples = mesh.uv_layers.get("CutterSample")
        if resample:
            vertices, faces, _, _ = terrain.collect_evaluated_geometry(context, [source])
            projected, _, _ = terrain.project_heights(vertices, faces, exchange, policy, holes)
            heights = projected[:, :, 1]
        else:
            if not samples:
                raise terrain.TerrainError("FBX ground sample coordinates were removed. Enable Resample Ground to import changed topology")
            width = exchange["width"]
            uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
            samples.data.foreach_get("uv", uvs)
            uvs = np.floor(uvs.reshape(-1, 2) * width).astype(np.int32)
            if np.any(uvs < 0) or np.any(uvs >= width):
                raise terrain.TerrainError("Invalid FBX ground sample coordinates")
            indices = np.empty(len(mesh.loops), dtype=np.int32)
            mesh.loops.foreach_get("vertex_index", indices)
            sample_ids = uvs[:, 0] * width + uvs[:, 1]
            mapped = np.full(len(mesh.vertices), -1, dtype=np.int32)
            np.maximum.at(mapped, indices, sample_ids)
            if np.any(mapped[indices] != sample_ids):
                raise terrain.TerrainError("FBX ground vertex has conflicting sample coordinates")
            points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", points)
            matrix = np.asarray(source.matrix_world)
            points = points.reshape(-1, 3) @ matrix[:3,:3].T + matrix[:3,3]
            baseline = exchange["positions"].reshape(-1, 3)
            if np.any(mapped < 0) or np.any(np.abs(points[:, [0, 1]] - baseline[mapped][:, [0, 2]] * (1, -1)) > 0.001):
                raise terrain.TerrainError("Ground moved horizontally. Enable Resample Ground to review the new geometry")
            low = np.full(width * width, np.inf)
            high = np.full(width * width, -np.inf)
            np.minimum.at(low, mapped, points[:, 2])
            np.maximum.at(high, mapped, points[:, 2])
            if not np.isfinite(low).all() or np.any(high - low > 0.001):
                raise terrain.TerrainError("Ground samples are missing or have conflicting heights")
            mesh.calc_loop_triangles()
            actual = np.sort(np.asarray([mapped[list(face.vertices)] for face in mesh.loop_triangles]), axis=1)
            expected = np.sort(np.asarray([tuple(face.vertices) for face in root.data.polygons]), axis=1)
            ordered = lambda values: values[np.lexsort(values.T[::-1])]
            if actual.shape != expected.shape or not np.array_equal(ordered(actual), ordered(expected)):
                raise terrain.TerrainError("Ground topology changed. Enable Resample Ground to import it")
            heights = low.reshape(width, width)
        points = np.empty(len(root.data.vertices) * 3, dtype=np.float32)
        root.data.vertices.foreach_get("co", points)
        values = heights.reshape(-1)
        original = exchange["positions"][:, :, 1].reshape(-1)
        points[2::3] = np.where(np.abs(values - original) < 0.0001, original, values)
        root.data.vertices.foreach_set("co", points)
        root.data.update()
    finally:
        source.evaluated_get(context.evaluated_depsgraph_get()).to_mesh_clear()


class FbxImport:
    """Reconcile edited FBX meshes and images with their native terrain baseline."""

    def __init__(self, context, package: FbxPackage, data: dict):
        self.context = context
        self.package = package
        self.data = data
        self.incoming = load_fbx(package.path)
        self.by_id = {}
        self.used = set()
        self.renames = []
        for obj in self.incoming:
            identifier = obj.get("cutter_fbx_id")
            if identifier in self.by_id:
                raise terrain.TerrainError(f"Duplicate FBX terrain mesh identifier: {identifier}")
            if identifier:
                self.by_id[identifier] = obj
        self.baseline = package.member(data["baseline"])
        self.exchange = terrain.exchange_format.read(str(self.baseline))
        self.root = terrain.import_exchange(context, str(self.baseline))
        self.collection = self.root.users_collection[0]
        self.session = self.root["cutter_terrain_session"]
        self.retained = [obj for obj in self.session_objects() if "cutter_terrain_mesh_instance" in obj]

    def session_objects(self):
        return [obj for obj in self.context.scene.objects if obj.get("cutter_terrain_session") == self.session]

    def restore_objects(self, *, collision: bool, resample: bool, policy: str, holes: str):
        for item in self.data["objects"]:
            obj = self.by_id.get(item["id"])
            role = item["role"]
            if obj:
                self.used.add(obj)
            if role == "ground":
                if obj is None:
                    raise terrain.TerrainError("The FBX ground mesh was deleted")
                _restore_ground(self.context, self.root, obj, self.exchange, resample, policy, holes)
            elif role in LANES:
                if collision:
                    self.restore_collision(obj, LANES[role])
            elif role == "surface":
                self.restore_surface(obj, item)
        for obj in self.incoming:
            if obj in self.used:
                continue
            if obj.get("cutter_fbx_role") != "surface":
                raise terrain.TerrainError(f"Unassigned FBX mesh: {obj.name}. Assign it as a terrain surface or use external import")
            obj["cutter_terrain_mesh_instance"] = "{}"
            self.adopt_mesh(obj)

    def adopt_mesh(self, obj):
        obj["cutter_terrain_session"] = self.session
        for owner in list(obj.users_collection):
            owner.objects.unlink(obj)
        self.collection.objects.link(obj)

    def restore_collision(self, obj, lane: int):
        for old in self.session_objects():
            if old.get("cutter_collision_lane") == lane:
                bpy.data.objects.remove(old, do_unlink=True)
        if obj is not None:
            obj["cutter_collision_lane"] = lane
            self.adopt_mesh(obj)

    def restore_surface(self, obj, item: dict):
        old = next((candidate for candidate in self.retained
                    if json.loads(candidate["cutter_terrain_mesh_instance"]) == item["instance"]), None)
        if old is None:
            raise terrain.TerrainError("Retained terrain surface has no native baseline")
        self.retained.remove(old)
        if obj is None:
            bpy.data.objects.remove(old, do_unlink=True)
            return
        if material_signature(obj) != item["material"]:
            raise terrain.TerrainError(f"FBX material changed on {obj.name}. Edit its companion texture images or use external import to compile new materials")
        if geometry_signature(self.context, obj) != item["geometry"]:
            native_materials = list(old.data.materials)
            depsgraph = self.context.evaluated_depsgraph_get()
            old.data = bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph),
                                                       preserve_all_data_layers=True, depsgraph=depsgraph)
            old.matrix_world = obj.matrix_world.copy()
            old.data.materials.clear()
            for material in native_materials:
                old.data.materials.append(material)
        if old.name in bpy.data.objects:
            name = obj.get("cutter_fbx_name", item["name"])
            self.renames.append((old, name if obj.name.startswith(name + ".") or obj.name == name else obj.name))

    def restore_images(self):
        image_targets = {(image["cutter_terrain_role"], image["cutter_terrain_index"]): image
                         for image in terrain.session_images(self.root)}
        surface_targets = {}
        for obj in self.session_objects():
            for node in _image_nodes(obj):
                path = _native_texture_path(node.image)
                if path:
                    surface_targets.setdefault(path, []).append(node.image)
        for item in self.data["images"]:
            location = self.package.member(item["file"])
            if digest(location) == item["sha256"]:
                continue
            if item["role"] == "surface":
                targets = surface_targets.get(item["path"], [])
            else:
                targets = [image_targets.get((item["role"], item["index"]))]
            targets = list({image for image in targets if image is not None})
            if not targets:
                if item["role"] == "surface":
                    continue  # Its last surface may have been deleted.
                raise terrain.TerrainError("Edited terrain image has no native channel")
            if location.suffix.lower() == ".dds":
                self.replace_native_image(item, location, targets)
            else:
                self.copy_image_pixels(item, location, targets)

    def replace_native_image(self, item: dict, location: Path, targets):
        surface = item["role"] == "surface"
        index = (next(i for i, asset in enumerate(self.exchange["assets"]) if asset["path"] == item["path"])
                 if surface else item["index"])
        asset = self.exchange["assets"][index]
        asset["bytes"] = terrain_textures.dds_to_native(asset["bytes"], location.read_bytes())
        for target in targets:
            replacement = terrain.load_texture_image(asset, self.session, index)
            replacement.colorspace_settings.name = target.colorspace_settings.name
            if surface:
                for key in list(replacement.keys()):
                    if key.startswith("cutter_terrain_"):
                        del replacement[key]
                for key in target.keys():
                    replacement[key] = target[key]
                terrain_mesh.cache_native_texture(replacement, asset["bytes"])
            else:
                target["cutter_terrain_session"] = ""
            for obj in self.session_objects():
                for node in _image_nodes(obj):
                    if node.image == target:
                        node.image = replacement

    @staticmethod
    def copy_image_pixels(item: dict, location: Path, targets):
        image = bpy.data.images.load(str(location), check_existing=False)
        try:
            for target in targets:
                image.colorspace_settings.name = target.colorspace_settings.name
                if tuple(image.size) != tuple(target.size):
                    raise terrain.TerrainError(f"Edited image must retain its native dimensions: {item['file']}")
                pixels = np.empty(len(image.pixels), dtype=np.float32)
                image.pixels.foreach_get(pixels)
                target.pixels.foreach_set(pixels)
                target.update()
        finally:
            bpy.data.images.remove(image)

    def restore_settings(self):
        material = self.root.data.materials[0]
        for index, layer in enumerate(self.data["layers"]):
            for key, value in layer.items():
                material[f"cutter_layer_{index}_{key}"] = value
            tiling = material.node_tree.nodes.get(f"Cutter Tiling {index}")
            if tiling:
                tiling.inputs[1].default_value = (layer["u_scale"], layer["v_scale"], 1)
        surfaces_remain = any("cutter_terrain_mesh_instance" in obj for obj in self.session_objects())
        self.root["cutter_hide_heightfield"] = bool(self.data["hide_heightfield"] and surfaces_remain)
        self.root.hide_render = self.root["cutter_hide_heightfield"]
        self.root.display_type = "WIRE" if self.root.hide_render else "TEXTURED"

    def finish_geometry(self, transaction: FbxImportTransaction):
        for obj in self.incoming:
            if obj.get("cutter_terrain_session") != self.session:
                bpy.data.objects.remove(obj, do_unlink=True)
        for obj, name in self.renames:
            obj.name = name
            obj["cutter_terrain_mesh_name"] = name
            obj["cutter_terrain_mesh_display_name"] = obj.name
        transaction.discard_unused_import_data()
        bpy.ops.object.select_all(action="DESELECT")
        self.root.select_set(True)
        self.context.view_layer.objects.active = self.root
        self.context.view_layer.update()
        check_bounds(self.context, [obj for obj in self.session_objects() if obj.type == "MESH"], self.exchange)

    def persist_native_images(self):
        changed = any(Path(item["file"]).suffix.lower() == ".dds" and
                      digest(self.package.member(item["file"])) != item["sha256"] for item in self.data["images"])
        if not changed:
            return
        original = terrain.exchange_format.read(str(self.baseline))
        diffuse_changed = any(a["usage"] == 0 and a["bytes"] != b["bytes"]
                              for a, b in zip(self.exchange["assets"], original["assets"]))
        if not self.exchange["baked_materials"] and diffuse_changed:
            if any(layer["blend_op"] != 0 for layer in self.exchange["layers"]):
                raise terrain.TerrainError("Painting layer DDS textures currently requires additive native layers")
            atlas = next(asset for asset in self.exchange["assets"] if asset["usage"] == 6)
            atlas["bytes"] = terrain.bake_material_atlas(self.context, [self.root], None, self.exchange)
        baked = str(self.baseline) + "." + str(terrain.uuid.uuid4()) + ".baked.hwterrain"
        terrain.exchange_format.write(baked, self.exchange)
        self.root["cutter_baked_exchange"] = baked


def import_package(context, path, *, collision=True, resample=False, policy="REJECT", holes="KEEP"):
    package = FbxPackage.at(path)
    data = package.read_metadata()
    if data is None:
        raise terrain.TerrainError("FBX has no terrain companion data. Use external FBX import in Cutter")
    with FbxImportTransaction(context) as transaction:
        edit = FbxImport(context, package, data)
        edit.restore_objects(collision=collision, resample=resample, policy=policy, holes=holes)
        edit.restore_images()
        edit.restore_settings()
        edit.finish_geometry(transaction)
        edit.persist_native_images()
        show_footprint(context)
        return edit.root


def convert_package(context, source, target, output, **options):
    package = FbxPackage.at(source)
    data = package.read_metadata()
    if data is None:
        raise terrain.TerrainError("FBX has no terrain companion data. Use external FBX import in Cutter")
    original = terrain.exchange_format.read(str(package.member(data["baseline"])))
    current = terrain.exchange_format.read(target)
    if original["identity"] != current["identity"] or original["sources"] != current["sources"]:
        raise terrain.TerrainError("Terrain changed since FBX export, or belongs to another scenario. Export a fresh package or use external import")
    root = import_package(context, source, **options)
    return terrain.export_exchange(context, root, output)


class ANDERS_OT_terrain_fbx_role(bpy.types.Operator):
    bl_idname = "anders.terrain_fbx_role"
    bl_label = "Assign Terrain FBX Role"
    bl_options = {"REGISTER", "UNDO"}
    role: EnumProperty(name="Role", items=tuple((role, role.replace("_", " ").title(), "Terrain FBX mesh role") for role in sorted(ROLES)), default="surface")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        try:
            objects = [obj for obj in context.selected_objects if obj.type == "MESH"]
            if not objects: raise terrain.TerrainError("Select a terrain mesh to assign its FBX role")
            roots = [obj for obj in context.scene.objects if obj.get("cutter_terrain_source")]
            for obj in objects:
                obj["cutter_fbx_role"] = self.role
                if len(roots) == 1 and self.role == "surface":
                    obj["cutter_terrain_session"] = roots[0]["cutter_terrain_session"]
                    if "cutter_terrain_mesh_instance" not in obj: obj["cutter_terrain_mesh_instance"] = "{}"
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


def assign_roles(objects, ground_names, collision_names):
    names = {obj.name: obj for obj in objects}
    assignments = {"ground": ground_names, **collision_names}
    for role, selection in assignments.items():
        for name in filter(None, (name.strip() for name in selection.split(";"))):
            if name not in names:
                raise terrain.TerrainError(f"FBX mesh does not exist: {name}")
            names[name]["cutter_fbx_role"] = role
    for obj in objects:
        if obj.get("cutter_fbx_role") not in ROLES:
            obj["cutter_fbx_role"] = "surface"


def apply_external_collision(context, root, objects, transform):
    session = root["cutter_terrain_session"]
    roles = {obj.get("cutter_fbx_role") for obj in objects}
    for role, lane in LANES.items():
        if role not in roles: continue
        for old in list(context.scene.objects):
            if old.get("cutter_terrain_session") == session and old.get("cutter_collision_lane") == lane:
                bpy.data.objects.remove(old, do_unlink=True)
        for obj in objects:
            if obj.get("cutter_fbx_role") == role:
                obj["cutter_terrain_session"] = session
                obj["cutter_collision_lane"] = lane
                if transform is not None: obj.matrix_world = transform @ obj.matrix_world
    context.view_layer.update()


class ANDERS_OT_import_terrain_fbx(bpy.types.Operator, ImportHelper):
    bl_idname = "anders.import_terrain_fbx"
    bl_label = "Import Cutter Terrain FBX"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".fbx"
    filter_glob: StringProperty(default="*.fbx", options={"HIDDEN"})
    collision: BoolProperty(name="Import Collision", default=True)
    resample: BoolProperty(name="Resample Ground", default=False)

    def execute(self, context):
        try:
            import_package(context, self.filepath, collision=self.collision, resample=self.resample)
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


class ANDERS_OT_export_terrain_fbx(bpy.types.Operator, ExportHelper):
    bl_idname = "anders.export_terrain_fbx"
    bl_label = "Export Cutter Terrain FBX"
    filename_ext = ".fbx"
    filter_glob: StringProperty(default="*.fbx", options={"HIDDEN"})

    def execute(self, context):
        try:
            export_package(context, terrain.resolve_root(context), self.filepath)
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


def menu_import(self, context):
    self.layout.operator(ANDERS_OT_import_terrain_fbx.bl_idname, text="Cutter Terrain FBX (.fbx)")


def menu_export(self, context):
    self.layout.operator(ANDERS_OT_export_terrain_fbx.bl_idname, text="Cutter Terrain FBX (.fbx)")


CLASSES = (ANDERS_OT_import_terrain_fbx, ANDERS_OT_export_terrain_fbx, ANDERS_OT_terrain_fbx_role, ANDERS_OT_terrain_world_bounds)


_registered_classes = []
_registered_menus = []
_owns_world_chunks = False


def register():
    global _owns_world_chunks
    if _registered_classes or _registered_menus or _owns_world_chunks:
        return
    try:
        bpy.types.Scene.cutter_world_chunks = IntProperty(name="World Size", min=2, max=62, default=2,
            description="Target side length in 64-cell chunks, 128 through 3968 cells. Use Resize Grid to apply the preview",
            update=update_footprint)
        _owns_world_chunks = True
        for cls in CLASSES:
            bpy.utils.register_class(cls)
            _registered_classes.append(cls)
        for menu, callback in ((bpy.types.TOPBAR_MT_file_import, menu_import),
                               (bpy.types.TOPBAR_MT_file_export, menu_export)):
            menu.append(callback)
            _registered_menus.append((menu, callback))
    except Exception:
        unregister()
        raise


def unregister():
    global _owns_world_chunks
    while _registered_menus:
        menu, callback = _registered_menus.pop()
        menu.remove(callback)
    while _registered_classes:
        cls = _registered_classes.pop()
        if getattr(cls, "is_registered", False):
            bpy.utils.unregister_class(cls)
    if _owns_world_chunks:
        if hasattr(bpy.types.Scene, "cutter_world_chunks"):
            del bpy.types.Scene.cutter_world_chunks
        _owns_world_chunks = False


# Preserve the original Python entry points for existing Blender scripts.
target_footprint = resolve_grid_extent
source_selection = selected_source_meshes
outside_footprint = exceeds_grid_bounds
wrap_hint = draw_wrapped_hint
