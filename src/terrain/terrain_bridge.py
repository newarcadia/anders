"""Background terrain conversion used by Cutter's file import dialog."""
import argparse
import importlib
import os
import sys

import bpy
import numpy as np
from . import terrain


def import_meshes(path, bitmap_root="", selected_only=False, materials=True):
    extension = os.path.splitext(path)[1].lower()
    if extension == ".blend":
        bpy.ops.wm.open_mainfile(filepath=path)
        source = bpy.context.selected_objects if selected_only else bpy.context.scene.objects
        objects = [obj for obj in source if obj.type == "MESH" and not obj.get("cutter_terrain_source") and "cutter_collision_lane" not in obj]
        if not objects:
            raise terrain.TerrainError("No source terrain meshes are selected in the saved Blender scene" if selected_only else "The Blender scene contains no source terrain meshes")
        return objects
    if selected_only:
        raise terrain.TerrainError("Saved mesh selection requires a Blender scene. Open the source in Blender, select ground meshes and save a .blend file")
    before = set(bpy.data.objects)
    if extension in (".gltf", ".glb"):
        result = bpy.ops.import_scene.gltf(filepath=path)
    elif extension == ".fbx":
        result = bpy.ops.import_scene.fbx(filepath=path, use_custom_props=True, use_anim=False, use_image_search=False)
    elif extension == ".rmf":
        import addon_utils
        candidates = [module for module in addon_utils.modules() if os.path.isfile(os.path.join(os.path.dirname(module.__file__), "src", "SceneReader.py"))]
        if len(candidates) != 1:
            raise terrain.TerrainError("Install the Reclaimer RMF importer for this Blender version before importing RMF terrain")
        name = candidates[0].__name__
        reader = importlib.import_module(name + ".src.SceneReader").SceneReader
        builder_type = importlib.import_module(name + ".src.SceneBuilder").SceneBuilder
        options_type = importlib.import_module(name + ".src.ImportOptions").ImportOptions
        interface = importlib.import_module(name + ".blender.BlenderInterface").BlenderInterface
        scene = reader.open_scene(path)
        options = options_type(scene)
        options.IMPORT_BONES = False
        options.IMPORT_MARKERS = False
        if bitmap_root:
            options.BITMAP_ROOT = bitmap_root
            options.BITMAP_EXT = ".dds"
            original_texture_path = options.texture_path
            def texture_path(texture):
                relative = texture.name.replace("\\", "/")
                candidate = os.path.join(bitmap_root, *relative.split("/")) + ".dds"
                return candidate if os.path.isfile(candidate) else original_texture_path(texture)
            options.texture_path = texture_path
        importer = interface()
        if materials:
            from . import terrain_rmf
            original_create = importer.create_material
            def create_material(source):
                material = original_create(source)
                terrain_rmf.repair_material(importer.material_builder, source, material)
                return material
            importer.create_material = create_material
        builder = builder_type(importer, scene, options=options)
        queue = builder.begin_create_scene()
        while not queue.finished():
            queue.execute_batch(0.1)
        if queue.error:
            raise queue.error
        builder.end_create_scene()
        result = {"FINISHED"}
    elif extension in (".scenario_structure_bsp", ".bsp", ".jms", ".ass"):
        import addon_utils
        candidates = [module for module in addon_utils.modules() if module.__name__.endswith("io_scene_halo")]
        if len(candidates) != 1:
            raise terrain.TerrainError("Install Halo Asset Blender Development Toolset for BSP tags, JMS or ASS. For Halo 3, ODST and Reach, extract the BSP to RMF with Reclaimer")
        addon_utils.enable(candidates[0].__name__, default_set=False)
        if extension in (".scenario_structure_bsp", ".bsp"):
            # The tag importer uses a multi-file picker in Blender 4.1 and newer.
            result = bpy.ops.import_scene.tag(directory=os.path.dirname(path) + os.sep, files=[{"name": os.path.basename(path)}], game_title="auto")
        else:
            operation = getattr(bpy.ops.import_scene, extension[1:])
            result = operation(filepath=path)
    else:
        raise terrain.TerrainError("Unsupported terrain source. Extract .map BSP geometry to RMF with Reclaimer first")
    objects = [obj for obj in set(bpy.data.objects) - before if obj.type == "MESH"]
    if "FINISHED" not in result or not objects:
        raise terrain.TerrainError("The selected file did not import any terrain meshes")
    return objects


def native_path(path):
    if os.name != "nt" and len(path) > 2 and path[1:3] in (":\\", ":/"):
        prefix = os.environ.get("WINEPREFIX") or os.environ.get("STEAM_COMPAT_DATA_PATH", "")
        if prefix and not os.path.isdir(os.path.join(prefix, "dosdevices")):
            prefix = os.path.join(prefix, "pfx")
        drive = path[0].lower()
        if drive == "z":
            return "/" + path[3:].replace("\\", "/")
        if prefix:
            return os.path.join(prefix, "dosdevices", drive + ":", path[3:].replace("\\", "/"))
        raise terrain.TerrainError("Cannot resolve the Cutter path in native Blender; launch Cutter with its Proton prefix environment")
    return path


def convert(source, target, output, policy="REJECT", holes="KEEP", fit=True, materials=True, bitmap_root="", selected_only=False, preserve_meshes=False,
            external_fbx=False, collision=True, resample=False, ground_names="", collision_names=None):
    source, target, output = (native_path(path) for path in (source, target, output))
    from . import terrain_fbx
    if os.path.splitext(source)[1].lower() == ".fbx" and not external_fbx and terrain_fbx.read_manifest(source):
        exchange = terrain_fbx.convert_package(bpy.context, source, target, output, collision=collision,
                                              resample=resample, policy=policy, holes=holes)
        report(exchange, output, "FBX round trip", target=target)
        return exchange
    objects = import_meshes(os.path.abspath(source), native_path(bitmap_root), selected_only, materials)
    if os.path.splitext(source)[1].lower() == ".fbx":
        terrain_fbx.assign_roles(objects, ground_names, collision_names or {})
        render_objects = [obj for obj in objects if obj.get("cutter_fbx_role") not in terrain_fbx.LANES]
        ground = [obj for obj in render_objects if obj.get("cutter_fbx_role") == "ground"]
        if not ground:
            raise terrain.TerrainError("Select at least one playable ground mesh before importing FBX terrain")
    else:
        render_objects, ground = objects, objects
    if materials:
        visited = set()
        def verify_textures(tree):
            if not tree or tree in visited:
                return
            visited.add(tree)
            for node in tree.nodes:
                if node.type == "GROUP":
                    verify_textures(node.node_tree)
                if node.type == "TEX_IMAGE" and any(socket.is_linked for socket in node.outputs):
                    image = node.image
                    if image is None or (image.source == "GENERATED" and tuple(image.size) == (1, 1) and image.name.lower().endswith((".dds", ".ddx"))):
                        raise terrain.TerrainError(f"Missing source material texture: {image.name if image else node.name}. Export the bitmaps and choose their folder, or import geometry without baking colors")
        for obj in objects:
            for material in obj.data.materials:
                if material and material.use_nodes:
                    verify_textures(material.node_tree)
    root = terrain.import_exchange(bpy.context, os.path.abspath(target))
    transform = terrain.compute_fit_transform(terrain.collect_evaluated_geometry(bpy.context, ground)[0], terrain.exchange_format.read(target)) if fit else None
    if os.path.splitext(source)[1].lower() == ".fbx":
        terrain_fbx.check_bounds(bpy.context, objects, terrain.exchange_format.read(target), transform)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in ground:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = ground[0]
    missing, stacked = terrain.bake_selected_meshes(bpy.context, root, policy, holes, fit, materials and not preserve_meshes)
    exchange = terrain.export_exchange(bpy.context, root, os.path.abspath(output))
    if preserve_meshes:
        from . import terrain_mesh
        assets, meshes = terrain_mesh.export_meshes(bpy.context, render_objects, transform, materials=materials)
        exchange["assets"] = [asset for asset in exchange["assets"] if asset["usage"] < 13] + assets
        exchange["meshes"] = meshes
        exchange["hide_heightfield"] = bool(meshes)
        terrain.exchange_format.write(output, exchange)
    if os.path.splitext(source)[1].lower() == ".fbx" and collision:
        terrain_fbx.apply_external_collision(bpy.context, root, objects, transform)
        exchange["gameplay"] = terrain.rasterize_collision(bpy.context, root, exchange)
        terrain.exchange_format.write(output, exchange)
    report(exchange, output, "External terrain", missing, stacked, target)
    print(f"Terrain import complete: meshes={len(objects)}, uncovered={missing}, multiple_surfaces={stacked}", flush=True)
    return exchange


def report(exchange, output, mode, missing=0, stacked=0, target=None):
    import numpy as np
    path = os.path.splitext(output)[0] + ".report.txt"
    values = exchange["positions"].reshape(-1, 3)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write(f"{mode}\nGround: {exchange['width']} x {exchange['width']}\n")
        stream.write(f"Retained surfaces: {len(exchange.get('meshes', []))}\nTextures and models: {len(exchange['assets'])}\n")
        stream.write(f"Ground bounds: {values.min(axis=0).tolist()} to {values.max(axis=0).tolist()}\n")
        stream.write(f"Uncovered samples kept: {missing}\nOverlapping samples resolved: {stacked}\n")
        if target:
            baseline = terrain.exchange_format.read(target)
            stream.write(f"Changed ground samples: {np.count_nonzero(np.abs(exchange['positions'][:,:,1] - baseline['positions'][:,:,1]) > 0.0001)}\n")
            for lane, name in enumerate(("Obstruction", "Buildability", "Tile types", "Movement blocked")):
                stream.write(f"{name} cells changed: {np.count_nonzero(exchange['gameplay'][:,:,lane] != baseline['gameplay'][:,:,lane])}\n")
        stream.write("Movement uses one ground surface per cell. Collision overlays are not render geometry.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("output")
    parser.add_argument("--surface", choices=("REJECT", "HIGHEST", "LOWEST"), default="REJECT")
    parser.add_argument("--holes", choices=("KEEP", "REJECT"), default="KEEP")
    parser.add_argument("--no-fit", action="store_true")
    parser.add_argument("--geometry-only", action="store_true")
    parser.add_argument("--bitmap-root", default="")
    parser.add_argument("--selected-only", action="store_true")
    parser.add_argument("--preserve-meshes", action="store_true")
    parser.add_argument("--export-fbx", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--external-fbx", action="store_true")
    parser.add_argument("--no-collision", action="store_true")
    parser.add_argument("--resample", action="store_true")
    parser.add_argument("--ground", default="")
    for role in ("obstruction", "no_build", "movement"):
        parser.add_argument("--" + role.replace("_", "-"), default="")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.export_fbx:
        from . import terrain_fbx
        root = terrain.import_exchange(bpy.context, native_path(args.target))
        terrain_fbx.export_package(bpy.context, root, native_path(args.output))
        print("Terrain FBX export complete", flush=True)
    elif args.inspect_only:
        objects = import_meshes(native_path(args.source))
        with open(native_path(args.output) + ".meshes.txt", "w", encoding="utf-8") as stream:
            exchange = terrain.exchange_format.read(native_path(args.target))
            extent = exchange['width'] * exchange['tile_scale']
            stream.write(f"Target: {exchange['width']} x {exchange['width']} cells, {extent:g} x {extent:g} world units\n")
            for obj in objects:
                vertices, _, _ = terrain.collect_evaluated_geometry(bpy.context, [obj])
                values = np.asarray(vertices)
                bounds = f"{values.min(axis=0).tolist()} to {values.max(axis=0).tolist()}" if len(values) else "empty"
                from . import terrain_fbx
                warning = " OUTSIDE TARGET, fit or crop required" if terrain_fbx.exceeds_grid_bounds(vertices, extent) else ""
                stream.write(f"{obj.name}\t{obj.get('cutter_fbx_role', 'unassigned')}\t{len(obj.data.polygons)} faces\t{bounds}{warning}\n")
    else:
        convert(args.source, args.target, args.output, args.surface, args.holes, not args.no_fit, not args.geometry_only,
                args.bitmap_root, args.selected_only, args.preserve_meshes, args.external_fbx, not args.no_collision,
                args.resample, args.ground, {role: getattr(args, role) for role in ("obstruction", "no_build", "movement")})
