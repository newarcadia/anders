"""Connect Blender authoring to the installed Halo Wars toolkit."""

import importlib
import importlib.util
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType
import bpy
from .metadata import ADDON_PACKAGE
from .errors import UgxError

__all__ = ('HWEK_OT_enable_terrain_tools', 'enable_terrain_tools', 'disable_terrain_tools',
           'terrain_enabled', 'run_tool', 'tool_command', 'add_models_to_project', 'toolkit_preferences',
           'restore_terrain_tools', 'start_terrain_tools', 'launch_tool', 'bundled_terrain_available',
           'terrain_package_name', 'terrain_status')


def toolkit_preferences():
    addon = bpy.context.preferences.addons.get(ADDON_PACKAGE)
    if addon is None:
        raise UgxError('Enable Anders in Blender preferences before using toolkit integration.')
    return addon.preferences


def toolkit_file(name):
    preferences = toolkit_preferences()
    directory = Path(bpy.path.abspath(preferences.toolkit_directory)) if preferences.toolkit_directory else None
    if directory is None or not directory.is_dir():
        raise UgxError('Choose the Halo Wars toolkit folder in Anders preferences.')
    for candidate in (directory / name, directory / name.replace('.exe', ''), directory / (Path(name).stem + '.sh')):
        if candidate.is_file():
            return candidate
    raise UgxError(f'{name} was not found in the selected toolkit folder.')


def tool_command(name, arguments):
    preferences = toolkit_preferences()
    override = preferences.cutter_launcher if name == 'cutter.exe' else preferences.forge_launcher
    executable = Path(bpy.path.abspath(override)) if override else toolkit_file(name)
    if not executable.is_file():
        raise UgxError(f'Tool launcher does not exist: {executable}')
    if executable.suffix.lower() == '.py':
        python = shutil.which('python3') or shutil.which('python')
        if not python:
            raise UgxError('Python was not found for the selected toolkit launcher.')
        command = [python, str(executable)]
        if executable.name == 'run-hwek.py':
            command.append(Path(name).stem)
        command.append('--')
    elif os.name != 'nt' and executable.suffix.lower() == '.exe':
        raise UgxError('Select a Linux toolkit launcher in Anders preferences to run the Windows toolkit.')
    else:
        command = [str(executable)]
    # Proton launchers translate absolute paths themselves; Wine drive Z also
    # accepts these paths when called from native Blender.
    return command + [str(value) for value in arguments], executable.parent


def run_tool(name, arguments):
    command, directory = tool_command(name, arguments)
    result = subprocess.run(command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace',
                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        details = result.stdout.strip()[-3000:]
        raise UgxError(f'{Path(command[0]).name} failed ({result.returncode}): {details}')
    return result.stdout


def launch_tool(name, arguments):
    command, directory = tool_command(name, arguments)
    return subprocess.Popen(command, cwd=directory)


def add_models_to_project(paths):
    preferences = toolkit_preferences()
    project = bpy.path.abspath(preferences.project_file)
    if not project or not Path(project).is_file():
        raise UgxError('Select a Forge project in Anders preferences.')
    completed = []
    for path in paths:
        try:
            arguments = ['--project', project, '--createobject', Path(path).stem, '--ugx', path]
            visual = Path(path).with_suffix('.vis')
            if visual.is_file():
                arguments += ['--vis', str(visual)]
            run_tool('forge.exe', arguments)
            completed.append(Path(path).stem)
        except Exception as exc:
            previous = ', '.join(completed)
            raise UgxError(f'UGX files were exported. Project import failed for {Path(path).stem}. '
                           f'Objects already added: {previous or "none"}. {exc}') from exc


@dataclass(frozen=True)
class TerrainStatus:
    bundled: bool
    enabled: bool
    error: str = ""


class TerrainRegistration:
    """Own one terrain package's registrations and import resources."""

    COMPONENTS = ("terrain", "terrain_fbx", "authoring")

    def __init__(self, package_name: str) -> None:
        self.package_name = package_name
        self._modules: list[ModuleType] = []

    def _package_modules(self) -> dict[str, ModuleType]:
        prefix = self.package_name + "."
        return {name: module for name, module in sys.modules.copy().items()
                if isinstance(module, ModuleType) and (name == self.package_name or name.startswith(prefix))}

    def register(self) -> None:
        for name in self.COMPONENTS:
            module = importlib.import_module(f"{self.package_name}.{name}")
            # Include the current component in cleanup even if registration
            # raises after a subset of its classes has been registered.
            self._modules.append(module)
            module.register()

    def close(self) -> list[str]:
        failures = []
        for module in reversed(self._modules):
            try:
                module.unregister()
            except Exception as error:
                failures.append(f"{module.__name__}: {error}")
        self._modules.clear()
        # Development reloads must not keep stale Blender classes or callbacks.
        for name, module in sorted(self._package_modules().items(), key=lambda item: item[0].count("."), reverse=True):
            parent_name, _, attribute = name.rpartition(".")
            parent = sys.modules.get(parent_name)
            if parent is not None and getattr(parent, attribute, None) is module:
                delattr(parent, attribute)
            if sys.modules.get(name) is module:
                del sys.modules[name]
        return failures


class TerrainLifecycle:
    """Manage terrain authoring as a single optional Anders feature."""

    package_name = ADDON_PACKAGE + ".src.terrain"

    def __init__(self) -> None:
        self._registration: TerrainRegistration | None = None
        self._error = ""
        # Blender identifies timers by their original callable object.
        self._restore_callback = self.restore

    @property
    def bundled(self) -> bool:
        return importlib.util.find_spec(self.package_name) is not None

    @property
    def enabled(self) -> bool:
        return self._registration is not None

    def status(self) -> TerrainStatus:
        return TerrainStatus(bundled=self.bundled, enabled=self.enabled, error=self._error)

    def start_from_preferences(self) -> None:
        """Restore preferences now, or defer until Blender has loaded them."""
        if self.enabled:
            return
        try:
            preferences = toolkit_preferences()
        except (AttributeError, RuntimeError):
            self._schedule_restore()
            return
        if not preferences.enable_terrain:
            return
        self.restore()
        if not self.enabled:
            # One delayed retry also covers transient restrictions during the
            # initial add-on registration, without keeping a timer running.
            self._schedule_restore()

    def _schedule_restore(self) -> None:
        if not bpy.app.timers.is_registered(self._restore_callback):
            bpy.app.timers.register(self._restore_callback, first_interval=0.1, persistent=True)

    def restore(self) -> None:
        try:
            if toolkit_preferences().enable_terrain:
                self.enable()
        except Exception as error:
            self._error = str(error)
            print(f"Terrain authoring could not start: {error}")

    def enable(self) -> None:
        if self.enabled:
            return
        registration = None
        try:
            # Do not unregister someone else's active copy if our registration fails.
            if hasattr(bpy.types, "ANDERS_OT_import_terrain") or hasattr(bpy.types, "ANDERS_PT_terrain"):
                raise UgxError("Terrain authoring is already registered outside Anders. Restart Blender before enabling it here.")
            registration = TerrainRegistration(self.package_name)
            registration.register()
        except Exception as error:
            failures = registration.close() if registration is not None else []
            self._error = str(error)
            if failures:
                self._error += " (Registration cleanup: " + "; ".join(failures) + ")"
                raise UgxError(self._error) from error
            raise
        self._registration = registration
        self._error = ""

    def disable(self) -> None:
        if bpy.app.timers.is_registered(self._restore_callback):
            bpy.app.timers.unregister(self._restore_callback)
        registration, self._registration = self._registration, None
        if registration is not None:
            failures = registration.close()
            if failures:
                self._error = "Terrain registration cleanup: " + "; ".join(failures)
                print(self._error)
            else:
                self._error = ""


_terrain = TerrainLifecycle()


def terrain_status() -> TerrainStatus:
    return _terrain.status()


def terrain_enabled() -> bool:
    return _terrain.enabled


def bundled_terrain_available() -> bool:
    return _terrain.bundled


def terrain_package_name() -> str:
    return _terrain.package_name


def start_terrain_tools() -> None:
    _terrain.start_from_preferences()


def restore_terrain_tools() -> None:
    _terrain.restore()


def enable_terrain_tools() -> None:
    _terrain.enable()


def disable_terrain_tools() -> None:
    _terrain.disable()


class HWEK_OT_enable_terrain_tools(bpy.types.Operator):
    bl_idname = 'hwek.enable_terrain_tools'
    bl_label = 'Enable Terrain Authoring'

    def execute(self, context):
        try:
            preferences = toolkit_preferences()
            enable_terrain_tools()
            preferences.enable_terrain = True
            self.report({'INFO'}, 'Terrain authoring enabled in the Anders sidebar.')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
