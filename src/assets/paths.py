"""Resolve mod files before inherited extracted game files."""
import os
from pathlib import Path
from ..textures.paths import art_root_for, data_root_for
from ..ui.preferences import configured_asset_directory

__all__ = ('asset_resource_roots',)


def extracted_art_roots(folder):
    folder = Path(folder)
    if folder.name.casefold() == 'art':
        return [folder]
    roots = [folder / 'art']
    archives = ('root_update', 'root', 'scenarioshared')
    roots.extend(folder / archive / 'art' for archive in archives)
    # Sibling archives are optional and their parent may not be listable.
    try:
        siblings = sorted(folder.iterdir())
    except (PermissionError, FileNotFoundError, NotADirectoryError):
        return roots
    roots.extend(item / 'art' for item in siblings if item.name not in archives and os.path.isdir(item))
    return roots


def asset_resource_roots(path):
    art, _ = art_root_for(str(path))
    data = data_root_for(str(path))
    roots = [Path(root) for root in (art, data) if root]
    version = 4 if art else 6 if data else 0
    if art:
        roots.extend(extracted_art_roots(Path(art).parent.parent))
    folder = configured_asset_directory(version)
    if folder:
        if version == 4:
            roots.extend(extracted_art_roots(folder))
        else:
            base = Path(folder)
            roots.append(base if base.name.casefold() == 'data' else base / 'data')
    return [root for root in dict.fromkeys(roots) if os.path.isdir(root)]
