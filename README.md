![Anders: Halo Wars Tools for Blender](assets/branding/anders-wireframe.png)

**Anders** is New Arcadia’s Halo Wars addon for Blender.

Import, edit and export models, materials, textures, animations, visual definitions and damage data for Halo Wars: Definitive Edition and Halo Wars 2. Requires Blender 4.2 or newer. Game files are not included.

Xbox 360 support covers UGX models, UAX animations and DDX textures. Choose the Xbox 360 UGX exporter or enable Xbox 360 in the animation or texture exporter. Edited DXTQ textures use native tiled DDX compression.

## Install

In Blender, open **Preferences > Get Extensions > Repositories** and add:

```text
https://github.com/newarcadia/anders/releases/latest/download/index.json
```

Synchronize and install **Anders: Halo Wars Tools**. For manual installation, download the extension ZIP from the [latest GitHub release](https://github.com/newarcadia/anders/releases/latest) and choose **Install from Disk**.

## Terrain authoring

Anders includes the Halo Wars: Definitive Edition terrain editor. Open an exported `.hwterrain` from **File > Import > Cutter Terrain**, edit the native grid and paint layers using the Anders sidebar, then export it to Cutter. The game-sized grid uses 64-sample chunks, and new texture layers can be added from image files. Cutter checks the source map's native limits when applying the edited terrain.

No separate terrain addon, toolkit archive or preference path is required. An installed Cutter remains necessary for exporting native scenario terrain and applying the finished edits to the scenario. Open terrain directly from Cutter to enable the one-click return workflow.

## Links

- [Official manual](https://docs.new-arcadia.net/anders)
- [Report a bug or request a feature](https://github.com/newarcadia/anders/issues)
- [Contribute](CONTRIBUTING.md)
- [Development](docs/development.md)

## License

[GPL-3.0-or-later](LICENSE). Copyright 2026 New Arcadia and the respective contributors. Preserve copyright and license notices when redistributing. See [NOTICE](NOTICE).
