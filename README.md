# Datamosh (FFGL mixer for Resolume)

Appears in Resolume as a **blend mode** (FFGL mixer). It sees two inputs:

| Role | Default | What it provides |
|---|---|---|
| Pixel layer ("old scene") | layers *below* (input 0) | the picture that gets smeared |
| Motion layer ("new scene") | the layer the blend mode is set on (input 1) | the motion that pushes the pixels |

`Swap Layers` flips the roles.

## Build (macOS, Intel)

1. `git clone https://github.com/resolume/ffgl` and copy this `Datamosh` folder to `source/plugins/Datamosh`.
2. Open `build/osx/FFGLPlugins.xcodeproj`, duplicate the **Add** target (it is the mixer example), rename it, swap its
   source files for `FFGLDatamosh.h/.cpp`, set Info.plist to `FFGLPlugin-Info.plist` (see the SDK README "Quickstart > Mac").
3. Build for **My Mac** (x86_64). Copy the `.bundle` from `binaries/debug` (or `release`) to `~/Documents/Resolume/Extra Effects`.
4. Restart Resolume, pick **Datamosh** in a layer's blend mode dropdown.

## Build (Windows 11)

Needs Visual Studio 2022 with the "Desktop development with C++" workload (the project uses toolset v143, x64).

1. `git clone https://github.com/resolume/ffgl` and copy this `Datamosh` folder to `source/plugins/Datamosh`.
2. Copy `windows/Datamosh.vcxproj` into the SDK's `build/windows/` folder (next to `Add.vcxproj`).
3. Open it in Visual Studio, choose **Release | x64**, Build. Or from a "x64 Native Tools" prompt:
   `msbuild build\windows\Datamosh.vcxproj /p:Configuration=Release /p:Platform=x64`
4. Copy `binaries\x64\Release\Datamosh.dll` to `Documents\Resolume\Extra Effects` (the folder the SDK README uses), restart Resolume,
   and pick **Datamosh** in a layer's blend mode dropdown.

If you use an older Visual Studio, change `PlatformToolset` in the project (v142 = VS2019).

## Playing it

The basic gesture: layer 1 plays clip A, layer 2 (Datamosh blend) plays clip B.
Hit **Drop I-Frames** at the moment you cut to B: the picture stops refreshing from A and is pushed around by B's motion.
Hit **Insert I-Frame** to snap a fresh keyframe, release **Drop I-Frames** to go back to clean playback.

| Control | Effect |
|---|---|
| Opacity | standard mixer opacity (layers below <-> result) |
| Mosh | clean motion layer <-> moshed picture |
| Drop I-Frames | stop all keyframes (hold) |
| Insert I-Frame | one-shot keyframe |
| I-Frame Source | keyframe is taken from pixel layer (0) or motion layer (1) |
| I-Frame Rate | 1 = every frame (clean), lower = longer GOP, 0 = never. Ignored while Drop is on |
| Heal | soft pull back to the keyframe source (picture recovers gradually) |
| Motion Gain | vector strength, 0-4x (default 1x) |
| Repeat P-Frame | freeze the vector field and re-apply it every frame: the classic bloom |
| Vector Sustain | inertia: motion keeps flowing after the motion layer stops |
| Residual | leaks the real frame difference of the motion layer into the picture |
| Block Size | 8 / 16 / 32 / 64 px macroblocks (changing it resets vectors) |
| Search Range | how far a block may travel between frames (about 4-32 px per frame) |
| Motion Gate | ignore small motion so static areas stay crisp |
| Blockiness | hard macroblocks (1) <-> smooth melt (0) |
| Chroma Drift | colour lags/overshoots luma |
| Corruption | random bad vectors per block |
| Reset | rebuild from a clean keyframe |
| Show Vectors | debug view of the motion field |

Cost is dominated by block matching (81 candidates x 16 samples per block). 16 px blocks are cheap; 8 px at 4K is the
expensive corner on an integrated GPU.
