# SplaX Native Audiokinetic Wwise C-ABI Bridge (`splax_wwise`)

This standalone C++20 shared-library project bridges SplaX's `engine-audio` crate directly into **Audiokinetic Wwise SDK** (`AK::SoundEngine`, `AK::MusicEngine`, `AK::SpatialAudio`, and `AK::Comm` Authoring Profiler) via a versioned C-ABI (`SPLAX_WWISE_ABI_VERSION = 1`).

## Building (When Wwise SDK Is Installed)

1. Install the Audiokinetic Wwise SDK via Wwise Launcher and verify `%WWISESDK%` (Windows) or `$WWISESDK` (Linux/macOS) is set.
2. Build the dynamic bridge:
   ```bash
   cmake -B build -S native/wwise_capi -DWWISE_CONFIG=Profile
   cmake --build build --config Release
   ```
3. Copy the resulting `splax_wwise.dll` (or `libsplax_wwise.so` / `.dylib`) next to `splax-studio.exe` / `splax-player.exe` / `splax.exe`, **or** point `SPLAX_WWISE_BRIDGE_PATH` to its full path.
4. Launch SplaX Studio or CLI (`splax audio wwise info`). SplaX will automatically detect the ABI v1 bridge, switch `AudioBackendKind::Auto` / `Wwise` to **Wwise Native SDK**, load your SoundBanks, sync `AudioSourceComp` / `AudioListenerComp` / `AudioRoomComp` (Rooms, Portals, Obstruction/Occlusion), and accept Wwise Authoring Profiler connections on port `24024`.

## Zero-SDK Development Mode

If `splax_wwise.dll` is not present, SplaX automatically falls back to its built-in **Godot 4.x AudioServer + Wwise Semantic Emulation** backend so all SoundBank manifests (`SoundBanksInfo.json` / `Wwise_IDs.h`), Events, RTPCs, Switches, States, 3D Obstruction, and Room Reverbs work out-of-the-box with zero proprietary SDK dependency.
