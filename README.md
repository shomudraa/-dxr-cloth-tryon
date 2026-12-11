# Dhaka XR cloth try on (test)

Live camera cloth try on in the browser. Cloth runs on WebGPU using a port of NeDO (Neural Deformable Optimizer).

- `nedo-web.js`: NeDO solver ported to WebGPU (WGSL). Original: github.com/zhojyu/nedo (Apache 2.0, see LICENSE-nedo.txt).
- `rig.js`: maps camera body points to garment pins and body capsules.
- `garments.json`: Style3D garments from NVIDIA Newton assets, reduced for phones (BSD 3 Clause, see LICENSE-style3d.txt).
- Body tracking: MediaPipe Pose Landmarker. Rendering: three.js.

Needs WebGPU: Chrome (Android, desktop) or Safari on iOS 26+. Open `#demo` for a mannequin demo without camera.
