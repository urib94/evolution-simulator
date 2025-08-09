### Asset sources and licenses

All third-party assets used by the 3D client are CC0 or CC-BY with attribution noted below. The `tools/fetch_assets.py` script downloads and verifies checksums, placing files under `assets/3d/` with a stable layout.

- Trees and Rocks (GLTF):
  - Source: Kenney Nature Pack (CC0 1.0)
  - URL: https://kenney.nl/assets/nature-kit
  - Notes: Low-poly trees and rocks; suitable for LOD and instancing

- Terrain textures (albedo/normal/roughness):
  - Source: AmbientCG (CC0 1.0)
  - Example: `Ground062` (grass/dirt)
  - URL: https://ambientcg.com/

- Skybox/HDRI environment:
  - Source: Poly Haven (CC0)
  - Example: `kiara_1_dawn_4k.hdr`
  - URL: https://polyhaven.com/

- Three.js engine and loaders (MIT):
  - Vendored under `web/vendor/three/` by `tools/fetch_assets.py`
  - Version pinned by SHA256 in the script

Attribution (for CC-BY where applicable) is displayed in-game under the Settings/About panel and reproduced here. Keep this file updated if assets change.


