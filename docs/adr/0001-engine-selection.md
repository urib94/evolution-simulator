### Title
Engine selection for 3D playable evolution simulator

### Status
Accepted

### Context
The current repository is a Python-based simulator with a FastAPI websocket server and a simple 2D canvas client. We must ship a production-quality 3D, playable experience with automated, headless visual tests, robust asset pipeline, and clear documentation. The solution must be reproducible, license-safe, and performant on mid-tier hardware.

We evaluated multiple engines/frameworks against these criteria:

- Language/tooling fit with current codebase (Python sim core)
- Runtime performance and headless testability (screenshot diffs)
- Ecosystem, asset import pipeline, licensing
- Dev velocity and maintainability for a small team
- CI/CD automation and determinism

### Options considered

1) Three.js (WebGL/WebGPU)
- Pros:
  - Zero native installation; runs anywhere with a browser
  - Excellent headless automation via Playwright; trivial to take screenshots and assert image diffs in CI
  - Rich ecosystem for loaders (GLTF, HDRI), PBR materials, skyboxes
  - Easy to bridge to existing Python sim using the existing FastAPI websocket stream
  - Licensing simplicity (MIT), CDN and vendored modules possible; reproducible with pinned vendor files
  - Rapid UI development with HTML/CSS overlays (HUD, menus)
- Cons:
  - JS/TS client code in addition to Python (polyglot)
  - Desktop performance bounded by browser; very large crowds require care (instancing/LOD/culling)

2) Panda3D (Python native 3D engine)
- Pros:
  - Python-first: can import the simulator directly, single language for gameplay code
  - Mature, permissive license, offscreen rendering and headless testing supported
  - Good performance for desktop, built-in scene graph, PBR via community add-ons
- Cons:
  - Smaller ecosystem for modern PBR assets/shaders
  - Packaging and distribution across platforms is heavier than shipping a web client
  - Less straightforward browser-based automation; test harnesses would use Panda’s offscreen API + Python image diffs (works but less standard for CI UX)

3) Godot 4 (GDScript/C#)
- Pros:
  - Modern engine, great editor, strong 3D, free license (MIT)
  - Good asset import pipeline
- Cons:
  - Bridging Python simulator requires IPC (websocket/gRPC) or porting logic; Python bindings are unofficial for 4.x
  - Headless CI testing possible but less turnkey than Playwright for web

4) Unity LTS (C#)
- Pros:
  - Huge ecosystem and tooling, great performance and asset pipeline
- Cons:
  - License/policy risks; heavier CI setup; requires IPC bridge or porting simulator

### Decision
Select Three.js for the 3D client while keeping the simulator in Python and streaming frames via the existing FastAPI websocket endpoint. Vendor a pinned Three.js version and example loaders/controls locally for reproducible builds. Use Playwright for headless visual tests and CI. Maintain deterministic seeds and a compact binary frame protocol when needed.

### Rationale
- Minimal disruption to the existing Python simulator code; reuse of `web.server` and websocket framing
- Fast dev velocity and easy UI/HUD via web stack
- Headless visual testing with Playwright is industry-standard and robust
- Asset pipeline is straightforward (GLTF/HDRI/texture downloads via Python script)

### Integration plan
- Add 3D web client at `web/static3d/` that consumes `/ws` frames and renders:
  - Orbit/pan/zoom camera, focus/follow on selected entity
  - Instanced meshes for creatures with basic orientation and size
  - Terrain, skybox, trees/rocks GLTFs with LOD/culling
- Extend FastAPI server:
  - Route `/3d` serving the 3D client
  - `/save` and `/load` endpoints for state persistence
- Tooling:
  - `tools/fetch_assets.py` to download/vendor Three.js modules (pinned), GLTF loaders/controls, and CC0 assets (Kenney, AmbientCG, Poly Haven)
  - `tools/test_visual.py` and Node Playwright tests for headless screenshots
  - CI workflow to run Python tests and Playwright visual tests; artifacts uploaded

### Future considerations
- If requirements shift to a desktop-first, editor-heavy workflow, revisit Panda3D or Godot with an IPC bridge
- If entity counts grow beyond browser-friendly budgets, move to GPU instancing and binary websocket frames (Float32Array) or migrate renderer to Panda3D while keeping the same sim core


