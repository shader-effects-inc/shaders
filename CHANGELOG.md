# Changelog

## v5.3.0

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v5.2.1...v5.3.0)

### Features

- CLI installs from the Pro Library, with a link to each shader's page ([#54](https://github.com/shader-effects-inc/shaders/pull/54))

### Contributors

- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))

## v5.2.1

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v5.2.0...v5.2.1)

### Features

- Steadier shader swaps, smoother 3D edges and shadows, run-once grids, one import path per component ([#52](https://github.com/shader-effects-inc/shaders/pull/52))

### Contributors

- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))

## v5.2.0

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v5.1.2...v5.2.0)

### Performance

- Compute layers only where they show, faster blurs, one GPU submit per frame ([#49](https://github.com/shader-effects-inc/shaders/pull/49))

### Contributors

- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))

## v5.1.2

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v5.1.1...v5.1.2)

### Performance

- Rest when nothing changed, mount a frame sooner, compute boxed layers once ([#47](https://github.com/shader-effects-inc/shaders/pull/47))

### Contributors

- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))

## v5.1.1

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v5.1.0...v5.1.1)

_3 commits since v5.1.0, none with a conventional type (feat, fix, docs, …). Describe the changes here before merging._

## v5.1.0

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v5.0.2...v5.1.0)

### Fixes

- Renderer isolation, std name scoping, live resize sizes and render-to-texture reuse ([#41](https://github.com/shader-effects-inc/shaders/pull/41))

### Contributors

- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))

## v5.0.2

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v5.0.1...v5.0.2)

### Performance

- Fix shaders tree-shaking and input pipeline readiness ([#39](https://github.com/shader-effects-inc/shaders/pull/39))

### Fixes

- Docs manifest fails on Windows with backslash module paths ([#33](https://github.com/shader-effects-inc/shaders/pull/33))
- Preserve strings in React preset exports ([#24](https://github.com/shader-effects-inc/shaders/pull/24))

### Contributors

- Aakash Kharb
- Andrew Barnes ([@Bortlesboat](https://github.com/Bortlesboat))
- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))

## v5.0.1

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v5.0.0...v5.0.1)

### Fixes

- Agent feedback pass ([#36](https://github.com/shader-effects-inc/shaders/pull/36))

### Contributors

- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))

## v5.0.0

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v4.0.7...v5.0.0)

- **New Features**
    - Added Prismatic Glass and interactive shader examples.
    - Expanded shader authoring with reusable inputs, simulations, WGSL tools, and standard libraries.
    - Added custom components, animations, and media assets to generated presets and CLI installs.
    - Added GPU profiling, scripted pointer input, and automatic recovery after device loss.
    - Added SVG and 3D mesh shape support.
- **Improvements**
    - Improved blur rendering, color interpolation, and HTML-in-canvas capture.
    - Updated CLI workflows for the desktop app and MCP, with improved asset handling.
- **Documentation**
    - Expanded guides for shader workflows, inputs, simulations, and component examples.

## v4.0.7

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v4.0.6...v4.0.7)

### Fixes

- Restore React shader layers after renderer resets ([#25](https://github.com/shader-effects-inc/shaders/pull/25))
- Re-register Svelte and Solid layers after renderer resets ([#26](https://github.com/shader-effects-inc/shaders/pull/26))

### 🏡 Chore

- Remove shader registry dependency for tree-shaking ([#31](https://github.com/shader-effects-inc/shaders/pull/31))

### Contributors

- Dhruv Arora ([@dhruv1220](https://github.com/dhruv1220))
- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))
- Aakash Kharb

## v4.0.6

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v4.0.5...v4.0.6)

### Features

- Improved text rendering perf ([#29](https://github.com/shader-effects-inc/shaders/pull/29))

### Contributors

- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))

## v4.0.5

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v4.0.4...v4.0.5)

### Features

- Expanded dimensional units support ([#27](https://github.com/shader-effects-inc/shaders/pull/27))

### Contributors

- Simon Le Marchant

## v4.0.4

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v4.0.3...v4.0.4)

### Features

- Added dispersion effects to blur category ([#19](https://github.com/shader-effects-inc/shaders/pull/19))

### Contributors

- Simon Le Marchant

## v4.0.3

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v4.0.2...v4.0.3)

### Features

- Introduced the `Satin` shader ([#16](https://github.com/shader-effects-inc/shaders/pull/16))

### Fixes

- Animations skip frames on 60Hz displays ([#15](https://github.com/shader-effects-inc/shaders/pull/15))
- Update ESLint config to include test paths and clean up test imports ([#17](https://github.com/shader-effects-inc/shaders/pull/17))

### Contributors

- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))
- Sebastian Danielsson ([@sebdanielsson](https://github.com/sebdanielsson))

## v4.0.2

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v4.0.1...v4.0.2)

### Features

- Frame-locked renderFrame({deltaSeconds}) on createRendererFromJSON for deterministic offline rendering ([#13](https://github.com/shader-effects-inc/shaders/pull/13))

### Contributors

- Simon Le Marchant

## v4.0.1

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v4.0.0...v4.0.1)

### Features

- Add agent skill and npx shaders guided flow in the CLI ([#10](https://github.com/shader-effects-inc/shaders/pull/10))

### Contributors

- Simon Le Marchant

## v4.0.0

[compare changes](https://github.com/shader-effects-inc/shaders/compare/v3.2.475...v4.0.0)

### Features

- Add docs-manifest for documentation generation on the dotcom site ([#2](https://github.com/shader-effects-inc/shaders/pull/2))
- Default all shape effects to spheres ([#3](https://github.com/shader-effects-inc/shaders/pull/3))
- Added the "Sparkle" stylize effect ([#6](https://github.com/shader-effects-inc/shaders/pull/6))

### Fixes

- Update default shape presets to use `sphere3D` in the JS package ([#5](https://github.com/shader-effects-inc/shaders/pull/5))

### Documentation

- Revamp README with detailed usage, framework examples, and Pro features ([#4](https://github.com/shader-effects-inc/shaders/pull/4))
- Add essential community and contribution guidelines ([#7](https://github.com/shader-effects-inc/shaders/pull/7))

### Contributors

- Simon Le Marchant ([@marchantweb](https://github.com/marchantweb))

## v3.2.475

The last closed-source release of Shaders. Everything that follows is open source under the MIT license.
