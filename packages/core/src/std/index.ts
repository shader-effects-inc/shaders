/**
 * `shaders/std` — the authoring layer for shader definitions.
 *
 * A definition is a plain object handed to `defineShader`: a name, its props, and one field
 * that says what it draws (`paint:`, `effect:`, `map:` or `shape:`), written either from the
 * words exported here or as a raw `wgsl` body. `defineShader` compiles it to an ordinary
 * engine definition, so registry generation, framework components, editor metadata and
 * presets all work unchanged. The GPU math behind each word lives in `src/gpu/kit`.
 */
export {defineShader, defineStd} from './lower'
export {wgsl, WgslBody, isWgslBody, scanIdentifiers, wgslTypeForProp} from './wgsl'
export type {WgslSpec, WgslInput, WgslType, WgslHost} from './wgsl'
export {tintToward, pointwise, gather, displaceBy, paintThrough} from './filter'
export {radialMask} from './mask'
export * as simulate from './simulate'
export * as op from './ops'
export {GridSim} from './sim'

// Inputs: what the engine computes before a body runs, each read in WGSL by its name.
export {child} from './inputs/types'
export {blur} from './inputs/blur'
export {bloom} from './inputs/bloom'
export {pass, downsample, directionalBlur} from './inputs/passes'
export {previousFrame} from './inputs/history'
export {struct, buffer, kernel} from './inputs/compute'
export {rasterize} from './inputs/rasterize'
export {events} from './inputs/events'
export {pointerTrail} from './inputs/trail'
export {text, samplePoints} from './inputs/text'
export {libFn, isWgslLibFn} from './wgslLibrary'
export type {WgslLibFn} from './wgslLibrary'
export type {
    InputNode, InputSource, ChildSource, ScalarArg, BlurInput, BloomInput, PassInput, PassFormat,
    DownsampleInput, DirectionalBlurInput, PreviousFrameInput, BufferInput, KernelInput, StructType,
    StructFieldType, RasterizeInput, EventsInput, PointerTrailInput, TextInput, ParticlesInput,
    ParticleForce, ParticleSpawn, FluidInput,
} from './inputs/index'
export {pointer, pointerSpeed} from './signal'
export {p, Scalar} from './values'
export {crosses, recompileWhen, isZero, isValue, allOf, identityWhenever} from './slots'
export {ctx, pointwiseOp, resolveArg, resolveScalar, uniformOf} from './invoke'

// WGSL data schemas for `extraFields` declarations (the one GPU-typed surface a
// definition legitimately carries).
export {d as schema} from '../gpu/kit/index'
export type {ArgSpec, CtxToken} from './invoke'

// Warp map combinators (coordinate-space partial application and hard piecewise selection).
export {lerpToIdentity, selectMap} from '../gpu/scaffolds/uvRemapShader'
export type {UvMap, UvMapResult, UvMapSource, UvRemapHookParams} from '../gpu/scaffolds/uvRemapShader'
export type {FilterParams} from '../gpu/scaffolds/pointwiseFilter'
export type {RttFilterParams} from '../gpu/scaffolds/rttFilter'
export type {SdfShapeShaderSpec, SdfShapeBounds} from '../gpu/scaffolds/sdfShape'

export type {
    StdDefinition,
    StdDefinitionBase,
    StdPointwiseFilterDefinition,
    StdGatherFilterDefinition,
    StdWarpDefinition,
    StdShapeDefinition,
    StdGeneratorDefinition,
    StdCustomDefinition,
    StdProps,
    StdPropConfig,
    PointwiseEffect,
    GatherEffect,
    RecompileRule,
    IdentityRule,
} from './types'
export type {TintTowardEffect, DisplaceByEffect} from './filter'
export type {PropRef, ScalarInput, ScalarSource} from './values'
export type {GridSimConfig, SimOutputRef, GridStepOp, GridDeriveOp} from './sim'
export type {PointerSignal, PointerSpeedSignal} from './signal'

// ── Vocabulary namespaces (public alpha) ────────────────────────────────────────────────
// The words a definition composes with. Grouped so an author can browse them from one import:
// `import {math, paint, shape} from 'shaders/std'`.
export * as math from './math'
export * as shape from './shape'
export * as paint from './paint/fields'
export * as gradients from './paint/gradients'
export * as patterns from './paint/patterns'
export * as light from './paint/light'
export * as noise from './paint/noise'
export * as materials from './paint/materials'
export * as volume from './paint/volume'
export * as compose from './paint/compose'
export * as figures from './paint/figures'
export * as media from './paint/media'
export * as radiance from './paint/radiance'
export * as voxels from './paint/voxels'
export * as frames from './frames'
export * as warps from './warps'
export * as motion from './motion'
export * as mask from './mask'
export * as signal from './signal'
export * as effects from './effects/index'
export * as sim from './sim/index'
export {layered, layers} from './paint/compose'
export {paintFrame, resolveArgIn} from './invoke'

// Calling a GPU word directly. Some words (fracture geometry, edge-glow accumulators) are GPU
// functions rather than builders; `call(fn, name, args)` invokes one from a hand-written
// `paint:` and returns the expression. `expr` splices a WGSL snippet; `ZERO` is transparent black.
export {call, expr, asLocal, ZERO, WHITE0} from '../gpu/composer'
export type {KitTexture, EmitContext} from '../gpu/contract'

// Shared prop blocks the library standardises, for definitions that adopt the same controls.
export {reliefStylizeProps} from '../utilities/noiseStylize'

// List (array) props: declare with `listPropConfig`, read with `listOf` + `accumulate`.
export {listOf, accumulate} from './lists'
export {listPropConfig, listPropTransform} from '../utilities/listProps'
export type {ListPropSpec} from '../utilities/listProps'

// The per-node animated clock (declared with `animatedTime: {speed: 'prop'}`), for paints that
// drive their own motion rather than reading a word that already does.
export {animatedTime} from '../gpu/porters'
// The standard multi-stop palette prop (`stops`), read by `paint.standardPalette` next to
// `colorA` / `colorB` / `colorSpace`.
export {colorStopsPropConfig, colorStopsTransform} from '../utilities/colorStops'
export type {ColorStop} from '../utilities/colorStops'

// Prop transforms — the `transform:` values a prop config names (colors, positions, enums).
export {
    transformColor,
    transformPosition,
    transformColorSpace,
    colorSpaceOptions,
    transformBoolean,
    transformBool01,
    selectIndex,
    transformAngle,
    transformEdges,
} from '../utilities/transformations'

// Shaders written as data: JSON envelopes an editor or agent authors, stores and sends — a
// `std-graph` composed from the vocabulary (the catalog), or a raw `wgsl` body — lowered at
// runtime to ordinary definitions. Re-exported from the leaf modules, never `./document/index`:
// that entry links the stored-component reader and evaluator, which stay behind
// `shaders/std/document` (as do `defineShaderEnvelope` / `validateShaderEnvelope`).
export {defineStdGraph, validateStdGraph, normalizeStdGraph, renderStdGraphManifest, resolveStdGraphWgsl} from './document/define'
export {defineWgslEnvelope, validateWgslEnvelope, wgslComponentData} from './document/wgslEnvelope'
export {wgslComponentSource} from './document/source'
export {STD_GRAPH_LIMITS, StdGraphError} from './document/types'
export type {
    ShaderEnvelope,
    ShaderEnvelopeValidation,
    StdGraphEnvelope,
    StdGraphValidation,
    WgslEnvelope,
    WgslEnvelopeValidation,
    WgslComponentData,
    ComponentSourceOptions,
    GraphArg,
    GraphNode,
    GraphPropKind,
    GraphPropSpec,
} from './document/index'

// Warnings for whoever is writing a component (an option that doesn't exist, …), for a host that
// evaluates one and wants to show them. Never raised for a component that is broken: those are errors.
export {onAuthorWarning, collectAuthorWarnings} from './authorWarnings'

// The runtime registry for user-defined components (what `<CustomShader>` registers into).
export {registerShader, unregisterShader, getRegisteredShader, getRegisteredShaders, onShaderRegistered} from '../customShaders'

export type {GpuShaderDefinition as ShaderDefinition, GpuShaderDefinition, GpuFragmentParams, Expr, RotationGizmoDeclaration} from '../gpu/contract'
export type {PropConfig, PropUIConfig, ComponentProps} from '../types'
export type {StdWgslFilterDefinition} from './types'
