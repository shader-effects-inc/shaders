import {describe, it, expect, beforeAll, afterAll} from 'vitest'
import {tgpu, d} from '@coreroot/gpu/kit'
import {createUniformStore, ArrayFieldHandle, FieldHandle, type FieldInit, type UniformStore} from '@coreroot/gpu/uniformStore'

// TypeGPU reads the WebGPU usage flags off the global when it creates a buffer
const WEBGPU_GLOBALS: Record<string, Record<string, number>> = {
    GPUBufferUsage: {MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512},
    GPUShaderStage: {VERTEX: 1, FRAGMENT: 2, COMPUTE: 4},
    GPUMapMode: {READ: 1, WRITE: 2},
}
const savedGlobals: Record<string, unknown> = {}
beforeAll(() => {
    for (const [name, value] of Object.entries(WEBGPU_GLOBALS)) {
        savedGlobals[name] = (globalThis as Record<string, unknown>)[name]
        if (savedGlobals[name] === undefined) (globalThis as Record<string, unknown>)[name] = value
    }
})
afterAll(() => {
    for (const name of Object.keys(WEBGPU_GLOBALS)) {
        if (savedGlobals[name] === undefined) delete (globalThis as Record<string, unknown>)[name]
    }
})

/**
 * The store's direct write path (its own byte mirror + one ranged `queue.writeBuffer`) against
 * TypeGPU's own serialization (`buffer.write` / `buffer.patch`), byte for byte.
 *
 * Both run on a real TypeGPU root over a fake device whose buffers are plain byte arrays. One
 * store gets the root as it is (the direct path); the other gets it without `device`/`unwrap`,
 * which is what keeps a store on the `buffer.patch` path. After every step the two GPU buffers
 * must hold the same bytes, so a layout or packing mistake in the mirror, or a TypeGPU release
 * that lays structs out differently, fails here.
 */

interface FakeBuffer {
    size: number
    usage: number
    mapState: string
    bytes: Uint8Array
    writes: number
    label?: string
    destroy(): void
    getMappedRange(): ArrayBuffer
    unmap(): void
}

function fakeDevice() {
    const buffers: FakeBuffer[] = []
    const device = {
        features: new Set<string>(),
        limits: {maxUniformBufferBindingSize: 65536},
        createBuffer(desc: {size: number; usage: number; mappedAtCreation?: boolean; label?: string}): FakeBuffer {
            const bytes = new Uint8Array(desc.size)
            const buffer: FakeBuffer = {
                size: desc.size,
                usage: desc.usage,
                mapState: desc.mappedAtCreation ? 'mapped' : 'unmapped',
                bytes,
                writes: 0,
                label: desc.label,
                destroy() {},
                getMappedRange: () => bytes.buffer,
                unmap() {
                    buffer.mapState = 'unmapped'
                },
            }
            buffers.push(buffer)
            return buffer
        },
        queue: {
            writeBuffer(buffer: FakeBuffer, offset: number, data: ArrayBuffer | ArrayBufferView, dataOffset = 0, size?: number): void {
                let source: Uint8Array
                if (ArrayBuffer.isView(data)) {
                    const unit = (data as unknown as {BYTES_PER_ELEMENT?: number}).BYTES_PER_ELEMENT ?? 1
                    const length = size !== undefined ? size * unit : data.byteLength - dataOffset * unit
                    source = new Uint8Array(data.buffer, data.byteOffset + dataOffset * unit, length)
                } else {
                    source = new Uint8Array(data, dataOffset, size ?? data.byteLength - dataOffset)
                }
                if (offset + source.byteLength > buffer.size) throw new Error('write past the end of the buffer')
                buffer.bytes.set(source, offset)
                buffer.writes++
            },
            submit() {},
        },
        createBindGroup: () => ({}),
        createBindGroupLayout: () => ({}),
        addEventListener() {},
        removeEventListener() {},
    }
    return {device, buffers}
}

/** Two stores over the same fields: `direct` on the byte mirror, `patched` on `buffer.patch`. */
function storePair(define: (store: UniformStore) => void) {
    const a = fakeDevice()
    const b = fakeDevice()
    const rootA = tgpu.initFromDevice({device: a.device as unknown as GPUDevice})
    const rootB = tgpu.initFromDevice({device: b.device as unknown as GPUDevice})
    // No `device` and no `unwrap`: the store can't reach the raw buffer and patches through TypeGPU
    const patchOnly = {
        createBuffer: (schema: never) => rootB.createBuffer(schema),
        createBindGroup: (layout: never, entries: never) => rootB.createBindGroup(layout, entries),
    }
    const direct = createUniformStore(rootA)
    const patched = createUniformStore(patchOnly as never)
    define(direct)
    define(patched)
    direct.finalize()
    patched.finalize()
    const bytes = (side: ReturnType<typeof fakeDevice>): Uint8Array => {
        const uniform = side.buffers.find((buffer) => buffer.writes > 0)
        if (!uniform) throw new Error('no uniform buffer was written')
        return uniform.bytes
    }
    return {
        direct,
        patched,
        directBytes: () => bytes(a),
        patchedBytes: () => bytes(b),
        directWrites: () => a.buffers.reduce((n, buffer) => n + buffer.writes, 0),
        expectSame: () => {
            const mine = bytes(a)
            const theirs = bytes(b)
            expect(mine.byteLength).toBe(theirs.byteLength)
            expect(Array.from(mine)).toEqual(Array.from(theirs))
        },
    }
}

const each = (pair: {direct: UniformStore; patched: UniformStore}, fn: (store: UniformStore) => void): void => {
    fn(pair.direct)
    fn(pair.patched)
}

/** A node's handles in a store, by the node id it was defined under. */
const handlesOf = (store: UniformStore, id: string, fields: FieldInit[]): Record<string, FieldHandle | ArrayFieldHandle> => store.defineNode(id, fields)

describe('uniformStore direct writes match TypeGPU byte for byte', () => {
    const mixedFields = (): FieldInit[] => [
        {name: 'speed', initial: 0.25},
        {name: 'flag', initial: true, transform: (v: unknown) => (v ? 1 : -1)},
        {name: 'center', initial: {x: 0.25, y: 0.75}},
        {name: 'tint', initial: {x: 0.1, y: 0.2, z: 0.3}},
        {name: 'color', initial: {x: 1, y: 0.5, z: 0.25, w: 1}},
        {name: 'steps', schema: d.i32, initial: -7},
        {name: 'mask', schema: d.u32, initial: 4000000000},
        {name: 'cell', schema: d.vec2i, initial: {x: -3, y: 9}},
        {name: 'grid', schema: d.vec3u, initial: {x: 1, y: 2, z: 3}},
        {name: 'url', initial: 'https://example.com/a.png'},
        {name: 'loop', initial: 1},
        {name: 'stops', schema: d.arrayOf(d.vec4f, 4), initial: [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0.5, 0.5, 0.5, 1]},
        {name: 'offsets', schema: d.arrayOf(d.vec3f, 3), initial: [1, 2, 3, 4, 5, 6, 7, 8, 9]},
        {name: 'pairs', schema: d.arrayOf(d.vec2f, 2), initial: [0.1, 0.2, 0.3, 0.4]},
        {name: 'tail', initial: 3.5},
    ]

    it('lays out and seeds every supported field type the same', () => {
        const handles: Record<string, Record<string, FieldHandle | ArrayFieldHandle>>[] = []
        const pair = storePair((store) => {
            handles.push({
                a: handlesOf(store, 'a', mixedFields()),
                // Every prop cpu-only: a node with no members gets a pad block
                b: handlesOf(store, 'b', [{name: 'json', initial: '{"k":1}'}]),
                c: handlesOf(store, 'c', [{name: 'only', initial: 0.5}]),
                d: handlesOf(store, 'd', mixedFields().reverse()),
            })
        })
        pair.expectSame()
        // The direct store really is on the mirror: its handles were placed
        const placed = handles[0].a.speed as FieldHandle
        expect(placed._at).toBeGreaterThanOrEqual(0)
        expect((handles[1].a.speed as FieldHandle)._at).toBe(-1)
    })

    it('stays the same through scalar, vector and system writes', () => {
        const defs: Record<string, FieldHandle | ArrayFieldHandle>[] = []
        const more: Record<string, FieldHandle | ArrayFieldHandle>[] = []
        const pair = storePair((store) => {
            defs.push(handlesOf(store, 'a', mixedFields()))
            more.push(handlesOf(store, 'z', mixedFields().reverse()))
        })
        let seed = 12345
        const random = (): number => {
            seed = (seed * 1664525 + 1013904223) >>> 0
            return seed / 4294967296
        }
        for (let step = 0; step < 60; step++) {
            const values = Array.from({length: 12}, () => random() * 200 - 100)
            const which = Math.floor(random() * 9)
            ;[pair.direct, pair.patched].forEach((store, side) => {
                const a = defs[side]
                const z = more[side]
                const sys = store.systemHandles
                ;(sys.time as FieldHandle).value = values[0]
                if (which === 0) (a.speed as FieldHandle).value = values[1]
                if (which === 1) (a.center as FieldHandle).value = {x: values[2], y: values[3]}
                if (which === 2) (a.color as FieldHandle).setComponents(values[4], values[5], values[6], values[7])
                if (which === 3) (z.tint as FieldHandle).value = [values[1], values[2], values[3]]
                if (which === 4) (z.steps as FieldHandle).value = Math.round(values[5] * 1000)
                if (which === 5) (a.mask as FieldHandle).value = Math.abs(Math.round(values[6] * 1e7))
                if (which === 6) (a.cell as FieldHandle).value = {x: Math.round(values[7]), y: Math.round(values[8])}
                if (which === 7) (sys.pointer as FieldHandle).setPair(values[9], values[10])
                if (which === 8) {
                    ;(z.grid as FieldHandle).value = {x: Math.abs(Math.round(values[9])), y: 2, z: 7}
                    ;(a.tail as FieldHandle).setNumber(values[11])
                    ;(sys.viewportSize as FieldHandle).value = [Math.abs(values[1]), Math.abs(values[2])]
                }
                store.flush()
            })
            pair.expectSame()
        }
    })

    it('stays the same through whole-array and single-element writes', () => {
        const defs: Record<string, FieldHandle | ArrayFieldHandle>[] = []
        const pair = storePair((store) => {
            defs.push(handlesOf(store, 'a', mixedFields()))
        })
        const run = (fn: (a: Record<string, FieldHandle | ArrayFieldHandle>) => void): void => {
            ;[pair.direct, pair.patched].forEach((store, side) => {
                fn(defs[side])
                store.flush()
            })
            pair.expectSame()
        }
        run((a) => {
            ;(a.stops as ArrayFieldHandle).array = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0, 1, 2, 3, 4, 5, 6]
        })
        // In place, then re-assigned: the colorStops flow
        run((a) => {
            const stops = a.stops as ArrayFieldHandle
            const live = stops.array
            live[5] = 42
            stops.array = live
        })
        run((a) => {
            ;(a.stops as ArrayFieldHandle).setElement(6, 0.125)
            ;(a.stops as ArrayFieldHandle).setElement(15, 0.875)
        })
        run((a) => {
            ;(a.offsets as ArrayFieldHandle).setElement(4, -2)
            ;(a.pairs as ArrayFieldHandle).setElement(3, 9)
            ;(a.speed as FieldHandle).value = 8
        })
        run((a) => {
            ;(a.offsets as ArrayFieldHandle).array = [9, 8, 7, 6, 5, 4, 3, 2, 1]
            ;(a.pairs as ArrayFieldHandle).array = [4, 3, 2, 1]
        })
        // The same values again: nothing to send on either path
        const before = pair.directWrites()
        run((a) => {
            ;(a.pairs as ArrayFieldHandle).array = [4, 3, 2, 1]
            ;(a.speed as FieldHandle).value = 8
        })
        expect(pair.directWrites()).toBe(before)
    })

    it('writeAll re-sends every field', () => {
        const defs: Record<string, FieldHandle | ArrayFieldHandle>[] = []
        const pair = storePair((store) => {
            defs.push(handlesOf(store, 'a', mixedFields()))
        })
        each(pair, (store) => {
            const a = defs[store === pair.direct ? 0 : 1]
            ;(a.speed as FieldHandle).value = 11
            ;(a.stops as ArrayFieldHandle).setElement(2, 0.5)
            store.writeAll()
        })
        pair.expectSame()
        // Nothing left dirty: a flush after it sends nothing
        const before = pair.directWrites()
        pair.direct.flush()
        expect(pair.directWrites()).toBe(before)
    })

    it('uploads the changed range in one write', () => {
        const defs: Record<string, FieldHandle | ArrayFieldHandle>[] = []
        const pair = storePair((store) => {
            defs.push(handlesOf(store, 'a', mixedFields()))
        })
        const before = pair.directWrites()
        ;(defs[0].speed as FieldHandle).value = 2
        ;(defs[0].tail as FieldHandle).value = 3
        ;(pair.direct.systemHandles.time as FieldHandle).value = 4
        pair.direct.flush()
        expect(pair.directWrites()).toBe(before + 1)
    })

    it('reports changed members the same on both paths, reusing its sets', () => {
        const defs: Record<string, FieldHandle | ArrayFieldHandle>[] = []
        const pair = storePair((store) => {
            defs.push(handlesOf(store, 'a', mixedFields()))
        })
        each(pair, (store) => {
            const a = defs[store === pair.direct ? 0 : 1]
            store.takeChangedMembers()
            ;(a.speed as FieldHandle).value = 5
            ;(store.systemHandles.time as FieldHandle).value = 6
            const first = store.takeChangedMembers()
            expect([...first].sort()).toEqual(['_sys.time', 'n_a'])
            // Read before the next call: the set is handed out again two calls later
            expect(store.takeChangedMembers().size).toBe(0)
            ;(a.speed as FieldHandle).value = 5
            expect(store.takeChangedMembers().size).toBe(0)
            ;(a.tail as FieldHandle).value = 1
            expect([...store.takeChangedMembers()]).toEqual(['n_a'])
        })
    })

    it('falls back to buffer.patch for a field type the mirror does not lay out', () => {
        const defs: Record<string, FieldHandle | ArrayFieldHandle>[] = []
        const pair = storePair((store) => {
            defs.push(handlesOf(store, 'a', [
                {name: 'speed', initial: 1},
                {name: 'half', schema: d.f16 as never, initial: 0.5},
            ]))
        })
        expect((defs[0].speed as FieldHandle)._at).toBe(-1)
        each(pair, (store) => {
            ;(defs[store === pair.direct ? 0 : 1].speed as FieldHandle).value = 3
            store.flush()
        })
        pair.expectSame()
    })
})
