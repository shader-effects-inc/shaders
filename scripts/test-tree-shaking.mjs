// Run `node scripts/test-tree-shaking.mjs` after `pnpm lib:build`.
import assert from 'node:assert/strict'
import { resolve } from 'node:path'
import { gzipSync } from 'node:zlib'
import { build } from 'vite'

const root = resolve(import.meta.dirname, '../packages/shaders')
const entry = resolve(root, 'tree-shaking-fixture.js')

// Put the in-memory consumer inside the published package so its self imports
// resolve via package.json exports, not workspace aliases or framework sources.
async function bundle(source) {
  const { output } = await build({
    root, configFile: false, publicDir: false, logLevel: 'error',
    plugins: [{
      name: 'tree-shaking-fixture',
      resolveId: id => id === entry ? entry : null,
      load: id => id === entry ? source : null,
    }],
    build: {
      write: false,
      rolldownOptions: {
        input: entry, external: ['vue'], platform: 'browser', preserveEntrySignatures: 'strict',
        output: { format: 'es', minify: true },
      },
    },
  })
  assert.equal(output.length, 1, 'Measure the entire bundle, not just its entry chunk')
  return output[0]
}

// Issue #38: 5.0.1 shipped 378 KiB gzip for this consumer. Allow some engine growth.
const vue = await bundle(`
  import { Shader, ChromaFlow, FilmGrain, Group, ImageTexture, SolidColor } from 'shaders/vue';
  export { Shader, ChromaFlow, FilmGrain, Group, ImageTexture, SolidColor };
`)
assert.deepEqual(vue.exports.sort(), ['ChromaFlow', 'FilmGrain', 'Group', 'ImageTexture', 'Shader', 'SolidColor'])
const gzip = gzipSync(vue.code, { level: 9 }).length
console.log(`shaders/vue: ${Buffer.byteLength(vue.code)} bytes minified, ${gzip} bytes gzip -9`)
assert.ok(gzip < 320 * 1024, 'Six-export Vue bundle exceeded 320 KiB gzip')

// Color.js registers color spaces through side effects. If those are shaken out,
// transformColor silently returns transparent black, even for valid CSS colors.
const color = await bundle(`export { transformColor } from 'shaders/std'`)
const { transformColor } = await import(`data:text/javascript;base64,${Buffer.from(color.code).toString('base64')}`)
assert.deepEqual(transformColor('color(display-p3 1 0 0)'), { r: 1, g: 0, b: 0, a: 1 })
