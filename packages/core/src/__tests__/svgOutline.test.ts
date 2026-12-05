import {describe, it, expect} from 'vitest'
import {flattenPathData, sanitiseSvg} from '../gpu/kit/svgOutline'

/**
 * The outline walk's path parser: every subpath comes back closed (a fill closes it), and
 * malformed data is drawn up to the first error, as browsers do, instead of hanging.
 */
describe('flattenPathData', () => {
    it('closes an open subpath with its implicit edge back to the start', () => {
        expect(flattenPathData('M0 0L10 0L10 10', 0.01)).toEqual([[[0, 0], [10, 0], [10, 10], [0, 0]]])
    })

    it('does not double the closing point of an explicit Z', () => {
        expect(flattenPathData('M0 0L10 0L10 10Z', 0.01)).toEqual([[[0, 0], [10, 0], [10, 10], [0, 0]]])
    })

    it('starts a subpath drawn after Z (no M) at the previous start point', () => {
        expect(flattenPathData('M0 0L10 0L10 10ZL0 10L5 5', 0.01)).toEqual([
            [[0, 0], [10, 0], [10, 10], [0, 0]],
            [[0, 0], [0, 10], [5, 5], [0, 0]],
        ])
    })

    it('stops at a number after Z instead of looping', () => {
        expect(flattenPathData('M0 0L10 0L10 10Z 5', 0.01)).toEqual([[[0, 0], [10, 0], [10, 10], [0, 0]]])
    })

    it('stops at a command short of arguments, dropping its partial point', () => {
        expect(flattenPathData('M0 0L10 0L10 10L5', 0.01)).toEqual([[[0, 0], [10, 0], [10, 10], [0, 0]]])
        expect(flattenPathData('M0 0L10 0L10 10L', 0.01)).toEqual([[[0, 0], [10, 0], [10, 10], [0, 0]]])
    })

    it('draws nothing when the data does not open with a moveto', () => {
        expect(flattenPathData('L10 0 L10 10Z', 0.01)).toEqual([])
        expect(flattenPathData('Z M0 0L10 0L10 10', 0.01)).toEqual([])
    })

    it('stops at an unknown command', () => {
        expect(flattenPathData('M0 0L10 0L10 10B4 4L0 10', 0.01)).toEqual([[[0, 0], [10, 0], [10, 10], [0, 0]]])
    })
})

describe('sanitiseSvg', () => {
    const parse = (text: string) => new DOMParser().parseFromString(text, 'image/svg+xml').documentElement as unknown as SVGSVGElement

    it('keeps measured CSS and fragment references, and drops anything that could load a resource', () => {
        const svg = parse(`<svg xmlns="http://www.w3.org/2000/svg" onload="x()">
            <style>@import "https://evil.test/a.css"; .a{fill:u\\72l(https://evil.test/p.svg#g)} .b{fill:#e30613;background:url(https://evil.test/b.png)}</style>
            <script>x()</script>
            <path class="b" d="M0 0L1 0L1 1Z" fill="url(#grad)" style="fill:var(--x, url(https://evil.test/v.svg#g));stroke:none;cursor:url(https://evil.test/c.cur)"/>
            <path d="M0 0L1 0L1 1Z" fill="url(https://evil.test/f.svg#g)" marker-start="url(#m)"/>
        </svg>`)
        expect(sanitiseSvg(svg)).toBe(true)
        const text = new XMLSerializer().serializeToString(svg)
        expect(text).not.toContain('evil.test')
        expect(text).not.toContain('<script')
        expect(text).not.toContain('onload')
        expect(text).not.toContain('marker-start')
        expect(text).toContain('.b{fill:')
        const [kept, dropped] = Array.from(svg.querySelectorAll('path'))
        expect(kept.getAttribute('fill')).toMatch(/^url\(["']?#grad["']?\)$/)
        expect(dropped.hasAttribute('fill')).toBe(false)
    })

    it('drops foreign-namespace elements, which would load their own resources once mounted', () => {
        const svg = parse(`<svg xmlns="http://www.w3.org/2000/svg" xmlns:h="http://www.w3.org/1999/xhtml">
            <h:img src="https://evil.test/i.png"/>
            <g><h:iframe src="https://evil.test/f.html"/><path d="M0 0L1 0L1 1Z"/></g>
        </svg>`)
        expect(sanitiseSvg(svg)).toBe(true)
        const text = new XMLSerializer().serializeToString(svg)
        expect(text).not.toContain('evil.test')
        expect(svg.querySelectorAll('path')).toHaveLength(1)
    })
})
