import {describe, it, expect} from 'vitest'
import {flattenPathData} from '../gpu/kit/svgOutline'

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

    it('stops at an unknown command', () => {
        expect(flattenPathData('M0 0L10 0L10 10B4 4L0 10', 0.01)).toEqual([[[0, 0], [10, 0], [10, 10], [0, 0]]])
    })
})
