import { describe, expect, test } from 'claude-code/testing'
import type { ClientPointerEvent, ClientSurface, RenderElement } from 'claude-code'

import rail, { type RailProps } from '../../hooks/rail'
import { textOf } from './world'

/**
 * The rail's module, driven by hand: the surface it draws on is a fake that
 * records what it posts, and the pointer is a list of events fired in order.
 *
 * One window, held constant through the suite: ten rows of rail over a body
 * twenty rows longer than it. The thumb is three rows (`floor(100/30)`), the
 * track it travels seven.
 */
const ROWS = 10
const MAX = 20
/** The thumb's length and the track it travels, as the module computes them. */
const LEN = 3
const SPAN = 7

type Hold = { grab: number | null }

type Fake = {
  surface: ClientSurface<Hold>
  posts: { to: number }[]
  drawn: RenderElement
  fire: (event: Partial<ClientPointerEvent> & { type: ClientPointerEvent['type'] }) => void
}

/** A surface of `ROWS` rows: whatever the module draws with, keeps, or posts. */
function seat(props: RailProps): Fake {
  const posts: { to: number }[] = []
  let hold: Hold | undefined
  let listener: ((event: ClientPointerEvent) => void) | undefined

  const element = (type: 'Box' | 'Text') => (given: Record<string, unknown>) => ({
    type,
    props: given,
    children: Array.isArray(given.children) ? given.children : [],
  })

  const surface = {
    elements: { Box: element('Box'), Text: element('Text') },
    get state() {
      return hold
    },
    setState: (next: Hold) => {
      hold = next
    },
    columns: 1,
    rows: ROWS,
    every: () => () => undefined,
    onPointer: (fn: (event: ClientPointerEvent) => void) => {
      listener = fn

      return () => {
        listener = undefined
      }
    },
    onKey: () => () => undefined,
    post: (data: { to: number }) => {
      posts.push(data)
    },
  } as unknown as ClientSurface<Hold>

  const drawn = rail(props, surface)

  return {
    surface,
    posts,
    drawn,
    fire: event => listener?.({ x: 0, ...event } as ClientPointerEvent),
  }
}

/** How many rows the thumb is drawn on. */
const thumbsOf = (drawn: RenderElement): number => textOf(drawn).split('█').length - 1

describe('the rail’s module, the drag a scrollbar is used by', () => {
  test('draws the thumb on the window’s share of the track', () => {
    const { drawn } = seat({ offset: MAX, max: MAX, accent: 'claude' })

    expect(thumbsOf(drawn), 'the window seated at the end puts the thumb at the bottom').toBe(LEN)
    expect(textOf(drawn).split('│').length - 1, 'the rest is track').toBe(ROWS - LEN)

    const middle = seat({ offset: 10, max: MAX, accent: 'claude' })
    // seated = round(7 * 10 / 20) = 4: the thumb's rows are 4, 5 and 6.
    expect(textOf(middle.drawn).slice(0, 4), 'the thumb sits a proportional distance down the track').not.toContain('█')

    const top = seat({ offset: 0, max: MAX, accent: 'claude' })
    expect(textOf(top.drawn).indexOf('█'), 'the window seated at the top puts the thumb there too').toBe(0)
  })

  test('a press on the thumb anchors a drag without moving the window', () => {
    const hand = seat({ offset: MAX, max: MAX, accent: 'claude' })

    // seated 7, the thumb rows 7 to 9: a press on its middle row.
    hand.fire({ type: 'down', y: 8 })

    expect(hand.posts, 'the thumb is where the window already is, nothing is posted').toEqual([])
  })

  test('a drag carries the window to where the thumb is taken', () => {
    const hand = seat({ offset: MAX, max: MAX, accent: 'claude' })

    hand.fire({ type: 'down', y: 8 })
    hand.fire({ type: 'move', y: 3, button: 'left' })

    // grab = 8 - 7 = 1: the thumb's top goes to 3 - 1 = 2 of a 7-row track
    // over 20 offsets: round(2 * 20 / 7) = 6.
    expect(hand.posts).toEqual([{ to: 6 }])
  })

  test('a drag past either edge of the body clamps there', () => {
    const hand = seat({ offset: 0, max: MAX, accent: 'claude' })

    hand.fire({ type: 'down', y: 0 })
    hand.fire({ type: 'move', y: -40, button: 'left' })

    expect(hand.posts[hand.posts.length - 1]?.to, 'the window stops at its top, not before it').toBe(0)

    hand.fire({ type: 'move', y: 400, button: 'left' })

    expect(hand.posts[hand.posts.length - 1]?.to, 'and at its end, not past it').toBe(MAX)
  })

  test('a press on the track jumps the window to the click, as the buttons did', () => {
    const top = seat({ offset: 0, max: MAX, accent: 'claude' })

    // seated 0, the thumb rows 0 to 2: a click on the track below, at row 5.
    top.fire({ type: 'down', y: 5 })

    // targetAt = 5 - 3 + 1 = 3 of 7 over 20: round(3 * 20 / 7) = 9.
    expect(top.posts).toEqual([{ to: 9 }])

    const bottom = seat({ offset: MAX, max: MAX, accent: 'claude' })

    // seated 7, the thumb rows 7 to 9: a click on the track above, at row 0.
    bottom.fire({ type: 'down', y: 0 })

    expect(bottom.posts).toEqual([{ to: 0 }])
  })

  test('the pointer coming up ends the drag, and a hover after it moves nothing', () => {
    const hand = seat({ offset: MAX, max: MAX, accent: 'claude' })

    hand.fire({ type: 'down', y: 8 })
    hand.fire({ type: 'move', y: 3, button: 'left' })
    hand.fire({ type: 'up' })
    hand.fire({ type: 'move', y: 0, button: 'left' })
    hand.fire({ type: 'move', y: 2 })

    expect(hand.posts, 'one seat for the drag, and nothing after the release').toEqual([{ to: 6 }])
  })

  test('a redraw hands the module fresh props and the drag it is holding', () => {
    const hand = seat({ offset: MAX, max: MAX, accent: 'claude' })

    hand.fire({ type: 'down', y: 8 })

    // The pane moved the window and redrew: the module is called again, with
    // where the window now sits, the grab held where the hand took it.
    const redrawn = rail({ offset: 10, max: MAX, accent: 'claude' }, hand.surface)

    expect(textOf(redrawn).indexOf('█'), 'the thumb sits on the seat the new offset says').toBe(4)

    hand.fire({ type: 'move', y: 1, button: 'left' })

    // grab still 1: the thumb's top to 0 of 7 over 20.
    expect(hand.posts).toEqual([{ to: 0 }])
  })
})
