/* @jsxRuntime classic */
/* @jsx h */
/* @jsxFrag Fragment */
import type { ClientModule, JsonValue } from 'claude-code'

/**
 * The rail's own module, drawn inside a `Client` the pane places on its right
 * edge (see `railView` in view.tsx, which owns the positioning and the fallback
 * to a column of buttons).
 *
 * A button can only be pressed, one cell at a time; a scrollbar is dragged. The
 * surface is where the pointer can be held: after a `down` the instance keeps
 * every `move` until the `up`, past the edges too, so the thumb follows the
 * hand. Each seat the drag lands on is posted to the hooks module, which moves
 * the window and redraws the pane -- and with it this module, with fresh props
 * and the same held grab.
 */

/** What the pane hands each drawing: where the window sits, how far it can go, the thumb's colour. */
export type RailProps = { offset: number; max: number; accent: string }

/** What a press leaves behind: the row within the thumb the hand took hold of. */
type Grab = { grab: number | null }

const shapeOf = (rows: number, max: number): { len: number; span: number } => ({
  // The same arithmetic the button rail draws by (view.tsx): the thumb's
  // length is the window's share of the body, the span the track it travels.
  len: Math.max(1, Math.min(rows, Math.floor((rows * rows) / (Math.max(0, max) + rows)))),
  span: Math.max(1, rows - Math.max(1, Math.min(rows, Math.floor((rows * rows) / (Math.max(0, max) + rows))))),
})

/** Where the thumb's top sits for an offset: the row-proportional seat of the window. */
const seatOf = (span: number, max: number, offset: number): number =>
  max <= 0 ? 0 : Math.max(0, Math.min(span, Math.round((span * offset) / max)))

const rail: ClientModule<RailProps & JsonValue, Grab> = (props, surface) => {
  const { Box, Text } = surface.elements
  const rows = Math.max(1, surface.rows)
  const { len, span } = shapeOf(rows, props.max)
  const seated = seatOf(span, props.max, props.offset)

  surface.onPointer(event => {
    if (event.type === 'down') {
      if (event.y >= seated && event.y < seated + len) {
        // The hand took the thumb: nothing moves yet, the drag is anchored.
        surface.setState({ grab: event.y - seated })

        return
      }

      // The track above or below the thumb: the window jumps to the click
      // first, as the button rail jumps, and the drag that may follow is
      // anchored on where the thumb is about to land.
      const targetAt = Math.max(0, Math.min(span, event.y < seated ? event.y : event.y - len + 1))
      const to = Math.max(0, Math.min(props.max, Math.round((targetAt * props.max) / span)))

      surface.post({ to })
      surface.setState({ grab: event.y - seatOf(span, props.max, to) })

      return
    }

    const grab = event.type === 'move' ? surface.state?.grab : null

    if (event.type === 'move' && event.button !== undefined && typeof grab === 'number') {
      // A held drag: the thumb's top goes to the pointer, the window with it.
      surface.post({ to: Math.max(0, Math.min(props.max, Math.round(((event.y - grab) * props.max) / span))) })

      return
    }

    if (event.type === 'up') {
      surface.setState({ grab: null })
    }
  })

  return (
    <Box flexDirection="column" width={1}>
      {Array.from({ length: rows }, (_, row) => {
        const isThumb = row >= seated && row < seated + len

        return (
          <Text key={`rail-${row}`} color={isThumb ? props.accent : undefined} dimColor={!isThumb}>
            {isThumb ? '█' : '│'}
          </Text>
        )
      })}
    </Box>
  )
}

export default rail
