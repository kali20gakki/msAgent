/** The small formatting a pane row needs, beside the drawing itself. */

const ANSI = /\u001b\[[0-9;]*m/g

/**
 * The columns one character takes on the screen.
 *
 * A terminal cell is not a character: a CJK ideograph takes two of them, a
 * combining mark takes none. The native transcript measures every row this way
 * (`ink/stringWidth`); a pane that counts `.length` instead wraps Chinese text
 * one line early and lays rows over each other, so the same arithmetic lives
 * here. Ambiguous-width characters are narrow, the way the native build reads
 * them in a Western context.
 */
const isWide = (point: number): boolean =>
  (point >= 0x1100 && point <= 0x115f) ||
  (point >= 0x2e80 && point <= 0x303e) ||
  (point >= 0x3041 && point <= 0x33ff) ||
  (point >= 0x3400 && point <= 0x4dbf) ||
  (point >= 0x4e00 && point <= 0x9fff) ||
  (point >= 0xa000 && point <= 0xa4cf) ||
  (point >= 0xa960 && point <= 0xa97f) ||
  (point >= 0xac00 && point <= 0xd7a3) ||
  (point >= 0xf900 && point <= 0xfaff) ||
  (point >= 0xfe10 && point <= 0xfe19) ||
  (point >= 0xfe30 && point <= 0xfe52) ||
  (point >= 0xfe54 && point <= 0xfe66) ||
  (point >= 0xfe68 && point <= 0xfe6b) ||
  (point >= 0xff00 && point <= 0xff60) ||
  (point >= 0xffe0 && point <= 0xffe6) ||
  (point >= 0x16fe0 && point <= 0x16fe4) ||
  (point >= 0x17000 && point <= 0x18cd5) ||
  (point >= 0x1b000 && point <= 0x1b2fb) ||
  (point >= 0x1f004 && point <= 0x1f9ff) ||
  (point >= 0x1fa70 && point <= 0x1faff) ||
  (point >= 0x20000 && point <= 0x3fffd)

const isZeroWidth = (point: number): boolean =>
  (point >= 0x0300 && point <= 0x036f) ||
  (point >= 0x0483 && point <= 0x0489) ||
  (point >= 0x0591 && point <= 0x05bd) ||
  (point >= 0x05bf && point <= 0x05c2) ||
  (point >= 0x0610 && point <= 0x061a) ||
  (point >= 0x064b && point <= 0x065f) ||
  point === 0x0670 ||
  (point >= 0x06d6 && point <= 0x06dc) ||
  (point >= 0x06df && point <= 0x06e4) ||
  (point >= 0x0711 && point <= 0x0711) ||
  (point >= 0x0730 && point <= 0x074a) ||
  (point >= 0x07a6 && point <= 0x07b0) ||
  (point >= 0x0e31 && point <= 0x0e31) ||
  (point >= 0x0e34 && point <= 0x0e3a) ||
  (point >= 0x0e47 && point <= 0x0e4e) ||
  (point >= 0x0eb1 && point <= 0x0eb1) ||
  (point >= 0x0eb4 && point <= 0x0ebc) ||
  (point >= 0x0ec8 && point <= 0x0ecd) ||
  (point >= 0x200b && point <= 0x200f) ||
  (point >= 0x2060 && point <= 0x2064) ||
  (point >= 0xfe00 && point <= 0xfe0f) ||
  (point >= 0xfe20 && point <= 0xfe2f) ||
  point === 0xfeff

const widthOfPoint = (point: number): number => {
  if (point <= 0x1f || (point >= 0x7f && point <= 0x9f)) {
    return 0
  }

  if (isZeroWidth(point)) {
    return 0
  }

  return isWide(point) ? 2 : 1
}

/** The columns a string takes on the screen, as the native `stringWidth` counts them. */
export function widthOf(text: string): number {
  let width = 0

  for (const char of String(text ?? '')) {
    width += widthOfPoint(char.codePointAt(0) ?? 0)
  }

  return width
}

/** A string cut at `columns` display columns, with an ellipsis when it was cut. */
export function clipToWidth(text: string, columns: number): string {
  const value = String(text ?? '')

  if (columns <= 0) {
    return ''
  }

  if (widthOf(value) <= columns) {
    return value
  }

  const head: string[] = []
  let used = 0

  for (const char of value) {
    const width = widthOfPoint(char.codePointAt(0) ?? 0)

    // One column stays behind for the ellipsis, so the row is never wider than
    // the room it was given.
    if (used + width > columns - 1) {
      break
    }

    head.push(char)
    used += width
  }

  return `${head.join('')}…`
}

/** A string split at `columns` display columns: its head, and everything after. */
export function cutToWidth(text: string, columns: number): { head: string; tail: string } {
  const value = String(text ?? '')

  if (columns <= 0) {
    return { head: '', tail: value }
  }

  const head: string[] = []
  let used = 0

  for (const char of value) {
    const width = widthOfPoint(char.codePointAt(0) ?? 0)

    // A word wider than the room is still broken: the first character goes on
    // the line even when it alone does not fit, or the break would never happen.
    if (used + width > columns && head.length > 0) {
      break
    }

    head.push(char)
    used += width
  }

  return { head: head.join(''), tail: value.slice(head.join('').length) }
}

/** One line, no control characters, no wider than `width` columns. */
export function clip(text: string, width: number): string {
  const flat = String(text ?? '')
    .replace(ANSI, '')
    .replace(/\s+/g, ' ')
    .trim()

  return clipToWidth(flat, width)
}

/**
 * What a call returned, as its own lines. `clip` flattens to one line -- what a
 * row needs, and the opposite of what an opened body needs -- so a body keeps its
 * line breaks here and is cut on the character count instead.
 */
export function clipBody(value: unknown, limit = 1200): string {
  const text = String(value ?? '')
    .replace(ANSI, '')
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .map((line) => line.trimEnd())
    .filter((line) => line.trim() !== '')
    .join('\n')

  // Whole characters, never halves: a cut at `.slice` counts UTF-16 units,
  // and a cut that lands inside an emoji's surrogate pair leaves a character
  // no table can name -- the kind of text child a tree can be refused over.
  const chars = Array.from(text)

  return chars.length <= limit ? text : `${chars.slice(0, Math.max(0, limit - 1)).join('')}…`
}

/**
 * One piece of a row, cut to `width` columns.
 *
 * Unlike `clip`, spaces are kept: a row is several pieces side by side, and the
 * space in `"⏺ "` or in the `⎿` gutter is what holds the row together.
 */
export function clipPiece(text: string, width: number): string {
  if (width <= 0) {
    return ''
  }

  const flat = String(text ?? '')
    .replace(ANSI, '')
    .replace(/[\r\n\t]/g, ' ')

  return clipToWidth(flat, width)
}

/** `count` and its noun, singular when it is one. */export const plural = (count: number, noun: string): string => `${count} ${noun}${count === 1 ? '' : 's'}`

/** An invocation id as a row shows it: enough to tell two apart, never the whole hash. */
export const shortId = (id: string | null | undefined): string => (id ?? '').slice(0, 8)

/** A duration as a pane writes it: seconds under a minute, then minutes, then hours. */
export function agoOf(ms: number): string {
  const seconds = Math.max(0, Math.round(ms / 1000))

  if (seconds < 60) {
    return `${seconds}s`
  }

  if (seconds < 3600) {
    return `${Math.floor(seconds / 60)}m${String(seconds % 60).padStart(2, '0')}s`
  }

  return `${Math.floor(seconds / 3600)}h${String(Math.floor((seconds % 3600) / 60)).padStart(2, '0')}m`
}

/** Paths in a run header are long; the last two parts say which run it is. */
export function tailPath(path: string): string {
  const parts = String(path ?? '')
    .replace(/\\/g, '/')
    .split('/')
    .filter(part => part !== '')

  return parts.length >= 2 ? parts.slice(-2).join('/') : String(path ?? '')
}

/**
 * A tool's own name, the way the native row names it.
 *
 * An MCP tool arrives as `mcp__<server>__<tool>` and is drawn
 * `<server> - <tool> (MCP)` -- the name `services/mcp/client.ts` gives it, where
 * the server is part of what the call is.
 */
export function toolName(name: string): string {
  if (!name.startsWith('mcp__')) {
    return name
  }

  const parts = name.split('__')
  const rest = parts.slice(1).filter(part => part !== '')

  if (rest.length < 2) {
    return name
  }

  const tool = rest.slice(1).join('__')

  return `${rest[0]} - ${tool} (MCP)`
}

/** A stamp a new run directory is named with: `20261110-183012`. */
export function stampOf(nowMs: number): string {
  const at = new Date(nowMs)
  const two = (value: number) => String(value).padStart(2, '0')

  return (
    `${at.getFullYear()}${two(at.getMonth() + 1)}${two(at.getDate())}` +
    `-${two(at.getHours())}${two(at.getMinutes())}${two(at.getSeconds())}`
  )
}
