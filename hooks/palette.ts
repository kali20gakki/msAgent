/**
 * The colours the pane draws in.
 *
 * `auto` stays inside Claude Code's own theme: a theme key is drawn in the
 * person's theme, dark or light, so nothing the pane writes fights the screen it
 * sits on. `light` is the escape hatch for a dark terminal where the pane reads
 * poorly: it paints its own background behind every row it draws and writes dark
 * text on it, because a plugin can only colour the rows it lays out -- the pane's
 * own background belongs to the theme.
 *
 * The ANSI names in the light skin are the ones that stay legible on white;
 * yellow and cyan are not used, since they are not.
 */
export type Skin = {
  /** Painted behind every row the pane draws. Absent means "the terminal's own". */
  background?: string
  /** The colour of ordinary text. Absent keeps the theme's. */
  text?: string
  head: string
  good: string
  bad: string
  warn: string
  accent: string
}

export const autoSkin: Skin = {
  head: 'suggestion',
  good: 'success',
  bad: 'error',
  warn: 'warning',
  accent: 'claude',
}

export const lightSkin: Skin = {
  background: 'white',
  text: 'black',
  head: 'blue',
  good: 'green',
  bad: 'red',
  warn: 'magenta',
  accent: 'blue',
}

/** The skin a setting names; anything but `light` is the theme's own. */
export function skinOf(style: string): Skin {
  return style.trim().toLowerCase() === 'light' ? lightSkin : autoSkin
}
