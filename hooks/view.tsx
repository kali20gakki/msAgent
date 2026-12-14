/* @jsxRuntime classic */
/* @jsx h */
/* @jsxFrag Fragment */
import type { Elements, RenderChildren, RenderElement } from 'claude-code'

import {
  agentOfPhase,
  agentStageOf,
  completedRoleStages,
  countsOf,
  detailOf,
  isCallOpen,
  isExpanded,
  isStepOpen,
  isThinkOpen,
  measuresOf,
  SPINE,
  roleStageStatuses,
  type TokenBudgetAccount,
  treeOf,
  type ActivityLine,
  type AgentStageView,
  type AgentView,
  type FeedEntry,
  type KernelAccount,
  type Measures,
  type OptixAccount,
  type PaneState,
  type StepView,
  type ToolCall,
  type TreeRow,
} from './model'
import type { Skin } from './palette'
import { agoOf, clip, clipPiece, cutToWidth, plural, tailPath, toolName, widthOf } from './text'

/** The elements a pane draws with: the terminal's whole table, no map and no raster. */
export type Kit = Pick<Elements['terminal'], 'Box' | 'Text' | 'Button'> & {
  /**
   * The region a surface module draws in, when the surface offers one: the rail
   * hands its column to `./rail.tsx` to hold the pointer a scrollbar is dragged
   * by. Absent -- an older surface, or a module that failed -- the rail falls
   * back to a column of buttons, which can only be pressed.
   */
  Client?: Elements['terminal']['Client']
}

export type PaneActions = {
  toggle: (invocationId: string) => void
  toggleCall: (toolUseId: string) => void
  toggleThink: (thinkId: string) => void
  toggleStep: (key: string) => void
  collapseAgents?: () => void
  expandAgents?: () => void
  stop: () => void
  /** What the drawing seated its window at, and the body's last offset: the scroll that moves it reads these. */
  noteScroll?: (offset: number, max: number) => void
  /** Moves the window by rows, signed: the rail's track asks for a jump, the wheel for a tick. */
  scrollBy?: (by: number) => void
}

export type PaneFrame = {
  columns: number
  rows: number
  placement: string
  isStopArmed: boolean
  skin: Skin
  /** The clock running tasks are timed by; 0 when the pane has not been told one. */
  nowMs?: number
  /** Where the body's window sits, 0 at its top; the pane scrolls itself, the engine does not. */
  offset?: number
  /** Whether the window keeps to the body's end as the body grows. */
  followEnd?: boolean
  /** Whether the rail may hand its column to a surface module; false once one failed there. */
  railClient?: boolean
}

/** The rows a pane asks for before it will draw anything but a line. */
const MIN_PANE_ROWS = 6
/** The most lines of the control plane's account drawn at once. */
const FEED_DRAWN = 5
/** The most finished steps drawn at once: the spine already says where the run stands. */
const STEPS_DRAWN = 8
/** The most outputs an opened step shows: the file keeps fifty, a person reads a page. */
const STEP_OPEN_OUTPUTS = 12

/**
 * The colour a row is drawn in.
 *
 * A skin that paints its own background must also name its text colour: leaving
 * the theme's light-on-dark text on a white row is how a pane becomes unreadable
 * in the other direction.
 */
const paint = (skin: Skin, color?: string): Record<string, string> => {
  const props: Record<string, string> = {}

  if (skin.background !== undefined) {
    props.backgroundColor = skin.background
  }

  if (color !== undefined) {
    props.color = color
  } else if (skin.text !== undefined) {
    props.color = skin.text
  }

  return props
}

const fill = (skin: Skin): Record<string, string> =>
  skin.background === undefined ? {} : { backgroundColor: skin.background }

function rule(kit: Kit, frame: PaneFrame, title: string, width: number): RenderChildren {
  const { Box, Text } = kit
  const skin = frame.skin
  // The rule shares its row with the title, and a rule one column wider than
  // the pane wraps: the room is counted, not assumed. An untitled rule is the
  // plain separator the head opens with -- the whole row, no leading gap.
  const head = Math.max(1, width - 4 - widthOf(title))

  return (
    <Box key={`rule-${title}`} {...fill(skin)}>
      {title === '' ? null : <Text {...paint(skin, skin.head)}>{title}</Text>}
      <Text {...paint(skin)} dimColor>{title === '' ? '─'.repeat(width) : ` ${'─'.repeat(head)}`}</Text>
    </Box>
  )
}

/** One blank row: the breathing room between two blocks of the body. */
function gapRow(kit: Kit, skin: Skin, key: string): RenderChildren {
  const { Box, Text } = kit

  return (
    <Box key={key} {...fill(skin)}>
      <Text {...paint(skin)}>{' '}</Text>
    </Box>
  )
}

const statusColor = (skin: Skin, agent: AgentView): string => {
  if (agent.status === 'completed') {
    return skin.good
  }

  return agent.status === '' ? skin.text ?? skin.head : skin.bad
}

const statusWord = (agent: AgentView): string => {
  if (agent.status === '') {
    return agent.runningTools > 0 ? 'working' : 'waiting'
  }

  return agent.status === 'completed' ? 'done' : agent.status
}

/**
 * The word a person reads for an agent's role. An invocation registers under
 * the machine's own role id -- `optix` names the hyperparameter-search agent's
 * module, while the phase it serves is HYPERPARAM; a row and the spine must
 * call the same thing by the same name. The mapping is display-only: the role
 * id stays what the model and the run's own files say. A role without an entry
 * shows itself -- never an error, never a blank.
 */
const AGENT_ROLE_WORDS: Record<string, string> = { optix: 'hyperparam' }

const roleWord = (role: string): string => AGENT_ROLE_WORDS[role] ?? role

function agentRow(kit: Kit, row: TreeRow, state: PaneState, frame: PaneFrame, actions: PaneActions): RenderChildren {
  const { Box, Text, Button } = kit
  const skin = frame.skin
  const width = frame.columns
  const agent = row.agent
  const isOpen = isExpanded(state, agent.invocationId)
  const hasLines = agent.lines.length > 0
  // A row's place in the tree is said twice: the tag says what kind of row it is,
  // the indent says whose it is. Without either, a run of one root and four
  // subagents reads as five peers.
  const indent = '   '.repeat(Math.max(0, row.depth))
  const tag = row.depth === 0 ? '[Agent]' : '[Subagent]'
  // A slot whose delivery was refused is re-spawned as a fresh invocation of the
  // same role, so a run can hold two `kernel` rows that are two different
  // conversations. The second and later carry their ordinal -- without it the
  // rows read as one agent drawn twice.
  const attempt =
    row.depth === 0
      ? [...state.agents.values()].filter(a => a.parentInvocationId === null && a.role === agent.role)
          .findIndex(a => a.invocationId === agent.invocationId) + 1
      : 0
  const name = `${tag} ${roleWord(agent.role)}${attempt > 1 ? `（第${attempt}次）` : ''}`
  const mark = isOpen ? '▾ ' : hasLines ? '▸ ' : '· '
  const tried = ` · ${plural(agent.toolCount, 'tool')}`

  // The row is two runs side by side in one row, so the room between them is
  // divided before either is drawn: the status keeps what it needs, the name
  // keeps what is left, and neither wraps onto a second line pushing the tree
  // down. Measured in columns -- a Chinese closing line is twice its `.length`.
  const status = `${statusWord(agent)}${agent.source === 'msagent-trace' ? ' · trace' : ''}`
  const right = clip(status + clip(tried, Math.max(0, width - 24)), Math.max(0, Math.floor((width - 4) / 2)))
  const rightWidth = widthOf(right)
  const markWidth = widthOf(`${indent}${mark}`)
  const nameWidth = Math.max(0, width - rightWidth - markWidth - 1)

  return (
    <Box key={agent.invocationId} justifyContent="space-between" {...fill(skin)}>
      <Button key={agent.invocationId} plain onPress={() => actions.toggle(agent.invocationId)}>
        {/* The mark alone is dim: the tag is part of the name, and a row reads as
            one thing -- `[Agent] test-main` in one colour. The invocation id is
            the pane's own key, not a word for the person (the run's own log
            redacts it besides), so it stays in the address the press answers by
            and out of the row. Open or folded, the row is the same row: the ▾/▸
            alone says which it is, and a title that changed weight when it was
            pressed reads as two things. */}
        <Text dimColor wrap="truncate-end">
          {clipPiece(`${indent}${mark}`, Math.max(4, markWidth))}
        </Text>
        <Text {...paint(skin, skin.head)} bold wrap="truncate-end">
          {clipPiece(name, Math.max(10, nameWidth))}
        </Text>
      </Button>
      <Text {...paint(skin, statusColor(skin, agent))} wrap="truncate-end">
        {right}
      </Text>
    </Box>
  )
}

/** The glyph the native transcript starts a row with (`constants/figures.ts`). */
const GLYPH = '⏺'
/** The gutter before a call's result: it starts under the name, not under the glyph. */
const GUTTER = '  ⎿  '
/** A body line under the gutter lines up with the gutter's own text. */
const GUTTER_INDENT = '     '
/** How many lines of a call's own output an opened row shows. */
const OPENED_LINES = 6

/** One run of characters on a row: the native row is several Texts side by side, not one. */
export type Piece = { text: string; color?: string; dim?: boolean; bold?: boolean; italic?: boolean; keep?: boolean }

/** One row of an open agent's activity, laid out the way the native transcript lays it out. */
/** One row of an open agent's activity. `block` is the call or line it belongs to. */
type ActivityRow = { key: string; pieces: Piece[]; toolUseId: string | null; thinkId: string | null; block: number }

/**
 * A line that is not a call: the shape the native transcript gives it.
 *
 * The native `AssistantTextMessage` opens a message with the same `⏺` glyph a
 * tool row opens with, in the plain text colour -- an agent's sentence and an
 * agent's call read as the same stream of work. Notes keep their own `!` mark.
 */
function plainPieces(line: ActivityLine, skin: Skin): Piece[] {
  if (line.kind === 'note') {
    return [{ text: `! ${line.text}`, color: line.isError ? skin.bad : skin.warn }]
  }

  return [{ text: `${GLYPH} ${line.text}`, color: line.isError ? skin.bad : undefined }]
}

/**
 * A thinking block as the native transcript draws it: `∴ Thinking`, dim and
 * italic, one line until it is opened.
 *
 * The native `AssistantThinkingMessage` keeps the whole row `dimColor italic`,
 * and the spinner says the time the same block took (`thought for Ns`). A block
 * the transcript timed says the time; one it did not keeps the word alone.
 */
function thinkingPieces(line: ActivityLine): Piece[] {
  // A block still growing has no time yet: it says it is thinking, the way
  // the native stream does, and the finished row replaces it with the time.
  if (line.partial === true) {
    return [{ text: '∴ Thinking…', dim: true, italic: true, keep: true }]
  }

  const seconds = line.durationMs != null && line.durationMs > 0 ? Math.max(1, Math.round(line.durationMs / 1000)) : 0

  return [{ text: seconds > 0 ? `∴ Thought for ${seconds}s` : '∴ Thinking', dim: true, italic: true, keep: true }]
}

/** What opening a thinking row adds: its own words, under the gutter a body answers in. */
function thinkingBody(line: ActivityLine): Piece[][] {
  return line.text
    .split('\n')
    .filter(text => text.trim() !== '')
    .slice(0, OPENED_LINES)
    .map(text => [{ text: GUTTER_INDENT, dim: true }, { text, dim: true, italic: true }])
}

/**
 * A call as `AssistantToolUseMessage` draws it: `⏺ Name(aim)`.
 *
 * Three parts, three Texts: the glyph in the call's status colour (red on a
 * failure, green once it came back, dim while it runs), the name in bold, and the
 * aim in plain brackets. The cross and the coloured name are not in the native
 * row -- the glyph is the whole verdict there, and it is here too.
 */
function callPieces(call: ToolCall, isOpen: boolean, hasMore: boolean, skin: Skin): Piece[] {
  const status = call.status === 'failed' ? skin.bad : call.status === 'ok' ? skin.good : undefined
  const pieces: Piece[] = [
    { text: `${GLYPH} `, color: status, dim: call.status === 'running' },
    { text: toolName(call.name), bold: true },
  ]

  if (call.arg !== '') {
    pieces.push({ text: `(${call.arg})` })
  }

  // The native transcript opens a call with ctrl+o; a pane needs an invitation
  // that can be seen before it is clicked, and `▸` is the mark it already uses.
  // `keep` is what stops a long path from spending the room it needs.
  if (hasMore) {
    pieces.push({ text: ` ${isOpen ? '▾' : '▸'}`, dim: true, keep: true })
  }

  return pieces
}

/** `Read 12 lines` draws its count bold in the native row; the rest stays plain. */
function resultPieces(text: string, color: string | undefined): Piece[] {
  const read = /^(Read) (\d+) (lines?)$/.exec(text)

  if (read === null) {
    return [{ text, color }]
  }

  return [
    { text: read[1], color },
    { text: ` ${read[2]} `, color, bold: true },
    { text: read[3], color },
  ]
}

/** The lines a call answered with: an MCP answer is several rows, others one. */
const resultLinesOf = (call: ToolCall): string[] => (call.result === '' ? [] : call.result.split('\n'))

/**
 * Where a row's own text continues onto a second line.
 *
 * The native transcript wraps a long line under whatever it hangs from: a body
 * continues under the `⎿` gutter's text, a call's name under the name, a
 * sentence under its own two-space gutter.
 */
function continuationOf(pieces: Piece[]): string {
  const first = pieces[0]?.text ?? ''

  if (first.includes('⎿')) {
    return GUTTER_INDENT
  }

  if (first.startsWith(GLYPH)) {
    return '  '
  }

  const spaces = /^ +/.exec(first)

  return spaces === null ? '  ' : spaces[0]
}

/** Western words stay whole; CJK text has break opportunities without spaces. */
function tokensOf(text: string): string[] {
  const parts = text.split(/(\s+|[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}（【《「『“‘，。、：；！？）】》」』”’]\p{M}*)/u)
  const tokens: string[] = []
  let token = ''

  for (const part of parts) {
    if (part === '') continue
    // Keep opening punctuation with the following text and closing punctuation with the preceding text.
    if (token !== '' && !/[（【《「『“‘]$/u.test(token) && !/^[，。、：；！？）】》」』”’]/u.test(part)) {
      tokens.push(token)
      token = ''
    }
    token += part
  }

  if (token !== '') tokens.push(token)
  return tokens
}

/**
 * One row of pieces, as the lines it takes up.
 *
 * A row wider than the pane is not cut with an ellipsis: the native transcript
 * wraps it, and the rest of the sentence is the point. Pieces keep their own
 * weight and colour across the break, and what is marked `keep` (the marker that
 * says a call opens) stays on the first line rather than being spent on a wrap.
 *
 * Every measure here is in columns: a pane that measured `.length` instead would
 * wrap a Chinese sentence half a line early, and the rows it counted would not
 * be the rows the terminal drew.
 */
export function wrapPieces(pieces: Piece[], width: number, prefix = continuationOf(pieces)): Piece[][] {
  const prefixWidth = widthOf(prefix)
  const kept = pieces.filter(piece => piece.keep === true)
  const keptWidth = kept.reduce((total, piece) => total + widthOf(piece.text), 0)
  const lines: Piece[][] = []

  let line: Piece[] = []
  let used = 0
  let limit = Math.max(4, width - keptWidth)

  const append = (text: string, piece: Piece): void => {
    const last = line[line.length - 1]

    if (
      last !== undefined &&
      last.color === piece.color &&
      last.dim === piece.dim &&
      last.bold === piece.bold &&
      last.italic === piece.italic
    ) {
      last.text += text
    } else {
      line.push({ text, color: piece.color, dim: piece.dim, bold: piece.bold, italic: piece.italic })
    }

    used += widthOf(text)
  }

  const breakLine = (): void => {
    lines.push(line)
    line = prefix === '' ? [] : [{ text: prefix, dim: true }]
    used = prefixWidth
    limit = Math.max(4, width)
  }

  for (const piece of pieces) {
    if (piece.keep === true) {
      continue
    }

    for (const token of tokensOf(piece.text)) {
      if (token.trim() === '') {
        // A space that no longer fits is where the break was going to happen.
        if (used + widthOf(token) <= limit) {
          append(token, piece)
        }

        continue
      }

      let rest = token

      while (rest !== '') {
        const room = limit - used

        if (room > 0 && widthOf(rest) <= room) {
          append(rest, piece)
          rest = ''
          continue
        }

        if (used <= prefixWidth) {
          // Nothing on this line but its own indent: a word wider than the pane
          // is broken where it stands, since no wrap can make it fit.
          const cut = cutToWidth(rest, Math.max(1, room))

          append(cut.head, piece)
          rest = cut.tail
          breakLine()
          continue
        }

        breakLine()
      }
    }
  }

  if (line.length > 0) {
    lines.push(line)
  }

  if (kept.length > 0 && lines.length > 0) {
    lines[0].push(...kept)
  }

  return lines.length === 0 ? [pieces] : lines
}

/** Whether two rows say the same thing: the error prefix is the row's, not the text's. */
const saysSame = (a: string, b: string): boolean =>
  a.replace(/^Error: /, '').trim() === b.replace(/^Error: /, '').trim()

/** What opening a call adds: the aim the row shortened, and the body it hides. */
function openedRows(call: ToolCall, skin: Skin): Piece[][] {
  const outcome = call.status === 'failed' ? skin.bad : undefined
  const rows: Piece[][] = []

  if (call.detail !== '' && call.detail !== call.arg) {
    rows.push([{ text: GUTTER_INDENT, dim: true }, { text: call.detail, dim: true }])
  }

  // Nothing the `⎿` rows already say is drawn again -- the same text at the same
  // width is not what opening a call is for. What is left is the body nobody has
  // read yet: the file that was read, the lines a command printed. A count of
  // hidden rows is the row's, not the body's, so it is not drawn twice either.
  const said = resultLinesOf(call)
  const body = call.output === '' ? [] : call.output.split('\n')
  const extra = body
    .filter(line => !/^… \+\d+ lines$/.test(line))
    .filter(line => !said.some(other => saysSame(line, other)))
    .slice(0, OPENED_LINES)

  for (const text of extra) {
    rows.push([{ text: GUTTER_INDENT, dim: true }, { text, color: outcome }])
  }

  return rows
}

/**
 * An agent's activity, with each call's outcome where the call is.
 *
 * The native transcript answers every call on one `⎿` row beneath it -- an error
 * as readily as a success -- so that row is drawn without being asked for.
 * Opening a call adds what the row had to shorten and what came back as its own
 * lines, the way the transcript's own expansion does.
 */
export function activityRows(state: PaneState, agent: AgentView, rows: number, skin: Skin): ActivityRow[] {
  const drawn: ActivityRow[] = []
  // A call and the rows it answers with are one block: the pane may drop an old
  // block to fit the height, but never the call of a `⎿` it keeps -- an answer
  // with nothing above it reads as somebody else's.
  let block = 0
  const add = (key: string, pieces: Piece[]): void => {
    drawn.push({ key: `${agent.invocationId}-${key}-${drawn.length}`, pieces, toolUseId: null, thinkId: null, block })
  }

  for (const [index, line] of detailOf(agent, rows).entries()) {
    const call = line.kind === 'tool' ? line.call : undefined

    block += 1

    if (call === undefined) {
      // A thinking block keeps the position it holds in the record: the index
      // of its line is the stable address the toggle is keyed by, the way a
      // call's own id is.
      if (line.kind === 'thinking') {
        const thinkId = `${agent.invocationId}-think-${index}`

        add(thinkId, thinkingPieces(line))
        drawn[drawn.length - 1].thinkId = thinkId

        if (isThinkOpen(state, thinkId)) {
          for (const pieces of thinkingBody(line)) {
            add(`${thinkId}-body`, pieces)
          }
        }

        continue
      }

      add(`${line.kind}`, plainPieces(line, skin))
      continue
    }

    const isOpen = isCallOpen(state, call.id)
    const outcome = call.status === 'failed' ? skin.bad : undefined
    const opened = openedRows(call, skin)

    add(`${call.id}-call`, callPieces(call, isOpen, opened.length > 0, skin))
    drawn[drawn.length - 1].toolUseId = call.id

    // An answer of several rows starts under the `⎿` gutter and lines up with it:
    // that is how the native row draws an MCP answer, whose body is the point.
    resultLinesOf(call)
      .slice(0, OPENED_LINES)
      .forEach((line, index) => {
        add(`${call.id}-result`, [{ text: index === 0 ? GUTTER : GUTTER_INDENT, dim: true }, ...resultPieces(line, outcome)])
      })

    if (!isOpen) {
      continue
    }

    for (const pieces of opened) {
      add(`${call.id}-more`, pieces)
    }
  }

  return drawn.slice(-rows)
}

/** What one agent did, as one row an element: the body windows these, not the agent. */
function activityRowsOf(
  kit: Kit,
  state: PaneState,
  agent: AgentView,
  frame: PaneFrame,
  actions: PaneActions,
): RenderChildren[] {
  const { Box, Text, Button } = kit
  const skin = frame.skin
  const width = frame.columns
  const indent = '    '

  // The whole account, every block of it. The pane keeps its own window over
  // the body, so nothing is dropped on the way in: the rows that do not fit
  // wait under the window, a scroll away, not in the agent's own memory. A row
  // wider than the pane is wrapped, not cut: the native transcript continues it
  // under its own gutter, and the tail of a sentence is exactly what a person
  // opened the pane to read. (`Infinity` because one source line answers as
  // several rows: a call plus the `⎿` rows under it.)
  const drawn = activityRows(state, agent, Number.POSITIVE_INFINITY, skin)
  const budget = Math.max(8, width - indent.length)
  const lines = drawn.flatMap(row =>
    wrapPieces(row.pieces, budget).map((pieces, index) => ({
      key: `${row.key}-${index}`,
      pieces,
      toolUseId: index === 0 ? row.toolUseId : null,
      thinkId: index === 0 ? row.thinkId : null,
      block: row.block,
    })),
  )
  const blocks: (typeof lines)[] = []

  for (const line of lines) {
    const last = blocks[blocks.length - 1]

    if (last === undefined || last[0].block !== line.block) {
      blocks.push([line])
    } else {
      last.push(line)
    }
  }

  // One blank row between a message's blocks: the native transcript puts a
  // margin above every `⏺` row and none above the `⎿` rows that answer it
  // (`addMargin` on each AssistantToolUseMessage). A pane without them reads as
  // one dense paragraph of work.
  for (let index = blocks.length - 1; index >= 1; index -= 1) {
    blocks[index].unshift({
      key: `${agent.invocationId}-gap-${index}`,
      pieces: [],
      toolUseId: null,
      thinkId: null,
      block: blocks[index][0].block,
    })
  }

  const shown = blocks.flat()

  if (shown.length === 0) {
    return [
      <Box key={`${agent.invocationId}-nothing`} {...fill(skin)}>
        <Text {...paint(skin)} dimColor>
          {`${indent}nothing said yet`}
        </Text>
      </Box>,
    ]
  }

  return shown.map(row => {
    // The blank row between blocks: one Text of one space, the way a
    // margin is a row the terminal owns.
    if (row.pieces.length === 0) {
      return (
        <Box key={row.key} {...fill(skin)}>
          <Text {...paint(skin)}>{' '}</Text>
        </Box>
      )
    }

    const parts = row.pieces.map((piece, index) => (
      <Text
        key={`${row.key}-${index}`}
        {...paint(skin, piece.color)}
        bold={piece.bold}
        dimColor={piece.dim}
        italic={piece.italic}
      >
        {piece.text}
      </Text>
    ))

    // A Button holds strings and Texts only, so it presses the row's own
    // pieces inside the row rather than the row itself. A wrapped row is
    // still one call: its first line is the one that opens it.
    return (
      <Box flexDirection="row" key={row.key} {...fill(skin)}>
        <Text {...paint(skin)}>{indent}</Text>
        {row.toolUseId === null && row.thinkId === null ? (
          parts
        ) : (
          <Button
            key={row.toolUseId ?? row.thinkId ?? ''}
            plain
            onPress={() => {
              if (row.toolUseId !== null) {
                actions.toggleCall(row.toolUseId)
              } else {
                actions.toggleThink(row.thinkId ?? '')
              }
            }}
          >
            {parts}
          </Button>
        )}
      </Box>
    )
  })
}

/** What went wrong beneath the run: drawn at the body's end, because it explains a silent pane. */
function troubleRowsOf(kit: Kit, state: PaneState, frame: PaneFrame): RenderChildren[] {
  const { Box, Text } = kit
  const skin = frame.skin
  const messages = [
    ...state.errors.map(text => ({ text: `! ${text}`, color: skin.bad })),
    ...state.warnings.map(text => ({ text: `· ${text}`, color: skin.warn })),
  ]
  return messages.slice(-6).flatMap(line => wrapLine(line, frame.columns)).map((line, index) => (
    <Box key={`trouble-${index}`} {...fill(skin)}>
      <Text {...paint(skin, line.color)}>{line.text}</Text>
    </Box>
  ))
}

/**
 * What the phase the run stands in is made of, as the count it keeps.
 *
 * BASELINE is golden then perf (`src/tuner/phases/handlers.py` runs them in
 * that order); KERNEL is one agent per invocation of the slot. The numbers
 * are the machine's own -- the succeeded rounds its gates count by -- so the
 * row quotes the gate rather than estimating beside it.
 */
function spineSubOf(state: PaneState): string {
  const progress = state.progress

  if ((state.phase === 'BASELINE' || state.phase === 'FINAL_BENCH') && progress !== null) {
    return progress.golden < progress.goldenTotal
      ? `golden ${progress.golden}/${progress.goldenTotal}`
      : `perf ${progress.perf}/${progress.perfTotal}`
  }

  // The kernel slot's phase: DOMAIN_KERNEL since the slot joined the domain
  // chain, E_PRIME_REPROFILE in run directories recorded before the refactor.
  if (state.phase === 'DOMAIN_KERNEL' || state.phase === 'E_PRIME_REPROFILE') {
    return state.kernelNo != null && state.kernelNo > 0 ? `agent ${state.kernelNo}` : ''
  }

  return ''
}

/**
 * The run's spine: the phases it walks, where it stands on them, and the
 * measure the phase it stands in is made of.
 *
 * One row, read left to right: what is done (`✓`), where it stands (`●` with
 * the count that phase keeps), what is left (`·`). The domain chain past the
 * kernel slot is drawn from the start, so the whole road is readable before
 * the run walks it. A row too narrow for the whole spine keeps where the run
 * stands above all: the phases behind it give way first, and the road ahead
 * is packed from where the run stands outward -- the next slot says more to a
 * narrow row than the far end of the road does.
 */
function spineBlock(kit: Kit, state: PaneState, frame: PaneFrame): RenderChildren {
  const { Box, Text } = kit
  const skin = frame.skin
  const width = Math.max(16, frame.columns)
  const gap = '  '
  // The spine's own names, whole: the slots the engine's chain walks are the
  // pane's own map, drawn whether or not the run has reached them yet.
  const slots: readonly string[] = SPINE

  // One segment per phase: the name, its mark, and -- for the phase the run
  // stands in -- the count that phase is made of. A run that has closed stands
  // nowhere: its advice is over, so the last slot it stood in reads done (`✓`)
  // rather than keeping a `●` a reader would take for work still under way.
  // Both halves of the end say so -- the phase the run closed in, and the
  // stop that closed it -- since an account can carry either without the other.
  const closed = state.phase === 'CLOSE' || state.stopped === 'closed'

  const segments = slots.map((name, index) => {
    const isDone = closed || index < state.spine
    const isHere = !closed && index === state.spine
    const sub = isHere ? spineSubOf(state) : ''

    return {
      text: `${name} ${isDone ? '✓' : isHere ? '●' : '·'}${sub === '' ? '' : ` ${sub}`}`,
      color: isDone ? skin.text : isHere ? skin.head : skin.text,
      dim: !isHere,
      bold: isHere,
    }
  })

  // The row is built outward from where the run stands: that segment is always
  // drawn, the ones behind it while they fit, and the ones ahead from the
  // next slot forward -- the road a run still has to walk reads nearest
  // first, and the far end of the chain outranks nothing it can wait behind.
  const at = state.spine >= 0 && state.spine < slots.length ? state.spine : 0
  const kept: typeof segments = [segments[at]]
  let used = widthOf(segments[at].text)

  for (let index = at - 1; index >= 0; index -= 1) {
    const cost = widthOf(segments[index].text) + widthOf(gap)

    if (used + cost > width) {
      break
    }

    kept.unshift(segments[index])
    used += cost
  }

  const ahead: typeof segments = []

  for (let index = at + 1; index < segments.length; index += 1) {
    const cost = widthOf(segments[index].text) + widthOf(gap)

    if (used + cost > width) {
      break
    }

    ahead.push(segments[index])
    used += cost
  }

  kept.push(...ahead)

  return (
    <Box key="spine" {...fill(skin)}>
      {kept.map((segment, index) => (
        <Text
          key={`spine-${index}`}
          {...paint(skin, segment.color)}
          bold={segment.bold}
          dimColor={segment.dim}
          wrap="truncate-end"
        >
          {index === 0 ? segment.text : `${gap}${segment.text}`}
        </Text>
      ))}
    </Box>
  )
}

/**
 * Where the phase's own agent stands inside its own work, as one row under the
 * spine: the stages its brief walks it through, each with its mark. The row is
 * named the way the agent's own row in the body is named (`[Agent] kernel`), so
 * the two rows read as one thing.
 *
 * A row too narrow for the whole walk fills what width it has, taking the
 * stages in this order: the one it stands on, the two beside it, the ends of
 * its walk, then the rest outward from where it stands. Only the stages that
 * would overrun the row are left out, and they fall out of the middle -- the
 * head is where it started and the tail is where it is headed, so both ends
 * stay and only the road between them is shortened, one ellipsis per gap. The
 * stage it stands on is never cut: it is why the row exists.
 *
 * Only the walk is said here. What the agent is running right now belongs to
 * the agent's own account below -- its row in the body, and the running stage
 * of the phase -- not to a second tail on this line.
 */
function agentStageRow(kit: Kit, agent: AgentView, stage: AgentStageView, frame: PaneFrame): RenderChildren {
  const { Box, Text } = kit
  const skin = frame.skin
  const width = Math.max(16, frame.columns)
  const gap = '  '
  // A finished agent's walk is behind it: the row reads from its start, the
  // way a finished thing is read.
  const anchor = stage.failed || stage.running ? Math.max(0, stage.at) : 0

  const segments = stage.words.map((name, index) => {
    const done = stage.done[index]
    const isHere = index === stage.at && (stage.running || stage.failed)
    const failed = stage.statuses ? stage.statuses[index] === 'failed' : isHere && stage.failed
    const active = stage.statuses ? stage.statuses[index] === 'running' : isHere && stage.running
    const mark = failed ? '✗' : done ? '✓' : active ? '●' : '·'

    return {
      text: `${name} ${mark}`,
      color: failed ? skin.bad : active ? skin.head : skin.text,
      dim: !done && !active && !failed,
      bold: active || failed,
    }
  })

  const tag = agent.parentInvocationId === null ? '[Agent]' : '[Subagent]'
  const lead = `${tag} ${roleWord(agent.role)} · `

  // An account-less kernel agent has no words to place: the row keeps only
  // its name and its live tail -- no guessed walk beside them.
  if (stage.words.length === 0) {
    const bare: Piece[] = [{ text: lead, color: skin.head, bold: true }]

    if (stage.live !== '') {
      bare.push({ text: clipPiece(` · ${stage.live}`, Math.max(0, width - widthOf(lead))), dim: true })
    }

    return (
      <Box key={`agent-stage-${agent.invocationId}`} {...fill(skin)}>
        {bare.map((piece, index) => (
          <Text
            key={`stage-${index}`}
            {...paint(skin, piece.color)}
            bold={piece.bold}
            dimColor={piece.dim}
            wrap="truncate-end"
          >
            {piece.text}
          </Text>
        ))}
      </Box>
    )
  }

  // The row as these stages are drawn: the lead, then each kept stage with the
  // gap before it -- or with the ellipsis that stands for the stages left out
  // between them. One source for both drawing and measuring: what an ellipsis
  // costs depends on where the holes it stands for end up, so the row is
  // measured off the pieces it would really draw.
  const piecesOf = (chosen: ReadonlySet<number>): Piece[] => {
    const out: Piece[] = [{ text: lead, color: skin.head, bold: true }]
    let last = -1

    segments.forEach((segment, index) => {
      if (!chosen.has(index)) {
        return
      }

      if (last === -1) {
        if (index > 0) {
          out.push({ text: `…${gap}`, dim: true })
        }
      } else if (index > last + 1) {
        out.push({ text: `${gap}…${gap}`, dim: true })
      } else {
        out.push({ text: gap })
      }

      out.push({ text: segment.text, color: segment.color, dim: segment.dim, bold: segment.bold })
      last = index
    })

    if (last >= 0 && last < segments.length - 1) {
      out.push({ text: `${gap}…`, dim: true })
    }

    return out
  }
  const widthOfKept = (chosen: ReadonlySet<number>): number =>
    piecesOf(chosen).reduce((sum, piece) => sum + widthOf(piece.text), 0)

  const kept = new Set<number>([anchor])

  const whole = widthOfKept(new Set(segments.map((_, index) => index)))

  if (whole <= width) {
    segments.forEach((_, index) => kept.add(index))
  } else {
    // The order a narrowed row keeps its stages in: the one it stands on, the
    // two beside it, the ends of its walk, then the rest walking outward. A
    // stage is taken whenever the row it makes still fits -- so the row shows
    // as much of the walk as it has width for, and the ellipsis only stands
    // for what really had no room.
    const order: number[] = [anchor, anchor - 1, anchor + 1, 0, segments.length - 1]

    for (let step = 2; step < segments.length; step += 1) {
      order.push(anchor - step, anchor + step)
    }

    for (const index of order) {
      if (index < 0 || index >= segments.length || kept.has(index)) {
        continue
      }

      kept.add(index)

      if (widthOfKept(kept) > width) {
        kept.delete(index)
      }
    }
  }

  const pieces = piecesOf(kept)

  return (
    <Box key={`agent-stage-${agent.invocationId}`} {...fill(skin)}>
      {pieces.map((piece, index) => (
        <Text
          key={`stage-${index}`}
          {...paint(skin, piece.color)}
          bold={piece.bold}
          dimColor={piece.dim}
          wrap="truncate-end"
        >
          {piece.text}
        </Text>
      ))}
    </Box>
  )
}

/** One line of the run's own account of its steps, as the pane draws it. */
type StepLine = { text: string; color?: string; dim?: boolean; bold?: boolean }

type StepHead = {
  fold: string
  mark: string
  markColor: string
  title: string
  summary: string
  color?: string
  bold?: boolean
}

/** One step of the account as the pane draws it: a head line, and the outputs behind it. */
type StepGroup = {
  key: string
  head: StepHead
  /** The lines that fold away: the rounds a finished step ran, the work a current one has done. */
  body: StepLine[]
  /** Whether there is anything to open: a step with no outputs is a plain line. */
  hasBody: boolean
}

/**
 * The task the current step is running now, as the newest line under its
 * finished rounds: the round it is on and the requests it has finished, plain
 * (not dim) against the dim rounds above it -- the last line being the bright
 * one is the whole "still going" it says.
 */
function runningLineOf(state: PaneState, task: PaneState['running'][number], nowMs: number): string {
  const held = state.feed.find(
    row => row.what === 'task' && row.taskId === task.taskId && row.isRunning,
  )
  const startedAtMs = held === undefined ? 0 : held.startedAtMs
  const elapsed =
    startedAtMs > 0 && nowMs > startedAtMs ? ` · ${agoOf(nowMs - startedAtMs)}` : ''
  const measure = measureTailOf(state, {
    what: 'task',
    taskId: task.taskId,
    taskKind: task.taskKind,
    isRunning: true,
    startedAtMs,
    status: '',
    elapsedSec: null,
    error: '',
    repeat: null,
    throughput: null,
    load: '',
    requests: task.requests,
    total: task.total,
    samples: null,
    failedRequests: null,
  })

  return `${measure === '' ? task.taskKind : measure.replace(/^ · /, '')}${elapsed}`
}

/**
 * The phase's predefined plan, one line a step: done ones say what they ended
 * with, the running one opens its own detail (intro, finished rounds, the live
 * task line), pending ones are the run's own word for what comes next. A
 * skipped step is named as such -- it did not happen, and the plan says why
 * not by not having run. A failed step keeps its detail open too: which round
 * failed, and how, is what the ⚠ is for.
 */
function wrapLine({ text, ...style }: StepLine, width: number): StepLine[] {
  const pieces = [{ text: clipPiece(text, Number.POSITIVE_INFINITY) }]
  return wrapPieces(pieces, width)
    .map(row => ({ text: row.map(piece => piece.text).join(''), ...style }))
    .filter(line => line.text.trim() !== '')
}

function checklistBodyOf(
  state: PaneState,
  step: StepView,
  skin: Skin,
  nowMs: number,
): StepLine[] {
  const lines: StepLine[] = []

  if (step.intro !== '') {
    lines.push({ text: step.intro, dim: true })
  }

  for (const item of step.checklist) {
    const isPending = item.status === 'pending'
    const isSkipped = item.status === 'skipped'
    const isRunning = item.status === 'running'
    const isFailed = item.status === 'failed'
    const isInterrupted = item.status === 'interrupted'
    // An interrupted step entered and fell without an ending of its own: a
    // plain ○ would say it never ran, and a checklist read that way would
    // say the opposite of what happened.
    const mark = isFailed ? '⚠' : isInterrupted ? '✗' : isRunning ? '▶' : item.status === 'done' ? '✓' : isSkipped ? '–' : '○'
    let tail = ''

    // A failed step says why it failed -- a round count beside a ⚠ says
    // nothing about what went wrong; every other state carries the count.
    if (isFailed && item.result !== '') {
      tail = ` · ${withAttempt(item.status, item.attempt, item.result)}`
    } else if (item.rounds != null && item.rounds > 0) {
      tail = isPending
        ? ` · ×${item.rounds}`
        : ` · ${item.roundsDone}/${item.rounds}`
    } else if (item.result !== '' && !isRunning && !isPending && !isSkipped) {
      tail = ` · ${item.result}`
    }

    lines.push({
      text: `${mark} ${item.title}${tail}`,
      dim: isPending || isSkipped,
      bold: isRunning,
      color: isFailed || isInterrupted ? skin.bad : undefined,
    })

    if (!isRunning && !isFailed && !isInterrupted) {
      continue
    }

    if (item.intro !== '') {
      lines.push({ text: `  ⎿ ${item.intro}`, dim: true })
    }

    // The rounds this step has finished, each the round's own one line; the
    // running round is left to the live task line, which says it better (it
    // carries the count AISBench reads and the clock).
    for (const round of item.roundsDetail) {
      if (round.status === 'running' || round.status === 'pending') {
        continue
      }

      const said =
        round.result !== ''
          ? withAttempt(round.status, round.attempt, round.result)
          : round.label !== ''
            ? round.label
            : `round ${round.no}`

      lines.push({ text: `  ⎿ ${said}`, dim: true, color: round.status === 'failed' ? skin.bad : undefined })
    }

    for (const task of state.running) {
      if (task.taskKind === item.key) {
        lines.push({ text: `  ⎿ ${runningLineOf(state, task, nowMs)}` })
      }
    }
  }

  return lines
}

/**
 * The frames a waiting line turns through, one a redraw. The pane redraws on
 * the bridge's rows, and while the hyperparam domain runs the collect task's
 * state beat is what moves them -- so the frame is stepped by the same two
 * seconds the heartbeat speaks, and a line that cannot turn (a quiet pane)
 * still reads as a wait, one still dot among dots.
 */
const WAIT_FRAMES = '⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'

const waitSpinnerOf = (nowMs: number): string =>
  WAIT_FRAMES.charAt(Math.floor(nowMs / 2000) % WAIT_FRAMES.length)

/**
 * An agent's own account, drawn the way a phase's predefined plan is: one line
 * a stage -- the done ones named, the one it stands in bold with its live
 * detail under it, the pending ones the runtime's own word for what comes
 * next. A stage entered more than once says so: re-entering a stage is the
 * invocation's own fact about its walk. The heartbeat age is the live line's
 * clock -- the runtime beats every ten seconds, and a pane that reads it
 * knows the invocation is still breathing. An inner walk's own count (the
 * hyperparam search's candidates tried) rides the live line when the account
 * carries one. Where the invocation fell is the last line, in the error's own
 * words.
 */
function accountBodyOf(account: KernelAccount | OptixAccount, step: StepView, skin: Skin, nowMs: number): StepLine[] {
  const lines: StepLine[] = []
  const statuses = roleStageStatuses(account, step)
  for (const [index, stage] of account.stages.entries()) {
    const status = statuses[index]
    const mark = status === 'failed' ? '✗' : status === 'done' ? '✓' : status === 'running' ? '▶' : '○'
    const visits = stage.visit > 1 ? ` · ${stage.visit} 次` : ''
    lines.push({
      text: `${mark} ${stage.id}${visits}`,
      dim: status === 'pending',
      bold: status === 'running',
      color: status === 'failed' ? skin.bad : undefined,
    })

    if (status !== 'running') continue

    const progress = 'stepProgress' in account ? account.stepProgress : null
    const parts = [
      account.step,
      account.candidateId !== '' ? `候选 ${account.candidateId}` : '',
      progress !== null ? `${progress.completed}/${progress.total} ${progress.unit}` : '',
      account.message,
    ].filter(part => part !== '')
    const beatMs = Date.parse(account.heartbeatAt)
    const age =
      Number.isFinite(beatMs) && nowMs > beatMs ? ` · ${agoOf(nowMs - beatMs)}前` : ''

    if (parts.length > 0 || age !== '') {
      lines.push({ text: `  ⎿ ${parts.join(' · ')}${age}` })
    }
  }

  if (account.error !== '') {
    lines.push({ text: `⚠ ${account.error}`, color: skin.bad })
  }

  return lines
}

/**
 * A failure that took more than one attempt says so: a run that tripped its
 * fuse on the third strike reads differently from one that fell at the first,
 * and the attempts are what the fuse itself counted. Anything that succeeded,
 * or failed once, keeps its own words.
 */
const withAttempt = (status: string, attempt: number, text: string): string =>
  status === 'failed' && attempt > 1 ? `${text}（第 ${attempt} 次尝试）` : text

/**
 * The run's own account of its steps, one step a row, newest last.
 *
 * Every step opens the same way -- its intro (what it was for), the rounds it
 * ran, and for the step the run stands in, the task it is running now as the
 * newest line -- and folds to its own one line: what it was, and what it
 * ended with. A finished step is folded by the run's own move to the next
 * one; the step the run stands in opens, and a fold is a person's answer,
 * kept while the run stays where it is. The fold mark every step carries
 * keeps the account a column, not a stepped margin. Chronological, the way
 * the spine above it is.
 */
function stepGroupsOf(state: PaneState, skin: Skin, width: number, nowMs: number): StepGroup[] {
  const step = state.step
  const kernel = state.kernel
  const optix = state.optix
  const quant = state.quant

  if (step === null) {
    return []
  }

  const room = Math.max(8, width)
  const groups: StepGroup[] = []

  const of = (done: StepView, isCurrent: boolean): StepGroup => {
    const isOpen = isStepOpen(state, done.key)
    const isRunning = isCurrent && done.status === 'running'
    const isBlocked = done.status === 'blocked'
    const mark = isBlocked ? '!' : isRunning ? '●' : '✓'
    const color = isBlocked ? skin.warn : isRunning ? skin.head : skin.text
    const markColor = isBlocked ? skin.warn : isRunning ? skin.head : skin.good
    const tail = done.summary === '' ? '' : ` · ${done.summary}`
    const body: StepLine[] = []
    const bodyRoomWidth = Math.max(4, room - 4)

    const account = done.key === 'kernel' ? kernel : done.key === 'hyperparam' ? optix : done.key === 'quant' ? quant : null
    const returnedStages = account === null ? completedRoleStages(done) : []
    if (done.checklist.length > 0) {
      // The phase's predefined plan: one line a step, pending ones included --
      // what the run will do next is the plan's own word, not a guess. The
      // running step carries its own detail: its intro, the rounds it has
      // finished, and the live task line under it.
      body.push(...checklistBodyOf(state, done, skin, nowMs))
    } else if (account === null && returnedStages.length === 0 && (done.key === 'hyperparam' || done.key === 'quant')) {
      // A domain agent writes its own state at its first move; until then the
      // only rows the block could say are the machine's (service.stop,
      // domain.spawn, domain.collect), which read as progress the agent has
      // not made. One line says what the wait is, its spinner turning on the
      // heartbeat a running collect already speaks: a block that is waiting
      // must look like it, not like work that finished.
      body.push({ text: `⎿ ${waitSpinnerOf(nowMs)} 等待 agent 完成初始化…`, dim: true })
    } else {
      if (done.intro !== '') {
        body.push({ text: done.intro, dim: true })
      }

      // An agent with an account of its own (the kernel's role runtime, the
      // hyperparam agent's) says the agent's own words when that account
      // arrived: the stages of its walk, the candidate it is trying, the beat
      // it is on. The control plane's task kinds (domain.spawn,
      // domain.collect) are machine bookkeeping -- kept out of the way when
      // there is a real account to read.
      if (account !== null) {
        body.push(...accountBodyOf(account, done, skin, nowMs))
      } else {
        for (const name of returnedStages) body.push({ text: `✓ ${name}` })
        // A step with more rounds than the pane shows keeps its head in the file,
        // not on screen -- but the cut must say so: rows that simply vanish read
        // as lost rounds, not as a page turned.
        const hidden = Math.max(0, done.outputs.length - STEP_OPEN_OUTPUTS)
        if (hidden > 0) {
          body.push({ text: `⎿ … 前 ${hidden} 条更早`, dim: true })
        }

        for (const output of done.outputs.slice(-STEP_OPEN_OUTPUTS)) {
          if (output.text !== '') {
            body.push({ text: `⎿ ${output.text}`, dim: true, color: /失败/.test(output.text) ? skin.bad : undefined })
          }
        }

        // What the step is running right now: the account's own running tasks,
        // one line each, plain against the dim rounds above them.
        if (isRunning) {
          for (const task of state.running) {
            body.push({ text: `⎿ ${runningLineOf(state, task, nowMs)}` })
          }
        }
      }
    }

    // The fold mark sits before the status, the way an agent's row carries its
    // own ▾ first: what opens the row reads as the row's own control.
    const fold = body.length > 0 ? (isOpen ? '▾ ' : '▸ ') : ''

    return {
      key: done.key,
      head: {
        fold,
        mark,
        markColor,
        title: clip(done.title, Number.POSITIVE_INFINITY),
        summary: clipPiece(tail, Number.POSITIVE_INFINITY),
        color,
        bold: isRunning,
      },
      body: isOpen ? body.flatMap(line => wrapLine(line, bodyRoomWidth)) : [],
      hasBody: body.length > 0,
    }
  }

  for (const done of state.steps.filter(other => other.key !== step.key).slice(-STEPS_DRAWN)) {
    groups.push(of(done, false))
  }

  groups.push(of(step, true))

  return groups
}

/** The run's own account of its steps, as the rows the body windows: one row an element. */
function stepRowsOf(
  kit: Kit,
  state: PaneState,
  groups: readonly StepGroup[],
  frame: PaneFrame,
  actions: PaneActions,
): RenderChildren[] {
  const { Box, Text, Button } = kit
  const skin = frame.skin
  const rows: RenderChildren[] = []

  groups.forEach((group, index) => {
    const isOpen = group.hasBody && isStepOpen(state, group.key)
    const { fold, mark, markColor, title, summary, color, bold } = group.head
    const lead = `${fold}${mark} `
    const label: Piece[] = [{ text: title, color, bold }]
    if (summary !== '') label.push({ text: summary, dim: true })

    if (index > 0) {
      rows.push(gapRow(kit, skin, `step-gap-${group.key}`))
    }

    const labelWidth = Math.max(4, frame.columns - widthOf(lead))
    wrapPieces(label, labelWidth, '').forEach((pieces, rowIndex) => {
      const first = rowIndex === 0
      const content = [
        first && fold !== '' ? <Text key="fold" {...paint(skin)} dimColor>{fold}</Text> : null,
        first ? (
          <Text key="mark" {...paint(skin, markColor)} bold={bold}>{`${mark} `}</Text>
        ) : (
          <Text key="indent" {...paint(skin)}>{' '.repeat(widthOf(lead))}</Text>
        ),
        ...pieces.map((piece, position) => (
          <Text key={`label-${position}`} {...paint(skin, piece.color)} bold={piece.bold} dimColor={piece.dim}>
            {piece.text}
          </Text>
        )),
      ].filter(Boolean)
      rows.push(
        <Box key={`step-${group.key}-${rowIndex}`} {...fill(skin)}>
          {first && group.hasBody ? (
            <Button key={group.key} plain onPress={() => actions.toggleStep(group.key)}>{content}</Button>
          ) : content}
        </Box>,
      )
    })

    if (isOpen) {
      group.body.forEach((line, lineIndex) => {
        rows.push(
          <Box key={`${group.key}-body-${lineIndex}`} {...fill(skin)}>
            <Text {...paint(skin)}>{'    '}</Text>
            <Text
              {...paint(skin, line.color)}
              dimColor={line.dim}
              bold={line.bold}
            >
              {line.text}
            </Text>
          </Box>,
        )
      })
    }
  })

  return rows
}

/**
 * The measure a task row itself names, as the tail of its line.
 *
 * A running bench round says which round of the run it is and, while AISBench
 * is counting, how many requests it has finished out of the ones it was asked
 * for; a finished one says what it read and what the reading was made of; a
 * profile task says which load it worked on. Tasks that carry no measure say
 * nothing -- a row is not a place to guess one.
 */
function measureTailOf(state: PaneState, entry: Extract<FeedEntry, { what: 'task' }>): string {
  if (entry.taskKind === 'bench.perf' || entry.taskKind === 'bench.golden') {
    if (entry.isRunning) {
      const progress = state.progress

      // Bench rounds run in order and a failed one is re-run as the same
      // round, so the rounds done plus one is the round running -- the same
      // arithmetic the machine's own dispatch makes of the count. Said as
      // "第 N 轮" (the round number), not "N/M" (a ratio): the checklist
      // line right above already carries the done/total ratio, and two
      // same-looking fractions meaning different things read as one.
      const round =
        progress !== null && (state.phase === 'BASELINE' || state.phase === 'FINAL_BENCH')
          ? entry.taskKind === 'bench.perf'
            ? ` · perf 第 ${Math.min(progress.perf + 1, progress.perfTotal)} 轮`
            : ` · golden 第 ${Math.min(progress.golden + 1, progress.goldenTotal)} 轮`
          : ''

      // The round's own live count, read from AISBench's cache by the bridge:
      // the requests it has finished out of the ones it was asked for. The
      // count is the tool's own doing, so a version that stops writing it says
      // nothing rather than a number guessed beside it.
      const live =
        entry.requests != null ? ` · ${entry.requests}${entry.total != null ? `/${entry.total}` : ''} req` : ''

      return `${round}${live}`
    }

    // What the round read, and what the reading was made of: the throughput,
    // the samples the verdict keeps, and the requests that failed -- each
    // said only when the round itself said it.
    const read = entry.throughput != null ? ` · ${Math.round(entry.throughput)} tok/s` : ''
    const samples = entry.samples != null ? ` · N=${entry.samples}` : ''
    const failed = entry.failedRequests != null && entry.failedRequests > 0 ? ` · 失败 ${entry.failedRequests}` : ''

    return `${read}${samples}${failed}`
  }

  if (entry.taskKind === 'profile.collect' || entry.taskKind === 'profile.parse') {
    return entry.load === '' ? '' : ` · ${entry.load}`
  }

  return ''
}

/**
 * One line of the control plane's account, as the row the pane draws.
 *
 * The task id says what the task is (it carries the round and the kind), the
 * mark says where it stands, and the machine's own measures -- a duration, a
 * reading, a failure's words -- are drawn as they were given, never invented.
 */
function feedLine(state: PaneState, entry: FeedEntry, nowMs: number, skin: Skin): { text: string; color?: string } {
  if (entry.what === 'phase') {
    return { text: `↪ ${entry.phase}${entry.reason === '' ? '' : ` · ${entry.reason}`}`, color: skin.text }
  }

  const measure = measureTailOf(state, entry)

  if (entry.isRunning) {
    // A task the pane watched start is timed by the clock it was told; one a
    // pane only attached to has no start to time it from, and says so by
    // saying nothing rather than by counting from where it happened to arrive.
    const elapsed =
      entry.startedAtMs > 0 && nowMs > entry.startedAtMs ? ` · ${agoOf(nowMs - entry.startedAtMs)}` : ''

    return { text: `▸ ${entry.taskId}${elapsed}${measure}`, color: skin.head }
  }

  // Sub-second durations say nothing a row needs: the id and the verdict do.
  const took = entry.elapsedSec != null && entry.elapsedSec >= 1 ? ` · ${agoOf(entry.elapsedSec * 1000)}` : ''

  if (entry.status === 'failed' || entry.status === 'error') {
    return { text: `✗ ${entry.taskId}${took}${entry.error === '' ? '' : ` · ${entry.error}`}`, color: skin.bad }
  }

  if (entry.status === 'succeeded') {
    return { text: `✓ ${entry.taskId}${took}${measure}`, color: skin.good }
  }

  return { text: `· ${entry.taskId}${took} · ${entry.status}`, color: skin.warn }
}

/** The control plane's own account, as the rows the body windows. */
function feedRowsOf(kit: Kit, state: PaneState, frame: PaneFrame, feed: readonly FeedEntry[]): RenderChildren[] {
  const { Box, Text } = kit
  const skin = frame.skin

  return feed
    .map(entry => feedLine(state, entry, frame.nowMs ?? 0, skin))
    .flatMap(line => wrapLine(line, frame.columns))
    .map((line, index) => (
      <Box key={`feed-${index}`} {...fill(skin)}>
        <Text {...paint(skin, line.color)} wrap="truncate-end">
          {line.text}
        </Text>
      </Box>
    ))
}

/** The run's numbers gathered in one place, one step a row: what it was, and what it measured. */
function measuresRowsOf(kit: Kit, measures: Measures, frame: PaneFrame): RenderChildren[] {
  const { Box, Text } = kit
  const skin = frame.skin
  const width = Math.max(16, frame.columns)

  return measures.rows.flatMap(row => {
    const pieces: Piece[] = [
      { text: clipPiece(row.label, Number.POSITIVE_INFINITY), color: skin.head, bold: true },
      { text: clipPiece(` · ${row.text}`, Number.POSITIVE_INFINITY) },
    ]
    return wrapPieces(pieces, width).map((line, index) => (
      <Box key={`measure-${row.key}-${index}`} {...fill(skin)}>
        {line.map((piece, position) => (
          <Text key={position} {...paint(skin, piece.color)} bold={piece.bold}>{piece.text}</Text>
        ))}
      </Box>
    ))
  })
}

/**
 * The rail on the pane's right edge: where the body's window sits in the body
 * it scrolls.
 *
 * Where the surface offers a `Client`, the column is handed to `./rail.tsx`, a
 * module that holds the pointer for the drag a scrollbar is used by: a press on
 * the thumb anchors it, a move drags the window along, every seat posted back
 * through `ui.message`. Where it does not -- an older surface, or a module that
 * failed there (`railClient` false) -- the same geometry is drawn as one column
 * of buttons instead: a track row above the thumb carries the window up to the
 * click, one below carries it down, and the thumb itself is where it already is.
 * Either way the rail is drawn over the body's right margin, out of the flow,
 * so a body that scrolls never reflows for the rail that says it scrolls.
 */
function railView(
  kit: Kit,
  frame: PaneFrame,
  top: number,
  windowRows: number,
  max: number,
  offset: number,
  actions: PaneActions,
): RenderChildren {
  if (kit.Client !== undefined && frame.railClient !== false) {
    return clientRailView(kit.Client, kit, frame, top, windowRows, max, offset)
  }

  const { Box, Text, Button } = kit
  const skin = frame.skin
  const len = Math.max(1, Math.min(windowRows, Math.floor((windowRows * windowRows) / (max + windowRows))))
  const span = Math.max(1, windowRows - len)
  const seated = Math.max(0, Math.min(span, Math.round((span * offset) / max)))

  // The offset that puts the thumb's top where the click landed, as the rows
  // it asks the window to move: 0 on the thumb itself, which is already there.
  const jump = (row: number): number => {
    if (row >= seated && row < seated + len) {
      return 0
    }

    const targetAt = Math.max(0, Math.min(span, row < seated ? row : row - len + 1))

    return Math.round((targetAt * max) / span) - offset
  }

  return (
    <Box key="rail" position="absolute" right={0} top={top} bottom={1} flexDirection="column" {...fill(skin)}>
      {Array.from({ length: windowRows }, (_, row) => {
        const isThumb = row >= seated && row < seated + len

        return (
          <Button key={`rail-${row}`} plain onPress={() => actions.scrollBy?.(jump(row))}>
            <Text {...paint(skin, isThumb ? skin.accent : undefined)} dimColor={!isThumb}>
              {isThumb ? '█' : '│'}
            </Text>
          </Button>
        )
      })}
    </Box>
  )
}

/**
 * The rail as a surface module's region: the pane positions the column and
 * paints its background, `./rail.tsx` draws the thumb and holds the pointer.
 *
 * The props are plain data -- where the window sits, how far it can go, the
 * thumb's colour -- reached again on every redraw with the instance (and so the
 * drag it may be holding) kept where it was. The window moves when the module
 * posts a seat, answered by the `ui.message` hook in register.ts.
 */
function clientRailView(
  Client: NonNullable<Kit['Client']>,
  kit: Kit,
  frame: PaneFrame,
  top: number,
  windowRows: number,
  max: number,
  offset: number,
): RenderChildren {
  const { Box } = kit
  const skin = frame.skin

  return (
    <Box key="rail" position="absolute" right={0} top={top} bottom={1} flexDirection="column" {...fill(skin)}>
      <Client
        key="rail"
        module="./rail.tsx"
        width={1}
        height={windowRows}
        props={{ offset, max, accent: skin.accent }}
      />
    </Box>
  )
}

function titleLine(state: PaneState, width: number): string {
  const title = state.runId === '' ? 'msAgent Tuner' : `Tuner ${state.runId}`
  // The phase, its round and the control plane's reason all say themselves
  // under the title -- the spine says where the run stands, the step block
  // says why -- so the title names the run and nothing else. A run that
  // stopped keeps the one word that says it did: that is not said anywhere
  // else on the pane.
  const stopped = state.stopped === '' ? '' : ` · ${state.stopped}`

  return clip(`${title}${stopped}`, Math.max(8, width - 8))
}

function footer(kit: Kit, state: PaneState, frame: PaneFrame, actions: PaneActions): RenderChildren {
  const { Box, Text, Button } = kit
  const skin = frame.skin
  const isOver = state.endedReason !== '' || (!state.isLive && state.errors.length > 0)
  const stopLabel = frame.isStopArmed ? 'press again to stop' : 'stop'
  const canAct = !isOver && state.runDir !== ''
  const hasExpanded = state.expanded.size > 0
  const canFoldAgents = state.agents.size > 0 && (hasExpanded ? actions.collapseAgents !== undefined : actions.expandAgents !== undefined)
  const foldLabel = hasExpanded ? 'collapse agents' : 'expand agents'
  // What the buttons take, measured: `press again to stop` doubles it, and
  // the run directory on the right keeps what is left rather than pushing the
  // row onto a second line. Each button carries its own `[ ]` chrome.
  const labels = [...(canAct ? [stopLabel] : []), ...(canFoldAgents ? [foldLabel] : [])]
  const leftWidth = labels.reduce((total, label) => total + widthOf(label) + 4, 0) + Math.max(0, labels.length - 1)

  return (
    <Box flexDirection="row" justifyContent="space-between" width={frame.columns} {...fill(skin)}>
      <Box flexDirection="row" {...fill(skin)}>
        {canAct ? (
          <Button key="stop" onPress={actions.stop}>
            <Text {...paint(skin, frame.isStopArmed ? skin.bad : skin.accent)}>{stopLabel}</Text>
          </Button>
        ) : null}
        {canAct && canFoldAgents ? <Text {...paint(skin)}>{' '}</Text> : null}
        {canFoldAgents ? (
          <Button key="fold-agents" hotkey="c" onPress={hasExpanded ? actions.collapseAgents : actions.expandAgents}>
            <Text {...paint(skin, skin.head)}>{foldLabel}</Text>
          </Button>
        ) : null}
      </Box>
      <Text {...paint(skin)} dimColor wrap="truncate-end">
        {clip(
          state.endedReason !== '' ? `watch ended · ${state.endedReason}` : state.runDir === '' ? 'no run yet' : tailPath(state.runDir),
          Math.max(8, frame.columns - leftWidth),
        )}
      </Text>
    </Box>
  )
}

/**
 * One slot of the run's ledger, as the row the pane draws.
 *
 * The mark says where the slot stands (`✓` delivered, `●` running, `✗`
 * failed); the words beside it are the ledger's own -- the summary it wrote,
 * the agent's progress read out of its workspace state. A failed slot's
 * error rides its own line in the error colour: the why is the row's point.
 */
/**
 * The run's slot ledger, at the body's end -- problems only.
 *
 * A slot appears here when something is wrong: the executor marked it
 * `failed`, or its agent asked for a person (`needs_input`) instead of
 * delivering. A normal delivery is the spine's own good news -- the step
 * rows and the 读数 above already say it -- and stays off this block.
 */
export function ledgerRowsOf(kit: Kit, state: PaneState, frame: PaneFrame): RenderChildren[] {
  const { Box, Text } = kit
  const skin = frame.skin
  const width = Math.max(8, frame.columns)
  const rows: RenderChildren[] = []

  for (const slot of state.ledger.filter(item => item.isProblem)) {
    const isFailed = slot.phase === 'failed'
    // Every problem row reads in the error colour -- failed and needs_input
    // alike. "Stopped to ask" still gets its own mark (?) so the two stay
    // tellable, but a question to a person is an alarm the same way a crash
    // is; a dim/warn row disappears against the transcript it sits in.
    const isAsking = slot.agentStatus === 'needs_input'
    const mark = isFailed ? '✗' : isAsking ? '?' : '●'
    const markColor = skin.bad
    const bits: string[] = []

    if (slot.attempt !== null && slot.attempt > 1) {
      bits.push(`第 ${slot.attempt} 次`)
    }

    if (slot.progress !== null) {
      const stage = slot.progress.stage === '' ? '' : ` · ${slot.progress.stage}`
      bits.push(`进度 ${slot.progress.done}/${slot.progress.total}${stage}`)
    }

    if (slot.proposals !== null && slot.proposals > 0) {
      bits.push(`提案 ${slot.proposals} 支`)
    }

    if (slot.claimedE2eDeltaPct !== null) {
      bits.push(`声明 ${slot.claimedE2eDeltaPct > 0 ? '+' : ''}${Math.round(slot.claimedE2eDeltaPct * 10) / 10}%`)
    }

    const head = bits.length > 0 ? ` · ${bits.join(' · ')}` : ''
    const say = slot.detail !== '' ? `${slot.detail}${head}` : `${slot.phase}${head}`

    for (const line of wrapLine({ text: `${mark} ${slot.slot} ${say}`, color: skin.bad, dim: false, bold: false }, width)) {
      rows.push(
        <Box key={`ledger-${slot.slot}-${rows.length}`} {...fill(skin)}>
          <Text {...paint(skin)}>{'  '}</Text>
          <Text {...paint(skin, line.color)} dimColor={line.dim} bold={line.bold}>{line.text}</Text>
        </Box>,
      )
    }

    // The why rides the row for every problem slot -- but as its first
    // sentence only. A status_detail can run hundreds of characters (the
    // whole recovery matrix); the full text lives in agent_runtime.md, and
    // the pane pointing there keeps the block to a screen.
    if (slot.error !== '') {
      const firstSentence = slot.error.split(/(?<=[。！？！])|(?=\n)/)[0] ?? slot.error
      const why = firstSentence.length > 120 ? `${firstSentence.slice(0, 117)}…` : firstSentence
      const pointing = slot.error.length > firstSentence.length
        ? `${why}（详见 agent_runtime.md）`
        : why
      for (const line of wrapLine({ text: `⎿ ${pointing}`, dim: false, bold: false }, width)) {
        rows.push(
          <Box key={`ledger-${slot.slot}-err-${rows.length}`} {...fill(skin)}>
            <Text {...paint(skin)}>{'  '}</Text>
            <Text {...paint(skin, skin.bad)} dimColor={line.dim}>{line.text}</Text>
          </Box>,
        )
      }
    }
  }

  return rows
}

/**
 * The pane.
 *
 * The head is frozen and the body scrolls under it, the way a spreadsheet
 * freezes its first rows: which run and phase this is (the title, the rule,
 * the counts), where the run stands on the phases it walks (the spine), where
 * each working agent stands inside its own work (a stage row per agent -- the
 * phase's own first, whatever it delegated to under it), and the run's
 * own numbers on one line (the reading) stay put while everything beneath
 * them moves. The body holds the run's whole account -- its numbers gathered
 * in one place, its steps with what each one ended with, the control plane's
 * own lines for a run from before the account existed, the agent tree with
 * every open agent's whole activity kept entire, the step the run stands in
 * (beneath the agents: their work is what the steps behind it bought, so the
 * pane reads in the order the run ran), and whatever went wrong -- and the
 * pane windows that body itself: the engine is handed exactly the rows it
 * asked for, the wheel over the pane moves the pane's own window, and the rail
 * on the right edge says where that window sits.
 */
/**
 * The token budget line, said in the head while the run spends: spent over
 * effective with the ratio, the exhausted mark, and the accounting scope when
 * output tokens are estimated on this link -- a person reads what the budget
 * stands at before anything below. No account (old runs, nothing spent) keeps
 * the head exactly as it was; a meter failure says itself instead of numbers.
 */
function tokenBudgetRow(kit: Kit, account: TokenBudgetAccount | null, frame: PaneFrame): RenderChildren | null {
  if (account === null) {
    return null
  }

  const { Box, Text } = kit
  const skin = frame.skin

  if (account.meterError !== null) {
    return (
      <Box {...fill(skin)}>
        <Text {...paint(skin, skin.warn)} wrap="truncate-end">Token 计量失明:{account.meterError}</Text>
      </Box>
    )
  }

  const fmt = (n: number): string =>
    n >= 10_000_000 ? `${(n / 1_000_000).toFixed(1)}M` : n >= 10_000 ? `${Math.round(n / 1_000)}k` : n.toLocaleString('en-US')

  const head = account.effective === null
    ? `Token 消耗 ${fmt(account.spent)}`
    : `Token 预算 ${fmt(account.spent)}/${fmt(account.effective)} (${Math.min(999, Math.floor((account.spent / account.effective) * 100))}%${account.exhausted ? ' ·已超限' : ''})`

  // The per-role split, said beside the total when there is one to say: which
  // agent spent what. A run with no split yet (pre-baseline, or an invocation
  // the meter could not attribute) keeps the single line.
  const roleEntries = Object.entries(account.perRole).filter(([, n]) => n > 0)
  if (roleEntries.length === 0) {
    return (
      <Box {...fill(skin)}>
        <Text {...paint(skin, account.exhausted ? skin.warn : skin.text)} wrap="truncate-end">{head}</Text>
      </Box>
    )
  }
  const rolesText = roleEntries.map(([role, n]) => `${role} ${fmt(n)}`).join(' · ')

  return (
    <Box flexDirection="row" {...fill(skin)}>
      <Text {...paint(skin, account.exhausted ? skin.warn : skin.text)} wrap="truncate-end">{head}</Text>
      <Text {...paint(skin, skin.text)} dimColor wrap="truncate-end">{` · ${rolesText}`}</Text>
    </Box>
  )
}

export function paneView(kit: Kit, state: PaneState, frame: PaneFrame, actions: PaneActions): RenderChildren {
  const { Box, Text } = kit
  const skin = frame.skin
  const width = Math.max(16, frame.columns)
  const rows = Math.max(0, frame.rows)

  if (rows < MIN_PANE_ROWS) {
    return (
      <Box flexDirection="column" {...fill(skin)}>
        <Text {...paint(skin, skin.head)} wrap="truncate-end">{titleLine(state, width)}</Text>
      </Box>
    )
  }

  // The body keeps its last two columns for the rail, whether the rail is
  // drawn this frame or not: a body whose width changed with the rail's coming
  // and going would rewrap its own rows, and a window that changed its height
  // that way never settles. The head and the footer keep the whole width.
  const bodyWidth = Math.max(16, width - 2)
  const bodyFrame: PaneFrame = { ...frame, columns: bodyWidth }

  // ------------------------------------------------------------ frozen head
  // The phase's own agent is the one the head reads: what it delegated (a
  // profile-agent under the kernel) is work in flight too, but its stages are
  // the pane's guess out of its calls, and a row of guesses beside the run's
  // account said less than the agent's own row below says.
  const phaseAgent = agentOfPhase(state)
  const phaseStep = state.steps.find(step => step.phase === state.phase)
  const measures = measuresOf(state)

  const head: RenderChildren[] = [
    <Text key="title" {...paint(skin, skin.head)} bold wrap="truncate-end">{titleLine(state, width)}</Text>,
    rule(kit, frame, '', width),
    state.spine >= 0 ? spineBlock(kit, state, frame) : null,
    phaseAgent === null
      ? null
      : agentStageRow(kit, phaseAgent, agentStageOf(phaseAgent, state.kernel, state.optix, state.quant, phaseStep), frame),
    tokenBudgetRow(kit, state.tokenBudget, frame),
  ].filter((row): row is RenderChildren => row !== null)

  // Keep small readings in sight. If their wrapped rows take over the window,
  // the complete block scrolls with the steps, with room for the scroll rail.
  let scrollingReadings: RenderChildren[] = []
  if (measures.rows.length > 0) {
    const readings = [rule(kit, frame, '读数', width), ...measuresRowsOf(kit, measures, frame)]
    if (readings.length <= Math.floor((rows - head.length - 1) / 2)) {
      head.push(...readings)
    } else {
      scrollingReadings = [rule(kit, bodyFrame, '读数', bodyWidth), ...measuresRowsOf(kit, measures, bodyFrame)]
    }
  }

  // A body too short for the whole head keeps the three rows that say which
  // run this is; the rest of the head waits for the rows to come back.
  while (rows - head.length - 1 < 2 && head.length > 3) {
    head.pop()
  }

  // The head keeps one blank row under it, the same breathing room the body
  // keeps between its own blocks: the reading and the first step beneath it
  // are two blocks, not one paragraph. The blank is part of the head, so the
  // row it separates the window from is frozen with it.
  if (rows - head.length - 1 >= 3) {
    head.push(gapRow(kit, skin, 'gap-head'))
  }

  // ---------------------------------------------------------------- the body
  const tree = treeOf(state)
  // The run's own account of its steps already says what is running and what
  // just ended -- the control plane's task lines would say it twice. A run
  // from before the account existed (an old run watched for its history) has
  // no steps to say it, and keeps the task lines it always had.
  const feed = state.steps.length === 0 ? state.feed.slice(-FEED_DRAWN) : []
  const steps = stepGroupsOf(state, skin, bodyWidth, frame.nowMs ?? 0)
  // The step the run stands in is the last group of the account, and it waits
  // above the agents: a domain's step is entered before its agent is called, so
  // reading the body top to bottom follows the run itself -- the account first
  // (what it is doing), the agents under it (who is doing it). Below the agents
  // the live step read as belonging to the last agent row above it, and the
  // phase it opens said itself after the work it had already started.
  const current = steps.length > 0 ? steps[steps.length - 1] : null
  const done = current === null ? [] : steps.slice(0, -1)
  const body: RenderChildren[] = scrollingReadings
  let drawn = body.length > 0

  if (done.length > 0) {
    if (drawn) {
      body.push(gapRow(kit, skin, 'gap-steps'))
    }

    body.push(...stepRowsOf(kit, state, done, bodyFrame, actions))
    drawn = true
  }

  if (feed.length > 0) {
    if (drawn) {
      body.push(gapRow(kit, skin, 'gap-feed'))
    }

    body.push(...feedRowsOf(kit, state, bodyFrame, feed))
    drawn = true
  }

  if (current !== null) {
    if (drawn) {
      body.push(gapRow(kit, skin, 'gap-current'))
    }

    body.push(...stepRowsOf(kit, state, [current], bodyFrame, actions))
    drawn = true
  }

  if (tree.length > 0) {
    if (drawn) {
      body.push(gapRow(kit, skin, 'gap-tree'))
    }

    for (const row of tree) {
      body.push(agentRow(kit, row, state, bodyFrame, actions))

      if (isExpanded(state, row.agent.invocationId)) {
        body.push(...activityRowsOf(kit, state, row.agent, bodyFrame, actions))
      }
    }

    drawn = true
  }

  // The run's slot ledger, at the body's end: one line per slot, what it
  // stands in and -- when its agent keeps an account -- where that agent
  // stands in its own work. The executors' own words for "每个域 agent 怎么
  // 样了", said whether or not the slots' steps above still carry an account.
  if (state.ledger.length > 0) {
    if (drawn) {
      body.push(gapRow(kit, skin, 'gap-ledger'))
    }

    body.push(rule(kit, bodyFrame, '运行态', bodyWidth))
    body.push(...ledgerRowsOf(kit, state, bodyFrame))
    drawn = true
  }

  if (!drawn && state.runDir === '') {
    body.push(
      <Box key="no-run" {...fill(skin)}>
        <Text {...paint(skin)} dimColor wrap="truncate-end">
          {clip('no run yet: /msagent-tuner --model <M>', bodyWidth)}
        </Text>
      </Box>,
    )
  }

  body.push(...troubleRowsOf(kit, state, bodyFrame))

  // ------------------------------------------------------------- the window
  const windowRows = Math.max(0, rows - head.length - 1)
  const max = Math.max(0, body.length - windowRows)
  const offset =
    frame.followEnd === true ? max : Math.max(0, Math.min(Math.trunc(frame.offset ?? 0), max))

  // What the drawing seated: the scroll that moves the window reads this back,
  // so a wheel tick lands beside the rows the person is looking at.
  actions.noteScroll?.(offset, max)

  return (
    <Box flexDirection="column" width={width} {...fill(skin)}>
      {head}
      {body.slice(offset, offset + windowRows)}
      {footer(kit, state, frame, actions)}
      {max > 0 && windowRows > 0 ? railView(kit, frame, head.length, windowRows, max, offset, actions) : null}
    </Box>
  )
}

/**
 * The one row that stands in for the pane while it is closed, drawn above the
 * prompt: what the run says, and the button that brings the pane back.
 */
export function barView(kit: Kit, state: PaneState, skin: Skin, width: number, onShow: () => void): RenderElement {
  const { Box, Text, Button } = kit
  const counts = countsOf(state)

  return (
    <Box justifyContent="space-between" paddingRight={5} {...fill(skin)}>
      <Text {...paint(skin, state.errors.length > 0 ? skin.bad : skin.text)} wrap="truncate-end">
        {clip(`Tuner ${state.runId} · ${state.phase || 'starting'} · ${counts.agents} agents`, Math.max(8, width - 20))}
      </Text>
      <Button key="show" hotkey="t" onPress={onShow}>
        <Text {...paint(skin, skin.accent)}>show tuner</Text>
      </Button>
    </Box>
  )
}
