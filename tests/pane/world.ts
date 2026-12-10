import type { On, RenderElement, RenderNode } from 'claude-code'

/**
 * The world beneath the plugin, in memory: the files `$.fs.exists` answers
 * about, the rows a spawned bridge streams, and a record of everything the
 * plugin asked the engine to do. No process is started and no file is read.
 */
export type World = {
  files: Set<string>
  texts: Map<string, string>
  commands: string[]
  opened: { id: string; title?: string }[]
  closed: string[]
  logs: string[]
  toasts: string[]
  statuses: string[]
  invalidations: number
  spawns: { argv: string[]; cwd: string; env?: Readonly<Record<string, string>> }[]
  hookEnv: Record<string, string> | Error
  runs: { argv: string[]; cwd: string }[]
  /** What the next `$.process.run` answers. */
  runResult: { code: number; stdout: string; stderr: string }
  /** The rows the spawned bridge streams, in order. */
  chunks: string[]
  /** How the spawned bridge ends. */
  ended: { code: number | null; signal: string | null }
  put: (path: string) => void
  drop: (path: string) => void
}

export const CWD = '/work'

export function worldOf(
  on: On,
  files: readonly string[] = [],
  chunks: readonly string[] = [],
  texts: Record<string, string> = {},
): World {
  const world: World = {
    files: new Set(files),
    texts: new Map(Object.entries(texts)),
    commands: [],
    opened: [],
    closed: [],
    logs: [],
    toasts: [],
    statuses: [],
    invalidations: 0,
    spawns: [],
    hookEnv: {},
    runs: [],
    runResult: { code: 0, stdout: '', stderr: '' },
    chunks: [...chunks],
    ended: { code: 0, signal: null },
    put: path => world.files.add(path),
    drop: path => world.files.delete(path),
  }

  on('process.spawn', async function* ($, e) {
    world.spawns.push({ argv: e.argv.map(String), cwd: String(e.cwd ?? ''), env: e.env })

    for (const chunk of world.chunks) {
      yield { stream: 'stdout', text: chunk }
    }

    return { value: { ended: world.ended } }
  })

  on('process.hookEnv', () => {
    if (world.hookEnv instanceof Error) {
      throw world.hookEnv
    }

    return { value: world.hookEnv }
  })

  on('session.start', ($, e) => ({ cwd: e.cwd }))

  on('fs.exists', ($, e) => ({ value: world.files.has(e.path) }))

  on('fs.read', ($, e) => ({ value: world.texts.get(e.path) ?? '' }))

  on('command.register', ($, e) => {
    world.commands.push(e.name)

    return { value: { name: e.name } }
  })

  on('ui.open', ($, e) => {
    world.opened.push({ id: e.id, ...(typeof e.title === 'string' && { title: e.title }) })

    return { value: { id: e.id, isPlaced: true } }
  })

  on('ui.close', ($, e, next) => {
    world.closed.push(e.id)

    return next(e)
  })

  on('ui.invalidate', () => {
    world.invalidations += 1

    return { value: null }
  })

  on('ui.toast', ($, e) => {
    world.toasts.push(e.text)

    return { value: null }
  })

  on('ui.log', ($, e) => {
    world.logs.push(e.text)

    return { value: null }
  })

  on('ui.status', ($, e) => {
    world.statuses.push(String(e.text ?? ''))

    return { value: null }
  })

  on('process.run', async ($, e) => {
    world.runs.push({ argv: e.argv.map(String), cwd: String(e.cwd ?? '') })

    return { value: world.runResult }
  })

  return world
}

/** Every element of `type` in a drawn tree. */
export function elementsOf(node: RenderNode | RenderElement | null | undefined, type: string): RenderElement[] {
  if (node === null || node === undefined || typeof node === 'string') {
    return []
  }

  const children = (node as { children?: readonly RenderNode[] }).children ?? []

  return [...(node.type === type ? [node] : []), ...children.flatMap(child => elementsOf(child, type))]
}

/** The text a drawn tree holds, in order. */
export function stringsOf(node: RenderNode | RenderElement | null | undefined): string[] {
  if (node === null || node === undefined) {
    return []
  }

  if (typeof node === 'string') {
    return [node]
  }

  const props = (node as { props?: Record<string, unknown> }).props
  const label = node.type === 'Button' && typeof props?.label === 'string' ? [props.label] : []
  const children = label.length > 0 ? [] : ((node as { children?: readonly RenderNode[] }).children ?? [])

  return [...label, ...children.flatMap(child => stringsOf(child))]
}

/** A drawn tree as one string. */
export const textOf = (node: RenderNode | RenderElement | null | undefined): string => stringsOf(node).join('')

/** The rows a drawn tree takes, one per Text or Button and one per Box row. */
export function rowsOf(node: RenderNode | RenderElement | null | undefined): number {
  if (node === null || node === undefined || typeof node === 'string') {
    return 0
  }

  const holder = node as { type?: string; props?: Record<string, unknown>; children?: readonly RenderNode[] }

  if (holder.type === 'Text' || holder.type === 'Button') {
    return 1
  }

  const kids = (holder.children ?? []).map(child => rowsOf(child))
  const isRow = holder.type === 'Box' && holder.props?.flexDirection !== 'column'

  return isRow ? Math.max(0, ...kids) : kids.reduce((total, count) => total + count, 0)
}
