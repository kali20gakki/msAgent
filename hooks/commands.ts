/**
 * What a typed command line means, before anything is started.
 *
 * Parsed here rather than in the hook so the answers can be tested as strings:
 * a flag typed wrong should be refused with a sentence, not start a run.
 */

export type TestArgs = {
  model: string
  config: string
  maxTurns: string
  dataset: string
  goal: string
  extra: string[]
  isDryRun: boolean
}

export type WatchArgs = { runDir: string }

export type Options = {
  repoRoot: string
  python: string
  model: string
  config: string
  maxTurns: string
  dataset: string
}

export type Parsed<T> = { ok: true; value: T } | { ok: false; message: string }

const VALUE_FLAGS = new Set(['--model', '--config', '--max-turns', '--dataset', '--goal'])

/**
 * `/msagent-tuner --model M [--config C] [--dataset D] [--max-turns N] [--goal PCT] [--dry-run] [-- extra...]`
 *
 * `--goal` is the run's declared throughput target, handed to the run as its
 * own `--goal` (percentage). Left out, the run keeps the CLI's default and the
 * pane shows whatever goal that produced -- the plugin declares none of its own.
 */
export function parseTestArgs(args: string, options: Options): Parsed<TestArgs> {
  const words = split(args)
  const out: TestArgs = {
    model: options.model,
    config: options.config,
    maxTurns: options.maxTurns,
    dataset: options.dataset,
    goal: '',
    extra: [],
    isDryRun: false,
  }
  let rest: string[] | null = null

  for (let at = 0; at < words.length; at += 1) {
    const word = words[at] ?? ''

    if (rest !== null) {
      rest.push(word)

      continue
    }

    if (word === '--') {
      rest = []

      continue
    }

    if (word === '--dry-run') {
      out.isDryRun = true

      continue
    }

    if (!word.startsWith('--')) {
      return { ok: false, message: `unexpected word "${word}": /msagent-tuner takes flags only, and -- for the rest` }
    }

    if (!VALUE_FLAGS.has(word)) {
      return { ok: false, message: `unknown flag "${word}": /msagent-tuner takes --model, --config, --dataset, --max-turns, --goal, --dry-run` }
    }

    const value = words[at + 1]

    if (value === undefined || value.startsWith('--')) {
      return { ok: false, message: `${word} needs a value` }
    }

    at += 1

    if (word === '--goal') {
      // The run reads it as `--goal` (a float): refuse a word it would refuse,
      // with a sentence, instead of a run that dies in argparse.
      const pct = Number(value)

      if (!Number.isFinite(pct) || pct <= 0) {
        return { ok: false, message: `--goal takes a positive percentage, got "${value}"` }
      }

      out.goal = value
    } else if (word === '--model') {
      out.model = value
    } else if (word === '--config') {
      out.config = value
    } else if (word === '--dataset') {
      out.dataset = value
    } else {
      out.maxTurns = value
    }
  }

  out.extra = rest ?? []

  return out.model.trim() === '' ? { ok: false, message: 'a run needs a model name: --model <name>' } : { ok: true, value: out }
}

/** `/msagent-watch2 <run-dir>` */
export function parseWatchArgs(args: string): Parsed<WatchArgs> {
  const words = split(args)
  const runDir = words[0] ?? ''

  if (runDir === '') {
    return { ok: false, message: 'name the run to watch: /msagent-watch2 artifacts/plugin-runs/tuner-my-model-ab12' }
  }

  if (words.length > 1) {
    return { ok: false, message: 'one run directory, and nothing else' }
  }

  return { ok: true, value: { runDir } }
}

/** Words with the shell's quoting rules for a path, which is all a command line needs here. */
export function split(args: string): string[] {
  const out: string[] = []
  let current = ''
  let quote: '"' | "'" | null = null
  let isOpen = false

  for (const char of String(args ?? '')) {
    if (quote !== null) {
      if (char === quote) {
        quote = null
      } else {
        current += char
      }

      continue
    }

    if (char === '"' || char === "'") {
      quote = char
      isOpen = true

      continue
    }

    if (/\s/.test(char)) {
      if (isOpen) {
        out.push(current)
        current = ''
        isOpen = false
      }

      continue
    }

    current += char
    isOpen = true
  }

  if (isOpen) {
    out.push(current)
  }

  return out
}

/** The run directory's own name: `tuner-<model>-<stamp>`, the way the CLI names one. */
export function runDirName(stamp: string, model: string): string {
  return `tuner-${model.replace(/[^\w.-]+/g, '-')}-${stamp}`
}
