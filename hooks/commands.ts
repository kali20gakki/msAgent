/**
 * What a typed command line means, before anything is started.
 *
 * Parsed here rather than in the hook so the answers can be tested as strings:
 * a flag typed wrong should be refused with a sentence, not start a run.
 */

export type TestArgs = {
  /** The model the run is started with; empty means "the config already says". */
  model: string
  /** The e2e config: the settings' own unless the line names another. */
  config: string
  /** A run directory named on the line; empty means "make one under runs/". */
  runDir: string
  /** Every other word, in the order typed: `tuner run`'s own flags, untouched. */
  args: string[]
}

export type WatchArgs = { runDir: string }

/** What a resume needs of its line: the run, and the flags to hand it. */
export type ResumeArgs = {
  /** The run directory to continue; `tuner resume`'s one positional argument. */
  runDir: string
  /** Every other word, in the order typed: `tuner resume`'s own flags, untouched. */
  args: string[]
}

export type Options = {
  config: string
}

export type Parsed<T> = { ok: true; value: T } | { ok: false; message: string }

/**
 * The three the plugin reads for itself: it needs the model to name the run, the
 * config to say where the run reads its world from, and the directory to know
 * what to watch. Every other flag is the run's own and is passed on as typed.
 */
const LIFTED = new Set(['--model', '--config', '--run-dir'])

/**
 * `/msagent-tuner [the flags `tuner run` takes]`
 *
 * The line is the run's, not the plugin's: whatever a person types reaches
 * `python src/run.py tuner run` verbatim and in order, so `--goal`,
 * `--max-rounds`, `--dataset`, `--skip-domains`, `--dry-run` and the rest all
 * work the way the CLI documents them, with no second list to keep in step.
 *
 * Three words are lifted out instead of being passed on, because the plugin
 * needs them for itself: `--model` (a name for the run), `--config` (what the
 * run reads its world from; the settings' value when the line names none) and
 * `--run-dir` (what the pane watches). A `--` is accepted and dropped, so the
 * old habit still works, but nothing has to be behind it any more.
 *
 * With an empty line the run still starts: the config says which model is
 * served, and the plugin adds the flags a run cannot start without.
 */
export function parseTestArgs(args: string, options: Options): Parsed<TestArgs> {
  const words = split(args)
  const out: TestArgs = { model: '', config: options.config, runDir: '', args: [] }

  for (let at = 0; at < words.length; at += 1) {
    const word = words[at] ?? ''

    if (word === '--') {
      continue
    }

    const eq = word.indexOf('=')
    // `--flag=value`, the other spelling argparse accepts, names the same flag.
    const name = word.startsWith('--') && eq > 2 ? word.slice(0, eq) : word

    if (!LIFTED.has(name)) {
      out.args.push(word)

      continue
    }

    const isJoined = name !== word
    const value = isJoined ? word.slice(eq + 1) : words[at + 1] ?? ''

    if (value === '' || (!isJoined && value.startsWith('-'))) {
      return { ok: false, message: `${name} needs a value` }
    }

    if (!isJoined) {
      at += 1
    }

    if (name === '--model') {
      out.model = value
    } else if (name === '--config') {
      out.config = value
    } else {
      out.runDir = value
    }
  }

  return { ok: true, value: out }
}

/** `/msagent-watch <run-dir>` */
export function parseWatchArgs(args: string): Parsed<WatchArgs> {
  const words = split(args)
  const runDir = words[0] ?? ''

  if (runDir === '') {
    return { ok: false, message: 'name the run to watch: /msagent-watch runs/Qwen3-30B-A3B-11270304' }
  }

  if (words.length > 1) {
    return { ok: false, message: 'one run directory, and nothing else' }
  }

  return { ok: true, value: { runDir } }
}

/**
 * `/msagent-resume <run-dir> [any `tuner resume` flag]`
 *
 * The line is `tuner resume`'s own, like the line of `/msagent-tuner` is
 * `tuner run`'s: `--unblock`, `--accept-artifact`, `--max-ticks` and the rest
 * reach the CLI as typed. One word is lifted -- the run directory -- because
 * the plugin needs it to know what the pane follows, and `tuner resume` takes
 * it as its one positional argument, so a bare first word and `--run-dir <dir>`
 * name the same thing.
 */
export function parseResumeArgs(args: string): Parsed<ResumeArgs> {
  const words = split(args)
  const out: ResumeArgs = { runDir: '', args: [] }

  for (let at = 0; at < words.length; at += 1) {
    const word = words[at] ?? ''

    if (word === '--') {
      continue
    }

    const eq = word.indexOf('=')
    const name = word.startsWith('--') && eq > 2 ? word.slice(0, eq) : word

    if (name === '--run-dir') {
      const isJoined = name !== word
      const value = isJoined ? word.slice(eq + 1) : words[at + 1] ?? ''

      if (value === '' || (!isJoined && value.startsWith('-'))) {
        return { ok: false, message: '--run-dir needs a value' }
      }

      if (!isJoined) {
        at += 1
      }

      out.runDir = value

      continue
    }

    // The first bare word is the run directory; anything after it is the
    // resume's own flag and is passed on.
    if (!word.startsWith('-') && out.runDir === '') {
      out.runDir = word

      continue
    }

    out.args.push(word)
  }

  if (out.runDir === '') {
    return {
      ok: false,
      message: 'name the run to resume: /msagent-resume runs/Qwen3-0.6B-11271055 (add --unblock for a blocked run)',
    }
  }

  return { ok: true, value: out }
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

/** The run directory's own name: `<model>-<stamp>`, under the checkout's `runs/`. */
export function runDirName(stamp: string, model: string): string {
  return `${model.replace(/[^\w.-]+/g, '-')}-${stamp}`
}
