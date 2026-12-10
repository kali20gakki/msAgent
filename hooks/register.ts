import type { EngineInterface, On, PluginOptions, RenderChildren, Timer } from 'claude-code'

import { LineReader, chunkText, endedOf, exitOf } from './bridge'
import { parseResumeArgs, parseTestArgs, parseWatchArgs, runDirName, type ResumeArgs, type TestArgs } from './commands'
import { modelOfConfig } from './config'
import { applyRow, collapseAllAgents, expandAllAgents, foldAgent, initialState, isExpanded, resetRun, summaryOf, toggleCall, toggleExpanded, toggleStep, toggleThink } from './model'
import { absoluteOf, baseNameOf, pluginRootOf } from './paths'
import { clipPiece, stampOf } from './text'
import { autoSkin, type Skin } from './palette'
import { barView, paneView, type Kit, type PaneActions } from './view'

export const PANE_ID = 'msagent-tuner'

/**
 * The pane a broken drawing leaves behind, drawn with the kit it was given.
 *
 * A render hook that throws is skipped, and the pane it owns stays blank for
 * as long as the error keeps coming: the run carries on behind a window that
 * shows none of it. Whatever the drawing failed on, this one row is the pane
 * saying so -- and the engine redraws the site, so a frame that draws whole
 * takes this row's place.
 *
 * The message is an exception's own words, not a promise about them: a
 * control character in a text child is the very refusal a drawing can die
 * of, so it is stripped before the one tree this returns can hold it.
 */
export function paneFailed(kit: Kit, skin: Skin, error: unknown): RenderChildren {
  const said = String((error as { message?: unknown } | null | undefined)?.message ?? error).replace(
    /[\x00-\x08\x0b-\x1f\x7f]/g,
    '',
  )

  console.error(`msagent-tuner: pane view failed: ${said}`)

  return kit.Text({
    color: skin.bad,
    wrap: 'truncate-end',
    children: `pane failed to draw: ${clipPiece(said, 200)}`,
  })
}

/** How often a burst of rows becomes one redraw: 40 tool calls in a second are one frame. */
const REDRAW_MS = 160
/** How long a first press of stop waits for a second one. */
const STOP_ARM_MS = 6000
/** How long a finished agent's activity stays open before it folds itself up. */
const FOLD_MS = 3000
/** Where a started run's directory goes, under the checkout. */
const RUNS_DIR = 'runs'

/**
 * Where the run's own report lands, inside the run directory. A plugin
 * command's output row stays in the model's requests, so naming it in the
 * command's text is what teaches the next turn where to go: the person starts
 * the run, the pane follows it, and the report is what the model reads to
 * answer with.
 */
const REPORT_REL = 'final_report.md'

type BridgeEnv = Partial<Record<'TRACEPARENT' | 'MSAGENT_DEBUG_RUN_REGISTRY', string>>

type Host = {
  exists: (path: string) => Promise<boolean>
  read: (path: string) => Promise<string | null>
  spawn: (argv: string[], cwd: string, env?: BridgeEnv) => AsyncIterable<unknown>
  run: (argv: string[], cwd: string) => Promise<{ code: number | null; stdout: string; stderr: string }>
  openPane: (pane: { id: string; title?: string }) => Promise<unknown>
  invalidate: () => void
  toast: (text: string, timeoutMs?: number) => void
  log: (text: string) => void
  status: (text: string) => void
  registerCommand: (spec: {
    name: string
    description: string
    argumentHint?: string
    immediate?: boolean
  }) => Promise<unknown>
  now: () => number | Promise<number>
  after: (ms: number, fn: () => void) => Timer
}

/**
 * Binds a Host from `$`. Every member is spelled `$.noun.method(...)` here so the
 * engine can read what this module calls off its own source: a noun reached
 * through a variable would not be declared.
 */
function hostOf($: EngineInterface): Host {
  return {
    exists: path => $.fs.exists(path),
    read: async path => {
      try {
        return await $.fs.read(path)
      } catch {
        // A config that cannot be read is no model name: the caller says so.
        return null
      }
    },
    spawn: (argv, cwd, env) => spawnOf($, argv, cwd, env),
    run: async (argv, cwd) => exitOf(await runOf($, argv, cwd)),
    openPane: pane => $.ui.open(pane),
    invalidate: () => $.ui.invalidate('ui.render'),
    toast: (text, timeoutMs) => {
      if (timeoutMs === undefined) {
        $.ui.toast(text)

        return
      }

      $.ui.toast(text, { timeoutMs })
    },
    log: text => $.ui.log(text),
    status: text => $.ui.status(text),
    registerCommand: spec => $.command.register(spec),
    now: () => $.clock.now(),
    after: (ms, fn) => $.clock.after(ms, fn),
  }
}

/**
 * A streamed process, spelled through `$.process.spawn` at the call site.
 *
 * `process.spawn` and `process.run` are newer than the declarations a checkout
 * ships, so the result is cast where it is read rather than reached through a
 * variable: the engine reads what this module calls off its own source, and a
 * noun behind an alias is a noun it cannot see declared.
 */
function spawnOf($: EngineInterface, argv: string[], cwd: string, env?: BridgeEnv): AsyncIterable<unknown> {
  const stream: unknown = $.process.spawn({ argv, cwd, ...(env && { env }) })

  return stream as AsyncIterable<unknown>
}

/** Pass the trace carrier and optional archive registration directory to the bridge. */
async function commandBridgeEnv($: EngineInterface): Promise<BridgeEnv | undefined> {
  const env: BridgeEnv = {}
  try {
    const { TRACEPARENT } = await $.process.hookEnv()
    if (TRACEPARENT) {
      env.TRACEPARENT = TRACEPARENT
    }
  } catch {
    // Older engines can start the bridge without trace propagation.
  }
  try {
    const registry = await $.env.get('MSAGENT_DEBUG_RUN_REGISTRY')
    if (registry) {
      env.MSAGENT_DEBUG_RUN_REGISTRY = registry
    }
  } catch {
    // The bridge still receives the environment inherited from Claude Code.
  }
  return Object.keys(env).length > 0 ? env : undefined
}

function runOf($: EngineInterface, argv: string[], cwd: string): Promise<unknown> {
  return $.process.run(argv, { cwd }) as unknown as Promise<unknown>
}

type Options = { python: string; config: string }

/** The settings as strings, whatever was saved: an empty box means "the default". */
function optionsOf(raw: PluginOptions): Options {
  const text = (key: string, fallback: string): string => {
    const value = raw[key]

    return typeof value === 'string' && value.trim() !== '' ? value.trim() : fallback
  }

  return {
    python: text('python', ''),
    config: text('config', 'e2e_config.yaml'),
  }
}

const wholeOf = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value) ? Math.max(0, Math.floor(value)) : 0

/**
 * Registers the Tuner pane: the three commands, the bridge stream, the agent
 * tree and its activity, and the button that stops the run.
 *
 * The pane draws what the bridge says and nothing else. It never reads the run
 * directory itself, never calls a model, and never starts a run without a person
 * typing the command that does it.
 */
export function register(on: On, raw: PluginOptions) {
  const options = optionsOf(raw)
  const skin = autoSkin
  const state = initialState()
  const pluginRoot = pluginRootOf(import.meta.url)

  let host: Host | null = null
  let cwd = ''
  let isPaneOpen = false
  let isStopArmed = false
  /** Where the pane's own window sits in its body, 0 at the top. */
  let paneOffset = 0
  /** Whether the window keeps to the body's end as the body grows. */
  let paneFollowsEnd = true
  /** What the last drawing seated: the offset it showed, and the body's last offset. */
  let paneSeated = { offset: 0, max: 0 }
  /** Whether the rail may hand its column to a surface module; false once one failed there. */
  let railClient = true
  let reader = new LineReader()
  let stream: AsyncIterator<unknown> | null = null
  let redraw: Timer | null = null
  let disarm: Timer | null = null
  /** The clock running tasks are timed by, refreshed with every burst the bridge sends. */
  let lastNowMs = 0
  /** The fold each finished agent is waiting on, by invocation id. */
  const folds = new Map<string, Timer>()

  // ------------------------------------------------------------- the stream

  /** One redraw per burst: the rows keep arriving while the timer runs. */
  function schedule(where: Host): void {
    if (redraw !== null) {
      return
    }

    redraw = where.after(REDRAW_MS, () => {
      redraw = null

      if (isPaneOpen) {
        where.invalidate()
      }
    })
  }

  /** The host's clock is asked once per burst: its `now` resolves, it does not read. */
  async function absorb(where: Host, rows: ReturnType<LineReader['push']>): Promise<void> {
    if (rows.length === 0) {
      return
    }

    const nowMs = await where.now()

    lastNowMs = nowMs

    for (const row of rows) {
      applyRow(state, row, nowMs)

      const kind = String((row as { kind?: unknown }).kind ?? '')

      if (kind === 'agent_completed' || kind === 'agent_failed') {
        scheduleFold(where, String((row as { invocationId?: unknown }).invocationId ?? ''))
      }
    }

    schedule(where)
  }

  /**
   * A finished agent folds itself up a moment later.
   *
   * The point of the row is the work it was doing; once that is done, the row
   * says what it did in one line and the space belongs to whatever is running
   * now. A person who opens the row again in the meantime keeps it open: the fold
   * is a default, not a rule.
   */
  function scheduleFold(where: Host, invocationId: string): void {
    if (invocationId === '') {
      return
    }

    const timer = where.after(FOLD_MS, () => {
      folds.delete(invocationId)

      if (!isExpanded(state, invocationId)) {
        return
      }

      foldAgent(state, invocationId)

      if (isPaneOpen) {
        where.invalidate()
      }
    })

    folds.get(invocationId)?.cancel()
    folds.set(invocationId, timer)
  }

  /**
   * Ends a watch whose pane is being pointed at another run.
   *
   * The folds a finished agent was waiting on belong to the run that finished;
   * a timer left running would fold a row of the next watch that happens to
   * share an invocation id's first bytes, or fold nothing and stay counted.
   */
  function detach(): void {
    const held = stream

    stream = null

    for (const timer of folds.values()) {
      timer.cancel()
    }

    folds.clear()

    if (held !== null && typeof held.return === 'function') {
      void held.return(undefined).catch(() => undefined)
    }
  }

  /**
   * Consumes the bridge's stdout to its end.
   *
   * The stream is read whether or not the pane is on screen: a reader that stops
   * would leave the child blocked on a full pipe, and the run would look hung
   * while it was fine.
   */
  function pump(where: Host, argv: string[], env?: BridgeEnv): void {
    detach()
    disarmStop(null)

    reader = new LineReader()
    state.isLive = true

    const iterator = where.spawn(argv, pluginRoot, env)[Symbol.asyncIterator]()

    stream = iterator

    void (async () => {
      for (;;) {
        const step = await iterator.next()

        if (step.done === true) {
          const ended = endedOf(step.value)

          await absorb(where, reader.flush())
          state.isLive = false

          if (ended.code !== null && ended.code !== 0) {
            state.errors = [...state.errors, `the bridge exited with code ${ended.code}`]
            where.log(`msagent-tuner: the bridge exited with code ${ended.code}`)
          }

          schedule(where)

          return
        }

        await absorb(where, reader.push(chunkText(step.value)))
      }
    })().catch((error: unknown) => {
      const message = error instanceof Error ? error.message : String(error)

      state.errors = [...state.errors, `the bridge stream failed: ${message}`]
      state.isLive = false
      schedule(where)
      where.log(`msagent-tuner: the bridge stream failed: ${message}`)
    })
  }

  // ---------------------------------------------------------------- reading

  /**
   * The checkout that runs the tuner: the setting, then the session's own tree,
   * then the repository inside the plugin itself.
   *
   * The plugin ships the msagent repository it was built from, so a checkout
   * the person is working in always wins -- development keeps reading the
   * tree it stands in -- but with no checkout on the machine at all, the
   * plugin still runs off the repository it ships with.
   */
  /**
   * The checkout that runs the tuner: the session's own tree, then the plugin.
   *
   * The plugin root is the engine itself (`src/run.py` sits beside `hooks/`), so
   * a session started anywhere inside a checkout reads that checkout -- a tree
   * the person is developing in always wins -- and one started anywhere else
   * still runs off the engine the plugin ships.
   */
  async function repoOf(where: Host): Promise<string | null> {
    for (const candidate of parentsOf(cwd)) {
      if (await where.exists(`${candidate}/src/run.py`)) {
        return candidate
      }
    }

    return (await where.exists(`${pluginRoot}/src/run.py`)) ? pluginRoot : null
  }

  /**
   * The model the run's config serves, read the way the run will read it.
   *
   * The config is resolved against the checkout, which is the working directory
   * the run is started in -- the same base the CLI resolves a relative
   * `--config` against. A config that is not there, or names no model, answers
   * nothing: the caller says which two ways out a person has.
   */
  async function modelOfConfigOf(where: Host, repo: string, config: string): Promise<string> {
    const text = await where.read(absoluteOf(repo, config))

    return text === null ? '' : modelOfConfig(text)
  }

  /** The interpreter that has msagent installed: the setting, the checkout's venv, then `python3`. */
  async function pythonOf(where: Host, repo: string): Promise<string> {
    if (options.python !== '') {
      return absoluteOf(cwd, options.python)
    }

    for (const candidate of [`${repo}/.venv/bin/python`, `${repo}/.venv/Scripts/python.exe`]) {
      if (await where.exists(candidate)) {
        return candidate
      }
    }

    return 'python3'
  }

  /**
   * The bridge's own command line.
   *
   * `--python` carries the interpreter this pane already resolved: the bridge
   * starts the run with it, and the run spawns the role agents with its own
   * `sys.executable`. Without it the bridge falls back to a `python3` looked up
   * on the PATH, which is the container's system python whenever the venv was
   * not activated in the shell that opened the session -- a run started that
   * way dies in the kernel agent on an import its venv would have satisfied.
   */
  function bridgeArgv(python: string, repo: string, args: string[]): string[] {
    return [python, '-m', 'bridge', '--repo', repo, '--cwd', repo, '--python', python, ...args]
  }

  async function openPane(where: Host): Promise<void> {
    isPaneOpen = true
    // The pane scrolls its own body, so seating it at the end is the pane's own
    // act: the window follows the body's last row from the first draw on,
    // until a person moves it away.
    paneOffset = 0
    paneFollowsEnd = true

    const result = (await where.openPane({ id: PANE_ID, title: 'msAgent Tuner' })) as
      | { isPlaced?: boolean; reason?: string }
      | undefined

    if (result !== undefined && result.isPlaced === false) {
      where.toast(`the tuner pane could not be shown: ${result.reason ?? 'no room'}`, 8000)
    }
  }

  // --------------------------------------------------------------- commands

  async function startTest(where: Host, args: TestArgs, env?: BridgeEnv): Promise<string> {
    const repo = await repoOf(where)

    if (repo === null) {
      return `no msagent checkout: no src/run.py from ${cwd} up, and none inside the plugin`
    }

    const python = await pythonOf(where, repo)
    // `tuner run --model` is only a name for the run: with no flag typed and no
    // model in the settings, the config this run is about to read already says
    // which model it serves, so the command needs no argument at all.
    const model = args.model !== '' ? args.model : await modelOfConfigOf(where, repo, args.config)

    if (model === '') {
      return `no model to run: ${absoluteOf(repo, args.config)} names none (served_model_name, or model_path to take the name from). Name one with --model M, or set served_model_name in that config`
    }

    const name = runDirName(stampOf(await where.now()), model)
    // A directory typed on the line wins: the pane then watches exactly what was
    // asked for. Otherwise the stamp is to the minute, so two runs started
    // within one minute would be pointed at one directory -- and a new run needs
    // an empty one, so the second takes a number after it.
    let runDir = args.runDir !== '' ? absoluteOf(repo, args.runDir) : ''

    if (runDir === '') {
      const base = `${repo}/${RUNS_DIR}/${name}`

      runDir = base

      for (let nth = 2; await where.exists(runDir); nth += 1) {
        runDir = `${base}-${nth}`
      }
    }

    // A new run starts with an empty pane: the agents of the run before it are
    // not this run's history, and a tree that keeps them draws two runs as one.
    resetRun(state)
    state.runDir = runDir
    state.runId = baseNameOf(runDir)

    const argv = bridgeArgv(python, repo, ['--run-dir', runDir, '--start', '--model', model, '--config', args.config])

    // Everything else is the run's own command line, word for word. `--arg=` and
    // not `--arg --x`: the bridge's parser would read a value that starts with
    // `--` as its own flag.
    for (const word of args.args) {
      argv.push(`--arg=${word}`)
    }

    await openPane(where)
    pump(where, argv, env)

    // The command's output row stays in the model's requests, so this text is
    // what teaches the next turn where the answer will be. It says where to
    // read the result when the person asks -- and nothing about watching the
    // run go by: the pane is the live view, and a model that arms a monitor on
    // it on its own is spending a turn the person never asked for.
    return `starting ${model} in ${runDir} — the pane follows it live; when asked about the result, read ${runDir}/${REPORT_REL} with the Read tool once the run has finished`
  }

  async function watchRun(where: Host, runDirArg: string): Promise<string> {
    const repo = await repoOf(where)
    const runDir = absoluteOf(cwd, runDirArg)

    if (!(await where.exists(runDir))) {
      return `${runDir} is not there: name the run directory, or use /msagent-tuner to start one`
    }

    // Pointing the pane at another run is a new watch: whatever the last one
    // drew stays with it, or this run opens onto a tree that is not its own.
    resetRun(state)
    state.runDir = runDir
    state.runId = baseNameOf(runDir)

    await openPane(where)
    pump(where, bridgeArgv(await pythonOf(where, repo ?? cwd), repo ?? cwd, ['--run-dir', runDir]))

    return `watching ${runDir}`
  }

  /**
   * Continue a run that is already on disk, and follow it from here.
   *
   * The line is `tuner resume`'s own: `--unblock` for a run the breaker stopped,
   * `--accept-artifact` for a gate that reported a changed artifact, and nothing
   * of the plugin's. The pane joins the run where it stands -- the history it
   * already told is `/msagent-watch`'s to replay -- and follows it from there.
   */
  async function resumeRun(where: Host, args: ResumeArgs, env?: BridgeEnv): Promise<string> {
    const repo = await repoOf(where)

    if (repo === null) {
      return `no msagent checkout: no src/run.py from ${cwd} up, and none inside the plugin`
    }

    const runDir = absoluteOf(cwd, args.runDir)

    if (!(await where.exists(runDir))) {
      return `${runDir} is not there: name the run directory, or use /msagent-tuner to start one`
    }

    // A resumed run is not the run that stopped: whatever the pane drew for the
    // last one goes, or this run opens onto a tree that is not its own.
    resetRun(state)
    state.runDir = runDir
    state.runId = baseNameOf(runDir)

    const argv = bridgeArgv(await pythonOf(where, repo), repo, ['--run-dir', runDir, '--resume'])

    for (const word of args.args) {
      argv.push(`--arg=${word}`)
    }

    await openPane(where)
    pump(where, argv, env)

    return `resuming ${state.runId} in ${runDir} — the pane follows it from here; when asked about the result, read ${runDir}/${REPORT_REL} with the Read tool once it has finished`
  }

  /**
   * Stop the run, through the same CLI a person would type.
   *
   * The pane keeps no private handle on the run and adds no step of its own:
   * `tuner stop` is the whole stop -- it SIGTERMs the run, which lands its
   * account, sweeps the agent processes it spawned and releases the serve it
   * started (and, when that holder is already gone, does the sweep and the
   * orphan service itself). The pane only shows what that command and the run's
   * own events say.
   *
   * `tuner pause` exists in the engine (a request the orchestrator honours at
   * its next tick boundary) and is not offered here yet: the button is off the
   * footer until its path through the pane has been watched end to end.
   */
  async function stopRun(where: Host): Promise<void> {
    if (state.runDir === '') {
      where.toast('no run to control yet')

      return
    }

    const repo = await repoOf(where)

    if (repo === null) {
      where.toast('no msagent checkout: no src/run.py from here up, and none inside the plugin', 8000)

      return
    }

    const argv = [await pythonOf(where, repo), `${repo}/src/run.py`, 'tuner', 'stop', state.runDir, '--json']
    const result = await where.run(argv, repo)
    const tail = (result.stderr || result.stdout).trim().split('\n').filter(line => line.trim() !== '').pop() ?? ''

    if (result.code === 0) {
      where.toast(`stop sent to ${state.runId}`)
      where.log(`msagent-tuner: stop ${state.runDir}`)

      return
    }

    where.toast(`stop failed: ${tail === '' ? `exit code ${result.code ?? '?'}` : tail}`, 10_000)
    where.log(`msagent-tuner: stop failed (${result.code ?? '?'}): ${tail}`)
  }

  function disarmStop(where: Host | null): void {
    isStopArmed = false

    if (disarm !== null) {
      disarm.cancel()
      disarm = null
    }

    if (where !== null) {
      where.invalidate()
    }
  }

  /**
   * Moves the pane's own window over its own body.
   *
   * The pane hands the engine exactly the rows the engine asked for, so the
   * engine has no tree of its own to scroll beneath this hook -- the window
   * over the body is the pane's to move and nobody else's. A move that lands
   * on the body's last offset seats the window at the end again: it keeps up
   * with a body that grows until a person moves it away.
   */
  function paneScrollBy(where: Host, by: number): void {
    paneScrollTo(where, paneSeated.offset + by)
  }

  /**
   * Seats the window at an offset, absolute: the rail's module posts the seat
   * its pointer dragged the thumb to, the wheel asks for the row next door.
   *
   * A move that lands on the body's last offset seats the window at the end
   * again: it keeps up with a body that grows until a person moves it away.
   */
  function paneScrollTo(where: Host, to: number): void {
    const target = Math.max(0, Math.min(Math.trunc(to), paneSeated.max))

    if (target === paneSeated.offset) {
      return
    }

    paneOffset = target
    paneFollowsEnd = target >= paneSeated.max

    if (isPaneOpen) {
      where.invalidate()
    }
  }

  function actionsOf(where: Host): PaneActions {
    return {
      toggle: invocationId => {
        // A person opening a row that is about to fold keeps it open.
        folds.get(invocationId)?.cancel()
        folds.delete(invocationId)

        toggleExpanded(state, invocationId)
        where.invalidate()
      },
      toggleCall: toolUseId => {
        toggleCall(state, toolUseId)
        where.invalidate()
      },
      toggleThink: thinkId => {
        toggleThink(state, thinkId)
        where.invalidate()
      },
      toggleStep: key => {
        toggleStep(state, key)
        where.invalidate()
      },
      collapseAgents: () => {
        for (const timer of folds.values()) {
          timer.cancel()
        }
        folds.clear()
        collapseAllAgents(state)
        where.invalidate()
      },
      expandAgents: () => {
        for (const timer of folds.values()) {
          timer.cancel()
        }
        folds.clear()
        expandAllAgents(state)
        where.invalidate()
      },
      noteScroll: (offset, max) => {
        paneSeated = { offset, max }
        paneOffset = offset
      },
      scrollBy: by => {
        paneScrollBy(where, by)
      },
      stop: () => {
        if (!isStopArmed) {
          isStopArmed = true
          where.toast(`press stop again within ${STOP_ARM_MS / 1000}s to terminate ${state.runId}`, 6000)
          disarm = where.after(STOP_ARM_MS, () => {
            disarm = null
            isStopArmed = false

            if (isPaneOpen) {
              where.invalidate()
            }
          })

          return
        }

        disarmStop(where)
        void stopRun(where)
      },
    }
  }

  // ------------------------------------------------------------------ hooks

  on('session.start', async ($, e, next) => {
    host = hostOf($)
    cwd = e.cwd

    if (redraw !== null) {
      redraw.cancel()
      redraw = null
    }

    await Promise.all([
      host
        .registerCommand({
          name: 'msagent-tuner',
          description: 'Start an msAgent Tuner run and watch its agents in the pane (takes any flag `tuner run` takes; with none it reads its model and e2e config from the plugin settings and that config)',
          argumentHint: '[any tuner run flag: --goal PCT --max-rounds N --skip-domains a,b --dry-run …]',
          immediate: true,
        })
        .catch(() => undefined),
      host
        .registerCommand({
          name: 'msagent-watch',
          description: 'Watch a Tuner run that is already going, in the pane',
          argumentHint: '<run-dir>',
          immediate: true,
        })
        .catch(() => undefined),
      host
        .registerCommand({
          name: 'msagent-resume',
          description: 'Continue a Tuner run that stopped or was handed off, in the pane (takes any flag `tuner resume` takes: --unblock for a blocked run, --accept-artifact REL …)',
          argumentHint: '<run-dir> [--unblock] [--accept-artifact REL …]',
          immediate: true,
        })
        .catch(() => undefined),
    ])

    return next(e)
  })

  on('command.run', { command: 'msagent-tuner' }, async ($, e) => {
    const where = host ?? hostOf($)
    const parsed = parseTestArgs(e.args, options)

    if (!parsed.ok) {
      return { text: parsed.message }
    }

    return { text: await startTest(where, parsed.value, await commandBridgeEnv($)) }
  })

  on('command.run', { command: 'msagent-watch' }, async ($, e) => {
    const where = host ?? hostOf($)
    const parsed = parseWatchArgs(e.args)

    if (!parsed.ok) {
      return { text: parsed.message }
    }

    return { text: await watchRun(where, parsed.value.runDir) }
  })

  on('command.run', { command: 'msagent-resume' }, async ($, e) => {
    const where = host ?? hostOf($)
    const parsed = parseResumeArgs(e.args)

    if (!parsed.ok) {
      return { text: parsed.message }
    }

    return { text: await resumeRun(where, parsed.value, await commandBridgeEnv($)) }
  })

  on('ui.render', { component: 'Pane' }, ($, e, next) => {
    if (e.requestId !== PANE_ID) {
      return next(e)
    }

    const where = host ?? hostOf($)
    const table = $.ui.resolve(e)
    // The rail's drag needs a Client region; a surface whose table has none
    // (the desktop's) leaves the rail its column of buttons.
    const kit: Kit = { Box: table.Box, Text: table.Text, Button: table.Button, Client: 'Client' in table ? table.Client : undefined }

    isPaneOpen = true

    try {
      return paneView(
        kit,
        state,
        {
          columns: Math.max(24, wholeOf(e.props.bodyColumns) - 1),
          rows: wholeOf(e.props.scroll.bodyRows),
          placement: e.props.placement,
          isStopArmed,
          skin,
          nowMs: lastNowMs,
          offset: paneOffset,
          followEnd: paneFollowsEnd,
          railClient,
        },
        actionsOf(where),
      )
    } catch (error) {
      return paneFailed(kit, skin, error)
    }
  })

  on('ui.scroll', { component: 'Pane', requestId: PANE_ID }, ($, e, next) => {
    // The pane draws its own window over its own rows, so the wheel over it is
    // answered here or not at all: the engine has nothing beneath this hook to
    // move (the tree the pane returns is exactly the rows the engine gave it).
    // A move the window cannot make -- nothing to scroll, or already at the
    // edge it was pushed toward -- is passed on untouched rather than kept, so
    // the engine answers it the way it answers the wheel over any pane whose
    // contents fit.
    if (e.origin?.kind !== 'person' || paneSeated.max <= 0) {
      return next(e)
    }

    const target = Math.max(0, Math.min(paneSeated.offset + e.by, paneSeated.max))

    if (target === paneSeated.offset) {
      return next(e)
    }

    paneOffset = target
    paneFollowsEnd = target >= paneSeated.max

    const where = host ?? hostOf($)

    if (isPaneOpen) {
      where.invalidate()
    }

    return {}
  })

  on('ui.message', { component: 'Pane', requestId: PANE_ID }, ($, e, next) => {
    // What the rail's surface module posted: the seat its pointer dragged the
    // thumb to. The origin is `client` -- code on nobody's behalf -- so the
    // number is checked, not trusted: clamped by the seat it asks for, and
    // anything that is not the rail's own word is passed on untouched.
    const to = (e.data as { to?: unknown } | null | undefined)?.to

    if (e.element !== 'rail' || typeof to !== 'number' || !Number.isFinite(to)) {
      return next(e)
    }

    paneScrollTo(host ?? hostOf($), to)

    return {}
  })

  on('ui.fault', { component: 'Pane', requestId: PANE_ID }, ($, e, next) => {
    // The rail's module failed on the surface (it could not load, it threw
    // while drawing): the rail says so once and draws its buttons again, which
    // press where the drag would have carried it. The engine redraws the site
    // a fault was heard on, so the flag is all it takes.
    if (e.element !== 'rail') {
      return next(e)
    }

    railClient = false

    const where = host ?? hostOf($)

    where.log(`msagent-tuner: scrollbar drag fell back to clicks (${e.phase}: ${e.reason.slice(0, 120)})`)

    return {}
  })

  on('ui.close', async ($, e, next) => {
    const result = await next(e)

    if (e.id === PANE_ID) {
      isPaneOpen = false
      disarmStop(null)
    }

    return result
  })

  on('ui.render', { component: 'AbovePrompt' }, ($, e, next) => {
    if (isPaneOpen || e.surface !== 'terminal' || state.runDir === '') {
      return next(e)
    }

    const where = host ?? hostOf($)
    const table = $.ui.resolve(e)

    return barView(
      { Box: table.Box, Text: table.Text, Button: table.Button },
      state,
      skin,
      Math.max(24, wholeOf(e.props.bodyColumns) - 1),
      () => {
        void openPane(where).catch(() => undefined)
        where.log(`msagent-tuner: ${summaryOf(state)}`)
      },
    )
  })
}

/** The directory and everything above it: a checkout is found from wherever the session stands. */
function parentsOf(path: string): string[] {
  const parts = path.replace(/\\/g, '/').split('/').filter(part => part !== '')
  const out: string[] = []
  const isWindows = /^[A-Za-z]:/.test(path)

  for (let at = parts.length; at > 0; at -= 1) {
    const head = parts.slice(0, at).join('/')

    out.push(`${isWindows ? '' : '/'}${head}`.replace(/^([A-Za-z]:)/, '$1'))
  }

  return out
}
