import { describe, expect, mock, test, type Engine } from 'claude-code/testing'
import type { EngineInterface, On } from 'claude-code'

import { PANE_ID, paneFailed } from '../../hooks/register'
import type { Kit } from '../../hooks/view'
import type { Skin } from '../../hooks/palette'
import { BROKEN_ROWS, CALL_ID, CALL_ROWS, LIVE_ROWS, PANE, REVIEWER_A, REVIEWER_B, ROOT, RUN_CHUNKS, SESSION, TRACE_ROWS, command, raggedChunks } from './fixtures'
import { CWD, elementsOf, textOf, worldOf, type World } from './world'

const CHECKOUT = [`${CWD}/src/run.py`, `${CWD}/e2e_config.yaml`, `${CWD}/.venv/bin/python`]
const RUN_DIR = `${CWD}/artifacts/runs/a`
const CONFIG = `${CWD}/e2e_config.yaml`
/** The two lines of an e2e config a run's name comes from. */
const CONFIG_TEXT = 'model_path: /models/Qwen3-0.6B\nserved_model_name: Qwen3-0.6B\nport: 8007\n'

/**
 * A run with one agent whose account is thirty sentences: a body no window of
 * the pane's rows can hold, so the pane has a window to seat and a rail to
 * move it by.
 */
const TALL_ROWS: string[] = [
  `${JSON.stringify({ schema: 'msagent-pane/v1', kind: 'run_started', runId: 'tall', runDir: '/work/artifacts/runs/tall', source: 'started' })}\n`,
  `${JSON.stringify({ schema: 'msagent-pane/v1', kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' })}\n`,
  `${JSON.stringify({ schema: 'msagent-pane/v1', kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer' })}\n`,
  ...Array.from(
    { length: 30 },
    (_, index) =>
      `${JSON.stringify({ schema: 'msagent-pane/v1', kind: 'agent_text', invocationId: REVIEWER_A, text: `sentence number ${index} of the account` })}\n`,
  ),
]

type Seated = { world: World; clock: ReturnType<typeof mock.clock> }

/**
 * A session with the plugin loaded.
 *
 * The streams are seated first: hooks beneath the plugin are registered before
 * the test first calls `$`, exactly as a module registers them in `register()`.
 */
async function seated(
  $: Engine,
  on: On,
  chunks: readonly string[] = [],
  files: readonly string[] = CHECKOUT,
  texts: Record<string, string> = {},
): Promise<Seated> {
  const world = worldOf(on, files, chunks, texts)
  const clock = mock.clock(on)

  await $.session.start(SESSION)

  return { world, clock }
}

/** The pane's drawing, as text. */
const drawnOf = async ($: EngineInterface): Promise<string> => textOf(await $.ui.render(PANE))

/** A press, as the screen sends it: the pane is drawn, then the key it drew is pressed. */
const press = async ($: EngineInterface, key: string): Promise<void> => {
  await $.ui.render(PANE)

  await ($.ui as unknown as { press: (input: { plugin: string; key: string }) => Promise<unknown> }).press({
    plugin: 'msagent-tuner',
    key,
  })
}

describe('the commands a session gets', () => {
  test('three commands, and nothing opened unasked', async ($, on) => {
    const { world } = await seated($, on)

    expect(world.commands.sort()).toEqual(['msagent-resume', 'msagent-tuner', 'msagent-watch'])
    expect(world.opened).toEqual([])
  })

  test('a command typed with no flag at all runs the model its config serves', async ($, on) => {
    const { world, clock } = await seated($, on, RUN_CHUNKS, [...CHECKOUT, CONFIG], { [CONFIG]: CONFIG_TEXT })

    const answer = (await $.command.run(command('msagent-tuner', ''))) as { text: string }

    await clock.advance(300)

    const argv = world.spawns[0]?.argv ?? []

    expect(answer.text).toContain('starting Qwen3-0.6B')
    expect(argv[argv.indexOf('--model') + 1], 'the config names the model, so no flag has to').toBe('Qwen3-0.6B')
    expect(argv[argv.indexOf('--run-dir') + 1]).toMatch(/\/runs\/Qwen3-0\.6B-\d{8}$/)
    expect(world.spawns[0]?.env).toBeUndefined()
  })

  test('start and resume pass only their trace carrier and archive registration directory', async ($, on) => {
    const registry = '/work/debug registrations'
    mock.env(on, { MSAGENT_DEBUG_RUN_REGISTRY: registry })
    const { world } = await seated($, on, RUN_CHUNKS, [...CHECKOUT, RUN_DIR])
    const first = '00-00000000000000000000000000000001-0000000000000001-01'
    const second = '00-00000000000000000000000000000002-0000000000000002-01'
    world.hookEnv = { TRACEPARENT: first, CLAUDE_CODE_SESSION_ID: 'outer-session' }

    await $.command.run(command('msagent-tuner', '--model qwen'))
    world.hookEnv.TRACEPARENT = second
    await $.command.run(command('msagent-resume', RUN_DIR))
    await $.command.run(command('msagent-watch', RUN_DIR))

    expect(world.spawns.map(spawn => spawn.env)).toEqual([
      { TRACEPARENT: first, MSAGENT_DEBUG_RUN_REGISTRY: registry },
      { TRACEPARENT: second, MSAGENT_DEBUG_RUN_REGISTRY: registry },
      undefined,
    ])
  })

  test('an unsampled command can still pass its archive registration directory', async ($, on) => {
    const registry = '/work/debug registrations'
    mock.env(on, { MSAGENT_DEBUG_RUN_REGISTRY: registry })
    const { world } = await seated($, on, RUN_CHUNKS, [...CHECKOUT, RUN_DIR])
    world.hookEnv = new Error('process.hookEnv is unavailable')

    await $.command.run(command('msagent-tuner', '--model qwen'))

    expect(world.spawns[0]?.env).toEqual({ MSAGENT_DEBUG_RUN_REGISTRY: registry })
  })

  test('start and resume still launch when the engine rejects hookEnv', async ($, on) => {
    const { world } = await seated($, on, RUN_CHUNKS, [...CHECKOUT, RUN_DIR])
    world.hookEnv = new Error('process.hookEnv is unavailable')

    const started = await $.command.run(command('msagent-tuner', '--model qwen'))
    const resumed = await $.command.run(command('msagent-resume', RUN_DIR))

    expect(started.text).toContain('starting qwen')
    expect(resumed.text).toContain('resuming')
    expect(world.spawns.map(spawn => spawn.env)).toEqual([undefined, undefined])
  })

  test('a run whose config names no model is refused, and says both ways out', async ($, on) => {
    const { world } = await seated($, on, RUN_CHUNKS, [...CHECKOUT, CONFIG], { [CONFIG]: 'port: 8007\n' })

    const answer = (await $.command.run(command('msagent-tuner', ''))) as { text: string }

    expect(answer.text).toContain('no model to run')
    expect(answer.text).toContain('--model M')
    expect(world.spawns).toEqual([])
    expect(world.opened).toEqual([])
  })

  test('a goal that is not a percentage is passed on untouched, for the run to refuse', async ($, on) => {
    // The line is `tuner run`'s own now: the plugin keeps no list of its flags
    // and judges none of their values, so `--goal soon` reaches the CLI word
    // for word -- and the refusal lands where the flag is defined.
    const { world, clock } = await seated($, on)

    const answer = (await $.command.run(command('msagent-tuner', '--model qwen --goal soon'))) as { text: string }

    await clock.advance(200)

    expect(answer.text).toContain('starting qwen')
    expect(world.spawns[0]?.argv.slice(-2)).toEqual(['--arg=--goal', '--arg=soon'])
  })


  test('a checkout that is not there is named, and no pane opens', async ($, on) => {
    const { world } = await seated($, on, [], [])

    const answer = (await $.command.run(command('msagent-tuner', '--model Qwen3-30B-A3B'))) as { text: string }

    expect(answer.text).toContain('no msagent checkout')
    expect(world.opened).toEqual([])
    expect(world.spawns).toEqual([])
  })

  test('with no checkout on the session\'s tree, the engine inside the plugin is the repo', async ($, on) => {
    // Nothing on the cwd's tree: the engine the plugin ships (its own src/) is
    // what the run is started from.
    const pluginRoot = import.meta.url.replace(/^file:\/\//, '').replace(/\/tests\/.*$/, '')
    const { world, clock } = await seated($, on, RUN_CHUNKS, [`${pluginRoot}/src/run.py`])

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(300)

    const argv = world.spawns[0]?.argv ?? []

    expect(argv[argv.indexOf('--repo') + 1]).toBe(pluginRoot)
  })

  test('a checkout the session stands in wins over the engine inside the plugin', async ($, on) => {
    // The engine the plugin ships is the fallback: a tree the person is working
    // in reads its own live code, never the plugin's copy.
    const pluginRoot = import.meta.url.replace(/^file:\/\//, '').replace(/\/tests\/.*$/, '')
    const { world, clock } = await seated($, on, RUN_CHUNKS, [...CHECKOUT, `${pluginRoot}/src/run.py`])

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(300)

    const argv = world.spawns[0]?.argv ?? []

    expect(argv[argv.indexOf('--repo') + 1]).toBe(CWD)
  })

  test('a start opens the pane and streams a run into it', async ($, on) => {
    const { world, clock } = await seated($, on, RUN_CHUNKS)

    const answer = (await $.command.run(command('msagent-tuner', '--model Qwen3-30B-A3B --max-turns 12 --goal 8'))) as { text: string }

    await clock.advance(500)

    expect(answer.text).toContain('starting Qwen3-30B-A3B')
    expect(world.opened.map(pane => pane.id)).toEqual([PANE_ID])

    const argv = world.spawns[0]?.argv ?? []

    expect(argv).toContain('bridge')
    expect(argv).toContain('--start')
    expect(argv[argv.indexOf('--model') + 1]).toBe('Qwen3-30B-A3B')
    expect(argv[argv.indexOf('--config') + 1]).toBe('e2e_config.yaml')
    expect(argv[argv.indexOf('--run-dir') + 1]).toMatch(/\/runs\/Qwen3-30B-A3B-\d{8}$/)
    expect(
      argv.filter(word => word.startsWith('--arg=')),
      'the run\'s own flags reach the bridge one word per --arg, in the order typed',
    ).toEqual(['--arg=--max-turns', '--arg=12', '--arg=--goal', '--arg=8'])
    const pluginRoot = import.meta.url.replace(/^file:\/\//, '').replace(/\/tests\/.*$/, '')
    expect(world.spawns[0]?.cwd).toBe(pluginRoot)
  })

  test('a started run is named by a stamped clock, to the minute', async ($, on) => {
    // The host's `clock.now` resolves; reading it as a number gave `NaNNaNNaN`
    // directory names, which sort nowhere and read as a broken plugin.
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(200)

    const runDir = world.spawns[0]?.argv[world.spawns[0]?.argv.indexOf('--run-dir') + 1] ?? ''

    expect(runDir).toMatch(/\/runs\/qwen-\d{8}$/)
  })

  test('a second run in the same minute takes a number, so it never lands on the first one\'s directory', async ($, on) => {
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(200)

    const first = world.spawns[0]?.argv[world.spawns[0]?.argv.indexOf('--run-dir') + 1] ?? ''

    world.put(first)
    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(200)

    const second = world.spawns[1]?.argv[world.spawns[1]?.argv.indexOf('--run-dir') + 1] ?? ''

    expect(second, 'the stamp alone would point two runs at one directory').toMatch(/-\d+$/)
    expect(second).not.toBe(first)
  })

  test('a run directory typed on the line is watched as it was named, with no number after it', async ($, on) => {
    // The `-2` is for a directory the pane made up itself; the person naming
    // one is the one who knows, even when the directory is already there.
    const { world, clock } = await seated($, on, [], [...CHECKOUT, `${CWD}/runs/my-run`])

    await $.command.run(command('msagent-tuner', '--model qwen --run-dir runs/my-run'))
    await clock.advance(200)

    const argv = world.spawns[0]?.argv ?? []

    expect(argv[argv.indexOf('--run-dir') + 1]).toBe(`${CWD}/runs/my-run`)
    expect(argv.filter(word => word.startsWith('--arg=')), 'a lifted word never reaches the run').toEqual([])
  })

  test('a run started with --dry-run says so to the bridge', async ($, on) => {
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen --dry-run'))
    await clock.advance(200)

    expect(world.spawns[0]?.argv.slice(-1)).toEqual(['--arg=--dry-run'])
  })

  test('the words after the three the plugin lifts reach the bridge in the order they were typed', async ($, on) => {
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen --dataset a.jsonl --max-rounds 5'))
    await clock.advance(200)

    expect(world.spawns[0]?.argv.slice(-4)).toEqual(['--arg=--dataset', '--arg=a.jsonl', '--arg=--max-rounds', '--arg=5'])
  })

  test('watching a run that is not there is refused before anything starts', async ($, on) => {
    const { world } = await seated($, on)

    const answer = (await $.command.run(command('msagent-watch', 'artifacts/runs/nope'))) as { text: string }

    expect(answer.text).toContain('is not there')
    expect(world.spawns).toEqual([])
  })

  test('watching a run that is there attaches without starting one', async ($, on) => {
    const { world, clock } = await seated($, on, TRACE_ROWS, [...CHECKOUT, RUN_DIR])

    await $.command.run(command('msagent-watch', 'artifacts/runs/a'))
    await clock.advance(500)

    const argv = world.spawns[0]?.argv ?? []

    expect(argv).not.toContain('--start')
    expect(argv[argv.indexOf('--run-dir') + 1]).toBe(RUN_DIR)
  })

  for (const entry of ['msagent-tuner', 'msagent-watch'] as const) {
    test(`${entry} renders the recorded domain order and the explicitly skipped domain`, async ($, on) => {
      const watching = entry === 'msagent-watch'
      const rows = [
        { kind: 'run_started', runId: 'a', runDir: RUN_DIR, source: watching ? 'attached' : 'started' },
        {
          kind: 'run_state',
          phase: 'DOMAIN_HYPERPARAM',
          round: 3,
          domainChain: {
            order: ['kernel', 'quant', 'hyperparam'],
            active: 'DOMAIN_HYPERPARAM',
            visited: ['INIT', 'PREFLIGHT', 'BASELINE', 'DOMAIN_KERNEL', 'DOMAIN_HYPERPARAM'],
            completed: ['INIT', 'PREFLIGHT', 'BASELINE', 'DOMAIN_KERNEL'],
            skipped: ['quant'],
          },
        },
      ].map(row => JSON.stringify({ schema: 'msagent-pane/v1', ...row }) + '\n')
      const { clock } = await seated($, on, rows, [...CHECKOUT, RUN_DIR])

      await $.command.run(command(entry, watching ? 'artifacts/runs/a' : '--model qwen'))
      await clock.advance(500)

      const pane = await drawnOf($)
      expect(pane).toContain('KERNEL ✓  QUANT skip  HYPERPARAM ●  FINAL_BENCH ·  CLOSE ·')
      expect(pane).not.toContain('SERVING')
    })
  }

  test('resuming a run that is not there is refused before anything starts', async ($, on) => {
    const { world } = await seated($, on)

    const answer = (await $.command.run(command('msagent-resume', 'artifacts/runs/nope'))) as { text: string }

    expect(answer.text).toContain('is not there')
    expect(world.spawns).toEqual([])
  })

  test('resuming a run runs it again rather than watching it, and follows it from here', async ($, on) => {
    const { world, clock } = await seated($, on, TRACE_ROWS, [...CHECKOUT, RUN_DIR])

    const answer = (await $.command.run(command('msagent-resume', 'artifacts/runs/a'))) as { text: string }

    await clock.advance(500)

    const argv = world.spawns[0]?.argv ?? []

    expect(answer.text).toContain(`resuming a in ${RUN_DIR}`)
    expect(argv).toContain('--resume')
    expect(argv, 'a resume is not an attach and not a new run').not.toContain('--start')
    expect(argv[argv.indexOf('--run-dir') + 1]).toBe(RUN_DIR)
    expect(argv, 'the run records its own model and config').not.toContain('--model')
    expect(argv).not.toContain('--config')
  })

  test('a resume flag typed on the line reaches the resume untouched', async ($, on) => {
    const { world, clock } = await seated($, on, TRACE_ROWS, [...CHECKOUT, RUN_DIR])

    await $.command.run(command('msagent-resume', 'artifacts/runs/a --unblock'))
    await clock.advance(200)

    expect(world.spawns[0]?.argv.slice(-1)).toEqual(['--arg=--unblock'])
  })

  test('a resume naming no run is refused, and says what to name', async ($, on) => {
    const { world } = await seated($, on)

    const answer = (await $.command.run(command('msagent-resume', '--unblock'))) as { text: string }

    expect(answer.text).toContain('name the run to resume')
    expect(world.spawns).toEqual([])
  })

  test('the run survives the window being closed under it', async ($, on) => {
    // The pane is the engine's window: closing it is the person's act (or the
    // engine's), never a button of the plugin's -- so the plugin has no press
    // to offer here, and no command of its own that closes one.
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(300)

    const drawn = await drawnOf($)
    const keys = elementsOf(drawn, 'Button').map(button => (button.props as { key?: string }).key)

    expect(keys, 'the footer carries the run\'s controls and no window control').not.toContain('hide')
    expect(world.closed).toEqual([])
  })
})

describe('the pane it draws', () => {
  test('every agent of the run is a row, and the run says where it stands', async ($, on) => {
    const { world, clock } = await seated($, on, raggedChunks(RUN_CHUNKS))

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    const drawn = await drawnOf($)

    expect(drawn).toContain('test-main')
    expect(drawn).toContain('test-reviewer')
    expect(drawn).toContain('test-optimizer')
    expect(drawn).toContain('tuner-test-demo')
    expect(world.invalidations, 'the rows asked for a redraw').toBeGreaterThan(0)
  })

  test('two reviewers of one role are two rows, each addressed by its own id', async ($, on) => {
    const { clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    const drawn = await drawnOf($)

    expect(drawn.split('test-reviewer').length - 1, 'both reviewers are drawn').toBe(2)

    await press($, REVIEWER_A)
    await clock.advance(100)

    const folded = await drawnOf($)

    expect(folded, 'a press on one row folds that row').not.toContain('Independent review complete for scope=main.')
    expect(folded, 'and the other row of the same role keeps its own account').toContain(
      'Independent review complete for the nested scope.',
    )
  })

  test('a pane that fell back to the trace says trace, not transcript', async ($, on) => {
    const { clock } = await seated($, on, TRACE_ROWS, [...CHECKOUT, RUN_DIR])

    await $.command.run(command('msagent-watch', 'artifacts/runs/a'))
    await clock.advance(500)

    const drawn = await drawnOf($)

    expect(drawn).toContain('trace')
    expect(drawn).toContain('reading the hotspot list from the profile')
  })

  test('a bridge that refused says why, on the pane', async ($, on) => {
    const { clock } = await seated($, on, BROKEN_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    expect(await drawnOf($)).toContain('no msagent checkout found')
  })

  test('a body of a few rows still draws the title and the agents', async ($, on) => {
    const { clock } = await seated($, on, RUN_CHUNKS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    const small = { ...PANE, props: { ...PANE.props, bodyColumns: 30, scroll: { offset: 0, bodyRows: 4 } } }

    expect(textOf(await $.ui.render(small))).toContain('Tuner')
  })

  test('every agent arrives open, and a press folds only the row it names', async ($, on) => {
    const { clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    const all = await drawnOf($)

    expect(all, 'a live run opens on a tree that says what each agent did').toContain(
      'I will dispatch the hotspot analysis first.',
    )
    expect(all, 'and the agent that joined later is open too').toContain('Independent review complete for the nested scope.')

    await press($, REVIEWER_B)
    await clock.advance(100)

    const folded = await drawnOf($)

    expect(folded, 'a press folds the row it names').not.toContain('Independent review complete for the nested scope.')
    expect(folded, 'and leaves the other rows as they were').toContain('I will dispatch the hotspot analysis first.')
  })

  test('a finished agent folds itself up a moment later, unless a press says otherwise', async ($, on) => {
    const { clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    expect(await drawnOf($), 'a done agent is still open right after it is done').toContain(
      'Independent review complete for scope=main.',
    )

    await clock.advance(3000)

    const folded = await drawnOf($)

    expect(folded, 'a moment later its activity is folded away').not.toContain(
      'Independent review complete for scope=main.',
    )
    expect(folded, 'but the row that says what it did stays').toContain('[Subagent] test-reviewer')

    await press($, REVIEWER_A)
    await clock.advance(4000)

    expect(await drawnOf($), 'a press after the fold keeps the row open').toContain(
      'Independent review complete for scope=main.',
    )
  })
})

describe('the buttons that act on the run', () => {
  test('a tool row is pressed by its call’s own id, and opens what the row shortened', async ($, on) => {
    const { clock } = await seated($, on, CALL_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    const closed = await drawnOf($)

    expect(closed).toContain('⏺ Read(workspace/.gitignore) ▸')
    expect(closed, 'the one line that came back is drawn without being asked').toContain('⎿  Read 12 lines')
    expect(closed, 'what the row shortened waits behind the ▸').not.toContain('/work/r/kernel/c0-r1/tuner-test')

    await press($, CALL_ID)
    await clock.advance(100)

    const open = await drawnOf($)

    expect(open).toContain('⏺ Read(workspace/.gitignore) ▾')
    expect(open, 'a press opens the call it is addressed to').toContain('/work/r/kernel/c0-r1/tuner-test/workspace/.gitignore')
    expect(open, 'and the lines it read are under it').toContain('.venv')
  })

  test('the footer offers stop, and nothing else', async ($, on) => {
    const { world, clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    const drawn = await drawnOf($)

    expect(drawn).toContain('stop')
    // The pane's own buttons are the run's controls and nothing else: closing
    // the window is the engine's, and `tuner pause` exists in the engine but its
    // path through the pane has not been watched end to end.
    expect(drawn).not.toContain('hide')
    expect(drawn).not.toContain('pause')
    expect(world.runs).toEqual([])
  })

  test('stop asks once more before it terminates anything', async ($, on) => {
    const { world, clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    await press($, 'stop')
    await clock.advance(100)

    expect(world.runs, 'the first press only arms').toEqual([])
    expect(await drawnOf($)).toContain('press again to stop')

    await press($, 'stop')
    await clock.advance(100)

    expect(world.runs[0]?.argv).toContain('stop')
    expect(world.toasts.some(toast => toast.includes('stop sent'))).toBe(true)
  })

  test('a stop is the whole stop: one command, and nothing the pane adds after it', async ($, on) => {
    const { world, clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    await press($, 'stop')
    await clock.advance(100)
    await press($, 'stop')
    await clock.advance(500)

    // `tuner stop` is the whole stop: the orchestration lands its account, then
    // sweeps the agent processes it spawned, then releases the serve it started.
    // The pane adds no step of its own -- a second command would be a second
    // opinion about what stopping means, and the run's own side owns that.
    expect(world.runs, 'one command, no cleanup of the pane’s own').toHaveLength(1)

    const argv = world.runs[0]?.argv ?? []

    expect(argv.slice(2, 4)).toEqual(['tuner', 'stop'])
    // The pane holds the directory the run itself reported, so that is the run
    // the stop names -- not the one the plugin guessed before it started.
    expect(argv[argv.indexOf('stop') + 1]).toBe('/work/artifacts/plugin-runs/tuner-test-demo')
  })

  test('a flag the plugin does not carry reaches the run after --, unchanged', async ($, on) => {
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen -- --dataset conf/golden_prompts.jsonl'))
    await clock.advance(200)

    const argv = world.spawns[0]?.argv ?? []

    expect(argv.slice(-2)).toEqual(['--arg=--dataset', '--arg=conf/golden_prompts.jsonl'])
  })

  test('an armed stop disarms itself, so a later press cannot kill a run by accident', async ($, on) => {
    const { world, clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    await press($, 'stop')
    await clock.advance(10_000)

    expect(await drawnOf($)).not.toContain('press again to stop')
    expect(world.runs).toEqual([])
  })

  test('a stop that fails says what the CLI said', async ($, on) => {
    const { world, clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    world.runResult = { code: 1, stdout: '', stderr: 'no run.pid in that directory' }

    await press($, 'stop')
    await clock.advance(100)
    await press($, 'stop')
    await clock.advance(100)

    expect(world.toasts.some(toast => toast.includes('no run.pid'))).toBe(true)
  })
})

describe('what the terminal accepts', () => {
  const accepted = ($: unknown) => async (input: Record<string, unknown>): Promise<string> => {
    const mounted = await ($ as {
      ui: { mount: (target: unknown) => Promise<{ surface: string; unmount: () => Promise<void> }> }
    }).ui.mount(input)

    await mounted.unmount()

    return mounted.surface
  }

  test('the pane, docked at three widths and inline, is drawn by the terminal', async ($, on) => {
    const { clock } = await seated($, on, RUN_CHUNKS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    for (const bodyColumns of [26, 48, 96]) {
      expect(
        await accepted($)({ ...PANE, plugin: 'msagent-tuner', props: { ...PANE.props, bodyColumns, scroll: { offset: 0, bodyRows: 40 } } }),
      ).toBe('terminal')
    }

    expect(
      await accepted($)({
        ...PANE,
        plugin: 'msagent-tuner',
        props: { ...PANE.props, placement: 'inline', bodyColumns: 100, scroll: { offset: 0, bodyRows: 8 } },
      }),
    ).toBe('terminal')
  })
})

describe('what the pane never does', () => {
  test('the invocation id is the address a press answers by, never a name on the row', async ($, on) => {
    const { clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    const drawn = await $.ui.render(PANE)
    const keys = elementsOf(drawn, 'Button').map(button => (button.props as { key?: string }).key)

    // A role name is what a person reads; the id is what the press is sent to.
    // The run's own log redacts ids besides, so a row never shows one.
    expect(keys).toContain(ROOT)
    expect(keys).toContain(REVIEWER_A)
    expect(keys).toContain(REVIEWER_B)
    expect(textOf(drawn)).not.toContain(ROOT.slice(0, 8))
    expect(textOf(drawn)).not.toContain(REVIEWER_A.slice(0, 8))
  })
})

describe('where the pane sits when it opens', () => {
  // The pane windows its own body: it hands the engine exactly the rows the
  // engine asked for and seats the window itself, so where it sits is the
  // plugin's own act, observable here without any engine scroll to ask for.
  test('a pane opened onto a long body shows its end, and keeps up as it grows', async ($, on) => {
    const { world, clock } = await seated($, on, TALL_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    expect(world.opened).toEqual([{ id: PANE_ID, title: 'msAgent Tuner' }])
    expect(await drawnOf($), 'the last rows the body holds are the ones the window shows').toContain('sentence number 29')
    expect(await drawnOf($), 'the rows before the window wait under it').not.toContain('sentence number 0')
  })

  test('a long body hands its rail to the surface module that drags it, and the frozen head stays', async ($, on) => {
    const { clock } = await seated($, on, TALL_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    const drawn = await $.ui.render(PANE)
    const rail = elementsOf(drawn, 'Client').find(node => (node.props as { key?: string }).key === 'rail')
    const props = (rail?.props as { module?: string; height?: number; props?: { offset: number; max: number; accent: string } } | undefined) ?? {}
    const buttons = elementsOf(drawn, 'Button').some(button => /^rail-\d+$/.test(String((button.props as { key?: string }).key)))

    // The rail's column is a Client region: a press on the thumb anchors a
    // drag the module holds until the pointer comes up, every seat it lands on
    // posted back as a `ui.message`. The pane seats the window at the end, and
    // tells the module where that is -- the drag is carried by the props.
    expect(rail, 'the rail is drawn as a Client the module draws').toBeDefined()
    expect(props.module, 'the tree carries the module as its path under the plugin').toBe('hooks/rail.tsx')
    expect(props.height, 'the region is as tall as the window the pane seats').toBe(35)

    const handed = props.props

    expect(handed?.accent).toBe('claude')
    expect(handed?.max, 'the body is taller than the window the pane seats').toBeGreaterThan(0)
    expect(handed?.offset, 'the window is seated at the end, and the module is told so').toBe(handed?.max)
    expect(buttons, 'no button rail is drawn beside it').toBe(false)
    expect(textOf(drawn), 'the head is frozen above the window').toContain('INIT ✓')
  })

  test('watching a run opens the pane the same way, seated at the end', async ($, on) => {
    const { world, clock } = await seated($, on, TRACE_ROWS, [...CHECKOUT, RUN_DIR])

    await $.command.run(command('msagent-watch', 'artifacts/runs/a'))
    await clock.advance(500)

    expect(world.opened).toEqual([{ id: PANE_ID, title: 'msAgent Tuner' }])
    expect(await drawnOf($)).toContain('Tuner')
  })
})

describe('a pane that fails to draw', () => {
  test('says so in a tree of its own, instead of going blank for the throw', () => {
    const kit = {
      Box: (props: Record<string, unknown>) => ({ tag: 'Box', props }),
      Text: (props: Record<string, unknown>) => ({ tag: 'Text', props }),
      Button: (props: Record<string, unknown>) => ({ tag: 'Button', props }),
    } as unknown as Kit
    const skin = { bad: 'red' } as Skin

    const drawn = paneFailed(kit, skin, new Error(`spine broke \u001b[?1049h mid-draw`)) as {
      tag: string
      props: { color?: string; children?: string }
    }

    const said = drawn.props.children ?? ''

    expect(drawn.tag).toBe('Text')
    expect(drawn.props.color).toBe('red')
    expect(said).toContain('pane failed to draw')
    expect(said).toContain('spine broke')
    expect([...said].every(char => char.charCodeAt(0) >= 32), 'no control character reaches the last tree the pane holds').toBe(true)
  })
})
