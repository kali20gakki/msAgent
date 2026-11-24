import { describe, expect, mock, test } from 'claude-code/testing'
import type { EngineInterface, On } from 'claude-code'

import { PANE_ID, paneFailed } from '../../hooks/register'
import type { Kit } from '../../hooks/view'
import type { Skin } from '../../hooks/palette'
import { BAND, BROKEN_ROWS, CALL_ID, CALL_ROWS, LIVE_ROWS, PANE, REVIEWER_A, REVIEWER_B, ROOT, RUN_CHUNKS, SESSION, TRACE_ROWS, command, raggedChunks } from './fixtures'
import { CWD, elementsOf, textOf, worldOf, type World } from './world'

const CHECKOUT = [`${CWD}/src/run.py`, `${CWD}/e2e_config.yaml`, `${CWD}/.venv/bin/python`]
const RUN_DIR = `${CWD}/artifacts/runs/a`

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
  $: EngineInterface,
  on: On,
  chunks: readonly string[] = [],
  files: readonly string[] = CHECKOUT,
): Promise<Seated> {
  const world = worldOf(on, files, chunks)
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
    plugin: 'msagent-tuner2',
    key,
  })
}

describe('the commands a session gets', () => {
  test('three commands, and nothing opened unasked', async ($, on) => {
    const { world } = await seated($, on)

    expect(world.commands.sort()).toEqual(['msagent-close2', 'msagent-tuner', 'msagent-watch2'])
    expect(world.opened).toEqual([])
  })

  test('a run with no model named is refused before anything starts', async ($, on) => {
    const { world } = await seated($, on)

    const answer = (await $.command.run(command('msagent-tuner', ''))) as { text: string }

    expect(answer.text).toContain('needs a model name')
    expect(world.opened).toEqual([])
    expect(world.spawns).toEqual([])
  })

  test('a goal that is not a percentage is refused before anything starts', async ($, on) => {
    const { world } = await seated($, on)

    const answer = (await $.command.run(command('msagent-tuner', '--model qwen --goal soon'))) as { text: string }

    expect(answer.text).toContain('--goal takes a positive percentage')
    expect(world.spawns).toEqual([])
  })


  test('a checkout that is not there is named, and no pane opens', async ($, on) => {
    const { world } = await seated($, on, [], [])

    const answer = (await $.command.run(command('msagent-tuner', '--model Qwen3-30B-A3B'))) as { text: string }

    expect(answer.text).toContain('repoRoot')
    expect(world.opened).toEqual([])
    expect(world.spawns).toEqual([])
  })

  test('with no checkout anywhere, the repository inside the plugin is the repo', async ($, on) => {
    // No repoRoot, nothing on the cwd's tree: the msagent repository the
    // plugin ships is what the run is started from.
    const pluginRoot = import.meta.url.replace(/^file:\/\//, '').replace(/\/tests\/.*$/, '')
    const { world, clock } = await seated($, on, RUN_CHUNKS, [`${pluginRoot}/src/run.py`])

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(300)

    const argv = world.spawns[0]?.argv ?? []

    expect(argv[argv.indexOf('--repo') + 1]).toBe(pluginRoot)
  })

  test('a checkout the session stands in wins over the repository inside the plugin', async ($, on) => {
    // The repository the plugin ships is the fallback: a tree the person is
    // working in reads its own live code, never the plugin's copy.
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
    expect(argv[argv.indexOf('--max-turns') + 1]).toBe('12')
    expect(argv[argv.indexOf('--goal') + 1]).toBe('8')
    expect(argv[argv.indexOf('--config') + 1]).toBe('e2e_config.yaml')
    expect(argv[argv.indexOf('--run-dir') + 1]).toContain('/artifacts/plugin-runs/tuner-')
    const pluginRoot = import.meta.url.replace(/^file:\/\//, '').replace(/\/tests\/.*$/, '')
    expect(world.spawns[0]?.cwd).toBe(pluginRoot)
  })

  test('a started run is named by a stamped clock, not by a promise', async ($, on) => {
    // The host's `clock.now` resolves; reading it as a number gave `NaNNaNNaN`
    // directory names, which sort nowhere and read as a broken plugin.
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(200)

    const runDir = world.spawns[0]?.argv[world.spawns[0]?.argv.indexOf('--run-dir') + 1] ?? ''

    expect(runDir).toMatch(/\/artifacts\/plugin-runs\/tuner-qwen-\d{8}-\d{6}$/)
  })

  test('a run started with --dry-run says so to the bridge', async ($, on) => {
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen --dry-run'))
    await clock.advance(200)

    expect(world.spawns[0]?.argv.slice(-1)).toEqual(['--arg=--dry-run'])
  })

  test('watching a run that is not there is refused before anything starts', async ($, on) => {
    const { world } = await seated($, on)

    const answer = (await $.command.run(command('msagent-watch2', 'artifacts/runs/nope'))) as { text: string }

    expect(answer.text).toContain('is not there')
    expect(world.spawns).toEqual([])
  })

  test('watching a run that is there attaches without starting one', async ($, on) => {
    const { world, clock } = await seated($, on, TRACE_ROWS, [...CHECKOUT, RUN_DIR])

    await $.command.run(command('msagent-watch2', 'artifacts/runs/a'))
    await clock.advance(500)

    const argv = world.spawns[0]?.argv ?? []

    expect(argv).not.toContain('--start')
    expect(argv[argv.indexOf('--run-dir') + 1]).toBe(RUN_DIR)
  })

  test('close takes the pane away and leaves the run alone', async ($, on) => {
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(300)
    await $.command.run(command('msagent-close2', ''))
    await clock.advance(100)

    expect(world.closed).toEqual([PANE_ID])
    expect(world.runs, 'no run is stopped by closing a pane').toEqual([])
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

    await $.command.run(command('msagent-watch2', 'artifacts/runs/a'))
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

  test('with the pane closed, one row above the prompt says where the run stands', async ($, on) => {
    const { clock } = await seated($, on, RUN_CHUNKS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)
    await $.command.run(command('msagent-close2', ''))
    await clock.advance(100)

    const bar = textOf(await $.ui.render(BAND))

    expect(bar).toContain('tuner-test-demo')
    expect(bar).toContain('show tuner')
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

  test('pause runs the CLI a person would type', async ($, on) => {    const { world, clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    await press($, 'pause')
    await clock.advance(100)

    const argv = world.runs[0]?.argv ?? []

    expect(argv).toContain('tuner')
    expect(argv).toContain('pause')
    expect(argv[argv.length - 1]).toBe('--json')
    expect(world.toasts.some(toast => toast.includes('pause sent'))).toBe(true)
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

  test('a stop also ends the serves the run recorded', async ($, on) => {
    const { world, clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    await press($, 'stop')
    await clock.advance(100)
    await press($, 'stop')
    await clock.advance(500)

    // `tuner stop` leaves the serve holding the port and the cards; the pane
    // asks the bridge to end exactly what the run's own event log recorded
    const cleanup = world.runs.find(run => run.argv.includes('--stop-services'))

    expect(cleanup).toBeDefined()
    expect(cleanup?.argv.includes('bridge')).toBe(true)
    expect(cleanup?.argv[cleanup.argv.indexOf('--run-dir') + 1]).toContain('/artifacts/plugin-runs/tuner-')
  })

  test('a golden dataset named on the command line reaches the run', async ($, on) => {
    const { world, clock } = await seated($, on)

    await $.command.run(command('msagent-tuner', '--model qwen --dataset conf/golden_prompts.jsonl'))
    await clock.advance(200)

    const argv = world.spawns[0]?.argv ?? []

    expect(argv[argv.indexOf('--dataset') + 1]).toBe('conf/golden_prompts.jsonl')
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

  test('a run that would not pause says what the CLI said', async ($, on) => {
    const { world, clock } = await seated($, on, LIVE_ROWS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)

    world.runResult = { code: 1, stdout: '', stderr: 'no run.pid in that directory' }

    await press($, 'pause')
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
        await accepted($)({ ...PANE, plugin: 'msagent-tuner2', props: { ...PANE.props, bodyColumns, scroll: { offset: 0, bodyRows: 40 } } }),
      ).toBe('terminal')
    }

    expect(
      await accepted($)({
        ...PANE,
        plugin: 'msagent-tuner2',
        props: { ...PANE.props, placement: 'inline', bodyColumns: 100, scroll: { offset: 0, bodyRows: 8 } },
      }),
    ).toBe('terminal')
  })

  test('the bar above the prompt is drawn by the terminal', async ($, on) => {
    const { clock } = await seated($, on, RUN_CHUNKS)

    await $.command.run(command('msagent-tuner', '--model qwen'))
    await clock.advance(500)
    await $.command.run(command('msagent-close2', ''))
    await clock.advance(100)

    expect(await accepted($)({ ...BAND, plugin: 'msagent-tuner2' })).toBe('terminal')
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

    expect(world.opened).toEqual([{ id: PANE_ID, title: 'msAgent Tuner 2' }])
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

    await $.command.run(command('msagent-watch2', 'artifacts/runs/a'))
    await clock.advance(500)

    expect(world.opened).toEqual([{ id: PANE_ID, title: 'msAgent Tuner 2' }])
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
