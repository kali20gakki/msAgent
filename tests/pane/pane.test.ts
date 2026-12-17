import { describe, expect, test } from 'claude-code/testing'
import type { RenderNode } from 'claude-code'

import { autoSkin, lightSkin, skinOf } from '../../hooks/palette'
import { applyRow, initialState, type PaneState, type Row } from '../../hooks/model'
import { activityRows, barView, paneView, wrapPieces, type Kit, type PaneActions } from '../../hooks/view'
import { OPTIMIZER, PANE, REVIEWER_A, REVIEWER_B, ROOT, RUN_CHUNKS } from './fixtures'
import { treeOf } from '../../hooks/model'
import { rowsOf, stringsOf, textOf, elementsOf } from './world'
import { widthOf } from '../../hooks/text'

/** The element table as the drawing sees it: a name per element, which is all a tree needs. */
const KIT = { Box: 'Box', Text: 'Text', Button: 'Button' } as unknown as Kit

const ACTIONS: PaneActions = { toggle: () => undefined, toggleCall: () => undefined, toggleThink: () => undefined, toggleStep: () => undefined, stop: () => undefined }

function stateOf(chunks: readonly string[]): PaneState {
  const state = initialState()

  for (const chunk of chunks) {
    for (const line of chunk.split('\n')) {
      if (line.trim() === '') {
        continue
      }

      applyRow(state, JSON.parse(line) as { kind: string }, 1000)
    }
  }

  return state
}

const frameOf = (skin = autoSkin, rows = PANE.props.scroll.bodyRows) => ({
  columns: PANE.props.bodyColumns,
  rows,
  placement: 'dock',
  isStopArmed: false,
  skin,
})

const drawnIn = (skin: typeof autoSkin, rows = 40) => paneView(KIT, stateOf(RUN_CHUNKS), frameOf(skin, rows), ACTIONS) as any

/** Every `backgroundColor` a drawing sets, in order. */
function backgroundsOf(node: any, out: string[] = []): string[] {
  if (node === null || node === undefined || typeof node === 'string') {
    return out
  }

  if (typeof node.props?.backgroundColor === 'string') {
    out.push(node.props.backgroundColor)
  }

  for (const child of node.children ?? []) {
    backgroundsOf(child, out)
  }

  return out
}

/** Every colour a Text is drawn in. */
function colorsOf(node: any, out: string[] = []): string[] {
  if (node === null || node === undefined || typeof node === 'string') {
    return out
  }

  if (node.type === 'Text' && typeof node.props?.color === 'string') {
    out.push(node.props.color)
  }

  for (const child of node.children ?? []) {
    colorsOf(child, out)
  }

  return out
}

/** Whether each Text is drawn dim, in order. */
function dimsOf(node: any, out: boolean[] = []): boolean[] {
  if (node === null || node === undefined || typeof node === 'string') {
    return out
  }

  if (node.type === 'Text') {
    out.push(node.props?.dimColor === true)
  }

  for (const child of node.children ?? []) {
    dimsOf(child, out)
  }

  return out
}

describe('the colours a pane draws in', () => {  test('auto stays in the theme and paints nothing', () => {
    expect(skinOf('auto')).toBe(autoSkin)
    expect(skinOf('')).toBe(autoSkin)
    expect(skinOf('AUTO')).toBe(autoSkin)
    expect(autoSkin.background).toBeUndefined()
    expect(autoSkin.text).toBeUndefined()
  })

  test('light paints a background and writes dark text on it', () => {
    expect(skinOf('light')).toBe(lightSkin)
    expect(lightSkin.background).toBe('white')
    expect(lightSkin.text).toBe('black')
  })

  test('under the theme, no row sets a background of its own', () => {
    expect(backgroundsOf(drawnIn(autoSkin))).toEqual([])
  })

  test('a light pane paints every row it draws, and writes no theme colour on it', () => {
    const drawn = drawnIn(lightSkin)
    const backgrounds = backgroundsOf(drawn)
    const colors = colorsOf(drawn)

    expect(backgrounds.length, 'every row is painted').toBeGreaterThan(5)
    expect(new Set(backgrounds)).toEqual(new Set(['white']))
    expect(colors).not.toContain('success')
    expect(colors).not.toContain('error')
    expect(colors).not.toContain('suggestion')
    expect(colors).toContain('black')
  })

  test('a light pane is drawn at every width, and its short body too', () => {
    const compact = drawnIn(lightSkin, 4)

    expect(textOf(compact)).toContain('Tuner')
    expect(textOf(compact), 'a body of four rows says where the run stands, nothing more').not.toContain('test-main')

    for (const rows of [10, 40]) {
      const drawn = drawnIn(lightSkin, rows)

      expect(textOf(drawn)).toContain('Tuner')
      expect(textOf(drawn)).toContain('test-main')
    }
  })

  test('the same run says the same thing in either skin', () => {
    expect(textOf(drawnIn(lightSkin))).toBe(textOf(drawnIn(autoSkin)))
  })

  test('the tree rows are there, and each is a button', () => {
    const drawn = drawnIn(lightSkin)

    expect(elementsOf(drawn, 'Button').length).toBeGreaterThan(3)
    expect(textOf(drawn), 'the whole account is drawn, not a screenful: an agent\'s opening words are still there after its later output').toContain(
      'I will dispatch the hotspot analysis first.',
    )
  })
})

describe('a row wider than the pane', () => {
  const line = (text: string) => [{ text, color: 'text' }]

  test('is one line when it fits', () => {
    const wrapped = wrapPieces(line('  all five calls answered'), 40)

    expect(wrapped).toHaveLength(1)
    expect(wrapped[0].map(piece => piece.text).join('')).toBe('  all five calls answered')
  })

  test('breaks at a space and continues under the row’s own gutter', () => {
    const wrapped = wrapPieces(line('  the review finds the candidate sound and the arithmetic agrees'), 30)

    expect(wrapped.length).toBeGreaterThan(1)
    expect(wrapped[0].map(piece => piece.text).join('')).toMatch(/^ {2}the review finds/)
    expect(wrapped.slice(1).every(row => row[0].text.startsWith('  ')), 'each line keeps the gutter').toBe(true)
    expect(wrapped.map(row => row.map(piece => piece.text).join('')).join('')).toContain('arithmetic agrees')
  })

  test('fills the rest of a metric row with its value and the following Chinese text', () => {
    const text = '基线：吞吐 109.236 tok/s · 精度 30%（提醒：5%以上case输出被截断无效，建议提高 aisbench.accuracy_max_out_len）'
    const first = '基线：吞吐 109.236 tok/s · 精度 30%（提醒：'
    const rows = wrapPieces(line(text), widthOf(first), '').map(row => row.map(piece => piece.text).join(''))
    expect(rows[0]).toBe(first)
    expect(rows.join('').replace(/ /g, '')).toBe(text.replace(/ /g, ''))
    expect(rows.some(row => row.includes('aisbench.accuracy_max_out_len'))).toBe(true)
  })

  test('keeps Chinese brackets and punctuation with their text at a line boundary', () => {
    const text = '30%（提醒：数据已截断）。请复核'
    for (const width of [8, 9, 10, 11, 12, 13, 14]) {
      const rows = wrapPieces(line(text), width, '').map(row => row.map(piece => piece.text).join(''))
      expect(rows.join('')).toBe(text)
      expect(rows.every(row => widthOf(row) <= width && !row.endsWith('（') && !/^[：）。]/.test(row))).toBe(true)
    }
  })

  test('a body continues under the `⎿` text, not under the glyph', () => {
    const wrapped = wrapPieces(line('  ⎿  Error: File does not exist. Note: your current working directory is /work'), 40)

    expect(wrapped.length).toBeGreaterThan(1)
    expect(wrapped[1][0].text, 'the continuation lines up with the gutter’s own text').toBe('     ')
  })

  test('a word wider than the pane is broken where it stands', () => {
    const wrapped = wrapPieces(line(`  ${'invocations/'.repeat(6)}agent.md`), 30)

    expect(wrapped.length).toBeGreaterThan(1)
    expect(wrapped.every(row => row.map(piece => piece.text).join('').length <= 30)).toBe(true)
  })

  test('the mark that says a row opens stays on its first line', () => {
    const wrapped = wrapPieces(
      [...line(`⏺ Read(/work/${'invocations/'.repeat(8)}agent.md)`), { text: ' ▸', dim: true, keep: true }],
      30,
    )

    expect(wrapped[0].map(piece => piece.text).join('')).toContain('▸')
    expect(wrapped.slice(1).every(row => !row.some(piece => piece.text.includes('▸')))).toBe(true)
  })
})

describe('a pane shorter than the activity', () => {
  test('drops an old block whole: a `⎿` never outlives the call it answers', () => {
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      { kind: 'tool_started', invocationId: REVIEWER_A, toolUseId: 'u1', tool: 'Read', summary: 'a.md' },
      { kind: 'tool_finished', invocationId: REVIEWER_A, toolUseId: 'u1', result: 'Read 3 lines' },
      { kind: 'tool_started', invocationId: REVIEWER_A, toolUseId: 'u2', tool: 'Bash', summary: 'grep' },
      { kind: 'tool_finished', invocationId: REVIEWER_A, toolUseId: 'u2', result: 'done' },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])
    const agent = treeOf(state)[0].agent
    const drawn = activityRows(state, agent, 2, autoSkin).map(row => row.pieces.map(piece => piece.text).join(''))
    const first = drawn[0]

    expect(first, 'what is left starts at a call, not at its answer').toContain('⏺')
    expect(drawn.filter(line => line.startsWith(' ')).every(line => line.includes('⎿'))).toBe(true)
  })
})

describe('the control plane’s own account', () => {
  const lines = (rows: readonly object[]): string[] => [rows.map(row => JSON.stringify(row)).join('\n')]

  test('legacy phase reasons and bridge messages retain all wrapped rows', () => {
    const reason = 'baseline task/' + 'same-window/'.repeat(5) + 'measurement'
    const message = 'bridge detail/' + 'longpath/'.repeat(12) + 'logs.json'
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason },
      { kind: 'bridge_error', message },
    ]))
    const draw = paneView(KIT, state, { ...frameOf(autoSkin, 50), columns: 20 }, ACTIONS) as any
    const compact = textOf(draw).replace(/\s+/g, '')
    expect(compact).toContain(reason.replace(/\s+/g, ''))
    expect(compact).toContain(message.replace(/\s+/g, ''))
  })

  test('what is running is drawn, and its elapsed moves with the clock it is given', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
      { kind: 'task_started', taskId: 'r001-bench.golden-0006', taskKind: 'bench.golden' },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        round: 1,
        stopped: '',
        running: [{ taskId: 'r001-bench.golden-0006', taskKind: 'bench.golden' }],
        done: { succeeded: 2, failed: 0, other: 0 },
      },
    ]))
    const at = (nowMs: number) => textOf(paneView(KIT, state, { ...frameOf(), nowMs }, ACTIONS) as any)

    expect(at(0), 'where the run stands and why: the spine, and the control plane’s own line').toContain('↪ BASELINE · env_ready')
    expect(at(0)).toContain('▸ r001-bench.golden-0006')
    expect(at(0), 'no clock to time it from, so no duration is guessed').not.toContain('▸ r001-bench.golden-0006 ·')
    expect(at(61_000)).toContain('▸ r001-bench.golden-0006 · 1m00s')
    expect(at(66_000)).toContain('▸ r001-bench.golden-0006 · 1m05s')
  })

  test('what finished is drawn with its verdict, its duration and its failure', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'task_started', taskId: 'r001-bench.perf-0003', taskKind: 'bench.perf' },
      { kind: 'task_finished', taskId: 'r001-bench.perf-0003', taskKind: 'bench.perf', status: 'succeeded', elapsedSec: 72 },
      {
        kind: 'task_finished',
        taskId: 'r001-service.start-0005',
        taskKind: 'service.start',
        status: 'failed',
        elapsedSec: 300,
        error: 'port 18765 already bound',
      },
      { kind: 'task_finished', taskId: 'r001-env.versions-0004', taskKind: 'env.versions', status: 'succeeded', elapsedSec: 0.2 },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('✓ r001-bench.perf-0003 · 1m12s')
    expect(text, 'a failure says its own words, on the row that failed').toContain('✗ r001-service.start-0005 · 5m00s · port 18765 already bound')
    expect(text).toContain('✓ r001-env.versions-0004')
    expect(text, 'a sub-second task says nothing about time').not.toContain('✓ r001-env.versions-0004 ·')
  })

  test('a task a pane only attached to is drawn without a duration it cannot know', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'attached' },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        round: 1,
        stopped: '',
        running: [{ taskId: 'r001-op.baseline-0007', taskKind: 'op.baseline' }],
        done: { succeeded: 3, failed: 0, other: 0 },
      },
    ]))
    const text = textOf(paneView(KIT, state, { ...frameOf(), nowMs: 500_000 }, ACTIONS) as any)

    expect(text).toContain('▸ r001-op.baseline-0007')
    expect(text).not.toContain('▸ r001-op.baseline-0007 ·')
  })

  test('a phase change is drawn as the line that says the run moved', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'PROFILE', round: 1, reason: 'baseline_ready' },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('↪ PROFILE · baseline_ready')
  })
})

describe('the run’s spine', () => {
  const lines = (rows: readonly object[]): string[] => [rows.map(row => JSON.stringify(row)).join('\n')]

  test('an attached run with no plan shows its observed stages and keeps a reentered domain marked blocked', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'attached' },
      {
        kind: 'run_state',
        phase: 'BLOCKED',
        round: 4,
        domainChain: {
          order: null,
          active: 'DOMAIN_KERNEL',
          visited: ['PREFLIGHT', 'BASELINE', 'DOMAIN_KERNEL', 'DOMAIN_SERVING'],
          completed: ['PREFLIGHT', 'BASELINE', 'DOMAIN_SERVING'],
          skipped: [],
        },
      },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('BASELINE ✓  KERNEL !  SERVING ✓')
    expect(text).not.toContain('QUANT')
    expect(text).not.toContain('HYPERPARAM')
  })

  test('a run that closes early keeps an unvisited planned domain pending', () => {
    const state = stateOf(lines([{
      kind: 'run_state',
      phase: 'CLOSE',
      stopped: 'closed',
      domainChain: {
        order: ['kernel', 'hyperparam'],
        active: 'CLOSE',
        visited: ['BASELINE', 'DOMAIN_KERNEL', 'CLOSE'],
        completed: ['BASELINE', 'DOMAIN_KERNEL', 'CLOSE'],
        skipped: [],
      },
    }]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('KERNEL ✓  HYPERPARAM ·  CLOSE ✓')
  })

  test('CLOSE remains active until the run reports a closed stop', () => {
    for (const domainChain of [undefined, {
      order: ['kernel'], active: 'CLOSE', visited: ['DOMAIN_KERNEL', 'CLOSE'],
      completed: ['DOMAIN_KERNEL'], skipped: [],
    }]) {
      const state = stateOf(lines([{ kind: 'run_state', phase: 'CLOSE', domainChain }]))
      expect(textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)).toContain('CLOSE ●')

      applyRow(state, { kind: 'run_stopped', phase: 'CLOSE', reason: 'closed' })
      expect(textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)).toContain('CLOSE ✓')
    }
  })

  test('only configured domains can be listed as skipped when the run has a frozen chain', () => {
    const state = stateOf(lines([{
      kind: 'run_state', phase: 'DOMAIN_KERNEL',
      domainChain: {
        order: ['kernel', 'hyperparam'], active: 'DOMAIN_KERNEL', visited: ['BASELINE', 'DOMAIN_KERNEL'],
        completed: ['BASELINE'], skipped: ['quant', 'hyperparam'],
      },
    }]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('KERNEL ●  HYPERPARAM skip  FINAL_BENCH ·  CLOSE ·')
    expect(text).not.toContain('QUANT')
  })

  test('a stopped run can be blocked without entering the BLOCKED phase', () => {
    const state = stateOf(lines([{
      kind: 'run_state',
      phase: 'PREFLIGHT',
      stopped: 'blocked',
      domainChain: {
        order: null,
        active: 'PREFLIGHT',
        visited: ['INIT', 'PREFLIGHT'],
        completed: ['INIT'],
        skipped: ['hyperparam'],
      },
    }]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('INIT ✓  PREFLIGHT !  BASELINE ·  HYPERPARAM skip')
  })

  test('a failed quant domain stays marked as failed after handing off to Kernel', () => {
    const state = stateOf(lines([{
      kind: 'run_state', phase: 'DOMAIN_KERNEL',
      domainChain: {
        order: ['quant', 'kernel'],
        active: 'DOMAIN_KERNEL',
        visited: ['BASELINE', 'DOMAIN_QUANT', 'DOMAIN_KERNEL'],
        completed: ['BASELINE', 'DOMAIN_QUANT'],
        failed: ['DOMAIN_QUANT'],
        skipped: [],
      },
    }]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)
    expect(text).toContain('BASELINE ✓  QUANT ✗  KERNEL ●')
  })

  test('where the run stands is one row, read left to right, with the whole domain chain drawn from the start', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        round: 1,
        stopped: '',
        bench: { perf: 0, perfTotal: 5, golden: 1, goldenTotal: 3 },
        profile: { collected: 0, parsed: 0, loads: 2 },
        running: [],
        done: { succeeded: 3, failed: 0, other: 0 },
      },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'the whole spine is one row, in order, PROFILE retired out of it').toContain(
      'INIT ✓  PREFLIGHT ✓  BASELINE ● golden 1/3  QUANT ·  KERNEL ·  HYPERPARAM ·  FINAL_BENCH ·  CLOSE ·',
    )
    expect(text, 'the domain the run has not reached is still on the road, dark').toContain('HYPERPARAM ·')

    const walked = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_KERNEL', outer: 'KERNEL', round: 1, reason: 'baseline_ready' },
      { kind: 'run_kernel', invocationNo: 1 },
    ]))
    const walkedText = textOf(paneView(KIT, walked, frameOf(), ACTIONS) as any)

    expect(walkedText).toContain('BASELINE ✓  QUANT ✓  KERNEL ● agent 1  HYPERPARAM ·  FINAL_BENCH ·  CLOSE ·')
  })

  test('BASELINE counts golden first, then perf', () => {
    const of = (bench: Record<string, number | boolean>, running: object[] = []) =>
      stateOf(lines([
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
        {
          kind: 'run_state',
          phase: 'BASELINE',
          round: 1,
          stopped: '',
          bench,
          profile: { collected: 0, parsed: 0, loads: 2 },
          running,
          done: { succeeded: 0, failed: 0, other: 0 },
        },
      ]))
    const golden = textOf(paneView(KIT, of({ perf: 0, perfTotal: 5, golden: 1, goldenTotal: 3 }), frameOf(), ACTIONS) as any)
    const perf = textOf(paneView(KIT, of({ perf: 2, perfTotal: 5, golden: 3, goldenTotal: 3 }), frameOf(), ACTIONS) as any)

    expect(golden).toContain('BASELINE ● golden 1/3')
    expect(golden, 'perf is not counted before golden is done').not.toContain('perf 0/5')
    expect(perf).toContain('BASELINE ● perf 2/5')
    expect(perf).not.toContain('golden')

    const aisbench = { aisbench: true, perf: 0, perfTotal: 1, golden: 0, goldenTotal: 1 }
    const waiting = textOf(paneView(KIT, of({ perf: 0, perfTotal: 5, golden: 0, goldenTotal: 3 }), frameOf(), ACTIONS) as any)
    const first = textOf(paneView(KIT, of(aisbench), frameOf(), ACTIONS) as any)
    const next = textOf(paneView(KIT, of({ ...aisbench, perf: 1 }, [
      { taskId: 'a', taskKind: 'baseline.aisbench_gpqa', requests: 42, total: 198 },
    ]), frameOf(), ACTIONS) as any)

    expect(first).toContain('BASELINE ● perf 0/1')
    expect(next).toContain('BASELINE ● GPQA 42/198 题')
    expect(first).not.toContain('golden')
    expect(waiting).not.toContain('golden')
  })

  test('E′ sits in the KERNEL slot, and says which agent call is running', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'E_PRIME_REPROFILE', outer: 'KERNEL', round: 2, reason: 'agent_done' },
      { kind: 'run_kernel', invocationNo: 2 },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'everything before the slot is done, and the slot is where it stands').toContain('BASELINE ✓')
    expect(text).toContain('KERNEL ● agent 2')
    expect(text, 'the phases behind it are not drawn as standing there too').not.toContain('BASELINE ●')
  })

  test('DOMAIN_KERNEL sits in the KERNEL slot the same way, and says which agent call is running', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_KERNEL', outer: 'KERNEL', round: 2, reason: 'agent_done' },
      { kind: 'run_kernel', invocationNo: 2 },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'the kernel slot joined the domain chain, and the slot is where it stands').toContain('BASELINE ✓')
    expect(text).toContain('KERNEL ● agent 2')
    expect(text, 'the phases behind it are not drawn as standing there too').not.toContain('BASELINE ●')
  })

  test('a domain past kernel stands in a slot of its own, and the slot it left reads as done', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_HYPERPARAM', outer: 'KERNEL', round: 2, reason: 'agent_done' },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'the kernel slot finished when the chain walked on').toContain('KERNEL ✓')
    expect(text, 'the domain the chain is walking is where the run stands').toContain('HYPERPARAM ●')
    expect(text).not.toContain('KERNEL ●')

    const stopped = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_HYPERPARAM', outer: 'KERNEL', round: 2, reason: 'agent_done' },
      { kind: 'run_phase', phase: 'BLOCKED', outer: 'KERNEL', inner: 'DOMAIN_HYPERPARAM', round: 2, reason: 'op_gate_refused' },
    ]))
    const stoppedText = textOf(paneView(KIT, stopped, frameOf(), ACTIONS) as any)

    expect(stoppedText, 'a stop keeps the slot the chain stood in, not a phase of its own').toContain('HYPERPARAM ●')
  })

  test('a closed run stands nowhere: CLOSE is a slot of its own, and every slot reads done', () => {
    const closed = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_HYPERPARAM', outer: 'KERNEL', round: 2, reason: 'switch_domain' },
      { kind: 'run_phase', phase: 'CLOSE', outer: 'CLOSE', round: 2, reason: 'stop_exhausted' },
      { kind: 'run_stopped', phase: 'CLOSE', round: 2, reason: 'closed' },
    ]))
    const text = textOf(paneView(KIT, closed, frameOf(), ACTIONS) as any)

    expect(text, 'the slot the run stood in reads done once it closed').toContain('HYPERPARAM ✓')
    expect(text, 'the end is a slot of its own').toContain('CLOSE ✓')
    expect(text, 'a closed run is work no longer under way').not.toContain('●')

    const stopOnly = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_HYPERPARAM', outer: 'KERNEL', round: 2, reason: 'switch_domain' },
      { kind: 'run_stopped', reason: 'closed' },
    ]))
    const stopOnlyText = textOf(paneView(KIT, stopOnly, frameOf(), ACTIONS) as any)

    expect(stopOnlyText, 'the stop alone says the run is over').toContain('HYPERPARAM ✓')
    expect(stopOnlyText, 'and nothing is still under way').not.toContain('●')
  })

  test('a run that has named no phase draws no spine, and BLOCKED keeps its place', () => {
    const bare = stateOf(lines([{ kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' }]))
    const blocked = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
      { kind: 'run_phase', phase: 'BLOCKED', outer: 'PRELUDE', inner: 'BASELINE', round: 1, reason: 'op_gate_refused' },
    ]))
    const bareText = textOf(paneView(KIT, bare, frameOf(), ACTIONS) as any)
    const blockedText = textOf(paneView(KIT, blocked, frameOf(), ACTIONS) as any)

    expect(bareText).not.toContain('INIT')
    expect(blockedText, 'a stop is a stop wherever the run was, not a phase of its own').toContain('BASELINE ●  QUANT ·  KERNEL ·')
  })

  test('a pane too narrow for the whole spine keeps where the run stands', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        round: 1,
        stopped: '',
        bench: { perf: 2, perfTotal: 5, golden: 3, goldenTotal: 3 },
        profile: { collected: 0, parsed: 0, loads: 2 },
        running: [],
        done: { succeeded: 5, failed: 0, other: 0 },
      },
    ]))
    const text = textOf(paneView(KIT, state, { ...frameOf(), columns: 30 }, ACTIONS) as any)

    expect(text).toContain('BASELINE ● perf 2/5')
    expect(text, 'the slot the chain walks next is the one that shows').toContain('QUANT ·')
    expect(text, 'the phases behind it give way before the position does').not.toContain('PREFLIGHT')
    expect(text).not.toContain('INIT')
  })

  test('a measure task carries its own measure on its row', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
      { kind: 'task_started', taskId: 'r001-bench.perf-0004', taskKind: 'bench.perf' },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        round: 1,
        stopped: '',
        bench: { perf: 2, perfTotal: 5, golden: 3, goldenTotal: 3 },
        profile: { collected: 0, parsed: 0, loads: 2 },
        running: [{ taskId: 'r001-bench.perf-0004', taskKind: 'bench.perf' }],
        done: { succeeded: 5, failed: 0, other: 0 },
      },
      { kind: 'task_finished', taskId: 'r001-bench.perf-0003', taskKind: 'bench.perf', status: 'succeeded', elapsedSec: 72, throughput: 941.2882 },
      { kind: 'task_finished', taskId: 'r001-profile.collect-0002', taskKind: 'profile.collect', status: 'succeeded', load: 'decode_128' },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'a running bench round says which round of the run it is').toContain('▸ r001-bench.perf-0004 · perf 第 3 轮')
    expect(text, 'a finished one says what it read').toContain('✓ r001-bench.perf-0003 · 1m12s · 941 tok/s')
    expect(text, 'a profile task says which load it worked on').toContain('✓ r001-profile.collect-0002 · decode_128')
  })

  test('a running bench round carries the count of the requests it has finished', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
      { kind: 'task_started', taskId: 'r001-bench.golden-0006', taskKind: 'bench.golden' },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        round: 1,
        stopped: '',
        bench: { perf: 0, perfTotal: 5, golden: 0, goldenTotal: 3 },
        profile: { collected: 0, parsed: 0, loads: 0 },
        running: [{ taskId: 'r001-bench.golden-0006', taskKind: 'bench.golden', requests: 42, total: 240 }],
        done: { succeeded: 0, failed: 0, other: 0 },
      },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        round: 1,
        stopped: '',
        bench: { perf: 0, perfTotal: 5, golden: 0, goldenTotal: 3 },
        profile: { collected: 0, parsed: 0, loads: 0 },
        running: [{ taskId: 'r001-bench.golden-0006', taskKind: 'bench.golden', requests: 43, total: 240 }],
        done: { succeeded: 0, failed: 0, other: 0 },
      },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'the count the state last said is the count the row draws').toContain(
      '▸ r001-bench.golden-0006 · golden 第 1 轮 · 43/240 req',
    )
    expect(text).not.toContain('42/240')
  })

  test('a finished bench round says what the reading was made of', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
      {
        kind: 'task_finished',
        taskId: 'r001-bench.perf-0012',
        taskKind: 'bench.perf',
        status: 'succeeded',
        elapsedSec: 240,
        throughput: 791.4,
        samples: 224,
        failedRequests: 3,
      },
      {
        kind: 'task_finished',
        taskId: 'r001-bench.golden-0006',
        taskKind: 'bench.golden',
        status: 'succeeded',
        elapsedSec: 60,
        samples: 240,
      },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('✓ r001-bench.perf-0012 · 4m00s · 791 tok/s · N=224 · 失败 3')
    expect(text).toContain('✓ r001-bench.golden-0006 · 1m00s · N=240')
    expect(text, 'a round that failed no request does not say it did').not.toContain('失败 0')
  })

  test('a bench task outside BASELINE claims no round of it', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'E_PRIME_REPROFILE', outer: 'KERNEL', round: 1, reason: 'retest' },
      { kind: 'task_started', taskId: 'r001-bench.perf-0100', taskKind: 'bench.perf' },
      {
        kind: 'run_state',
        phase: 'E_PRIME_REPROFILE',
        round: 1,
        stopped: '',
        bench: { perf: 2, perfTotal: 5, golden: 3, goldenTotal: 3 },
        profile: { collected: 0, parsed: 0, loads: 2 },
        running: [{ taskId: 'r001-bench.perf-0100', taskKind: 'bench.perf' }],
        done: { succeeded: 5, failed: 0, other: 0 },
      },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('▸ r001-bench.perf-0100')
    expect(text, 'a retest in the KERNEL slot is not a round of the baseline').not.toContain('perf 第')
  })
})

describe('the run’s own account of its steps', () => {
  const lines = (rows: readonly object[]): string[] => [rows.map(row => JSON.stringify(row)).join('\n')]

  const step = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
    phase: 'BASELINE',
    letter: 'C+D',
    title: '基线测量',
    intro: '起 vLLM 服务，跑 golden×3 + perf×5，锁定度量口径与基线读数',
    status: 'running',
    runs: 1,
    started_at: '2026-11-18T10:00:00+00:00',
    ended_at: null,
    reason: null,
    outputs: [],
    summary: null,
    metrics: null,
    ...over,
  })

  const withSteps = (rows: readonly object[]): string[] =>
    lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
      {
        kind: 'run_progress',
        currentPhase: 'baseline',
        status: 'running',
        steps: {
          initialization: {
            phase: 'INIT',
            letter: 'A',
            title: '意图登记',
            intro: '登记调优意图、目标与预算，校验输入齐备',
            status: 'done',
            reason: 'intent_ready',
            ended_at: '2026-11-18T09:59:30+00:00',
            outputs: [],
            summary: '目标吞吐 +30%',
            metrics: { goal_throughput_pct: 30 },
          },
          baseline: step({
            outputs: [
              { at: '2026-11-18T10:01:00+00:00', kind: 'service.start', text: 'vLLM 服务已起' },
              { at: '2026-11-18T10:02:00+00:00', kind: 'bench.perf', text: 'perf 第 1 轮 · 941 tok/s' },
              { at: '2026-11-18T10:03:00+00:00', kind: 'bench.perf', text: 'perf 第 2 轮 · 938 tok/s' },
            ],
          }),
        },
      },
      ...rows,
    ])

  test('long baseline headings and summaries wrap even when folded, and opening keeps every detail', () => {
    const title = 'BASELINE ' + '中文基线测量'.repeat(6) + '/bench/final-title'
    const summary = 'throughput at five loads using the complete golden dataset'
    const result = 'result/' + '精度回归校验'.repeat(5) + '/verified'
    const intro = 'intro/' + '同窗验证'.repeat(9) + '/complete'
    const checklistTitle = 'bench.golden/' + 'reference/'.repeat(7) + 'check'
    const state = stateOf(withSteps([{
      kind: 'run_progress', currentPhase: 'close', status: 'running', steps: {
        baseline: step({ title, summary, intro, status: 'done', checklist: [{
          key: 'bench.golden', title: checklistTitle, status: 'running', intro,
          rounds_detail: [{ no: 1, status: 'done', result }],
        }] }),
        close: step({ phase: 'CLOSE', title: 'CLOSE', intro: '', summary: '' }),
      },
    }]))
    const draw = () => paneView(KIT, state, { ...frameOf(autoSkin, 90), columns: 31 }, ACTIONS) as any
    const compact = (text: string) => text.replace(/\s+/g, '')
    state.openSteps.delete('baseline')
    const folded = draw()
    expect(compact(textOf(folded))).toContain(compact(`${title} · ${summary}`))
    expect(textOf(folded)).not.toContain('bench.golden/')
    expect(elementsOf(folded, 'Button').filter(button => textOf(button).includes('BASELINE'))).toHaveLength(1)
    state.openSteps.add('baseline')
    const expanded = compact(textOf(draw()))
    for (const expected of [title, summary, checklistTitle, intro, result]) {
      expect(expanded).toContain(compact(expected))
    }
  })

  test('a finished step says what it ended with, and the current one says what it is for', () => {
    const drawn = paneView(KIT, stateOf(withSteps([])), frameOf(), ACTIONS) as any
    const text = textOf(drawn)

    // The fold mark every step carries keeps the account a column: a step
    // with no rounds to show still opens to its intro, and still says so.
    expect(text).toContain('▸ ✓ 意图登记 · 目标吞吐 +30%')
    expect(text, 'the title says what the phase is, in the step’s own words').toContain('基线测量')
    expect(text, 'the current step opens as the run enters it, without a second triangle').toContain('▾ ● 基线测量')
    expect(text).not.toContain('▾ ▶')
    expect(text).toContain('起 vLLM 服务，跑 golden×3 + perf×5，锁定度量口径与基线读数')
    expect(text, 'every round the step has finished is there, not the newest two').toContain('⎿ vLLM 服务已起')
    expect(text).toContain('⎿ perf 第 1 轮 · 941 tok/s')
    expect(text).toContain('⎿ perf 第 2 轮 · 938 tok/s')

    // The step's own head row, not the reading block that labels the same step
    // by name: the title is looked for inside the button that opens the step.
    const doneHead = elementsOf(drawn, 'Button').find(element => textOf(element).startsWith('▸ ✓ 意图登记'))
    const doneTitle = elementsOf(doneHead, 'Text').find(element => textOf(element) === '意图登记')
    const doneSummary = elementsOf(doneHead, 'Text').find(element => textOf(element) === ' · 目标吞吐 +30%')

    expect(doneTitle?.props?.color, 'completed step title stays neutral instead of all-green').toBeUndefined()
    expect(doneSummary?.props?.dimColor, 'completed step summary stays dimmed').toBe(true)
  })

  test('the step the run stands in sits above the agents, under the steps that finished', () => {
    const text = textOf(paneView(KIT, stateOf(withSteps([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
    ])), frameOf(), ACTIONS) as any)

    expect(
      text.indexOf('▸ ✓ 意图登记'),
      'a finished step is history, above the agents its phase bought',
    ).toBeLessThan(text.indexOf('▾ [Agent] test-main'))
    expect(
      text.indexOf('▾ ● 基线测量'),
      'a step is entered before its agent is called: the live step reads above the agents',
    ).toBeLessThan(text.indexOf('▾ [Agent] test-main'))
    expect(
      text.indexOf('▸ ✓ 意图登记'),
      'the finished steps stay above the live one',
    ).toBeLessThan(text.indexOf('▾ ● 基线测量'))
  })

  test('the task the step is running now is the newest round, not a repeated task line', () => {
    const state = stateOf(
      withSteps([
        {
          kind: 'run_state',
          phase: 'BASELINE',
          round: 1,
          stopped: '',
          bench: { perf: 1, perfTotal: 5, golden: 1, goldenTotal: 3 },
          profile: { collected: 0, parsed: 0, loads: 0 },
          running: [{ taskId: 'r001-bench.golden-0008', taskKind: 'bench.golden', requests: 24, total: 240 }],
          done: { succeeded: 3, failed: 0, other: 0 },
        },
      ]),
    )
    const drawn = paneView(KIT, state, { ...frameOf(), nowMs: 500_000 }, ACTIONS) as any
    const text = textOf(drawn)

    expect(text, 'the running round, under the finished ones').toContain('⎿ golden 第 2 轮 · 24/240 req')
    expect(text, 'the account says what is running; the task lines would say it twice').not.toContain(
      'r001-bench.golden-0008',
    )

    const runningLine = elementsOf(drawn, 'Text').find(element => textOf(element).includes('⎿ golden 第 2 轮'))

    expect(runningLine?.props?.dimColor, 'the finished rounds are dim, the running one is not').toBeUndefined()
    expect(runningLine?.props?.color, 'no bright colour either: the newest line being the plain one is the whole "still going"').toBeUndefined()
  })

  test('a finished step folds to its line, and opens to the rounds it ran', () => {
    const rows = lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      {
        kind: 'run_progress',
        currentPhase: 'profile',
        status: 'running',
        steps: {
          baseline: step({
            status: 'done',
            reason: 'baseline_ready',
            ended_at: '2026-11-18T10:05:00+00:00',
            outputs: [
              { at: '2026-11-18T10:01:00+00:00', kind: 'bench.golden', text: 'golden 第 1 轮 · N=240' },
              { at: '2026-11-18T10:02:00+00:00', kind: 'bench.perf', text: 'perf 第 1 轮 · 941 tok/s' },
              { at: '2026-11-18T10:03:00+00:00', kind: 'bench.perf', text: 'perf 第 2 轮 · 938 tok/s' },
            ],
            summary: '基线：吞吐 941 tok/s',
            metrics: { throughput_median: 941.2 },
          }),
          profile: {
            phase: 'PROFILE',
            letter: 'E',
            title: '画像采集',
            intro: '采集推理 trace 并解析热点，定位算子级瓶颈',
            status: 'running',
            runs: 1,
            started_at: '2026-11-18T10:05:00+00:00',
            ended_at: null,
            reason: null,
            outputs: [],
            summary: null,
            metrics: null,
          },
        },
      },
    ])
    const state = stateOf(rows)
    const folded = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(folded).toContain('▸ ✓ 基线测量 · 基线：吞吐 941 tok/s')
    expect(folded, 'the rounds wait behind the fold').not.toContain('golden 第 1 轮')

    // The head is a button addressed by the step's own key: what a press opens
    // is the run's account of that step, not whatever sat under the press.
    const drawn = paneView(KIT, state, frameOf(), ACTIONS) as any
    const pressed = elementsOf(drawn, 'Button').find(button => textOf(button).includes('基线测量'))

    expect(pressed, 'the step’s line is pressable').toBeDefined()
    expect((pressed?.props as { key?: string }).key).toBe('baseline')

    state.openSteps = new Set(['baseline'])

    const opened = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(opened).toContain('▾ ✓ 基线测量 · 基线：吞吐 941 tok/s')
    expect(opened, 'every round the step ran is under the opened line').toContain('⎿ golden 第 1 轮 · N=240')
    expect(opened).toContain('⎿ perf 第 2 轮 · 938 tok/s')
  })

  test('a step that opens shows what it was for before the rounds it ran', () => {
    const state = stateOf(
      lines([
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        {
          kind: 'run_progress',
          currentPhase: 'baseline',
          status: 'done',
          steps: {
            baseline: step({
              status: 'done',
              reason: 'baseline_ready',
              ended_at: '2026-11-18T10:05:00+00:00',
              summary: '基线：吞吐 941 tok/s',
            }),
          },
        },
      ]),
    )

    state.openSteps = new Set(['baseline'])

    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('▾ ✓ 基线测量 · 基线：吞吐 941 tok/s')
    expect(text, 'the intro is the first thing an opened step says').toContain('起 vLLM 服务，跑 golden×3 + perf×5')
  })

  test('a step the file names after it ended reads as finished, with its conclusion', () => {
    const closed = lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      {
        kind: 'run_progress',
        currentPhase: 'close',
        status: 'closed',
        steps: {
          baseline: step({ status: 'done', reason: 'baseline_ready', summary: '基线：吞吐 941 tok/s' }),
          close: {
            phase: 'CLOSE',
            letter: 'Z/Y',
            title: '收口',
            intro: '生成终报，回收服务与租约',
            status: 'done',
            reason: 'closed',
            ended_at: '2026-11-18T10:30:00+00:00',
            outputs: [],
            summary: '终报已生成',
            metrics: {},
          },
        },
      },
    ])
    const text = textOf(paneView(KIT, stateOf(closed), frameOf(), ACTIONS) as any)

    expect(text).toContain('✓ 基线测量 · 基线：吞吐 941 tok/s')
    expect(text).toContain('✓ 收口 · 终报已生成')
    expect(text, 'nothing is claimed to be running in a closed run').not.toContain('●')
  })

  test('a BLOCKED round-trip is the step it stopped in, marked as such', () => {
    const blocked = lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      {
        kind: 'run_progress',
        currentPhase: 'kernel',
        status: 'blocked',
        steps: {
          kernel: step({
            phase: 'E_PRIME_REPROFILE',
            letter: 'E′',
            title: 'KERNEL 调优',
            status: 'blocked',
            reason: 'pingpong_blocked',
            summary: 'KERNEL agent 尚未交卷（无 kernel_result.json）',
          }),
        },
      },
    ])
    const text = textOf(paneView(KIT, stateOf(blocked), frameOf(), ACTIONS) as any)

    expect(text).toContain('! KERNEL 调优 · KERNEL agent 尚未交卷（无 kernel_result.json）')
  })

  test('a run that said no account draws none, exactly as before', () => {
    const bare = textOf(paneView(KIT, stateOf(RUN_CHUNKS), frameOf(), ACTIONS) as any)

    expect(bare).not.toContain('▶')
    expect(bare, 'no step title is drawn without a row to have said it').not.toContain('意图登记')
  })

  test('steps keep breathing room between groups and paint failure outputs clearly', () => {
    const state = stateOf(
      withSteps([
        {
          kind: 'run_progress',
          currentPhase: 'baseline',
          status: 'running',
          steps: {
            initialization: {
              phase: 'INIT',
              letter: 'A',
              title: '意图登记',
              intro: '登记调优意图、目标与预算，校验输入齐备',
              status: 'done',
              reason: 'intent_ready',
              outputs: [],
              summary: '吞吐提升 5.0%',
              metrics: {},
            },
            baseline: step({
              outputs: [
                { at: '2026-11-18T10:01:00+00:00', kind: 'bench.perf', text: 'perf 失败：稳态样本仅 5 个' },
                { at: '2026-11-18T10:02:00+00:00', kind: 'bench.perf', text: 'perf 第 1 轮 · 733.321 tok/s' },
              ],
            }),
          },
        },
      ]),
    )
    const drawn = paneView(KIT, state, frameOf(lightSkin, 40), ACTIONS) as any
    const failLine = elementsOf(drawn, 'Text').find(element => textOf(element).includes('perf 失败'))
    const okLine = elementsOf(drawn, 'Text').find(element => textOf(element).includes('perf 第 1 轮'))

    expect(failLine?.props?.color).toBe(lightSkin.bad)
    expect(okLine?.props?.color).toBe(lightSkin.text)
    expect(okLine?.props?.dimColor).toBe(true)
    expect(rowsOf(drawn)).toBeGreaterThan(10)
  })
})

describe('the kernel agent’s own account in the pane', () => {
  const lines = (rows: readonly object[]): string[] => [rows.map(row => JSON.stringify(row)).join('\n')]

  const kernelRows = (rows: readonly object[]): object[] => [
    { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
    { kind: 'run_phase', phase: 'DOMAIN_KERNEL', round: 1, reason: 'baseline_ready' },
      {
        kind: 'run_progress',
        currentPhase: 'kernel',
        status: 'running',
        steps: {
          kernel: {
            phase: 'DOMAIN_KERNEL',
            letter: 'E',
            title: 'KERNEL 调优',
            intro: '归因热点，编辑并验证候选',
            status: 'running',
            runs: 1,
            started_at: '2026-11-18T10:00:00+00:00',
            ended_at: null,
            reason: null,
            outputs: [
              { at: '2026-11-18T10:01:00+00:00', kind: 'domain.spawn', text: 'domain.spawn 完成' },
              { at: '2026-11-18T10:02:00+00:00', kind: 'domain.collect', text: 'domain.collect 完成' },
            ],
            summary: null,
            metrics: null,
          },
        },
      },
      {
        kind: 'kernel_progress',
        invocation: 'c0-r1',
        executionStatus: 'running',
        stage: 'optimization',
        step: 'plan',
        candidateId: 'gmm',
        bestCandidateId: null,
        message: '',
        attempt: 1,
        heartbeatAt: '2026-11-18T09:59:50+00:00',
        stages: [
          { id: 'intake', status: 'done', visit: 1, verification: 'observed' },
          { id: 'optimization', status: 'running', visit: 2, verification: 'observed' },
          { id: 'delivery', status: 'pending', visit: 0 },
        ],
        error: null,
      },
      ...rows,
    ]

  const withKernel = (rows: readonly object[]): string[] => lines(kernelRows(rows))

  test('the kernel step says the agent’s stages, not the machine’s task kinds', () => {
    const beat = Date.parse('2026-11-18T09:59:50+00:00')
    const drawn = paneView(KIT, stateOf(withKernel([])), { ...frameOf(), nowMs: beat + 10_000 }, ACTIONS) as any
    const text = textOf(drawn)

    expect(text).toContain('▾ ● KERNEL 调优')
    expect(text).toContain('✓ intake')
    expect(text, 'a stage entered more than once says so').toContain('▶ optimization · 2 次')
    expect(text).toContain('○ delivery')
    expect(text, 'the live line says the step, the candidate, and the beat').toContain('⎿ plan · 候选 gmm · 10s前')
    expect(text, 'machine bookkeeping keeps out of the way of the agent’s own words').not.toContain('domain.spawn 完成')
    expect(text).not.toContain('domain.collect 完成')
  })

  test('a kernel step with no account of its own falls back to its outputs', () => {
    const text = textOf(paneView(KIT, stateOf(lines(kernelRows([]).slice(0, -1))), frameOf(), ACTIONS) as any)

    expect(text).toContain('⎿ domain.spawn 完成')
    expect(text).toContain('⎿ domain.collect 完成')
    expect(text).not.toContain('✓ intake')
  })

  test('where the invocation fell is the last line, in the error’s own words', () => {
    const rows = withKernel([
      {
        kind: 'kernel_progress',
        invocation: 'c0-r1',
        executionStatus: 'failed',
        stage: 'optimization',
        step: 'edit',
        candidateId: 'gmm',
        bestCandidateId: null,
        message: '',
        attempt: 1,
        heartbeatAt: '2026-11-18T09:59:50+00:00',
        stages: [
          { id: 'intake', status: 'done', visit: 1 },
          { id: 'optimization', status: 'failed', visit: 1 },
          { id: 'delivery', status: 'pending', visit: 0 },
        ],
        error: { type: 'ContractError', message: 'frozen brief was changed during invocation' },
      },
    ])
    const drawn = paneView(KIT, stateOf(rows), frameOf(), ACTIONS) as any
    const text = textOf(drawn)

    expect(text).toContain('✗ optimization')
    expect(text).toContain('⚠ ContractError: frozen brief was changed during invocation')
    expect(text, 'a fallen invocation carries no live line').not.toContain('候选 gmm · ')
  })
})

describe('the phase’s predefined plan', () => {
  const lines = (rows: readonly object[]): string[] => [rows.map(row => JSON.stringify(row)).join('\n')]

  const item = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
    key: 'service.start',
    title: '起 vLLM 服务',
    intro: '按解析后配置拉起推理服务并等健康检查通过',
    status: 'pending',
    rounds: null,
    rounds_done: 0,
    rounds_detail: [],
    result: '',
    metrics: null,
    ...over,
  })

  const withPlan = (rows: readonly object[]): string[] =>
    lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      {
        kind: 'run_progress',
        currentPhase: 'baseline',
        status: 'running',
        steps: {
          baseline: {
            phase: 'BASELINE',
            letter: 'C+D',
            title: '基线测量',
            intro: '起 vLLM 服务，跑 golden×3 + perf×5，锁定度量口径与基线读数',
            status: 'running',
            runs: 1,
            started_at: '2026-11-18T10:00:00+00:00',
            ended_at: null,
            reason: null,
            checklist: [
              item({ status: 'done', result: 'vLLM 服务已起' }),
              item({
                key: 'bench.golden',
                title: 'golden 精度采样',
                intro: '同一批 golden 问答集同参数采样 3 轮，留作精度底座',
                status: 'running',
                rounds: 3,
                rounds_done: 2,
                rounds_detail: [
                  { no: 1, label: '', status: 'done', result: 'golden 第 1 轮 · 采样 240 条' },
                  { no: 2, label: '', status: 'done', result: 'golden 第 2 轮 · 采样 240 条' },
                  { no: 3, label: '', status: 'running', result: '' },
                ],
              }),
              item({
                key: 'env.snapshot',
                title: '环境快照',
                status: 'skipped',
              }),
              item({
                key: 'bench.perf',
                title: '吞吐压测',
                rounds: 5,
              }),
            ],
            outputs: [],
            summary: null,
            metrics: null,
          },
        },
      },
      ...rows,
    ])

  test('preflight shows the download while the environment check is running', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      {
        kind: 'run_progress', currentPhase: 'preflight', status: 'running',
        steps: {
          preflight: {
            phase: 'PREFLIGHT', title: '环境预检', status: 'running',
            checklist: [item({ key: 'env.preflight_check', title: '核对环境', intro: '',
              status: 'running', result: 'cannbot skills 缺失，正在下载…' })],
          },
        },
      },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)
    expect(text).toContain('▶ 核对环境 · cannbot skills 缺失，正在下载…')
  })

  test('one line a step: what is done, what is running, what comes next', () => {
    const state = stateOf(
      withPlan([
        {
          kind: 'run_state',
          phase: 'BASELINE',
          round: 1,
          stopped: '',
          bench: { perf: 0, perfTotal: 5, golden: 2, goldenTotal: 3 },
          profile: { collected: 0, parsed: 0, loads: 0 },
          running: [{ taskId: 'r001-bench.golden-0008', taskKind: 'bench.golden', requests: 24, total: 240 }],
          done: { succeeded: 3, failed: 0, other: 0 },
        },
      ]),
    )
    const text = textOf(paneView(KIT, state, { ...frameOf(), nowMs: 500_000 }, ACTIONS) as any)

    expect(text, 'a done step says what it ended with').toContain('✓ 起 vLLM 服务 · vLLM 服务已起')
    expect(text, 'the running step carries its round count').toContain('▶ golden 精度采样 · 2/3')
    expect(text, 'the running step says what it is for').toContain('同一批 golden 问答集同参数采样 3 轮')
    expect(text, 'finished rounds are the plan’s own words').toContain('⎿ golden 第 1 轮 · 采样 240 条')
    expect(text, 'the live round is the account’s own running line').toContain('⎿ golden 第 3 轮 · 24/240 req')
    expect(text, 'a step the phase never triggered is named, not left hanging').toContain('– 环境快照')
    expect(text, 'a pending step is the plan’s own word for what comes next').toContain('○ 吞吐压测 · ×5')
  })

  test('a failed step and its failed rounds are painted as failures', () => {
    const state = stateOf(
      withPlan([
        {
          kind: 'run_progress',
          currentPhase: 'baseline',
          status: 'running',
          steps: {
            baseline: {
              phase: 'BASELINE',
              letter: 'C+D',
              title: '基线测量',
              intro: '起 vLLM 服务，跑 golden×3 + perf×5，锁定度量口径与基线读数',
              status: 'running',
              runs: 1,
              started_at: '2026-11-18T10:00:00+00:00',
              ended_at: null,
              reason: null,
              checklist: [
                item({ status: 'done', result: 'vLLM 服务已起' }),
                item({
                  key: 'bench.perf',
                  title: '吞吐压测',
                  status: 'failed',
                  rounds: 5,
                  rounds_done: 1,
                  attempt: 3,
                  rounds_detail: [
                    { no: 1, label: '', status: 'failed', result: 'perf 第 1 轮 失败：稳态样本仅 5 个', attempt: 3 },
                  ],
                  result: 'perf 第 1 轮 失败：稳态样本仅 5 个',
                }),
              ],
              outputs: [],
              summary: null,
              metrics: null,
            },
          },
        },
      ]),
    )
    const drawn = paneView(KIT, state, frameOf(lightSkin, 60), ACTIONS) as any
    const text = textOf(drawn)

    // The third strike that tripped the fuse is said by the line itself: a
    // retry that folds into one line would read as a single failure.
    expect(text).toContain('⚠ 吞吐压测 · perf 第 1 轮 失败：稳态样本仅 5 个（第 3 次尝试）')
    expect(text).toContain('⎿ perf 第 1 轮 失败：稳态样本仅 5 个（第 3 次尝试）')

    const stepLine = elementsOf(drawn, 'Text').find(element => textOf(element).includes('⚠ 吞吐压测'))
    const roundLine = elementsOf(drawn, 'Text').find(element => textOf(element).includes('⎿ perf 第 1 轮 失败'))

    expect(stepLine?.props?.color).toBe(lightSkin.bad)
    expect(roundLine?.props?.color).toBe(lightSkin.bad)
  })

  test('a plan whose rounds are loads names each round by its load', () => {
    const state = stateOf(
      lines([
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        {
          kind: 'run_progress',
          currentPhase: 'profile',
          status: 'running',
          steps: {
            profile: {
              phase: 'PROFILE',
              letter: 'E',
              title: '画像采集',
              intro: '采集推理 trace 并解析热点，定位算子级瓶颈',
              status: 'running',
              runs: 1,
              started_at: '2026-11-18T10:05:00+00:00',
              ended_at: null,
              reason: null,
              checklist: [
                item({ key: 'profile.plan', title: '制定采集计划', status: 'done', result: '规划 2 个负载' }),
                item({
                  key: 'profile.collect',
                  title: '逐负载采集',
                  intro: '对每个负载打流，采集推理 trace',
                  status: 'running',
                  rounds: 2,
                  rounds_done: 1,
                  rounds_detail: [
                    { no: 1, label: 'decode_128', status: 'done', result: '采集 decode_128' },
                    { no: 2, label: 'prefill_2k', status: 'running', result: '' },
                  ],
                }),
                item({ key: 'profile.parse', title: '逐负载解析', rounds: 2 }),
                item({ key: 'profile.validate', title: '采集校验' }),
              ],
              outputs: [],
              summary: null,
              metrics: null,
            },
          },
        },
      ]),
    )
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('✓ 制定采集计划 · 规划 2 个负载')
    expect(text).toContain('▶ 逐负载采集 · 1/2')
    expect(text, 'the finished load is said by its own name').toContain('⎿ 采集 decode_128')
    expect(text, 'the load still pending its round is named in the plan').toContain('○ 逐负载解析 · ×2')
  })
})

describe('opening one agent', () => {
  const openOf = (ids: readonly string[], chunks: readonly string[] = RUN_CHUNKS) => {
    const state = stateOf(chunks)

    state.expanded = new Set(ids)

    return state
  }

  test('an open row opens under itself, and carries the marker that says so', () => {
    const drawn = paneView(KIT, openOf([REVIEWER_A]), frameOf(), ACTIONS) as any
    const text = textOf(drawn)
    // Two agents share this role; the first of it in the tree is the one the
    // fixture wrote first, and its activity is what the slice looks under.
    const row = text.indexOf('[Subagent]')

    expect(text).toContain('▾ [Subagent] test-reviewer')
    expect(text.slice(row), 'its own tool call is under its own row').toContain('⏺ Read(kernel/c0-r1/findings.md)')
    expect(text, 'a tool call is one row, not a call and a result apart').not.toContain('Read done')
    expect(text, 'there is no separate activity block at the bottom').not.toContain('activity ·')
    expect(text, 'and the sentence after the call is there with it, whole').toContain('⏺ Independent review complete for scope=main.')
  })

  test('a row with history says it may be opened; an open one says it is open', () => {
    const closed = textOf(paneView(KIT, openOf([]), frameOf(), ACTIONS) as any)
    const other = textOf(paneView(KIT, openOf([REVIEWER_B]), frameOf(), ACTIONS) as any)

    expect(closed).toContain('▸ [Subagent] test-reviewer')
    expect(other).toContain('▾ [Subagent] test-reviewer')
    expect(other, 'opening one leaves the others as they were').toContain('▸ [Subagent] test-reviewer')
  })

  test('a tool call that failed is the same one row, marked the way the transcript marks it', () => {
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      { kind: 'tool_started', invocationId: REVIEWER_A, toolUseId: 'u1', tool: 'Read', summary: 'tuner-test-attempt-2/agent.md' },
      { kind: 'tool_finished', invocationId: REVIEWER_A, toolUseId: 'u1', isError: true, result: 'File does not exist.' },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])

    state.expanded = new Set([REVIEWER_A])

    const drawn = paneView(KIT, state, frameOf(), ACTIONS) as any
    const text = textOf(drawn)

    expect(text).toContain('⏺ Read(tuner-test-attempt-2/agent.md)')
    expect(text, 'an error still answers on the ⎿ row the transcript always draws').toContain('⎿  File does not exist.')
    expect(text, 'the cross is not in the native row: the glyph carries the verdict').not.toContain('✗')
    expect(colorsOf(drawn), 'a failed call draws its glyph in the error colour').toContain('error')
    expect(text, 'the result does not get a row of its own').not.toContain('Read failed')
  })

  test('a tool row opens what the line had to shorten, the way the native row does', () => {
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      {
        kind: 'tool_started',
        invocationId: REVIEWER_A,
        toolUseId: 'u1',
        tool: 'Read',
        summary: 'workspace/.gitignore',
        detail: '/work/r/kernel/c0-r1/tuner-test/workspace/.gitignore',
      },
      { kind: 'tool_finished', invocationId: REVIEWER_A, toolUseId: 'u1', result: 'read 12 lines' },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])

    state.expanded = new Set([REVIEWER_A])

    const closed = paneView(KIT, state, frameOf(), ACTIONS) as any
    const closedText = textOf(closed)

    expect(closedText).toContain('⏺ Read(workspace/.gitignore) ▸')
    expect(closedText, 'the one line that came back sits on its ⎿ row unasked').toContain('⎿  read 12 lines')
    expect(closedText, 'what the row had to shorten waits behind the ▸').not.toContain(
      '/work/r/kernel/c0-r1/tuner-test/workspace/.gitignore',
    )

    // The row is a button addressed by its own call id. The stub kit here drops
    // closures, so what a press *does* is proved against the real engine in
    // register.test.ts; what this reads is that the row is pressable at all and
    // that it is addressed by the call rather than by its place on the screen.
    const pressed = elementsOf(closed, 'Button').find(button => textOf(button).includes('⏺ Read('))

    expect(pressed, 'the tool row is pressable, not just text').toBeDefined()
    expect((pressed?.props as { key?: string }).key, 'the address is the call it opens').toBe('u1')
    expect((pressed?.props as { plain?: boolean }).plain, 'no button chrome: the native row has none').toBe(true)
  })

  test('an open call shows its whole aim and its result on ⎿ rows', () => {
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      {
        kind: 'tool_started',
        invocationId: REVIEWER_A,
        toolUseId: 'u1',
        tool: 'Read',
        summary: 'workspace/.gitignore',
        detail: '/work/r/kernel/c0-r1/tuner-test/workspace/.gitignore',
      },
      { kind: 'tool_finished', invocationId: REVIEWER_A, toolUseId: 'u1', result: 'read 12 lines' },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])

    state.expanded = new Set([REVIEWER_A])
    state.openCalls = new Set(['u1'])

    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('⏺ Read(workspace/.gitignore) ▾')
    expect(text).toContain('⎿  read 12 lines')
    expect(text, 'the whole path an opened row was hiding').toContain(
      '/work/r/kernel/c0-r1/tuner-test/workspace/.gitignore',
    )
  })

  test('a sentence wider than the pane is wrapped, not cut with an ellipsis', () => {
    // The native transcript wraps a long line under its own gutter; a pane that
    // ends it in `…` hides the half of the sentence a person is reading.
    const sentence =
      'Synthetic tuner test completed for run_token=4bb86 and the dispatch skill was invoked five times across four agents'
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      { kind: 'agent_text', invocationId: REVIEWER_A, text: sentence },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])

    state.expanded = new Set([REVIEWER_A])

    const narrow = { ...frameOf(), columns: 72 }
    const text = textOf(paneView(KIT, state, narrow, ACTIONS) as any)

    expect(text, 'the end of the sentence is drawn, not replaced by an ellipsis').toContain('across four agents')
    expect(text, 'and the row it wrapped onto keeps the sentence itself').toContain('five times')
  })

  test('a spawn is drawn as the call it is, not as a coloured remark', () => {
    // `Agent` is the tool the trace says a subagent was spawned with, and the call
    // reads like every other one -- glyph in the status colour, name bold --
    // instead of borrowing the brand colour.
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'call_task', tool: 'Agent', summary: 'Select candidate' },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])
    const drawn = paneView(KIT, state, frameOf(), ACTIONS) as any
    const text = textOf(drawn)

    expect(text).toContain('⏺ Agent(Select candidate)')

    const pieces = elementsOf(drawn, 'Text').map(element => ({
      text: textOf(element),
      color: element.props?.color,
      bold: element.props?.bold === true,
    }))

    expect(pieces.some(piece => piece.text === 'Agent' && piece.bold), 'the name is the call’s, so it is bold').toBe(true)
    expect(
      pieces.filter(piece => piece.text.includes('Agent(')).every(piece => piece.color !== autoSkin.accent),
      'a spawn is not painted in the brand colour: it is not a different kind of row',
    ).toBe(true)
  })

  test('the tag and the name it introduces are one colour', () => {
    const drawn = paneView(KIT, openOf([ROOT]), frameOf(), ACTIONS) as any
    const tag = elementsOf(drawn, 'Text').find(element => textOf(element).includes('[Agent]'))

    expect(textOf(tag as any), 'the tag introduces the name on one run of text').toContain('[Agent] test-main')
    expect(tag?.props?.color, 'and is drawn in that row’s own colour').toBe(autoSkin.head)
  })

  test('a call still running is drawn dim, and answered only once it comes back', () => {
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      { kind: 'tool_started', invocationId: REVIEWER_A, toolUseId: 'u1', tool: 'Read', summary: 'workspace/.gitignore' },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])

    state.expanded = new Set([REVIEWER_A])

    const drawn = paneView(KIT, state, frameOf(), ACTIONS) as any
    const text = textOf(drawn)

    expect(text).toContain('⏺ Read(workspace/.gitignore)')
    expect(text, 'nothing has come back, so no ⎿ row is drawn yet').not.toContain('⎿')
    expect(dimsOf(drawn), 'the loader draws an unresolved call dim').toContain(true)
  })

  test('a path longer than the row keeps its own end, and says its result once', () => {
    const long = `/work/runs/tuner/artifacts/plugin-runs/${'invocations/'.repeat(6)}role-skills/skills/test-summary/agent.md`
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      { kind: 'tool_started', invocationId: REVIEWER_A, toolUseId: 'u1', tool: 'Read', summary: long },
      { kind: 'tool_finished', invocationId: REVIEWER_A, toolUseId: 'u1', isError: true, result: 'Error: File does not exist.' },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])

    state.expanded = new Set([REVIEWER_A])
    state.openCalls = new Set(['u1'])

    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'the row is the path the tool was given, not a shortened form of it').toContain(
      '⏺ Read(/work/runs/tuner/artifacts/plugin-runs/',
    )
    expect(text, 'a failure says what the native row says').toContain('⎿  Error: File does not exist.')
    expect(
      text.split('Error: File does not exist.').length - 1,
      'opening a failed call does not say the same sentence a second time',
    ).toBe(1)
  })

  test('a body of several lines is what opening a call adds', () => {
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      { kind: 'tool_started', invocationId: REVIEWER_A, toolUseId: 'u1', tool: 'Read', summary: 'workspace/.gitignore' },
      { kind: 'tool_finished', invocationId: REVIEWER_A, toolUseId: 'u1', result: 'Read 2 lines', output: '.venv\n__pycache__' },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])

    state.expanded = new Set([REVIEWER_A])

    const closed = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(closed, 'a call with a body says it can be opened').toContain('⏺ Read(workspace/.gitignore) ▸')
    expect(closed, 'the body waits for the press').not.toContain('__pycache__')

    state.openCalls = new Set(['u1'])

    const open = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(open).toContain('⏺ Read(workspace/.gitignore) ▾')
    expect(open, 'both lines of the body are under the row that opened it').toContain('.venv')
    expect(open).toContain('__pycache__')
  })

  test('an MCP call is named the way the native row names it, server and all', () => {
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      {
        kind: 'tool_started',
        invocationId: REVIEWER_A,
        toolUseId: 'u1',
        tool: 'mcp__role_867df52a1ed7__get_analyst_fixture',
        summary: 'tuner-test-analyst',
      },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])

    state.expanded = new Set([REVIEWER_A])

    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'the server is part of what an MCP call is, and (MCP) says it is one').toContain(
      '⏺ role_867df52a1ed7 - get_analyst_fixture (MCP)(tuner-test-analyst)',
    )
    expect(text).not.toContain('mcp__')
  })

  test('an MCP answer is drawn as rows under the call, the way the native row draws it', () => {
    const rows = [
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
      {
        kind: 'tool_started',
        invocationId: REVIEWER_A,
        toolUseId: 'u1',
        tool: 'mcp__plugin_msagent-tuner_tuner-fixture__get_reviewer_fixture',
        summary: '',
      },
      {
        kind: 'tool_finished',
        invocationId: REVIEWER_A,
        toolUseId: 'u1',
        result: 'run_token   : 8baeca1f\nsynthetic   : true\ntotal_us    : 9312',
        output: 'run_token   : 8baeca1f\nsynthetic   : true\ntotal_us    : 9312',
      },
    ]
    const state = stateOf([rows.map(row => JSON.stringify(row)).join('\n')])

    state.expanded = new Set([REVIEWER_A])

    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'an empty input draws no parentheses').toContain(
      '⏺ plugin_msagent-tuner_tuner-fixture - get_reviewer_fixture (MCP)',
    )
    expect(text).not.toContain('(MCP)(')
    expect(text, 'the answer is rows under the gutter, not one flattened line').toContain('⎿  run_token   : 8baeca1f')
    expect(text).toContain('synthetic   : true')
    expect(text.split('run_token').length - 1, 'opening the call does not say the answer twice').toBe(1)
  })

  test('a subagent sits under the agent that made it, one indent in', () => {
    // The tree is what tells a run's shape apart: one root, two children of it,
    // and one review of the optimizer's work -- three depths, not four peers.
    const nested = stateOf([
      [
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main', parentInvocationId: null },
        { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', parentInvocationId: ROOT },
        { kind: 'agent_discovered', invocationId: OPTIMIZER, role: 'test-optimizer', parentInvocationId: ROOT },
        { kind: 'agent_discovered', invocationId: REVIEWER_B, role: 'test-reviewer', parentInvocationId: OPTIMIZER },
      ]
        .map(entry => JSON.stringify(entry))
        .join('\n'),
    ])

    const drawn = paneView(KIT, nested, frameOf(), ACTIONS) as any
    const text = textOf(drawn)
    // The row a press answers by is still the invocation id -- the pane's own
    // key, kept in the address and out of the words the person reads.
    const keys = elementsOf(drawn, 'Button')
      .map(button => (button.props as { key?: string }).key)
      .filter(key => [ROOT, REVIEWER_A, OPTIMIZER, REVIEWER_B].includes(key as string))

    expect(text, 'a root says it is an agent, with nothing in front of it').toContain('[Agent] test-main')
    expect(text, 'a child says it is a subagent, three columns in').toContain('   ▾ [Subagent] test-reviewer')
    expect(text, 'a grandchild is one more indent in').toContain('      ▾ [Subagent] test-reviewer')
    expect(keys, 'a child is drawn under the parent it came from, not after every root child').toEqual([
      ROOT,
      REVIEWER_A,
      OPTIMIZER,
      REVIEWER_B,
    ])
  })

  test('the hyperparameter search agent reads by the phase word, not its module name', () => {
    const text = textOf(
      paneView(
        KIT,
        stateOf([
          [
            { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
            { kind: 'agent_discovered', invocationId: ROOT, role: 'optix', parentInvocationId: null },
          ]
            .map(entry => JSON.stringify(entry))
            .join('\n'),
        ]),
        frameOf(),
        ACTIONS,
      ) as any,
    )

    expect(text, 'the row says the phase its work belongs to').toContain('[Agent] hyperparam')
    expect(text, "the module name is the run's word, not the pane's").not.toContain('[Agent] optix')
  })

  test('two agents open side by side, each with its own lines', () => {
    const drawn = paneView(KIT, openOf([ROOT, REVIEWER_A]), frameOf(), ACTIONS) as any
    const text = textOf(drawn)

    expect(text).toContain('▾ [Agent] test-main')
    expect(text).toContain('▾ [Subagent] test-reviewer')
    expect(text).toContain('I will dispatch the hotspot analysis first.')
    expect(text).toContain('Independent review complete for scope=main.')
    expect(
      text.indexOf('I will dispatch the hotspot analysis first.') < text.indexOf('Independent review complete for scope=main.'),
      'the two accounts are drawn as two, each under its own row',
    ).toBe(true)
  })

  test('an attach counts the tools the agent really ran, because it reads their history', () => {
    const attached = stateOf([
      `${JSON.stringify({
        kind: 'run_started',
        runId: 'r',
        runDir: '/work/r',
        source: 'attached',
      })}\n`,
      `${JSON.stringify({ kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' })}\n`,
      `${JSON.stringify({ kind: 'agent_source', invocationId: ROOT, source: 'claude-transcript' })}\n`,
      `${JSON.stringify({ kind: 'agent_completed', invocationId: ROOT, status: 'completed', finalText: 'done as asked' })}\n`,
    ])
    const text = textOf(paneView(KIT, attached, frameOf(), ACTIONS) as any)

    // 挂上来的 pane 也读 agent 会话史（不读的只有任务流水），所以这里真的
    // 是「0 tools」——agent 一个工具都没用过。旧文案「history not read」是
    // 把「我没看」当事实说给用户听，现在没这回事了。
    expect(text).not.toContain('history not read')
    expect(text).toContain('0 tools')
  })
})

describe('the frozen head and its window', () => {
  const lines = (rows: readonly object[]): string[] => [rows.map(row => JSON.stringify(row)).join('\n')]

  // One agent whose account is thirty sentences: a body no window of twelve
  // rows can hold, so the head has something to stay frozen above.
  const tall = stateOf(lines([
    { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
    { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
    { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'test-reviewer', sessionId: 's', agentId: 'a' },
    { kind: 'agent_source', invocationId: REVIEWER_A, source: 'claude-transcript' },
    ...Array.from({ length: 30 }, (_, index) => ({ kind: 'agent_text', invocationId: REVIEWER_A, text: `sentence number ${index} of the account` })),
  ]))

  test('the head stays frozen while the body scrolls under it', () => {
    const drawn = paneView(KIT, tall, frameOf(autoSkin, 12), ACTIONS) as any
    const text = textOf(drawn)

    expect(text).toContain('Tuner r')
    expect(text, 'the spine keeps its place at the top of the pane').toContain('INIT ✓')
    expect(text, 'the top of the body is where the window starts').toContain('sentence number 0')
    expect(text, 'the rows beyond the window wait under it, not on top of it').not.toContain('sentence number 20')

    const scrolled = textOf(paneView(KIT, tall, { ...frameOf(autoSkin, 12), offset: 8 }, ACTIONS) as any)

    expect(scrolled, 'the head is still there, frozen above the body').toContain('INIT ✓')
    expect(scrolled).toContain('sentence number 4')
    expect(scrolled, 'the rows before the window wait under it too').not.toContain('sentence number 0')
  })

  test('a window seated at the end follows the body as it grows', () => {
    const end = textOf(paneView(KIT, tall, { ...frameOf(autoSkin, 12), followEnd: true }, ACTIONS) as any)

    expect(end, 'the last row the body holds is the one the window shows').toContain('sentence number 29')
    expect(end).not.toContain('sentence number 0')
  })

  test('a body taller than its window draws a rail, and only then', () => {
    const drawn = paneView(KIT, tall, frameOf(autoSkin, 12), ACTIONS) as any
    const rail = elementsOf(drawn, 'Button').filter(button => /^rail-\d+$/.test(String((button.props as { key?: string }).key)))

    // The head reads the phase's own agent only, and this run stands in a phase
    // no agent owns: nothing is drawn between the spine and the reading.
    expect(rail.length, 'one cell a window row, the rail is as tall as the window').toBe(7)
    expect(textOf(drawn)).toContain('█')
    expect(textOf(drawn)).toContain('│')

    const short = paneView(KIT, stateOf(RUN_CHUNKS), frameOf(autoSkin, 40), ACTIONS) as any
    const shortRail = elementsOf(short, 'Button').filter(button => /^rail-\d+$/.test(String((button.props as { key?: string }).key)))

    expect(shortRail, 'a body that fits its window needs no rail').toEqual([])
  })

  test('a kit that offers a Client hands the rail to the module that drags it', () => {
    const kit = { ...KIT, Client: 'Client' } as unknown as Kit
    const drawn = paneView(kit, tall, frameOf(autoSkin, 12), ACTIONS) as any
    const rail = elementsOf(drawn, 'Client').find(node => (node.props as { key?: string }).key === 'rail')
    const handed = (rail?.props as { props?: { offset: number; max: number; accent: string } } | undefined)?.props
    const buttons = elementsOf(drawn, 'Button').filter(button => /^rail-\d+$/.test(String((button.props as { key?: string }).key)))

    // The same rail, drawn as a surface module's region: the module holds the
    // pointer, so the thumb can be dragged where the buttons could only be
    // pressed. The props are all it is told: where the window sits, how far it
    // can go, and the skin's accent for the thumb.
    expect(rail, 'the rail is a Client region now').toBeDefined()
    expect((rail?.props as { module?: string }).module, 'the tree carries the module as its path under the plugin').toBe('hooks/rail.tsx')
    expect((rail?.props as { height?: number }).height, 'the region is as tall as the window').toBe(7)
    expect(handed?.accent).toBe('claude')
    expect(handed?.max).toBeGreaterThan(0)
    expect(handed?.offset, 'the drawing hands the window the frame seats it at').toBe(0)
    expect(buttons, 'the buttons are left out of the drawing').toEqual([])
  })

  test('a rail whose module failed on the surface draws the buttons again', () => {
    const kit = { ...KIT, Client: 'Client' } as unknown as Kit
    const drawn = paneView(kit, tall, { ...frameOf(autoSkin, 12), railClient: false }, ACTIONS) as any
    const rail = elementsOf(drawn, 'Button').filter(button => /^rail-\d+$/.test(String((button.props as { key?: string }).key)))
    const clients = elementsOf(drawn, 'Client')

    // A module that failed is not tried again: the flag the fault hook set is
    // the pane's own memory of it, and the fallback is the column of buttons.
    expect(rail.length, 'the button rail, one cell a window row').toBe(7)
    expect(clients, 'no Client is drawn where the module failed').toEqual([])
    expect(textOf(drawn)).toContain('█')
  })

  test('a body too short for the whole head keeps the rows that say which run it is', () => {
    const text = textOf(paneView(KIT, tall, frameOf(autoSkin, 7), ACTIONS) as any)

    expect(text).toContain('Tuner r')
    expect(text, 'the spine holds its place when the rows run out').toContain('INIT ✓')
  })
})

describe('the agent’s own four stages', () => {
  const lines = (rows: readonly object[]): string[] => [rows.map(row => JSON.stringify(row)).join('\n')]

  const stage = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
    id: 'intake', status: 'done', visit: 1, verification: 'observed', ...over,
  })

  const kernelRow = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
    kind: 'kernel_progress',
    invocation: 'c0-r1', executionStatus: 'running',
    stage: 'source_mapping', step: 'model_profile', candidateId: null, bestCandidateId: null,
    message: 'Entering model_profile: delegating whole-network profiling', attempt: 1,
    heartbeatAt: '2026-11-18T10:00:00+00:00',
    stages: [
      stage(),
      stage({ id: 'source_mapping', status: 'running', visit: 1 }),
      stage({ id: 'baseline', status: 'pending', visit: 0, verification: '' }),
      stage({ id: 'analysis', status: 'pending', visit: 0, verification: '' }),
      stage({ id: 'optimization', status: 'pending', visit: 0, verification: '' }),
      stage({ id: 'e2e_self_test', status: 'pending', visit: 0, verification: '' }),
      stage({ id: 'delivery', status: 'pending', visit: 0, verification: '' }),
    ],
    error: null, ...over,
  })

  const kernelRun = (calls: readonly object[], kernel: Record<string, unknown> | null = kernelRow()): string[] =>
    lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_KERNEL', outer: 'KERNEL', round: 1, reason: 'agent_done' },
      { kind: 'agent_discovered', invocationId: ROOT, role: 'kernel' },
      ...(kernel === null ? calls : [kernel, ...calls]),
    ])

  test('the stage row sits under the spine and reads the account, not guesswork', () => {
    const state = stateOf(kernelRun([
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Edit', summary: 'propose the fix' },
    ]))
    const text = textOf(paneView(KIT, state, { ...frameOf(), columns: 150 }, ACTIONS) as any)

    expect(text, 'the walk words are the account\'s stages').toContain('[Agent] kernel · intake ✓')
    expect(text, 'the stage the account says is running').toContain('source_mapping ●')
    expect(text, 'machine bookkeeping is gone from the row').not.toContain('归因')
    expect(
      text,
      'the row says the walk only -- what the agent runs now belongs to its own account below',
    ).not.toContain('model_profile · Entering')
  })

  test('a narrowed walk keeps where the agent stands, its neighbours, and its start', () => {
    const full = kernelRow({
      stage: 'optimization',
      stages: [
        stage(),
        stage({ id: 'source_mapping', status: 'done', visit: 1 }),
        stage({ id: 'baseline', status: 'done', visit: 1 }),
        stage({ id: 'analysis', status: 'done', visit: 1 }),
        stage({ id: 'optimization', status: 'running', visit: 1 }),
        stage({ id: 'e2e_self_test', status: 'pending', visit: 0 }),
        stage({ id: 'delivery', status: 'pending', visit: 0 }),
      ],
    })
    const text = textOf(
      paneView(KIT, stateOf(kernelRun([], full)), { ...frameOf(), columns: 80 }, ACTIONS) as any,
    )

    expect(text, 'the stage the agent stands on is never cut').toContain('optimization ●')
    expect(text, 'the start of the walk stays: the row is read from where it began').toContain('intake ✓')
    expect(text, 'the road that did not fit is shortened with one ellipsis for the gap').toContain('…')
    expect(text, 'what fell out fell out of the middle').not.toContain('baseline')
  })

  test('a row with width to spare fills it, instead of stopping at the neighbours and the ends', () => {
    // A walk one column wider than the row used to come back cut down to four
    // stages (the anchor, its two neighbours, the tail) on a row that had room
    // for nearly all of it: the narrowing only ever tried those four, so the
    // width it did have went unspent.
    const view = paneView(KIT, stateOf(kernelRun([])), { ...frameOf(), columns: 112 }, ACTIONS)
    const row = elementsOf(view as any, 'Box')
      .map(box => stringsOf(box).join(''))
      .find(drawn => drawn.startsWith('[Agent] kernel'))

    expect(row, 'the row is drawn').toBeDefined()
    expect(row, 'the stage the agent stands on is never cut').toContain('source_mapping ●')
    expect(row, 'the road past the neighbours is walked while the width is there').toContain('optimization ·')
    expect(widthOf(row), 'the row takes what the width gives, and no more').toBeLessThanOrEqual(112)
  })

  test('no account of its own keeps only the name and the live tail', () => {
    const state = stateOf(kernelRun([
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Bash', summary: 'python session.py run --label c2' },
    ], null))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'no account, no guessed walk').not.toContain('归因')
    expect(text, 'the row keeps its name').toContain('kernel ·')
    expect(text, 'the live tail still says what runs now').toContain('Bash(python session.py run --label c2)')
  })

  test('an agent that finished walks the whole account, one that fell marks the stage it fell on', () => {
    const allDone = kernelRow({
      executionStatus: 'completed',
      stages: [
        stage(),
        stage({ id: 'source_mapping', status: 'done', visit: 1 }),
        stage({ id: 'baseline', status: 'done', visit: 1 }),
        stage({ id: 'analysis', status: 'done', visit: 1 }),
        stage({ id: 'optimization', status: 'done', visit: 2 }),
        stage({ id: 'e2e_self_test', status: 'done', visit: 1 }),
        stage({ id: 'delivery', status: 'done', visit: 1 }),
      ],
    })
    const text = textOf(paneView(KIT, stateOf(kernelRun([
      { kind: 'agent_completed', invocationId: ROOT, status: 'completed', finalText: 'submitted' },
    ], allDone)), { ...frameOf(), columns: 120 }, ACTIONS) as any)

    expect(text).toContain('[Agent] kernel · intake ✓')
    expect(text, 'the whole walk is behind it').toContain('delivery ✓')

    const fallen = kernelRow({
      executionStatus: 'failed',
      error: { type: 'ContractError', message: 'fell during baseline' },
      stages: [
        stage(),
        stage({ id: 'source_mapping', status: 'done', visit: 1 }),
        stage({ id: 'baseline', status: 'failed', visit: 1 }),
        stage({ id: 'analysis', status: 'pending', visit: 0 }),
        stage({ id: 'optimization', status: 'pending', visit: 0 }),
        stage({ id: 'e2e_self_test', status: 'pending', visit: 0 }),
        stage({ id: 'delivery', status: 'pending', visit: 0 }),
      ],
    })
    const failedText = textOf(paneView(KIT, stateOf(kernelRun([
      { kind: 'agent_failed', invocationId: ROOT, status: 'failed', finalText: 'the bench refused' },
    ], fallen)), frameOf(), ACTIONS) as any)

    expect(failedText, 'the stage the account says it fell on').toContain('baseline ✗')
  })

  test('a row too narrow for the whole walk keeps the stage it stands on, with an ellipsis for the rest', () => {
    const state = stateOf(kernelRun([]))
    const text = textOf(paneView(KIT, state, { ...frameOf(), columns: 34 }, ACTIONS) as any)

    expect(text, 'the stage the agent stands on is the one thing the row must say').toContain('source_mapping ●')
    expect(text).toContain('…')
  })

  test('a phase no agent runs draws no stage row', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).not.toContain('kernel ·')
  })

  test('a subagent at work under the phase\'s agent keeps its row in the body, not in the frozen head', () => {
    const sub = '11111111-2222-3333-4444-555555555555'
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_KERNEL', outer: 'KERNEL', round: 1, reason: 'agent_done' },
      { kind: 'agent_discovered', invocationId: ROOT, role: 'kernel' },
      kernelRow(),
      { kind: 'agent_discovered', invocationId: sub, role: 'profile-agent', parentInvocationId: ROOT },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Agent', summary: 'profile-agent' },
      { kind: 'tool_started', invocationId: sub, toolUseId: 'u2', tool: 'Bash', summary: 'msprof --application=serve.py' },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text, 'the phase\'s agent keeps its row, in its account\'s words').toContain('[Agent] kernel · intake ✓')
    expect(
      text,
      'no stage row for a delegation: the head reads the phase\'s own agent only',
    ).not.toContain('[Subagent] profile-agent ·')
    expect(text, 'the delegated subagent is still an agent of the run: its row lives in the body').toContain('[Subagent] profile-agent')
  })
})

describe('the run’s own numbers', () => {
  const lines = (rows: readonly object[]): string[] => [rows.map(row => JSON.stringify(row)).join('\n')]

  const step = (over: Record<string, unknown>): Record<string, unknown> => ({
    intro: '',
    runs: 1,
    started_at: '2026-11-18T10:00:00+00:00',
    ended_at: null,
    reason: null,
    outputs: [],
    summary: null,
    metrics: null,
    ...over,
  })

  const measured = lines([
    { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
    {
      kind: 'run_progress',
      currentPhase: 'close',
      status: 'running',
      steps: {
        initialization: step({
          phase: 'INIT', letter: 'A', title: '意图登记', status: 'done', reason: 'intent_ready',
          ended_at: '2026-11-18T09:59:30+00:00', summary: '目标：吞吐提升 5.0%', metrics: { goal_throughput_pct: 5.0 },
        }),
        baseline: step({
          phase: 'BASELINE', letter: 'C+D', title: '基线测量', status: 'done', reason: 'baseline_ready',
          ended_at: '2026-11-18T10:05:00+00:00', summary: '基线：吞吐 705.6 tok/s · TTFT 1557 ms · TPOT 10.6 ms',
          metrics: { throughput_median: 705.6032, ttft_median_ms: 1557.15, tpot_median_ms: 10.55, golden_consistency: 1.0 },
        }),
        kernel: step({
          phase: 'DOMAIN_KERNEL', letter: 'E′', title: 'KERNEL 调优', status: 'done', reason: 'agent_done',
          ended_at: '2026-11-18T11:00:00+00:00', summary: 'agent completed · 实测 +2.40%',
          metrics: { round_delta_pct: 2.4, proposals: 2 },
        }),
        close: step({ phase: 'CLOSE', letter: 'Z/Y', title: '收口', status: 'running' }),
      },
    },
  ])

  test('the head above the first step keeps its rows while the steps scroll', () => {
    const state = stateOf(measured)
    const drawn = (offset: number) => textOf(paneView(KIT, state, { ...frameOf(autoSkin, 12), offset }, ACTIONS) as any)

    expect(drawn(0), 'the reading rows sit in the head, under the reading line').toContain('读数 ─')

    // The window kept to the end of the body: the steps are scrolled away under
    // the head, and the readings stay where they were, frozen with it -- the
    // block gathers the run's numbers, and a person reading the steps keeps
    // the numbers in sight.
    const scrolled = drawn(99)

    expect(scrolled, 'the measured rows are frozen with it, not scrolled away').toContain('读数 ─')
    expect(scrolled).toContain('基线测量 · 吞吐 705.6 tok/s')
    expect(scrolled, 'the rule under the title is a plain line, with no word on it').not.toContain('run ─')
    expect(scrolled, 'and the rule itself still separates the title from the head').toContain('───')
    expect(scrolled, 'the rows the window moved are gone from under the head').not.toContain('意图登记')
  })

  test('long readings stay readable in a narrow short pane and scroll clear of the steps', () => {
    const state = stateOf(measured)
    const kit = { ...KIT, Client: 'Client' } as unknown as Kit
    const draw = (offset: number) => paneView(kit, state, {
      ...frameOf(autoSkin, 10), columns: 23, offset, followEnd: false,
    }, ACTIONS) as any
    const pages = Array.from({ length: 40 }, (_, offset) => draw(offset))
    expect(textOf(pages[0])).toContain('读数')
    expect(pages.some(page => textOf(page).replace(/\s+/g, '').includes('10.6ms')), 'the last latency and unit are readable').toBe(true)
    expect(textOf(pages[pages.length - 1])).not.toContain('读数')
    expect(textOf(pages[pages.length - 1])).toContain('收口')
    expect(Math.max(...pages.map(page => rowsOf(page))), 'ten terminal rows including the footer').toBeLessThanOrEqual(10)
  })

  test('a run that has only declared its goal keeps no reading row until something is measured', () => {
    const declaredOnly = lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      {
        kind: 'run_progress',
        currentPhase: 'baseline',
        status: 'running',
        steps: {
          initialization: step({
            phase: 'INIT', letter: 'A', title: '意图登记', status: 'done', reason: 'intent_ready',
            ended_at: '2026-11-18T09:59:30+00:00', summary: '吞吐提升 5.0%', metrics: { goal_throughput_pct: 5.0 },
          }),
          baseline: step({ phase: 'BASELINE', letter: 'C+D', title: '基线测量', status: 'running' }),
        },
      },
    ])
    const text = textOf(paneView(KIT, stateOf(declaredOnly), frameOf(), ACTIONS) as any)

    expect(text, 'the goal lives on the step row, not in the reading block').not.toContain('读数 目标')
    expect(text).toContain('意图登记 · 吞吐提升 5.0%')
  })

  test('every step that measured something is a row of its own, gathered under one rule', () => {
    const text = textOf(paneView(KIT, stateOf(measured), frameOf(), ACTIONS) as any)
    // 目标行只在已完步骤列表里出现一次——读数块只收实测读数（也不收环境预检）
    const goalLines = text.split('意图登记 · 目标：吞吐提升 5.0%').length - 1

    expect(text).toContain('读数 ─')
    expect(goalLines, 'the goal it declared lives on the step row, not in a row here').toBe(1)
    expect(text, 'the environment check is no reading either').not.toContain('环境预检 ·')
    expect(text).toContain('基线测量 · 吞吐 705.6 tok/s · 精度一致 100% · TTFT 1557 ms · TPOT 10.6 ms')
    expect(text, 'a row says what was measured, in the digest\'s one wording').toContain('KERNEL 调优 · 实测 +2.4%')
    expect(text, 'the step still running has nothing to say yet').not.toContain('收口 ·')
  })

  for (const { label, order, visited } of [
    { label: 'Kernel-first YAML', order: ['kernel', 'quant'], visited: ['kernel', 'quant'] },
    { label: 'Quant-first YAML', order: ['quant', 'kernel'], visited: ['quant', 'kernel'] },
    { label: 'an archive without YAML', order: null, visited: ['kernel', 'quant'] },
  ]) {
    test('readings and phase details follow ' + label, () => {
      const phases = visited.map(role => 'DOMAIN_' + role.toUpperCase())
      const state = stateOf(lines([
        {
          kind: 'run_progress', currentPhase: 'close', status: 'closed',
          steps: {
            quant: step({
              phase: 'DOMAIN_QUANT', title: 'quant tuning', status: 'done',
              metrics: { quant_baseline_accuracy_pct: 27.3 },
            }),
            kernel: step({
              phase: 'DOMAIN_KERNEL', title: 'kernel tuning', status: 'done',
              metrics: { claimed_e2e_delta_pct: 4.9 },
            }),
            close: step({ phase: 'CLOSE', title: 'closing phase', status: 'done' }),
          },
        },
        {
          kind: 'run_state', phase: 'CLOSE', stopped: 'closed',
          domainChain: { order, visited: [...phases, 'CLOSE'], completed: [...phases, 'CLOSE'] },
        },
      ]))
      const text = textOf(paneView(KIT, state, { ...frameOf(autoSkin, 40), columns: 112 }, ACTIONS) as any)
      expect(text.match(/(?:quant|kernel) tuning ·/g)).toEqual(visited.map(role => role + ' tuning ·'))
      expect(text.match(/✓ (?:(?:quant|kernel) tuning|closing phase)/g))
        .toEqual([...visited.map(role => '✓ ' + role + ' tuning'), '✓ closing phase'])
    })
  }

  test('a step that ended with numbers and no words has them said by the numbers', () => {
    const state = stateOf(lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      {
        kind: 'run_progress',
        currentPhase: 'profile',
        status: 'running',
        steps: {
          baseline: step({
            phase: 'BASELINE', letter: 'C+D', title: '基线测量', status: 'done', reason: 'baseline_ready',
            ended_at: '2026-11-18T10:05:00+00:00',
            metrics: { throughput_median: 705.6032, ttft_median_ms: 1557.15, tpot_median_ms: 10.55 },
          }),
          profile: step({ phase: 'PROFILE', letter: 'E', title: '画像采集', status: 'running' }),
        },
      },
    ]))
    const text = textOf(paneView(KIT, state, frameOf(), ACTIONS) as any)

    expect(text).toContain('基线测量 · 吞吐 705.6 tok/s · TTFT 1557 ms · TPOT 10.6 ms')
  })

  test('a run with no numbers draws no reading', () => {
    const text = textOf(paneView(KIT, stateOf(RUN_CHUNKS), frameOf(), ACTIONS) as any)

    expect(text).not.toContain('读数')
  })
})

describe('the one row above the prompt', () => {
  // The bar is drawn when the window is not: the engine's close (the person's
  // key, or an unload) is what puts it there, and the row is the pane's whole
  // account in a line -- which run, where it stands, and the way back.
  test('says where the run stands, and offers the way back to the window', () => {
    const bar = barView(KIT, stateOf(RUN_CHUNKS), autoSkin, 80, () => undefined)
    const text = textOf(bar as unknown as RenderNode)

    expect(text).toContain('tuner-test-demo')
    expect(text).toContain('show tuner')
  })

  test('is one row, whatever the run is doing', () => {
    expect(rowsOf(barView(KIT, stateOf(RUN_CHUNKS), autoSkin, 80, () => undefined) as unknown as RenderNode)).toBe(1)
  })
})

describe('the quant slot’s own block', () => {
  const lines = (rows: readonly object[]): string[] => [rows.map(row => JSON.stringify(row)).join('\n')]

  const quantStep = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
    phase: 'DOMAIN_QUANT',
    letter: 'DQ',
    title: 'DOMAIN_QUANT',
    intro: '量化 agent 调起：底座量化、逐轮适配与精度评测',
    status: 'running',
    runs: 1,
    started_at: '2026-11-28T10:00:00+00:00',
    ended_at: null,
    reason: null,
    outputs: [],
    summary: null,
    metrics: null,
    ...over,
  })

  const withQuant = (rows: readonly object[]): string[] =>
    lines([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_QUANT', outer: 'QUANT', round: 0, reason: 'quant_ready' },
      {
        kind: 'run_progress',
        currentPhase: 'quant',
        status: 'running',
        steps: {
          initialization: {
            phase: 'INIT', letter: 'A', title: 'INIT', intro: '', status: 'done', runs: 1,
            started_at: '2026-11-28T09:50:00+00:00', ended_at: '2026-11-28T09:51:00+00:00',
            reason: 'intent_ready', outputs: [], summary: '目标吞吐 +5%', metrics: { goal_throughput_pct: 5 },
          },
          quant: quantStep(),
        },
      },
      ...rows,
    ])

  test('an agent that has not written its state yet reads as waiting, not as work that finished', () => {
    const text = textOf(paneView(KIT, stateOf(withQuant([])), frameOf(), ACTIONS) as any)

    expect(text, 'the block says where it stands').toContain('DOMAIN_QUANT')
    expect(text, 'a block with no account yet is waiting, and says so').toContain('等待 agent 完成初始化')
    expect(text, 'nothing is claimed to have happened').not.toContain('⎿ prepare')
  })

  test('the account’s own stages and numbers are drawn once it arrives', () => {
    const text = textOf(paneView(KIT, stateOf(withQuant([
      {
        kind: 'quant_progress',
        invocation: 'c0-r0',
        executionStatus: 'running',
        stage: 'fp_eval',
        step: 'fp_baseline',
        message: 'FP 基线 25.76',
        attempt: 1,
        heartbeatAt: '2026-11-28T10:00:30+00:00',
        stages: [
          { id: '定目标', status: 'done', visit: 1 },
          { id: 'FP 基线', status: 'running', visit: 1 },
          { id: '执行量化', status: 'pending', visit: 0 },
        ],
        baseline: 25.76,
        best: null,
      },
    ])), frameOf(), ACTIONS) as any)

    expect(text, 'the walk comes from the agent’s own account').toContain('定目标')
    expect(text).toContain('FP 基线')
    expect(text, 'a stage it has not reached is still drawn as ahead').toContain('执行量化')
    expect(text, 'the reading says what the two numbers are').toContain('基线精度 25.8%')
    expect(text, 'the best a round has reached is not there yet').not.toContain('候选最高精度')
  })

  test('keeps measured candidate accuracy visible when quant delivery fails', () => {
    const text = textOf(paneView(KIT, stateOf(withQuant([{
      kind: 'quant_progress',
      invocation: 'c0-r0',
      executionStatus: 'failed',
      stage: 'summary',
      stages: [{ id: '收口', status: 'failed', visit: 1 }],
      baseline: 31.3131,
      best: 33.8384,
    }])), frameOf(), ACTIONS) as any)

    expect(text).toContain('基线精度 31.3% · 候选最高精度 33.8%')
    expect(text).not.toContain('优化后精度')
  })
})

describe('domain stage progress in the phase header and expanded step', () => {
  for (const [role, step, phase] of [
    ['kernel', 'kernel', 'DOMAIN_KERNEL'],
    ['quant', 'quant', 'DOMAIN_QUANT'],
    ['optix', 'hyperparam', 'DOMAIN_HYPERPARAM'],
  ] as const) {
    const names = ['接单', '定位', '基线', '分析', '交卷']
    const keys = ['intake', 'mapping', 'baseline', 'analysis', 'delivery']

    function draw(stages: string[], current: string, executionStatus: string, options: {
      legacy?: boolean
      receipt?: 'partial' | 'needs_input'
      exitAttempt?: string
      deliveryCheck?: string
      sampleCount?: number
    } = {}) {
      const state = initialState()
      const stepStatus = options.receipt === 'needs_input' ? 'blocked' : options.receipt ? 'done' : 'running'
      const outputs = options.exitAttempt ? [{
        at: '2026-12-04T14:58:54Z', kind: 'domain.collect',
        data: { status: 'failed', kernel_exit: { state: 'failed', attempt_id: options.exitAttempt } },
      }] : []
      const events: { kind: string; [key: string]: unknown }[] = [
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        { kind: 'run_phase', phase, round: 1, reason: 'domain_entered' },
        { kind: 'run_progress', currentPhase: step, status: 'running', steps: {
          [step]: { phase, title: phase, status: stepStatus, outputs, metrics: options.receipt ? { status: options.receipt } : null },
        } },
        { kind: 'agent_discovered', invocationId: ROOT, role },
        { kind: role + '_progress', invocation: 'c0-r1', executionId: 'attempt-A', executionStatus,
          deliveryCheck: options.deliveryCheck, stage: current,
          stepProgress: options.sampleCount === undefined ? null : { completed: options.sampleCount, total: 198, unit: 'samples' },
          stages: stages.map((status, i) => ({
            id: names[i], ...(options.legacy ? {} : { key: keys[i] }), status, visit: status === 'pending' ? 0 : 1,
          })) },
      ]
      for (const row of events) applyRow(state, row, 1000)
      state.openSteps.add(step)
      const view = paneView(KIT, state, { ...frameOf(autoSkin, 80), columns: 240 }, ACTIONS)
      const boxes = elementsOf(view as any, 'Box').map(box => stringsOf(box).join(''))
      const compact = boxes.find(row => row.startsWith('[Agent] ' + (role === 'optix' ? 'hyperparam' : role) + ' · '))
      expect(compact).toBeDefined()
      return { compact: compact ?? '', screen: textOf(view as any) }
    }

    if (role === 'quant') {
      test('keeps the current evaluation count in the phase header as tool output scrolls', () => {
        const stages = ['done', 'done', 'running', 'pending', 'pending']
        const withCount = draw(stages, 'fp_eval', 'running', { sampleCount: 192 })
        expect(withCount.compact).toContain('基线 ● 192/198 题')
        expect(draw(stages, 'fp_eval', 'failed', { sampleCount: 192 }).compact).not.toContain('192/198')
        expect(draw(stages, 'strategy', 'running', { sampleCount: 192 }).compact).not.toContain('192/198')
      })
    }

    test(role + ' checks earlier unreported stages when a later stage is entered', () => {
      const { compact, screen } = draw(['done', 'running', 'pending', 'running', 'pending'], 'analysis', 'running')
      for (const name of names.slice(0, 3)) {
        expect(compact).toContain(name + ' ✓')
        expect(screen).toContain('✓ ' + name)
      }
      expect(compact).toContain('分析 ●')
      expect(screen).toContain('▶ 分析')
      expect(screen).toContain('○ 交卷')
    })

    test(role + ' marks the active stage on an abnormal exit and leaves future stages pending', () => {
      for (const status of ['failed', 'interrupted', 'cancelled', 'timed_out']) {
        const { compact, screen } = draw(['done', 'interrupted', 'pending', 'interrupted', 'pending'], 'analysis', status)
        expect(compact).toContain('定位 ✓')
        expect(screen).toContain('✓ 基线')
        expect(compact).toContain('分析 ✗')
        expect(screen).toContain('✗ 分析')
        expect(screen).toContain('○ 交卷')
      }
    })

    test(role + ' checks all stages on a normal return even in an older account with missing reports', () => {
      const { compact, screen } = draw(['done', 'interrupted', 'pending', 'pending', 'pending'], '', 'completed', { legacy: true })
      for (const name of names) {
        expect(compact).toContain(name + ' ✓')
        expect(screen).toContain('✓ ' + name)
      }
    })

    test(role + ' checks earlier stages once delivery is complete, while the process is still finalizing', () => {
      const { compact, screen } = draw(['done', 'interrupted', 'pending', 'pending', 'done'], 'delivery', 'finalizing')
      for (const name of names) {
        expect(compact).toContain(name + ' ✓')
        expect(screen).toContain('✓ ' + name)
      }
    })

    test(role + ' can display a workflow delivery without a role state file', () => {
      for (const discovered of [true, false]) {
        const state = initialState()
        for (const row of [
          { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'watched' },
          { kind: 'run_phase', phase, round: 1 },
          { kind: 'run_progress', currentPhase: step, status: 'running', steps: {
            [step]: { phase, title: phase, status: 'done', roleStages: names,
              outputs: [{ kind: 'domain.collect', data: { status: 'partial' } }] },
          } },
        ]) applyRow(state, row, 1000)
        if (discovered) applyRow(state, { kind: 'agent_discovered', invocationId: ROOT, role }, 1000)
        state.openSteps.add(step)
        const screen = textOf(paneView(KIT, state, { ...frameOf(autoSkin, 80), columns: 240 }, ACTIONS) as any)
        for (const name of names) {
          if (discovered) expect(screen).toContain(name + ' ✓')
          expect(screen).toContain('✓ ' + name)
        }
        expect(screen).not.toContain('等待 agent 完成初始化')
      }
    })

    test(role + ' does not infer delivery from a phase transition and an SDK return alone', () => {
      const state = initialState()
      for (const row of [
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'watched' },
        { kind: 'run_phase', phase },
        { kind: 'run_progress', currentPhase: step, status: 'running', steps: {
          [step]: { phase, title: phase, status: 'done', reason: 'switch_domain', roleStages: names },
        } },
        { kind: 'agent_discovered', invocationId: ROOT, role },
        { kind: 'agent_completed', invocationId: ROOT, status: 'completed' },
      ]) applyRow(state, row, 1000)
      state.openSteps.add(step)
      const screen = textOf(paneView(KIT, state, { ...frameOf(autoSkin, 80), columns: 240 }, ACTIONS) as any)
      expect(screen).toContain(phase)
      for (const name of names) {
        expect(screen).not.toContain(name + ' ✓')
        expect(screen).not.toContain('✓ ' + name)
      }
    })

    test(role + ' checks all stages when workflow receives the result before the last role snapshot', () => {
      for (const receipt of ['partial', 'needs_input'] as const) {
        const { compact, screen } = draw(['done', 'interrupted', 'pending', 'running', 'pending'], 'analysis', 'running', { receipt })
        for (const name of names) {
          expect(compact).toContain(name + ' ✓')
          expect(screen).toContain('✓ ' + name)
        }
      }
    })

    if (role === 'kernel') {
      test('the supervisor can report a dead process before the role records its exit', () => {
        const stages = ['done', 'running', 'pending', 'running', 'pending']
        const failed = draw(stages, 'analysis', 'running', { exitAttempt: 'attempt-A' })
        expect(failed.compact).toContain('分析 ✗')
        expect(failed.screen).toContain('✓ 基线')
        expect(failed.screen).toContain('✗ 分析')
        expect(failed.screen).toContain('○ 交卷')

        const retry = draw(stages, 'analysis', 'running', { exitAttempt: 'previous-attempt' })
        expect(retry.compact).toContain('分析 ●')
        expect(retry.screen).toContain('▶ 分析')
        expect(retry.screen).not.toContain('✗ 分析')
      })

      test('failed delivery validation takes precedence over a normal process return', () => {
        const { compact, screen } = draw(['done', 'running', 'pending', 'pending', 'done'], 'delivery', 'completed',
          { deliveryCheck: 'failed' })
        expect(compact).toContain('交卷 ✗')
        expect(screen).toContain('✓ 分析')
        expect(screen).toContain('✗ 交卷')
      })

      test('re-entering an earlier stage keeps the progress already made', () => {
        const { compact, screen } = draw(['done', 'running', 'pending', 'done', 'pending'], 'mapping', 'running')
        expect(compact).toContain('定位 ●')
        expect(screen).toContain('▶ 定位')
        expect(screen).toContain('✓ 基线')
        expect(screen).toContain('✓ 分析')
        expect(screen).toContain('○ 交卷')
      })
    }
  }
})

describe('the run’s slot ledger on the pane', () => {
  const ledgerRow = (slots: Record<string, unknown>[]): Row => ({
    kind: 'runtime_ledger',
    slots,
    updatedAt: '2026-12-08T10:00:00+00:00',
  })

  const quantSlot = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
    slot: 'quant',
    phase: 'delivered',
    attempt: 1,
    agentStatus: 'completed',
    detail: 'agent 交卷（completed） · 提案 1 支',
    proposals: 1,
    proposalsRejected: null,
    claimedE2eDeltaPct: null,
    claimedVs: null,
    errorClass: null,
    error: null,
    workspace: 'domains/quant/c0-r1',
    updatedAt: '2026-12-02T18:07:41+00:00',
    agentProgress: {
      done: 8, total: 8, stage: 'summary', status: 'completed', message: '量化达标',
    },
    ...over,
  })

  const paneWithLedger = (slots: Record<string, unknown>[]): RenderNode => {
    const state: PaneState = initialState()
    applyRow(state, { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' } as Row)
    applyRow(state, ledgerRow(slots))

    return paneView(KIT, state, { columns: 80, rows: 30, placement: 'right', isStopArmed: false, skin: skinOf('auto') }, ACTIONS) as RenderNode
  }

  test('fallback requires a decision; a later blocked agent has its own aligned block', () => {
    const state = initialState()
    const draw = (rows = 30) => textOf(paneView(KIT, state, { ...frameOf(autoSkin, rows), columns: 126, followEnd: true }, ACTIONS) as RenderNode)
    applyRow(state, { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' })
    const quant = quantSlot({ agentStatus: 'needs_input', error: 'needs_input：缺少 agfsm。三个 Python 解释器', proposals: null })
    applyRow(state, ledgerRow([quant]))
    applyRow(state, { kind: 'run_state', phase: 'DOMAIN_KERNEL', stopped: '' })
    expect(draw()).not.toContain('原始 FP')
    applyRow(state, { kind: 'run_state', phase: 'DOMAIN_KERNEL', stopped: 'blocked', quantFallback: 'DOMAIN_KERNEL' })
    applyRow(state, ledgerRow([quantSlot({ slot: 'kernel', agentStatus: 'needs_input', error: 'NPU 被占用' }), quant]))
    for (const rows of [7, 30]) {
      const screen = draw(rows)
      expect(screen).toContain('QUANT ⚠')
      expect(screen).toContain('KERNEL ⏸')
      expect(screen).toContain('原始 FP')
      expect(screen).toContain('缺少 agfsm')
      expect(screen).toContain('NPU 被占用')
      expect(screen.indexOf('⚠ Quant Agent')).toBeLessThan(screen.indexOf('⏸ Kernel Agent'))
      expect(screen).not.toContain('三个 Python')
    }
    expect(draw()).toContain('  原因：缺少 agfsm')
    expect(draw()).toContain('  处理：已回退至原始 FP 模型，继续 Kernel 优化')
    expect(draw()).toContain('  处理：流程已暂停')
    applyRow(state, ledgerRow([quantSlot()]))
    expect(draw()).toContain('QUANT ✓')
    expect(draw()).not.toContain('原始 FP')
  })

  test('quant problems stay above agent activity while following a long run', () => {
    const state = initialState()
    applyRow(state, ledgerRow([quantSlot({ agentStatus: 'needs_input', error: '请安装依赖' })]))
    for (let i = 0; i < 30; i++) {
      applyRow(state, { kind: 'agent_discovered', invocationId: `k${i}`, role: 'kernel' })
    }
    for (const followEnd of [false, true]) {
      const text = textOf(paneView(KIT, state, { ...frameOf(autoSkin, 20), columns: 80, followEnd }, ACTIONS) as RenderNode)
      expect(text.split('运行态')).toHaveLength(2)
      expect(text.split('Quant Agent')).toHaveLength(2)
      expect(text.indexOf('请安装依赖')).toBeGreaterThan(text.indexOf('Quant Agent'))
      expect(text.indexOf('[Agent] kernel')).toBeGreaterThan(text.indexOf('请安装依赖'))
    }
  })

  test('problem markers and details follow the run’s configured domain order', () => {
    const state = initialState()
    applyRow(state, {
      kind: 'run_state', phase: 'BLOCKED', stopped: 'blocked', blockedFrom: 'DOMAIN_QUANT',
      domainChain: {
        order: ['kernel', 'quant'], active: 'DOMAIN_QUANT',
        visited: ['BASELINE', 'DOMAIN_KERNEL', 'DOMAIN_QUANT'],
        completed: ['BASELINE', 'DOMAIN_KERNEL'], failed: ['DOMAIN_KERNEL'],
      },
    })
    applyRow(state, ledgerRow([
      quantSlot({ agentStatus: 'needs_input', error: '缺少校准集' }),
      quantSlot({ slot: 'kernel', phase: 'failed', agentStatus: 'failed', error: '进程退出' }),
    ]))
    const screen = textOf(paneView(KIT, state, { ...frameOf(autoSkin, 30), columns: 126 }, ACTIONS) as RenderNode)

    expect(screen).toContain('KERNEL ✗  QUANT ⏸')
    expect(screen.match(/[✗⏸] (?:Kernel|Quant) Agent/g)).toEqual(['✗ Kernel Agent', '⏸ Quant Agent'])
  })

  test('normal outcomes without readings and voluntary skips are not alerts', () => {
    for (const agentStatus of ['completed', 'partial', 'exhausted']) {
      expect(textOf(paneWithLedger([quantSlot({ agentStatus, proposals: 0 })]))).not.toContain('运行态')
    }
    const state = initialState()
    applyRow(state, { kind: 'run_state', phase: 'DOMAIN_KERNEL', skippedDomains: ['quant'] })
    expect(textOf(paneView(KIT, state, { ...frameOf(), columns: 126 }, ACTIONS) as RenderNode)).toContain('QUANT –')
  })

  test('a failed slot keeps its error and a normal replacement clears it', () => {
    const failed = quantSlot({ slot: 'hyperparam', phase: 'failed', error: '插件进程退出（pid=555）' })
    const screen = textOf(paneWithLedger([failed]))
    expect(screen).toContain('✗ Hyperparam Agent')
    expect(screen).toContain('  原因：插件进程退出（pid=555）')
    expect(textOf(paneWithLedger([failed, quantSlot({ slot: 'hyperparam' })]))).not.toContain('运行态')
  })

  test('a run without a ledger says no 运行态 section at all', () => {
    const state: PaneState = initialState()
    applyRow(state, { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' } as Row)

    const text = stringsOf(paneView(KIT, state, { columns: 80, rows: 30, placement: 'right', isStopArmed: false, skin: skinOf('auto') }, ACTIONS) as RenderNode)

    expect(text.some(line => line.includes('运行态'))).toBe(false)
  })
})
