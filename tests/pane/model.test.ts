import { describe, expect, test } from 'claude-code/testing'

import { LineReader, chunkText, endedOf, exitOf } from '../../hooks/bridge'
import { parseTestArgs, parseWatchArgs, runDirName, split } from '../../hooks/commands'
import { agentOfPhase, agentStageOf, applyRow, countsOf, detailOf, domainWordOf, initialState, isAgentPhase, isExpanded, measuresOf, resetRun, SPINE, spineIndexOf, summaryOf, toggleExpanded, toggleStep, treeOf, type PaneState } from '../../hooks/model'
import { absoluteOf, baseNameOf, pluginRootOf } from '../../hooks/paths'
import { clip, clipBody, clipPiece, cutToWidth, widthOf, agoOf, stampOf, tailPath } from '../../hooks/text'
import { ROOT, REVIEWER_A, REVIEWER_B, OPTIMIZER, TRACE_ROWS, RUN_CHUNKS, raggedChunks } from './fixtures'
import type { Row } from '../../hooks/model'

const OPTIONS = { config: 'e2e_config.yaml' }

function stateOf(rows: readonly Row[]): PaneState {
  const state = initialState()

  for (const row of rows) {
    applyRow(state, row, 1000)
  }

  return state
}

const rowsOf = (lines: readonly string[]): Row[] =>
  lines.flatMap(line => new LineReader().push(line))

describe('an agent re-read from a better source', () => {
  test('drops what the trace said, and keeps one account of the work', () => {
    const state = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'agent_source', invocationId: ROOT, source: 'msagent-trace' },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'call_1', tool: 'mcp__s__fixture', summary: '' },
      { kind: 'tool_finished', invocationId: ROOT, toolUseId: 'call_1', result: '', output: 'redacted' },
      { kind: 'agent_text', invocationId: ROOT, text: 'from the trace' },
      { kind: 'agent_reset', invocationId: ROOT },
      { kind: 'agent_source', invocationId: ROOT, source: 'claude-transcript' },
      { kind: 'agent_text', invocationId: ROOT, text: 'from the transcript' },
    ])
    const agent = treeOf(state)[0].agent
    const lines = detailOf(agent, 20)

    expect(lines).toHaveLength(1)
    expect(lines[0].text).toBe('from the transcript')
    expect(agent.toolCount, 'the calls the trace named are gone with its rows').toBe(0)
    expect(agent.source).toBe('claude-transcript')
  })

  test('a call that comes again after the reset is drawn once, by its late id', () => {
    const state = stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'call_1', tool: 'Read', summary: 'a' },
      { kind: 'agent_reset', invocationId: ROOT },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'call_1', tool: 'Read', summary: 'a' },
      { kind: 'tool_finished', invocationId: ROOT, toolUseId: 'call_1', result: 'Read 3 lines' },
    ])
    const agent = treeOf(state)[0].agent
    const calls = detailOf(agent, 20).filter(line => line.kind === 'tool')

    expect(calls).toHaveLength(1)
    expect(calls[0].call?.status).toBe('ok')
  })
})

describe('a subagent spawn', () => {
  test('is the parent’s own `Agent(...)` call, not a second row of its own', () => {
    // The trace says both `tool_started tool=Agent` and `agent_task_started` for
    // the same spawn, under one tool_use_id. The child has its own row in the
    // tree, so a `Task(...)` line beside the call drew the delegation twice.
    const state = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'call_task', tool: 'Agent', summary: 'Nested review' },
      { kind: 'agent_task_started', invocationId: ROOT, toolUseId: 'call_task', agentType: 'test-reviewer' },
    ])
    const agent = treeOf(state)[0].agent
    const calls = detailOf(agent, 20).filter(line => line.kind === 'tool')

    expect(calls).toHaveLength(1)
    expect(calls[0].text).toContain('Agent(Nested review)')
    expect(agent.toolCount, 'the spawn is charged once').toBe(1)
  })

  test('draws no row when the trace names it without a call', () => {
    const state = stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'agent_task_started', invocationId: ROOT, toolUseId: 'call_task', agentType: 'test-reviewer' },
    ])

    expect(detailOf(treeOf(state)[0].agent, 20)).toHaveLength(0)
  })
})

describe('a growing row and its finished words', () => {
  test('a finished thinking row replaces the growing one, ids agreeing', () => {
    const state = stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'agent_partial', invocationId: ROOT, msgId: 'msg_1', blockIndex: 0, blockKind: 'thinking', text: 'let me' },
      { kind: 'agent_partial', invocationId: ROOT, msgId: 'msg_1', blockIndex: 0, blockKind: 'thinking', text: 'let me think about it' },
      { kind: 'agent_thinking', invocationId: ROOT, msgId: 'msg_1', blockIndex: 0, text: 'let me think about it, fully', durationMs: 4000 },
    ])
    const lines = detailOf(treeOf(state)[0].agent, 20)

    expect(lines).toHaveLength(1)
    expect(lines[0].kind).toBe('thinking')
    expect(lines[0].text).toBe('let me think about it, fully')
    expect(lines[0].durationMs).toBe(4000)
  })

  test('a finished thinking row replaces the growing one even when the ids disagree', () => {
    // The trace spells a message id its own way (heuristic redaction); the
    // transcript spells it out. The finished row cannot reach the growing one
    // by address, and `∴ Thinking…` beside `∴ Thought for 4s` was the result.
    const state = stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'agent_partial', invocationId: ROOT, msgId: 'msg_964acac[REDACTED]-8dfa', blockIndex: 0, blockKind: 'thinking', text: 'let me' },
      { kind: 'agent_thinking', invocationId: ROOT, msgId: 'msg_964acac1-8dfa', blockIndex: 0, text: 'let me think, fully', durationMs: 4000 },
    ])
    const lines = detailOf(treeOf(state)[0].agent, 20)

    expect(lines).toHaveLength(1)
    expect(lines[0].kind).toBe('thinking')
    expect(lines[0].text).toBe('let me think, fully')
    expect(lines[0].durationMs).toBe(4000)
  })

  test('a finished text row replaces the growing one the same way, ids disagreeing', () => {
    const state = stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'agent_partial', invocationId: ROOT, msgId: 'msg_[REDACTED]', blockIndex: 1, blockKind: 'text', text: 'I will dispatch' },
      { kind: 'agent_partial', invocationId: ROOT, msgId: 'msg_[REDACTED]', blockIndex: 0, blockKind: 'thinking', text: 'planning' },
      { kind: 'agent_text', invocationId: ROOT, msgId: 'msg_full', blockIndex: 1, text: 'I will dispatch the hotspot analysis first.' },
    ])
    const lines = detailOf(treeOf(state)[0].agent, 20)
    const texts = lines.filter(line => line.kind === 'text')
    const thinks = lines.filter(line => line.kind === 'thinking')

    expect(texts.map(line => line.text)).toEqual(['I will dispatch the hotspot analysis first.'])
    // The text row takes the text's growing half only: the thinking half is
    // still growing, and stays until its own finished words arrive.
    expect(thinks).toHaveLength(1)
    expect(thinks[0].partial).toBe(true)
  })

  test('a finished row that names no block still clears the lot', () => {
    const state = stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'agent_partial', invocationId: ROOT, msgId: 'msg_1', blockIndex: 0, blockKind: 'thinking', text: 'let me' },
      { kind: 'agent_partial', invocationId: ROOT, msgId: 'msg_1', blockIndex: 1, blockKind: 'text', text: 'I will' },
      { kind: 'agent_thinking', invocationId: ROOT, text: 'let me think, fully', durationMs: 2000 },
    ])
    const lines = detailOf(treeOf(state)[0].agent, 20)

    expect(lines).toHaveLength(1)
    expect(lines[0].kind).toBe('thinking')
  })
})

describe('the bridge line reader', () => {  test('a half line waits for the rest, and a whole one becomes a row', () => {
    const reader = new LineReader()

    expect(reader.push('{"kind":"run_started","runId":"a"}\n{"kind":"run_st')).toHaveLength(1)
    expect(reader.push('ate","phase":"CLOSE"}\n')).toEqual([
      { kind: 'run_state', phase: 'CLOSE' },
    ])
  })

  test('a line that is not JSON is counted and dropped, never drawn', () => {
    const reader = new LineReader()

    expect(reader.push('not json\n{"kind":"run_resumed"}\n')).toEqual([{ kind: 'run_resumed' }])
    expect(reader.skipped).toBe(1)
  })

  test('an object that names no kind is not a row', () => {
    const reader = new LineReader()

    expect(reader.push('{"schema":"msagent-pane/v1"}\n')).toEqual([])
    expect(reader.skipped).toBe(1)
  })

  test('rows cut at arbitrary byte boundaries still arrive whole', () => {
    const rows = new LineReader().push(raggedChunks(RUN_CHUNKS).join(''))

    expect(rows.length).toBeGreaterThan(10)
    expect(rows.map(row => row.kind)).toContain('agent_discovered')
  })

  test('a chunk is read whichever field the engine put the text in', () => {
    expect(chunkText({ stream: 'stdout', text: 'a' })).toBe('a')
    expect(chunkText({ data: 'b' })).toBe('b')
    expect(chunkText('c')).toBe('c')
    expect(chunkText(null)).toBe('')
  })

  test('an end and an exit are read without trusting one spelling', () => {
    expect(endedOf({ ended: { code: 0, signal: null } })).toEqual({ code: 0, signal: null })
    expect(exitOf({ code: 2, stdout: 'a', stderr: 'b' })).toEqual({ code: 2, stdout: 'a', stderr: 'b' })
    expect(exitOf({ exitCode: 3 })).toEqual({ code: 3, stdout: '', stderr: '' })
  })
})

describe('what the pane knows', () => {
  const state = stateOf(rowsOf(RUN_CHUNKS))

  test('five invocations, a root, and the role names it was given', () => {
    const tree = treeOf(state)

    expect(state.agents.size).toBe(4)
    expect(tree[0]?.agent.invocationId).toBe(ROOT)
    expect(tree[0]?.agent.role).toBe('test-main')
    expect(tree[0]?.depth).toBe(0)
  })

  test('two reviewers are two rows, and the nested one hangs under its own parent', () => {
    const tree = treeOf(state)
    const reviewers = tree.filter(row => row.agent.role === 'test-reviewer')

    expect(reviewers).toHaveLength(2)
    expect(reviewers.map(row => row.agent.invocationId).sort()).toEqual([REVIEWER_A, REVIEWER_B].sort())

    const nested = reviewers.find(row => row.agent.invocationId === REVIEWER_B)

    expect(nested?.depth).toBe(2, 'root → optimizer → nested reviewer')
    expect(tree.find(row => row.agent.invocationId === REVIEWER_A)?.depth).toBe(1)
    expect(tree.map(row => row.agent.invocationId)).toEqual([ROOT, REVIEWER_A, OPTIMIZER, REVIEWER_B])
    expect(tree[2]?.children).toBe(1)
  })

  test('an agent carries the stream its rows came from', () => {
    expect(state.agents.get(REVIEWER_A)?.source).toBe('claude-transcript')
    expect(stateOf(rowsOf(TRACE_ROWS)).agents.get(REVIEWER_A)?.source).toBe('msagent-trace')
  })

  test('an invocation that finished badly is not counted as done', () => {
    const failed = stateOf([
      { kind: 'agent_discovered', invocationId: 'i1', role: 'test-analyst' },
      { kind: 'agent_failed', invocationId: 'i1', status: 'failed', error: 'the session ended before the task' },
    ])
    const counts = countsOf(failed)

    expect(counts.failed).toBe(1)
    expect(counts.done).toBe(0)
    expect(failed.agents.get('i1')?.error).toBe('the session ended before the task')
  })

  test('a tool call is one line, and its result lands on that same line', () => {
    const agent = state.agents.get(REVIEWER_A)
    const call = agent?.lines[0]

    expect(agent?.toolCount).toBe(1)
    expect(agent?.runningTools).toBe(0)
    expect(agent?.lines.map(line => line.kind)).toEqual(['tool', 'text'])
    expect(call?.text).toBe('Read(kernel/c0-r1/findings.md)', 'the call reads as one row: name and aim')
    expect(call?.call).toMatchObject({ name: 'Read', arg: 'kernel/c0-r1/findings.md', status: 'ok' })
    expect(agent?.lines[1]?.text).toBe('Independent review complete for scope=main.', 'the closing words are kept')
  })

  test('a call that failed keeps its one line, marked failed', () => {
    const failed = stateOf([
      { kind: 'tool_started', invocationId: 'i1', toolUseId: 'u1', tool: 'Read', summary: 'a.md' },
      { kind: 'tool_finished', invocationId: 'i1', toolUseId: 'u1', isError: true },
    ])
    const lines = failed.agents.get('i1')?.lines ?? []

    expect(lines).toHaveLength(1)
    expect(lines[0]?.isError).toBe(true)
    expect(lines[0]?.call).toMatchObject({ id: 'u1', name: 'Read', arg: 'a.md', status: 'failed' })
  })

  test('a call keeps the body it returned, line for line, for the row it opens', () => {
    const body = stateOf([
      { kind: 'tool_started', invocationId: 'i1', toolUseId: 'u1', tool: 'Read', summary: 'a.md' },
      {
        kind: 'tool_finished',
        invocationId: 'i1',
        toolUseId: 'u1',
        result: 'Read 2 lines',
        output: 'first line\nsecond line',
      },
    ])
    const call = body.agents.get('i1')?.lines[0]?.call

    expect(call?.result, 'the one line the row answers with').toBe('Read 2 lines')
    expect(call?.output, 'the body keeps its own line breaks, not one flattened line').toBe('first line\nsecond line')
  })

  test('a result whose call was never seen still leaves one line', () => {
    const orphan = stateOf([{ kind: 'tool_finished', invocationId: 'i1', toolUseId: 'u9', tool: 'Bash' }])
    const lines = orphan.agents.get('i1')?.lines ?? []

    expect(lines).toHaveLength(1)
    expect(lines[0]?.call?.name).toBe('Bash')
    expect(lines[0]?.call?.status).toBe('ok')
  })

  test('one call is charged once, however often its id is written', () => {
    const twice = stateOf([
      { kind: 'tool_started', invocationId: 'i1', toolUseId: 'u1', tool: 'Read', summary: 'a.md' },
      { kind: 'tool_started', invocationId: 'i1', toolUseId: 'u1', tool: 'Read', summary: 'a.md' },
      { kind: 'tool_finished', invocationId: 'i1', toolUseId: 'u1' },
      { kind: 'tool_finished', invocationId: 'i1', toolUseId: 'u1' },
    ])
    const agent = twice.agents.get('i1')

    expect(agent?.toolCount).toBe(1)
    expect(agent?.runningTools).toBe(0)
    expect(agent?.lines).toHaveLength(1)
  })

  /** A state of its own: these tests press on it, and the shared one is read-only. */
  const pressable = () => stateOf(rowsOf(RUN_CHUNKS))

  test('every agent opens as it appears, not only the first', () => {
    const fresh = pressable()

    expect(isExpanded(fresh, ROOT), 'a live run grows a row at a time').toBe(true)
    expect(isExpanded(fresh, REVIEWER_A)).toBe(true)
    expect(fresh.expanded.size, 'a folded row would say nothing about the work it just started').toBe(4)
  })

  test('opening one agent does not close another', () => {
    const fresh = pressable()

    toggleExpanded(fresh, REVIEWER_A)

    expect(isExpanded(fresh, ROOT), 'what was open stays open').toBe(true)
    expect(isExpanded(fresh, REVIEWER_A), 'a row a person closed stays closed').toBe(false)

    toggleExpanded(fresh, REVIEWER_A)
    toggleExpanded(fresh, REVIEWER_B)

    expect(isExpanded(fresh, ROOT), 'the rows nobody touched are as they were').toBe(true)
    expect(isExpanded(fresh, REVIEWER_A), 'the row that was closed and opened again').toBe(true)
    expect(isExpanded(fresh, REVIEWER_B), 'the row just closed').toBe(false)
  })

  test('pressing an open agent closes it, and only it', () => {
    const fresh = pressable()

    toggleExpanded(fresh, REVIEWER_A)

    expect(isExpanded(fresh, REVIEWER_A)).toBe(false)
    expect(isExpanded(fresh, ROOT)).toBe(true)

    toggleExpanded(fresh, ROOT)

    expect(fresh.expanded.size, 'the others are still open').toBe(2)
    expect(isExpanded(fresh, ROOT)).toBe(false)
  })

  test('the activity of an agent is its own last lines, however many are open', () => {
    const reviewer = state.agents.get(REVIEWER_A)

    expect(reviewer).toBeDefined()
    expect(detailOf(reviewer ?? null, 5).map(line => line.text).slice(-1)).toEqual(['Independent review complete for scope=main.'])
    expect(detailOf(reviewer ?? null, 2).map(line => line.kind)).toEqual(['tool', 'text'])
    expect(detailOf(reviewer ?? null, 0)).toEqual([])
  })

  test('the end of the run lands on the state', () => {
    expect(state.endedReason).toBe('closed')
    expect(state.endedReportPath).toBe('/work/artifacts/plugin-runs/tuner-test-demo/final_report.md')
    expect(state.isLive).toBe(false)
    expect(state.phase).toBe('CLOSE')
    expect(state.done.succeeded).toBe(9)
    expect(summaryOf(state)).toContain('tuner-test-demo')
  })

  test('a row for an agent nobody announced still lands', () => {
    const late = stateOf([{ kind: 'tool_started', invocationId: 'z9', tool: 'Read', summary: 'a/b.md' }])

    expect(late.agents.get('z9')?.toolCount).toBe(1)
    expect(treeOf(late)).toHaveLength(1)
  })

  test('a warning and an error are kept, and capped', () => {
    const said = stateOf(
      Array.from({ length: 9 }, (_, at) => ({ kind: 'bridge_error', message: `e${at}` })),
    )

    expect(said.errors).toHaveLength(6)
    expect(said.errors[5]).toBe('e8')
  })
})

describe('a typed command line', () => {
  test('the settings are the defaults, and a flag overrides one', () => {
    // An empty line is a whole run: the config the settings name already says
    // which model it serves, so nothing has to be typed at all.
    const bare = parseTestArgs('', OPTIONS)

    expect(bare.ok && bare.value).toEqual({ model: '', config: 'e2e_config.yaml', runDir: '', args: [] })

    const said = parseTestArgs('--config conf/other.yaml', OPTIONS)

    expect(said.ok && said.value).toEqual({ model: '', config: 'conf/other.yaml', runDir: '', args: [] })
  })

  test('every other word is passed on, whole and in the order it was typed', () => {
    // The line is `tuner run`'s own: no flag on it is the plugin's to judge,
    // and no second list of them has to be kept in step with the CLI.
    const parsed = parseTestArgs('--model qwen --dataset conf/x.jsonl --max-rounds 5 --dry-run', OPTIONS)

    expect(parsed.ok && parsed.value.model).toBe('qwen')
    expect(parsed.ok && parsed.value.args).toEqual(['--dataset', 'conf/x.jsonl', '--max-rounds', '5', '--dry-run'])
  })

  test('the --flag=value spelling names the same flag', () => {
    const parsed = parseTestArgs('--model=qwen --config=/a/b.yaml', OPTIONS)

    expect(parsed.ok && parsed.value).toEqual({ model: 'qwen', config: '/a/b.yaml', runDir: '', args: [] })
  })

  test('--dry-run and -- pass through as they were typed', () => {
    const parsed = parseTestArgs('--dry-run -- --goal 5', OPTIONS)

    expect(parsed.ok && parsed.value.args).toEqual(['--dry-run', '--goal', '5'])
  })

  test('a bare -- is accepted and dropped, and the words behind it keep their order', () => {
    const parsed = parseTestArgs('--goal 5 -- --skip-domains hyperparam', OPTIONS)

    expect(parsed.ok && parsed.value.args).toEqual(['--goal', '5', '--skip-domains', 'hyperparam'])
  })

  test('a flag the plugin does not carry is passed on as it was typed, not refused', () => {
    // `tuner run --dataset` is the CLI's own flag: what the e2e config says is
    // the plugin's business, and what the line says is the run's.
    const parsed = parseTestArgs('--model qwen --dataset conf/golden_prompts.jsonl', OPTIONS)

    expect(parsed.ok).toBe(true)
    expect(parsed.ok && parsed.value.args).toEqual(['--dataset', 'conf/golden_prompts.jsonl'])
  })

  test('an unknown flag is passed on like any other word, for the run to answer', () => {
    const parsed = parseTestArgs('--wat 1', OPTIONS)

    expect(parsed.ok).toBe(true)
    expect(parsed.ok && parsed.value.args).toEqual(['--wat', '1'])
  })

  test('--run-dir is lifted for the pane to watch, and never passed on', () => {
    const parsed = parseTestArgs('--model qwen --run-dir runs/mine --dry-run', OPTIONS)

    expect(parsed.ok && parsed.value).toEqual({
      model: 'qwen',
      config: 'e2e_config.yaml',
      runDir: 'runs/mine',
      args: ['--dry-run'],
    })
  })

  test('a flag with no value is refused rather than taking the next flag', () => {
    // The one refusal: one of the three flags the plugin lifts for itself,
    // with no value behind it -- at the end of the line, before another flag,
    // or joined to an equals sign with nothing after it.
    const atEnd = parseTestArgs('--model qwen --config', OPTIONS)
    const nextFlag = parseTestArgs('--model --dry-run', OPTIONS)
    const joined = parseTestArgs('--config=', OPTIONS)
    const runDir = parseTestArgs('--goal 5 --run-dir', OPTIONS)

    expect(atEnd.ok === false && atEnd.message).toBe('--config needs a value')
    expect(nextFlag.ok).toBe(false)
    expect(nextFlag.ok === false && nextFlag.message).toBe('--model needs a value')
    expect(joined.ok === false && joined.message).toBe('--config needs a value')
    expect(runDir.ok === false && runDir.message).toBe('--run-dir needs a value')
  })

  test('a watch names one directory', () => {
    expect(parseWatchArgs('artifacts/runs/a').ok).toBe(true)
    expect(parseWatchArgs('').ok).toBe(false)
    expect(parseWatchArgs('a b').ok).toBe(false)
  })

  test('a quoted path stays one word', () => {
    expect(split('"/a b/c" d')).toEqual(['/a b/c', 'd'])
    expect(split('')).toEqual([])
  })

  test('a run directory is named after its model and the minute it started', () => {
    expect(runDirName(stampOf(0), 'Qwen3-30B-A3B')).toMatch(/^Qwen3-30B-A3B-\d{8}$/)
  })
})

describe('a pane pointed at a new run', () => {
  test('starts empty: the run before it is not this run\'s history', () => {
    const state = stateOf(rowsOf(RUN_CHUNKS))

    expect(state.agents.size).toBeGreaterThan(0)

    resetRun(state)

    expect(state.agents.size).toBe(0)
    expect(state.order).toEqual([])
    expect(state.expanded.size).toBe(0)
    expect(state.openCalls.size).toBe(0)
    expect(state.phase).toBe('')
    expect(state.reason).toBe('')
    expect(state.stopped).toBe('')
    expect(state.feed).toEqual([])
    expect(state.endedReason).toBe('')
    expect(state.errors).toEqual([])
    expect(summaryOf(state)).toContain('starting')
  })
})

describe('the control plane’s own account', () => {
  test('a task that starts is running from the moment the pane watched it start', () => {
    const state = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'task_started', taskId: 'r001-bench.golden-0006', taskKind: 'bench.golden' },
    ])

    expect(state.feed).toHaveLength(1)
    expect(state.feed[0]).toMatchObject({ what: 'task', taskId: 'r001-bench.golden-0006', isRunning: true, startedAtMs: 1000 })
  })

  test('a task that finished carries the verdict and the machine’s own duration', () => {
    const state = stateOf([
      { kind: 'task_started', taskId: 'r001-bench.golden-0006', taskKind: 'bench.golden' },
      { kind: 'task_finished', taskId: 'r001-bench.golden-0006', taskKind: 'bench.golden', status: 'succeeded', elapsedSec: 72.5 },
    ])

    expect(state.feed, 'one task, one line: the finish replaces the start it answers').toHaveLength(1)
    expect(state.feed[0]).toMatchObject({ isRunning: false, status: 'succeeded', elapsedSec: 72.5 })
  })

  test('a failed task keeps its words, and one the state no longer names has ended', () => {
    const failed = stateOf([
      { kind: 'task_started', taskId: 'r001-service.start-0005', taskKind: 'service.start' },
      {
        kind: 'task_finished',
        taskId: 'r001-service.start-0005',
        taskKind: 'service.start',
        status: 'failed',
        elapsedSec: 300,
        error: 'port 18765 already bound',
      },
    ])

    expect(failed.feed[0]).toMatchObject({ status: 'failed', error: 'port 18765 already bound' })

    const ended = stateOf([
      { kind: 'run_state', running: [{ taskId: 'r001-op.baseline-0007', taskKind: 'op.baseline' }], done: { succeeded: 0, failed: 0, other: 0 } },
      { kind: 'run_state', running: [], done: { succeeded: 0, failed: 0, other: 1 } },
    ])

    expect(ended.feed[0]).toMatchObject({ taskId: 'r001-op.baseline-0007', isRunning: false, status: 'ended' })
  })

  test('a run state the pane attached to names its running tasks, without a start to time them from', () => {
    const state = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'attached' },
      { kind: 'run_state', running: [{ taskId: 'r001-service.start-0005', taskKind: 'service.start' }], done: { succeeded: 0, failed: 0, other: 0 } },
    ])

    expect(state.feed[0]).toMatchObject({ taskId: 'r001-service.start-0005', isRunning: true, startedAtMs: 0 })
  })

  test('a running bench round carries the live count the state last said', () => {
    const state = stateOf([
      { kind: 'task_started', taskId: 'r001-bench.perf-0012', taskKind: 'bench.perf' },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        running: [{ taskId: 'r001-bench.perf-0012', taskKind: 'bench.perf', requests: 42, total: 240 }],
        done: { succeeded: 0, failed: 0, other: 0 },
      },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        running: [{ taskId: 'r001-bench.perf-0012', taskKind: 'bench.perf', requests: 43, total: 240 }],
        done: { succeeded: 0, failed: 0, other: 0 },
      },
    ])

    expect(state.feed).toHaveLength(1)
    expect(state.feed[0]).toMatchObject({ isRunning: true, requests: 43, total: 240 })
  })

  test('a state the pane attached to carries the live count of the round with it', () => {
    const state = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'attached' },
      {
        kind: 'run_state',
        phase: 'BASELINE',
        running: [{ taskId: 'r001-bench.golden-0006', taskKind: 'bench.golden', requests: 7 }],
        done: { succeeded: 0, failed: 0, other: 0 },
      },
    ])

    expect(state.feed[0]).toMatchObject({ taskId: 'r001-bench.golden-0006', requests: 7, total: null })
  })

  test('a finished bench round carries the samples it kept, not the live count it had', () => {
    const state = stateOf([
      {
        kind: 'run_state',
        phase: 'BASELINE',
        running: [{ taskId: 'r001-bench.perf-0012', taskKind: 'bench.perf', requests: 240, total: 240 }],
        done: { succeeded: 0, failed: 0, other: 0 },
      },
      {
        kind: 'task_finished',
        taskId: 'r001-bench.perf-0012',
        taskKind: 'bench.perf',
        status: 'succeeded',
        elapsedSec: 240,
        throughput: 941.2882,
        samples: 224,
        failedRequests: 3,
      },
    ])

    expect(state.feed).toHaveLength(1)
    expect(state.feed[0]).toMatchObject({
      isRunning: false,
      requests: null,
      total: null,
      samples: 224,
      failedRequests: 3,
    })
  })

  test('a phase change is a line of its own, and its reason reaches the run’s own state', () => {
    const state = stateOf([{ kind: 'run_phase', phase: 'BASELINE', round: 1, reason: 'env_ready' }])

    expect(state.reason).toBe('env_ready')
    expect(state.feed[state.feed.length - 1]).toMatchObject({ what: 'phase', phase: 'BASELINE', reason: 'env_ready' })
  })

  test('the account keeps its last lines, newest last', () => {
    const state = stateOf([
      { kind: 'task_started', taskId: 't1', taskKind: 'a' },
      ...Array.from({ length: 10 }, (_, at) => ({
        kind: 'task_finished',
        taskId: `t${at + 2}`,
        taskKind: 'a',
        status: 'succeeded',
        elapsedSec: 1,
      })),
    ])

    expect(state.feed).toHaveLength(8)
    expect(state.feed[0]).toMatchObject({ taskId: 't4' })
    expect(state.feed[state.feed.length - 1]).toMatchObject({ taskId: 't11' })
  })
})

describe('the run’s own account of its steps', () => {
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

  const said = (currentPhase: string, status: string, steps: Record<string, unknown>): Row => ({
    kind: 'run_progress',
    currentPhase,
    status,
    steps,
  })

  test('one row, whole: the steps arrive as the file wrote them, in its order', () => {
    const state = stateOf([
      said('baseline', 'running', {
        initialization: step({
          phase: 'INIT',
          letter: 'A',
          title: '意图登记',
          intro: '登记调优意图、目标与预算，校验输入齐备',
          status: 'done',
          reason: 'intent_ready',
          ended_at: '2026-11-18T09:59:30+00:00',
          summary: '目标吞吐 +30%',
          metrics: { goal_throughput_pct: 30 },
        }),
        baseline: step({
          outputs: [
            { at: '2026-11-18T10:01:00+00:00', kind: 'bench.perf', text: 'perf 第 1 轮 · 941 tok/s', data: { repeat: 1 } },
          ],
        }),
      }),
    ])

    expect(state.steps.map(step => step.key)).toEqual(['initialization', 'baseline'])
    expect(state.step?.key).toBe('baseline')
    expect(state.progressStatus).toBe('running')
    expect(state.steps[0]?.summary).toBe('目标吞吐 +30%')
    expect(state.steps[0]?.metrics).toEqual({ goal_throughput_pct: 30 })
    expect(state.steps[1]?.outputs[0]).toMatchObject({
      kind: 'bench.perf',
      text: 'perf 第 1 轮 · 941 tok/s',
      data: { repeat: 1 },
    })
  })

  test('the numbers a step ended with are kept to the ones a line can say', () => {
    const state = stateOf([
      said('baseline', 'done', {
        baseline: step({
          status: 'done',
          summary: '基线：吞吐 941 tok/s',
          metrics: { throughput_median: 941.2, top_op: 'npu_moe_gate', dropped: null, also: [1, 2] },
        }),
      }),
    ])

    expect(state.steps[0]?.metrics).toEqual({ throughput_median: 941.2, top_op: 'npu_moe_gate' })
  })

  test('a row that names a step the file does not have falls back to its last', () => {
    const state = stateOf([
      said('nowhere', 'running', {
        initialization: step({ phase: 'INIT', letter: 'A', title: '意图登记' }),
        baseline: step(),
      }),
    ])

    expect(state.step?.key, 'the file’s own order: the last step is the current one').toBe('baseline')
  })

  test('a row without a usable steps mapping leaves the account alone', () => {
    const held = stateOf([
      said('baseline', 'running', { baseline: step() }),
      { kind: 'run_progress', currentPhase: 'x', status: 'running', steps: [] },
      { kind: 'run_progress', currentPhase: 'x', status: 'running' },
    ])

    expect(held.step?.key).toBe('baseline')
    expect(held.progressStatus).toBe('running')
  })

  test('a new run drops the account of the one before it', () => {
    const state = stateOf([said('baseline', 'running', { baseline: step() })])

    resetRun(state)

    expect(state.steps).toEqual([])
    expect(state.step).toBeNull()
    expect(state.progressStatus).toBe('')
  })

  test('the one-liner says what the run is doing, in the step’s own words', () => {
    const state = stateOf([
      { kind: 'run_started', runId: 'r001', runDir: '/work/r001', source: 'started' },
      { kind: 'run_phase', phase: 'BASELINE', round: 3, reason: 'env_ready' },
      said('baseline', 'running', { baseline: step() }),
    ])

    expect(summaryOf(state)).toContain('基线测量')
  })

  test('a step the run enters opens; a fold is a person’s answer, kept across updates', () => {
    const state = initialState()

    applyRow(state, said('baseline', 'running', { baseline: step() }), 1000)

    expect(state.openSteps.has('baseline'), 'the run entered it, so it opens').toBe(true)

    toggleStep(state, 'baseline')

    expect(state.openSteps.has('baseline'), 'pressed: folded').toBe(false)

    // The file says itself again on every change -- a fold is not undone by
    // the run merely repeating where it stands.
    applyRow(state, said('baseline', 'running', { baseline: step({ outputs: [{ at: 't', kind: 'bench.perf', text: 'perf 第 2 轮' }] }) }), 2000)

    expect(state.openSteps.has('baseline'), 'the same step said again stays as it was left').toBe(false)

    const moved = stateOf([
      said('baseline', 'running', { baseline: step() }),
      said('profile', 'running', {
        baseline: step({ status: 'done', summary: '基线：吞吐 941 tok/s' }),
        profile: { phase: 'PROFILE', letter: 'E', title: '画像采集', intro: '', status: 'running', runs: 1, started_at: '', ended_at: null, reason: null, outputs: [], summary: null, metrics: null },
      }),
    ])

    expect(moved.step?.key).toBe('profile')
    expect(moved.openSteps.has('profile'), 'the step the run moved to opens').toBe(true)
    expect(moved.openSteps.has('baseline'), 'a finished step folds to its own one line').toBe(false)
  })

  test('a new run drops the account of the one before it', () => {
    const state = stateOf([said('baseline', 'running', { baseline: step() })])

    resetRun(state)

    expect(state.steps).toEqual([])
    expect(state.step).toBeNull()
    expect(state.progressStatus).toBe('')
    expect(state.openSteps.size).toBe(0)
  })
})

describe('the kernel agent’s own account', () => {
  const stage = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
    id: 'intake',
    status: 'done',
    visit: 1,
    verification: 'observed',
    ...over,
  })

  const said = (over: Record<string, unknown> = {}): Row => ({
    kind: 'kernel_progress',
    invocation: 'c0-r1',
    executionStatus: 'running',
    stage: 'optimization',
    step: 'plan',
    candidateId: 'gmm',
    bestCandidateId: null,
    message: '',
    attempt: 1,
    heartbeatAt: '2026-11-23T10:00:00+00:00',
    stages: [stage()],
    error: null,
    ...over,
  })

  test('one row, whole: the stages arrive as the runtime wrote them', () => {
    const state = stateOf([
      said({
        stages: [
          stage(),
          stage({ id: 'optimization', status: 'running', visit: 2 }),
          stage({ id: 'delivery', status: 'pending', visit: 0, verification: '' }),
        ],
        error: { type: 'ContractError', message: 'fell' },
      }),
    ])

    expect(state.kernel?.invocation).toBe('c0-r1')
    expect(state.kernel?.executionStatus).toBe('running')
    expect(state.kernel?.stage).toBe('optimization')
    expect(state.kernel?.step).toBe('plan')
    expect(state.kernel?.candidateId).toBe('gmm')
    expect(state.kernel?.heartbeatAt).toBe('2026-11-23T10:00:00+00:00')
    expect(state.kernel?.stages.map(stage => stage.id)).toEqual(['intake', 'optimization', 'delivery'])
    expect(state.kernel?.stages[1]).toMatchObject({ status: 'running', visit: 2 })
    expect(state.kernel?.error).toBe('ContractError: fell')
  })

  test('a row without a usable stages list leaves the account alone', () => {
    const state = stateOf([said(), { kind: 'kernel_progress', stages: [] }, { kind: 'kernel_progress' }])

    expect(state.kernel?.invocation).toBe('c0-r1')
  })

  test('a new run drops the account of the one before it', () => {
    const state = stateOf([said()])

    resetRun(state)

    expect(state.kernel).toBeNull()
  })
})

describe('the run’s spine and its measures', () => {
  test('a run state carries the measure counts and the slot’s own number', () => {
    const state = stateOf([
      {
        kind: 'run_state',
        phase: 'BASELINE',
        outer: 'PRELUDE',
        bench: { perf: 2, perfTotal: 5, golden: 3, goldenTotal: 3 },
        profile: { collected: 0, parsed: 0, loads: 0 },
        kernel: { invocationNo: 1, macroCycle: 0 },
      },
    ])

    expect(state.spine).toBe(SPINE.indexOf('BASELINE'))
    expect(state.progress).toEqual({
      perf: 2,
      perfTotal: 5,
      golden: 3,
      goldenTotal: 3,
      collected: 0,
      parsed: 0,
      loads: 0,
    })
    expect(state.kernelNo).toBe(1)
  })

  test('the spine walks the phases, and stands still where the run is stopped', () => {
    const walked = stateOf([
      { kind: 'run_phase', phase: 'INIT', round: 1 },
      { kind: 'run_phase', phase: 'PREFLIGHT', round: 1 },
      { kind: 'run_phase', phase: 'BASELINE', round: 1 },
      { kind: 'run_phase', phase: 'DOMAIN_KERNEL', round: 1 },
      { kind: 'run_phase', phase: 'BLOCKED', round: 1 },
    ])

    expect(walked.spine).toBe(SPINE.indexOf('KERNEL'), 'DOMAIN_KERNEL is the kernel slot\'s own phase in the domain chain')

    const legacy = stateOf([{ kind: 'run_phase', phase: 'E_PRIME_REPROFILE', round: 1 }])

    expect(legacy.spine).toBe(SPINE.indexOf('KERNEL'), 'a run directory from before the refactor still sits in the slot')

    // PROFILE is retired in the engine (BASELINE hands straight to the kernel
    // slot); a legacy run watched in it holds wherever it last stood.
    const legacyProfile = stateOf([
      { kind: 'run_phase', phase: 'BASELINE', round: 1 },
      { kind: 'run_phase', phase: 'PROFILE', round: 1 },
    ])

    expect(legacyProfile.spine).toBe(SPINE.indexOf('BASELINE'), 'the retired phase moves nothing on the spine')

    const unblocked = stateOf([
      { kind: 'run_phase', phase: 'BASELINE', round: 1 },
      { kind: 'run_phase', phase: 'BLOCKED', round: 1 },
      { kind: 'run_phase', phase: 'BASELINE', round: 1 },
    ])

    expect(unblocked.spine).toBe(SPINE.indexOf('BASELINE'), 'a BLOCKED round-trip keeps where the run stood')

    const domain = stateOf([{ kind: 'run_phase', phase: 'DOMAIN_HYPERPARAM', round: 2 }])

    expect(domain.spine).toBe(SPINE.indexOf('HYPERPARAM'), 'a domain past kernel stands in a slot of its own')

    const back = stateOf([
      { kind: 'run_phase', phase: 'DOMAIN_HYPERPARAM', round: 2 },
      { kind: 'run_phase', phase: 'BLOCKED', round: 2 },
    ])

    expect(back.spine).toBe(SPINE.indexOf('HYPERPARAM'), 'a stop keeps the slot the chain stood in')

    const reloop = stateOf([
      { kind: 'run_phase', phase: 'DOMAIN_HYPERPARAM', round: 2 },
      { kind: 'run_phase', phase: 'DOMAIN_KERNEL', round: 3 },
    ])

    expect(reloop.spine).toBe(SPINE.indexOf('KERNEL'), 'a macro cycle back to kernel stands in the kernel slot again')
  })

  test('a finished measure carries the numbers the machine read', () => {
    const state = stateOf([
      { kind: 'task_started', taskId: 'r001-bench.perf-0004', taskKind: 'bench.perf' },
      {
        kind: 'task_finished',
        taskId: 'r001-bench.perf-0004',
        taskKind: 'bench.perf',
        status: 'succeeded',
        elapsedSec: 240,
        repeat: 2,
        throughput: 941.2882,
      },
      { kind: 'task_started', taskId: 'r003-profile.collect-0011', taskKind: 'profile.collect' },
      {
        kind: 'task_finished',
        taskId: 'r003-profile.collect-0011',
        taskKind: 'profile.collect',
        status: 'succeeded',
        load: 'decode_128',
      },
    ])

    expect(state.feed[0]).toMatchObject({ repeat: 2, throughput: 941.2882, load: '' })
    expect(state.feed[1]).toMatchObject({ load: 'decode_128', throughput: null })
  })

  test('a task the state names without a measure says none', () => {
    const state = stateOf([
      { kind: 'run_state', running: [{ taskId: 'r001-env.check-0002', taskKind: 'env.check' }], done: { succeeded: 0, failed: 0, other: 0 } },
    ])

    expect(state.feed[0]).toMatchObject({ repeat: null, throughput: null, load: '' })
  })

  test('a kernel brief hands the pane the number of the call it made', () => {
    const state = stateOf([{ kind: 'run_kernel', workspace: '/w', invocationNo: 2, macroCycle: 1 }])

    expect(state.kernelNo).toBe(2)
  })

  test('a phase off the spine moves nothing on it', () => {
    expect(spineIndexOf('CLOSE')).toBe(SPINE.indexOf('CLOSE'), 'the end is a slot of its own, drawn last')
    expect(spineIndexOf('BLOCKED')).toBeNull('a stop keeps wherever the run was')
    expect(spineIndexOf('')).toBeNull()
    expect(spineIndexOf('PROFILE')).toBeNull('the retired phase moves nothing on it')
    expect(spineIndexOf('DOMAIN_KERNEL')).toBe(SPINE.indexOf('KERNEL'))
    expect(spineIndexOf('DOMAIN_HYPERPARAM')).toBe(SPINE.indexOf('HYPERPARAM'))
    expect(spineIndexOf('DOMAIN_QUANT'), 'the chain walks quant first, before the kernel slot').toBe(SPINE.indexOf('QUANT'))
    expect(SPINE.indexOf('QUANT'), 'quant stands between the baseline and the kernel').toBe(SPINE.indexOf('BASELINE') + 1)
    expect(spineIndexOf('DOMAIN_MEMORY'), 'a domain the pane has not been told about claims no slot').toBeNull()
  })

  test('a run state without the counts keeps whatever the pane already had', () => {
    const state = stateOf([
      {
        kind: 'run_state',
        phase: 'BASELINE',
        bench: { perf: 1, perfTotal: 5, golden: 0, goldenTotal: 3 },
        profile: { collected: 0, parsed: 0, loads: 0 },
      },
      { kind: 'run_state', phase: 'BASELINE' },
    ])

    expect(state.progress?.perf).toBe(1, 'a run older than the counts does not zero the line')
  })
})

describe('the closing words, said once', () => {
  test('the result file\'s copy gives way to the transcript\'s own words', () => {
    // An attach that read no history hears the completion before the
    // transcript's own last message: the result file's redacted copy stands in
    // until the real words arrive, and then it is the real words alone.
    const state = stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-analyst' },
      { kind: 'agent_completed', invocationId: ROOT, status: 'completed', finalText: '已调用工具，run_[redacted]。' },
      { kind: 'agent_text', invocationId: ROOT, text: '已调用本角色的 get_analyst_fixture 工具，读取了 skill。' },
    ])
    const lines = detailOf(state.agents.get(ROOT) ?? null, 10)

    expect(lines).toHaveLength(1)
    expect(lines[0]?.text).toContain('get_analyst_fixture')
    expect(lines[0]?.text).not.toContain('[redacted]')
    expect(state.agents.get(ROOT)?.lastLine).not.toContain('[redacted]')
  })

  test('the transcript\'s own words are not said twice by a later completion', () => {
    const state = stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-analyst' },
      { kind: 'agent_text', invocationId: ROOT, text: 'the closing words, from the transcript' },
      { kind: 'agent_completed', invocationId: ROOT, status: 'completed', finalText: 'the closing words, from the transcript' },
    ])
    const lines = detailOf(state.agents.get(ROOT) ?? null, 10)

    expect(lines.filter(line => line.kind === 'text')).toHaveLength(1)
  })
})

describe('the width of what a row holds', () => {
  test('a CJK sentence is measured in columns, not characters', () => {
    expect(widthOf('a')).toBe(1)
    expect(widthOf('中')).toBe(2)
    expect(widthOf('中文a')).toBe(5)
    expect(widthOf('⏺ 中')).toBe(4)
  })

  test('a line is cut at columns, with the ellipsis inside the room', () => {
    expect(clip('中文四字', 5)).toBe('中文…')
    expect(clip('中文四字', 4)).toBe('中…')
    expect(clip('abcdef', 4)).toBe('abc…')
    expect(widthOf(clip('中文四字中文四字', 11))).toBeLessThanOrEqual(11)
    expect(clipPiece('  中文四字', 7)).toBe('  中文…')
  })

  test('a word wider than the room is broken at the column, not the character', () => {
    expect(cutToWidth('中文四字', 5)).toEqual({ head: '中文', tail: '四字' })
    expect(cutToWidth('中文四字', 1)).toEqual({ head: '中', tail: '文四字' })
    expect(widthOf(cutToWidth('中中中中中中', 7).head)).toBeLessThanOrEqual(7)
  })

  test('a body cut at its limit keeps whole characters, never half an emoji', () => {
    const kept = clipBody('\u{1F600}'.repeat(50), 22)
    const chars = [...kept]

    // A cut counted in UTF-16 units lands inside a surrogate pair at an odd
    // limit: the tail of the pane then holds half a character no tree can name.
    expect(chars).toHaveLength(22)
    expect(chars.at(-1)).toBe('…')
    expect(chars.slice(0, -1).every(char => char === '\u{1F600}')).toBe(true)
  })
})

describe('paths and one-line text', () => {
  test('the plugin folder is read off the module URL, spaces and all', () => {
    expect(pluginRootOf('file:///Users/a%20b/plugins/msagent-tuner/hooks/register.ts')).toBe('/Users/a b/plugins/msagent-tuner')
    expect(pluginRootOf('file:///C:/Users/x/p/hooks/register.ts')).toBe('C:/Users/x/p')
  })

  test('a typed path is absolute, and a bare word is relative to the session', () => {
    expect(absoluteOf('/work', 'artifacts/runs/a')).toBe('/work/artifacts/runs/a')
    expect(absoluteOf('/work', '/tmp/a')).toBe('/tmp/a')
    expect(absoluteOf('/work', '')).toBe('/work')
    expect(baseNameOf('/work/artifacts/runs/a')).toBe('a')
  })

  test('a line is flattened and cut, and a long path keeps its last two parts', () => {
    expect(clip('a\n  b\tc', 10)).toBe('a b c')
    expect(clip('abcdef', 4)).toBe('abc…')
    expect(clip('abc', 0)).toBe('')
    expect(tailPath('/work/artifacts/runs/a')).toBe('runs/a')
    expect(agoOf(65_000)).toBe('1m05s')
  })
})

describe('where an agent stands in its own work', () => {
  test('the phases a domain agent runs, and the word each slot goes by', () => {
    expect(isAgentPhase('DOMAIN_KERNEL')).toBe(true)
    expect(isAgentPhase('E_PRIME_REPROFILE')).toBe(true)
    expect(isAgentPhase('DOMAIN_HYPERPARAM')).toBe(true)
    expect(isAgentPhase('BASELINE')).toBe(false)
    expect(isAgentPhase('')).toBe(false)
    expect(domainWordOf('DOMAIN_KERNEL')).toBe('kernel')
    expect(domainWordOf('E_PRIME_REPROFILE')).toBe('kernel')
    expect(domainWordOf('DOMAIN_HYPERPARAM')).toBe('hyperparam')
  })

  test('the agent the phase’s slot runs, out of the pane’s own tree', () => {
    const state = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_KERNEL', outer: 'KERNEL', round: 1, reason: 'agent_done' },
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'agent_discovered', invocationId: REVIEWER_A, role: 'kernel', parentInvocationId: ROOT },
    ])

    expect(agentOfPhase(state)?.role, 'the root whose role names the domain').toBe('kernel')

    const bare = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_KERNEL', outer: 'KERNEL', round: 1, reason: 'agent_done' },
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
    ])

    expect(agentOfPhase(bare)?.role, 'no role names the domain: the root still working').toBe('test-main')
    expect(agentOfPhase(stateOf([{ kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' }])), 'a phase no agent runs has no agent').toBeNull()

    const optix = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_phase', phase: 'DOMAIN_HYPERPARAM', outer: 'HYPERPARAM', round: 1, reason: 'agent_done' },
      { kind: 'agent_discovered', invocationId: ROOT, role: 'test-main' },
      { kind: 'agent_discovered', invocationId: 'optix-id', role: 'optix', parentInvocationId: ROOT },
    ])

    expect(agentOfPhase(optix)?.role, 'a slot\'s agent may register under its own name').toBe('optix')
  })

  test('the phase header follows the newest live invocation of a reentered role', () => {
    const state = stateOf([
      { kind: 'run_phase', phase: 'DOMAIN_HYPERPARAM', round: 3 },
      { kind: 'agent_discovered', invocationId: 'first', role: 'optix' },
      { kind: 'agent_failed', invocationId: 'first' },
      { kind: 'agent_discovered', invocationId: 'retry', role: 'optix' },
      { kind: 'agent_discovered', invocationId: 'reentry', role: 'hyperparam' },
    ])

    expect(agentOfPhase(state)?.invocationId).toBe('reentry')
    applyRow(state, { kind: 'agent_completed', invocationId: 'reentry' })
    expect(agentOfPhase(state)?.invocationId).toBe('retry')
    applyRow(state, { kind: 'agent_completed', invocationId: 'retry' })
    expect(agentOfPhase(state)?.invocationId).toBe('reentry')
  })

  test('every agent without an account of its own reads by the domain contract\'s arc', () => {
    const stageOf = (role: string, rows: readonly object[]) =>
      agentStageOf(treeOf(stateOf([
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        { kind: 'agent_discovered', invocationId: ROOT, role },
        ...rows,
      ]))[0].agent)

    const delegated = stageOf('profile-agent', [
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Bash', summary: 'msprof --application=serve.py' },
      { kind: 'tool_finished', invocationId: ROOT, toolUseId: 'u1' },
    ])

    expect(
      delegated.words,
      'a subagent the phase delegated to keeps no walk of its own: the head reads the phase\'s agent only',
    ).toEqual(['预检', '准备', '实测', '交卷'])

    // The hyperparam agent (optix) used to be the example of a role the pane
    // had not met; PR #48 gave it a role state of its own, so a role that
    // truly keeps no account (a domain slot the pane was never told about)
    // now walks the domain contract's arc.
    const preparing = stageOf('memory', [
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Bash', summary: 'python -m domain_agents.memory.prepare --brief handoff.json' },
      { kind: 'tool_finished', invocationId: ROOT, toolUseId: 'u1' },
    ])

    expect(preparing.words, 'a role the pane has not met reads by the domain contract\'s arc').toEqual(['预检', '准备', '实测', '交卷'])
    expect(preparing.at).toBe(1)

    const rounding = stageOf('memory', [
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u2', tool: 'Bash', summary: 'python -m domain_agents.memory.bench --brief handoff.json --round 1' },
    ])

    expect(rounding.at, 'a bench round is a measurement').toBe(2)

    const delivering = stageOf('memory', [
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u3', tool: 'Bash', summary: 'python -m domain_agents.memory.deliver --brief handoff.json' },
    ])

    expect(delivering.at, 'the delivery hands the work over').toBe(3)
  })

  test('the kernel reads its own account, and a role without one reads its calls', () => {
    const stage = (over: Record<string, unknown> = {}): Record<string, unknown> => ({
      id: 'intake', status: 'done', visit: 1, verification: 'observed', ...over,
    })

    const sevenStages = [
      stage(),
      stage({ id: 'source_mapping', status: 'done', visit: 1 }),
      stage({ id: 'baseline', status: 'done', visit: 1 }),
      stage({ id: 'analysis', status: 'running', visit: 1 }),
      stage({ id: 'optimization', status: 'pending', visit: 0, verification: '' }),
      stage({ id: 'e2e_self_test', status: 'pending', visit: 0, verification: '' }),
      stage({ id: 'delivery', status: 'pending', visit: 0, verification: '' }),
    ]

    const said = (over: Record<string, unknown> = {}): Row => ({
      kind: 'kernel_progress',
      invocation: 'c0-r1', executionStatus: 'running',
      stage: 'analysis', step: 'plan', candidateId: 'gmm', bestCandidateId: null,
      message: 'measuring the candidate', attempt: 1,
      heartbeatAt: '2026-11-18T10:00:00+00:00',
      stages: sevenStages, error: null, ...over,
    })

    const of = (kernel: Row | null, rows: readonly object[] = []) => {
      const state = stateOf([
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        { kind: 'agent_discovered', invocationId: ROOT, role: 'kernel' },
        ...(kernel === null ? rows : [...rows, kernel]),
      ])

      return agentStageOf(treeOf(state)[0].agent, state.kernel)
    }

    const withAccount = of(said())

    expect(withAccount.words, 'the words are the account\'s stages').toEqual([
      'intake', 'source_mapping', 'baseline', 'analysis', 'optimization', 'e2e_self_test', 'delivery',
    ])
    expect(withAccount.at, 'the reading stands on the stage the account says is running').toBe(3)
    expect(withAccount.done).toEqual([true, true, true, false, false, false, false])
    expect(withAccount.live, 'the live tail is the account\'s own words, not the tool stream').toBe(
      'plan · measuring the candidate',
    )

    const fallen = of(said({
      executionStatus: 'failed',
      error: { type: 'ContractError', message: 'fell during analysis' },
      stages: [
        stage(),
        stage({ id: 'source_mapping', status: 'done', visit: 1 }),
        stage({ id: 'baseline', status: 'done', visit: 1 }),
        stage({ id: 'analysis', status: 'failed', visit: 1 }),
        stage({ id: 'optimization', status: 'pending', visit: 0 }),
        stage({ id: 'e2e_self_test', status: 'pending', visit: 0 }),
        stage({ id: 'delivery', status: 'pending', visit: 0 }),
      ],
    }))

    expect(fallen.at, 'the reading stands where the account says it fell').toBe(3)
    expect(fallen.failed).toBe(true)

    const finished = of(said({ executionStatus: 'completed' }), [
      { kind: 'agent_completed', invocationId: ROOT, status: 'completed', finalText: 'submitted' },
    ])

    expect(finished.done, 'the whole walk is behind a finished agent').toEqual([
      true, true, true, true, true, true, true,
    ])

    const without = of(null, [
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Bash', summary: 'python session.py run --label c2' },
    ])

    expect(without.words, 'no account, no guessed walk').toEqual([])
    expect(without.done).toEqual([])
    expect(without.live, 'the live tail still says what runs now').toContain('Bash(python session.py run --label c2)')
  })

  test('the reading walks the calls and never goes backward, for a role without an account', () => {
    const of = (rows: readonly object[]) => {
      const state = stateOf([
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        { kind: 'agent_discovered', invocationId: ROOT, role: 'memory' },
        ...rows,
      ])

      return agentStageOf(treeOf(state)[0].agent)
    }

    expect(of([]).at, 'nothing said: the reading stands at the start').toBe(0)
    expect(of([]).live).toBe('')
    expect(of([]).done).toEqual([false, false, false, false])

    const prepared = of([
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Bash', summary: 'python -m domain_agents.memory.prepare --brief handoff.json' },
      { kind: 'tool_finished', invocationId: ROOT, toolUseId: 'u1' },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u2', tool: 'Read', summary: 'the brief back' },
      { kind: 'tool_finished', invocationId: ROOT, toolUseId: 'u2' },
    ])

    expect(prepared.at, 'a call that names no stage keeps the reading where it is').toBe(1)
    expect(prepared.done).toEqual([true, false, false, false])

    const measured = of([
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Bash', summary: 'python -m domain_agents.memory.prepare --brief handoff.json' },
      { kind: 'tool_finished', invocationId: ROOT, toolUseId: 'u1' },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u2', tool: 'Bash', summary: 'python session.py run --label c2' },
    ])

    expect(measured.at).toBe(2)
    expect(measured.running).toBe(true)
    expect(measured.live, 'the live tail says what is running now').toContain('Bash(python session.py run --label c2)')
  })

  test('a finished agent has the whole walk behind it, a failed one marks where it fell', () => {
    const done = agentStageOf(treeOf(stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'memory' },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Bash', summary: 'python -m domain_agents.memory.prepare --brief handoff.json' },
      { kind: 'tool_finished', invocationId: ROOT, toolUseId: 'u1' },
      { kind: 'agent_completed', invocationId: ROOT, status: 'completed', finalText: 'submitted' },
    ]))[0].agent)

    expect(done.done).toEqual([true, true, true, true])
    expect(done.running).toBe(false)

    const failed = agentStageOf(treeOf(stateOf([
      { kind: 'agent_discovered', invocationId: ROOT, role: 'memory' },
      { kind: 'tool_started', invocationId: ROOT, toolUseId: 'u1', tool: 'Bash', summary: 'python session.py run --label c2' },
      { kind: 'tool_finished', invocationId: ROOT, toolUseId: 'u1' },
      { kind: 'agent_failed', invocationId: ROOT, status: 'failed', finalText: 'the bench refused' },
    ]))[0].agent)

    expect(failed.failed).toBe(true)
    expect(failed.at).toBe(2)
  })
})

describe('the run’s own numbers', () => {
  const step = (over: Record<string, unknown>): Record<string, unknown> => ({
    phase: 'INIT', letter: 'A', title: '意图登记', intro: '', status: 'done', runs: 1,
    started_at: '2026-11-18T10:00:00+00:00', ended_at: '2026-11-18T10:01:00+00:00',
    reason: 'intent_ready', outputs: [], summary: null, metrics: null,
    ...over,
  })

  const withSteps = (steps: Record<string, Record<string, unknown>>): PaneState =>
    stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      { kind: 'run_progress', currentPhase: 'close', status: 'running', steps },
    ])

  test('the reading carries the optimized build\'s own reading once the kernel measured it', () => {
    const measures = measuresOf(withSteps({
      initialization: step({ summary: '吞吐提升 5.0%', metrics: { goal_throughput_pct: 5.0 } }),
      baseline: step({
        phase: 'BASELINE', letter: 'C+D', title: '基线测量', reason: 'baseline_ready',
        summary: '基线：吞吐 709.4 tok/s · TTFT 1536.1 ms · TPOT 10.55 ms',
        metrics: { throughput_median: 709.3897 },
      }),
      kernel: step({
        phase: 'DOMAIN_KERNEL', letter: 'E′', title: 'KERNEL 调优', reason: 'agent_done',
        summary: '吞吐 720.42 tok/s · 吞吐增量 +2.66% · TTFT 1495.6 ms · TPOT 10.2 ms',
        metrics: { status: 'completed', proposals: 1, measured_throughput_median: 720.42, measured_ttft_ms: 1495.6, measured_tpot_ms: 10.2, claimed_e2e_delta_pct: 2.66 },
      }),
    }))

    expect(measures.rows.map(row => row.key)).toEqual(['baseline', 'kernel'])
    expect(
      measures.rows[1].text,
      'a row is the digest of what was measured, not the control plane\'s sentence for the step',
    ).toBe('吞吐 720.4 tok/s · 吞吐增量 +2.7% · TTFT 1496 ms · TPOT 10.2 ms')
  })

  test('an agent step that measured nothing says 无结果, and the process words stay on the step rows', () => {
    const measures = measuresOf(withSteps({
      baseline: step({
        phase: 'BASELINE', letter: 'C+D', title: '基线测量', reason: 'baseline_ready',
        summary: '基线：吞吐 709.4 tok/s',
        metrics: { throughput_median: 709.3897 },
      }),
      kernel: step({
        phase: 'DOMAIN_KERNEL', letter: 'E′', title: 'KERNEL 调优', reason: 'agent_done',
        summary: '优化后 720.42 tok/s · 声明增量 +2.66% · （c0-r1）',
        metrics: { measured_throughput_median: 720.42, claimed_e2e_delta_pct: 2.66 },
      }),
      hyperparam: step({
        phase: 'DOMAIN_HYPERPARAM', letter: 'H', title: 'HYPERPARAM 调优', reason: 'switch_domain',
        summary: 'hyperparam 域尚未交卷（无 result.json）',
        metrics: {},
      }),
      close: step({ phase: 'CLOSE', letter: 'Z/Y', title: '收口', reason: 'closed', summary: '终报已生成', metrics: {} }),
    }))

    // The block is where a person reads what each agent's slot came to: a slot
    // that handed over a proposal but measured nothing, a domain that never
    // delivered -- both are agent slots, and both say 无结果 rather than the
    // process words, which stay on the step rows; a close that filed its
    // report is no agent either.
    expect(measures.rows.map(row => row.key)).toEqual(['baseline', 'kernel', 'hyperparam'])
    expect(measures.rows[2]).toEqual({ key: 'hyperparam', label: 'HYPERPARAM 调优', text: '无结果' })
  })

  test('an exhausted kernel with no proposal is a row too, saying it produced nothing', () => {
    const measures = measuresOf(withSteps({
      baseline: step({
        phase: 'BASELINE', letter: 'C+D', title: '基线测量', reason: 'baseline_ready',
        summary: '基线：吞吐 797.242 tok/s · TTFT 1524 ms · TPOT 10.15 ms',
        metrics: { throughput_median: 797.242, ttft_median_ms: 1524, tpot_median_ms: 10.15, golden_consistency: 1.0 },
      }),
      kernel: step({
        phase: 'DOMAIN_KERNEL', letter: 'E′', title: 'KERNEL 调优', reason: 'agent_done',
        summary: 'agent exhausted · 提案 0 支 · （c0-r1）',
        metrics: { status: 'exhausted', proposals: 0 },
      }),
    }))

    expect(measures.rows[1]).toEqual({ key: 'kernel', label: 'KERNEL 调优', text: '无结果' })
  })

  test('a step that ended with nothing to say is not a row', () => {
    const measures = measuresOf(withSteps({
      initialization: step({}),
      baseline: step({ phase: 'BASELINE', letter: 'C+D', title: '基线测量', metrics: { throughput_median: 941.2 } }),
      close: step({ phase: 'CLOSE', letter: 'Z/Y', title: '收口', status: 'running' }),
    }))

    expect(measures.rows.map(row => row.key)).toEqual(['baseline'])
    expect(measures.rows[0]).toEqual({ key: 'baseline', label: '基线测量', text: '吞吐 941.2 tok/s' })
  })

  test('the block keeps only what the run measured, not the goal it declared or the environment it checked', () => {
    const measures = measuresOf(withSteps({
      initialization: step({ summary: '吞吐提升 5.0%', metrics: { goal_throughput_pct: 5.0 } }),
      preflight: step({ phase: 'PREFLIGHT', letter: 'B', title: '环境预检', summary: '环境就绪：Qwen3-0.6B · 端口 8008' }),
      baseline: step({
        phase: 'BASELINE', letter: 'C+D', title: '基线测量', status: 'done',
        summary: '基线：吞吐 705.6 tok/s', metrics: { throughput_median: 705.6 },
      }),
    }))

    expect(measures.rows.map(row => row.key)).toEqual(['baseline'])
  })

  test('a blocked step keeps its conclusion, and a run with no steps has no numbers', () => {
    const blocked = measuresOf(withSteps({
      kernel: step({
        phase: 'E_PRIME_REPROFILE', letter: 'E′', title: 'KERNEL 调优', status: 'blocked', reason: 'pingpong_blocked',
        summary: 'KERNEL agent 尚未交卷',
      }),
    }))

    expect(blocked.rows.map(row => row.text)).toEqual(['KERNEL agent 尚未交卷'])

    expect(measuresOf(stateOf([{ kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' }])).rows).toEqual([])
  })

  test('the quant slot’s reading is its own protocol’s two numbers, said while it works', () => {
    const quant = (baseline: number | null, best: number | null, status = 'running'): PaneState =>
      stateOf([
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        {
          kind: 'run_progress',
          currentPhase: 'quant',
          status: 'running',
          steps: {
            quant: step({
              phase: 'DOMAIN_QUANT', letter: 'DQ', title: 'DOMAIN_QUANT', status,
              reason: status === 'running' ? null : 'switch_domain', summary: null, metrics: null,
            }),
          },
        },
        {
          kind: 'quant_progress',
          invocation: 'c0-r1',
          executionStatus: 'running',
          stage: 'fp_eval',
          step: 'fp_baseline',
          message: 'FP 基线 25.76',
          attempt: 1,
          heartbeatAt: '2026-11-28T10:00:00+00:00',
          stages: [{ id: '定目标', status: 'done', visit: 1 }],
          baseline,
          best,
        },
      ])

    expect(
      measuresOf(quant(25.76, 25.42)).rows,
      'a slot that is still working already has its numbers to read',
    ).toEqual([{ key: 'quant', label: 'DOMAIN_QUANT', text: '基线精度 25.8% · 候选最高精度 25.4%' }])

    expect(
      measuresOf(quant(25.76, null)).rows.map(row => row.text),
      'the baseline exists before a round has been scored',
    ).toEqual(['基线精度 25.8%'])

    expect(
      measuresOf(quant(null, null)).rows,
      'an account with no number yet is no reading -- and the slot is still running it',
    ).toEqual([])

    expect(
      measuresOf(quant(null, null, 'done')).rows.map(row => row.text),
      'a finished slot that measured nothing says so, like any other agent slot',
    ).toEqual(['无结果'])
  })

  test('a reloaded quant slot reads the two numbers its close wrote into the step', () => {
    // 重放面：quant 的 workspace 可能已被退役/清掉，看板拿不到 quant_progress，
    // 但收口那一刻出口读数已把两个精度数写进该步的 metrics。两个数在盘上就
    // 必须还读得出来——重放的行不能比实时看的行少东西。
    const reloaded = (metrics: Record<string, number | string>): PaneState =>
      stateOf([
        { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
        {
          kind: 'run_progress',
          currentPhase: 'kernel',
          status: 'running',
          steps: {
            quant: step({
              phase: 'DOMAIN_QUANT', letter: 'DQ', title: 'DOMAIN_QUANT', status: 'done',
              reason: 'switch_domain', summary: '基线精度 25.76% · 优化后精度 25.42%',
              metrics,
            }),
          },
        },
      ])

    expect(
      measuresOf(reloaded({ quant_baseline_accuracy_pct: 25.76, quant_best_accuracy_pct: 25.42 })).rows,
    ).toEqual([{ key: 'quant', label: 'DOMAIN_QUANT', text: '基线精度 25.8% · 候选最高精度 25.4%' }])

    // 字符串形态（读的是 JSON 原值，不假定数字类型）
    expect(measuresOf(reloaded({ quant_baseline_accuracy_pct: '25.76' })).rows.map(row => row.text)).toEqual([
      '基线精度 25.8%',
    ])

    // 没有这两个键就等于没有读数（别的 metric 不冒充精度）；交卷了却无数=无结果
    expect(measuresOf(reloaded({ status: 'completed' })).rows.map(row => row.text)).toEqual(['无结果'])
  })
})

describe('the run’s slot ledger', () => {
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
    agentProgress: null,
    ...over,
  })

  test('one row, whole: the slots arrive as the bridge sorted them', () => {
    const state = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      ledgerRow([quantSlot(), quantSlot({ slot: 'kernel', phase: 'running', detail: '已发车（pid=641011）', proposals: null, agentProgress: null })]),
    ])

    expect(state.ledger).toHaveLength(2)
    expect(state.ledger[0]).toMatchObject({ slot: 'quant', phase: 'delivered', proposals: 1 })
    expect(state.ledger[1]).toMatchObject({ slot: 'kernel', phase: 'running', detail: '已发车（pid=641011）' })
  })

  test('the agent’s own progress rides the slot: 进度 d/t 与当前段', () => {
    const state = stateOf([
      ledgerRow([
        quantSlot({
          agentProgress: { done: 8, total: 8, stage: 'summary', status: 'completed', message: '量化达标（loss 0.0pp）' },
        }),
      ]),
    ])

    expect(state.ledger[0]?.progress).toMatchObject({ done: 8, total: 8, stage: 'summary' })
    expect(state.ledger[0]?.progress?.message).toBe('量化达标（loss 0.0pp）')
  })

  test('a progress without a total is no progress: the slot says itself alone', () => {
    const state = stateOf([
      ledgerRow([quantSlot({ agentProgress: { done: 0, total: 0, stage: '', status: '', message: '' } })]),
    ])

    expect(state.ledger[0]?.progress).toBeNull()
  })

  test('a failed slot carries its death: class and words', () => {
    const state = stateOf([
      ledgerRow([
        quantSlot({
          slot: 'kernel',
          phase: 'failed',
          attempt: 2,
          agentStatus: null,
          detail: null,
          proposals: null,
          errorClass: 'script_failed',
          error: '插件进程退出但未交回账件（pid=555）',
        }),
      ]),
    ])

    const slot = state.ledger[0]
    expect(slot.phase).toBe('failed')
    expect(slot.errorClass).toBe('script_failed')
    expect(slot.error).toContain('pid=555')
    expect(slot.attempt).toBe(2)
  })

  test('a new run drops the old run’s ledger whole', () => {
    const state = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      ledgerRow([quantSlot()]),
    ])
    expect(state.ledger).toHaveLength(1)

    applyRow(state, { kind: 'run_started', runId: 'r2', runDir: '/work/r2', source: 'started' })

    expect(state.ledger).toEqual([])
  })

  test('a row without a usable slots list leaves the ledger alone', () => {
    const state = stateOf([
      { kind: 'run_started', runId: 'r', runDir: '/work/r', source: 'started' },
      ledgerRow([quantSlot()]),
    ])

    applyRow(state, { kind: 'runtime_ledger', slots: 'no' } as unknown as Row)

    expect(state.ledger).toHaveLength(1, 'the last whole is kept, never mixed with a bad read')
  })
})
