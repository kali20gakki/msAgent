import type { RenderInput, SessionStartInput } from 'claude-code'

import { CWD } from './world'

export const SESSION: SessionStartInput = { surface: 'terminal', isInteractive: true, cwd: CWD }

export const PANE = {
  component: 'Pane',
  surface: 'terminal',
  requestId: 'msagent-tuner2',
  plugin: 'msagent-tuner2',
  viewport: { columns: 180, rows: 52, isFullscreen: true },
  props: {
    title: 'msAgent Tuner 2',
    isFocused: false,
    bodyColumns: 100,
    placement: 'dock',
    scroll: { offset: 0, bodyRows: 40 },
    view: {},
  },
} as unknown as RenderInput<'Pane'>

export const BAND = {
  component: 'AbovePrompt',
  surface: 'terminal',
  requestId: 'band',
  plugin: 'msagent-tuner2',
  viewport: { columns: 180, rows: 52, isFullscreen: true },
  props: {
    hasSurvey: false,
    isWorking: false,
    maxRows: 20,
    bodyColumns: 100,
    scroll: { offset: 0, bodyRows: 19 },
    view: {},
  },
} as unknown as RenderInput<'AbovePrompt'>

export const command = (name: string, args = '') => ({
  command: name,
  args,
  origin: { kind: 'composer' as const },
  presentation: { isFullscreen: true, columns: 180 },
})

export const ROOT = '25a0da5bfb7b46eb9ab6f25b56393b84'
export const REVIEWER_A = '4e2656286dfb4082be34bc205140f8e6'
export const REVIEWER_B = 'f4ccc86e6606434ab2f5125f78a18f40'
export const OPTIMIZER = 'd0dddb38bd724b24905d786d2904777e'

const row = (kind: string, fields: Record<string, unknown> = {}): string =>
  `${JSON.stringify({ schema: 'msagent-pane/v1', kind, ...fields })}\n`

/**
 * A run as the bridge writes it, cut into chunks that do not line up with the
 * lines: the pane's reader has to hold a half line across a chunk boundary.
 */
export const RUN_CHUNKS: string[] = [
  row('run_started', { runId: 'tuner-test-demo', runDir: '/work/artifacts/plugin-runs/tuner-test-demo', source: 'started' }),
  row('run_launch', {
    runId: 'tuner-test-demo',
    runDir: '/work/artifacts/plugin-runs/tuner-test-demo',
    pid: 4321,
    stdoutLog: '/work/artifacts/plugin-runs/tuner-test-demo.plugin/run.stdout.log',
    stderrLog: '/work/artifacts/plugin-runs/tuner-test-demo.plugin/run.stderr.log',
  }),
  row('run_phase', { phase: 'BASELINE', outer: 'PRELUDE', inner: 'BASELINE', round: 1, reason: 'env_ready', seq: 9 }),
  row('run_state', {
    phase: 'BASELINE',
    round: 1,
    stopped: '',
    running: [{ taskId: 'r001-op.baseline-0007', taskKind: 'op.baseline' }],
    done: { succeeded: 3, failed: 0, other: 0 },
  }),
  row('agent_discovered', { invocationId: ROOT, shortId: ROOT.slice(0, 8), parentInvocationId: null, role: 'test-main', agentId: null }),
  row('agent_source', { invocationId: ROOT, agentId: null, source: 'claude-transcript' }),
  row('agent_text', { invocationId: ROOT, text: 'I will dispatch the hotspot analysis first.' }),
  row('tool_started', { invocationId: ROOT, toolUseId: 'call_00_a', tool: 'Agent', summary: 'Run hotspot analysis' }),
  row('tool_finished', { invocationId: ROOT, toolUseId: 'call_00_a', tool: '', isError: false }),
  row('agent_discovered', {
    invocationId: REVIEWER_A,
    shortId: REVIEWER_A.slice(0, 8),
    parentInvocationId: ROOT,
    role: 'test-reviewer',
    agentId: 'a0f9bf2c72ca097c4',
  }),
  row('agent_source', { invocationId: REVIEWER_A, agentId: 'a0f9bf2c72ca097c4', source: 'claude-transcript' }),
  row('tool_started', { invocationId: REVIEWER_A, toolUseId: 'call_01_b', tool: 'Read', summary: 'kernel/c0-r1/findings.md' }),
  row('tool_finished', { invocationId: REVIEWER_A, toolUseId: 'call_01_b', tool: '', isError: false }),
  row('agent_completed', { invocationId: REVIEWER_A, status: 'completed', finalText: 'Independent review complete for scope=main.' }),
  row('agent_discovered', {
    invocationId: OPTIMIZER,
    shortId: OPTIMIZER.slice(0, 8),
    parentInvocationId: ROOT,
    role: 'test-optimizer',
    agentId: 'aea2515e0cbd2c58b',
  }),
  row('agent_source', { invocationId: OPTIMIZER, agentId: 'aea2515e0cbd2c58b', source: 'claude-transcript' }),
  row('agent_discovered', {
    invocationId: REVIEWER_B,
    shortId: REVIEWER_B.slice(0, 8),
    parentInvocationId: OPTIMIZER,
    role: 'test-reviewer',
    agentId: 'a54bea13ee78b8c18',
  }),
  row('agent_source', { invocationId: REVIEWER_B, agentId: 'a54bea13ee78b8c18', source: 'claude-transcript' }),
  row('agent_completed', { invocationId: REVIEWER_B, status: 'completed', finalText: 'Independent review complete for the nested scope.' }),
  row('run_phase', { phase: 'CLOSE', outer: 'CLOSE', inner: null, round: 1, reason: 'stop_exhausted', seq: 81 }),
  row('run_stopped', { reason: 'closed', detail: 'stop_exhausted', phase: 'CLOSE', round: 1, seq: 82 }),
  row('run_state', { phase: 'CLOSE', round: 1, stopped: 'closed', running: [], done: { succeeded: 9, failed: 0, other: 0 } }),
  row('run_completed', {
    runId: 'tuner-test-demo',
    runDir: '/work/artifacts/plugin-runs/tuner-test-demo',
    reason: 'closed',
    reportPath: '/work/artifacts/plugin-runs/tuner-test-demo/final_report.md',
  }),
]

/** The id of the one call in `CALL_ROWS`: the address its row is pressed by. */
export const CALL_ID = 'call_09_z'

/** A run with one call that has something behind it: a whole path, and what it read. */
export const CALL_ROWS: string[] = [
  row('run_started', { runId: 'tuner-call-demo', runDir: '/work/artifacts/runs/tuner-call-demo', source: 'started' }),
  row('agent_discovered', {
    invocationId: REVIEWER_A,
    shortId: REVIEWER_A.slice(0, 8),
    parentInvocationId: null,
    role: 'test-reviewer',
    agentId: null,
  }),
  row('agent_source', { invocationId: REVIEWER_A, agentId: null, source: 'claude-transcript' }),
  row('tool_started', {
    invocationId: REVIEWER_A,
    toolUseId: CALL_ID,
    tool: 'Read',
    summary: 'workspace/.gitignore',
    detail: '/work/r/kernel/c0-r1/tuner-test/workspace/.gitignore',
  }),
  row('tool_finished', {
    invocationId: REVIEWER_A,
    toolUseId: CALL_ID,
    result: 'Read 12 lines',
    output: '.venv\n__pycache__\nkernel',
  }),
]

/** The same rows in chunks that split words, so half a line is really held. */export function raggedChunks(chunks: readonly string[], size = 37): string[] {
  const whole = chunks.join('')
  const out: string[] = []

  for (let at = 0; at < whole.length; at += size) {
    out.push(whole.slice(at, at + size))
  }

  return out
}

/** The run while it is still going: everything up to the stop, with the buttons live. */
export const LIVE_ROWS: string[] = RUN_CHUNKS.slice(0, RUN_CHUNKS.findIndex(chunk => chunk.includes('"kind":"run_stopped"')))

/** A run that fell back to the SDK trace, and said so. */
export const TRACE_ROWS: string[] = [
  row('run_started', { runId: 'tuner-trace-demo', runDir: '/work/artifacts/runs/tuner-trace-demo', source: 'attached' }),
  row('agent_discovered', { invocationId: REVIEWER_A, shortId: REVIEWER_A.slice(0, 8), parentInvocationId: null, role: 'test-analyst' }),
  row('agent_source', { invocationId: REVIEWER_A, agentId: null, source: 'msagent-trace' }),
  row('agent_text', { invocationId: REVIEWER_A, text: 'reading the hotspot list from the profile' }),
  row('tool_started', { invocationId: REVIEWER_A, toolUseId: 'call_02_c', tool: 'Bash', summary: 'grep -c kernel_details msopprof.log' }),
]

export const BROKEN_ROWS: string[] = [
  row('run_started', { runId: 'tuner-broken', runDir: '/work/artifacts/runs/tuner-broken', source: 'started' }),
  row('bridge_error', { message: 'no msagent checkout found: pass --repo (the directory holding src/run.py)' }),
]
