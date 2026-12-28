/**
 * What the pane knows, and the one function that changes it.
 *
 * The bridge says what happened as `msagent-pane/v1` rows; this module decides
 * what those rows mean for a drawing. It holds no engine type and draws nothing,
 * so a test can feed it a recorded stream and read the state it lands on.
 *
 * Two rules are load-bearing here:
 *
 * 1. **An instance is its invocation id.** Two reviewers can share a role, so a
 *    role name is never a key; a row is matched to an agent by `invocationId`.
 * 2. **A source is a fact, not an assumption.** Every agent carries the stream
 *    its rows came from, and a trace fallback is kept visible rather than
 *    quietly drawn as a native transcript.
 */

import { clip, clipBody, shortId, toolName } from './text'

export type Source = 'pending' | 'claude-transcript' | 'msagent-trace'

export type ActivityLine = {
  kind: 'text' | 'tool' | 'note' | 'thinking'
  text: string
  isError: boolean
  /** A tool call keeps its name, its aim and its outcome apart, so the row can read like the native one. */
  call?: ToolCall
  /** Said by the result file rather than the transcript: replaced by the real words when they arrive. */
  fromResult?: boolean
  /** How long the agent thought before it spoke, when the transcript timed it. */
  durationMs?: number | null
  /** A row still growing at the model's pace, replaced when the finished one arrives. */
  partial?: boolean
  /** The growing row's address: the message it belongs to and the block it is. */
  uuid?: string
}

/** One tool call, as the native transcript shows it: `⏺ Name(arg)`. */
export type ToolCall = {
  /** The id the two rows share: it is what an open call is keyed by. */
  id: string
  name: string
  arg: string
  status: 'running' | 'ok' | 'failed'
  /** What the one line had to shorten -- the whole path, the whole command. */
  detail: string
  /** What came back, in one line. */
  result: string
  /** What came back, as its own lines: what an opened call shows. */
  output: string
}

export type AgentView = {
  invocationId: string
  shortId: string
  parentInvocationId: string | null
  role: string
  agentId: string | null
  source: Source
  /** Empty while it works; `completed`, `failed` or whatever the invocation said. */
  status: string
  finalText: string
  error: string
  toolCount: number
  runningTools: number
  /** Calls that started and have not returned yet, by the id the two rows share. */
  openTools: Map<string, ActivityLine>
  /** Every tool use id this agent has already been charged for. */
  seenTools: Set<string>
  lastLine: string
  lines: ActivityLine[]
  updatedAt: number
}

export type TaskCounts = { succeeded: number; failed: number; other: number }

/**
 * The measure chains' own counts, as the bridge reads them off the machine's
 * bookkeeping: succeeded rounds per phase, with the totals the planner fixed.
 *
 * The numerators are the same account the machine gates its phases by (a
 * failed round writes no round file, and a re-dispatched round is the same
 * round again), so a pane that shows `perf 2/5` is quoting the gate, not
 * estimating beside it.
 */
export type PhaseProgress = {
  aisbench?: true
  perf: number
  perfTotal: number
  golden: number
  goldenTotal: number
  collected: number
  parsed: number
  loads: number
}

/** One line of the run's own account, as the writer curated it. */
export type OutputEntry = {
  at: string
  kind: string
  /** One line of plain words: `perf 第 1 轮 · 941 tok/s`. */
  text: string
  /** Whatever the writer chose to attach; the shape is the writer's call. */
  data: unknown
}

/** One round of a step that runs more than one: a bench round, one load. */
export type RoundItem = {
  /** The round's own number, 1-based, when the task carried one. */
  no: number
  /** The load's name, when the round is one of a plan's loads: `decode_128`. */
  label: string
  /** `pending`, `running`, `done`, `failed`. */
  status: string
  /** What the round ended with, one line: `perf 第 1 轮 · 941 tok/s`. */
  result: string
  /** Which attempt of the round this was: a re-run round is the same round again. */
  attempt: number
}

/**
 * One step of the phase's checklist, as the writer predefined it at entry:
 * what it is, whether it has run, and what it ended with. The list itself is
 * the control plane's own plan for the phase -- a pending step is what the run
 * will do next, not a guess.
 */
export type ChecklistItem = {
  key: string
  title: string
  /** What the step is for, one line, said while it runs. */
  intro: string
  /** `pending`, `running`, `done`, `failed`, `skipped`. */
  status: string
  /** How many rounds the plan fixed, when it fixed a number. */
  rounds: number | null
  roundsDone: number
  roundsDetail: RoundItem[]
  /** What a single-shot step ended with, one line. */
  result: string
  /** Which attempt of the step this was: a retried step keeps count. */
  attempt: number
  metrics: Record<string, number | string> | null
}

/**
 * One step of the run's own account, out of the coordinator's
 * `state/progress.json`: what the step is for at entry, what it did while it
 * ran, and what it ended with -- the summary and the numbers are the control
 * plane's own words, not the pane's interpretation of the events.
 */
export type StepView = {
  /** The file's own key: `initialization`, `preflight`, `baseline`... */
  key: string
  phase: string
  letter: string
  title: string
  /** What the step is for, one line, written at entry. */
  intro: string
  /** `running`, or `done` / `blocked` once the step has ended. */
  status: string
  /** How many times the run entered the step: a BLOCKED round-trip re-enters. */
  runs: number
  startedAt: string
  endedAt: string
  reason: string
  /** The phase's predefined plan, when it has one; agent phases keep `outputs`. */
  checklist: ChecklistItem[]
  roleStages?: string[]
  outputs: OutputEntry[]
  /** The step's own one-line conclusion, written at exit. */
  summary: string
  /** The numbers the step ended with, if it ended with any. */
  metrics: Record<string, number | string> | null
}

/**
 * One stage of the kernel agent's own walk, out of the workspace state.json
 * the role runtime keeps: `intake`, `source_mapping`, `baseline`, `analysis`,
 * `optimization`, `e2e_self_test`, `delivery`.
 */
export type KernelStageView = {
  key?: string
  id: string
  status: string
  /** How many times the invocation entered the stage: a re-entered stage keeps count. */
  visit: number
  /** `observed` when the runtime saw it happen, `reported` when the model said so. */
  verification: string
}

/**
 * The kernel agent's own account of one invocation, out of the workspace
 * state.json the role runtime writes: the stages it walked, the step and
 * candidate it is on, a heartbeat while it runs. The pane draws it inside
 * the kernel step -- the agent's own words for its work, where the control
 * plane's task kinds (`domain.spawn`, `domain.collect`) only say machine
 * bookkeeping.
 */
export type KernelAccount = {
  invocation: string
  executionStatus: string
  domainStatus?: string
  executionId?: string
  deliveryCheck?: string
  startedAt?: string
  stage: string
  step: string
  candidateId: string
  bestCandidateId: string
  message: string
  attempt: number
  heartbeatAt: string
  stages: KernelStageView[]
  /** The invocation's own words for how it fell, when it fell. */
  error: string
}

/**
 * The hyperparam agent's own account of one invocation, out of the workspace
 * state.json its role runtime writes (the same runtime the kernel's account
 * lives by, workflow ``optix/v1``): the stages it walked, the step and
 * candidate it is on, a heartbeat while it runs, and the search's own count
 * of its inner walk. The reading its close leaves goes by the spine's own
 * domain metrics (progress.py), the same door the kernel's reading goes by.
 */
export type OptixAccount = {
  invocation: string
  executionStatus: string
  domainStatus?: string
  executionId?: string
  deliveryCheck?: string
  startedAt?: string
  stage: string
  step: string
  candidateId: string
  bestCandidateId: string
  message: string
  attempt: number
  heartbeatAt: string
  stages: KernelStageView[]
  /** The invocation's own words for how it fell, when it fell. */
  error: string
  /** The search's own count of an inner walk (candidates tried); the kernel's
   * account carries none. */
  stepProgress: { completed: number; total: number; unit: string } | null
}

/**
 * The quant agent's own account of one invocation, out of the workspace
 * state.json its protocol writes (workflow ``quant/v1``, quant/agent.md §1.1):
 * the same walk the other slots' accounts carry, plus the readings this slot
 * exists for -- the FP baseline an evaluation measured and the best score a
 * round has reached. Its protocol keeps no heartbeat (the file is rewritten
 * whole after every move), so `heartbeatAt` is its `updated_at`.
 */
export type QuantAccount = OptixAccount & {
  /** The FP baseline the quant work is measured against, while it works. */
  baseline: number | null
  /** The best score a quantized round has reached so far. */
  best: number | null
}

/**
 * The run's token budget ledger out of a token_budget row: the meter's whole
 * account (spent / effective / remaining / exhausted), whether output tokens
 * are exact or estimated on this link (the pane says the scope instead of
 * pretending precision), and the per-role split. A null effective is "no
 * budget set" -- spent still says itself.
 */
export type TokenBudgetAccount = {
  spent: number
  effective: number | null
  remaining: number | null
  exhausted: boolean
  inflight: number | null
  scope: string | null
  meterError: string | null
  perRole: Record<string, number>
}

/**
 * The agent's own progress a ledger slot carries, read by the bridge out of
 * the workspace state.json the slot's protocol writes: the stages walked,
 * the step it stands on, its own words. A slot whose agent keeps no account
 * (a non-protocol domain, an agent dead before its first move) carries none.
 */
export type LedgerProgress = {
  done: number
  total: number
  stage: string
  status: string
  message: string
}

/**
 * One slot of the run's ledger (``state/agent-runtime.json``): the coarse
 * phase the slot stands in (`running` / `delivered` / `failed`), the words
 * its entry carries, and the agent's own progress beside them. This is the
 * run's answer to "每个域 agent 怎么样了、退出时做到了哪一步" -- said by the
 * executors themselves, not read back out of files by the pane.
 */
export type LedgerRow = {
  slot: string
  phase: string
  attempt: number | null
  agentStatus: string
  detail: string
  proposals: number | null
  proposalsRejected: number | null
  claimedE2eDeltaPct: number | null
  claimedVs: string
  errorClass: string
  error: string
  workspace: string
  updatedAt: string
  progress: LedgerProgress | null
  /** Whether this row is a problem the pane must show: failed, or an agent
   * that asked for a person (needs_input) instead of delivering. */
  isProblem: boolean
}

/** Compatibility for bridge streams written before they carried the run's domain chain. */
export const SPINE = ['INIT', 'PREFLIGHT', 'BASELINE', 'QUANT', 'KERNEL', 'HYPERPARAM', 'FINAL_BENCH', 'CLOSE'] as const
const PRELUDE = ['INIT', 'PREFLIGHT', 'BASELINE']

type DomainChain = {
  order: string[] | null
  active: string
  visited: string[]
  completed: string[]
  failed: string[]
  skipped: string[]
}

type SpineStep = { name: string; status: 'done' | 'failed' | 'active' | 'blocked' | 'skipped' | 'pending' }

function spineName(phase: string): string {
  if (phase === 'E_PRIME_REPROFILE') {
    return 'KERNEL'
  }
  return phase.startsWith('DOMAIN_') ? phase.slice(7) : phase
}

export function spineOf(state: PaneState): SpineStep[] {
  const closed = state.stopped === 'closed'
  const chain = state.domainChain
  if (chain === null) {
    return state.spine < 0 ? [] : SPINE.map((name, index): SpineStep => ({
      name,
      status: closed || index < state.spine ? 'done' : index === state.spine ? 'active' : 'pending',
    }))
  }

  const blocked = state.phase === 'BLOCKED' || state.stopped === 'blocked'
  const phase = state.phase === 'BLOCKED' ? chain.active || chain.visited.at(-1) || '' : state.phase
  const visited = [...chain.visited, phase].filter(name => name !== '' && name !== 'BLOCKED')
  if (visited.length === 0 && !closed) {
    return []
  }

  const observed = visited.map(spineName)
  const planned = (chain.order ?? []).map(slot => slot.toUpperCase())
  const skipped = [...chain.skipped, ...state.skippedDomains].map(slot => slot.toUpperCase()).filter(slot =>
    chain.order === null || planned.includes(slot),
  )
  const completed = new Set(chain.completed.map(spineName))
  const failed = new Set(chain.failed.map(spineName))
  const finalBench = observed.includes('FINAL_BENCH') ||
    (!closed && state.phase !== 'CLOSE' && planned.some(slot => !skipped.includes(slot)))
  const names = new Set([
    ...PRELUDE,
    ...planned,
    ...observed.filter(name => name !== 'FINAL_BENCH' && name !== 'CLOSE'),
    ...skipped,
    ...(finalBench ? ['FINAL_BENCH'] : []),
    'CLOSE',
  ])
  const current = spineName(phase)
  return Array.from(names, (name): SpineStep => {
    if (!closed && name === current) {
      return { name, status: blocked ? 'blocked' : 'active' }
    }
    if (failed.has(name)) {
      return { name, status: 'failed' }
    }
    if (name === 'CLOSE' ? closed : completed.has(name)) {
      return { name, status: 'done' }
    }
    return { name, status: skipped.includes(name) ? 'skipped' : 'pending' }
  })
}

/** Display domain phases in the run's order while keeping other stages in place. */
export function orderedStepsOf(state: PaneState): readonly StepView[] {
  const chain = state.domainChain
  if (chain === null) {
    return state.steps
  }

  const phases = new Set([
    ...(chain.order ?? []).map(role => `DOMAIN_${role.toUpperCase()}`),
    ...chain.visited.filter(phase => phase.startsWith('DOMAIN_')),
  ])
  const ranks = new Map(Array.from(phases, (phase, rank) => [phase, rank]))
  const domainSteps = state.steps
    .filter(step => ranks.has(step.phase))
    .sort((left, right) => ranks.get(left.phase)! - ranks.get(right.phase)!)
  if (domainSteps.length < 2) {
    return state.steps
  }

  let nextDomain = 0
  return state.steps.map(step => ranks.has(step.phase) ? domainSteps[nextDomain++] : step)
}

/**
 * Where a phase sits on the spine, or null when it does not move: BLOCKED is
 * a stop wherever the run happened to be, and keeps its place.
 */
export function spineIndexOf(phase: string): number | null {
  if (phase === 'BLOCKED' || phase === '') {
    return null
  }

  const at = (SPINE as readonly string[]).indexOf(phase)

  if (at >= 0) {
    return at
  }

  // DOMAIN_KERNEL is the kernel slot's own phase in the domain chain; E′ is the
  // retired old-engine name for the slot, still mapped for run directories
  // recorded before the refactor. Neither leaves the slot.
  if (phase === 'E_PRIME_REPROFILE' || phase === 'DOMAIN_KERNEL') {
    return SPINE.indexOf('KERNEL')
  }

  // The chain's other domains stand in the slot the pane spells their way. The
  // slot map is pinned to the engine's own chain order, so a domain the pane
  // has not been told about holds wherever the run last stood rather than
  // claiming a slot it may not own -- the pane learns new domains when the
  // frozen copy is re-synced, the same pass that learns the engine itself.
  const slot = phase.startsWith('DOMAIN_') ? domainWordOf(phase).toUpperCase() : ''
  const slotAt = slot === '' ? -1 : (SPINE as readonly string[]).indexOf(slot)

  return slotAt >= 0 ? slotAt : null
}

/** One line of the control plane's own account: a phase change, or a task. */
export type FeedEntry =
  | { what: 'phase'; phase: string; reason: string }
  | {
      what: 'task'
      taskId: string
      taskKind: string
      isRunning: boolean
      /** When the pane watched it start; 0 when the run was only attached to. */
      startedAtMs: number
      /** '' while it runs; `succeeded`, `failed` -- or `ended`, when only the run's state said so. */
      status: string
      /** The machine's own measure of how long a finished task took. */
      elapsedSec: number | null
      error: string
      /** Which bench round this was, when the task says: the machine's own number. */
      repeat: number | null
      /** The throughput a bench round read, in tokens a second. */
      throughput: number | null
      /** The load a profile task worked on, when it names one. */
      load: string
      /** AISBench's live count of the requests a running round has finished. */
      requests: number | null
      /** The requests the running round was asked for, when AISBench has said. */
      total: number | null
      /** The stable samples a finished bench round kept, when it says. */
      samples: number | null
      /** The requests a finished bench round failed, when it says. */
      failedRequests: number | null
    }

export type PaneState = {
  runId: string
  runDir: string
  attached: boolean
  phase: string
  /** Why the run sits in its phase: `env_ready`, `baseline_ready`, `recollect`... */
  reason: string
  round: number | null
  /** The phase's own layer word (`PRELUDE`, `KERNEL`...), when the machine says one. */
  outer: string
  /** Where the run stands on the spine: an index into `SPINE`, or -1 before it starts. */
  spine: number
  domainChain: DomainChain | null
  /** The measure chains' counts, once the run's state has carried them. */
  progress: PhaseProgress | null
  /** The run's own account, once its progress file has been said: the steps in the order the file keeps. */
  steps: StepView[]
  /** The step the run is in now, out of that account. */
  step: StepView | null
  /** The whole run's own status: `running`, `paused`, `blocked`, `closed`... */
  progressStatus: string
  /** The steps whose outputs a person asked to see: a step folds to its one line until it is pressed. */
  openSteps: Set<string>
  /** The kernel agent's invocation number: which call of the slot is running. */
  kernelNo: number | null
  /** The kernel agent's own account, once its workspace state has been said: the stages of the live invocation. */
  kernel: KernelAccount | null
  /** The hyperparam agent's own account, the same deal in its own slot: domains/hyperparam/<cX-rY>/state.json. */
  optix: OptixAccount | null
  /** The quant agent's own account, the same deal in the chain's head slot: domains/quant/<cX-rY>/state.json. */
  quant: QuantAccount | null
  tokenBudget: TokenBudgetAccount | null
  /** The run's slot ledger (state/agent-runtime.json), said whole on every change:
   * one row per slot, the coarse phase it stands in and the agent's own progress. */
  ledger: LedgerRow[]
  quantFallback: string
  skippedDomains: string[]
  stopped: string
  /** The tasks the run says are running, with the live count a bench round carries. */
  running: { taskId: string; taskKind: string; requests: number | null; total: number | null }[]
  done: TaskCounts
  /** The control plane's recent account: what is running, and what just ended. */
  feed: FeedEntry[]
  agents: Map<string, AgentView>
  order: string[]
  /** The agents whose activity is open under their own row. Several may be open at once. */
  expanded: Set<string>
  /** The tool calls opened under their own row, by the id the two rows share. */
  openCalls: Set<string>
  /** The thinking rows opened under their own row: a block's words stay behind its one-line summary until asked for. */
  openThinks: Set<string>
  warnings: string[]
  errors: string[]
  endedReason: string
  endedReportPath: string | null
  isLive: boolean
  pid: number | null
  stdoutLog: string
  stderrLog: string
  rowsSeen: number
}

export type Row = { kind: string; [key: string]: unknown }

const text = (value: unknown): string => (typeof value === 'string' ? value : '')
const count = (value: unknown): number => (typeof value === 'number' && Number.isFinite(value) ? value : 0)
const numberOrNull = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null

function readDomainChain(value: unknown): DomainChain | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    return null
  }
  const chain = value as Record<string, unknown>
  const names = (entry: unknown): string[] => Array.isArray(entry)
    ? entry.filter((name): name is string => typeof name === 'string' && /^[a-zA-Z][a-zA-Z0-9_]*$/.test(name))
    : []
  return {
    order: Array.isArray(chain.order) ? names(chain.order) : null,
    active: text(chain.active),
    visited: names(chain.visited),
    completed: names(chain.completed),
    failed: names(chain.failed),
    skipped: names(chain.skipped),
  }
}

/**
 * The steps out of a run's progress row, in the order the file keeps.
 * A row without a usable `steps` mapping leaves the pane's account alone.
 */
const readSteps = (row: Row): StepView[] => {
  const held = row.steps

  if (held === undefined || held === null || typeof held !== 'object' || Array.isArray(held)) {
    return []
  }

  const views: StepView[] = []

  for (const [key, value] of Object.entries(held)) {
    if (value === null || typeof value !== 'object') {
      continue
    }

    const entry = value as Row

    views.push({
      key,
      phase: text(entry.phase),
      letter: text(entry.letter),
      title: text(entry.title),
      intro: text(entry.intro),
      status: text(entry.status),
      runs: count(entry.runs),
      startedAt: text(entry.startedAt ?? entry.started_at),
      endedAt: text(entry.endedAt ?? entry.ended_at),
      reason: text(entry.reason),
      checklist: readChecklist(entry.checklist),
      roleStages: Array.isArray(entry.roleStages) ? entry.roleStages.filter((name): name is string => typeof name === 'string') : undefined,
      outputs: Array.isArray(entry.outputs)
        ? entry.outputs.map(item => {
            const out = (item ?? {}) as Row

            return { at: text(out.at), kind: text(out.kind), text: text(out.text), data: out.data ?? null }
          })
        : [],
      summary: text(entry.summary),
      metrics: readMetrics(entry.metrics),
    })
  }

  return views
}

/**
 * The phase's predefined plan out of a step's entry. An agent phase (or an
 * older run) says none: the empty list is the pane's cue to keep drawing the
 * outputs account instead.
 */
const readChecklist = (value: unknown): ChecklistItem[] => {
  if (!Array.isArray(value)) {
    return []
  }

  const items: ChecklistItem[] = []

  for (const held of value) {
    if (held === null || typeof held !== 'object') {
      continue
    }

    const entry = held as Row

    items.push({
      key: text(entry.key),
      title: text(entry.title) || text(entry.key),
      intro: text(entry.intro),
      status: text(entry.status) || 'pending',
      rounds: numberOrNull(entry.rounds),
      roundsDone: count(entry.rounds_done),
      roundsDetail: Array.isArray(entry.rounds_detail)
        ? entry.rounds_detail.map(item => {
            const round = (item ?? {}) as Row

            return { no: count(round.no), label: text(round.label), status: text(round.status) || 'pending', result: text(round.result), attempt: count(round.attempt) }
          })
        : [],
      result: text(entry.result),
      attempt: count(entry.attempt),
      metrics: readMetrics(entry.metrics),
    })
  }

  return items
}

/** The numbers a step ended with, kept to the ones a line can say. */
const readMetrics = (value: unknown): Record<string, number | string> | null => {
  if (value === null || value === undefined || typeof value !== 'object' || Array.isArray(value)) {
    return null
  }

  const out: Record<string, number | string> = {}

  for (const [key, metric] of Object.entries(value)) {
    if (typeof metric === 'number' && Number.isFinite(metric)) {
      out[key] = metric
    } else if (typeof metric === 'string') {
      out[key] = metric
    }
  }

  return Object.keys(out).length > 0 ? out : null
}

/**
 * The kernel agent's own account out of a kernel_progress row: the stages of
 * the invocation with the freshest heartbeat, in the order the runtime walks
 * them. A row without a usable stages list leaves the pane's account alone
 * (an older run never says one).
 */
const readKernelAccount = (row: Row): KernelAccount | null => {
  const held = row.stages

  if (!Array.isArray(held)) {
    return null
  }

  const stages: KernelStageView[] = []

  for (const item of held) {
    const entry = (item ?? {}) as Row

    stages.push({
      key: text(entry.key),
      id: text(entry.id),
      status: text(entry.status) || 'pending',
      visit: count(entry.visit),
      verification: text(entry.verification),
    })
  }

  if (stages.length === 0) {
    return null
  }

  const error = row.error
  const errorText =
    error !== null && typeof error === 'object'
      ? [text((error as Row).type), text((error as Row).message)]
          .filter(part => part !== '')
          .join(': ')
      : ''

  return {
    invocation: text(row.invocation),
    executionStatus: text(row.executionStatus),
    domainStatus: text(row.domainStatus),
    executionId: text(row.executionId),
    deliveryCheck: text(row.deliveryCheck),
    startedAt: text(row.startedAt),
    stage: text(row.stage),
    step: text(row.step),
    candidateId: text(row.candidateId),
    bestCandidateId: text(row.bestCandidateId),
    message: text(row.message),
    attempt: count(row.attempt),
    heartbeatAt: text(row.heartbeatAt),
    stages,
    error: errorText,
  }
}

/**
 * The hyperparam agent's own account out of an optix_progress row, the same
 * deal as the kernel's: the stages of the invocation with the freshest
 * heartbeat, in the order its role runtime walks them, plus the inner
 * walk's own count. A row without a usable stages list leaves the pane's
 * account alone.
 */
const readOptixAccount = (row: Row): OptixAccount | null => {
  const held = row.stages

  if (!Array.isArray(held)) {
    return null
  }

  const stages: KernelStageView[] = []

  for (const item of held) {
    const entry = (item ?? {}) as Row

    stages.push({
      key: text(entry.key),
      id: text(entry.id),
      status: text(entry.status) || 'pending',
      visit: count(entry.visit),
      verification: text(entry.verification),
    })
  }

  if (stages.length === 0) {
    return null
  }

  const error = row.error
  const errorText =
    error !== null && typeof error === 'object'
      ? [text((error as Row).type), text((error as Row).message)]
          .filter(part => part !== '')
          .join(': ')
      : ''

  const heldProgress = row.stepProgress
  const stepProgress =
    heldProgress !== null && typeof heldProgress === 'object'
      ? {
          completed: count((heldProgress as Row).completed),
          total: count((heldProgress as Row).total),
          unit: text((heldProgress as Row).unit),
        }
      : null

  return {
    invocation: text(row.invocation),
    executionStatus: text(row.executionStatus),
    domainStatus: text(row.domainStatus),
    executionId: text(row.executionId),
    deliveryCheck: text(row.deliveryCheck),
    startedAt: text(row.startedAt),
    stage: text(row.stage),
    step: text(row.step),
    candidateId: text(row.candidateId),
    bestCandidateId: text(row.bestCandidateId),
    message: text(row.message),
    attempt: count(row.attempt),
    heartbeatAt: text(row.heartbeatAt),
    stages,
    error: errorText,
    stepProgress: stepProgress !== null && stepProgress.total > 0 ? stepProgress : null,
  }
}

/**
 * The quant agent's own account out of a quant_progress row: the same whole
 * the other slots say, plus the two readings its protocol keeps (`baseline`
 * and `best`). A number is a reading; a null is the protocol's own "not
 * measured yet", and anything else is no reading at all. A row without a
 * usable stages list leaves the pane's account alone.
 */
const readQuantAccount = (row: Row): QuantAccount | null => {
  const optix = readOptixAccount(row)

  if (optix === null) {
    return null
  }

  return { ...optix, baseline: numberOrNull(row.baseline), best: numberOrNull(row.best) }
}

/**
 * The run's token budget account out of a token_budget row. A spent that is
 * not a number is no account at all (the row stays on the wire for other
 * consumers); the per-role split keeps only number readings, the same "a
 * number is a reading" discipline the quant account keeps.
 */
const readTokenBudgetAccount = (row: Row): TokenBudgetAccount | null => {
  const spent = numberOrNull(row.spentTokens)
  if (spent === null) {
    return null
  }

  const perRole: Record<string, number> = {}
  const raw = row.perRole
  if (raw !== null && typeof raw === 'object') {
    for (const [key, value] of Object.entries(raw)) {
      const n = numberOrNull(value)
      if (n !== null) {
        perRole[key] = n
      }
    }
  }

  return {
    spent,
    effective: numberOrNull(row.effectiveTokens),
    remaining: numberOrNull(row.remainingTokens),
    exhausted: row.exhausted === true,
    inflight: numberOrNull(row.inflightTokens),
    scope: text(row.accountingScope) || null,
    meterError: text(row.meterError) || null,
    perRole,
  }
}

/**
 * The measure chains' counts out of a run's state, or null when it carried
 * none -- a run older than the counts keeps whatever the pane already had.
 */
const readProgress = (row: Row): PhaseProgress | null => {
  const bench = row.bench as Row | undefined
  const profile = row.profile as Row | undefined

  if (bench === undefined || profile === undefined) {
    return null
  }

  return {
    ...(bench.aisbench === true ? { aisbench: true } : {}),
    perf: count(bench.perf),
    perfTotal: count(bench.perfTotal),
    golden: count(bench.golden),
    goldenTotal: count(bench.goldenTotal),
    collected: count(profile.collected),
    parsed: count(profile.parsed),
    loads: count(profile.loads),
  }
}

export function initialState(): PaneState {
  return {
    runId: '',
    runDir: '',
    attached: false,
    phase: '',
    reason: '',
    round: null,
    outer: '',
    spine: -1,
    domainChain: null,
    progress: null,
    steps: [],
    step: null,
    progressStatus: '',
    openSteps: new Set(),
    kernelNo: null,
    kernel: null,
    optix: null,
    quant: null,
    tokenBudget: null,
    ledger: [],
    quantFallback: '',
    skippedDomains: [],
    stopped: '',
    running: [],
    done: { succeeded: 0, failed: 0, other: 0 },
    feed: [],
    agents: new Map(),
    order: [],
    expanded: new Set(),
    openCalls: new Set(),
    openThinks: new Set(),
    warnings: [],
    errors: [],
    endedReason: '',
    endedReportPath: null,
    isLive: false,
    pid: null,
    stdoutLog: '',
    stderrLog: '',
    rowsSeen: 0,
  }
}

/**
 * A pane pointed at a new run starts empty.
 *
 * The rows of the run before it say nothing about this one, and a tree that
 * keeps them draws two runs as if they were one: the agents, their activity
 * and the phases of the old watch are dropped whole. What a person
 * opened or closed is dropped with them -- an expansion was a fact about a row
 * that no longer exists.
 */
export function resetRun(state: PaneState): void {
  state.runId = ''
  state.runDir = ''
  state.attached = false
  state.phase = ''
  state.reason = ''
  state.round = null
  state.outer = ''
  state.spine = -1
  state.domainChain = null
  state.progress = null
  state.steps = []
  state.step = null
  state.progressStatus = ''
  state.openSteps = new Set()
  state.kernelNo = null
  state.kernel = null
  state.optix = null
  state.quant = null
  state.tokenBudget = null
  state.ledger = []
  state.quantFallback = ''
  state.skippedDomains = []
  state.stopped = ''
  state.running = []
  state.done = { succeeded: 0, failed: 0, other: 0 }
  state.feed = []
  state.agents = new Map()
  state.order = []
  state.expanded = new Set()
  state.openCalls = new Set()
  state.openThinks = new Set()
  state.warnings = []
  state.errors = []
  state.endedReason = ''
  state.endedReportPath = null
  state.isLive = false
  state.pid = null
  state.stdoutLog = ''
  state.stderrLog = ''
  state.rowsSeen = 0
}

/**
 * One bridge row folded into the state, in place.
 *
 * In place because the pane is redrawn from this object between polls and a
 * copy per row would rebuild a map of every agent for one tool call. The caller
 * owns when a redraw is due; see `register.ts`.
 */
export function applyRow(state: PaneState, row: Row, nowMs = 0): PaneState {
  state.rowsSeen += 1

  const id = text(row.invocationId)
  // The step the run stood in before this row: a run_progress that moves the
  // run opens the step it moved to, and one that does not keeps a person's fold.
  const previousStepKey = state.step === null ? '' : state.step.key

  switch (row.kind) {
    case 'run_started':
      if (state.runId && text(row.runId) && state.runId !== row.runId) resetRun(state)
      state.runId = text(row.runId) || state.runId
      state.runDir = text(row.runDir) || state.runDir
      state.attached = text(row.source) === 'attached'
      state.isLive = true

      return state

    case 'run_launch':
      state.runId = text(row.runId) || state.runId
      state.runDir = text(row.runDir) || state.runDir
      state.pid = typeof row.pid === 'number' ? row.pid : null
      state.stdoutLog = text(row.stdoutLog)
      state.stderrLog = text(row.stderrLog)

      return state

    case 'run_state':
      if (typeof row.quantFallback === 'string') state.quantFallback = row.quantFallback
      if (Array.isArray(row.skippedDomains)) state.skippedDomains = row.skippedDomains.map(name => text(name))
      if (row.phase === 'BLOCKED') state.spine = spineIndexOf(text(row.blockedFrom)) ?? state.spine
      state.phase = text(row.phase)
      state.stopped = text(row.stopped)
      state.reason = text(row.reason) || state.reason
      state.round = typeof row.round === 'number' ? row.round : state.round
      state.outer = text(row.outer) || state.outer
      state.spine = spineIndexOf(state.phase) ?? state.spine
      state.domainChain = readDomainChain(row.domainChain) ?? state.domainChain
      state.progress = readProgress(row) ?? state.progress
      state.kernelNo = numberOrNull((row.kernel as Row | undefined)?.invocationNo) ?? state.kernelNo
      state.running = Array.isArray(row.running)
        ? row.running.map(entry => ({
            taskId: text((entry as Row).taskId),
            taskKind: text((entry as Row).taskKind),
            requests: numberOrNull((entry as Row).requests),
            total: numberOrNull((entry as Row).total),
          }))
        : []
      state.done = {
        succeeded: count((row.done as Row)?.succeeded),
        failed: count((row.done as Row)?.failed),
        other: count((row.done as Row)?.other),
      }

      reconcileFeed(state)

      return state

    case 'run_progress': {
      // The control plane's own account of where the run is, said whole on
      // every change: the pane keeps the last whole of it, never a mix of two
      // reads. The file names the current step independently of its position
      // in the catalog. Older progress rows may omit that name.
      const steps = readSteps(row)

      if (steps.length === 0) {
        return state
      }

      const current = text(row.currentPhase)

      state.steps = steps
      state.step = steps.find(step => step.key === current) ?? steps[steps.length - 1]

      // The step the run has left folds -- what it ended with is the line it
      // keeps -- and the step it stands in opens: its intro and its outputs
      // are what a person is waiting on. A run_progress that does not move
      // the run keeps whatever a person did with the step it repeated.
      if (state.step !== null && state.step.key !== previousStepKey) {
        if (previousStepKey !== '') {
          state.openSteps.delete(previousStepKey)
        }

        state.openSteps.add(state.step.key)
      }

      state.progressStatus = text(row.status)

      return state
    }

    case 'kernel_progress': {
      // The kernel agent's own account, said whole on every change: the pane
      // keeps the last whole of it, never a mix of two reads -- the same
      // discipline as the run's own account.
      const account = readKernelAccount(row)

      if (account === null) {
        return state
      }

      state.kernel = account

      return state
    }

    case 'optix_progress': {
      // The hyperparam agent's own account, the same discipline in its own
      // slot: whole on every change, never a mix of two reads.
      const account = readOptixAccount(row)

      if (account === null) {
        return state
      }

      state.optix = account

      return state
    }

    case 'quant_progress': {
      // The quant agent's own account, the same discipline in the chain's head
      // slot: whole on every change, never a mix of two reads -- plus the two
      // readings its protocol keeps, so the block says them while it works.
      const account = readQuantAccount(row)

      if (account === null) {
        return state
      }

      state.quant = account

      return state
    }

    case 'token_budget': {
      // The meter's whole account, whole on every change: the pane never mixes
      // two reads, the same discipline every _emit_* channel keeps.
      const account = readTokenBudgetAccount(row)

      if (account === null) {
        return state
      }

      state.tokenBudget = account

      return state
    }

    case 'runtime_ledger': {
      // The run's slot ledger, said whole on every change: the pane keeps the
      // last whole of it, and keeps the original order until it renders.
      const held = row.slots

      if (!Array.isArray(held)) {
        return state
      }

      const rows: LedgerRow[] = []

      for (const item of held) {
        const entry = (item ?? {}) as Row
        const heldProgress = entry.agentProgress
        const progress =
          heldProgress !== null && typeof heldProgress === 'object'
            ? {
                done: count((heldProgress as Row).done),
                total: count((heldProgress as Row).total),
                stage: text((heldProgress as Row).stage),
                status: text((heldProgress as Row).status),
                message: text((heldProgress as Row).message),
              }
            : null

        rows.push({
          slot: text(entry.slot),
          phase: text(entry.phase),
          attempt: numberOrNull(entry.attempt),
          agentStatus: text(entry.agentStatus),
          detail: text(entry.detail),
          proposals: numberOrNull(entry.proposals),
          proposalsRejected: numberOrNull(entry.proposalsRejected),
          claimedE2eDeltaPct: numberOrNull(entry.claimedE2eDeltaPct),
          claimedVs: text(entry.claimedVs),
          errorClass: text(entry.errorClass),
          error: text(entry.error),
          workspace: text(entry.workspace),
          updatedAt: text(entry.updatedAt),
          progress: progress !== null && progress.total > 0 ? progress : null,
          isProblem:
            text(entry.phase) === 'failed' || ['failed', 'needs_input'].includes(text(entry.agentStatus)),
        })
      }

      state.ledger = [...new Map(rows.map(slot => [slot.slot, slot])).values()]

      return state
    }

    case 'run_phase': {
      if (row.phase === 'DOMAIN_QUANT' || row.quantFallback) state.quantFallback = text(row.quantFallback)
      state.phase = text(row.phase) || state.phase
      state.reason = text(row.reason)
      state.outer = text(row.outer) || state.outer
      state.spine = spineIndexOf(state.phase) ?? state.spine

      if (typeof row.round === 'number') {
        state.round = row.round
      }

      // A phase change is control-plane news of its own: the line says the run
      // moved, and why, before any task of the new phase has started.
      if (state.phase !== '') {
        pushFeed(state, { what: 'phase', phase: state.phase, reason: state.reason })
      }

      return state
    }

    case 'run_kernel':
      // The kernel slot handed its brief to an agent: the number says which
      // call of the slot is the one running.
      state.kernelNo = numberOrNull(row.invocationNo) ?? state.kernelNo

      return state

    case 'task_started': {
      const taskId = text(row.taskId)

      // A task without an id cannot be told apart from any other; the counts
      // still hear it through the run's state.
      if (taskId !== '') {
        pushFeed(state, {
          what: 'task',
          taskId,
          taskKind: text(row.taskKind),
          isRunning: true,
          startedAtMs: nowMs,
          status: '',
          elapsedSec: null,
          error: '',
          repeat: null,
          throughput: null,
          load: '',
          // The live count arrives with the run's state, not with the start;
          // the first state after this fills it in.
          requests: null,
          total: null,
          samples: null,
          failedRequests: null,
        })
      }

      return state
    }

    case 'task_finished': {
      const taskId = text(row.taskId)

      if (taskId !== '') {
        const held = feedTaskOf(state, taskId)
        const elapsed = row.elapsedSec
        const error = clip(text(row.error), 160)

        pushFeed(state, {
          what: 'task',
          taskId,
          // A finished row names its own kind; one that does not keeps the kind
          // its start was known by, so the line still says what the task was.
          taskKind: text(row.taskKind) || (held?.taskKind ?? ''),
          isRunning: false,
          // The start is the machine's to measure, not the pane's: a finish
          // carries the whole duration even when the pane arrived late.
          startedAtMs: 0,
          status: text(row.status) || 'done',
          elapsedSec: typeof elapsed === 'number' && Number.isFinite(elapsed) ? elapsed : null,
          error,
          repeat: numberOrNull(row.repeat),
          throughput: numberOrNull(row.throughput),
          load: text(row.load),
          // The round is over: the live count is not its account any more, and
          // the samples it kept and the requests it failed are.
          requests: null,
          total: null,
          samples: numberOrNull(row.samples),
          failedRequests: numberOrNull(row.failedRequests),
        })
      }

      return state
    }

    case 'run_stopped':
      state.stopped = text(row.reason) || state.stopped

      return state

    case 'run_resumed':
      state.stopped = ''

      return state

    case 'agent_discovered': {
      const agent = agentOf(state, id)

      agent.role = text(row.role) || agent.role
      agent.parentInvocationId = text(row.parentInvocationId) || null
      agent.agentId = text(row.agentId) || null
      agent.updatedAt = nowMs

      return state
    }

    case 'agent_source':
      agentOf(state, id).source = (text(row.source) as Source) || 'pending'

      return state

    case 'agent_reset': {
      // The transcript showed up after the trace had been read: it is the run's
      // own account, so the trace's rows are dropped and the agent is read again
      // from its first byte. One agent keeps one account, never two.
      const agent = agentOf(state, id)

      agent.lines = []
      agent.seenTools.clear()
      agent.openTools.clear()
      agent.toolCount = 0
      agent.runningTools = 0
      agent.updatedAt = nowMs

      return state
    }

    case 'agent_completed':
    case 'agent_failed': {
      const agent = agentOf(state, id)
      const isFailed = row.kind === 'agent_failed'

      agent.status = text(row.status) || (isFailed ? 'failed' : 'completed')
      agent.finalText = text(row.finalText) || agent.finalText
      agent.error = text(row.error) || agent.error
      agent.runningTools = 0
      agent.openTools.clear()
      agent.updatedAt = nowMs

      if (agent.error !== '') {
        agent.lastLine = agent.error
        push(agent, { kind: 'note', text: agent.error, isError: true })

        return state
      }

      // The invocation's result file is a redacted copy of the same words the
      // agent's own stream carries. It is what an attach that read no history
      // shows, and it is marked as such: when the transcript's own closing
      // message arrives -- unredacted, exactly once -- the copy gives way, or a
      // run finished before the pane opened would say its last words twice, once
      // mangled by the run's own redaction.
      const said = agent.lines.some(line => line.kind === 'text')

      if (agent.finalText !== '' && !said) {
        agent.lastLine = agent.finalText
        push(agent, { kind: 'text', text: agent.finalText, isError: false, fromResult: true })
      }

      return state
    }

    case 'agent_partial': {
      const agent = agentOf(state, id)
      const uuid = partialKey(text(row.msgId), row.blockIndex)

      if (uuid === '') {
        return state
      }

      // One row per growing block, replaced with every poll's words: the row
      // is found by its address, not by its text, and it keeps the place in
      // the account it first arrived at.
      const held = agent.lines.find(line => line.partial === true && line.uuid === uuid)
      const body = clip(text(row.text), 4000)
      const kind = text(row.blockKind) === 'thinking' ? 'thinking' : 'text'

      if (held !== undefined) {
        held.kind = kind
        held.text = body
      } else {
        push(agent, { kind, text: body, isError: false, partial: true, uuid })
      }

      if (kind === 'text') {
        agent.lastLine = body
      }

      agent.updatedAt = nowMs

      return state
    }

    case 'agent_text': {
      const agent = agentOf(state, id)
      // No short cap: the bridge caps what it sends, and the pane's own row
      // decides how much of it fits -- a sentence cut here is a sentence the
      // reader cannot open the row to read. Whitespace is still flattened: an
      // activity row is one line, and a newline inside it would take rows the
      // pane never counted.
      const body = clip(text(row.text), 4000)

      if (body !== '') {
        dropResultWords(agent)
        dropPartials(agent, partialKey(text(row.msgId), row.blockIndex), 'text')
        push(agent, { kind: 'text', text: body, isError: false })
        agent.lastLine = body
        agent.updatedAt = nowMs
      }

      return state
    }

    case 'agent_thinking': {
      const agent = agentOf(state, id)
      const body = clip(text(row.text), 4000)

      // The words are kept whole for the row that opens them; the agent's own
      // summary line stays with what it said, not with what it thought -- the
      // native transcript keeps thinking out of the one-line state too.
      if (body !== '') {
        const duration = row.durationMs
        dropPartials(agent, partialKey(text(row.msgId), row.blockIndex), 'thinking')
        push(agent, {
          kind: 'thinking',
          text: body,
          isError: false,
          durationMs: typeof duration === 'number' && Number.isFinite(duration) ? duration : null,
        })
        agent.updatedAt = nowMs
      }

      return state
    }

    case 'tool_started': {
      const agent = agentOf(state, id)
      const toolUseId = text(row.toolUseId)
      const tool = text(row.tool) || 'tool'
      const summary = clip(text(row.summary), 80)
      const call: ToolCall = {
        id: toolUseId,
        name: tool,
        arg: summary,
        status: 'running',
        detail: clip(text(row.detail), 300),
        result: '',
        output: '',
      }
      const aimed = toolName(tool)
      const line = summary === '' ? aimed : `${aimed}(${summary})`

      // A transcript can hold the same block twice (a message re-written after a
      // retry); a call is one line, and its id says which one it is.
      if (toolUseId !== '' && agent.seenTools.has(toolUseId)) {
        return state
      }

      if (toolUseId !== '') {
        agent.seenTools.add(toolUseId)
      }

      agent.toolCount += 1
      agent.runningTools += 1
      agent.lastLine = line
      agent.updatedAt = nowMs

      const pushed = push(agent, { kind: 'tool', text: line, isError: false, call })

      if (toolUseId !== '') {
        agent.openTools.set(toolUseId, pushed)
      }

      return state
    }

    case 'tool_finished': {
      const agent = agentOf(state, id)
      const toolUseId = text(row.toolUseId)
      const open = agent.openTools.get(toolUseId)

      // A result whose call was never seen is still worth a line, but it must
      // not charge the agent twice for one call.
      if (toolUseId !== '' && open === undefined && agent.seenTools.has(toolUseId)) {
        return state
      }

      if (toolUseId !== '' && open === undefined) {
        agent.seenTools.add(toolUseId)
      }

      agent.openTools.delete(toolUseId)
      agent.runningTools = Math.max(0, agent.runningTools - 1)
      agent.updatedAt = nowMs

      // A call the pane watched start keeps its one line: the outcome is written
      // into that line, the way the native transcript leaves one row per call.
      if (open !== undefined && open.call !== undefined) {
        open.call.status = row.isError === true ? 'failed' : 'ok'
        open.call.result = clipBody(text(row.result), 800)
        open.call.output = clipBody(row.output)
        open.isError = row.isError === true

        if (open.call.status === 'failed') {
          agent.lastLine = `${open.text} failed`
        }

        return state
      }

      // A result with no call to fold into still gets its one row: the pane says
      // what came back, and says it never saw what was sent.
      const name = toolName(text(row.tool) || 'tool')

      push(agent, {
        kind: 'tool',
        text: name,
        isError: row.isError === true,
        call: {
          id: toolUseId,
          name,
          arg: '',
          status: row.isError === true ? 'failed' : 'ok',
          detail: '',
          result: clipBody(text(row.result), 800),
          output: clipBody(row.output),
        },
      })

      return state
    }

    case 'agent_task_started':
      // The spawn is already a row: the parent's own `tool_started` (`Agent(...)`,
      // the native Task call) carries the same tool_use id, and the child has its
      // own row in the tree. A `Task(...)` line here drew the delegation twice.
      return state

    case 'agent_note': {
      const agent = agentOf(state, id)
      const note = clip(text(row.text), 120)

      if (note !== '') {
        push(agent, { kind: 'note', text: note, isError: false })
      }

      return state
    }

    case 'run_completed':
      state.endedReason = text(row.reason)
      state.endedReportPath = text(row.reportPath) || null
      state.isLive = false

      return state

    case 'bridge_warning':
      state.warnings = [...state.warnings, clip(text(row.message), 160)].slice(-6)

      return state

    case 'bridge_error':
      state.errors = [...state.errors, clip(text(row.message), 200)].slice(-6)

      return state

    default:
      return state
  }
}

/** How much of the control plane's account the pane keeps, newest last. */
const FEED_KEPT = 8

/**
 * One more line of the control plane's account, newest last.
 *
 * A task replaces the line its own id already holds -- a start that comes after
 * a run's state named the task updates it rather than drawing it twice.
 */
function pushFeed(state: PaneState, entry: FeedEntry): void {
  const taskId = entry.what === 'task' ? entry.taskId : ''

  state.feed = [
    ...state.feed.filter(row => !(row.what === 'task' && row.taskId === taskId)),
    entry,
  ].slice(-FEED_KEPT)
}

/** The task line a task id already holds, if the pane has one. */
function feedTaskOf(state: PaneState, taskId: string): Extract<FeedEntry, { what: 'task' }> | undefined {
  return state.feed.find((row): row is Extract<FeedEntry, { what: 'task' }> => row.what === 'task' && row.taskId === taskId)
}

/**
 * Read the run's state back into the pane's account of its tasks.
 *
 * The state is the account the pane reconciles by, because it is the one the
 * run itself keeps: a task it names that the pane never watched start (a pane
 * attached mid-run) is still drawn as running, with no start to time it from;
 * a task the pane watched start but the state no longer names has ended,
 * however its end went unwitnessed.
 *
 * The state is also said again while a task runs -- and a bench round carries
 * the live count of the requests it has finished -- so a line the pane already
 * holds is updated with what the state last said, not left at what it said when
 * the task began.
 */
function reconcileFeed(state: PaneState): void {
  const running = new Set(state.running.map(task => task.taskId))

  for (const task of state.running) {
    if (task.taskId === '') {
      continue
    }

    const held = feedTaskOf(state, task.taskId)

    if (held === undefined) {
      pushFeed(state, {
        what: 'task',
        taskId: task.taskId,
        taskKind: task.taskKind,
        isRunning: true,
        startedAtMs: 0,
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
    } else if (held.isRunning) {
      held.requests = task.requests
      held.total = task.total
    }
  }

  for (const row of state.feed) {
    if (row.what === 'task' && row.isRunning && !running.has(row.taskId)) {
      row.isRunning = false
      row.status = 'ended'
    }
  }
}

/** The agent a row is about, made on first sight so an out-of-order row still lands. */
function agentOf(state: PaneState, invocationId: string): AgentView {
  const held = state.agents.get(invocationId)

  if (held !== undefined) {
    return held
  }

  const agent: AgentView = {
    invocationId,
    shortId: shortId(invocationId),
    parentInvocationId: null,
    role: 'agent',
    agentId: null,
    source: 'pending',
    status: '',
    finalText: '',
    error: '',
    toolCount: 0,
    runningTools: 0,
    openTools: new Map(),
    seenTools: new Set(),
    lastLine: '',
    lines: [],
    updatedAt: 0,
  }

  state.agents.set(invocationId, agent)
  state.order = [...state.order, invocationId]

  // Every agent opens as it appears. A live run grows an agent at a time, and a
  // row that arrives folded says nothing about the work it just started; what a
  // person closes stays closed, since this only runs the once, at discovery.
  state.expanded.add(invocationId)

  return agent
}

function push(agent: AgentView, line: ActivityLine): ActivityLine {
  // An agent's own words are not thrown away as it goes on: the whole account
  // is kept, and the pane -- not the record -- decides what fits on the screen.
  // A cap here is the one a person notices: the opening they scrolled back to
  // read is gone, replaced by more of the same agent's later output.
  agent.lines = [...agent.lines, line]

  return line
}

/**
 * Take the result file's copy of the closing words out of the record.
 *
 * The copy was drawn only because the agent's own stream had said nothing yet;
 * now that it has, the record keeps one account. It is dropped wherever it sits
 * -- the pane may have heard the completion before the transcript's own last
 * message, or after it.
 */
function dropResultWords(agent: AgentView): void {
  if (!agent.lines.some(line => line.fromResult === true)) {
    return
  }

  agent.lines = agent.lines.filter(line => line.fromResult !== true)
}

/** The address of one growing block: the message it belongs to and the block it is. */
const partialKey = (msgId: string, blockIndex: unknown): string => {
  if (msgId === '' || typeof blockIndex !== 'number' || !Number.isFinite(blockIndex)) {
    return ''
  }

  return `${msgId}#${blockIndex}`
}

/**
 * Take the growing half of a message out of the record once the finished one
 * is here. A finished row names its own block and takes that one row; a
 * finished row that cannot say which block it was clears the lot -- a
 * message is done whole, so nothing of it is still growing.
 *
 * The two sources do not always spell a message's id the same way: the trace
 * redacts its ids, the transcript spells them out, so a finished row from one
 * cannot reach the row it replaces in the other by address. It takes the
 * partial of its own kind instead -- the sources cannot agree on the address,
 * but they agree on what grew, and one agent grows one message at a time.
 */
function dropPartials(agent: AgentView, key: string, kind?: 'text' | 'thinking'): void {
  if (!agent.lines.some(line => line.partial === true)) {
    return
  }

  if (key === '') {
    agent.lines = agent.lines.filter(line => line.partial !== true)

    return
  }

  const named = agent.lines.some(line => line.partial === true && line.uuid === key)
  const takes =
    named
      ? (line: ActivityLine) => line.partial === true && line.uuid === key
      : (line: ActivityLine) => line.partial === true && (kind === undefined || line.kind === kind)

  agent.lines = agent.lines.filter(line => !takes(line))
}

/** One row of the tree as the pane draws it: an agent and how deep it sits. */
export type TreeRow = { agent: AgentView; depth: number; children: number }

/**
 * The agents as a tree, parents before their children.
 *
 * Discovery order is kept where it already satisfies that, which it does in a
 * live run: an invocation is written after the one that spawned it. A parent
 * seen late still pulls its children under it, so a row is never orphaned by
 * the order the files happened to appear in.
 */
export function treeOf(state: PaneState): TreeRow[] {
  const children = new Map<string, string[]>()

  for (const id of state.order) {
    const agent = state.agents.get(id)

    if (agent === undefined) {
      continue
    }

    const parent = agent.parentInvocationId !== null && state.agents.has(agent.parentInvocationId)
      ? agent.parentInvocationId
      : ''

    children.set(parent, [...(children.get(parent) ?? []), id])
  }

  const rows: TreeRow[] = []
  const seen = new Set<string>()

  const walk = (parent: string, depth: number): void => {
    for (const id of children.get(parent) ?? []) {
      if (seen.has(id) || depth > 12) {
        continue
      }

      seen.add(id)

      const agent = state.agents.get(id)

      if (agent === undefined) {
        continue
      }

      rows.push({ agent, depth, children: (children.get(id) ?? []).length })
      walk(id, depth + 1)
    }
  }

  walk('', 0)

  // An agent whose parent never showed up is not lost: it is drawn at the top.
  for (const id of state.order) {
    const agent = state.agents.get(id)

    if (agent !== undefined && !seen.has(id)) {
      rows.push({ agent, depth: 0, children: (children.get(id) ?? []).length })
    }
  }

  return rows
}

export type Counts = {
  agents: number
  working: number
  done: number
  failed: number
  transcripts: number
  traces: number
  tools: number
}

export function countsOf(state: PaneState): Counts {
  let working = 0
  let done = 0
  let failed = 0
  let transcripts = 0
  let traces = 0
  let tools = 0

  for (const agent of state.agents.values()) {
    tools += agent.toolCount

    if (agent.status === '') {
      working += 1
    } else if (agent.status === 'completed') {
      done += 1
    } else {
      failed += 1
    }

    if (agent.source === 'claude-transcript') {
      transcripts += 1
    } else if (agent.source === 'msagent-trace') {
      traces += 1
    }
  }

  return { agents: state.agents.size, working, done, failed, transcripts, traces, tools }
}

/**
 * Open or close one step's outputs, the way an agent's row opens.
 *
 * A finished step folds to its own one line -- what it was and what it ended
 * with -- until a person asks for the rounds it ran; the current step opens
 * as the run enters it, and folds the same way.
 */
export function toggleStep(state: PaneState, key: string): void {
  if (key === '') {
    return
  }

  if (state.openSteps.has(key)) {
    state.openSteps.delete(key)

    return
  }

  state.openSteps.add(key)
}

/** Whether this step's own outputs are open under its line. */
export const isStepOpen = (state: PaneState, key: string): boolean => state.openSteps.has(key)

/**
 * Open or close one agent's activity, without touching the others.
 *
 * A person reads two agents side by side as often as one: closing what they
 * opened is their call, not a side effect of looking at something else.
 */
export function toggleExpanded(state: PaneState, invocationId: string): void {
  if (state.expanded.has(invocationId)) {
    state.expanded.delete(invocationId)

    return
  }

  state.expanded.add(invocationId)
}

/** Whether this agent's activity is open under its row. */
export const isExpanded = (state: PaneState, invocationId: string): boolean => state.expanded.has(invocationId)

/**
 * Close one agent's activity, whatever it was before.
 *
 * A finished agent folds itself up a few seconds after it is done: the row still
 * says what it did, and the space is better spent on the work that is running.
 */
export function foldAgent(state: PaneState, invocationId: string): void {
  state.expanded.delete(invocationId)
}

/** Close every agent's activity in one action. */
export function collapseAllAgents(state: PaneState): void {
  state.expanded.clear()
}

/** Open every agent's activity in one action. */
export function expandAllAgents(state: PaneState): void {
  for (const invocationId of state.agents.keys()) {
    state.expanded.add(invocationId)
  }
}

/**
 * Open or close one tool call under the line that made it.
 *
 * The native transcript keeps a call's result behind the row it answers; a pane
 * that dropped the result has no way back to it. This is that way back, and it
 * is per call, so opening a second call leaves the first one open.
 */
export function toggleCall(state: PaneState, toolUseId: string): void {
  if (toolUseId === '') {
    return
  }

  if (state.openCalls.has(toolUseId)) {
    state.openCalls.delete(toolUseId)

    return
  }

  state.openCalls.add(toolUseId)
}

/** Whether this call's own detail is open under its row. */
export const isCallOpen = (state: PaneState, toolUseId: string): boolean => state.openCalls.has(toolUseId)

/**
 * Open or close one thinking row, the same way a call opens.
 *
 * A thinking block is one line until it is asked for, the native `∴ Thinking`
 * row: its words are the reasoning behind the next line, not a message in
 * their own right, so they stay behind the summary the row already shows.
 */
export function toggleThink(state: PaneState, thinkId: string): void {
  if (thinkId === '') {
    return
  }

  if (state.openThinks.has(thinkId)) {
    state.openThinks.delete(thinkId)

    return
  }

  state.openThinks.add(thinkId)
}

/** Whether this thinking row's own words are open under it. */
export const isThinkOpen = (state: PaneState, thinkId: string): boolean => state.openThinks.has(thinkId)

/** The last lines of one agent's work, oldest first, as the detail block shows them. */
export function detailOf(agent: AgentView | null, rows: number): ActivityLine[] {
  if (agent === null || rows <= 0) {
    return []
  }

  return agent.lines.slice(-rows)
}

/** One line that says where the run stands, for the bar and the title. */
export function summaryOf(state: PaneState): string {
  const counts = countsOf(state)
  const where = state.phase === '' ? 'starting' : `${state.phase}${state.round === null ? '' : ` r${state.round}`}`
  // The step's own title, in the words the control plane chose for it: the
  // phase says where the machine sits, the title says what that is doing.
  const doing = state.step === null || state.step.title === '' ? '' : ` · ${state.step.title}`
  const stopped = state.stopped === '' ? '' : ` · ${state.stopped}`

  return `${state.runId === '' ? 'tuner' : state.runId} · ${where}${doing}${stopped} · ${counts.agents} agents (${counts.working} working)`
}

// ------------------------------------------------ agent 阶段与读数

/** Whether the phase is one a domain agent runs: the chain's slots, or the retired E′. */
export const isAgentPhase = (phase: string): boolean =>
  phase === 'E_PRIME_REPROFILE' || phase.startsWith('DOMAIN_')

/** The domain word a phase's slot runs: `kernel` for DOMAIN_KERNEL and E′, hyperparam for its own. */
export const domainWordOf = (phase: string): string =>
  phase === 'E_PRIME_REPROFILE' ? 'kernel' : phase.replace(/^DOMAIN_/, '').toLowerCase()

/**
 * The role ids a domain's slot may run under. The chain's own word names most
 * of them (`kernel` runs DOMAIN_KERNEL), but a slot's agent may register under
 * its own name -- the hyperparam slot's OptiX agent runs with role id `optix`
 * -- so the slot's registered entry is named here too, as the registry in the
 * frozen copy spells it (`BUILTIN_AGENTS`).
 */
const DOMAIN_ROLE_ALIASES: Record<string, readonly string[]> = {
  hyperparam: ['hyperparam', 'optix'],
}

/** Every role id a domain's slot may run under, the chain's own word first. */
export function agentRolesOfDomain(domain: string): readonly string[] {
  return DOMAIN_ROLE_ALIASES[domain] ?? [domain]
}

/**
 * Prefer the latest live invocation matching the phase's role. Once it ends,
 * keep the latest matching result visible. With no matching role, use a live root.
 */
export function agentOfPhase(state: PaneState): AgentView | null {
  if (!isAgentPhase(state.phase)) {
    return null
  }

  const roles = agentRolesOfDomain(domainWordOf(state.phase))
  let latest: AgentView | null = null
  let latestLive: AgentView | null = null
  for (const agent of state.agents.values()) {
    if (!roles.includes(agent.role)) {
      continue
    }
    latest = agent
    if (agent.status === '') {
      latestLive = agent
    }
  }

  return latestLive ?? latest ?? treeOf(state).find(row => row.depth === 0 && row.agent.status === '')?.agent ?? null
}

/**
 * The stages one agent's work walks, and how the pane reads where it stands.
 *
 * Two readings, by what the machine can say. The kernel role has a structured
 * account of its own (its role state's stages, written as it works), and that
 * account is the word -- the pane does not guess past it. Every other agent
 * has no machine account, so the pane reads the stage out of the agent's own
 * calls: a call that names a stage moves the reading on, one that names none
 * keeps the stage it found. That reading is the pane's, not the machine's
 * word; the live tail beside the breadcrumb always shows what the agent is
 * actually running now.
 *
 * Those agents walk one arc, the domain contract's -- `预检 → 准备 → 实测 →
 * 交卷` (validate-input, prepare, test, pack/deliver) -- because that is the
 * brief every domain role is handed. The kernel's walk words come from its
 * account, not from here.
 */
export type StageBook = {
  /** The words of the walk, in the order the work walks them. */
  words: readonly string[]
  /** Which stage one call speaks for, or -1 when it speaks for none. */
  classify: (call: ToolCall) => number
}

/** The domain contract's own arc, for every role the pane has not met: 预检 → 准备 → 实测 → 交卷. */
const DOMAIN_BOOK: StageBook = {
  words: ['预检', '准备', '实测', '交卷'],
  classify: (call) => {
    const said = `${call.name} ${call.arg} ${call.detail}`

    // 预检：入参核验。
    if (/validate-?input|input[-_]?inspec|preflight/.test(said)) {
      return 0
    }

    // 准备：候选与套件书写。
    if (call.name === 'Edit' || call.name === 'Write') {
      return 1
    }

    if (/domain_agents\S*\s+\S*prepare\b|\bprepare\b/.test(said)) {
      return 1
    }

    // 实测：试跑与测量。pd_round 是 optix 槽 PD 模式的逐轮实测
    // （原生 Skill 工作流，替代已退役的 pd_search trial）。
    if (/aisbench|ais_bench|\bbench|\btrial\b|\btest\b|--label\s|session\.py\s+run|pd[_-]round/.test(said)) {
      return 2
    }

    // 交卷：收口、导出、交付。
    if (/pack|deliver|export|negative-result|validate-output|SUBMIT_RESULT|exhausted|needs_input/.test(said)) {
      return 3
    }

    return -1
  },
}

/** Where an agent stands on the stages of its own walk, read out of its own calls. */
export type AgentStageView = {
  /** The words of this agent's own walk. */
  words: readonly string[]
  /** Which stage the reading stands on, into `words`; 0 before anything said. */
  at: number
  /** Which stages are behind it: a finished agent has them all. */
  done: boolean[]
  statuses?: readonly RoleStageStatus[]
  /** Whether the agent's work is still going (its own status says). */
  running: boolean
  /** The agent's own failure, when its status says one. */
  failed: boolean
  /** What the agent is running now, `Name(aim)`, one line; '' when nothing runs. */
  live: string
  /** The active quant evaluation's count, when the benchmark reports one. */
  sampleProgress?: string
}

/** What the agent is running now, `Name(aim)`, one line; '' when nothing runs. */
function liveTailOf(agent: AgentView): string {
  for (let index = agent.lines.length - 1; index >= 0; index -= 1) {
    const line = agent.lines[index]

    if (line.kind === 'tool' && line.call !== undefined && line.call.status === 'running') {
      return line.call.arg === '' ? toolName(line.call.name) : `${toolName(line.call.name)}(${line.call.arg})`
    }
  }

  return ''
}

type RoleStageStatus = 'done' | 'running' | 'failed' | 'pending'

/** Only a returned domain result can stand in for the final role heartbeat. */
function domainReceipt(step?: StepView, account?: KernelAccount | OptixAccount): string {
  if (!step) return ''
  const start = Math.max(Date.parse(account?.startedAt || '') || 0, Date.parse(step.startedAt) || 0)
  const collected = step.outputs.findLast(output => output.kind === 'domain.collect' && !!output.data)
  let collectedStatus = ''
  if (collected && !(Date.parse(collected.at) < start)) {
    const data = collected.data as Row
    const exit = data.kernel_exit as Row | undefined
    if (exit?.attempt_id && account?.executionId && exit.attempt_id !== account.executionId) return ''
    if (exit?.state === 'failed' && (account?.executionStatus !== 'completed' ||
      (account?.executionId && exit.attempt_id === account.executionId))) return 'failed'
    collectedStatus = text(data.status)
  }
  // A later attempt can append a result to the same workflow step.
  if (account?.executionStatus === 'completed') return ''
  if (collectedStatus) return collectedStatus
  if (step.status !== 'done' && step.status !== 'blocked' && step.status !== 'failed') return ''
  if (Date.parse(step.endedAt) < start) return ''
  return text(step.metrics?.status) || (step.status === 'failed' ? 'failed' : '')
}

const returnedNormally = (status: string): boolean => ['completed', 'partial', 'needs_input', 'exhausted'].includes(status)

export function completedRoleStages(step?: StepView): readonly string[] {
  return step?.roleStages && returnedNormally(domainReceipt(step)) ? step.roleStages : []
}

/** Project a role's reports onto its ordered stages without changing the run's state. */
export function roleStageStatuses(account: KernelAccount | OptixAccount, workflowStep?: StepView): RoleStageStatus[] {
  const { stages } = account
  const reached = stages.findLastIndex(stage => stage.visit > 0 || stage.status !== 'pending')
  let current = stages.findIndex(stage => (stage.key || stage.id) === account.stage)
  if (current < 0) {
    // Older bridge rows may have translated labels without the runtime stage keys.
    current = stages.findLastIndex(stage => ['running', 'failed', 'interrupted'].includes(stage.status))
    if (current < 0 && account.stage) current = reached
  }
  const furthest = Math.max(reached, current)
  const receipt = domainReceipt(workflowStep, account)
  const abnormal = ['failed', 'interrupted', 'cancelled', 'timed_out', 'crashed']
  const failed = stages[current]?.status === 'failed' || account.error !== '' || abnormal.includes(account.executionStatus) ||
    account.domainStatus === 'failed' || account.deliveryCheck === 'failed' || abnormal.includes(receipt)
  const delivered = !failed && (account.executionStatus === 'completed' ||
    returnedNormally(receipt))

  return stages.map((stage, index) => {
    if (stage.status === 'failed' || (failed && index === current)) return 'failed'
    if (delivered) return 'done'
    if (index === current && (stage.status === 'running' || stage.status === 'pending')) return 'running'
    if (index < furthest || ['done', 'completed', 'skipped'].includes(stage.status)) return 'done'
    return 'pending'
  })
}

/**
 * An agent's reading taken from its own account, the same deal for every slot
 * that keeps one: the stages its protocol state wrote, the step and message it
 * says, and the live tail the account's words replace while it is still at it.
 * A normal domain result closes the stages even when the agent wrote no state.
 */
function accountStageOf(agent: AgentView, account: KernelAccount | OptixAccount | null, step?: StepView): AgentStageView {
  const tail = clip(liveTailOf(agent), 60)
  if (account === null) {
    const words = completedRoleStages(step)
    if (words.length > 0) {
      return { words, at: words.length - 1, statuses: words.map(() => 'done'), done: words.map(() => true), running: false, failed: false, live: '' }
    }
    return { words: [], at: 0, done: [], running: agent.status === '', failed: agent.status === 'failed', live: tail }
  }

  const statuses = roleStageStatuses(account, step)
  const active = statuses.indexOf('running')
  const failure = statuses.lastIndexOf('failed')
  const at = active >= 0 ? active : failure >= 0 ? failure : Math.max(0, statuses.lastIndexOf('done'))
  const said = [account.step, account.message].filter(part => part !== '').join(' · ')
  const live = active >= 0 && said !== '' ? clip(said, 60) : tail
  return {
    words: account.stages.map(stage => stage.id), at, statuses,
    done: statuses.map(status => status === 'done'), running: active >= 0, failed: failure >= 0, live,
  }
}

/**
 * The stages of an agent's work, as its own calls place them.
 *
 * The reading walks the agent's calls newest last and never goes backward --
 * a run that reworks a proposal after a measurement reads as past the
 * measurement, and the live tail is what corrects the reading. A call the
 * patterns do not name (a Read, a Grep) keeps the stage it found: most of an
 * agent's calls speak for no stage, and a breadcrumb that jumped home on
 * every file read would say less than one that stays where the work is.
 *
 * The kernel is one exception: it has an account of its own (its role
 * state), and its reading comes from that account, not from its calls. The
 * hyperparam agent and the quant agent are the others: their protocols keep
 * the same kind of account, so their readings come from those too.
 */
export function agentStageOf(
  agent: AgentView,
  kernel: KernelAccount | null = null,
  optix: OptixAccount | null = null,
  quant: QuantAccount | null = null,
  step?: StepView,
): AgentStageView {
  if (agent.role === 'kernel') {
    return accountStageOf(agent, kernel, step)
  }

  if (agent.role === 'optix') {
    return accountStageOf(agent, optix, step)
  }

  if (agent.role === 'quant') {
    const stage = accountStageOf(agent, quant, step)
    const progress = quant?.stepProgress
    if (stage.running && quant?.executionStatus === 'running' &&
        (quant.stage === 'fp_eval' || quant.stage === 'evaluate') && progress?.unit === 'samples') {
      return { ...stage, sampleProgress: `${progress.completed}/${progress.total} 题` }
    }
    return stage
  }

  const book = DOMAIN_BOOK
  let at = -1

  for (const line of agent.lines) {
    if (line.kind !== 'tool' || line.call === undefined) {
      continue
    }

    const stage = book.classify(line.call)

    if (stage > at) {
      at = stage
    }
  }

  const current = at < 0 ? 0 : at
  const running = agent.status === ''
  const failed = agent.status === 'failed'
  const done = book.words.map((_, index) =>
    agent.status === 'completed' ? true : index < current,
  )

  return { words: book.words, at: current, done, running, failed, live: clip(liveTailOf(agent), 60) }
}

/** One measured fact of the run, as its own account said it. */
export type MeasureRow = {
  /** The step's own key, the address the row keeps. */
  key: string
  /** The step's own title, the label a person reads. */
  label: string
  /** The step's one line: its summary, or the numbers its metrics say. */
  text: string
}

/** The run's own numbers, as the rows behind the 读数 rule. */
export type Measures = {
  /** One row a step that ended with something to say, oldest first. */
  rows: MeasureRow[]
}

/** The words a known metric key reads as, in the order a person wants them. */
const METRIC_WORDS: readonly { key: string; say: (value: number | string) => string }[] = [
  { key: 'goal_throughput_pct', say: value => `目标：吞吐提升 ${signedPct(value)}` },
  { key: 'throughput_median', say: value => `吞吐 ${oneDecimal(value)} tok/s` },
  // 精度 is an evaluation's own score (AISBench GPQA accuracy, out of a
  // hundred), a different thing from 精度一致 (the golden frames' agreement):
  // the one says how well the model answers, the other how stable the build's
  // readings are.
  { key: 'gpqa_accuracy_pct', say: value => `精度 ${oneDecimal(value)}%` },
  { key: 'golden_consistency', say: value => `精度一致 ${pct(value)}%` },
  { key: 'ttft_median_ms', say: value => `TTFT ${briefMs(value)} ms` },
  { key: 'tpot_median_ms', say: value => `TPOT ${briefMs(value)} ms` },
  // The words below are what a finished optimization has to say for itself: the
  // reading it measured on the optimized build, and the gains against anchors.
  // Process counts alone -- a status, a number of proposals -- are not readings:
  // a step that has only them to say leaves the block to the steps with numbers
  // (its own account stays on the step rows above).
  { key: 'measured_throughput_median', say: value => `吞吐 ${oneDecimal(value)} tok/s` },
  { key: 'claimed_e2e_delta_pct', say: value => `吞吐增量 ${signedPct(value)}` },
  { key: 'round_delta_pct', say: value => `实测 ${signedPct(value)}` },
  { key: 'measured_ttft_ms', say: value => `TTFT ${briefMs(value)} ms` },
  { key: 'measured_tpot_ms', say: value => `TPOT ${briefMs(value)} ms` },
  { key: 'cumulative_vs_session_baseline_pct', say: value => `对基线累计 ${signedPct(value)}` },
  { key: 'cumulative_gain_pct', say: value => `累计收益 ${signedPct(value)}` },
  // 终测读数（D5/§11）：吞吐与精度「相对基线」的差值。pp 是绝对百分点，
  // 与相对百分比用不同格式函数，避免把 2pp 读成 2%。
  { key: 'throughput_delta_pct', say: value => `吞吐 vs 基线 ${signedPct(value)}` },
  { key: 'accuracy_drift_pp', say: value => `精度 vs 基线 ${signedPp(value)}` },
]

const signedPct = (value: number | string): string => {
  const held = typeof value === 'number' ? value : Number(value)

  return Number.isFinite(held) ? `${held > 0 ? '+' : ''}${oneDecimal(held)}%` : String(value)
}

const signedPp = (value: number | string): string => {
  const held = typeof value === 'number' ? value : Number(value)

  return Number.isFinite(held) ? `${held > 0 ? '+' : ''}${oneDecimal(held)}pp` : String(value)
}

const oneDecimal = (value: number | string): string => {
  const held = typeof value === 'number' ? value : Number(value)

  return Number.isFinite(held) ? String(Math.round(held * 10) / 10) : String(value)
}

const briefMs = (value: number | string): string => {
  const held = typeof value === 'number' ? value : Number(value)

  if (!Number.isFinite(held)) {
    return String(value)
  }

  return String(Math.abs(held) >= 100 ? Math.round(held) : Math.round(held * 10) / 10)
}

const pct = (value: number | string): string => {
  const held = typeof value === 'number' ? value : Number(value)

  return Number.isFinite(held) ? String(Math.round(held * 100)) : String(value)
}

/** The numbers a step ended with, as one line; '' when it said none. */
function metricDigest(metrics: Record<string, number | string> | null): string {
  if (metrics === null) {
    return ''
  }

  return METRIC_WORDS.filter(word => metrics[word.key] !== undefined && metrics[word.key] !== null)
    .map(word => word.say(metrics[word.key]))
    .join(' · ')
}

/**
 * The quant slot's two numbers, as its own protocol account says them: the
 * accuracy baseline the FP run measured (基线精度) and the best score a
 * candidate round has measured (候选最高精度), independently of delivery.
 * With neither measurement, the row reads like any other agent's.
 * A run whose workspace state is gone keeps the two
 * numbers its close wrote into the step's own metrics (`quant_*_accuracy_pct`),
 * so a reloaded run reads the same numbers the live one did.
 */
function quantReadingOf(
  account: QuantAccount | null,
  metrics: Record<string, number | string> | null,
): string {
  const held = metrics ?? {}
  const baseline = account === null ? held.quant_baseline_accuracy_pct : account.baseline ?? held.quant_baseline_accuracy_pct
  const best = account === null ? held.quant_best_accuracy_pct : account.best ?? held.quant_best_accuracy_pct
  const bits: string[] = []

  if (isNumberish(baseline)) {
    bits.push(`基线精度 ${oneDecimal(baseline)}%`)
  }

  if (isNumberish(best)) {
    bits.push(`候选最高精度 ${oneDecimal(best)}%`)
  }

  return bits.join(' · ')
}

/** Whether a metric is a number the pane may say (a number, or a numeric string). */
const isNumberish = (value: unknown): value is number | string =>
  typeof value === 'number'
    ? Number.isFinite(value)
    : typeof value === 'string' && value.trim() !== '' && Number.isFinite(Number(value))

/**
 * The run's own numbers, gathered in one place.
 *
 * A row here is a reading, not an account: a step that ended with numbers keeps
 * its row -- the summary is the control plane's own one line for it, and a step
 * that ended with numbers but no words has them said by the known keys instead.
 * A step that ended with process words only -- a stub that handed over a
 * proposal, a domain that never delivered, a close that filed its report --
 * keeps its account on the step rows above and leaves this block to the steps
 * that measured something. A blocked step keeps its row whatever it says: it is
 * the run asking for a person, and its words are why. The goal lives on the
 * goal-declaring step's own row, the environment check is no reading.
 */
export function measuresOf(state: PaneState): Measures {
  const rows: MeasureRow[] = []

  for (const step of orderedStepsOf(state)) {
    // The quant slot's numbers are its own account's, said while it works: the
    // accuracy baseline its evaluation measured and the best a quantized round
    // has reached. They exist before the slot closes, so they are read before
    // the "did the step end" gate below; a slot with no reading yet (the agent
    // has not written its state, or its metrics are still empty) keeps the
    // ordinary walk -- a domain row that has nothing to read says 无结果, not 0.
    const quant = step.key === 'quant' ? quantReadingOf(state.quant, step.metrics) : ''

    if (step.status !== 'done' && step.status !== 'blocked' && quant === '') {
      continue
    }

    // The block is for what the run measured. The goal it declared lives on
    // its own step's row, and the environment it checked is no reading at all
    // -- neither keeps a row here.
    if (step.key === 'initialization' || step.key === 'preflight') {
      continue
    }

    if (quant !== '') {
      rows.push({ key: step.key, label: step.title === '' ? step.key : step.title, text: quant })
      continue
    }

    // A step with no reading to its name -- a delivery without numbers, a
    // domain that never delivered, a close that only filed its report -- is
    // process, and its words stay on the step rows above. Only a blocked step
    // keeps a row on its words alone: it is the run stopped, asking for a
    // person, and its words are the reason.
    const digest = metricDigest(step.metrics)
    const isBlocked = step.status === 'blocked'

    // An agent's step (a DOMAIN_* slot): the block is where a person reads what
    // each optimization came to, so a finished slot keeps its row even when it
    // measured nothing -- 无结果 -- beside the steps that did.
    const isAgent = step.phase.startsWith('DOMAIN_')

    if (digest === '' && !isBlocked && !isAgent) {
      continue
    }

    // A row is a reading, not the control plane's sentence for the step. The
    // digest says only what was measured, in one wording every step shares; the
    // summary carries who did what besides -- an agent completed, a proposal
    // count, a round tag -- and that account stays on the step rows above.
    let text = digest

    if (text === '' && isBlocked && step.summary !== '') {
      // A blocked step keeps its own words: it is the run stopped to ask a
      // person, and its words are the reason it stopped.
      text = step.summary
    }

    if (text === '' && isAgent) {
      // A finished agent step that measured nothing still says itself: an
      // optimization that produced no numbers is itself something to read
      // here, and the why stays on the step rows above.
      text = '无结果'
    }

    if (text !== '') {
      rows.push({ key: step.key, label: step.title === '' ? step.key : step.title, text })
    }
  }

  return { rows }
}
