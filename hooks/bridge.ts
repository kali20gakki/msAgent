/**
 * The bridge's stdout, as rows.
 *
 * The bridge writes one JSON object per line and flushes each: a chunk from the
 * stream can end anywhere, so a half line waits for the rest. A line that is
 * not JSON is counted and dropped rather than shown: a pane that renders a
 * mangled line teaches nobody anything, and one unreadable line must never end
 * a watch that is otherwise fine.
 */

import type { Row } from './model'

export class LineReader {
  private rest = ''
  private unreadable = 0
  private total = 0

  /** Lines that were not JSON since the reader was made. */
  get skipped(): number {
    return this.unreadable
  }

  /** Rows read since the reader was made. */
  get read(): number {
    return this.total
  }

  /** One chunk in, the rows it completed out. A trailing half line is kept. */
  push(chunk: string): Row[] {
    if (chunk === '') {
      return []
    }

    const joined = this.rest + chunk
    const parts = joined.split('\n')

    this.rest = parts.pop() ?? ''

    // A bridge that dies mid-line leaves a fragment that will never be JSON.
    if (this.rest.length > 1_000_000) {
      this.unreadable += 1
      this.rest = ''
    }

    const rows: Row[] = []

    for (const line of parts) {
      const trimmed = line.trim()

      if (trimmed === '') {
        continue
      }

      try {
        const parsed: unknown = JSON.parse(trimmed)

        if (parsed !== null && typeof parsed === 'object' && typeof (parsed as Row).kind === 'string') {
          rows.push(parsed as Row)
          this.total += 1
        } else {
          this.unreadable += 1
        }
      } catch {
        this.unreadable += 1
      }
    }

    return rows
  }

  /** Whatever a dying bridge left unterminated, if it is a whole row. */
  flush(): Row[] {
    const rest = this.rest

    this.rest = ''

    return rest.trim() === '' ? [] : this.push(`${rest}\n`)
  }
}

/** A chunk from `$.process.spawn`, whatever shape the engine hands over. */
export function chunkText(chunk: unknown): string {
  if (typeof chunk === 'string') {
    return chunk
  }

  if (chunk === null || typeof chunk !== 'object') {
    return ''
  }

  const holder = chunk as { text?: unknown; data?: unknown; chunk?: unknown }

  for (const candidate of [holder.text, holder.data, holder.chunk]) {
    if (typeof candidate === 'string') {
      return candidate
    }
  }

  return ''
}

/** How a spawn stream ends: the shape the engine returns from the generator. */
export function endedOf(value: unknown): { code: number | null; signal: string | null } {
  const ended = (value as { ended?: { code?: unknown; signal?: unknown } } | null)?.ended

  return {
    code: typeof ended?.code === 'number' ? ended.code : null,
    signal: typeof ended?.signal === 'string' ? ended.signal : null,
  }
}

/** The exit of a `$.process.run`, whichever of the two spellings the build returns. */
export function exitOf(result: unknown): { code: number | null; stdout: string; stderr: string } {
  const holder = (result ?? {}) as { code?: unknown; exitCode?: unknown; stdout?: unknown; stderr?: unknown }

  return {
    code: typeof holder.code === 'number' ? holder.code : typeof holder.exitCode === 'number' ? holder.exitCode : null,
    stdout: typeof holder.stdout === 'string' ? holder.stdout : '',
    stderr: typeof holder.stderr === 'string' ? holder.stderr : '',
  }
}
