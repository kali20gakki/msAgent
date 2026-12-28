/**
 * The model a run is named after, read from the run's own e2e config.
 *
 * `tuner run --model` is a name for the run (its directory and its records),
 * not a fact about the service: the config already says what is being served
 * (`served_model_name`, or the directory `model_path` points at). Reading it
 * here is what lets the command be typed with no flag at all -- the plugin
 * asks the config it is about to run instead of asking the person to repeat
 * what the config says.
 *
 * Only the top-level scalars are read: a key indented under a section (say an
 * `aisbench:` block that also carries a `model_path`) belongs to that section
 * and says nothing about this run's name.
 */

/** The model the config serves: `served_model_name`, else the last part of `model_path`. */
export function modelOfConfig(text: string): string {
  let modelPath = ''

  for (const line of String(text ?? '').split('\n')) {
    // Indented lines belong to a section; blank lines and whole-line comments say nothing.
    if (line === '' || /^\s/.test(line)) {
      continue
    }

    const at = line.indexOf(':')

    if (at <= 0) {
      continue
    }

    const key = line.slice(0, at).trim()
    const value = scalarOf(line.slice(at + 1))

    if (value === '') {
      continue
    }

    if (key === 'served_model_name') {
      return value
    }

    if (key === 'model_path' && modelPath === '') {
      modelPath = value
    }
  }

  const parts = modelPath.replace(/\\/g, '/').split('/').filter(part => part !== '')

  return parts.length === 0 ? '' : (parts[parts.length - 1] ?? '')
}

/** A scalar without its quotes or a trailing comment: `"Qwen3-0.6B"` and `Qwen3-0.6B # 注释` both read as the name. */
function scalarOf(raw: string): string {
  const text = raw.trim()
  const quoted = /^(['"])(.*?)\1/.exec(text)

  if (quoted !== null) {
    return (quoted[2] ?? '').trim()
  }

  return (text.split(' #')[0] ?? '').trim()
}
