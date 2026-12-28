/** Where the plugin sits, and what a typed path means, without a `process` global. */

/**
 * The plugin's own folder, from the module's URL.
 *
 * A mod is loaded from its file, so `hooks/register.ts` sits one level under the
 * folder that holds `bridge/`. The URL arrives percent-encoded (`%20` for a
 * space in a user name), and on Windows it carries a leading slash before the
 * drive letter: both are undone here rather than at each use.
 */
export function pluginRootOf(moduleUrl: string): string {
  const withoutFile = moduleUrl.replace(/^file:\/\//, '').replace(/\/hooks\/[^/]+$/, '')
  const decoded = decodeURIComponent(withoutFile)

  return decoded.replace(/^\/([A-Za-z]:)/, '$1')
}

/** An absolute path, or the one the session stands in. */
export function absoluteOf(cwd: string, path: string): string {
  const value = String(path ?? '').trim()

  if (value === '') {
    return cwd
  }

  if (value.startsWith('/') || /^[A-Za-z]:[\\/]/.test(value)) {
    return value.replace(/\\/g, '/')
  }

  const base = cwd.replace(/\\/g, '/').replace(/\/+$/, '')

  return `${base}/${value.replace(/^\.\//, '')}`
}

/** The last part of a path: a run is named by it. */
export function baseNameOf(path: string): string {
  const parts = String(path ?? '')
    .replace(/\\/g, '/')
    .split('/')
    .filter(part => part !== '')

  return parts.length === 0 ? '' : (parts[parts.length - 1] ?? '')
}
