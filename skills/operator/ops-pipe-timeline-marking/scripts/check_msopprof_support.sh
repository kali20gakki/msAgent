#!/usr/bin/env bash
# Check whether the installed msopprof supports native PipeTimeline region-name
# mapping through --custom-input.
#
# Usage:
#   bash check_msopprof_support.sh [msopprof-path]
#
# Exit codes:
#   0 = supported
#   1 = unsupported
#   2 = msopprof not found / help failed

set -u

MSO="${1:-msopprof}"

if ! command -v "$MSO" >/dev/null 2>&1; then
    echo "msopprof not found: $MSO" >&2
    exit 2
fi

help_text="$("$MSO" --help 2>&1)" || {
    echo "failed to read msopprof --help" >&2
    exit 2
}

if printf '%s\n' "$help_text" | grep -A3 -- '--custom-input' | grep -q 'Supports timeline interval mapping'; then
    echo "supported: --custom-input can map PipeTimeline interval names"
    exit 0
fi

echo "unsupported: this msopprof does not advertise 'Supports timeline interval mapping'"
exit 1
