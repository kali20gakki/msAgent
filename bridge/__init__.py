"""The read-only bridge between an msagent Tuner run and the plugin's pane.

The bridge never drives the Tuner control plane. It starts a run only when it is
asked to, writes nothing into a run directory but its own log folder, and turns
the four files a run leaves on disk into one line-per-event protocol
(``msagent-pane/v1``) on stdout.
"""

from .protocol import SCHEMA, Emitter, event

__all__ = ["SCHEMA", "Emitter", "event"]
