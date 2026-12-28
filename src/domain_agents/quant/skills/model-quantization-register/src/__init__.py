from pathlib import Path


def get_flow_root() -> Path:
    """Installed flow root: the package directory itself.

    Contains graph.json, actions/, gates/, routing/, cases/, scripts/.
    """
    return Path(__file__).resolve().parent
