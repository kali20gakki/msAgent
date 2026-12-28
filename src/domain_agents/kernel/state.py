"""`python -m domain_agents.kernel.state` 入口——状态机 CLI 薄包装。"""

from .state_machine.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
