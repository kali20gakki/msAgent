# Permission Approval Guide

When the agent is about to run Shell commands or access directories outside the project, msagent decides whether confirmation is required based on the operation type, the current Shell approval mode, and the authorizations already granted in the project.

## Choosing a Shell Approval Mode

When you explore a new project, troubleshoot problems, or run unfamiliar scripts, choose Manual (`manual`). When you repeatedly run build, test, or data analysis tasks in trusted projects, you can choose Auto (`auto`) to reduce confirmations for routine operations.

| Operation the Agent Is About to Run | Manual | Auto |
| --- | --- | --- |
| Recognized read-only commands that write no output, for example `git status` | Run automatically | Run automatically |
| Ordinary commands or running a script directly, for example `python report.py` | Request confirmation, or apply a matching rule if one exists | Run by default, or apply a matching rule if one exists |
| Inline code or recognizable forms of dynamic execution, for example `python -c` | Request confirmation, or apply a matching rule if one exists | Run by default, or apply a matching rule if one exists |
| Commands recognized as dangerous, for example deleting files, elevating permissions, or pushing code | Confirm every time | Confirm every time |
| Commands recognized as prohibited | Reject outright | Reject outright |
| Recognized access to unauthorized external directories | Request directory authorization | Request directory authorization |

`Shift+Tab` in the input area switches the interactive tier that corresponds to `--approval-mode`. Use `/permissions mode` or `--execute-approval-mode` to control the Manual and Auto Shell modes.

## When Prompts Are Displayed

- **Selecting a Mode for the First Time**. If no Shell approval mode is specified at startup and the project has no saved mode, the interactive session prompts you to choose when it first needs to run a Shell command, and it saves the choice to the current project.
- **Confirming a Command**. For example, when you run `python report.py` for the first time in Manual mode and no applicable project rule exists, confirmation is required. Even with Auto enabled, explicitly dangerous commands still require confirmation.
- **Authorizing a Directory**. For example, the agent reads a data file outside the project through a file tool, or sets the Shell working directory to an unauthorized data directory. After a directory is approved, Shell commands are still evaluated against the current mode to decide whether confirmation is required. Therefore, a single operation may show a directory authorization first and then a command confirmation. Rejecting a directory authorization rejects the current call.

The directory check uses the current working directory and the nearest Git worktree root as the project scope. The checkable paths include explicit paths from file tools, the `cwd` or `workdir` of the Shell, explicit `cd` targets, and command path arguments that can be reliably parsed.

## Selecting the Authorization Scope in the Approval Panel

**Approve** and **Reject** apply only to the current call. You can save a rule only when the panel offers a project-level option. Choose based on the authorization scope in the prompt:

| Project-Level Rule | Subsequent Matching Scope |
| --- | --- |
| Exact command | The same command text. If the panel offers a long-term rejection option, you can also save a rejection rule. |
| Command family | The same form of dynamic execution, for example Python inline code, covers different code content in the same family. |
| Project script | The same interpreter and normalized script path. The rule still matches after the script arguments and the script content change. |
| External directory | The authorized directory and its subdirectories. After the directory is approved, commands are still handled by their own approval rules. |

Select **Always allow** only when you are willing to keep trusting the corresponding commands, code, or directories. Selecting **Switch to Auto Mode** in an eligible Manual command prompt approves the current command and saves Auto mode for the current project.

## Viewing, Switching, and Revoking Permissions

Use the following commands in an interactive session.

| Command | Purpose |
| --- | --- |
| /permissions | View the active mode, the mode source, and the project rules. |
| /permissions mode manual | Switch the current project to Manual. |
| /permissions mode auto | Switch the current project to Auto. |
| /permissions remove \<rule-id\> | Revoke a single project rule by the ID listed by `/permissions`. |
| /permissions clear-project | Clear the approval rules saved for the current project and keep the Shell approval mode. |
| /permissions explain \<command\> | View the command classification, the matching rules, and the command decision. This command analyzes only the command itself. |

You can also preset the mode to use at startup, for example:

```bash
msagent --execute-approval-mode manual
msagent --execute-approval-mode auto "Analyze the test results of the current project"
```

At startup, explicit parameters take precedence over the mode saved for the project. If neither is set, the interactive session asks when it first runs a Shell command. The project mode and rules are saved in `~/.msagent/state/projects/<project-id>/config.approval.json`. New processes for the same project and resumed sessions keep reading them, and other projects use their own settings.

## FAQ

**Why does Auto mode still prompt?** First check whether the panel is requesting directory authorization or confirming a dangerous command. You can use `/permissions explain <command>` to view the command decision. Directory authorization is determined separately by the path of the tool call.

**Why does it ask again after I approved it last time?** A one-time approval is not written to the project rules. If you have selected a project-level authorization, use `/permissions` to check the current project, the rule type, and the matching scope.

**How do I choose a mode for unattended tasks?** Presetting the mode with `--execute-approval-mode` skips the first selection. You are advised to verify the workflow and the required directory authorizations in an interactive session in advance. If a task requires manual confirmation, it still needs a terminal that can receive approval input.

Approval relies on recognizable commands and explicit paths. Environment variable expansion, dynamic code, and access inside scripts may not be recognized. An approved process still has the operating system user permissions of the account that runs msagent. Therefore, when operating system-level isolation is required, the runtime environment should provide it.
