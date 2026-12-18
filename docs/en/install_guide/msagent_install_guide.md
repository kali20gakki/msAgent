# msAgent Installation Guide

## 1. Installation Notes

This document is intended for users who are new to MindStudio-Agent and helps you complete the msAgent installation.

You are advised to use [one-click installation](#31-one-click-installation). It automatically installs the latest version of `mindstudio-agent` without conflicting with the existing environment.

[Source code installation](#32-source-code-installation) is also supported.

> One-click installation uses an isolated uv tool environment by default. If uv installation fails and you choose the virtual environment fallback, it installs into a separate venv. Uninstall according to the actual installation method. For the commands, see [Selecting the Upgrade and Uninstall Command by Installation Method](#52-selecting-the-upgrade-and-uninstall-command-by-installation-method).

## 2. Environment Requirements

- **No Python installation is required in advance**: One-click installation automatically downloads the required Python version (`>= 3.11`).

- `glibc >= 2.34`

  This is required to satisfy the dependency of the `trace_processor` binary in `msprof-mcp`. Recommended operating systems are `Ubuntu >= 21.10` and `openEuler >= 21.09`. For other operating systems, check the requirements yourself.

- Before using this tool in an Ascend NPU environment, install the Ascend NPU driver and CANN software (including the Toolkit and ops packages), and configure the environment variables. For details, see [CANN Quick Installation](https://www.hiascend.com/en-sg/cann/download).
- On Windows, you do not need to install the Ascend NPU driver or CANN in advance to install and start this tool.

## 3. Installation Methods

### 3.1 One-Click Installation

> **Default installation method**: An isolated uv tool environment (the installer runs `uv tool install`), without going through pip. If uv installation fails, the installer usually asks whether to use the virtual environment fallback. If `MSAGENT_YES=1` is set, it automatically selects the fallback. If `MSAGENT_NO_FALLBACK=1` is set, it skips the fallback. The fallback installs into a separate venv, and the default path is `~\.msagent-venv` (on Linux/macOS, `~/.msagent-venv`). You can also specify the path with `MSAGENT_FALLBACK_VENV`. For the upgrade and uninstall commands, see [Selecting the Upgrade and Uninstall Command by Installation Method](#52-selecting-the-upgrade-and-uninstall-command-by-installation-method).

The installer uses a domestic mirror by default for fast installation. If the mirror has not synchronized the latest version, the installer automatically switches to the official PyPI to obtain the latest version.

**Linux/macOS/WSL:**

```shell
curl -LsSf https://raw.gitcode.com/Ascend/msagent/raw/26.3.0/scripts/install.sh | bash
```

**Windows (PowerShell 5.1 or later):**

```powershell
irm https://raw.gitcode.com/Ascend/msagent/raw/26.3.0/scripts/install.ps1 | iex
```

Run the following command. If the msAgent version is displayed, the installation is successful.

```shell
msagent --version
```

> If `msagent: command not found` is prompted, run the command printed at the end of the installer log (usually `source ~/.bashrc`) or reopen the terminal. For details, see [What to Do If `command not found` Is Prompted After Installation](#41-what-to-do-if-command-not-found-is-prompted-after-installation).

#### Common Environment Variables (Optional)

| Variable | Description |
| --- | --- |
| MSAGENT_VERSION | Installs a specified version, for example `MSAGENT_VERSION=26.1.0` (the latest version is installed by default). |
| MSAGENT_INDEX | Specifies the PyPI mirror address, for example `MSAGENT_INDEX=https://pypi.org/simple`. |
| MSAGENT_PYTHON | The Python version used by the tool environment (default: 3.11) |
| MSAGENT_NO_MODIFY_PATH | Skips PATH modification when set to `1` (you configure PATH yourself). |
| MSAGENT_NO_FALLBACK | When set to `1`, does not ask whether to fall back to the virtual environment after uv installation fails. |
| MSAGENT_FALLBACK_VENV | Specifies the installation path for the virtual environment fallback (the default is `~/.msagent-venv` on Linux/macOS, and `%USERPROFILE%\.msagent-venv` on Windows). |
| MSAGENT_YES | Runs automatically without interaction when set to `1` (for CI and unattended scenarios). |

> Note: To force a specific source, set `MSAGENT_INDEX=<index>`.

### 3.2 Source Code Installation

> **Installation method**: `pip install` into the current Python environment (a mirror container or a virtual environment). For upgrade, run `pip install -U` with a rebuilt wheel. For uninstall, run `pip uninstall mindstudio-agent` in that environment. For details, see [Selecting the Upgrade and Uninstall Command by Installation Method](#52-selecting-the-upgrade-and-uninstall-command-by-installation-method).

#### 3.2.1 Environment Setup

All source code compilation uses the MindStudio standard build environment.

- For daily development or when using a released image, see the [MindStudio Tool Development Environment Installation Guide](https://gitcode.com/Ascend/msot/blob/26.3.0/docs/en/common/dev_env_setup.md).
- When you need to reproduce the environment from the base operating system or perform source code build verification or unit test verification, you must refer to the [MindStudio Unified Build Image Creation Guide](https://gitcode.com/Ascend/msot/blob/26.3.0/docs/en/common/docker_image_build_guide.md) to build an environment image on site from the openEuler base image.

The source code compilation and unit test commands in the rest of this document are all run in the containers of the specified image or the environment image built on site. The CANN software package version, GCC version, and Python version follow the Unified Build Image Creation Guide. This repository does not maintain them separately.

After the image build is complete, you must use the `ctr_in.py` command provided in Chapter 7 of the Unified Build Image Creation Guide to start and enter the container in an interactive terminal. Do not use a common `docker run` command to create a container, and do not use `docker exec <container_name> bash -c '<command>'` as a replacement for the interactive environment. Otherwise, the Python, GCC, and CANN environment initialization may be skipped.

#### 3.2.2 Compiling and Installing

1. After entering the interactive container shell opened by `ctr_in.py`, run the following command to clone this repository:

   ```bash
   cd ~
   git clone https://gitcode.com/Ascend/msagent.git -b 26.3.0
   ```

2. Stay in the same interactive container shell opened by `ctr_in.py`, and run the following command in the repository root directory to automatically download dependencies and build the project:

   ```bash
   cd ~/msagent
   python3 build.py
   ```

3. After a successful build, the installation package is generated in the `artifacts/` directory. Run the following command to install it:

   ```shell
   pip install artifacts/mindstudio_agent-{version}-py3-none-any.whl
   ```

   After the installation is complete, if the following information is displayed, the software is installed successfully.

   ```ColdFusion
   Successfully installed mindstudio-agent-{version}
   ```

   The default build installs `uv`. If `uv` is already installed locally, you can run `python3 build.py local` to skip the installation.

#### 3.2.3 Running Unit Tests (Optional)

This step is not required for installation. To verify the basic functions of the code, run the following command in the repository root directory:

```shell
python3 build.py test
```

This command installs `uv` and runs the test cases in `tests/ut` and `tests/skills`. The `uv run` in `scripts/run_ut.sh` automatically prepares the test dependencies. If `uv` is already installed locally, you can run `python3 build.py test local` to skip the installation. If the command returns 0 and no test case fails, the unit tests pass.

## 4. Verifying the Installation

After the installation is complete, run the following commands to verify that the tool is available:

```shell
msagent --version
msagent --help
```

If the commands output the version information and help information, the installation is successful.

### 4.1 What to Do If `command not found` Is Prompted After Installation

The installer only writes the uv tool directory to the shell startup file and does not modify the currently open terminal. Therefore, if you run `msagent` immediately after the installation, `command not found` is prompted.

1. Run the command printed at the end of the installer log (usually `source ~/.bashrc`, but use the startup file actually printed in the log), or reopen the terminal.
2. If the log prompts "add \<tool directory\> to PATH yourself" (for example, when `MSAGENT_NO_MODIFY_PATH=1` is set, the startup file is not writable, or the Windows user-level PATH does not take effect), set it manually:

   ```shell
   export PATH="$(uv tool dir --bin):${PATH}"                       # Takes effect in the current session
   echo "export PATH=\"$(uv tool dir --bin):\$PATH\"" >> ~/.bashrc  # Persists the setting
   ```

   Windows: In PowerShell, use `$env:PATH = "$(uv tool dir --bin);$env:PATH"`. In cmd, use `set PATH=<tool directory>;%PATH%`.
3. Run `msagent --version` again to verify.

> Unless you want to manage PATH yourself, do not set `MSAGENT_NO_MODIFY_PATH=1` (see §3.1 Common Environment Variables).

### 4.2 How to Clean Up After a Windows One-Click Installation Failure

After an installation failure, you can run the following command in PowerShell to remove the msagent uv tool environment (if the installation has not succeeded, you can ignore the prompt that the tool is not found):

```powershell
uv tool uninstall mindstudio-agent
```

You need to uninstall the version in the venv only if you chose the virtual environment fallback after uv installation failed. The default path is as follows. If you have set `MSAGENT_FALLBACK_VENV`, replace the path in the command with the actual path that was specified at that time:

```powershell
& "$env:USERPROFILE\.msagent-venv\Scripts\pip.exe" uninstall -y mindstudio-agent
```

The preceding operations do not uninstall uv or Python and do not delete the user configuration and running data in `~\.msagent`. Do not delete the entire directory unless you confirm that the virtual environment is used only for msagent.

## 5. Upgrade and Uninstall

`msagent` saves the user configuration and running state in `MSAGENT_HOME` (default: `~/.msagent/`) and does not generate a new `.msagent/` in the working directory.

Automatic migration of the `.msagent` directory of an old project is not provided at the current stage. When you upgrade or switch versions, retain the old directory. Do not delete the configuration directory as an upgrade step.

When you upgrade the version, pay attention to version compatibility. For details, see the [Release Notes](https://gitcode.com/Ascend/release-management/blob/master/MindStudio/26.3.0/release_notes.md).

### 5.1 Checking the Current Installation Method

The upgrade and uninstall commands vary by installation method. Check your installation first:

```shell
uv tool list                # Contains mindstudio-agent → uv tool method (one-click installation uses this method by default)
command -v msagent          # Points to ~/.local/bin → uv tool method. Points to */venv/bin → virtual environment pip
pip show mindstudio-agent   # Has output → this pip environment also has one installed (the default location of source code installation)
```

One-click installation uses uv by default. Only when uv installation fails and you choose the virtual environment fallback is it installed into a venv through pip. Running `pip uninstall mindstudio-agent` for the uv tool environment does not uninstall that version.

### 5.2 Selecting the Upgrade and Uninstall Command by Installation Method

| Installation Method | Upgrade | Uninstall |
| --- | --- | --- |
| One-click installation default method/`uv tool install` (uv tool method) | Rerun the one-click installation command, or run `uv tool upgrade mindstudio-agent`. | uv tool uninstall mindstudio-agent |
| One-click installation virtual environment fallback | Run `install -U mindstudio-agent` with the pip in that venv. | Run `uninstall -y mindstudio-agent` with the pip in that venv. |
| Virtual environment + pip (for example, `~/.msagent-venv`) | `~/.msagent-venv/bin/pip install -U mindstudio-agent` | ~/.msagent-venv/bin/pip uninstall -y mindstudio-agent |
| pip in the current Python environment (source code installation) | `pip install -U mindstudio-agent` after rebuilding the wheel | pip uninstall mindstudio-agent |

The upgrade command for one-click installation is as follows:

```shell
curl -LsSf https://raw.gitcode.com/Ascend/msagent/raw/26.3.0/scripts/install.sh | bash
```

> The uv tool method and the pip method are separate. If both are installed, only one takes effect in PATH (the installer prompts about the shadowing). Confirm with `command -v msagent` as described in section 5.1 before you uninstall.
