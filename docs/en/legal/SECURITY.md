# MindStudio-Agent Security Statement

## System Security Hardening

You are advised to enable Address Space Layout Randomization (ASLR) level 2 on your system. ASLR level 2 is also known as full address space layout randomization. You can configure it as follows:

```bash
echo 2 > /proc/sys/kernel/randomize_va_space
```

## User Account Recommendations

You must ensure that you follow the principle of least privilege. For example, prevent other users from having write permission, and do not set file permissions to 666 or 777.

Before installing or using the tools, ensure that the `umask` value of the executing user is greater than or equal to 0027. Otherwise, issues such as configuration file read failures and excessive permissions of generated directories and files may occur.

The tools in this code repository are designed to be installed and used with low permissions. For security and least privilege purposes, do not operate any tool with high-privilege accounts such as the root account. You are advised to install and run the tools as a regular user.

`msagent` stores user configuration, approval rules, session state, and some runtime artifacts in local files under `MSAGENT_HOME` (default `~/.msagent/`). These files may contain user prompts, tool call parameters, audit records, trace content, and other runtime context. You are responsible for access control and backup protection of the local storage directory. Protect `MSAGENT_HOME` and the host where it resides according to your actual security requirements. Do not write unnecessary sensitive information, such as API keys, tokens, passwords, or Bearer credentials, in prompts, long-term memory, configuration files, or tool parameters.

This repository provides reference configurations for VS Code and devcontainer to facilitate development and debugging. Use them only to develop and debug this repository in a secure debugging environment. In addition, check the security of the configurations yourself and adjust them according to your actual needs.

## File Permission Control

You must ensure that the directory permissions are 750.

When you provide an input file to the tool, you are advised to ensure that the owner of the file is the same as the owner of the tool process, and that others cannot modify the file (including group and others). By default, files written by the tool are not writable by others. You can control the permissions of the generated files as needed.

You must implement proper permission control during installation and use. You are advised to refer to the following file permission reference table for configuration.

**File Permission Reference**

| Type | Maximum Linux Permission Reference |
|------|----------------------|
| User home directory | 750 (`rwxr-x---`) |
| Program files (including script files, library files, and so on) | 550 (`r-xr-x---`) |
| Program file directory | 550 (`r-xr-x---`) |
| Configuration file | 640 (`rw-r-----`) |
| Configuration file directory | 750 (`rwxr-x---`) |
| Log file (recorded or archived) | 440 (`r--r-----`) |
| Log file (being recorded) | 640 (`rw-r-----`) |
| Log file directory | 750 (`rwxr-x---`) |
| Debug file | 640 (`rw-r-----`) |
| Debug file directory | 750 (`rwxr-x---`) |
| Temporary file directory | 750 (`rwxr-x---`) |
| Maintenance and upgrade file directory | 770 (`rwxrwx---`) |
| Service data file | 640 (`rw-r-----`) |
| Service data file directory | 750 (`rwxr-x---`) |
| Key component, private key, certificate, and ciphertext file directory | 700 (`rwx------`) |
| Key component, private key, certificate, and encrypted ciphertext | 600 (`rw-------`) |
| Encryption and decryption interface and script | 500 (`r-x------`) |

## Command Approval and Authorization Risks

You bear the risks of executing commands you authorize. For approval settings, authorization scope, and operating boundaries, see [Permission Approval Guide](../user_guide/permission-approval-guide.md).

The current version of `msagent` does not generate `.msagent/` in your working directory, nor does it automatically modify `.git/info/exclude` or `.gitignore` to ignore these files. If you need to configure Git ignore rules, set them up yourself as needed.

## MCP Services and Third-Party Tool Risks

An MCP server is not a trusted sandbox. Local `stdio` MCP usually runs with the current user's permissions, while remote MCP may send the prompts, file content, tool parameters, or authentication information required by the call to third-party services.

Before you enable a service, review its source, commands, URL, request headers, and tool scope. Grant only the necessary permissions, and do not write unnecessary sensitive information. Timeout settings cannot replace isolation and permission control. You are responsible for the execution, data leakage, and compliance risks arising from configuring or calling MCP servers yourself.

## Vulnerability Security Statement

The MindStudio community attaches great importance to the security of the community edition and has appointed a vulnerability management specialist to handle vulnerability-related issues. In addition, to build a more secure AI full-process toolchain, we welcome your participation.

### Vulnerability Handling Process

For each security vulnerability, the MindStudio community assigns personnel to track and handle the vulnerability. The following figure shows the end-to-end process of vulnerability handling.

![Vulnerability handling process](../figures/vulnerability_handling_process.png)

The following sections focus on the vulnerability reporting, assessment, and disclosure processes.

### Vulnerability Reporting

You can contact the MindStudio community team by submitting an issue. We will immediately assign a dedicated security vulnerability specialist to contact you. Note that to ensure security, do not include specific information about security privacy in the issue.

**Response to Reports**

- The MindStudio community confirms, analyzes, and reports the security vulnerability within three working days, and starts the security handling process.
- After confirming the security vulnerability, the MindStudio security team distributes and follows up on the issue.
- During the classification, confirmation, fixing, and release of security vulnerabilities, we provide timely updates on the report.

### Vulnerability Assessment

The Common Vulnerability Scoring System (CVSS) is widely used in the industry to assess vulnerability severity. When MindStudio uses CVSS v3.1 for vulnerability assessment, it needs to set a vulnerability attack scenario and assess the vulnerability based on the actual impact in that attack scenario. Vulnerability severity assessment evaluates the difficulty of exploitation and the impact on confidentiality, integrity, and availability after exploitation, and generates a score.

#### Vulnerability Assessment Criteria

MindStudio uses the following vectors to assess the severity of a vulnerability:

- Attack vector (AV): indicates the "remoteness" of an attack and how a vulnerability can be exploited.
- Attack complexity (AC): describes the difficulty of executing an attack and the factors required for a successful attack.
- User interaction (UI): determines whether the attack requires user participation.
- Privileges required (PR): records the level of user authentication required for a successful attack.
- Scope (S): determines whether an attack can affect components with different permission levels.
- Confidentiality (C): measures the impact resulting from information disclosure to unauthorized parties.
- Integrity (I): measures the impact resulting from information tampering.
- Availability (A): measures the extent to which users are affected when they need to access data or services.

#### Assessment Principles

- Assess the severity level of a vulnerability, not the risk.
- The assessment must be based on an attack scenario where a successful attack can compromise the confidentiality, integrity, and availability of the system.
- When a security vulnerability has multiple attack scenarios, the attack scenario with the highest CVSS score (that is, with the greatest impact) shall prevail in the assessment.
- If a vulnerability exists in an embedded or invoked library, perform the assessment after determining the attack scenario based on how the library is used in the product.
- The CVSS score is 0 if the security defect cannot be triggered or does not affect confidentiality, integrity, and availability (CIA).

#### Assessment Steps

To assess the severity level of a vulnerability, perform the following steps:

1. Set a possible attack scenario and score based on this attack scenario.
2. Identify the vulnerable component and the affected component.
3. Select values for base metrics.
   - Select values for the exploitability metrics (attack vector, attack complexity, privileges required, user interaction, and scope) based on the vulnerable component.
   - Ensure that the impact metrics (confidentiality, integrity, and availability) reflect the impact on either the vulnerable component or the affected component, whichever is more severe.

#### Severity Rating Levels

| Severity Rating | CVSS Score | Vulnerability Fix Duration |
|------------------------------|--------------------|--------------|
| Critical | 9.0 to 10.0 | 7 days |
| High | 7.0 to 8.9 | 14 days |
| Medium | 4.0 to 6.9 | 30 days |
| Low | 0.1 to 3.9 | 30 days |

### Vulnerability Disclosure

After a security vulnerability is fixed, the MindStudio community releases a security advisory (SA) and a security notice (SN). The security advisory includes the technical details, type, reporter, CVE ID, and affected and fixed versions of the vulnerability. To protect the security of MindStudio users, the MindStudio community does not publicly disclose, discuss, or confirm security issues of MindStudio products before the investigation, fixing, and release of the security advisory.

### Appendix

#### MindStudio Security Advisory (SA)

Currently maintained versions have no security vulnerabilities.

#### MindStudio Security Notice (SN)

Vulnerability descriptions for some third-party open-source components:

| CVE ID | Third-Party Component Name | Related MindStudio Tool/Plugin Name | Status | Description |
|----------|----------------|-------------------------------|------|------|
| | | | | |

## Data Security Statement

Loading and saving data during the use of the tools may involve data risks.

## Build Security Statement

`msagent` supports source code compilation and installation. During compilation, dependent third-party libraries are downloaded and the build shell script is executed. Temporary program files and compilation directories are generated during the compilation. To reduce security risks, you can control permissions on files in the source code directory as needed. During the build process, you can modify build scripts as needed to avoid related security risks, and pay attention to the security of the build results.

## Runtime Security Statement

If an exception occurs during operation, the tool exits the process and prints error messages. This is expected behavior. You are advised to locate the specific cause of the error based on the error messages, such as by viewing log files or session state files.

## Public Interface Statement

The `msagent` project is developed using Python. All the external interfaces provided are disclosed in the documentation. For scripting languages such as Python whose source code is released, you are advised to use the public interfaces described in the documentation and not to directly call the source code of interfaces that are not explicitly disclosed.

## Secure Function Usage Instructions

Unsafe functions are not forcibly disabled, but you are advised to use the `_s` secure variants that explicitly take a buffer length parameter, for example, `memset_s` and `memcpy_s`.
