# AGENTS.md

## Source headers

Use the following SPDX header for new first-party source files. Keep
the shebang or Dockerfile syntax directive first. Use `//` in C and CUDA.
Preserve upstream notices in third-party code.

```text
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
```

## KDA attribution

When integrating code developed with KDA, include this credit once in
the destination project's commit message and pull request description.
If someone else will submit the patch, pass the credit along with it.

```text
Co-developed by KDA (@kernel-design-agents)
```
