#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Shared by the standard KDA and SGLang images.
set -eu

# Use the exact NodeSource packages on both images, independent of the moving 22.x repo.
arch=$(dpkg --print-architecture)
case "$arch" in
    amd64) sha=384f24b2dc3cf55adcfc940e4859589bf620e2f301bd41211d80a9ea2b3a3a2d ;;
    arm64) sha=e04ee5cb025493fbf766af7d52429250b335831dcbb1de404e28897f05abe8ea ;;
    *) echo "Unsupported Node.js architecture: $arch" >&2; exit 1 ;;
esac
curl -fsSL "https://deb.nodesource.com/node_22.x/pool/main/n/nodejs/nodejs_22.24.0-1nodesource1_$arch.deb" -o /tmp/nodejs.deb
echo "$sha  /tmp/nodejs.deb" | sha256sum -c -
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends /tmp/nodejs.deb
rm -f /tmp/nodejs.deb
rm -rf /var/lib/apt/lists/*
test "$(node --version)" = v22.24.0

claude_version=${CLAUDE_CODE:-2.1.345}
codex_version=${CODEX:-0.177.1}
# Humanize drives Kimi over Kimi Agent Protocol 1.x (Kimi Code 2.7+).
kimi_version=2.9.1
npm install -g --no-fund --no-audit \
    "@anthropic-ai/claude-code@$claude_version" "@openai/codex@$codex_version" \
    "@moonshot-ai/kimi-code@$kimi_version"

test "$(claude --version)" = "$claude_version (Claude Code)"
test "$(codex --version)" = "codex-cli $codex_version"
test "$(kimi --version)" = "$kimi_version"
claude --help >/dev/null
kimi web --help >/dev/null
# Codex needs its native helper for tool execution.
helper=$(find "$(npm root -g)/@openai/codex" -type f -name codex-code-mode-host -print -quit)
test -n "$helper"
"$helper" --help >/dev/null
