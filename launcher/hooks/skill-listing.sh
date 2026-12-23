#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A Claude Code SessionStart hook for cell agents (matcher "compact"): cellctl.sh copies this
# directory into the cell's .boot, without these comments (the agent reads the script), mounts
# it read-only at /opt/hooks and registers the hook in the cell's own
# .claude/settings.json. Claude Code lists the skills it found once, at session start, and not
# again after a compaction; this prints that listing again, one `- <name>: <description>` line
# per SKILL.md under the project's .claude/skills, and Claude Code adds a SessionStart hook's
# output to the context.
set -euo pipefail
shopt -s nullglob
skills=("${CLAUDE_PROJECT_DIR:-$PWD}"/.claude/skills/*/SKILL.md)
((${#skills[@]})) || exit 0
echo "The following skills are available for use with the Skill tool:"
echo
for f in "${skills[@]}"; do
  awk 'NR == 1 && $0 != "---" { exit }
       NR > 1 && $0 == "---" { exit }
       block && /^[ \t]/ { sub(/^[ \t]+/, ""); desc = desc (desc == "" ? "" : " ") $0; next }
       { block = 0 }
       sub(/^name:[ \t]*/, "") { name = $0 }
       sub(/^description:[ \t]*/, "") {
         desc = $0
         # A block scalar (>, |, >-, |-): its text is on the indented lines that follow.
         if (desc ~ /^[>|][-+]?$/) { desc = ""; block = 1 }
         else if (desc ~ /^".*"$/ || desc ~ /^\047.*\047$/) desc = substr(desc, 2, length(desc) - 2)
       }
       END { if (name != "") print "- " name ": " desc }' "$f"
done
