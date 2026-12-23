# Daily meeting

Use this flow to coordinate several agents over multiple days.
You agree on a charter with the coordinator, then review each day's plan.

| Entry | When | What it does |
| --- | --- | --- |
| `kickoff` | Once, and to change the charter | Drafts `CHARTER.md` from your words, has it reviewed, asks you each open question and adopts it when you confirm the read-back |
| `daily_meeting` | Every day | Morning report, a talk with you, an optional brainstorm, a reviewed plan you confirm, one Ralph Loop per worker, evening report and cleanup |
| `brainstorm` | Alone, when wanted | Two teams of ideators report on one brief, and a synthesizer ranks their ideas in `SUMMARY.md` |
| `fleet` | Alone, when wanted | One Ralph Loop per worker brief until each writes `STOP` |

## Run

[Register the flows](../README.md#setup) and start `hmz tui` in the project
directory. Run the kickoff with the project in your own words, then the
meeting each day.

```text
❯ $@eda/daily_meeting:kickoff        <What you want done, by when, and where the constraints are written down.>
❯ $@eda/daily_meeting:daily_meeting  Today: <anything you already know you want>
```

The first `$` opens the flow's menu. Give each role a model, set the
budget and params, and save. Text after the flow name is the task, so set
params in the menu. To start from a brief in a file, set `input` there
and use the task `resume`. hmz remembers params, so clear `input` once
the charter is agreed. Reply `confirm` to adopt a read-back and `go` to
end the morning talk.

### Shell runs

A shell kickoff creates `CHARTER.draft.md` and stops for human confirmation.

```sh
hmz run -f @eda/daily_meeting:kickoff -a coordinator=claude/claude-opus-5-5:high \
  -a reviewer=codex/gpt-6:high -p budget.duration=PT2H "the project in your own words"
```

In the `hmz` terminal, run `$@eda/daily_meeting:kickoff resume`, answer
any pending questions and confirm the charter. Once `CHARTER.md` is
confirmed, you can run a meeting unattended. The plan stays within the
charter and is marked unconfirmed.

```sh
hmz run -f @eda/daily_meeting:daily_meeting -a coordinator=claude/claude-opus-5-5:high \
  -a reviewer=codex/gpt-6:high -a worker=claude/claude-opus-5-5:high \
  -a ideator_a=claude/claude-opus-5-5:high -a ideator_b=codex/gpt-6:high \
  -a synth=claude/claude-opus-5-5:high -p budget.duration=PT24H -p unattended=true "today: ..."
```

## Roles and documents

The `coordinator` talks with you and keeps the documents. The `reviewer`
checks the charter and each plan in a fresh session, and another model
family catches more. Each `worker` runs one brief. `ideator_a`,
`ideator_b` and `synth` are needed only on days with a brainstorm. Put
the two ideator teams on different model families. Each role follows
its skill in [`skills/`](skills/).

The documents live under `root`, by default `.hmz/meeting/` in the
project, in a Git repository of their own.

| Document | Holds |
| --- | --- |
| `CHARTER.md` | Goal, constraints, invariants, resources, approvals, decisions and your briefs verbatim |
| `OVERVIEW.md` | The charter on one page, in your language |
| `STATUS.md` | Where the project stands |
| `INBOX.md` | Notes you leave during the day |
| `days/<date>.md` | Morning report, plan and evening report |
| `workers/<name>/` | Each worker's `BRIEF.md`, `NOTES.md` and `STOP` |

The [templates](templates/) define each document. The params and their
defaults are in [`__init__.py`](__init__.py).

All roles have the user's permissions. Skills and prompts guide read-only
roles. Limit the environment to project resources and list actions that
need approval in the charter, such as pushes, uploads and messages.
