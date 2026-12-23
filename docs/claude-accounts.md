# Claude accounts

The launcher uses your host's Claude Code login by default. Use named
accounts to assign different subscriptions or API gateways to different agents.

## Register an account

[Build the KDA image](getting-started.md#build-the-standard-image) first.
Run the helper from the repository root with the same Docker daemon.

```sh
./tools/claude-accounts login work personal
./tools/claude-accounts status work personal
```

Follow each browser login and check the account email. Run `login work`
again to renew just that account. To use a custom image, put
`--image my-kda` before the subcommand.

### Long-lived token

For concurrent runs on one subscription, a long-lived token avoids
competing OAuth refreshes. Generate one with `claude setup-token` and
paste it at the helper's prompt.

```sh
./tools/claude-accounts token longrun
```

### API gateway

Use the gateway's base URL without `/v1/messages`. Enter the key at the
prompt to keep it out of shell history.

```sh
./tools/claude-accounts gateway inco --url https://api.inco.ai
```

Registration runs offline. The first model request tests the credentials.
Repeat the command to change the URL or rotate the key. One alias can serve
all models on that gateway.

## Select an account for an experiment

Use `claude@NAME/MODEL:EFFORT` for a named role. To run the Ralph Loop
with the `work` subscription, pass the alias when staging the task.

```sh
uv run python launcher/stage_cells.py experiments/claude s1 gdn_prefill \
  --gpu b300 --gpus 0 --agents '-a agent=claude@work/claude-opus-5-5:max'
```

For Flame Chase, assign an account to each role.

```sh
uv run python launcher/stage_cells.py experiments/chase s1 gdn_prefill \
  --gpu b300 --gpus 0 --flow flame_chase_offline \
  --agents '-a first_chaser=claude@work/claude-opus-5-5:max -a second_chaser=claude@personal/claude-opus-5-5:max'
```

For a gateway, use its own model ID, such as `claude@inco/glm-5.3:max`.
If the model ID contains a colon, append the effort after the complete ID.

## Storage and refresh

[The helper](../tools/claude-accounts) stores each account in
`.humanize/providers/claude/<name>/`. Git and Docker builds exclude this
folder. The launcher mounts the selected providers read-write so token
refreshes persist. Keep these directories private and outside task folders.
