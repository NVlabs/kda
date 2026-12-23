# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Register Claude subscriptions, long-lived tokens or API gateways in Humanize's provider store."""

import argparse
import getpass
import os
import subprocess

from hmz.coganchor.launch import spawnable
from hmz.coganchor.providers import find, redirect, where
from hmz.coganchor.providers.login import make, signing, way_of
from hmz.coganchor.providers.store import swaps


def _under(provider, argv: list[str]) -> list[str]:
    """`argv` run with the provider's credential paths answered by its own directory."""
    return spawnable(redirect.command(swaps(provider), argv))


def main() -> int:
    parser = argparse.ArgumentParser(prog="claude-accounts", description=__doc__)
    parser.add_argument("action", choices=("login", "token", "gateway", "status"))
    parser.add_argument(
        "accounts",
        nargs="+",
        metavar="ACCOUNT",
        help="one or more Humanize provider names",
    )
    parser.add_argument(
        "--url", help="gateway root URL without /v1/messages (gateway only)"
    )
    args = parser.parse_args()
    if (args.action == "gateway") != bool(args.url):
        parser.error("--url is required by gateway and accepted only by it")
    os.umask(0o077)

    # Validate every name before starting the first interactive login.
    for name in args.accounts:
        try:
            where("claude", name)
        except ValueError as error:
            parser.error(str(error))

    result = 0
    for name in args.accounts:
        print(f"claude@{name}", flush=True)
        if args.action == "login":
            way = way_of("claude", "login")
            provider = make("claude", name, way)
            argv, env = signing(provider, way)
            status = subprocess.run(
                argv, env={**os.environ, **env}, check=False
            ).returncode
            if status:
                return status
        elif args.action == "token":
            # `claude setup-token`'s token: valid for a year and never refreshed, so cells that
            # share it (or a host session on the same subscription) cannot invalidate it.
            token = getpass.getpass(
                f"Token from `claude setup-token` for claude@{name}: "
            )
            if not token:
                print("No token given.", flush=True)
                return 1
            make(
                "claude",
                name,
                way_of("claude", "token"),
                {"CLAUDE_CODE_OAUTH_TOKEN": token},
            )
            print(f"Saved claude@{name} (long-lived token).", flush=True)
            continue
        elif args.action == "gateway":
            # Prompted, never an argument: a key on the command line lands in shell history.
            key = getpass.getpass(f"API key for claude@{name}: ")
            if not key:
                print("No key given.", flush=True)
                return 1
            make(
                "claude",
                name,
                way_of("claude", "anthropic-gateway"),
                {"ANTHROPIC_BASE_URL": args.url, "ANTHROPIC_AUTH_TOKEN": key},
            )
            # Nothing to run: `claude auth status` would not reach the gateway either.
            print(f"Saved claude@{name} ({args.url}).", flush=True)
            continue
        else:
            provider = find("claude", name)
            if provider is None:
                print("Not registered. Run login for this account first.", flush=True)
                result = 1
                continue

        status = subprocess.run(
            _under(provider, ["claude", "auth", "status"]),
            env={**os.environ, **provider.env},
            check=False,
        ).returncode
        if status:
            result = status
            if args.action != "status":
                return status
    return result


if __name__ == "__main__":
    raise SystemExit(main())
