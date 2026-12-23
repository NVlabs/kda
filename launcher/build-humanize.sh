#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run in the Docker builder only. Install the CLI, native runner and assets
# together under a relocatable image layer, separate from the GPU interpreter.
set -euo pipefail
root=/opt/humanize
commit=$(cat "$root/revision")
[[ "$commit" =~ ^[a-f0-9]{40}$ ]]
arch=$(uname -m)
target=$arch-unknown-linux-musl
rustup target add "$target"
git init -q
git fetch --quiet --depth=1 https://github.com/humanfia/humanize.git "$commit"
git checkout --quiet --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$commit"

uvx --python 3.13 --from cargo-zigbuild==0.24.1 --with ziglang==0.16.0 \
    cargo-zigbuild zigbuild --locked --release -p coganchor --target "$target"
install -Dm755 "target/$target/release/coganchor" "hmz/src/hmz/coganchor/bin/linux-$arch/coganchor"
cp prot/daemon/openrpc.json hmz/src/hmz/rpc/
cp -R web/static hmz/src/hmz/web/static
version="0.0.0+g$commit"
uv version --frozen --package hmz "$version"
uv build --package hmz --wheel --no-sources --out-dir dist
uv venv --python 3.13 "$root/venv"
uv pip install --python "$root/venv/bin/python" "dist/hmz-$version-py3-none-any.whl"
test "$("$root/venv/bin/hmz" --version)" = "hmz $version"
