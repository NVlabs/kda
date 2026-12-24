<h1 align="center">Kernel Design Agents (KDA)</h1>

<p align="center">
  <a href="https://nvlabs.github.io/kda/"><img height="24" alt="Website" src="https://img.shields.io/badge/Website-26734D?style=flat&amp;logo=nvidia&amp;logoColor=white"></a>
  <a href="https://arxiv.org/abs/2612.38337"><img height="24" alt="KDA technical report on arXiv" src="https://img.shields.io/badge/Tech_Report-B31B1B?style=flat&amp;logo=arxiv&amp;logoColor=white"></a>
  <a href="docs/README.md"><img height="24" alt="Docs" src="https://img.shields.io/badge/Docs-1966B5?style=flat&amp;logo=readthedocs&amp;logoColor=white"></a>
  <a href="examples/custom_task_example/README.md"><img height="24" alt="Demo" src="https://img.shields.io/badge/Demo-6544B5?style=flat&amp;logo=asciinema&amp;logoColor=white"></a>
  <a href="https://nvlabs.github.io/kda/blog/"><img height="24" alt="Blog" src="https://img.shields.io/badge/Blog-B55012?style=flat&amp;logo=rss&amp;logoColor=white"></a>
  <a href="https://github.com/NVlabs/kda/tree/wishlist#submit"><img height="24" alt="Request a Kernel" src="https://img.shields.io/badge/Request_a_Kernel-24292F?style=flat&amp;logo=github&amp;logoColor=white"></a>
</p>

**KDA uses coding agents to optimize CUDA kernels for real workloads.**
Each task defines the operator, workloads, baseline and accuracy targets.
Agents optimize kernels in parallel on shared GPUs. An isolated judge
checks each submission and measures its speedup over the baseline.

![KDA profiles a serving engine, optimizes kernels in parallel with agent and judge feedback, then verifies the kernels in the engine.](docs/figures/method-overview.svg)

We recommend keeping [custom tasks](docs/creating-tasks.md) in a separate
folder or repository. Pass the task path or use `--tasks-dir` to select
tasks by name.

For LLM serving, [engine to kernel](engine/workflows/engine_to_kernel/README.md)
turns a deployment's bottlenecks into kernel tasks, and
[kernel to engine](engine/workflows/kernel_to_engine/README.md) tests the
optimized kernels on real requests.

**[Get started](docs/getting-started.md)** · Preview a Triton task on your CPU,
then launch the agent and benchmark its kernels on a GPU.

## News

- 📄 **December 2026** · [KDA: Kernel Design Agents](https://arxiv.org/abs/2612.38337) is available on arXiv. [BibTeX](https://arxiv.org/bibtex/2612.38337)
- 🏆 **December 2026** · [Our entry](https://github.com/DongyunZou/muse-spark-h200-serving#contest-results)
  won the **serving track** of the [Muse Spark Open Kernel Challenge](https://openkernelchallenge.dev/#leaderboard)
  with KDA kernels, reaching **4.42× the throughput of stock SGLang** on eight H200 GPUs.
- ⚡ **September 2026** · Our TIRx kernel for the
  [Kimi Delta Attention forward pass](https://nvlabs.github.io/kda/blog/2026-09-27-kda-for-kda/)
  reached a **2.96× geometric mean speedup over FlashKDA** on B300.
- 🏅 **May 2026** · [HAN Lab Kernel Mafia](https://github.com/mit-han-lab/mlsys2026-flashinfer-contest#competition-results)
  used KDA to place **first in MoE, second in DSA and third in GDN** across
  the Full-Agent tracks of the [MLSys FlashInfer Kernel Contest](https://mlsys26.flashinfer.ai/).

## Running KDA

- **Agents** · Choose an [optimization workflow](workflows/README.md) and [hardware and profiling skills](skills/README.md).
- **Serving engines** · [Engine workflows](engine/workflows/README.md) and [engine skills](engine/README.md) cover engine design, profiling, task contracts and pre-release checks.
- **Languages** · All [eight built-in tasks](tasks/) support CUDA C++, CuTe DSL, Triton, TileLang and [TIRx](docs/blackwell-tirx.md).
- **Docker** · [`kda`](runtimes/Dockerfile) includes CUDA C++, CuTe DSL and Triton.
  [TileLang](runtimes/Dockerfile.tilelang) and [TIRx](runtimes/Dockerfile.tirx) have optional images.
  For SGLang kernels, use [`kda:sglang`](runtimes/Dockerfile.sglang).
- **GPUs** · The built-in tasks target NVIDIA B200, GB200, B300 and GB300.
  [Hopper skills](skills/README.md) cover H100 and H200.
- **[Execution backends](docs/backends.md)** · Docker, dedicated single-GPU containers,
  KCoral, Slurm and [native execution](docs/docker-free.md).

## License

KDA is licensed under the [Apache License 2.0](LICENSE).
