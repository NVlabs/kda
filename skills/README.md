# Kernel skills

KDA ships three skills. The [launcher](../launcher/README.md) reads the target
worker model from `--gpu`, even when the controller has no GPU. Each cell gets
one hardware skill and [`kernel-profiling`](kernel-profiling/SKILL.md).

| Worker model | Build target | Hardware skill |
| --- | --- | --- |
| `h100`, `h200` | `sm_90a` | [`sm90-hardware`](sm90-hardware/SKILL.md) |
| `b200`, `gb200` | `sm_100a` | [`sm100-hardware`](sm100-hardware/SKILL.md) |
| `b300`, `gb300` | `sm_103a` | [`sm100-hardware`](sm100-hardware/SKILL.md) |

The [registry](../src/kda/skills.py) sets both the architecture in
`repo/AGENTS.md` and the default skills. Choose a task and runtime built
for that GPU. The built-in tasks target Blackwell.

An explicit `--skills` list replaces the defaults. For example, use
`--skills kernel-profiling` for profiling alone or `--skills ''` for no skills.
The launcher copies each skill once per experiment and mounts the selected
copies read-only. A fresh experiment root picks up edits to these files.

## Using the skills

Start with the [hardware limits](sm100-hardware/reference/measured.md) for
Blackwell or the [Hopper measurements](sm90-hardware/reference/measured.md).
For compute-bound work, plan the pipeline and its cycle budget, then measure
the longest dependency chain. The [profiling recipes](kernel-profiling/reference/recipes.md)
and [Nsight Compute guide](kernel-profiling/reference/ncu.md) cover measurement
and report analysis. Follow the cell's `AGENTS.md` for GPU access and clocks.
Build and run probes in the same GPU job and write results outside the
read-only skill directory.

## Maintaining the skills

Keep each `SKILL.md` short. Put measurements, test conditions and runnable
probes beside it. Cover synchronization, memory reuse and progress guarantees
in the hardware skill. Use CUDA C++ first and inline PTX for operations CUDA
cannot express.

## License

The skills, including [kernel profiling](kernel-profiling/LICENSE), are
licensed under the [Apache License 2.0](LICENSE).
