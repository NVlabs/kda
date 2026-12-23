# Metric names (Blackwell, ncu 2026.3)

When to read: a metric is missing, `None`, or named differently from a guide you follow (`ncu.md` §6).

Metric names change between GPU generations and Nsight Compute releases, and many older guides use names a
`--set full` report does not hold on Blackwell. Everything listed under "Collected" below is in a `--set full` report
of ncu 2026.3.1 on a B300 (sm_103), checked name by name; the B200's metric list (`ncu --query-metrics --chip gb100`)
has the same hardware metrics, plus the FP64 MMA subpipe. 2026.1 differs where noted. A name missing from your report
may still exist: request it with `--metrics` (`ncu.md` §1). Enumerate a report's names with `action.metric_names()`.

---

## Names older guides use

| Older name | Use instead |
|---|---|
| `smsp__inst_executed_op_{global,local,shared}_{ld,st}.sum` | `smsp__sass_inst_executed_op_{global,local,shared}_{ld,st}.sum` (the old names exist: request them with `--metrics`) |
| `l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio` | not collected: `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum / l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` |
| `dram__bytes.sum` | not collected: `dram__bytes_read.sum + dram__bytes_write.sum` |
| `smsp__warps_issue_stalled_<reason>_per_issue_active.pct` | `smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio` |
| `smsp__thread_inst_executed_per_inst_executed.ratio` | 2026.3 marks it deprecated for `smsp__average_thread_inst_executed_per_inst_executed.ratio`, but `--set full` still collects only the old name; request the new one with `--metrics` |
| `pmsampling:sm__throughput.*`, `pmsampling:dram__throughput.*` | PM-sampling series are named `<UNIT>.<group>.<metric>` (below) |
| `lts__t_sectors_op_atom.sum`, `lts__t_sectors_op_red.sum` | not collected: `l1tex__t_requests_pipe_lsu_mem_global_op_{atom,red}.sum` are |

## Collected by `--set full`

### Launch and occupancy
```
launch__grid_size, launch__block_size, launch__grid_dim_{x,y,z}, launch__block_dim_{x,y,z}, launch__thread_count
launch__waves_per_multiprocessor
launch__registers_per_thread, launch__shared_mem_per_block{,_static,_dynamic}
launch__occupancy_limit_{blocks,registers,shared_mem,warps}
launch__cluster_dim_{x,y,z}, launch__function_pcs
device__attribute_multiprocessor_count, device__attribute_max_warps_per_multiprocessor
device__attribute_compute_capability_{major,minor}
sm__maximum_warps_per_active_cycle_pct                    # theoretical occupancy
sm__warps_active.avg.pct_of_peak_sustained_active         # achieved occupancy
sm__warps_active.{avg,min,max}.per_cycle_active, smsp__warps_active.avg.per_cycle_active
smsp__warps_eligible.{avg,max}.per_cycle_active
```

### Time, clock and balance
```
gpu__time_duration.sum                                    # ns
sm__cycles_elapsed.avg.per_second                         # the SM clock the kernel ran at
sm__cycles_elapsed.{avg,max}                              # the kernel's span in SM cycles
sm__cycles_active.{avg,min,max}                           # cycles each SM had a warp resident: balance across SMs
smsp__cycles_active.avg
```

### Throughput (Speed of Light)
```
sm__throughput.avg.pct_of_peak_sustained_elapsed
gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed    # DRAM reads + writes
lts__throughput.avg.pct_of_peak_sustained_elapsed
l1tex__throughput.avg.pct_of_peak_sustained_active
dram__bytes_{read,write}.sum, dram__bytes_read.sum.per_second
dram__bytes_{read,write}.sum.pct_of_peak_sustained_elapsed
dram__sectors_{read,write}.sum
```

### Issue and pipes
```
smsp__issue_active.avg.{per_cycle_active,pct_of_peak_sustained_active}
sm__inst_executed.avg.per_cycle_active                    # IPC per SM
smsp__inst_executed.{avg,sum}
smsp__thread_inst_executed_per_inst_executed.ratio        # active threads per instruction
sm__inst_executed_pipe_{alu,fma,fmaheavy,fmalite,lsu,xu,fp64,adu,uniform}.avg.pct_of_peak_sustained_active
sm__pipe_{alu,fma,fmaheavy,fp64,tma}_cycles_active.avg.pct_of_peak_sustained_active
sm__pipe_tensor_cycles_active.{avg,max}.pct_of_peak_sustained_{active,elapsed}
# dmma as well on B200 only (no FP64 MMA on B300)
sm__pipe_tensor_subpipe_{hmma,imma}_cycles_active.avg.pct_of_peak_sustained_elapsed
sm__ops_path_tensor_op_utchmma_src_bf16_dst_fp32_sparsity_off.avg.pct_of_peak_sustained_elapsed   # tcgen05 BF16 MMA
sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.avg                                     # warp-level BF16 MMA
sm__mem_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed      # tensor memory (TMEM) busy
smsp__sass_inst_executed_op_utcmma.sum                              # tcgen05.mma instructions
```

`xu` is the special-function pipe (MUFU: `exp2`, `rcp`, `rsqrt`, ...). `fma` covers `fmaheavy` and `fmalite`
instructions.

### Instruction cache
```
sm__icc_requests.sum                                      # fetches that missed the first-level instruction cache
gcc__cache_requests_type_instruction.sum                  # fetches that also missed the next level (to the L1.5 / GCC)
```
Divide by `smsp__inst_executed.sum`. `sm__icc_requests_lookup_miss.sum` and its relatives need `--metrics`.

### Caches and memory instructions
```
l1tex__t_sector_hit_rate.pct, lts__t_sector_hit_rate.pct
l1tex__t_sector_pipe_lsu_mem_global_op_{ld,st}_hit_rate.pct
smsp__sass_inst_executed_op_{global,local,shared}_{ld,st}.sum, smsp__sass_inst_executed_op_shared.sum
l1tex__t_sectors_pipe_lsu_mem_global_op_{ld,st}.sum, l1tex__t_requests_pipe_lsu_mem_global_op_{ld,st}.sum
l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_{hit,miss}.sum
smsp__sass_average_data_bytes_per_sector_mem_global_op_st.ratio     # useful bytes per stored sector, max 32
l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum
l1tex__t_requests_pipe_lsu_mem_global_op_{atom,red}.sum
```

### Stall reasons
```
smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio   # aggregate: stalled warps per issued instruction
smsp__pcsamp_sample_count                                           # per instruction: all samples
smsp__pcsamp_warps_issue_stalled_<reason>                           # per instruction, by reason
smsp__pcsamp_warps_issue_stalled_<reason>_not_issued                # samples where the scheduler issued nothing
```
`<reason>`: `long_scoreboard`, `short_scoreboard`, `wait`, `barrier`, `membar`, `math_pipe_throttle`,
`mio_throttle`, `lg_throttle`, `tex_throttle`, `not_selected`, `selected`, `branch_resolving`, `dispatch_stall`,
`drain`, `no_instructions` (per-instruction name; the aggregate is `no_instruction`), `sleeping`, `misc`.

### Per-instruction metrics (SourceCounters)
```
inst_executed, thread_inst_executed, derived__avg_thread_executed
memory_l1_wavefronts_shared, memory_l1_wavefronts_shared_ideal, derived__memory_l1_wavefronts_shared_excessive
```
Each has one instance per instruction with its PC as correlation id (`ncu.md` §7).

### PM sampling (time series)
```
TPC.TriageCompute.sm__cycles_active.avg.per_cycle_elapsed
TPC.TriageCompute.sm__inst_executed_realtime.avg.per_cycle_active
TPC.TriageCompute.sm__pipe_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed
TPC.TriageCompute.sm__pipe_fma_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed
FBSP.TriageCompute.dram__throughput.avg.pct_of_peak_sustained_elapsed
LTS.TriageCompute.lts__throughput.avg.pct_of_peak_sustained_elapsed
SM_A.TriageCompute.sm__mem_tensor_cycles_active_realtime.avg.pct_of_peak_sustained_elapsed
SM_A.TriageCompute.l1tex__throughput.avg.pct_of_peak_sustained_elapsed      # 2026.1 only
```
`scripts/plot_timeline.py --list` prints the series a report has. Stall reasons over time are the timed warp samples
(`action.timed_warp_samples()`); 2026.1's `PmSampling_WarpStates` section gave them as
`pmsampling:smsp__warps_issue_stalled_<reason>.avg` series instead.

## Other GPUs

- **GB202 (RTX PRO 6000, RTX 5090)**: DRAM bytes are `dram__bytes_op_read.sum` / `dram__bytes_op_write.sum`;
  `dram__bytes_read.sum` does not exist there.
- **Hopper and older**: no `tcgen05` / TMEM metrics (`utcmma`, `sm__mem_tensor_*`); otherwise most names above exist.
  Check with the chip's metric list (below).

## Discovering names

```bash
ncu --query-metrics | grep -i issue_stalled              # the GPU in this machine (needs it)
ncu --list-chips                                         # without a GPU: name the chip
ncu --query-metrics --chip gb110 | grep -i icc           # gb100: B200, gb110: B300, gb202: RTX PRO 6000 / 5090
```

## Gotchas

1. **A name `--query-metrics` lists but the report lacks**: not collected by the sections you ran; add `--metrics`.
2. **A value of 0**: the hardware counted nothing (no tensor-core work), or a derived metric whose inputs were not
   collected.
3. **`.avg` / `.sum` / `.max` / `.min`** are separate names: `.sum` for counts, `.avg` for rates and percentages,
   `.max` / `.min` for the spread across units.
4. **`pct_of_peak_sustained_elapsed` vs `_active`**: `_elapsed` divides by the kernel's whole span, idle units
   included; `_active` by the cycles the unit was active. `_elapsed ÷ _active` is the share of the span the unit was
   active; one minus it, the share it sat idle.
