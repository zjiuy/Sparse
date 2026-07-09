# 方案：新增「同步内二次重排」稀疏 Ulysses（v2），与旧代码完全隔离

## 目标（用户确认的语义）

一步内严格按以下顺序，且**当前步的统计立即用于当前步计算**（区别于旧代码的跨步摊销）：

```
① 普通 AllToAll (uniform)      → 头并行：每设备 H/P 头、全序列
② 各设备 K-Means               → 统计每头 稀疏度 & MMA(active blocks)
③ all_gather 统计 → solve 分配 → 稀疏度 / 块数 两指标对比
④ Balance AllToAll             → 按③分配重排头，平衡计算负载
                                （第一版：全量 balanced a2a；预留"只搬差异头"优化位）
⑤ 各设备计算 block-sparse 注意力  → 计时 compute_ms 评估均衡
⑥ 逆 Balance AllToAll          → 还原头序 + 回到 seq-parallel（正常状态）
```

与旧 `sparse_ulysses.py` 的**本质差异**：每步做 **2 次 seq→head all-to-all**（① uniform 探测 + ④ balanced 计算），K-Means 跑一次（在①之后的 uniform 布局），分配来自**当前步**统计而非历史缓存。

## 用户已确认的三项决策
1. 旧处理：**新增文件 + 剔离旧引用**（旧 `sparse_ulysses.py` 留在磁盘但不再被导入）。
2. 接线：**processor 分支 + CLI 接入**，能真实跑推理。
3. 差异头优化：**第一版全量 balanced a2a，预留优化位**（写成可替换的内部函数 + TODO 钩子）。

---

## 新增/修改文件清单

### 新增（全部为 v2 隔离命名，不与旧代码共享符号）

1. **`svg/models/wan/sparse_ulysses_v2.py`** — 核心模块，全新独立实现
   - `solve_head_allocation(burden, world_size)` — 复用 DP(2卡)/LPT(>2卡) 算法（**从 `svg/parallel/sparse_hcp.py` import，不再内嵌拷贝**，消除重复）。
   - all-to-all 原语（`[B,H,S,D]` 布局，v2 私有，不复用旧的）：
     - `_uniform_a2a_seq_to_head` / `_uniform_a2a_head_to_seq`
     - `_balanced_a2a_seq_to_head` / `_balanced_a2a_head_to_seq`
     - `_balanced_a2a_seq_to_head_diffonly` — **预留优化位**：签名与全量版一致，第一版内部直接调用全量版并打 TODO 注释；后续可换成 P2P 只搬差异头。
   - `compute_per_head_burden(dynamic_map, qc_sizes, kc_sizes)` → (density, active_blocks)
   - `all_gather_head_stats(local_stats, local_ids, H, group)` → 全局 [H]
   - `SparseUlyssesV2Attention` 类，`forward()` 实现①~⑥严格顺序。

2. **`svg/models/wan/test_sparse_ulysses_v2.py`** —（可选，若时间允许）单元测试，验证 a2a round-trip、solve、burden。

### 修改（接线，最小侵入，与旧分支并列）

3. **`svg/models/wan/attention.py`**
   - 新增 class 属性：`use_sparse_ulysses_v2: bool = False`、`sparse_ulysses_v2 = None`（与旧的 `use_sparse_ulysses` 并列，互不干扰）。
   - `WanAttn_SAPAttn_Processor` 新增方法 `_sparse_ulysses_v2_attention(...)`（调用 v2 模块的 forward）。
   - 两处 `attention_core_logic`（SAP 的 line 597、EAR 的 line 752）在**旧 su 分支之前**加 v2 分支：
     ```
     if getattr(self, 'use_sparse_ulysses_v2', False) and self.sparse_ulysses_v2 is not None:
         result, timing = self._sparse_ulysses_v2_attention(query, key, value, timestep)
         return result.reshape(cfg, num_heads, seq_len, dim)
     # ...（旧 su 分支保持不变）
     ```
   - v2 与旧 su 互斥由 CLI 保证（不同时开）。
   - **不改动、不删除** line 36 的旧 import 与旧 `_sparse_ulysses_sap_attention`（用户选"剔离引用"而非删文件；但为满足"完全隔离"，v2 分支独立，不触碰旧路径）。

4. **`wan_t2v_inference.py`**（同理 `wan_i2v_inference.py` 可选同步）
   - 新增 CLI：
     - `--sparse_ulysses_v2`（action store_true）
     - `--su_v2_alloc_metric`（sparsity|active_blocks，默认 active_blocks）
   - 新增初始化块：dist 初始化（复用现有逻辑）→ 构造 `SparseUlyssesV2Attention` → 遍历 blocks 给 processor 设 `use_sparse_ulysses_v2=True` / `sparse_ulysses_v2=su_v2`。
   - 结尾 summary：打印 v2 的 per-rank compute_ms / imbalance。

---

## `SparseUlyssesV2Attention.forward` 详细逻辑（核心）

输入 `q,k,v: [B,H,S/P,D]`（seq-parallel），adapter 函数（kmeans/identify_map/block_sparse/permute/inv_permute）由 processor 注入（沿用旧模块的 adapter 约定，保证与 SVG kernel 对接一致）。

```
① uniform seq→head:  q_u,k_u,v_u = _uniform_a2a_seq_to_head(...)  [B,H/P,S,D]
   local_ids = [rank*H/P .. (rank+1)*H/P)           # uniform 头映射
   [计时 a2a1_ms]

② K-Means（uniform 布局，本地 H/P 头）:
   qlabels,qcentroids,qc_sizes, klabels,kcentroids,kc_sizes = kmeans_step_fn(q_u,k_u,...)
   dynamic_map = identify_map_fn(...)               # SAP
   （EAR：占位 dynamic_map，estimate_map 在⑤前算）
   [计时 kmeans_ms]

③ 统计 + 分配（当前步）:
   local_density, local_blocks = compute_per_head_burden(dynamic_map, qc_sizes, kc_sizes)
   global_density = all_gather_head_stats(local_density, local_ids, H, group)
   global_blocks  = all_gather_head_stats(local_blocks,  local_ids, H, group)
   alloc_sp,  num_sp  = solve_head_allocation(1-global_density, P)
   alloc_blk, num_blk = solve_head_allocation(global_blocks,   P)
   # 两指标对比：用 global_blocks 当真实负载评 imbalance，rank0 打印
   idx_list,num_list = (alloc_sp,num_sp) if metric=="sparsity" else (alloc_blk,num_blk)

④ balanced 重排（当前步分配）:
   关键：③在 uniform 布局下已算好 permute(q/k/v→按聚类)，但重分配是"把整头搬到别的 rank"。
   两种实现路线（见下"设计决策 A"）：
   路线1(选定)：对【已 permute 的 q_perm/k_perm/v_perm】做 balanced a2a(seq→head 语义的头重分配)
                但注意 uniform→balanced 是"头 (H/P)→ 头 (H_local)"的再分发，序列已是全长。
                → 用 _balanced_head_redistribute(x, idx_list, num_list, from=uniform)
                第一版=全量；预留 diffonly。
   [计时 a2a2_ms]

⑤ block-sparse attention（balanced 布局，本地 H_local 头）:
   output_perm = block_sparse_fn(q_perm_b, k_perm_b, v_perm_b, dynamic_map_b, ...)
   [计时 compute_ms]  ← 评估均衡核心

⑥ 逆 permute + 逆 balanced a2a:
   attn = inv_permute_fn(output_perm, q_sorted_indices_b, dim=2)
   output = _balanced_a2a_head_to_seq(attn, idx_list, num_list, H)  → [B,H,S/P,D]
   还原原始头序（argsort(idx_list)）
   [计时 a2a_rev_ms]

记录 timing → timing_records（get_balanced_loads / print_summary 复用旧模块同名 API 形态）
```

### 设计决策 A（④ 的实现）—— 已定：搬 QKV + 搬元数据，不重跑 K-Means

④ 从 uniform 布局出发，把「整头」重分配到 balanced 布局。搬运两类数据：
- **大张量**：`q_u/k_u/v_u`（uniform 布局的整头 QKV，`[B,H/P,S,D]`）→ `_balanced_head_redistribute` → `[B,H_local,S,D]`。第一版全量 all_to_all_single；预留 diff-only 优化位。
- **逐头元数据（小）**：`qlabels/klabels`（`[B,H/P,S]`）、`dynamic_map`（`[B,H/P,qc,kc]`）、`qc_sizes/kc_sizes`（`[B,H/P,qc|kc]`）、`qcentroids/kcentroids`（可选，用于缓存/EAR 的 vcentroids）—— 用同一套 idx_list/num_list 做 balanced a2a 搬到目标 rank。
- 到位后 balanced 布局下：`permute_fn(q_b, qlabels_b)` → `q_perm_b`（permute 便宜），k/v 同；**不重跑 K-Means**。
- ⑤ 直接 `block_sparse_fn(q_perm_b, k_perm_b, v_perm_b, dynamic_map_b, qc_sizes_b, kc_sizes_b)`。

「只传需要交换的头」优化位 = `_balanced_head_redistribute` 与 `_redistribute_head_meta` 的内部实现，第一版全量，后续可换 P2P diff-only（签名不变）。

### 旧设计决策 A（保留说明，已被上面取代）
uniform 布局下每 rank 有 H/P 头的**全序列**。要"重分配头"，本质是把某些**整头**（含其全序列的 q_perm/k_perm/v_perm/dynamic_map/qc_sizes/kc_sizes/q_sorted_indices）从一个 rank 搬到另一个 rank。

- 由于②的 K-Means 结果（labels/centroids/sizes/permute）是**逐头**的，搬头时必须把这些**逐头产物一起搬**，否则目标 rank 无法直接算注意力。
- **第一版取巧但正确的做法**：④**只搬原始 q_full/k_full/v_full（uniform 布局的整头）**到 balanced 布局，然后在 balanced 布局**重新跑一次 permute**（用②已算的 labels 也一起搬，或直接在 balanced 布局重算 K-Means step —— 但重算 K-Means 会增加成本）。

  → **最简单且语义最干净**：④ 搬的是**②之前的 q_u/k_u/v_u（未 permute 的 uniform 整头）+ ②的 labels/centroids/sizes（逐头小张量）**，到 balanced 布局后，用搬过来的 labels 做 permute（permute 便宜），再算注意力。这样④只需搬 QKV(大) + labels(小)，无需重算 K-Means。

  第一版实现：
  - `q_b = _balanced_head_redistribute(q_u, idx_list, num_list)`（k_b,v_b 同）
  - `labels_b, sizes_b, dynmap_b = _redistribute_head_meta(labels, sizes, dynamic_map, idx_list, num_list)`（逐头元数据 a2a）
  - balanced 布局下 permute(q_b,labels_b) → q_perm_b ... → block_sparse_fn

  这样"只传需要交换的头"优化位就落在 `_balanced_head_redistribute`：第一版全量 all_to_all_single，后续可换 P2P diff-only。

（若实现中发现搬 meta 过于繁琐，退化方案：④ 搬 QKV 后在 balanced 布局**重跑一次 K-Means step**（用搬过来的 centroid warm-start）。这会多一次 K-Means，但代码最简单。two-path 在实现时按复杂度择一，会在代码注释标注。）

---

## 隔离性保证
- v2 所有符号带 `_v2` / `V2` 命名，独立文件。
- v2 不 import 旧 `sparse_ulysses.py` 任何东西；共享的只有 `svg/parallel/sparse_hcp.solve_optimal_head_allocation`（纯算法，无状态）和 SVG kernel（kmeans_utils）。
- processor 里 v2 分支在旧分支之前 return，开 v2 时旧路径不执行。
- CLI 层 `--sparse_ulysses`（旧）与 `--sparse_ulysses_v2`（新）互斥（同时传时报错或 v2 优先，会加断言）。

## 验证
- 单卡（world_size=1）：v2 forward 应与非并行 SAP 结果一致（a2a 退化为恒等）。
- 2 卡：round-trip（⑥输出 reshape 回 [B,H,S/P,D]）形状正确；rank0 打印两指标 imbalance 对比；balanced compute_ms 的 max/min imbalance 应低于 uniform。

## 不做（本次范围外）
- 不删旧 `sparse_ulysses.py` 文件（用户选保留剔引用）。
- 不实现 P2P diff-only（仅预留接口）。
- 不改 ring/all_to_all_sparse 等其他 CP 路径。
