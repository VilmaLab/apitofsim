# 🤖 Internals

Cluster structure, execution and event-storage design. See [Development environment](development.md)
for build and test instructions, and [Benchmarks](benchmark.md) for recording
performance measurements.

## Execution and shutdown

Parallel work is scheduled by oneTBB. Applications that need a scoped limit
should use `oneapi::tbb::global_control` or `oneapi::tbb::task_arena`. The
single-threaded build uses the same `global_control` mechanism internally.
`OMP_NUM_THREADS` has no effect. CMake enables the remaining OpenMP SIMD hints
with `-fopenmp-simd` when supported by the compiler.

The native Python extension retains a oneTBB scheduler handle and finalizes it
through `Py_AtExit`, before native library teardown. This also covers direct
extension imports. If other scheduler users prevent finalization, it prints a
native diagnostic to stderr. Unfinished simulation work still needs to
complete before interpreter shutdown. Cooperative application cleanup is
tracked in [issue #85](https://github.com/VilmaLab/apitofsim/issues/85).

Long-running simulations cooperatively cancel on `SIGINT` and `SIGTERM`,
restore the previous signal handler, and then re-raise the signal on the
calling thread. `SIGABRT` is intentionally not intercepted and remains
immediately fatal.

## Event recording

The Parquet recorder writes `EventColumns` vectors directly through carquet's
C API, using the existing bounded batch queue and recording transactions. It
caps row groups at 65,536 rows and enables dictionary encoding, statistics,
archive metadata and Zstandard level 3 where requested. `parquet_column_workers`
controls carquet encoding concurrency through the OpenMP setting on the
dedicated writer thread; it does not change TBB's simulation concurrency.
Carquet also uses its default asynchronous I/O thread. Nanoarrow retains the
in-place IPC append path and execution metadata in the footer.

`EventWriter` is the format-neutral recording session (`IpcEventWriter` remains
an alias for compatibility). `event_recording.cpp` contains its lease, lifecycle,
failure state and counters. Only the selected codec is constructed:
`arrow_event_writer.cpp` owns nanoarrow IPC encoding/append/footer state, while
`parquet_event_writer.cpp` owns carquet and its bounded asynchronous queue.

`EventCollator` assembles columns and ordinals in shared, non-template code.
Only its batch dispatch policy is templated on the writer and optional
`CallbackArrow`/`NullCallbackArrow` delivery. IPC encoding borrows a batch
synchronously. Parquet-only recording transfers a `unique_ptr` to its queue;
IPC plus Python delivery encodes first, then transfers ownership to delivery.
Only Parquet plus Python delivery promotes the batch to
`shared_ptr<const EventColumns>` for the two independent consumers. All IDs are
filled before dispatch, and published batches are immutable. Summary-only runs
allocate no event columns or ordinal arrays.

Python arrays retain their `MassSpecBatch` wrapper, which owns the batch.
Repeated exports and retained arrays remain valid after iterator destruction.
The raw iterator keeps two Python-owned batch wrappers for reuse, checking that
the pool is the sole owner before mutating their unique column storage.

`EventColumns` is the common native column layout. A oneTBB pipeline assigns
realization IDs, simulates histories in parallel, and delivers completed tokens
through a serial output stage. Recording uses in-order output and the stage
coalesces events into format-independent batches. Final-only summaries can group
realizations and reduce counters without collecting events. Python iterators
use a bounded handoff for events and callbacks. The raw iterator retains its eager queue
for join-before-read callers. Retained record batches own their buffers. The IPC
writer borrows the event vectors for synchronous encoding.

Managed streams acquire an exclusive event writer lease before starting the
worker. The run releases it after its last write and batch-range
snapshot. An active lease prevents a second run, writer finalization, and
reads of mutable writer counters. Stream shutdown discards pending Python
delivery, wakes the producer, and joins it before transaction cleanup.

A database directory owns one event archive. Arrow IPC has fixed primitive fields,
a schema version/archive UUID, and per-execution footer metadata. An appender
verifies the previous footer, retains its batch descriptors, then replaces only
the EOS/footer and adds new batches. Existing event bodies are never copied.
The Parquet writer streams the same columns into a fresh `events.parquet` file.

Publication uses an exclusive portable archive lock and a durable small journal
containing the old ending and committed length. Event data, its footer and parent
directory are synced before committing DuckDB's archive generation/length and
execution metadata. Reopening compares generations and either retains the
committed file, restores the old IPC ending, or removes an uncommitted
Parquet file.
Standalone files use a committed journal marker; explicit overwrite stages an
atomic replacement. A journal is recovery state, not a second event store.

DuckDB keeps execution/root/tree/counter metadata. It does not insert or allocate
IDs for event/realization rows. PyArrow IPC datasets and built-in Parquet
scans supply temporary DuckDB event views. SQL IDs are opaque composite
strings; numeric `result_id`, `realization_index`, `event_index` define order.
Deletion is logical until explicit compaction; a schema change requires migration.


## 🤖 DOS and rate histogram storage

Each `histograms_N.mmap` is a sequence of contiguous rows of `N` native
`double` values. The byte offset for row `r` is `r * N * 8`. DuckDB stores the
row address with the histogram parameters and cluster, product pair, or pathway
key. Attached connections use the `HistogramStore` for the catalog that owns
those tables.

Batches reserve rows under the histogram writer lock, write and sync the data,
and then insert the addresses into DuckDB. A failed write or rolled-back
transaction can leave unused rows. The store appends beyond them so published
addresses stay stable.

Readers keep a mapping per bin count and replace it only when a requested row
lies beyond its extent. NumPy arrays retain their mapping. The cache lookup
issues `MADV_WILLNEED` for the selected page ranges on platforms that provide
it. A server can map all of its prepared files at startup without faulting in
their values. On Windows, writable stores read through file handles so the
files can grow. Read-only Windows stores map prepared datasets.

## Cluster structure annotations

DuckDB stores declared compositions and variant metadata in `cluster_annotation`.
Each `cluster_structure` row records a bond graph, its provenance and, when
available, a mapping from graph atoms to the original cluster atoms. The linked
ASE database stores the cluster coordinates once. Both bond graphs can therefore
refer to the same geometry.

During import, geometry inference matches covalent fragments against catalogue
templates and pathway products and uses the remaining cluster charge when
assigning unresolved bond orders. The optional proximity mapping fits nominal
hydrogens to cluster atoms with compatible heavy-atom skeletons.

During annotation generation, a sole composition passes through after the
element-count, charge and ion-limit checks. For competing compositions, the
matcher enumerates element-preserving placements of each reference molecule
and scores them by rigid-fit squared error. SciPy’s HiGHS solver selects a
minimum-cost set of placements for each composition. A binary variable selects
each placement, with equality constraints covering every cluster atom exactly
once and enforcing the number of copies of each catalogue molecule.
