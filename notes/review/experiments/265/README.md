# #265: catalogues larger than memory

The measurements behind `docs/design/larger-than-memory.md`, run on 2026-12-26 on a cloud
virtual machine (4 cores of an Intel Xeon at 2.3 GHz, 15 GB of memory, NumPy 2.5.5, SciPy
1.18.1). Run from this folder with the package installed. Outputs have the scripts' names and
end in `.out`; "reads" there are the note's passes.

| Script | What it measures |
|---|---|
| `io_raw.py PATH GB` | The disk's read rate |
| `today.py N` | Memory and time of today's build, gradient and label draws; the build of rows on windows |
| `stream.py` | One pass over a catalogue on disk, memory-mapped, or built from the measurements |
| `identical.py` | A pass in batches against the in-memory kernels |
| `truncate.py` | The effect of `rtol` and of float32 storage on the fit |
| `merge.py N...`, `merge2.py 2d`, `merge2.py 1e8` | Merging near-identical objects |
| `summary.py` | The summary model, imported by the scripts below |
| `summary_run.py K ERROR POPULATION PRIOR N` | NUTS on the summary against NUTS on the exact likelihood |
| `route.py` (same arguments) | The whole algorithm, with a subset start and a sampled curvature, against exact NUTS |
| `mode.py K ERROR POPULATION PRIOR N SUBSET`, `mixsqp.py` | Passes needed to find the mode |
| `vb.py` | Iterations of the package's variational engine |
| `sgld.py N BATCH` | Stochastic-gradient Langevin dynamics |
| `gibbs_scan.py` | Gibbs that redraws a share of the labels |
| `demo.py PATH N DRAWS` | The whole route on 2 × 10^7 objects (35 GB) |
| `gradient.py`, `metric.py engine 6`, `metric.py kept 20` | Time of one gradient of that summary, and NUTS's first draws with two starting metrics |
| `misfit.py`, `misfit.py basis` | Why that fit differs from the true population |

`stream.py write f4u2 2e7 PATH` writes the 35 GB file that `demo.py` reads. `demo.py` leaves
`summary.pkl` and `demo.npz` for the three scripts below it. `demo_first.out` is an earlier version of that run,
which kept objects above a leverage of 0.001, drew with `DENSE = 5e3` and stopped its mode
searches after three rounds.
