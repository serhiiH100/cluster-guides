# VISION

VISION is a Slurm GPU cluster. Its login nodes are for development and job
submission; computationally intensive work runs on the compute nodes.

## Hardware and storage

Slurm schedules 90 NVIDIA DGX nodes, 720 GPUs in all. Each node has 8 H200
GPUs of 141 GB, 112 CPU cores and 2 TB of memory. A job with fewer than 8 GPUs
can share its node with other jobs.

| Path | Quota | Properties |
| --- | --- | --- |
| `/home/$USER` | 10 GB | Persistent, backed up |
| `/scratch/user/$USER` (`$SCRATCH`) | 1 TB | Temporary, not backed up |
| `/scratch/project/<account>` | Set per project | Shared by the project's members, not backed up; named after the Slurm account |

Scratch is where run outputs, datasets and checkpoints live. VISION calls it
temporary because it has no backup, but documents no purge policy: files stay
until someone deletes them. Do not copy results to `/home` or anywhere else to
preserve them, since the 10 GB home quota is for code and configuration. If a
result needs a copy off the cluster, ask the user.

The login message shows usage and limits for each quota, including file counts;
`df` does not show personal quotas. Slurm keeps a copy of the batch script from
submission, but a job reads code and environments from scratch when it uses
them, so later changes can affect jobs that are pending or running.

## Software environment

Software comes as Lmod modules. `module spider <name>` lists a package's
versions, and `module spider <name>/<version>` names the modules to load first;
Python, for example, needs a `GCCcore` module. The CUDA toolkit is a module as
well, with versions 12.6 to 13.3 in December 2026. Without one loaded, neither
login nor compute nodes have `nvcc` or `CUDA_HOME`, so builds and run-time
compilers that call `nvcc` fail. PyTorch's wheels bring their own CUDA runtime
libraries and need no module. VISION's
[PyTorch page](https://docs.vision.tamus.edu/pytorch/) recommends NVIDIA NGC
containers, which run through Pyxis (`srun --container-image=...`) and include
the CUDA toolkit.

Many tools cache under `~/.cache` by default, which fills the 10 GB home
quota. Setting `XDG_CACHE_HOME` to a directory on scratch moves the caches of
uv, pip, Hugging Face, PyTorch Hub and vLLM. These ignore it:

| Contents | Default location | Variable |
| --- | --- | --- |
| uv-managed Python installs | `~/.local/share/uv/python` | `UV_PYTHON_INSTALL_DIR` |
| Triton kernels | `~/.triton/cache` | `TRITON_CACHE_DIR` |
| CUDA JIT cache | `~/.nv/ComputeCache` | `CUDA_CACHE_PATH` |
| TorchInductor | `/tmp/torchinductor_$USER` | `TORCHINDUCTOR_CACHE_DIR` |

The Hugging Face client reads its token from `HF_TOKEN_PATH` if set, otherwise
from `$HF_HOME/token`, and `HF_HOME` defaults to `$XDG_CACHE_HOME/huggingface`.
A token saved before one of these changes stays where it was, and the client
stops finding it. A job inherits the environment of the shell that runs
`sbatch`, which is Slurm's default.

## Scheduling and limits

Priority comes from a FairShare score, which counts the QoS, the requested
resources and time, past use and decay. `my-fairshare --brief` summarizes a
user's score, and `my-fairshare` shows the full calculation.

| QoS | Effect |
| --- | --- |
| `standard` | Default and recommended |
| `high` | Higher initial priority; FairShare decays faster |
| `low` | FairShare decays more slowly |
| `scavenger` | Lowest initial priority; FairShare decays slowest |

- **Tier One** projects use only the `startup` QoS, with at most 40 GPUs across
  all running jobs and 970 GPU hours in total. At that total, or 6 months after
  the project starts, FairShare drops to 0 and new jobs are refused.
- **Tier Two** projects use the four QoS levels above, with at most 240 GPUs
  per job.
- **Tier Three** projects also get the `heroic` QoS once approved, with at most
  720 GPUs per job. Heroic jobs run right after a maintenance window.
- `--time` is required, with a maximum of 48 hours for every QoS. `--account`
  is required for users in more than one project;
  `sacctmgr -nP show assoc user=$USER format=Account,QOS` lists a user's
  accounts and QoS levels.
- A job gets 14 CPUs per GPU and 8,292 MB per CPU unless it requests
  otherwise. The site's flag table writes `--mem-per-cpu` as `--mempercpu`.
- Maintenance starts on the second Tuesday of each month at 09:00 CT and, by
  policy, ends by Wednesday 23:59 CT. A window followed by a 48-hour heroic run
  can last longer; the [maintenance page](https://docs.vision.tamus.edu/maintenance/)
  announces each one. A job whose time limit reaches into a window waits until
  the window ends.

## Job submission

### Interactive jobs

This opens a shell on a compute node, and `exit` ends the job:

```bash
srun --account=<account> --qos=<qos> --gres=gpu:1 --time=01:00:00 --pty bash
```

### Batch jobs

```bash
#!/bin/bash
#SBATCH --job-name=<name>
#SBATCH --account=<account>
#SBATCH --qos=<qos>
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=<log-dir>/%x-%j.out
set -euo pipefail
cd "$SCRATCH/<project>"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
srun <command>
```

- `sbatch <script>` submits the job. Running the script directly runs it on
  the login node.
- `#SBATCH` lines do not expand shell variables. Slurm substitutes its own
  patterns: `%u` for the user, `%j` for the job ID, `%x` for the job name, and
  `%A` and `%a` for an array's job and task. Slurm does not create the
  `--output` directory, and a job whose log directory is missing fails without
  a log.
- Slurm sets `CUDA_VISIBLE_DEVICES` to the job's GPUs, which CUDA numbers from
  `cuda:0`.

### Job arrays

`#SBATCH --array=0-7` runs the script as eight tasks, each with the requested
resources and its own `SLURM_ARRAY_TASK_ID`, and the tasks can run on
different nodes. `%A_%a` in `--output` gives each task its own log, and
`--array=0-99%8` runs at most eight tasks at a time.

## Monitoring

| Need | Command |
| --- | --- |
| Pending and running jobs, with reasons | `squeue --me` |
| State, resources, efficiency, GPU use and log paths | `myjob <job-id>` |
| The script as submitted | `myjob -s <job-id>` |
| Exit code of each step | `sacct -j <job-id> --format=JobID,State,ExitCode,Elapsed,NodeList --parsable2` |
| Allocation details | `scontrol show job <job-id>` |
| GPU utilization snapshot | `srun --jobid=<job-id> --overlap nvidia-smi` |

Each `squeue` call is a request to the Slurm controller, and Slurm's
[`squeue` documentation](https://slurm.schedmd.com/squeue.html#SECTION_PERFORMANCE)
asks that it and similar commands not run in loops.

## Official documentation

- [Slurm configuration and commands](https://docs.vision.tamus.edu/slurm/)
- [Architecture, login nodes and storage](https://docs.vision.tamus.edu/vision-architecture/)
- [Hardware specifications](https://docs.vision.tamus.edu/specifications/)
- [Maintenance](https://docs.vision.tamus.edu/maintenance/)
- [Containers](https://docs.vision.tamus.edu/using-containers/) and
  [PyTorch](https://docs.vision.tamus.edu/pytorch/)

Quota increases, heroic runs and problems go to help@vision.tamus.edu.
