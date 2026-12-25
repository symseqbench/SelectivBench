# SelectivBench: Evaluating Selectivity in Linear Recurrent Models

This repository contains source code and simulation scripts to perform the experiments presented in the paper titled "Dissecting Linear Recurrent Models: How Different Gating Strategies Drive Selectivity and Generalization" (2026), arXiv preprint [arXiv:2601.12598](https://arxiv.org/abs/2601.12598).

This work introduces SelectivBench, a benchmark suite that extends [SymSeqBench](https://arxiv.org/abs/2512.24977) to evaluate small-scale language models on tasks of increasing complexity, targeting NLP-relevant capabilities such as selective information routing and generalization.

Training uses the [SeqBench](https://github.com/symseqbench/SeqBench) and [SymSeq](https://github.com/symseqbench/SymSeq) revisions pinned in `pyproject.toml`. The older `symseqbench/` snapshot is retained for reference and excluded from the package.

## Installation

Use Python 3.11.6 through 3.12 with Git and uv. From the SelectivBench checkout, run

```bash
uv venv --python 3.12  # Skip if .venv already exists
source .venv/bin/activate
uv pip install -e ".[dev]"
selectivbench --help
```

The install includes both SymSeqBench dependencies. Use `uv pip install -e ".[audio]"` for Google Speech Commands and `uv pip install -e ".[gpu]"` for Mamba or Flash Linear Attention on a compatible CUDA system. For the default GSC and Mamba combination, install `".[audio,gpu]"`.

The installed `selectivbench` command accepts the same arguments as `python train.py`. For a small CPU-compatible run without a W&B login or dataset download, use

```bash
selectivbench --debug --model gru --base_set one_hot --read_from_file false \
  --batch_size 4 --test_bs 4 --dataset_size 8 --test_size 4 --num_workers 0 \
  --vocab 8 --amb 3 --amb_depth 2 --train_gap_min 0.1 --train_gap_max 0.2 \
  --feat_size 16 --layers 1 --save_model false
```

Add `--classify` for state classification. The default task predicts the next symbol. Use `--only_createset` with file mode to generate and cache both splits without initializing a model.

Data and checkpoints are relative to the working directory. SeqBench caches symbolic sequences in `Data/SeqBench`. Place real inputs in `Data/datasets/GSC`, `Data/datasets/SHD`, or `Data/datasets/ssc`. Gap arguments use milliseconds for these inputs and 0.1 time units per row for one-hot inputs. The vocabulary size includes EOS.

SymSeq samples grammars with at most one transition per observable symbol from each state. For highly ambiguous grammars, its sampler can exhaust 100 attempts. In that case training warns and uses SelectivBench’s independent transition sampling rule with SymSeq’s explicit grammar constructor. The samplers produce different distributions. Regenerate datasets and checkpoints for this version when comparing experiments.

## Running Experiments

See [context resolution sweeps](docs/context_resolution.md) for the ANN and SNN experiments on SHD, SSC and GSC.

### Exemplary training command

```bash
python train.py \
  --batch_size 64 \
  --warmup_steps 1000 \
  --lr 0.001 \
  --train_gap_min 0.1 \
  --classify \
  --base_set one_hot \
  --save_model True \
  --run_main \
  --hash_save \
  --test_seqlen_max 200 \
  --grad_acc -1 \
  --grammar_scale True \
  --amb 24 \
  --d_state 128 \
  --feat_size 1024 \
  --layers 8 \
  --model transformer \
  --seed 3 \
  --train_gap_max 0.1 \
  --train_noise 0 \
  --train_seqlen_max 200
```

This command caches sequences in `Data/SeqBench`. Add `--read_from_file False` for online generation or reduce `--dataset_size` for a shorter run.

### Run W&B sweeps on SLURM

Run [submit_sweeps.sh](submit_sweeps.sh) directly on the login node. It registers sweeps with [Weights & Biases](https://wandb.ai/) and calls `sbatch` for you. Use a shared checkout and a working CUDA environment accessible to the compute nodes. Both the login and compute nodes need W&B access.

From the repository root, set your W&B username or team and try one full training run first.

```bash
source .venv/bin/activate
uv pip install -e ".[gpu]"
export WANDB_ENTITY=your_username_or_team
wandb login
COUNT=1 bash submit_sweeps.sh task1_complexity
squeue -u "$USER"
```

Check the run in the `SeqBench_OneHot` project and inspect the SLURM log under `logs/sweeps/$WANDB_ENTITY/default/`. To submit all five sweeps with four agents each, run

```bash
AGENTS=4 bash submit_sweeps.sh all
```

Each agent requests one GPU. This example can use up to 16 GPUs concurrently across the first four arrays. To submit just one sweep, choose the corresponding command below.

| Configuration | Command |
|---|---|
| [Task 1 complexity](wb_configs/task1_complexity.yaml) | `bash submit_sweeps.sh task1_complexity` |
| [Task 1 model size](wb_configs/task1_model_size.yaml) | `bash submit_sweeps.sh task1_model_size` |
| [Task 2](wb_configs/task2.yaml) | `bash submit_sweeps.sh task2` |
| [Task 3](wb_configs/task3.yaml) | `bash submit_sweeps.sh task3` |
| [Task 4 evaluation](wb_configs/task4.yaml) | `bash submit_sweeps.sh task4` |

**Task 4 requires Task 2 checkpoints.** With `all`, SLURM starts Task 4 only after the Task 2 array exits successfully. A failed or timed-out Task 2 array cancels the dependent job. Resubmit Task 2 as needed, verify the required runs and weights in `model_saves/`, then submit Task 4 with the same `SERIES`. Standalone Task 4 starts without a dependency. A successful array exit alone does not guarantee every checkpoint exists.

#### Resources and repeat submissions

| Variable | Default | Meaning |
|---|---|---|
| `PARTITION` | `pgi15` | SLURM partition |
| `WALLTIME` | `1-00:00:00` | Time limit per array element |
| `CPUS` | `8` | CPUs per agent |
| `AGENTS` | `1` | Array elements per sweep |
| `COUNT` | Unset | Run limit per agent. Only available for a single sweep |
| `WANDB_ENTITY` | `ybouhadjar` | W&B user or team |
| `SERIES` | `default` | Groups sweep IDs and checkpoints across submissions |

The launcher stores IDs, submitted YAML copies, registration output and job logs in `logs/sweeps/<entity>/<series>/`. Keep this directory to reuse IDs. Repeating a command adds workers to the existing sweep. It does not resume a partially trained model. Set a new series, for example `SERIES=trial2 bash submit_sweeps.sh all`, to start fresh or register changed configurations.

The submitted copies use online data generation and take Task 3 warmup steps from the grid. The source YAML files stay unchanged. Launcher checkpoints include the series, task group, requested model width and warmup steps in their filenames via a hash. Task 4 uses the Task 2 group.

### Run a W&B sweep without SLURM

For manual registration, run the following once per sweep. This uses the original YAML and its default file-based data generation.

```bash
wandb login
python generate_sweep_id.py wb_configs/task1_complexity.yaml
```

Replace `SWEEP_ID` with the printed ID and use the entity that owns the sweep.

```bash
wandb agent --count 1 your_username_or_team/SeqBench_OneHot/SWEEP_ID
```

Omit `--count 1` to keep taking runs. Manual runs use the original checkpoint naming scheme, so different warmup settings can overwrite the same file.

## Citation

If you use SelectivBench code base or its derived tasks from SymSeqBench, please cite the following paper:

* Bouhadjar, Y., Fabre, M., Schmidt, F & Neftci, E (2026). Dissecting Linear Recurrent Models: How Different Gating Strategies Drive Selectivity and Generalization. [arXiv:2601.12598](https://arxiv.org/abs/2601.12598).


```bibtex
@misc{Bouhadjar26_SelectivBench,
      title={Dissecting Linear Recurrent Models: How Different Gating Strategies Drive Selectivity and Generalization}, 
      author={Younes Bouhadjar and Maxime Fabre and Felix Schmidt and Emre Neftci},
      year={2026},
      eprint={2601.12598},
      publisher={arXiv},
      doi={10.48550/arXiv.2601.12598},
      url={https://arxiv.org/abs/2601.12598}, 
}
```

## Project Structure

```
SelectivBench/
├── symseqbench/      # Legacy snapshot for reference
├── wb_configs/       # W&B sweep config files for each benchmark task
├── models/           # Models implementation
├── submit_sweeps.sh  # SLURM job arrays for W&B sweeps
├── generate_sweep_id.py  # Register a W&B sweep from YAML
├── train.py          # Training and evaluation script
└── README.md
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

### symseqbench Directory

The `symseqbench/` directory contains code derived from both [SeqBench](https://github.com/symseqbench/SeqBench) and [SymSeq](https://github.com/symseqbench/SymSeq) projects, both of which are licensed under the MIT License. The code in this directory is therefore also licensed under the MIT License. See the [symseqbench/LICENSE](symseqbench/LICENSE) file for details.

**Additional Note:** The `dataset/shd_ssc.py` file contains code from the Idiap Research Institute and is licensed under BSD-3-Clause. See the file header for details.
