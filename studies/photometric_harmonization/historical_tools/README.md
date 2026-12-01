# Historical tools

These files preserve the original pilot scripts and the packaging helpers that generated the historical evidence. Run commands from the study root. Each helper works on the experiment directories named in its source.

| File | Role |
| --- | --- |
| [executed-source-6](executed-source-6/) | Exact Python and JSON sources used in the initial six-view pilot. Later pilot code and its setup guide are in [outputs/research](../outputs/research/README.md). |
| [build-renderer.cmd](build-renderer.cmd) | Windows build of the three Graphdeco CUDA extensions using the original Visual Studio installation and GPU architecture. |
| [package_evidence.py](package_evidence.py) | Validates the historical pilot checkpoints and writes its evidence ZIP. |
| [make_seed_evidence.py](make_seed_evidence.py) | Builds the paired-seed figure and evidence archive. The first argument identifies the seed job launcher. |
| [build_cpu_replay.py](build_cpu_replay.py) | Generates the self-contained CPU replay notebook from prepared inputs and owned weights. Provide the study root and the directory containing `scripts/` as positional arguments. In this layout both are the study root. |
| [teammate_transfer.py](teammate_transfer.py) | Historical helper for copying selected teammate snapshot files. Reads file records from standard input and a destination from `TEAM_SNAPSHOT`. |
| [network-visual.template](network-visual.template) | Template for the original interactive walkthrough. Open the [complete offline visualization](../visualization/correspondence-guided-correction.html) to use the embedded examples. |

The visualization preserves the complete original interactive widget inside a standalone UTF-8 HTML page. The embedded widget’s SHA-256 is `b21533694f8d08e6740e2617f87fe09efa6c6e619fbfa2cdc2aaab32a3268406`. It demonstrates the earlier scan 83 prototype. The final capped model and comparative results are described in the [study report](../outputs/published_comparison/report.md).
