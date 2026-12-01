# Colab replay of frozen input correction

On 28 November 2026, a standard Colab CPU independently reproduced all 12 corrected input photographs for DTU scan 37. Every one of the 2,764,800 decoded RGB values matched the local Windows export. The largest difference in the continuous 5×5 local tone field was 5.96 × 10⁻⁸. This verifies portability of the frozen preprocessing output on this object. Geometry was evaluated separately. [Recorded kernel output](colab_replay_result.json) · [Executed Colab notebook](colab_replay.ipynb)

## What ran

The notebook checks the SHA-256 of its embedded archive and runs the project's actual export command against scan 37, using frozen weights and the ordinary mixed-light observation bundle. The primary checkpoint was selected at update 320. After inference, the scoring cell opens the 12 local primary predictions and their saved 5×5 fields for comparison. The comparison uses decoded RGB to avoid dependence on PNG encoder versions. The notebook includes its inference code, model weights and inputs and runs without a Drive mount. A successful zero-gain identity check, exact bypass on unsupported pixels, and exact saturation preservation are recorded by the exporter. [Self-contained notebook](colab_replay.ipynb)

The cloud kernel reported Linux x86_64, Python 3.13.18, PyTorch 2.14.1+cpu, NumPy 2.4.6 and Pillow 11.3.0. The independent replay covered inference only. It adds one reproducibility check to the six-scene design and contributes no additional scene, reconstruction, or training seed.

The independent run used a standard Colab CPU with High-RAM disabled. Loading the bundle took about four seconds and the replay cell took about 20 seconds.
