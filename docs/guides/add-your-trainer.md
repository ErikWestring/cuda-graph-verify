# Add your trainer: step by step

Start from the smallest example that matches your step. No file under `src/cgeval` changes.

| Your step is | Copy | Needs |
| --- | --- | --- |
| plain PyTorch, run eagerly on a GPU | [examples/minimal_eager_gpu/trainer.py](../../examples/minimal_eager_gpu/trainer.py) | a CUDA GPU |
| captured once in a CUDA graph and replayed | [examples/minimal_cudagraph/trainer.py](../../examples/minimal_cudagraph/trainer.py) | a CUDA GPU |
| anything, to try it on a CPU first | [examples/custom_backend/my_cudagraph_trainer.py](../../examples/custom_backend/my_cudagraph_trainer.py) | nothing |

1. **Copy the example** next to where you run `cgeval`, for example `cp examples/minimal_eager_gpu/trainer.py my_trainer.py`, and rename the class.
2. **Plug in your step.** Each example holds one line marked `# <- your step here`: replace the shipped trainer in `self._inner` with yours. The class must keep three methods, `capabilities()`, `train(seeds, sink)` and `step_from(state)`; what each must return is in [Adding your own trainer](../extending.md#the-port-contract).
3. **Check the contract.** `uv run cgeval check-backend my_trainer:MyClass --device cuda` prints one PASS or FAIL line for each of the nine requirements (R1 to R9); fix the first FAIL and rerun. Leave `--device` out on a machine with no GPU.
4. **Register it** so you can name it. Either keep using `module:Class`, or declare the `cgeval.backends` entry point as in each example's `pyproject.toml`, after which `cgeval backends` lists it and `--trainer my_eager_gpu` finds it. Or put it in the config: `trainers = ["my_trainer:MyClass"]` under `[run]`.
5. **Grade it against the references.** `uv run cgeval certify --gpu --trainer my_trainer:MyClass --config examples/custom_backend/smoke.toml --no-clock-lock` runs S0 to S4 and the report. `--stage S4` is quicker but checks one step only and never runs your `train()`. On a CPU use `certify --cpu` (for the fallback example, prefixed with `MY_TRAINER_CPU=1`) with `examples/custom_backend/smoke.toml`, the same model for 5 steps, which finishes in under a minute.
6. **Check parity.** To compare your `train()` bit for bit with a shipped trainer, see [Checking parity](../extending.md#checking-parity).
6. **Read the verdict.** A FAIL names the stage and the tensor that left its margin; see [Reading a FAIL](../extending.md#reading-a-fail).

The examples are tested: `examples/custom_backend` runs on a CPU in CI, and the two minimal trainers pass the contract kit on the 4090 with `uv run pytest -m gpu examples/minimal_eager_gpu examples/minimal_cudagraph`.
