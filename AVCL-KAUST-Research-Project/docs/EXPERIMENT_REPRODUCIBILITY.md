# Experiment Reproducibility Checklist

Use this checklist for every Adaptive Video Continual Learning experiment. Record the
actual values from the run configuration and logs; do not infer missing values or
replace failed runs with successful-looking results.

## 1. Dataset and split

- [ ] Dataset name, version/source, and local path recorded
- [ ] Official split identifier recorded (for example, UCF101 split 1)
- [ ] Class list and class order saved
- [ ] Number of available classes and train/test videos recorded
- [ ] Missing or unreadable videos documented
- [ ] Dataset is stored outside Git; only metadata and small derived summaries are committed

## 2. Experimental configuration

- [ ] Method recorded: finetune, ER, EWC, or adaptive
- [ ] Model architecture and initialization recorded
- [ ] Random seed recorded
- [ ] Classes per task and task sequence recorded
- [ ] Epochs, optimizer, learning rate, and batch size recorded
- [ ] Frames per video and input resolution recorded
- [ ] Replay-memory budget recorded in frames
- [ ] Frame-selection strategy recorded (uniform, random, motion/diversity adaptive)
- [ ] Configuration file archived with the run outputs

## 3. Compute environment

- [ ] Python and package versions recorded
- [ ] PyTorch and torchvision versions recorded
- [ ] Operating system and CPU/GPU model recorded
- [ ] CUDA version and device name recorded when applicable
- [ ] Execution time and any resource limitations recorded

## 4. Evaluation and outputs

- [ ] Average accuracy by task recorded
- [ ] Forgetting and backward transfer recorded
- [ ] Replay-memory usage recorded
- [ ] Wall-clock runtime recorded
- [ ] Metrics CSV and run summary JSON saved
- [ ] Accuracy-by-task plot and accuracy matrix saved where generated
- [ ] Failed, interrupted, or incomplete runs retained and clearly labelled

## 5. Fair comparison

- [ ] Compared methods use the same dataset split and class order
- [ ] Model initialization and training budget are controlled
- [ ] Replay methods use the same frame budget
- [ ] Validation data is used for tuning; test data is not used for tuning
- [ ] At least three seeds are run for research-level comparisons
- [ ] Results are reported as mean and standard deviation across seeds
- [ ] Ablations are labelled as future work until actually implemented and run

## 6. Run record template

Copy this section into a run-specific record and fill it with measured values.

| Field | Recorded value |
|---|---|
| Run ID / date | TODO |
| Dataset and split | TODO |
| Class order | TODO |
| Method | TODO |
| Seed | TODO |
| Epochs / optimizer / learning rate | TODO |
| Frames per video / resolution | TODO |
| Replay-memory budget | TODO |
| Python / PyTorch versions | TODO |
| Hardware / device | TODO |
| Average accuracy | TODO |
| Forgetting | TODO |
| Backward transfer | TODO |
| Runtime | TODO |
| Output directory | TODO |
| Deviations / failures | TODO |

## Reporting rule

Only report values produced by the recorded run. Distinguish synthetic smoke tests,
preliminary pilot runs, and full UCF101 experiments. Do not describe an unexecuted
experiment or unimplemented ablation as completed.
