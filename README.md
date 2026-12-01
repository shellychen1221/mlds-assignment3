# Assignment 3: Federated Learning and Differential Privacy

FedAvg on Federated EMNIST (100 clients, 62 classes), parallel client updates with Ray Core, and the Laplace mechanism for input perturbation. All federated logic is implemented from scratch with PyTorch and NumPy; no federated-learning libraries are used.

## Setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Place the two data files from Canvas in `data/` (they are not tracked by git):

```
data/train_data.npy
data/test_data.npy
```

Run every command below from the **repository root**.

## Repository structure

```
src/
  data.py                 Load clients, invert pixels, per-client 80/20 train/val split
  model.py                2-layer MLP (784 -> 128 ReLU -> 62), local SGD training, evaluation
  plot_distribution.py    Part 1.1.1: class distribution plots
  centralized.py          Centralized baseline (upper bound for FedAvg)
  fedavg.py               Part 1.1: sequential FedAvg
  sweep_CE.py             Part 1.1.4: sweep over client fraction C and local epochs E
  final_test.py           Part 1.1.5: final model with chosen hyperparameters + test accuracy
  fedavg_ray.py           Part 1.2: FedAvg with one Ray actor per selected client
  dp.py                   Part 2.1: Laplace mechanism + FedAvg on perturbed data
  sweep_b.py              Part 2.2: accuracy vs. noise scale b
  plot_noise_examples.py  Example images under different noise scales
experiments/
  sanity_tests.py                 Fast validation tests T1-T8
  first_rounds_trace.py           Step-by-step trace of the first 10 FedAvg rounds (P1-P5)
  test_ray_matches_sequential.py  Ray FedAvg == sequential FedAvg
  iid_vs_noniid.py                Effect of the non-IID partition (+ per-client fairness plot)
  seed_robustness.py              Final configuration over 3 seeds
  ray_timeline.py                 Timeline (Gantt chart) of Ray client actors
  edge_case_tests.py              E1-E4: forces each edge case to happen and checks the result
  per_class_vs_b.py               Per-class test accuracy vs. noise scale b (Figure 16)
plots/      All figures
results/    JSON logs of every run and the final model weights
```

## Reproducing the results

| Step | Command | Output | Time* |
|---|---|---|---|
| Data distribution | `python src/plot_distribution.py` | `plots/class_dist_*.png`, `plots/samples_per_client.png` | seconds |
| Centralized baseline | `python src/centralized.py` | `plots/centralized_baseline.png` | ~1 min |
| FedAvg (C=0.1, E=5) | `python src/fedavg.py` | `plots/fedavg_C0.1_E5.png` | ~1 min |
| C and E sweep | `python src/sweep_CE.py` | `plots/sweep_CE_curves.png`, `plots/sweep_CE_heatmap.png` | ~9 min |
| Final model + test | `python src/final_test.py` | `plots/fedavg_final.png`, `results/fedavg_final_model.pt` | ~1 min |
| Ray FedAvg | `python src/fedavg_ray.py` | `plots/fedavg_ray.png` | ~7 min |
| Laplace noise, one b | `python src/dp.py --b 0.5` | `plots/dp_b0.5.png` | ~1 min |
| Noise examples | `python src/plot_noise_examples.py` | `plots/dp_noise_examples.png` | seconds |
| Noise-scale sweep | `python src/sweep_b.py` | `plots/dp_accuracy_vs_b.png` | ~7 min |

\*Approximate times on a laptop CPU. Every script accepts or fixes a random seed, so results are reproducible. Sweep scripts save each run to `results/` and skip runs that already exist, so they can be interrupted and resumed.

Useful options: `python src/fedavg.py --C 0.05 --E 1 --rounds 100`, `python src/fedavg_ray.py --clients_per_round 4 --E 10`.

## Validation experiments

Each test states a prediction from theory before running, then checks the observed output against it.

```bash
python experiments/sanity_tests.py                  # T1-T8, ~20 s, prints PASS/FAIL per test
python experiments/first_rounds_trace.py            # first 10 rounds, ~1 min, prints PASS/FAIL for P1-P5
python experiments/test_ray_matches_sequential.py   # ~1 min
python experiments/iid_vs_noniid.py                 # ~1 min
python experiments/seed_robustness.py               # ~3 min
python experiments/ray_timeline.py                  # ~30 s, plots/ray_timeline.png
python experiments/edge_case_tests.py               # ~1 min, E1-E4, prints PASS/FAIL
python experiments/per_class_vs_b.py                # ~7 min, plots/per_class_vs_b.png
python src/dp.py --b 0                              # must reproduce final_test.py exactly
```

| Test | What it checks | Prediction | Observed |
|---|---|---|---|
| T1 | Untrained model | loss ≈ ln(62) = 4.127 | 4.140 |
| T2 | Averaging identical models | model unchanged | max diff 7e-9 |
| T3 | Weighted average by hand (n = 300, 100) | 5.0 (a plain mean gives 6.0) | 5.0000 |
| T4 | Client order reversed | aggregation unchanged | max diff 7e-9 |
| T5 | Learning rate 0 | global model frozen | max diff 3e-8, constant accuracy |
| T6 | One client holding all data, C = 1, E = 1 | identical to centralized SGD | max diff 0 |
| T7 | Labels shuffled | chance-level validation accuracy (no leakage) | 4.5% (majority class 5.8%) |
| T8 | Laplace noise statistics | mean 0, E\|ε\| = b, Var = 2b² | matches for b ∈ {0, 0.1, 0.5, 2} |
| Ray | Ray vs. sequential, same seed | identical weights | max diff 0, same clients every round |
| b = 0 | Laplace with b = 0 vs. no noise | identical run | identical to 4 decimals |
| Trace | First 10 rounds, fixed seed, every selected client | P1 local training lowers each client's loss; P2 aggregated model is worse on each client than its own local model (client drift); P3 aggregated model beats the round's starting model; P4 weights = n_k / Σn; P5 val accuracy rises | All 5 hold; val acc 0.4% → 55.0%, rising in 10/10 rounds |
| Baseline | FedAvg vs. centralized | FedAvg slightly below | 76.2% vs. 80.3% val |
| IID | Shuffle data across clients, same sizes | faster, higher, fairer | 70% val in 44 vs. 63 rounds; per-client std halved |
| Seeds | 3 seeds, final configuration | within ~1 point | 76.8% ± 0.3% test (mean ± std) |
| E1 | C = 0.001 (C x K rounds to 0) | exactly 1 client per round | 1 client in each of 5 rounds |
| E2 | Synthetic clients with n = 1, 2, 3, 5 | no crash; val >= 1 whenever n >= 2 | n=2,3,5 get 1 val sample; n=1 keeps its sample for training |
| E3 | Wipe a never-selected vs. a selected client's images | 0 change vs. some change | 0 vs. 4.4e-3 max weight difference |
| E4 | Ray limited to 2 CPUs, 4 clients per round | actors queue, no deadlock | 3/3 rounds complete, 4.6-5.1 s per round |
| Ray timeline | Actor start/end times over 5 rounds, 8 CPUs | 4 actors per round run concurrently; each actor lives only within its round | All 4 start together each round; startup 1.95 s vs. training 0.83 s per actor |

## Main results

| Setting | Test accuracy |
|---|---|
| Centralized baseline (30 epochs, val) | 80.3% |
| FedAvg, C = 0.1, E = 10, 200 rounds | 76.8% ± 0.3% (mean ± std, 3 seeds) |
| Ray FedAvg, 4 clients/round, E = 10, 200 rounds | 75.8% |
| FedAvg + Laplace noise, b = 0.1 (chosen) | 71.5% |
| FedAvg + Laplace noise, b = 0.5 | 54.0% |

## Implementation notes

- **Pixel inversion.** The raw images have a white background (value 1). I invert them (`1 - x`) so the background is 0; without this, centralized training reached only 57.7% validation accuracy after 30 epochs, with drops of up to 17 points between epochs (80.3% with inversion).
- **Weighted metrics.** Aggregated loss and accuracy sum correct predictions and losses over all clients before dividing, so large clients count proportionally.
- **Ray actors.** Actors are created only for the clients selected in a round, use 1 CPU each, and are killed as soon as their update returns. An actor holds its CPU for its whole lifetime, so waiting for all of them before killing any would deadlock on a machine with fewer CPUs than clients per round. With 4 clients per round, Ray takes 2.12 s per round versus 0.19 s for the sequential version, because actor startup dominates for a model this small. Ray workers get `src/` on their `PYTHONPATH` through `runtime_env`, and actors copy arrays from the object store because they are read-only.
- **Laplace noise.** Noise is added once to each client's training images before training (not every epoch, which would average it away). Validation and test data stay clean.
