# EMG Supervisor

EMG Supervisor is an offline research platform for deciding whether, and how, to update a myoelectric decoder after an electrode or cuff is redonned. It combines calibration quality assessment, evidence for channel failure or cuff rotation, a short prompted verification trial, and explicit commit, rollback, and escalation rules.

The principal finding is that a supervised device workflow should not treat renormalisation as universally safe or universally unnecessary. The first Supervisor v2 run on 16 held-out participants found that renormalisation performed strongly overall, but one natural re-donning case remained harmful and the channel-failure detector did not achieve its prespecified sensitivity threshold.

> **Status:** experimental research software. Supervisor v2 is not approved for fitting, releasing, or controlling a prosthesis. The results described here are based on public GRABMyo recordings and synthetic perturbations; they are not a clinical validation, a real-time implementation, or evidence of safety for a user population.

## 1. Endeavour

Surface EMG electrode arrays change the myoelectric signal when a prosthesis is redonned. In practice, an apparently small change in the socket, cuff position, skin impedance, or channel quality can shift feature distributions and reduce decoder performance.

The project studies a defensible answer to this operational question:

> Given an unlabelled calibration recording and a frozen day-one decoder, can the system identify when a correction is reliable, diagnose a plausible failure mode, apply the least disruptive update, and verify the update before retaining it?

The system distinguishes:

- **Static:** retain the frozen day-one decoder.
- **Renormalise:** update feature scaling from the current calibration.
- **Drop:** renormalise and refit without confirmed or suspected failed channels.
- **Remap:** renormalise and correct a detected cuff/forearm ring permutation.
- **Drop + remap:** combine the channel and rotation corrections.
- **Escalate:** request a professionally supervised labelled recalibration.

These choices reflect the practical principle that changing channel geometry or retraining the decoder is more consequential than scaling features.

## 2. Evidence and current status

### Experimental basis

The project uses the GRABMyo 43-participant dataset:

- 28 EMG channels after excluding the dataset's unused channels.
- 17 gesture classes, including rest.
- A day-one model trained on Session 1, trials 1–4.
- Session 1 as the same-day control, Session 2 and Session 3 as natural re-donning bases.
- 200 ms windows at 100 ms steps and a feature vector containing MAV and waveform length.

Participants are partitioned according to a predeclared stage plan:

| Stage | Participants | Purpose | Status |
|---|---:|---|---|
| Development | P1–P5 | Fit v1 and v2 methods and freeze thresholds | Used |
| Stage A | P6–P21 | One held-out exploratory evaluation | **Completed: n = 16** |
| Stage B | P1–P21 | Leave-one-participant-out development only | Not the confirmatory stage |
| Final | P22–P43 | One locked confirmatory run | Locked |

P1–P5 are development participants and must not be reported as independent validation. The 784-case Stage A run is exploratory because it includes 16 participants rather than the prespecified minimum of 20.

### Stage A headline

The latest Supervisor v2 run is recorded in [the Stage A summary](results/07_supervisor_v2/20261126-222834/summary.md).

Key findings:

- **Renormalisation:** improved 26 of 32 natural re-donning cases and was harmful in 1 of 32. One participant showed harm on at least one natural day.
- **False-intervention control:** renormalisation was harmful in no s1 same-day negative-control case, but this cannot establish a general safety guarantee.
- **Calibration quality:** the joint quality model achieved 0.931 AUC for by-construction bad calibration, with confidence intervals that supported held-out detection.
- **Channel diagnosis:** channel-failure precision was high, but sensitivity was 0.43; therefore the prespecified channel-detection hypothesis was rejected.
- **Rotation diagnosis:** rotation recovery supported the forearm-only remap rule, with no committed remap on the natural s2/s3 cases in this run.
- **Verified policy:** `v2_verified` achieved 0.741 mean balanced accuracy and 0.088 residual loss versus day one, compared with 0.645 and 0.183 for always-renormalise.
- **Burden:** 109.962 seconds and 21.992 gestures per case on average, with 8% unnecessary interruptions and 23.9% escalation rate.

Policy order of performance in Stage A was:

`v2_verified` > `v2_repeat` / prompted recalibration > `v2_auto` > v1 supervisor > always-renormalise > static.

These are offline case-level estimates. They are not throughput, battery, setup, or clinical-use estimates.

## 3. System architecture

The implementation separates label-free decisions from evaluation scoring.

```mermaid
flowchart TD
  A[Day-one decoder and reference statistics] --> B[Unlabelled 17-segment calibration]
  B --> C[Segment and activity checks]
  C --> D{Flagged prompts}
  D -->|1-6| E[Targeted prompted repeat]
  D -->|0 or >6| F[No repeat or repeat veto]
  E --> F
  F --> G[Calibration-quality model]
  G --> H[Channel and cuff-rotation diagnosis]
  H --> I[Static / renorm / drop / remap candidates]
  I --> J[Separate four-gesture prompted probe]
  J --> K{Probe result}
  K -->|Renorm harms static| L[Rollback to static]
  K -->|Confirmed fix passes| M[Commit least-disruptive fix]
  K -->|Uncertain| N[Static or escalation]
```

### 1. Frozen reference

The system first trains a linear discriminant analysis decoder on Session 1 trials 1–4. It retains per-feature means and standard deviations for decoder normalisation and stores day-one reference RMS, correlation, burst, and confidence statistics.

The reference decoder is never refit by the label-free supervisor unless a diagnosed channel is being removed.

### 2. Calibration-quality assessment

The quality model uses three primary indicators:

- Previous-gesture entropy in the static prediction stream.
- Burst ratio.
- Agreement between static and renormalised predictions.

Segment-level checks can request one repeat of up to six prompts that appear transient or inactive. A repeat that produces more than six flags is treated as ambiguous and is not used.

The quality model predicts whether calibration is “bad by construction.” This is a controlled data-quality task, not a direct medical diagnosis.

### 3. Diagnosis

The diagnosis stage produces evidence levels rather than automatic action.

**Channel failure** requires evidence from amplitude, persistence, neighbour correlation, and, for noise, WL/MAV activity:

- A confirmed channel is one with sufficiently large amplitude or high-frequency evidence, persistence across segments, and loss of correlation with ring neighbours.
- A suspected channel has only partial evidence and cannot trigger an unrestricted disruptive change.
- Weak channels are not confirmed failures. They are intentionally treated as benign gain changes that renormalisation may correct.

**Cuff rotation** is assessed in ring groups by circular shift. Confirmation requires a consistent shift across the ring, a substantial SSE improvement, and corroborating correlation structure. The probe and the no-fire rule on natural redonning sessions are required before committing a remap.

The natural s2/s3 sessions do not contain measured displacement. A result labelled `rotation` there is therefore unknown, not ground truth.

### 4. Probe and commit

The probe uses prompted trials that are separate from calibration and final evaluation:

| Base | Calibration | Probe | Evaluation |
|---|---|---|---|
| s1 | Trial 5 | Trial 6 | Trial 7 |
| s2/s3 | Trial 1 | Trial 2 | Trials 3–7 |

Probe gestures are 11, 12, 15, and 16 (Wrist Extension, Wrist Flexion, Hand Open, and Hand Close). Probe labels come from the system's own prompts. Evaluation labels are not read until the case decision is complete.

Commit rules:

- Renormalisation is the default when quality passes.
- Renormalisation is rolled back if probe accuracy is 0.05 or more below static accuracy.
- A suspected fix requires at least a 0.10 probe gain and improvement or equality in at least three of four probe gestures.
- A confirmed fix is retained if it is non-inferior to the current candidate by 0.02.
- The committed probe accuracy below day-one probe accuracy minus 0.10 triggers a labelled recalibration escalation.

## 4. Scoring and study controls

### Outcomes

For each case, balanced accuracy difference is:

`d = renormalised balanced accuracy - static balanced accuracy`

The prespecified thresholds are:

- Harm: `d < -0.03`
- Benefit: `d > +0.03`
- Acceptable: within `0.10` of the unperturbed day-one reference

The oracle reported in summaries is an upper bound: the best available correction slot for that case. It is not a deployable policy.

### Leakage controls

- Calibration structures contain windows, segment identifiers, RMS, and prompt sequences, but no evaluation labels.
- Decisions are written to a case row before evaluation labels are scored.
- Quality and v1 comparison models are fitted on P1–P5 for Stage A.
- Reported P6–P21 results remain separate from the fitting participants.
- The script asserts participant disjointness and refuses final-test participants unless run under the final-run guard.
- Run artifacts include the exact config, git revision, dirty state, seed, versions, and timestamp.

### Statistical conventions

- Participant bootstrap confidence intervals are used for the 16-person Stage A report.
- Cases are correlated within participant and day.
- Clopper-Pearson intervals are used for prespecified participant and case harm rates.
- Any result with fewer than 20 participants is labelled exploratory.
- Final status requires P22–P43 and a clean, committed final configuration.

## 5. Comparison policies

| Policy | Purpose |
|---|---|
| `static` | No intervention baseline |
| `always_renorm` | Renormalise every case |
| `v1_supervisor` | Original learned harm/gain supervisor |
| `v2_auto` | Quality and confirmed-diagnosis decisions without repeat or probe |
| `v2_repeat` | Targeted repeat plus quality/diagnosis decisions |
| `v2_verified` | Full repeat and separate-probe workflow |
| `recal_prompted` | Prompted full recalibration baseline |
| Oracle | Per-case best correction slot, not a real policy |

No policy should be selected by its mean balanced accuracy alone. Safety, harmful rate, missed intervention, unnecessary intervention, user time, gestures, interruptions, and escalation rate are all reported.

## 6. Synthetic conditions

The controlled evaluation applies synthetic perturbations to GRABMyo raw EMG:

- Global gain
- Randomly selected channel gain
- Benign weak channels
- Dead channels
- Broadband channel noise
- Cuff rotation on selected ring groups
- Wrong prompted gestures
- User response with rest instead of the prompted action
- Short transient bursts

The first run is intended to separate explanations and stress-test the supervisor. These perturbations are not a substitute for measured channel failure, sweat, impedance drift, socket displacement, motion artefact, saturation, or individual anatomy.

Important limitations:

- A single calibration trial cannot resolve every ambiguity.
- Wrong-gesture and rest-instead conditions simulate user noncompliance.
- A transient repeat in the software uses a clean repeated segment and is optimistic.
- Probe compliance is assumed.
- The recording system provides no posture or cuff displacement ground truth.
- Channel coordinates are inferred from the GRABMyo electrode-ring layout.
- The quality target is by-construction data quality, not a clinically observed outcome.

## 7. Stage A hypotheses

The fixed criteria are in `configs/supervisor_v2.json`.

| Hypothesis | Stage A result |
|---|---|
| H1: default renormalisation safe on natural redonning | **UNRESOLVED** — 1/16 participants showed harm; participant CP upper bound was 0.30 |
| H2: calibration quality detectable on new participants | **SUPPORTED** — joint bad-calibration AUC 0.931 |
| H3: channel failure diagnosis reliable | **REJECTED** — sensitivity 0.43, precision 1.00, benign false-confirm 0.00 |
| H4: rotation diagnosis does not fire on natural redonning | **SUPPORTED** — no confirmed rotation or committed remap on natural s2/s3 cases |
| H5: verification prevents harmful commits | **REJECTED** — verified harmful 1.3% versus v2_auto 0.5% |
| H6: verified policy non-inferior to always-renormalise | **SUPPORTED** — difference 0.095 with CI low 0.084 |
| H7: burden acceptable | **SUPPORTED** — 8% unnecessary interruptions and 25 seconds extra time |

The hypotheses are process controls. Support in an exploratory run does not promote the policy to a clinical or commercial claim.

## 8. Outputs

Running Supervisor v2 creates:

- `cases.csv`: one row per participant, base, condition, and repeat, containing pre-evaluation indicators, diagnoses, probe decisions, and evaluation outcomes.
- `summary.md`: policy, diagnosis, safety, burden, condition, recovery, and hypothesis reports.
- `burden_vs_loss.png`: user-interaction burden against residual loss versus day one.
- `config_used.json`: exact configuration used for the run.
- `run_info.json`: timestamp, git hash, dirty state, seed, language dependencies, and case count.

Primary artifacts for the completed Stage A run are under [results/07_supervisor_v2/20261126-222834](results/07_supervisor_v2/20261126-222834).

## 9. Reproduction

Run from the repository root.

```powershell
python scripts\07_supervisor_v2.py --config configs\supervisor_v2.json
```

The default configuration evaluates P6–P21 and refuses P22–P43 unless explicitly used for the final run.

For P22–P43:

1. Change `stage` to `"final"` in `configs/supervisor_v2.json`.
2. Commit the configuration and implementation.
3. Confirm that `git status --porcelain` is empty.
4. Run only once:

```powershell
python scripts\07_supervisor_v2.py --config configs\supervisor_v2.json --final
```

The final guard requires a clean working tree and a clean, committed final configuration.

### Environment

The repository is Python-based and uses NumPy, pandas, SciPy, scikit-learn, wfdb, matplotlib, and PhysioNet tooling. A local virtual environment is not committed.

A typical setup is:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install numpy pandas scipy scikit-learn wfdb matplotlib
```

GRABMyo data is intentionally excluded from version control and is expected under `data/grabmyo`.

The data downloader for P6–P21 is [scripts/dl_p6_21.py](scripts/dl_p6_21.py). It uses the local `RECORDS` file and should only be run after participant-level integrity approval.

## 10. Repository map

| Path | Purpose |
|---|---|
| [src/grabmyo.py](src/grabmyo.py) | GRABMyo loader, windowing, MAV/WL feature extraction |
| [src/supervisor.py](src/supervisor.py) | v1 frozen decoder, indicators, perturbations, and decision logic |
| [src/supervisor_v2.py](src/supervisor_v2.py) | v2 quality, diagnosis, candidate, and probe logic |
| [scripts/07_supervisor_v2.py](scripts/07_supervisor_v2.py) | Stage A and final-run orchestration |
| [configs/supervisor_v2.json](configs/supervisor_v2.json) | Participant split, conditions, thresholds, and hypotheses |
| [DESIGN_v2.md](DESIGN_v2.md) | Full v2 design and pre-run rationale |
| [DESIGN.md](DESIGN.md) | Original v1/v1-supervisor design |
| [docs/docs/06_run1_notes.md](docs/docs/06_run1_notes.md) | Notes and cautions from the v1 exploratory run |
| [results/](results) | Timestamped reports and generated plots |

## 11. Development rules

- Freeze the configuration before a participant set is touched.
- Do not retune thresholds after a held-out result.
- Treat P1–P5 as burned development data.
- Move a threshold or a diagnosis rule only in a new versioned configuration.
- Keep final P22–P43 locked until a Stage B decision is complete.
- Preserve evaluation labels outside the decision path.
- Report exploratory uncertainty honestly rather than converting it into a deployment claim.
- Separate offline synthetic performance from clinically relevant performance.

## 12. Engineering and product caveats

Before this work could inform a device feature, additional work is required:

- Independent, prospective human participants.
- Real redonning and socket displacement measurements.
- Real channel impedance, noise, saturation, sweat, and motion data.
- Prospective probe compliance and interruption burden.
- Failure-state testing and safe fallback behaviour.
- Cybersecurity and data-governance review.
- IEC 62304-compatible software lifecycle controls, risk management, verification, and validation.
- Clinical workflow approval and use by qualified prosthetists or clinicians.

The current code is not a real-time EMG pipeline and does not include hardware control, safety interlocks, or on-device updates.
