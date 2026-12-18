# Delayed effects of telemetry discontinuities on hard drive failure forecasts and maintenance priorities

This repository accompanies the study by Taner Yılmaz, Fırat University. It provides six frozen survival predictors and the analysis of how a drop in a recorded power-on counter changes forecasts when the last high reading leaves a rolling history.

The matched panel pairs IDIL and a 45-unit gated recurrent unit (GRU) at training seeds 13, 43 and 44. Each fit was trained on a GPU and evaluated separately on the CPU. The analysis uses the Backblaze Drive Stats archive. The event definition was informed by Q2 2026. Q3 contains subsequent records from the same fleet, including histories that began before July. The study measures the response of a predictor to a change in its inputs. The physical cause of the counter drop remains unknown.

## Inspect the results without downloading drive records

Run these commands in the repository root with Python 3.12. The first two commands use only the standard library.

~~~text
python -B run.py verify
python -B findings.py
~~~

The reference tables cover 4,020 drives with a pair of Q3 forecasts spanning the 90-record boundary. The mean absolute excess changes in 30-day risk were 0.83 and 24.68 percentage points for IDIL and the GRU. Excluding seed 44 yielded 0.69 and 2.22 points. These averages summarize the particular fitted models. They do not establish general architectural superiority.

## Install the CPU environment

The study used Python 3.12.16, PyTorch 2.11.0+cpu, NumPy 2.2.6 and SciPy 1.16.3 on x86-64 with AVX2. The code uses single-precision inference with one thread. ReportLab renders the calibration figure. A CUDA installation is unnecessary.

~~~text
conda create -n idil-reliability python=3.12 pip -y
conda activate idil-reliability
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -B run.py demo
python -B calibration.py
~~~

The demo loads all six inference checkpoints, verifies the state dictionaries and checks 7- and 30-day probabilities on artificial inputs. The plotting command reads the archived matched estimates and creates work/plot/figure6.pdf and work/plot/figure6.csv. It requires no source records. Installation and numerical results can vary across platforms. Compare the output with the supplied tables when changing hardware or libraries.

## Reconstruct the matched analysis from daily CSV files

Obtain the four quarterly ZIP archives from [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) for October–December 2025 and January–March, April–June and July–September 2026. Observe the provider’s terms and acknowledge Backblaze. Create a data directory in the repository root and place the original, unopened ZIP files inside it. The reader uses the daily file names, for example 2026-07-01.csv, and requires all 365 dates. It does not download, upload or extract arbitrary archive paths.

~~~text
python -B -u run.py reproduce
python -B findings.py --local
python -B calibration.py --input work/report/calibration.csv --out work/local_plot
~~~

The complete run is intended for a workstation with ample memory and free disk space. The program builds multiple 90-record history arrays and retains local intermediate files. It runs the jobs sequentially. No optimization or retraining takes place. To run the stages individually, use the following commands in order instead of reproduce.

~~~text
python -B -u run.py prepare
python -B -u run.py evaluate
python -B -u run.py report
python -B run.py compare
~~~

Preparation checks the dates, column names, drive keys and historical count of 7,165 target-family drops. The code reconstructs Q2 from the daily records. The study also compared Q2 with an earlier internal prediction cache. This distribution omits that cache. Evaluation runs 90 model and input combinations and 30 history-length tasks. The 90-record analysis reuses the reconstructed transitions and checks synthetic predictions. Reporting verifies the 4,020 paired drives and checks agreement of pooled censoring scores and inspection counts across routines. The files in work/report and work/sensitivity/report correspond to reference/quarterly and reference/sensitivity.

Run one instance at a time. Repeat the same command after an interruption. Completed tasks with valid receipts are reused. Keep the inputs and program fixed throughout. Move work to a separate location before switching versions or archives. The comparison prints row counts, maximum absolute differences across numeric fields and discrepancies in other fields. Differences require inspection. The separate findings check exits with an error if key results differ at the displayed precision.

## Files and scope

| Location | Contents |
| --- | --- |
| weights/ | Six tensor-only PyTorch state dictionaries. Each file retains the parameters and buffers of the selected fit. |
| src/sources.json | Model configurations, seeds, zero-based epochs, source digests and release digests. The original training snapshots included optimizer and random-number states, so their file digests differ from those of the portable weights. |
| src/manifest.json | Ordered channels, training transformations, family mapping, time scale and hazard intervals. |
| src/liquid_survival/ | IDIL (internal name peg_swls_v2), the matched GRU and forward routines. |
| src/fetch.py, inputs9.py, forward9.py | Local archive reading, calendar sampling, outcome construction, counter interventions and inference. |
| src/summarize9.py, evaluate_checkpoint.py | Weighted forecast scores, calibration, inspection lists, paired bootstrap and exact sign flips. |
| src/histories.py, boundary.py, followup.py | History lengths, single-reading restoration, clustered inference, censoring sensitivity and coverage of quarterly failures. |
| reference/ | Twenty-three aggregate tables. The data dictionary explains units and denominators. |
| SHA256.txt | Integrity checks for code, weight files, configurations, dependencies and reference tables. |

The six fitted models are intended for research on the matched comparison. Training code, optimizer states, individual drive records, the historical 82-predictor panel and the twenty additional quarterly fits are outside this distribution. The supplemental tables accompanying the paper include the broader comparisons. The archived reference numbers came from the study runs. Portability checks used synthetic daily records. A full replay on the original fleet with this standalone distribution remains a separate verification step.

The local data and work directories can contain drive identifiers. Keep them out of public commits. The analysis assumes the source observation process described in the article. Its forecasts do not constitute maintenance instructions.

## Attribution

Taner Yılmaz. *Delayed effects of telemetry discontinuities on hard drive failure forecasts and maintenance priorities*. Research software and matched inference checkpoints. Please identify the version or commit used when citing the software. Backblaze supplied the public Drive Stats data. OpenAI Codex assisted with the analysis code, validation routines, plotting and documentation.
