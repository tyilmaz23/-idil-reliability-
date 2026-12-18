# Matched analyses

The quarterly tables contain only the matched panel. The sensitivity tables use the same six fits. All estimates refer to aggregate results. A blank field indicates an unavailable or inapplicable estimate. Quarterly probabilities use a scale from 0 to 1. The original article defines the study design in Sections 4 and 5 and Supplementary Sections S11 to S19.

For Figure 6, select grid Q3_spread00, group fleet, horizon 30 and conditions clean and h24 in quarterly/calibration.csv. Each row gives a lower-inclusive bin, a landmark count, the count of known outcomes and the device- and censoring-weighted predicted and observed probabilities. The upper limit 1.000001 includes predictions equal to one. The last interval corresponds to Table S37. Symbols are open for fewer than 30 known outcomes. Empty bins have no row.

quarterly/ contains the Q2 and Q3 tables. The primary schedule is spread00. Refer to Sections S11-S15 for cohort selection, intervention coding, calendar grids and model identifiers.
calendar summarizes IPCW scores. calibration contains weighted bin summaries. transition contains marginal risks by offset. crossing uses the same drives on both sides of each transition. synthetic and synthetic_pairs describe controlled histories. maintenance contains counts per budget and lead requirement. paired reports seed-level contrasts and paired drive intervals. support.json gives cohort counts. Files with common3 in the name summarize the common training seeds.
In crossing, clean and h24 are mean signed changes and excess is their difference. In synthetic_pairs, delta is the mean case minus reference. The restoration comparison changes only the earliest value of SMART 9. In maintenance, budget_bp=100 represents one percent. The unresolved column counts reviews with incomplete outcome ascertainment. The units_x fields represent hypothetical penalties and have no monetary units.
The tables contain aggregate values only. Source data are from Backblaze Drive Stats at https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

The quarterly groups overlap. A first observed failure on a calendar schedule requires a preceding prediction within 30 days. The field recall_all in quarterly/maintenance* uses those scheduled events. It does not count every first recorded failure in the quarter. For the quarter-wide denominator of 279 use sensitivity/coverage.csv and the fields ending in _quarter. Never add overlapping groups or the results of different schedules.

In quarterly/, gru denotes the jointly matched GRU and idil denotes IDIL. Common3 uses seeds 13, 43 and 44. Without44 averages seeds 13 and 43.

The sensitivity/ directory describes exploratory analyses following inspection of Q3. Both methods used frozen GPU fits evaluated on CPU. The default contrast is IDIL minus the matched GRU. L is the history length in records. Horizons are days. The all group uses the three paired seeds. Omit groups average the two remaining seeds. Single-seed groups retain that pair only. Empty fields indicate inapplicable or unavailable summaries. The matched predictions were never averaged before computing individual absolute changes.

Section S15
window_support.csv identifies paired samples and counts. Reference follows 4,020 drives at all lengths. Q3 restricts both dates to that quarter. Q3_carry and Q3_new split it by the date of the first drop. Q3_exit verifies the exit of the high reading. Shared_complete4 requires four local offsets and a verified exit at every length. Prior and straddle are defined by the two dates relative to July.
effects.csv reports percentage points. Observed and continuity are successive risk changes. Excess is observed minus continuity. The fields idil_abs and gru_abs apply the absolute value before averaging. Abs_observed_minus_abs_continuity is a separate comparison of magnitudes. Seed_flip is the exact two-sided sign-flip probability over three seeds.
tails.csv summarizes absolute changes by fit in percentage points. The fields ending in gt count changes strictly above each stated threshold. For down_gt the threshold refers to the magnitude of the decrease.
ecdf.csv gives counts le at or below threshold_pp. Divide le by n for cumulative proportions.
controlled_levels.csv gives the percentage risk and counts ge90 with at least 90 percent risk. For original, before, last_high, all_low, after and restored, the histories are the unmodified sequence, simulated ages L-3, L-2, L-1, L, and age L-1 with its earliest measured value restored. Single_value in effects is all_low minus restored.

Section S16
cluster.csv gives IDIL-minus-GRU contrasts in percentage points. Drop uses the date of the first low reading. Exit uses the first forecast after the high reading left the window. Weeks start on Monday. Lo and hi are percentile limits from 4,000 cluster draws. Limited_support flags fewer than 20 clusters or a maximum cluster share above 0.2. Inverse_concentration is the reciprocal of the sum of the squared shares.
cluster_influence.csv gives the cluster-specific means and contrasts after omitting that cluster at L=90. The largest-cluster deletion columns in cluster.csv remove clusters in descending order of size.

Section S17
censor_scores.csv reports unscaled Brier scores and calibration gaps on the probability scale. Device_weighted_no_ipcw columns bound or specify the unknown labels without IPCW. The score columns use the named censoring model. Offset89 rows here use mature dates only.
ipcw_support.csv gives stratum sizes, censoring survival and maximum inverse weights. The family_drop label uses twice the family index plus the indicator for a previously observed drop. Family_drop_health uses three times that value plus a diagnostic code for all zeros (0), at least one positive value (1) or incomplete observations without positives (2). Drop_30day_block counts blocks from 1 October 2025. Weak flags fewer than 20 observations beyond the horizon or censoring survival below 0.05.
extreme_followup.csv distinguishes all offset-89 forecasts in Q3 from pairs with both dates in Q3. Only mature dates allowed more than 30 days before 30 September. Extreme forecasts had risks of at least 0.9.

Section S18
coverage.csv reports counts and proportions for first failures. The primary grid is Q3_spread00, lead is 7 and budget_bp is 100. The suffixes eligible, scheduled and quarter refer to different denominators. Clean uses recorded counter histories, h24 assumes 24 hours per day. Reporting a warning does not imply that a failure was prevented.
