# ECE459 experiment inventory

**Evidence through December 5, 2026, Eastern time.** Companion to [the experiment history](EXPERIMENT_HISTORY.md).

Campaign counts are counts of records or stage tasks within the named source. They include pilots, retries, evaluations, and derived campaigns. The same experiment can appear in several sources. A complete stage is separate from performance qualification or a complete end-to-end campaign.

## Local run directories

These are the timestamped runs at the top level of [runs](runs). The best-success column is the trainer’s saved metric under that run’s task definition. For example, 1D interception success means contact. Compare values within compatible tasks and suites. If a run lacks a top-level summary, other files may still be recoverable.

| Run directory | Recorded environment steps | Best success | Recorded stop |
| --- | ---: | ---: | --- |
| [20261112T183106250441Z_interception_1d_seed0_b6002e2171d84c5fb86348c83987c809](runs/20261112T183106250441Z_interception_1d_seed0_b6002e2171d84c5fb86348c83987c809) | — | — | Summary absent |
| [20261112T183505558861Z_interception_1d_stable_test](runs/20261112T183505558861Z_interception_1d_stable_test) | — | — | Summary absent |
| [20261112T194705983105Z_interception_1d_seed0_banks_test](runs/20261112T194705983105Z_interception_1d_seed0_banks_test) | — | — | Summary absent |
| [20261112T200304141957Z_interception_1d_seed0_banks](runs/20261112T200304141957Z_interception_1d_seed0_banks/summary.json) | 200,000 | 100.00% | total_steps_reached |
| [20261112T202028544858Z_interception_1d_seed0_recovery](runs/20261112T202028544858Z_interception_1d_seed0_recovery/summary.json) | 200,000 | 97.50% | total_steps_reached |
| [20261112T210857129819Z_interception_2d_seed0_banks](runs/20261112T210857129819Z_interception_2d_seed0_banks/summary.json) | 200,000 | 100.00% | total_steps_reached |
| [20261112T212408073353Z_interception_2d_seed0_recovery_start](runs/20261112T212408073353Z_interception_2d_seed0_recovery_start/summary.json) | 200,000 | 39.59% | total_steps_reached |
| [20261112T222529703411Z_return_2d_without_intercept](runs/20261112T222529703411Z_return_2d_without_intercept/summary.json) | 1,000,000 | 23.00% | total_steps_reached |
| [20261113T025556185471Z_interception_2d_recovery](runs/20261113T025556185471Z_interception_2d_recovery/summary.json) | 1,000,000 | 99.92% | total_steps_reached |
| [20261113T151417863306Z_return_2d_seed0_with_intercept](runs/20261113T151417863306Z_return_2d_seed0_with_intercept/summary.json) | 1,000,000 | 84.00% | total_steps_reached |
| [20261113T163503383152Z_interception_1d_seed0_banks_new_mallet](runs/20261113T163503383152Z_interception_1d_seed0_banks_new_mallet/summary.json) | 200,000 | 100.00% | total_steps_reached |
| [20261113T163853720231Z_interception_2d_seed0_new_mallet_no_traj](runs/20261113T163853720231Z_interception_2d_seed0_new_mallet_no_traj/summary.json) | 200,000 | 100.00% | total_steps_reached |
| [20261113T171803967675Z_interception_2d_seed0_6ee21eb111374ddeb8b503a1f5a29c65](runs/20261113T171803967675Z_interception_2d_seed0_6ee21eb111374ddeb8b503a1f5a29c65/summary.json) | 200,000 | 24.00% | total_steps_reached |
| [20261113T174501968552Z_interception_2d_seed0_ac18279fa87d41ad9b0b72db3adbc772](runs/20261113T174501968552Z_interception_2d_seed0_ac18279fa87d41ad9b0b72db3adbc772/summary.json) | 1,000,000 | 43.00% | total_steps_reached |
| [20261113T190405323517Z_interception_2d_seed0_c8396e92cf7d4dbf857ce303dcafae93](runs/20261113T190405323517Z_interception_2d_seed0_c8396e92cf7d4dbf857ce303dcafae93/summary.json) | 200,000 | 53.00% | total_steps_reached |
| [20261113T195159104246Z_interception_2d_seed0_ce90b5045e7d476398e7413eba26e17c](runs/20261113T195159104246Z_interception_2d_seed0_ce90b5045e7d476398e7413eba26e17c/summary.json) | 675,840 | 100.00% | target_success_rate_reached |
| [20261113T230345094083Z_interception_1d_seed0_7b99c356708a4e229fd14bbe53d16c28](runs/20261113T230345094083Z_interception_1d_seed0_7b99c356708a4e229fd14bbe53d16c28/summary.json) | 200,000 | 100.00% | total_steps_reached |
| [20261113T230418863009Z_interception_2d_seed0_eddf06b52cfe4fb393c35a685504b5c1](runs/20261113T230418863009Z_interception_2d_seed0_eddf06b52cfe4fb393c35a685504b5c1/summary.json) | 409,600 | 100.00% | target_success_rate_reached |
| [20261113T231507874852Z_interception_1d_seed0_dd2d548564924b2a93efd84d51ecff54](runs/20261113T231507874852Z_interception_1d_seed0_dd2d548564924b2a93efd84d51ecff54/summary.json) | 200,000 | 39.00% | total_steps_reached |
| [20261114T001448052896Z_interception_1d_seed0_afd13e729e9a4648b73e2e6e46e8ba61](runs/20261114T001448052896Z_interception_1d_seed0_afd13e729e9a4648b73e2e6e46e8ba61/summary.json) | 200,000 | 50.00% | total_steps_reached |
| [20261114T003720893840Z_interception_1d_seed0_c18c118a225945b5869f11bc79feef40](runs/20261114T003720893840Z_interception_1d_seed0_c18c118a225945b5869f11bc79feef40/summary.json) | 200,000 | 52.00% | total_steps_reached |
| [20261114T010014129166Z_return_2d_seed0_a934485a353b412987bec934ab3bf9b2](runs/20261114T010014129166Z_return_2d_seed0_a934485a353b412987bec934ab3bf9b2/summary.json) | 1,000,000 | 32.00% | total_steps_reached |
| [20261114T222430131922Z_match_2d_seed0_aae64ea6ebd74691bc09d44f7a5a8938](runs/20261114T222430131922Z_match_2d_seed0_aae64ea6ebd74691bc09d44f7a5a8938) | — | — | Summary absent |
| [20261114T224111252459Z_return_2d_seed0_af2cb2b903994056a151ea8538f9723b](runs/20261114T224111252459Z_return_2d_seed0_af2cb2b903994056a151ea8538f9723b/summary.json) | 1,000,000 | 75.00% | total_steps_reached |
| [20261116T035344042548Z_interception_2d_seed0_a5892695b797475eb20fe22e7c545afd](runs/20261116T035344042548Z_interception_2d_seed0_a5892695b797475eb20fe22e7c545afd) | — | — | Summary absent |
| [20261116T041123765626Z_interception_2d_seed0_9ce815cb37fd4ae09dd86e782c7d5dd1](runs/20261116T041123765626Z_interception_2d_seed0_9ce815cb37fd4ae09dd86e782c7d5dd1/summary.json) | 1,000,000 | 85.00% | total_steps_reached |

## Other local experiment folders

These include downloads, smoke tests, diagnostics, and campaign configurations as well as training runs.

- [action_space_comparison_submission](runs/action_space_comparison_submission)
- [action_space_resweep_submission](runs/action_space_resweep_submission)
- [configs_opponent_position_penalty05](runs/configs_opponent_position_penalty05)
- [defensive_line_20261121](runs/defensive_line_20261121)
- [demo_20261119](runs/demo_20261119)
- [diagnostic_smoke_20261117](runs/diagnostic_smoke_20261117)
- [downloaded](runs/downloaded)
- [downloaded_interception](runs/downloaded_interception)
- [downloaded_models](runs/downloaded_models)
- [downloaded_sweeps](runs/downloaded_sweeps)
- [feasible_comparison_20261117_cluster_01](runs/feasible_comparison_20261117_cluster_01)
- [feasible_comparison_20261117_local_01](runs/feasible_comparison_20261117_local_01)
- [feasible_comparison_20261117_local_02](runs/feasible_comparison_20261117_local_02)
- [feasible_comparison_20261117_smoke_02](runs/feasible_comparison_20261117_smoke_02)
- [feasible_comparison_20261117_smoke_03](runs/feasible_comparison_20261117_smoke_03)
- [feasible_learning_local](runs/feasible_learning_local)
- [feasible_recovery_20261117_01](runs/feasible_recovery_20261117_01)
- [goal-aim-401-c099589](runs/goal-aim-401-c099589)
- [goal-speed-100mm-466a267](runs/goal-speed-100mm-466a267)
- [hardware_config](runs/hardware_config)
- [human_scripted_20261205](runs/human_scripted_20261205)
- [intercept2d_to_return2d](runs/intercept2d_to_return2d)
- [late_practice_20261121](runs/late_practice_20261121)
- [learning_diagnosis_20261117](runs/learning_diagnosis_20261117)
- [learning_followup_cluster_20261117](runs/learning_followup_cluster_20261117)
- [low-contact-100mm-99fe945](runs/low-contact-100mm-99fe945)
- [match_overnight_20261118](runs/match_overnight_20261118)
- [match_overnight_penalty05_20261118](runs/match_overnight_penalty05_20261118)
- [match_scratch_20261118](runs/match_scratch_20261118)
- [moving_defender_20261121](runs/moving_defender_20261121)
- [offset_serve_20261121](runs/offset_serve_20261121)
- [overnight_20261117](runs/overnight_20261117)
- [penalty_sweep_canonical_local_01](runs/penalty_sweep_canonical_local_01)
- [penalty_sweep_inputs](runs/penalty_sweep_inputs)
- [penalty_sweep_submission](runs/penalty_sweep_submission)
- [rejection_experiment_smoke_20261117](runs/rejection_experiment_smoke_20261117)
- [rejection_experiment_smoke_20261117_final](runs/rejection_experiment_smoke_20261117_final)
- [rejection_experiment_smoke_20261117_v2](runs/rejection_experiment_smoke_20261117_v2)
- [return_refire_27_near_miss_diagnostic_20261129](runs/return_refire_27_near_miss_diagnostic_20261129)
- [return_refire_shared_benchmark_20261130](runs/return_refire_shared_benchmark_20261130)
- [return_reward_implementation](runs/return_reward_implementation)
- [return_shot_diagnostic_corrected_physics_20261124](runs/return_shot_diagnostic_corrected_physics_20261124)
- [scoring_d4w128_delivery](runs/scoring_d4w128_delivery)
- [scripted_commissioning_20261121](runs/scripted_commissioning_20261121)
- [scripted_curriculum_20261204](runs/scripted_curriculum_20261204)
- [serve_retention_20261121](runs/serve_retention_20261121)
- [serve_timing_20261121](runs/serve_timing_20261121)
- [shot_speed_20261121](runs/shot_speed_20261121)
- [timed_reward_study](runs/timed_reward_study)
- [transfer_interception_to_return](runs/transfer_interception_to_return)
- [transfer_interception_to_return_test](runs/transfer_interception_to_return_test)
- [xy_incoming_no_approach_20261122](runs/xy_incoming_no_approach_20261122)
- [xy_incoming_parking_20261122](runs/xy_incoming_parking_20261122)
- [xy_incoming_reward_20261121](runs/xy_incoming_reward_20261121)
- [xy_velocity_time_baseline_config](runs/xy_velocity_time_baseline_config)
- [xy_velocity_time_d4_w128_corrected_20261117](runs/xy_velocity_time_d4_w128_corrected_20261117)
- [xy_velocity_time_local_smoke](runs/xy_velocity_time_local_smoke)
- [xy_velocity_time_v1_config](runs/xy_velocity_time_v1_config)
- [xy_velocity_v1_config](runs/xy_velocity_v1_config)
- [xy_velocity_v1_local_parallel](runs/xy_velocity_v1_local_parallel)
- [xy_velocity_v1_local_parallel_v2](runs/xy_velocity_v1_local_parallel_v2)
- [xy_velocity_v1_local_prepare](runs/xy_velocity_v1_local_prepare)
- [xy_velocity_v1_local_serial](runs/xy_velocity_v1_local_serial)
- [xy_velocity_v2_config](runs/xy_velocity_v2_config)
- [xy_velocity_v2_d4_w64_config](runs/xy_velocity_v2_d4_w64_config)
- [xy_velocity_v2_local_validation](runs/xy_velocity_v2_local_validation)
- [xy_velocity_v2_smoke](runs/xy_velocity_v2_smoke)

## Archived campaign dashboard

The [saved dashboard snapshot](../.campaign-dashboard/snapshot.json) was collected December 1 at 7:02 p.m. Eastern. The inventory keeps entries with run or stage evidence and omits empty structural entries. Identical names may occur in different checkouts. Run counts are the snapshot’s indexed training records, and the stage counts show recorded completed tasks over defined tasks. “Historical,” “prepared,” “blocked,” and “active” are dashboard status labels at capture time.

| Dashboard campaign | Snapshot status | Indexed runs | Recorded stage tasks |
| --- | --- | ---: | --- |
| `xy_vs_xy_velocity_01` | prepared | 6 | interception-confirm 6/6 |
| `xy_vs_xy_velocity_resweep_01` | prepared | 288 | interception-search 288/288, interception-evaluation 288/288 |
| `feasible_cluster_smoke` | blocked | 1 | interception 1/12, return 0/12, match 0/12 |
| `feasible_comparison_20261117_cluster_01` | blocked | 12 | interception 6/12, return 0/12, match 0/12 |
| `feasible_comparison_recovery_01` | blocked | 6 | interception 12/12, return 0/12, match 0/12 |
| `hardware_campaign` | historical | 16 | pilot 2/2, interception-search 1/1, interception-confirm 3/3, parents 1/1, return-search 2/2, return-confirm 6/6, pool 1/1, test 1/1 |
| `match_legacy` | historical | 27 | match-pilot 2/2, match-search 4/4, match-confirm 9/9, match-pool 1/1 |
| `match_opponent_position_penalty05_xy` | historical | 151 | match-pilot 1/1, match-search 144/144, match-confirm 6/6, match-pool 1/1, match-test 1/1 |
| `match_opponent_position_penalty05_xy_velocity` | historical | 151 | match-pilot 1/1, match-search 144/144, match-confirm 6/6, match-pool 1/1, match-test 1/1 |
| `match_opponent_position_penalty05_xy_velocity_time` | historical | 151 | match-pilot 1/1, match-search 144/144, match-confirm 6/6, match-pool 1/1, match-test 1/1 |
| `match_overnight_penalty05_xy` | historical | 151 | match-pilot 1/1, match-search 144/144, match-confirm 6/6, match-pool 1/1, match-test 1/1 |
| `match_overnight_penalty05_xy_velocity` | historical | 151 | match-pilot 1/1, match-search 144/144, match-confirm 6/6, match-pool 1/1, match-test 1/1 |
| `match_overnight_penalty05_xy_velocity_time` | historical | 151 | match-pilot 1/1, match-search 144/144, match-confirm 6/6, match-pool 1/1, match-test 1/1 |
| `match_overnight_xy` | historical | 1 | match-pilot 0/1 |
| `match_overnight_xy_velocity` | historical | 1 | match-pilot 0/1 |
| `match_overnight_xy_velocity_time` | historical | 1 | match-pilot 0/1 |
| `match_scratch_xy_run` | historical | 1 | match-pilot 1/1 |
| `match_scratch_xy_velocity_run` | historical | 0 | match-pilot 0/1 |
| `match_scratch_xy_velocity_time_run` | historical | 0 | match-pilot 0/1 |
| `patricks_env` | historical | 77 | pilot 4/4, return-search 54/54, return-confirm 18/18, validation 19/19, test 19/19 |
| `penalty_sweep` | blocked | 12 | baseline-evaluation 1/1, interception-confirm 12/12, validation 1/1 |
| `back_wall_plus_2m` | complete | 10 | extension 10/10 |
| `back_wall_plus_2m_smoke` | complete | 1 | extension 1/1 |
| `opening_goal_plus_2m` | complete | 3 | extension 3/3 |
| `opening_goal_plus_2m_smoke` | complete | 1 | extension 1/1 |
| `opening_goal_plus_4m` | active | 3 | extension 0/3 |
| `xy_interception_plus_2m` | complete | 10 | extension 10/10 |
| `xy_interception_plus_2m_smoke` | complete | 1 | extension 1/1 |
| `return_back_wall_20261122_02` | historical | 167 | return-search 128/128, return-confirm 39/39, validation 39/39, test 6/6 |
| `return_goal_aim_20261123_01` | historical | 24 | return-confirm 24/24, validation 24/24, test 28/28 |
| `return_near_miss_20261123_01` | historical | 36 | return-confirm 36/36, validation 36/36, test 36/36, comparison 1/1 |
| `return_refire_20261124_01` | historical | 84 | return-confirm 84/84, validation 168/168, test 196/196 |
| `return_refire_27_near_miss_training_20261129` | historical | 6 | return-confirm 6/6, validation 28/28, test 28/28 |
| `return_refire_27_opening_goal_20261129` | historical | 6 | return-confirm 6/6, validation 28/28, test 28/28 |
| `return_refire_27_opening_only_20261129` | historical | 6 | return-confirm 6/6, validation 28/28, test 28/28 |
| `return_refire_27_weak_openings_20261126` | historical | 6 | return-confirm 6/6, test 28/28 |
| `return_refire_corrected_physics_20261124_01` | historical | 84 | return-confirm 84/84, validation 168/168, test 196/196 |
| `return_scoring_curriculum_20261123_01` | historical | 54 | return-confirm 54/54, validation 54/54, test 63/63 |
| `A` | historical | 6 | bridge-train 3/3, bridge-evaluation 1/1, experiment-match 3/3, experiment-validation 3/3, experiment-test 3/3 |
| `B` | historical | 6 | bridge-train 3/3, bridge-evaluation 1/1, experiment-match 3/3, experiment-validation 3/3, experiment-test 3/3 |
| `C` | historical | 3 | experiment-match 3/3, experiment-validation 3/3, experiment-test 3/3 |
| `D` | historical | 3 | experiment-match 3/3, experiment-validation 3/3, experiment-test 3/3 |
| `xy_incoming_no_approach` | historical | 151 | match-pilot 1/1, match-search 144/144, match-confirm 6/6, match-pool 6/6, match-test 3/3 |
| `xy_incoming_parking` | historical | 151 | match-pilot 1/1, match-search 144/144, match-confirm 6/6, match-pool 6/6, match-test 3/3 |
| `xy_incoming_reward` | historical | 151 | match-pilot 1/1, match-search 144/144, match-confirm 6/6, match-pool 6/6, match-test 3/3 |
| `xy_velocity_time_baseline_corrected_20261117_campaign` | historical | 7 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1 |
| `xy_velocity_time_d4_w128_corrected_20261117_campaign` | historical | 7 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1 |
| `xy_velocity_time_v1` | blocked | 7 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1 |
| `xy_velocity_time_v1_corrected_20261117_campaign` | historical | 7 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1 |
| `xy_velocity_v1` | blocked | 7 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1 |
| `xy_velocity_v1_corrected_20261117_campaign` | historical | 7 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1 |
| `xy_velocity_v2` | blocked | 7 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1 |
| `xy_velocity_v2_d3_w128_corrected_20261117_campaign` | historical | 29 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1, return-search 3/3, return-confirm 6/6, pool 1/1, test 1/1, match-pilot 2/2, match-search 5/5, match-confirm 6/6, match-pool 1/1 |
| `xy_velocity_v2_d3_w64_corrected_20261117_campaign` | historical | 7 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1 |
| `xy_velocity_v2_d4_w128_corrected_20261117_campaign` | historical | 29 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1, return-search 3/3, return-confirm 6/6, pool 1/1, test 1/1, match-pilot 2/2, match-search 5/5, match-confirm 6/6, match-pool 1/1 |
| `xy_velocity_v2_d4_w64` | blocked | 27 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1, return-search 3/3, return-confirm 6/6, pool 1/1, test 1/1, match-pilot 2/2, match-search 3/3, match-confirm 6/6, match-pool 1/1 |
| `xy_velocity_v2_d4_w64_corrected_20261117_campaign` | historical | 7 | pilot 2/2, interception-search 2/2, interception-confirm 3/3, parents 1/1 |
| `xy_velocity_v2_recovery_20261117_campaign` | historical | 3 | interception-confirm 3/3, parents 1/1 |

## Model extensions

The [saved before/after table](../.campaign-dashboard/ppo_extensions_20261201_before_after.csv) links each original and extended checkpoint and identifies the shared evaluation suite for each pair. Positive and negative directions below describe the saved rows, without a statistical significance claim.

| Group | Matched rows | Evaluation metric | Improved / tied / declined | Mean change |
| --- | ---: | --- | --- | ---: |
| `opening_goal_plus_2m` | 3 | Net goals per 100 episodes | 1 / 0 / 2 | +3.33 |
| `xy_interception_plus_2m` | 10 | Interception success | 5 / 3 / 2 | -0.10 pp |

The three `opening_goal_plus_4m` tasks (3M → 5M total steps) and collection job were marked **COMPLETED** in Duke Slurm accounting when checked December 5. Training array `13988918`, collection job `13988919`. The final development metrics below come from the Duke report at `ppo_extensions_20261201/opening_goal_plus_4m/decision_making/runs/opening_goal_plus_4m/extension/collected.json`, relative to the project cluster root. Each row covers 100 episodes. Goals are across the full episode, including play after refire.

| 5M-step seed | Goals scored | Goals conceded | Command rejection |
| --- | ---: | ---: | ---: |
| `20261311` | 21 | 8 | 0.59% |
| `20261312` | 30 | 7 | 0.57% |
| `20261313` | 29 | 17 | 0.82% |

## Patrick’s environment · held-out comparison

The Duke report at `patricks_env_20261130/decision_making/runs/patricks_env/test/collected.json` evaluates 18 candidates on the same 600-feed suite, with a scripted baseline in the stage. Averaging the report’s 12 transfer-minus-scratch pair records gives +1.32 reward per episode and +42.09 percentage points in feasible-return rate. Averaging its nine enforced-minus-learned pair records gives −0.081 reward per episode and −6.21 percentage points in feasible-return rate. These are descriptive averages across pairs. The report’s winner field is empty.

## Duke cluster check, December 5

Read-only inspection verified the directories below in the project cluster account. These directories can be isolated checkouts, assets, or parent folders that contain multiple campaigns. Directory presence confirms where to look for artifacts.

- `action_space_comparisons`
- `decision_making`
- `defensive_imitation_20261121_v1`
- `feasible_learning_20261117_01`
- `feasible_learning_20261117_recovery_01`
- `goal-aim-401-c099589`
- `goal-speed-100mm-466a267`
- `goal-speed-97edf72`
- `hardware_v1`
- `hardware_v2`
- `human_scripted_20261205_v1`
- `late_practice_20261121_v1`
- `learning_followup_20261117_01`
- `low-contact-100mm-99fe945`
- `match_overnight_20261118`
- `match_scratch_20261118`
- `moving_defender_20261121_v1`
- `offset_serve_20261121_v1`
- `patricks_env_20261130`
- `penalty_sweeps`
- `ppo_extensions_20261201`
- `return_back_wall_20261122_01`
- `return_back_wall_20261122_02`
- `return_goal_aim_20261123_01`
- `return_near_miss_20261123_01`
- `return_refire_20261124_01`
- `return_refire_27_near_miss_20261129`
- `return_refire_27_near_miss_training_20261129`
- `return_refire_27_opening_goal_20261129`
- `return_refire_27_opening_only_20261129`
- `return_refire_27_weak_openings_20261126`
- `return_refire_corrected_physics_20261124_01`
- `return_refire_shared_benchmark_20261130`
- `return_scoring_curriculum_20261123_01`
- `scoring_comparison_v1`
- `scoring_d4w128_corrected_v1`
- `scripted_curriculum_20261204_v1`
- `scripted_curriculum_20261204_v2`
- `serve_retention_20261121_v1`
- `serve_timing_20261121_v1`
- `shot_speed_20261121_v1`
- `timed_reward_20261120_v1`
- `varied_serve_20261121_v1`
- `xy_incoming_no_approach_20261122`
- `xy_incoming_parking_20261122`
- `xy_incoming_reward_20261121`
- `xy_velocity_time_baseline_corrected_20261117`
- `xy_velocity_time_d4_w128_corrected_20261117`
- `xy_velocity_time_v1`
- `xy_velocity_time_v1_corrected_20261117`
- `xy_velocity_v1`
- `xy_velocity_v1_corrected_20261117`
- `xy_velocity_v2`
- `xy_velocity_v2_d3_w128_corrected_20261117`
- `xy_velocity_v2_d3_w64_corrected_20261117`
- `xy_velocity_v2_d4_w128_corrected_20261117`
- `xy_velocity_v2_d4_w64`
- `xy_velocity_v2_d4_w64_corrected_20261117`
- `xy_velocity_v2_recovery_20261117`

Nested comparisons observed: `action_space_comparisons/xy_vs_xy_velocity_01`, `action_space_comparisons/xy_vs_xy_velocity_resweep_01`, and `penalty_sweeps/rejection_penalty_01`. The penalty sweeps also have an inputs directory.

The December 4 scripted curriculum’s final and report jobs were complete. The December 5 human-like opponent study had completed its preparation job and some catalog tasks. The queue showed these remaining jobs at the time of the check.

- `14070174_[4-7]` · `human-catalog` · pending
- `14070176_[0-15]` · `human-feeds` · pending
- `14070175_[0-2]` · `human-pace` · pending
- `14070214` · `human-dispatch` · pending
- `14070177` · `human-freeze` · pending

## Conversation references

The titles below can be used to find the source discussions in Codex. The history uses selected messages for rationale, model lineage, and deployment context.

| Area | Codex chat titles |
| --- | --- |
| Early training and observations | Plan PPO model and Gymnasium setup · Assess local parallel training · Resume intercept 2D recovery training · Align RL observations with model inputs · Deploy trained 1D interception model · Transfer learning from Intercept 2D |
| Cluster pipeline and feasibility | Old Env · Document cluster pipeline workflow · A, B, C, D · Explore deeper 5D output nets · Compare action policies · Interpret campaign run results · Investigate parents qualification failure · Summarize last night's runs |
| Match and serving | Improve Match Generalization · Measure Moving-Defender Transfer · Plan offset-puck approach study · Repeat match sweep with opponent position · Plan new reward experiment |
| Return experiments and recent models | Plan return-environment sweep · Rerun refire with corrected physics · Pzheng env · Extend training for top models |
| Jetson and physical trials | Deterministic Run · Update continuous puck tracking · Improve homing and stall recovery · Plan trajectory comparison script · Simulate human-winning shots |

## Evidence still incomplete

- The 5M-step opening-goal report provides development evaluations. A matched held-out comparison against the 3M-step checkpoints is still unverified.
- Directory listings cover the project cluster account used here. The repo gives partial coverage of teammate-managed runs through tracked outputs and model bundles. Any teammate-only or expired scratch artifacts remain outside this inventory.
- There is no consolidated, matched physical-table win-rate table in the artifacts inspected. The [benchmark videos and instructions](../benchmarks/README.md) document individual runs and trajectory comparisons.
- This inventory uses artifact and stage indexes for breadth, plus selected chat messages and reports for interpretation. It does not claim a line-by-line review of every chat or an independently reproduced result for every trial.
