# Trained models

Every policy here was trained by the team in the MuJoCo simulator (see [ATTRIBUTION.md](../ATTRIBUTION.md)). Most models come in two formats, side by side:

- **`.pt`:** a PyTorch checkpoint, with the actor, critic, optimizer state and the training config. Used for viewing, evaluation and further training.
- **`.npz`:** the actor only, as NumPy arrays plus metadata (observation contract, action scaling, motion limits). The Jetson runs these with NumPy; it has no deep-learning framework. Made with `python -m decision_making.hardware.export_policy`.

## Best model of each campaign

Each campaign started from the previous campaign's best model.

| Folder | Campaign | Model |
|---|---|---|
| `campaign_0/` | XY vs. XY + velocity action-interface re-sweep (`xy_vs_xy_velocity_resweep_01`). Its result set the action space to an XY target only. | `xy_i05_seed202`: the starting point of every later campaign, and the model used for the K3a timing test |
| `campaign_1/` | First-contact placement | `xy_first_contact_placement_seed103` |
| `campaign_2/` | First-contact quality on slower feeds | `xy_campaign2_ppo00_original_reward_seed402` |
| `campaign_3/` | Two-mallet full-rally self-play (this model is from the 3.2 follow-up against frozen opponents) | `xy_selfplay185_task185_step000262144` |
| `campaign_4/` | Self-play with hit-speed and aim bonuses ([data/training/campaign4](../data/training/campaign4/README.md)) | `xy_campaign4_selfplay_task533_step000196608`, and its fine-tune `rank01_task533_full_rail_speed_cap6_seed523000_ft524000`, the model selected for play |
| `campaign_5/` | Self-play and bank-shot drill cycles ([data/training/campaign5](../data/training/campaign5/README.md)) | `xy_campaign5_banks_task386_cycle01_step000016384` |

## Other runs

`other_runs/` holds every other model:

- `other_runs/campaign_N/` (including `campaign_3.2/`) holds that campaign's other candidates, keeping its `self_play/` and `fixed_episode/` arms. Some training scripts load these as parents or frozen opponents (for example Campaign 3.2 task 133).
- `other_runs/campaign_0/xy_velocity_i25_seed202.npz` is the XY + velocity counterpart from the Campaign 0 comparison.
- `other_runs/misc/` holds earlier and legacy exports (1D interception, return, match actors). They aren't recommended for play; the tests and guides use some of them as examples of older observation contracts.

`validation.json` is a 100-shot simulated replay of the 1D interception actor `other_runs/misc/interception_1d_banks.npz` (100/100 contacts).

## Use

From the repository root:

macOS:

```sh
PYTHONPATH=src .venv/bin/python -m decision_making.visualization.view_policy models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000.pt --self_play
```

Windows (PowerShell):

```powershell
$env:PYTHONPATH = "src"; .venv\Scripts\python.exe -m decision_making.visualization.view_policy models/campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000.pt --self_play
```

To put a model on the robot, copy the `.npz` to `~/models` on the Jetson and pick it on the touchscreen ([src/refactor/README.md](../src/refactor/README.md)).

## The model selected for play

The model last selected for play on the table is `campaign_4/rank01_task533_full_rail_speed_cap6_seed523000_ft524000`. Karstan fine-tuned it from the Campaign 4 best model (`campaign_4/xy_campaign4_selfplay_task533_step000196608`), through a forward-speed reward-cap sweep and a full-rail bank-defense fine-tune ([data/training/campaign4](../data/training/campaign4/README.md#fine-tune-of-the-campaign-4-best-model)). The `.pt` checkpoint is for the simulation tools; the `.npz` export, made from that same checkpoint (matching SHA-256), runs on the Jetson.
