# Trained models

Every policy here was trained by the team in the MuJoCo simulator (see [ATTRIBUTION.md](../ATTRIBUTION.md)). Each model comes in two formats:

- **`.pt`:** a PyTorch checkpoint, with the actor, critic, optimizer state and the training config. Used for viewing, evaluation and further training.
- **`.npz`:** the actor only, as NumPy arrays plus metadata (observation contract, action scaling, motion limits). The Jetson runs these with NumPy; it has no deep-learning framework. Made with `python -m decision_making.hardware.export_policy`.

## Layout

| Folder | Contents |
|---|---|
| `good/good_pt/`, `good/good_npz/` | Selected candidates, grouped by training campaign |
| `good_pt/INITIAL_JONAH/` | `xy_i05_seed202`, the Campaign 1 XY interception actor: the transfer starting point in the 8-input environment and the model used for the K3a timing test (`.npz` is in `good_npz/CAMPAIGN_1/`) |
| `good/*/CAMPAIGN_1/` | XY interception and first-contact placement |
| `good/*/CAMPAIGN_2/` | First-contact quality on slower feeds (seeds 401, 402) |
| `good/*/CAMPAIGN_3/`, `CAMPAIGN_3.2/` | Two-mallet full-rally self-play, and its follow-up against frozen opponents |
| `good/*/CAMPAIGN_4/self_play/` | Self-play with hit-speed and aim bonuses ([data/training/campaign4](../data/training/campaign4/README.md)) |
| `good/*/CAMPAIGN_5/` | Self-play and bank-shot drill cycles ([data/training/campaign5](../data/training/campaign5/README.md)) |
| `bad/` | Earlier and legacy exports (1D interception, return, match and velocity-action actors). Not recommended for play; the tests and guides use some of them as examples of older observation contracts. |
| `validation.json` | A 100-shot simulated replay of the bundled 1D interception actor (100/100 contacts) |

## Use

From `src/` (same on macOS and Windows):

```sh
python -m decision_making.visualization.view_policy ../models/good/good_pt/CAMPAIGN_3/xy_selfplay_seed402_task185_step000262144.pt --self_play
```

To put a model on the robot, copy the `.npz` to `~/models` on the Jetson and pick it on the touchscreen ([src/refactor/README.md](../src/refactor/README.md)).

## Not in this folder

The model last selected for play on the table, `rank01_task533_full_rail_speed_cap6_seed523000_ft524000.npz`, lives on the Jetson and in the training campaign outputs, not here. It descends from Campaign 4 task 533 (`good/*/CAMPAIGN_4/self_play/xy_campaign4_selfplay_task533_step000196608`), through a forward-speed reward-cap sweep and a full-rail bank-defense fine-tune.
