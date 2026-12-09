# Decision-making workflows

## Workflow 1 — Edit the environment or reward function

Use this workflow to train and evaluate a change, export the top models for hardware testing, watch them in simulation, and plan the next experiment.

```mermaid
flowchart TD
    Idea["1. Choose an environment or reward change"] --> Existing{"2. Has this Codex chat already created a new environment?"}
    Existing -->|No| Prompt["3. Enter Plan mode, use the prompt template, and invite questions"]
    Prompt --> Answers["4. Answer Codex's questions"]
    Answers --> Approve["5. Approve the plan and ask Codex to implement it"]
    Approve --> Submit["6. Have Codex upload the experiment and submit the cluster jobs"]
    Submit --> Monitor["7. Have Codex monitor the campaign until it finishes"]
    Monitor --> Export["8. Rank the top five, download their checkpoints, and export NPZ files"]
    Export --> Visualize["9. Watch the models in MuJoCo"]
    Existing -->|Yes| Visualize
    Visualize --> Improve["10. Ask Codex for ideas to improve performance"]
    Improve --> Iterate["11. Plan and implement the next experiment"]
    Iterate --> Submit
```

1. **Choose a change.** Write down what you want to change in the environment or reward function and what performance improvement you expect to see.
2. **Check the chat.** If this Codex chat already created a new environment, skip to step 9 to visualize the available models. Otherwise, continue to step 3.
3. **Draft the experiment in Plan mode.** Switch Codex to Plan mode. Fill in the requested changes in the prompt template and specify that the experiment should launch on the Duke cluster. Ask Codex to raise any questions before finalizing the plan. [Reward experiment prompt](rl/REWARD_EXPERIMENT_PROMPT.md)
4. **Answer the questions.** Clarify the behavior you want, how to measure success, and any choices Codex flags about the base environment, reward, or evaluation.
5. **Approve implementation.** Review the plan, switch out of Plan mode, and tell Codex, “Yes, implement this plan.”
6. **Submit the jobs.** Have Codex upload the experiment to the Duke cluster and submit the Slurm jobs. Ask for the campaign name and job IDs so you can identify the run. [Duke cluster quickstart](cluster/README.md#duke-teammate-quickstart)
7. **Wait for completion.** Ask Codex to monitor the campaign until it finishes and report any failures that need attention.
8. **Rank, download, and export the top five.** Tell Codex which metric to rank by and which other columns to report. For example, rank by highest goal difference and show goals scored, goals conceded, goal difference, and `rejection_rate` on the same held-out scenarios. Ask Codex to download the five checkpoints to a named local folder, such as `decision_making/runs/downloaded_models/<campaign>`, and use `export_policy.py` to export each checkpoint to a `.npz` file in `decision_making/hardware/testable_ready/<campaign>/`. Ask for the local paths to the checkpoints and exports. [Model download guide](cluster/MODEL_DOWNLOADS.md) · [Policy exporter](hardware/export_policy.py)
9. **Visualize the models in MuJoCo.** From `src/`, with the virtual environment active ([setup](../../SETUP.md)), use the viewer with a downloaded `.pt` checkpoint. If you skipped directly here, use a checkpoint from the existing campaign. You can list saved local runs first (same on macOS and Windows):

   ```sh
   python -m decision_making.visualization.view_policy --list
   ```

   Replace the example path with the local path to the checkpoint you want to watch. macOS:

   ```sh
   mjpython -m decision_making.visualization.view_policy "decision_making/runs/downloaded_models/YOUR_CAMPAIGN/YOUR_MODEL.pt" --seed-start 10000 --speed 0.5
   ```

   Windows (PowerShell):

   ```powershell
   python -m decision_making.visualization.view_policy "decision_making/runs/downloaded_models/YOUR_CAMPAIGN/YOUR_MODEL.pt" --seed-start 10000 --speed 0.5
   ```

   On Linux, use `python` as on Windows. Run the same command with each checkpoint and keep `--seed-start` and `--episodes` fixed to compare behavior across the same seed range. In the viewer, **P** pauses or resumes, **N** advances to the next seed, **R** replays the current seed, and **Q** quits. [Visualization guide](visualization/README.md)

10. **Ask for improvement ideas.** Ask Codex to review the current environment, reward function, campaign results, and anything you noticed during playback. Have it explain which change it would try next, what it expects to improve, and how you would measure the effect.
11. **Implement the next plan.** Pick a change, have Codex make a new plan, and approve implementation. Repeat steps 6–10 to train, evaluate, export, and visualize the next set of models.


To check on jobs, log in (same on macOS and Windows) and authenticate:

```sh
ssh netid@login.cs.duke.edu
```

Then on the cluster (Linux), run:

```bash
squeue -u "$USER"
```


Whenever you want to download models (done training):

How do the results look? Make a table of the top 5 models showcasing goals, point differential, rejection rate, and any other relevant notes.
Download the latest models to decision_making/runs and convert them to npz with export_policy.py and put the npz files in decision_making/hardware/testable_ready in a new folder. 