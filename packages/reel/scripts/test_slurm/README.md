# The one-node Slurm the Slurm path was checked on

These are the files behind "Your own Slurm cluster" in `packages/reel/README.md`. They set up a Slurm cluster of
one node on the machine reel runs on, so `launch(cloud="slurm")` can be run for real without a cluster. It has no
GPU: `slurm.conf` declares one GPU of a made-up type (`fake`) backed by `/dev/null`, which lets a job ask for a GPU
and lets reel's check refuse to train when torch cannot see one.

What was done on the VM (Ubuntu 24.04, Slurm 23.11.4), 2026-11-27:

```bash
sudo apt-get install -y slurm-wlm munge openssh-server
sudo cp slurm.conf /etc/slurm/slurm.conf            # edit the node's name, CPUs and memory to the machine's
echo 'NodeName=dev-host Name=gpu Type=fake File=/dev/null' | sudo tee /etc/slurm/gres.conf
sudo mkdir -p /var/spool/slurmctld /var/spool/slurmd /var/log/slurm
sudo chown slurm:slurm /var/spool/slurmctld /var/log/slurm
sudo systemctl restart slurmctld slurmd
```

SkyPilot reaches a Slurm cluster by SSH to its login node. The VM's own SSH service is masked, so a second `sshd`
runs as the ordinary user, on the loopback address only (`127.0.0.1:2222`), as a systemd user service
(`reel-slurm-sshd`); `~/.slurm/config` names it:

```
Host reeltest
    HostName 127.0.0.1
    Port 2222
    User <your-user>
    IdentityFile ~/.ssh/slurm_local
```

`sky check slurm` then lists `reeltest`, and `sky gpus list --infra slurm` shows `FAKE 1 of 1 free`.

- `launch.py GPU REQUEST_ID STEPS [MAX_HOURS]`: one launch through the MCP server (`fake:1` or `none`).
- `terminate.py [CLUSTER]`: a launch, then `terminate` while it trains; with a name, first `terminate` of that
  earlier launch.

Both train SmolLM2-135M with circuitreel's `lora` template. `REEL_SLURM_SCRIPT` is the path of a copy of the
template in a folder that also holds `train.jsonl` and `probes.jsonl` (lines of `{"prompt", "answer"}`), since the
script's folder is what gets uploaded. With `REEL_TRACKER=mlflow` and `MLFLOW_TRACKING_URI` set, the launch also
ends by sending the run to that MLflow server.

To remove it: `sudo systemctl disable --now slurmctld slurmd`, `systemctl --user disable --now reel-slurm-sshd`,
`sudo apt-get remove slurm-wlm`, and delete `~/.slurm/config`, `~/.reel` and the `source ~/.sky_ssh_rc` line SkyPilot
added to `~/.bashrc`.
