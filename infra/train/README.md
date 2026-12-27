# Training on AWS

One spot machine that builds the solver from the public repository, trains a network,
uploads checkpoints and the log to a private S3 bucket every 15 minutes, and terminates
itself when done or after `max_hours`.

```bash
# once (same state bucket as ../, a different key)
terraform init -backend-config=../backend.hcl -backend-config="key=train.tfstate"
terraform apply                      # free parts only: bucket, role, firewall group

# start a run; the plan prints max_compute_cost_usd before you confirm
terraform apply -var launch=true -var run_name=2p-a -var max_hours=10

# watch
aws s3 cp s3://$(terraform output -raw bucket)/2p-a/train.log - | tail

# afterwards: fetch the networks, then drop the machine from the state
aws s3 sync s3://$(terraform output -raw bucket)/2p-a/out ./out
terraform apply                      # launch=false again
```

Cost control:

- The most a launch can cost in compute is `max_spot_price x max_hours` (default
  $0.10 x 10 h = $1). The machine powers off at `max_hours` even if training hangs.
- A bigger machine needs a higher spot limit on the account (Service Quotas, "All
  Standard Spot Instance Requests") and a higher `max_spot_price`.
- The trainer uses at most 6 threads (`MAX_THREADS` in `src/nntrain.rs`), so a machine
  with more than 8 vCPUs buys nothing until that limit is raised and measured.
- Files in the bucket are deleted after 30 days.

`git_ref` must be pushed to the repository the machine clones.

## Running a study in place of training

`-var command=...` runs one `palace` command on every processor in place of training
and writes its output to `train.log` in the run's folder:

```
terraform apply -var launch=true -var run_name=study-1 -var max_hours=1 \
  -var 'command=nn-study --games 20000 --rate 0.05 --samples 100 --secs 2400'
```
