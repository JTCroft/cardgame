# Deploying the web UI to AWS

This deploys `cardgame-web` to a single EC2 instance you start when you want
to play and stop when you don't. See the architecture notes at the bottom
for *why* it's shaped this way. Terraform config lives in
[`deploy/terraform/`](terraform/).

## Prerequisites

- Terraform >= 1.5 (`terraform version`)
- AWS CLI v2, configured with **some** credentials that can create IAM
  roles/policies/users and EC2 resources (your account root, an existing
  admin IAM user, or IAM Identity Center admin permission set). This is a
  one-time bootstrapping identity — after the first `apply` you'll switch
  to the narrower `cardgame-operator` user this creates for everything else.
- A Route 53 hosted zone already covering your domain (you said this is
  procured — grab its zone ID: `aws route53 list-hosted-zones-by-name`).
- This repo's code is pushed to a public (or otherwise fetchable) git
  remote — the instance clones it at boot. Defaults to
  `https://github.com/JTCroft/cardgame.git`, override via `github_repo_url`
  / `git_ref` if you deploy from a fork or branch.

## First-time setup

```bash
cd deploy/terraform
cp terraform.tfvars.example terraform.tfvars
# edit terraform.tfvars: hosted_zone_id, subdomain, aws_region

terraform init
terraform validate
terraform plan    # review what it'll create
terraform apply
```

This creates:
- An EC2 instance role + instance profile (Route 53 update permission,
  SSM Session Manager access)
- A security group (80/443 open, no SSH port — see below)
- The EC2 instance itself, with a boot script that installs Caddy, `uv`,
  clones the repo, and starts `cardgame-web` behind Caddy as systemd services
- A Route 53 A record for `subdomain`, pointed at the instance
- An IAM user (`cardgame-operator` by default) with two policies attached:
  `cardgame-provisioning` (broad-ish, for future `terraform apply` runs) and
  `cardgame-operator` (narrow: start/stop this one tagged instance + SSM
  shell access)

Terraform deliberately does **not** create an access key for that IAM user
— an access key sitting in Terraform state is a plaintext secret on disk.
Create one yourself, once:

```bash
aws iam create-access-key --user-name cardgame-operator
```

Save the output somewhere safe (a password manager, not a repo). Then set
up a local profile so day-to-day commands don't touch your admin
credentials:

```bash
aws configure --profile cardgame
# paste the access key/secret from above
```

From here on, use `--profile cardgame` (or `export AWS_PROFILE=cardgame`)
for start/stop/SSM commands. Keep using your admin credentials only for
`terraform apply` when you change the infra itself.

Wait ~1-2 minutes after `apply` finishes for the boot script to install
everything, issue a TLS cert, and come up. Then check `terraform output
url` in a browser.

## Day-to-day: starting and stopping

```bash
INSTANCE_ID=$(cd deploy/terraform && terraform output -raw instance_id)

# start a session
aws ec2 start-instances --instance-ids "$INSTANCE_ID" --profile cardgame
# wait ~30-60s for boot + the DNS record to update (60s TTL), then:
#   https://<your subdomain> is live

# done playing
aws ec2 stop-instances --instance-ids "$INSTANCE_ID" --profile cardgame
```

Worth aliasing both. Game state is in-memory only (see `app.py`'s module
docstring) — stopping mid-game just ends it, there's nothing to lose by
design.

## From anywhere: the Site workflow

[`.github/workflows/site.yml`](../.github/workflows/site.yml) starts, stops,
updates or reports on the instance. Run it from GitHub (web or mobile app):
**Actions -> Site -> Run workflow**, pick an action. It signs in to AWS via
GitHub OIDC as the `cardgame-github-actions` role (same permissions as the
operator user), so no AWS keys are stored in GitHub. Only runs from `main`
of this repo can assume the role.

One-time setup, after `terraform apply` has created the role:
- The workflow file must be on `main` (GitHub only lists manually-triggered
  workflows from the default branch).
- In the repo's **Settings -> Secrets and variables -> Actions -> Variables**,
  add `AWS_ROLE_ARN` = `terraform output -raw github_actions_role_arn`.
- Optionally add `DEPLOY_BRANCH` (defaults to `main`) - the branch `update` deploys.

## Idle auto-stop

The instance stops itself once nobody has been connected (game or review
page) for `idle_stop_minutes` (default 120; 0 disables). A systemd timer
checks `/status` every 5 minutes; an unreachable app also counts as idle.
Logs: `journalctl -t cardgame-idle-stop`.

## Shell access (no SSH keys / port 22 needed)

```bash
aws ssm start-session --target "$INSTANCE_ID" --profile cardgame
```

Useful for checking logs:

```bash
sudo systemctl status cardgame-web caddy cardgame-dns-update
sudo journalctl -u cardgame-web -f
```

## Deploying app code changes

The boot script only clones the repo on the instance's *first* boot. To
pick up new commits on an existing instance, first push them to whichever
branch `git_ref` is currently set to in `terraform.tfvars` (check there if
unsure - it won't always be `main`), then either:

**One-liner from your desktop** (`cardgame-update` in `~/.zshrc`, added
alongside `cardgame-start`/`cardgame-stop`) - runs the same steps below via
SSM Run Command, no interactive session:

```bash
cardgame-update
```

It has the branch name (`main` right now) hardcoded in the function body
- if you ever change `git_ref` in `terraform.tfvars`, update the matching
`git reset --hard origin/<branch>` line in `~/.zshrc` too, they don't stay
in sync automatically.

`cardgame-update` also **forces a fresh build of the native solver and
verifies it loaded** before restarting (see the native rebuild gotcha
below). It runs under `set -e`, so if the native build fails the command
aborts and reports the error rather than printing a false "Updated".

`cardgame-start` and `cardgame-stop` just start/stop the instance and need
no such handling.

**Or manually**, if you want to see output live or debug a failure:

```bash
aws ssm start-session --target "$(cardgame-id)" --profile cardgame
# once connected (replace <branch> with your actual git_ref):
cd /opt/cardgame
sudo git fetch origin && sudo git reset --hard "origin/<branch>"
sudo /usr/local/bin/uv sync --extra web --extra native \
  --refresh-package cardgame-native --reinstall-package cardgame-native
sudo /usr/local/bin/uv run python -c 'from cardgame.solver_native import NATIVE_AVAILABLE; assert NATIVE_AVAILABLE'
sudo systemctl restart cardgame-web
```

The `native` extra builds the Rust solver core (`native/`) on the
instance; the boot script installs its toolchain (`rust`, `cargo`,
`gcc`) and a 2G swap file so the build fits in a t4g.micro's memory.
**Instances booted before that was added need those installed once**
(user-data only runs at first boot) - via SSM before the next update:

```bash
aws ssm send-command --instance-ids "$(cardgame-id)" \
  --document-name "AWS-RunShellScript" \
  --parameters '{"commands":["dnf install -y rust cargo gcc","[ -f /swapfile ] || (fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile && echo /swapfile none swap sw 0 0 >> /etc/fstab)"]}' \
  --profile cardgame
```

If the extra isn't installed the app still works - the solver's callers
fall back to pure Python (the bot's exact-endgame gate scales its cost
thresholds accordingly).

**Review solves.** The game reviews are solved in the background, during and
after play. At most three solves run at once across the server, each keeping a
core busy and taking about 150MB, which is sized for a t4g.micro. Set
`CARDGAME_REVIEW_SOLVES` in `/etc/cardgame.env` and restart to change it; more memory
allows more solves at once but barely speeds any one up.

**Native rebuild gotcha (why the `--refresh`/`--reinstall` flags).** `uv
sync` treats the `native/` package like any resolved dependency: once a
build is installed it won't rebuild it against changed source - even across
a version bump - so a plain `uv sync` can silently keep a stale (or
missing-symbol) build, dropping the app to the pure-Python solver with no
error. Bumping `native`'s version used to be the workaround, but it isn't
reliable. The commands above instead pass
`--refresh-package cardgame-native --reinstall-package cardgame-native`,
which forces a fresh build and reinstall on every deploy regardless of
version, and then assert `NATIVE_AVAILABLE` so a bad build fails the deploy
loudly rather than restarting on the fallback.

Confirm which solver is live at any time via the status endpoint:

```bash
curl -s https://<your subdomain>/status
# "native": {"solver": true, "analysis": true}  -> Rust core in use
# both false                                     -> pure-Python fallback
```

`solver` backs the computer opponent (`cardgame.choose_move`); `analysis`
backs the post-game move analysis.

If you'd rather always get a fully clean instance (e.g. after bigger infra
changes), `terraform taint aws_instance.web && terraform apply` replaces it
outright and reruns the boot script from scratch.

## Cost

With occasional use (a few hours a month):

| Item | Cost |
|---|---|
| EC2 t4g.micro, only while running | ~$0.008/hr → pennies/month |
| EBS gp3 8GB root volume (billed even while stopped - the standard AL2023 arm64 snapshot size) | ~$0.75/month |
| Public IPv4 (only while running) | ~$0.005/hr → pennies/month |
| Route 53 hosted zone | $0.50/month |
| **Total** | **~$1.30/month** |

Leaving it running by accident costs at most ~$6-7/month (24/7 t4g.micro)
— not runaway, and the idle auto-stop above normally prevents it.

## Tearing down

```bash
cd deploy/terraform
terraform destroy
```

Removes the instance, security group, IAM role/user/policies, and the
Route 53 record. Nothing else in your AWS account is touched.

## Architecture notes

- **Why one instance, not autoscaled/serverless**: `rooms.py` keeps all
  game state in memory, per-process, with no shared store (Redis etc.) —
  see the module docstrings. That rules out anything that could run more
  than one instance at a time, which conveniently is also the cheapest
  option here.
- **Why no Elastic IP**: since Feb 2024 AWS charges $0.005/hr for *every*
  public IPv4, attached or not — a static IP no longer saves money, it just
  costs the same all the time. Instead, EC2 assigns a fresh public IP only
  while running (free the rest of the time), and `cardgame-dns-update.service`
  re-points the Route 53 record at it on every boot.
- **Why not Lightsail**: stopping a Lightsail instance does not stop
  billing — you pay the full monthly plan rate whether it's on or off,
  which defeats "spin up/down on demand."
  [Amazon Lightsail Pricing: 2026 Guide to True Total Cost](https://cloudburn.io/blog/amazon-lightsail-pricing)
- **Why no ALB/Fargate**: an ALB is a fixed ~$16-20/month regardless of
  usage, dwarfing everything else for a low-traffic hobby app that doesn't
  need horizontal scaling anyway.
- **Why no SSH**: the instance role has `AmazonSSMManagedInstanceCore`
  attached, so `aws ssm start-session` gives a shell with no open port 22,
  no key pair to lose, and access controlled entirely through IAM.
