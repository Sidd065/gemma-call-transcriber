# vast.ai CLI — field notes

Written after running a GPU inference service on vast.ai for a few weeks. The CLI itself is
straightforward; what costs you time and money is unit mismatches, `update` verbs that replace
rather than patch, and assuming instance storage is durable. Everything below was verified on a
live account, not read from docs.

## 1. Instance storage is not durable — design for that first

| command | what it does to the container filesystem |
|---|---|
| `vastai reboot instance <id>` | stop/start, disk **kept** |
| `vastai recycle instance <id>` | container rebuilt from the image, disk **wiped** |
| host reboot (not your doing) | can hand back an **empty container** |

That last row is the one that hurt: a host rebooted and the instance came back running, same
contract, with everything gone — our code, 9.6 GB of model weights, every `pip install` we'd done.
Only files baked into the image survived.

Consequences to design around:

- **`onstart` runs on every container start, not just the first.** Put recovery there: if the code
  is on disk, start it; if the disk is empty, re-fetch and start it. If your onstart only sets
  things up once, a restart leaves you with a running, billing instance that serves nothing.
- **Never let onstart depend on something that can expire.** Ours required a GitHub token before it
  checked whether the code was already on disk, so a rotated token would have turned every ordinary
  restart into an outage. A *fresh* box still needed the token, and nothing warns you when it expires:
  ours had, and we found out when the next box we rented could not clone its own code. The repo is
  public now, so there is no token left to expire.
- **The public IP and mapped ports can change across restarts.** A box without a static IP moved from
  one address and port to another on one reboot. A `static_ip` box kept both its IP
  and its port through `vastai reboot instance` (2026-12-23), but vast does not promise the *port*
  survives the container being recreated. Have a second route that does not depend on either (we use
  a Cloudflare tunnel), and re-read the address after any restart:

```bash
vastai show instance <id> --raw | python3 -c "import sys,json;i=json.load(sys.stdin);print(i['public_ipaddr'], i['ports']['8000/tcp'][0]['HostPort'])"
```

- Create the directory you log into before redirecting into it. Many images have no `/workspace`,
  so `exec >>/workspace/onstart.log` on line 1 silently loses the whole first-boot log (bash
  reports the failed redirect and keeps going).

## 2. Searching offers: the units are inconsistent

```bash
vastai search offers 'gpu_name=RTX_3090 num_gpus=2 gpu_ram>=22 rentable=true verified=true \
  reliability>0.97 duration>60 inet_down>300 compute_cap>=800' -o dph+ --raw
```

| field | in the **query** | in the **returned JSON** |
|---|---|---|
| `gpu_ram` | GB (`gpu_ram>=22`) | **MB** (`24576`) |
| `duration` | **days** (`duration>60`) | **seconds** (`6045831`) |
| `compute_cap` | capability × 100 (`>=800` = sm80+) | same |

`duration>5184000` (60 days in seconds) silently returns **zero** offers rather than erroring.

Filters worth using every time:

- **`duration` / `end_date`** is how long the host says the machine stays available. We once rented
  a box with **9 days** left on it. Filter on it or you will be redeploying next week.
- **`compute_cap`** if your kernels need a minimum architecture. Modded 22 GB RTX 2080 Tis (sm75)
  show up under `gpu_ram>=22` and look like the cheapest offer on the board; anything needing
  sm80+ (Marlin, bf16, FlashAttention 2) won't run on them.
- **`cuda_max_good`** at least your image's CUDA version. A 2x 3090 Ti with 600 days left was the best
  offer on the board and could not have started a cu129 image: its driver stopped at CUDA 12.0.
- **`static_ip=true`** if anything outside will call the box.

Offers go stale in minutes — it's a live auction. Re-search immediately before renting.

### Vet the host before you send it anything real

A listing is what the host *claims*. A 4x 3090 advertised as Belgium, static IP, verified, turned out to
leave the internet from an address in Tokyo that belonged to somebody else, through a proxy that answered
every outbound connection in under a millisecond, and its public port took anywhere from 0.5 to 6 seconds
to answer. Everything on it, secrets included, went through that proxy. Two minutes of checks on the box,
before it gets data or long-lived secrets:

```bash
curl -s https://api.ipify.org; echo "$PUBLIC_IPADDR"      # must be the same address
curl -s https://ipinfo.io/json                            # in the advertised country, at a plausible ISP
for r in us-east-1 eu-central-1 ap-south-1; do            # must differ by region; all ~1 ms = a proxy
  curl -s -o /dev/null -w "$r %{time_connect}\n" https://ec2.$r.amazonaws.com/ping; done
```

Then time a few POSTs to the mapped port from the machine that will really call it. If anything is off,
destroy the box and rotate every secret it was given.

`static_ip` is also only a claim. An address in a block registered to the host's own company, with reverse
DNS naming the server, is far better evidence than one on a consumer line: `curl https://ipinfo.io/<ip>`.

## 3. Rank on all-in cost, not $/hr

Three separate charges, and comparing the wrong pair is easy:

- **An offer's `dph_total` is the GPU rate only. A running instance's `dph_total` is GPU + disk.**
  Compare those two directly and every offer looks ~$0.02/hr cheaper than it will bill.
- **Disk**: `storage_cost` is $/GB/month over a **720-hour** month (verified against two live
  instances):  `disk $/hr = storage_cost * disk_gb / 720`
- **Bandwidth**: `inet_down_cost` / `inet_up_cost` in $/GB, and hosts price it **~20× apart**. If
  you move real data this can rival the GPU cost. One box in our shortlist was 3% more per hour and
  **2.2× the total bill**.

```
all_in_per_day = (dph_total + storage_cost*disk_gb/720)*24 + gb_per_day*inet_down_cost
```

## 4. `update` replaces; it does not patch

- **`vastai update template`** wipes every field you don't re-pass. Updating only `--disk_space`
  left us with a template with no name, image, env or onstart. Always re-pass everything.
- **`vastai update instance`** additionally requires `--image`, and its `--env` is **JSON** in the
  shape of the instance's `extra_env` (`{"-p 8000:8000":"1","HF_HOME":"/workspace/hf"}`) — whereas
  `create instance --env` takes a **docker options string** (`-p 8000:8000 -e HF_HOME=...`).
  Different format, same flag name, two different commands.
- A template's `hash_id` changes on every edit; its numeric `id` is stable. Track the id.
- The console shows a template's **`readme_hash`** right next to it. It looks exactly like a
  template hash and no CLI command will find a template by it.
- `vastai show templates` doesn't exist. Use `vastai search templates "hash_id == <hash>"`, or list
  your own with `GET /api/v0/users/current/templates/`.
- `vastai delete template --template-id <n>` — the positional form is rejected.
- Creating from a template: `vastai create instance <offer> --template_hash <h> --disk 40 --label x`.
  Pass `--disk` explicitly rather than trusting the template's recommendation.

## 5. Secrets

- **Account env vars** (`vastai show env-vars`) are injected into every container at start. This is
  the right place for a token: rotate it in one spot and every future box picks it up. Values stay
  masked even with `-s`, so you can't read them back out.
  The other side of that: *every* machine anyone rents on the account gets them all, whoever hosts it.
  Keep them few and narrow, and expect to rotate them after a bad host.
- **Never put a secret in a template's env.** A template's env is stored on vast and readable from
  every instance created from it.
- **Secrets for one box go in `vastai create instance --env "... -e API_KEY=..."`.** They reach only that
  instance, and vast re-applies them on every container start, host wipes included. They are visible to
  the container's PID 1 but *not* to an ssh session (`tr '\0' '\n' </proc/1/environ` shows them), so a
  script you run by hand over ssh behaves differently from the same script run by onstart.
- If you must hand a credential to git, use a credential helper so the value is never in `argv`:
  `git -c credential.helper='!f(){ echo username=x-access-token; echo password=$GH_TOKEN; };f' clone ...`
  (single-quoted — the helper shell expands it at call time). Verified: no process's `argv` contains
  the token.

## 6. Odds and ends

- `vastai destroy instance <id> -y` skips the confirmation prompt. It's irreversible, and it deletes
  the disk. Guard scripted destroys by label or id — and note that a label-prefix guard with an
  **empty** prefix matches every instance on the account.
- `--raw` is not reliably JSON on every subcommand; some still print human text. Parse defensively.
- SSH: `ssh_host` / `ssh_port` come from `vastai show instance --raw`, then
  `ssh -p <ssh_port> root@<ssh_host>`. Use `--direct` at create time for direct connections.
- Observed, worth knowing: an instance could not reach its **own** public IP:port from inside
  (no NAT hairpin). Use `127.0.0.1:<internal port>` for self-checks.
- When scripting on a box, `pkill -f <pattern>` matches **its own command line and its parent's**.
  It killed our shell mid-session more than once. Use the bracket trick (`'log[_]trimmer'`) or a
  pidfile. The same self-match makes `pgrep`-based "is X running?" checks lie — a backgrounded
  `( ... ) &` subshell inherits its parent's `argv`, so it looks like the parent script forever.

## 7. A minimal working loop

```bash
# 1. find an offer, cheapest first, with real runway
vastai search offers 'gpu_name=RTX_3090 num_gpus=2 rentable=true verified=true \
  reliability>0.97 duration>60 compute_cap>=800' -o dph+ --raw

# 2. rent it, with an onstart that can rebuild the box from nothing
vastai create instance <offer_id> --image <img> --disk 40 --ssh --direct \
  --label myjob-1 --env '-p 8000:8000 -e FOO=bar' --onstart-cmd "$(cat onstart.sh)"

# 3. wait for it, then read the address (it is not stable across restarts)
vastai show instance <id> --raw

# 4. prove recovery works BEFORE you depend on it
vastai reboot instance <id>     # ordinary restart, disk kept
vastai recycle instance <id>    # wiped container — the real test of your onstart

# 5. stop paying
vastai destroy instance <id> -y
```

Step 4 is the one people skip. An onstart that has never been tested against a wiped container is
an onstart that does not work.
