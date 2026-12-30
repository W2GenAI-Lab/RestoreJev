# More ways to run RestoreJev

Run the commands below from the repository root.

<details>
<summary>Run the optional local server or connect Pi</summary>

For repeated requests, start `bash scripts/deploy.sh serve` after [installation and weight download](../README.md#quick-start).
From a second terminal in the repository, put an image in `photos/` and run

```bash
bash scripts/rj.sh status
bash scripts/rj.sh decide photo.png --goal balanced
bash scripts/rj.sh restore photo.png restored.png --goal balanced
```

Press Ctrl-C to stop the server. See [toolbox setup](toolbox.md) for
CPU-only operations, custom weight paths and checks.

To use the optional [Pi skill](../tools/skills/restorejev/SKILL.md), run these
commands once in your checkout.

```bash
mkdir -p .pi/skills
cp -R tools/skills/restorejev .pi/skills/
```

Activate the main environment with `source .venv/bin/activate` and start Pi
from the repository root. Try
`/skill:restorejev restore photo.png using the balanced goal`.

The [integrated toolbox](../restorejev/toolbox.py) starts a worker on demand.
By default it keeps the last neural tool resident. Set `RJ_KEEP` to a higher value
on a machine with sufficient memory. The benchmark preloads all models.

</details>

<details>
<summary>Predict only the next action</summary>

After installation and weight download, run

```bash
.venv/bin/python scripts/infer_single.py --checkpoint weights/RestoreJev-HF --base-model weights/qwen --image assets/t0_s0.jpg --goal balanced
```

Append `--json-out decision.json` to save all 24 probabilities. This command
returns a decision without executing the selected tool.

</details>

<details>
<summary>Connect an existing tool service or your own backend</summary>

```sh
source .venv/bin/activate
restorejev serve --workspace "$PWD/photos" --checkpoint weights/RestoreJev-HF --base-model weights/qwen
# From another shell
restorejev decide photo.png --goal balanced
```

For full rollouts, start the service with an additional
`--backend my_tools:load_tools`. Supply a trusted, importable Python module
whose zero-argument factory loads executors once and returns a dictionary
keyed by [tool ID](../restorejev/actions.py). A callable consumes a PIL RGB
image and returns a PIL image at the original resolution. Adapt each tool's
native scale inside its executor. The backend may replace any included CPU tool.

```sh
restorejev status
restorejev restore photo.png restored.png --goal balanced
```

For a trusted single-user host that already runs the research tool servers,
set `TOOL_SERVERS` to the registry JSON path and `RESTOREJEV_WORKER_KEY`
to the shared key used by the servers. Supply
`--backend restorejev.resident:load_tools`. Each registry entry maps a tool
ID to its list of local replicas, for example
`{"ridcp":["127.0.0.1:27003"]}`. The adapter sends one input/output path
pair to the first replica. Only loopback addresses are accepted. The server
and workers need a shared temporary directory. Only connect to workers you
operate in a trusted environment. Legacy workers use Python object messages.
An entry in `status` indicates a configured executor. Availability is checked
when an action runs. Worker implementations and weights must be supplied
separately. For new tools, prefer the in-process factory interface above.

</details>
