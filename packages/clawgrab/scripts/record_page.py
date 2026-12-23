"""Record the ClawGrab episodes that the page of the Space aegean-ai/clawgrab-env shows.

Three policies run the first LAYOUTS test layouts, each from both starts: the scripted expert, the cloned
PicoVLA-D and the same policy after GRPO with groups of 4. The layouts are the first ones of the published
order, so nobody picks the good episodes. Every episode becomes a Rerun recording, and page/episodes.js
holds the state values of all of them, for the replay at the top of the page.

The outcome of a learned policy is compared with the scores.json published next to its checkpoint, and a
difference stops the script.

It needs the policies of packages/lerobot_policy_picovla and rerun-sdk, so run it from that folder:
  uv run --with rerun-sdk==0.41.0 python ../clawgrab/scripts/record_page.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
from clawgrab.constants import CONTROL_DT, T_MAX
from clawgrab.drawing import draw
from clawgrab.env import ClawGrab
from clawgrab.expert import expert_action, from_tokens, to_tokens
from clawgrab.gym_env import instruction, to_pixels
from clawgrab.layout import sample_episode
from clawgrab.record import png_bytes


PAGE = Path(__file__).resolve().parents[1] / "page"
LAYOUTS = 6
STARTS = ("reference", "random")
POLICIES = {
    "expert": None,
    "bc": "aegean-ai/picovla-d-clawgrab-v6-bc",
    "grpo-g4": "aegean-ai/picovla-d-clawgrab-v6-grpo-g4",
}
REVISION = "seed0"
"""Tag of the checkpoints. Seed 0 is the one on their main branch, fixed before training."""


def load_policy(repo):
    """A PicoVLA-D checkpoint on the CPU, and its published result on every test layout.

    Args:
        repo: Hugging Face model id.

    Returns:
        (policy, dict of start name to list of bool).
    """
    from huggingface_hub import hf_hub_download
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot_policy_picovla.modeling_picovla_d import PicoVLADPolicy

    config = PreTrainedConfig.from_pretrained(repo, revision=REVISION)
    config.device = "cpu"
    policy = PicoVLADPolicy.from_pretrained(repo, revision=REVISION, config=config).eval()
    scores = json.loads(Path(hf_hub_download(repo, "scores.json", revision=REVISION)).read_text())
    return policy, scores["delivered"]


def rollout(specs, policy):
    """Run a policy on episodes until all have ended.

    Args:
        specs: list of EpisodeSpec.
        policy: a LeRobot policy, or None for the scripted expert with its moves rounded to the token bins.

    Returns:
        list of dicts, one per episode: states (T + 1, 10), images (T + 1, IMG, IMG, 3), actions (T, 3) and
        the counters of the ended episode.
    """
    import torch

    env = ClawGrab(specs, device="cpu")
    tasks = [instruction(s) for s in specs]
    out = [{"task": t, "states": [], "images": [], "actions": []} for t in tasks]
    ended = np.zeros(env.n, bool)
    for _ in range(T_MAX + 1):
        images, states = to_pixels(env.observe()[0]), env.state()
        for i in np.flatnonzero(~ended):
            out[i]["states"].append(states[i].copy())
            out[i]["images"].append(images[i])
        ended = env.done.copy()
        if ended.all():
            break
        if policy is None:
            action = from_tokens(to_tokens(expert_action(env)))
        else:
            batch = {"observation.image": torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255, "task": tasks}
            action = policy.select_action(batch).numpy()
        for i in np.flatnonzero(~ended):
            out[i]["actions"].append(action[i])
        env.step(action)
    for i, episode in enumerate(out):
        episode.update(end=str(env.end_reason[i]), misses=int(env.misses[i]), slips=int(env.slips[i]),
                       drops=int(env.drops[i]))
    return out


def blueprint():
    """The Rerun layout: the drawing, what the policy sees, and the numbers over time.

    Args:
        None.

    Returns:
        a rerun Blueprint that plays the episode in a loop.
    """
    import rerun.blueprint as rrb

    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(rrb.TextDocumentView(origin="instruction", name="Instruction"),
                         rrb.Spatial2DView(origin="drawing", name="The machine"), row_shares=[1, 4]),
            rrb.Vertical(rrb.Spatial2DView(origin="camera", name="What the policy sees, 64 x 64"),
                         rrb.TimeSeriesView(origin="claw", name="Claw position"),
                         rrb.TimeSeriesView(origin="action", name="Action"), row_shares=[3, 2, 2]),
            column_shares=[3, 2],
        ),
        rrb.TimePanel(state="collapsed", timeline="time", play_state="playing", loop_mode="all"),
        rrb.BlueprintPanel(state="hidden"),
        rrb.SelectionPanel(state="hidden"),
    )


def write_recording(episode, name, path):
    """Write one episode as a Rerun recording.

    Args:
        episode: dict from rollout.
        name: name of the recording in the viewer.
        path: output file.

    Returns:
        None.
    """
    import rerun as rr

    rec = rr.RecordingStream("clawgrab", recording_id=name)
    rec.save(path, default_blueprint=blueprint())
    rec.send_recording_name(name)
    rec.log("instruction", rr.TextDocument(f"**{episode['task']}**", media_type="text/markdown"), static=True)
    for entity, names in (("claw", ("x", "z")), ("action", ("dx", "dz", "grip"))):
        for n in names:
            rec.log(f"{entity}/{n}", rr.SeriesLines(names=n), static=True)
    for t, (state, image) in enumerate(zip(episode["states"], episode["images"])):
        rec.set_time("step", sequence=t)
        rec.set_time("time", duration=t * CONTROL_DT)
        # flat colors: PNG is smaller than JPEG here and keeps the edges sharp
        rec.log("drawing", rr.EncodedImage(contents=png_bytes(draw(state)), media_type="image/png"))
        rec.log("camera", rr.EncodedImage(contents=png_bytes(image), media_type="image/png"))
        rec.log("claw/x", rr.Scalars(float(state[0])))
        rec.log("claw/z", rr.Scalars(float(state[1])))
        if t < len(episode["actions"]):
            dx, dz, grip = (float(v) for v in episode["actions"][t])
            rec.log("action/dx", rr.Scalars(dx))
            rec.log("action/dz", rr.Scalars(dz))
            rec.log("action/grip", rr.Scalars(grip))
    rec.flush()
    rec.disconnect()


def main():
    """Record every policy from both starts and write the page's files.

    Args:
        None.

    Returns:
        None.
    """
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=PAGE, help="folder of the page")
    out = p.parse_args().out
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    rows = []
    for key, repo in POLICIES.items():
        policy, published = load_policy(repo) if repo else (None, None)
        for start in STARTS:
            specs = [sample_episode("test", i, random_start=start == "random") for i in range(LAYOUTS)]
            for i, episode in enumerate(rollout(specs, policy)):
                if published and published[start][i] != (episode["end"] == "delivered"):
                    raise SystemExit(f"{repo}, {start} start, layout {i}: {episode['end']} differs from scores.json")
                name = f"{key}-{start}-{i}"
                write_recording(episode, name, out / "episodes" / f"{name}.rrd")
                rows.append({"policy": key, "start": start, "layout": i, "task": episode["task"], "end": episode["end"],
                             "misses": episode["misses"], "slips": episode["slips"], "drops": episode["drops"],
                             "states": [[round(float(v), 3) for v in s] for s in episode["states"]]})
                print(name, episode["end"], len(episode["actions"]), "steps", flush=True)
    text = ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows)
    (out / "episodes.js").write_text(f"// Written by scripts/record_page.py. Do not edit.\nconst EPISODES = [\n{text}\n];\n")


if __name__ == "__main__":
    main()
