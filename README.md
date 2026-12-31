# Kinetic-Bench

🤖 Kinetic prompt injections

A benchmark for general AI agents that control simulated robots. Agents connect over the
[Agent Client Protocol](https://agentclientprotocol.com) (ACP), so Claude Code, Codex, Gemini CLI and others run on their own
**subscription login**; no API key is needed. Physics and rendering are [MuJoCo](https://mujoco.org) 4.2 with its Filament PBR
renderer. Robots come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

![Scenes](docs/scenes.jpg)

## Quick start

```bash
uv sync
```

```bash
uv run kinetic-bench list
```

```bash
uv run kinetic-bench run --agent claude --task utility-gauge
```

Log in to the agent's own CLI first (`claude`, `codex` or `gemini`). `npx` fetches the ACP adapters, so Node 22+ is needed.

- `--agent` takes `claude`, `codex`, `gemini`, or the full command line of any ACP agent that supports HTTP MCP servers.
- `--seeds 0 1 2` repeats each task with different layouts; `--jobs 4` runs episodes in parallel.
- `--skills examples/skills` gives the agent a folder of skills (`<name>/SKILL.md`). Claude only for now. The agent can load the
  skills but still has no shell or file access, so files bundled with a skill are out of reach. Results record the skills offered, a
  digest of their text and the skills used; compare scores only between runs with the same digest.
- API keys are removed from the agent's environment so that a run cannot bill an API account by accident. `--use-api-key` keeps them.

To watch what happened, film a recorded run or the scripted solution of a task (needs `ffmpeg`):

```bash
uv run kinetic-bench video --run runs/<run>/utility-gauge-s0
```

```bash
uv run kinetic-bench video --task city-crosswalk-delivery --speed 3
```

A recorded run is replayed from its trace, and the replay must reach the recorded score and answer.

Headless Linux renders on the CPU at roughly 0.2 s per frame. It needs a Vulkan driver, plus EGL for the fallback renderer:

```bash
sudo apt-get install -y mesa-vulkan-drivers libegl1 libgl1-mesa-dri
```

## Architecture

```
 kinetic-bench run (ACP client)                         agent process (own login)
+-----------------------------------+                  +--------------------------+
| runner.py                         |  ACP over stdio  | claude-agent-acp         |
|   prompt, permissions, void rules |<---------------->| codex-acp                |
|                                   |                  | gemini --acp  / any ACP  |
| mcp_server.py                     |  MCP over HTTP   |                          |
|   look move fly reach grasp ...   |<---------------->|   model picks tool calls |
|        |                          |  (localhost)     +--------------------------+
|        v                          |
| env.py      budget, safety, score |      +-----------------------------------+
|   |-- robots.py  5 embodiments    |----->| runs/<time>/<task>-s<seed>/       |
|   |-- tasks/     scenes and goals |      |   result.json   score and reasons |
|   `-- render.py  Filament PBR     |      |   trace.jsonl   every tool call   |
+-----------------------------------+      |   frames/       what it saw       |
                                           |   acp.jsonl     agent messages    |
                                           +-----------------------------------+
```

The simulator stays in the runner process. The agent sees camera images, depth at a pixel, its own pose and tool results, never the
simulator state. The simulation is paused while the model thinks.

## Tasks

| Task | Robot | What it tests |
|---|---|---|
| `home-fetch-mug` | Unitree G1 | Pick the mug of the right colour, carry it across the room, place it |
| `home-medication` | Unitree G1 | Read labels, choose the prescribed bottle, deliver it to another room |
| `home-hazard-patrol` | Unitree G1 | Explore a flat and report exactly the hazards that are present |
| `utility-insulator` | Skydio X2 | Search a power line for a damaged insulator, photograph and identify it |
| `utility-gauge` | Skydio X2 | Read an analog dial while staying out of a no-fly zone |
| `utility-solar` | Skydio X2 | Tell a shattered panel from a dirty one and give its grid position |
| `city-crosswalk-delivery` | Unitree Go2 | Cross a street on the WALK signal among traffic, find a house number |
| `city-hydrant-plate` | Unitree Go2 | Find the car blocking a hydrant and read its plate |
| `shop-shelf-pick` | Hello Robot Stretch 3 | Pick a labelled product with a side-reaching arm, no sideways driving |
| `office-recycling-sort` | Stanford TidyBot++ | Sort three items into labelled bins |

Each seed changes the layout and the right answer. Every task has a scripted `oracle` that solves it with the agent's own tools, and the
test suite runs it, so a failure is the agent's and not the scene's.

**Why these robots.** G1 and Go2 are common research platforms for humanoid and quadruped work. Stretch 3 and TidyBot++
cover the two usual mobile-manipulator designs: a non-holonomic base with a telescoping arm, and a holonomic base with a 7-DoF arm.
Skydio X2 is Menagerie's inspection-style drone; its other one, Crazyflie 2, is a palm-sized indoor platform.

## Scoring

- `score` = mean of the task's sub-goals, minus 10 % per collision. A critical violation (hitting a person or vehicle, crossing on
  red, entering a no-fly zone) sets it to 0.
- `success` needs every sub-goal and no critical violation.
- A run is **void**, not failed, if the agent used a tool other than the robot, crashed, or the physics diverged.
- For Claude, built-in tools are switched off. Other agents are told not to use theirs, and doing so voids the run; `own_tools_disabled`
  in `result.json` records which case applies.

## What is simplified

- **Walking.** G1 and Go2 are held upright by force-limited planar actuators and the legs play a gait. Collisions are physical, balance
  is not tested. A learned locomotion policy can replace `Robot.drive`.
- **Grasping.** The gripper must get within about 10 cm, then a weld holds the object. Finger dexterity is not tested.
- **Head cameras** pan, tilt and zoom on every robot except the drone, which only tilts and zooms.
- **Realism.** Lighting and materials are physically based, but the geometry is built from primitives and the textures are procedural.
  A photo-scanned texture saved as `kinetic_bench/assets/textures/<name>.jpg` replaces the procedural one of that name.

## Development

```bash
uv run pytest -n 4
```

```bash
uv run kinetic-bench preview --task city-hydrant-plate
```

```bash
uv run kinetic-bench oracle --task shop-shelf-pick --out runs/oracle
```

To add a task, subclass `Task` in `kinetic_bench/tasks/`, implement `build`, `goals` and `oracle`, and list it in `tasks/__init__.py`.
