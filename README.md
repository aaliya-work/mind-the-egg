# Say It Gently

**Language-conditioned, force-aware manipulation on a simulated Franka Panda (MuJoCo).**

This is a language-conditioned manipulation system on a simulated Franka Panda in MuJoCo, and what makes it
interesting is that it treats adverbs as physical quantities. "Gently" and "firmly" map to a target contact force,
an approach speed and a grip force, executed through a Cartesian impedance controller, and the measured contact
force lands within a few percent of the target (2 N vs 20 N). Perception comes from an RGB-D camera with its own
hand-eye calibration (about 3 mm error), turned into a 3D scene graph with *on* / *inside* / *near* relations. That
scene graph is what grounds a command like "put the egg in the bowl" or "put it on any other block" to actual objects
and places. Commands are parsed by rules, with a local LLM (Llama 3.2 via Ollama) as a fallback, into a structured
action that's checked against the scene graph before anything moves, and after every action the scene graph is
rebuilt to verify the result. The safety limits come from published eggshell crush data (39 N), and there's no learned
policy anywhere: it's all geometry, control and grounding. It was evaluated over 80 randomized trials, including
commands it is supposed to refuse.

![demo](docs/demo.gif)

## Results

![results](docs/results.png)

80 runs (16 prompts × 5 repeats, objects moved up to 2 cm at random each run):

- **79 / 80 runs succeeded.** Refusals (asking for a banana, or putting an egg *inside* a block) count as success.
- **The force follows the word:** measured push was about 2.0–2.5 N for *gently* (asked 2 N), about 6 N with
  no adverb (asked 6 N), and 18–20 N for *firmly* (asked 20 N).
- **The egg** (breaks above 39 N, from published egg crush tests) survived every *gently*, *quickly* and normal
  run. *"Firmly put the egg in the bowl"* broke it once in 5 runs: a 20 N push plus a firm grip can exceed what
  an egg takes. That is the point of the project: the word matters.

## How it works

```mermaid
flowchart LR
    A["typed command<br/>'gently put the egg in the bowl'"] --> B["read the command<br/>word rules, local LLM as backup"]
    C["camera: colour + depth"] --> D["scene graph<br/>egg on table, sponge in bowl ..."]
    B --> E["settings from the adverb<br/>force, stiffness, speed, grip"]
    D --> F["skill: pick, place, push, wipe"]
    E --> F
    F --> G["impedance controller<br/>arm acts like a spring"]
    G --> H["camera checks the result"]
```

1. **Camera calibration.** An AprilTag on the hand, 20 arm poses, a hand-eye solve refined on pixel error.
   The camera position comes out within about 3 mm and 0.2° of the truth.
2. **Scene graph.** Each object's pixels plus depth give 3D points in the robot's frame; simple rules give
   *on*, *inside* and *near*. Positions are within 2–7 mm.
3. **Impedance controller.** The hand behaves like a spring pulling toward a target:
   push force ≈ stiffness × how far the hand is blocked. So the robot can be asked for a force, not just a position.
   Tested: asked 2 / 6 / 20 N, measured 2.0 / 6.0 / 19.9 N.
4. **Words to numbers.** Each adverb sets force, approach speed, travel speed and grip. Stiffness is worked out
   from the force (force ÷ 2 cm), not tuned by hand. Near fragile objects the robot never approaches faster than
   5 mm/s, whatever the word says, because a fast touch causes the biggest force spikes.
5. **Skills.** Pick (weighs the object with the wrist sensor and raises the grip if it would slip), place
   (in / on / next to), push, and wipe (keeps a steady push with force feedback while sliding).
6. **Checking.** After every command the camera looks again: is the egg inside the bowl now?

**Realistic numbers:** the egg breaks above 39 N (average of five published flat-plate tests with the egg on its
side), egg friction is 0.25, egg mass 60 g, and the gripper is force-controlled like the real Franka Hand
(70 N continuous). See [egg_research_report.md](egg_research_report.md).

## Try it

Ubuntu, Python 3.10+.

```bash
python3 -m venv ~/mujoco_env && source ~/mujoco_env/bin/activate
pip install -r requirements.txt
bash scripts/setup_models.sh                 # downloads the Franka model from MuJoCo Menagerie

python scripts/calibrate_camera.py           # 1. camera calibration (watch it)
python scripts/test_impedance.py             # 2. the spring controller
python scripts/talk.py                       # 3. type commands; each prompt is recorded as an mp4 (2x speed)
python scripts/evaluate.py eval_commands.txt --repeats 5   # 4. the numbers above
python scripts/make_figures.py               # 5. the results figure
```

Optional local LLM for unusual phrasings: install [Ollama](https://ollama.com), run `ollama pull llama3.2`,
then `python scripts/talk.py --parser ollama`.

## Limitations (honest list)

- **Simulation only.** Nothing here has run on a real robot yet.
- **Perception uses the simulator's object masks.** Positions and relations are worked out from the camera, but a
  real detector would be needed to find objects in a real image.
- **The adverb numbers are my choices** (gently = 2 N, firmly = 20 N), not measured from people.
- **The parser is mostly rules.** It handles the phrasings it was built for (multi-step, "it", "any other block");
  new phrasings can be misread without it noticing. The LLM fallback only runs when the rules detect a problem.
- **No control over final orientation** of placed objects.
- **Small world:** seven known objects on one table.
- The egg "breaks" by a force rule; it does not crack or deform.

## Files

| file | what it does |
|---|---|
| `scripts/calibrate_camera.py` | AprilTag hand-eye calibration |
| `scripts/scene_graph.py` | camera image → objects, positions, relations |
| `scripts/impedance.py` | Cartesian and joint impedance controllers |
| `scripts/adverbs.py` | command reading, adverb → settings, fragile-object safety |
| `scripts/skills.py` | pick, place, push, wipe, and running a command end to end |
| `scripts/talk.py` | interactive prompt with video recording |
| `scripts/evaluate.py` | runs a file of prompts many times and saves the numbers |
| `scripts/make_figures.py` | the results figure |
| `models/tabletop.xml` | the scene (robot model comes from MuJoCo Menagerie) |

## Credits

Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0).
Egg strength and stiffness values from published egg compression and impact studies (see the egg report).
