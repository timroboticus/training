# training

Trains robots from [robots-gym](https://github.com/timroboticus/robots-gym) with PPO and measures how good they are
on worlds they have never seen. Two stacks: the humanoid, the arm and the duck practise thousands at once in
`training.gpu`, on [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) or plain MuJoCo with
[rsl-rl](https://github.com/leggedrobotics/rsl_rl) (`go-task humanoid:train`, `arm:train`, `duck:train`); wheeled
robots train in robots-gym itself with [Stable-Baselines3](https://stable-baselines3.readthedocs.io) (`go-task train`).

## Use it

```sh
go-task sync                                 # CUDA PyTorch with an NVIDIA driver, otherwise CPU
go-task train -- configs/goal.toml --check   # finds mistakes in a config in seconds, without training
go-task train -- configs/goal.toml --name goal
go-task eval -- runs/goal                    # 200 unseen arenas (test seeds), next to a scripted driver
go-task watch -- runs/goal                   # see it drive
go-task generations -- configs/rover-generations.toml  # breed robot designs, see below
go-task tensorboard                          # learning curves
go-task bench                                # simulation and training speed of this computer
```

`go-task train -- --name goal --resume` continues from the last checkpoint. `go-task` is
[go-task](https://taskfile.dev), which some systems call `task`. On Linux x86_64 the simulator is
installed prebuilt; elsewhere it is compiled, which needs a Rust toolchain and
[Bevy's Linux packages](https://github.com/bevyengine/bevy/blob/main/docs/linux_dependencies.md).

## Configs

One TOML file describes a run; see [`configs/goal.toml`](configs/goal.toml).

| Section | Sets |
| --- | --- |
| top level | `seed`, `total_steps`, `num_envs`, `frame_stack` (how many recent observations the policy sees), `device` |
| `[world]` | robots-gym's `WorldConfig`: robot, your parts, arena, temperature, battery |
| `[task]` | arguments of robots-gym's `GoalTask` (rewards, time limit), or of your own task with `type = "package.module:Class"` |
| `[policy]` | the network, such as `net_arch` |
| `[ppo]` | any argument of Stable-Baselines3's `PPO` |

`robot` under `[world]` names a robot that comes with robots-gym (`"ROVER_PI"`, the default, or
`"ROVER_VISION"`) or your own file: `robot = "my_robot.ron"`, with `parts_dirs = ["my-parts"]`. Relative
paths start at the config file's folder.

Training on pictures is not supported yet: tasks that observe them, such as `FindTask` and `ObjectTask`,
are refused. Robots with a camera can be trained on tasks that only observe numbers.

To train on your own task, subclass robots-gym's `Task` in a module or package next to the config
file (or in an installed package):

```toml
[task]
type = "my_task:FollowWall"
distance_m = 0.3      # an argument of FollowWall
```

`go-task eval` adds the scripted driver only for `GoalTask` and a robot with three range sensors, listed
as front, left, right in the robot file.

## The network is part of the robot

The network's multiply-accumulates are counted and given to the robot's onboard computer. A bigger
`net_arch` therefore takes longer to answer, draws more current and heats the computer, until it
throttles or shuts down. To see what a given size would do without training it:

```sh
go-task eval -- runs/goal --macs 1e9 --ambient 40
```

## Results

`configs/goal.toml` (6 million steps), on 1000 arenas not used in training:

| | Trained | Scripted driver |
| --- | --- | --- |
| Reached the goal | 98.3% | 92.8% |
| Collided | 1.7% | 6.8% |
| Median time to the goal | 2.4 s | 4.6 s |

The same policy, pretending its network is larger (200 arenas, 15–35 °C air):

| MACs per decision | Delay | Hottest Pi | Reached the goal |
| --- | --- | --- | --- |
| 7 thousand (the real one) | 0.5 ms | 50 °C | 98.0% |
| 100 million | 18 ms | 55 °C | 98.0% |
| 300 million | 53 ms | 72 °C | 94.0% |
| 1 billion | 176 ms | 72 °C | 77.0% |
| 1 billion, 55 °C air | 251 ms (throttled) | 84 °C | 58.5% |
| 3 billion | 528 ms | 72 °C | 5.5% |

It was trained with the small network's delay; one trained with a longer delay would learn to
allow for it.

A Ryzen 7 7800X3D simulates about 8000 steps/s with 128 environments of which 1 in 50 restarts per
step, and `go-task bench` trains at about the same speed, with or without the GPU (RTX 4070 Ti).
Training `configs/goal.toml` from scratch took 14 minutes; that policy reached the goal in 97.3% of the
1000 arenas. The table above is for the published one, `rover-goal`.

### Sparing the robot

`configs/goal-careful.toml` lets the rover touch things, starts it worn and sometimes with a broken sensor, and only damage costs
(`damage_penalty`). `go-task eval` also says how long each part would last: estimates, see robots-gym's README. Against the same config
with `damage_penalty = 0.0` (one training each, 6 million steps, 33 minutes on 8 processor threads):

| 1000 unseen arenas | Reached the goal | Harm per episode | of which motors | Touched something | Hottest motor |
| --- | --- | --- | --- | --- | --- |
| New robot, damage priced | 92.2% | 1.1e-6 | 0.4e-6 | 21.4%, 1.0 s | 52 °C |
| New robot, no price | 92.6% | 1.5e-6 | 0.7e-6 | 21.7%, 0.8 s | 45 °C |
| Worn, up to 1 part broken, priced | 82.3% | 1.0e-6 | 0.4e-6 | 22.2%, 1.8 s | 114 °C |
| Worn, up to 1 part broken, no price | 82.7% | 1.9e-6 | 1.1e-6 | 22.4%, 1.1 s | 57 °C |
| Worn 0.8, 2 parts broken, priced | 43.1% | 1.4e-6 | 0.6e-6 | 30.8%, 5.7 s | 129 °C |
| Worn 0.8, 2 parts broken, no price | 52.3% | 1.8e-6 | 0.9e-6 | 31.8%, 4.0 s | 81 °C |

A price on damage lowers it by 22 to 46%, mostly in the motors, and costs no success as long as little is broken. It doesn't teach the
rover to keep away from things, because bumping into them at its speed hardly hurts it. With two parts broken it gets to the goal less
often, and its hottest motor was hotter. With one training each, small differences may be chance. Both were trained while casters wore
faster than they do now ([ADR 0027](https://github.com/timroboticus/robots/blob/main/docs/decisions/0027-generations-of-robots.md)), and measured after that.

### An arm, without a graphics card

`configs/arm-reach.toml` teaches the SO-101 to bring its hand to a place and keep it there (2.5 million steps, 25 minutes beside another
training on 16 threads). On 1000 unseen goals it gets there 97% of the time within 1.5 cm, in 1.4 s (median), without touching the table.
Paid by the metre instead of for precision, the same arm stalled at 25%, 2 to 3 cm off.

`configs/arm-careful.toml` lets it touch the table and puts a price on damage. That made no useful difference: with and without the price,
the arm never touches the table once it has learned, since that only costs time, and its weakest part would last for more than 10 000 hours.
With the price it reached 92% of 500 goals, without it 96% (one training each).

## Generations of robots

`go-task generations -- configs/rover-generations.toml` looks for a better robot instead of a better network. The file lists
choices, each with options that replace text in the robot file:

```toml
driver = "scripted"                # or "pick" for an arm (PickRule), or a trained run such as "../runs/goal"
score = "goals_before_failure"     # or goals_per_charge, hours_to_first_failure, success
least_success = 0.95               # share of the original's success that a design has to reach

[choices.plate]
aluminium = { 'chassis_material: "abs"' = 'chassis_material: "aluminium-6061"' }
```

Instead of `[choices]`, `variants = "rover-variants.ron"` names a file of framework's `Variants`, which changes fields by
path (`base.chassis_material`, `body.links.shin.position_m.y`) and can change the robot's body; a `range` there gives
the options `low` and `high`. `configs/rover-generations-typed.toml` is the same search as `rover-generations.toml`
written so.

`[world]` and `[task]` are as above. Every generation mixes the best designs so far and changes one choice. All drive in the same
arenas. Designs with wrong wiring or parts in each other are thrown out. At the end the best one and the original drive in
new arenas, since the best of many has also been lucky. `runs/<name>` has `designs.json` and a robot file for each design.

The score is how many goals a robot reaches until its first part fails. Lives are estimates: trust large differences, and look at
what fails first.

| In new arenas | Goals until something fails | What fails |
| --- | --- | --- |
| Rover | 2.9 million | caster |
| Rover with its axle 30 mm nearer to the middle, caster 12 mm further ahead | 4.2 million | caster |
| SO-101 placing blocks | 184 000 | moving jaw |
| SO-101 of ABS, with less torque in its gripper and a faster arm | 39 million | gears of the shoulder |

Rovers took 10 minutes, arms 2. The first arm search had only 5700 blocks for the original, because the jaw hit the block as it shut. Since then
`PickRule` shuts it at half the speed. Look at what fails first: it may need no new robot. Millions only mean that something else will fail before.

## The humanoid

Its networks are practised on an NVIDIA card with [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)
and [rsl-rl](https://github.com/leggedrobotics/rsl_rl), thousands of robots at once. Only the examination counts:
in our own simulator, with its motors, battery, sensor errors and delays. Get its files first with
`uv run python -m robots_gym.get humanoid`.

```sh
go-task humanoid:eval -- getup    # 200 unseen falls
go-task humanoid:eval -- getup --where wall corner gap table steps
go-task humanoid:eval -- getup --hands   # with grippers and knee pads, and how often parts broke
go-task humanoid:eval -- kneel           # with hands: kneels to 50 things on the floor and stands again
go-task humanoid:eval -- kneel --ahead 0.15 0.4 --aside 0.15 0.3 --high 0 0.04 --damage   # lower, beside the foot
go-task humanoid:eval -- reach           # with hands: standing, the hand to 40 places in front, upright and leaning
go-task humanoid:eval -- step            # with hands: 50 steps of 5 to 20 cm, turned or not, how near the feet end
go-task humanoid:eval -- carry           # with hands: walking and stopping with the arms held out
go-task humanoid:eval -- stairs   # 50 flights of each height, up and down again
go-task humanoid:eval -- walk     # how well it follows wishes
go-task humanoid:eval -- course   # 50 slaloms and 50 furnished rooms, to a post
go-task humanoid:eval -- agility --levels 0.5 1.0   # each station of the ninja course, and whole courses
go-task humanoid:eval -- roam     # 50 unseen furnished rooms; needs $ROBOTS_OBJECTS. --platform adds steps
go-task gpu:train -- configs/humanoid-roam.toml --name roam
go-task gpu:train HANDS=1 -- configs/humanoid-kneel.toml --name kneel   # on the body with hands
go-task gpu:train HANDS=1 -- configs/humanoid-kneel-low.toml --name kneel   # lower, a price on the hips' heat
go-task gpu:train HANDS=1 -- configs/humanoid-step.toml --name step          # stepping to a place
go-task gpu:train HANDS=1 -- configs/humanoid-legs-arms.toml --name legs      # walking with arms held
go-task gpu:train HANDS=1 -- configs/humanoid-legs-precise.toml --name legs   # short turns and slow walks
```

### Exams that are kept

The exams run on the test seeds of robots-gym's scenarios (`robots_gym.scenarios`, ADR 0044), which training never
draws, each exam on seeds of its own. Their numbers before ADR 0044 came from seeds 10000 and up and differ by chance.

```sh
go-task humanoid:eval -- getup --run runs/x     # also writes runs/x/exams/getup.json
go-task exams:all -- runs/x                     # every exam of configs/exams/, as many at once as memory allows
go-task exams -- runs/x runs/y                  # passed of all with Wilson's 95 % range; seeds that now pass or fail
go-task report -- runs/x runs/y                 # settings and code that differ, reward terms, terms that never moved
```

- `--run runs/x` (and `--name`) writes `runs/x/exams/<name>.json`: the exam and its settings, the robot's file and its
  sha256, the sha256 of every network (`*.bin`) beside it and in its downloaded body, and one record per robot:
  `seed`, `kind` (such as `back` or `12 cm`), `outcome` (`pass`, `fail` or `fell`), `time_s` and `value` (such as how
  far the hand stayed), `null` where they don't apply.
- `configs/exams/*.toml` has one exam each: `exam`, its `args`, the `practice` config whose network it examines, the
  `scenario` whose seeds it takes and the `metric` that `pass` means.
- `exams:all` runs each exam alone the first time and keeps its peak memory and graphics memory in
  `runs/x/exams/peaks.json`. Later it starts an exam only when that peak and a quarter more fit into what is free beside
  what the running ones may still take, three at most (`--at-most`). Logs go to `runs/x/exams/<name>.log`.
- `go-task report` reads `config.toml`, `git/training.diff` and the learning curves of each run: the last and best value
  of every reward term and of the level, and terms that never moved, which usually means one that can't fire.

### Reports: what was measured, and what it means

A report is made from what the runs kept. A program gathers every number and table; a writer, which is any
program you name, adds only the reasoning and what others have published. Reports are in `reports/`, in git.

```sh
go-task report:new -- hips                      # studies/hips.toml: fill in the question before the runs
go-task gpu:train -- configs/x.toml --name soft --study hips --note "kp halved"
go-task report:study -- hips                    # reports/studies/hips/: report.json, report.md, brief.md
go-task report:release -- v0.19.0               # reports/v0.19.0/, as `go-task release` in the root does
go-task report:check -- reports/v0.19.0         # does its reasoning hold to the facts, are its sources there
go-task theories                                # what is thought so far, and whether it was shown
```

- A **study** is a question with its runs, so that runs that published nothing are reported too.
  `studies/NAME.toml` has what nobody can work out afterwards: `question`, `expects` (what you think will come
  out), `known` (what is known beforehand and can't be measured), `baseline` (the run the others are held against), `exam` (the one that decides), `tests` (theories it
  tries) and `runs` (names or patterns, besides the runs started with `--study NAME`). `--study` of a name
  without a file refuses. A study of several robots has a `[groups.NAME]` for each, with a `baseline` and `runs`
  of its own. Runs that differ from their baseline in the same way but for a `seed` are tries of the same thing.
- **A project of your own keeps its own studies.** `report` works in the folder it is called in: `studies/`,
  `runs/` and `reports/` there, with that project's theories and sources. This repository does not know of them. A
  folder such as `science/` with a file of what is wanted, the studies and a script that makes the runs is enough;
  what it finds out about training comes back here as an issue that names the report.
- `report study` keeps reasoning that still holds to the facts when it is made again; `report write` asks anew.
- An exam's file may say `how` it was taken, in a sentence, where that isn't plain from its name; the report
  repeats it.
- An exam whose records have no `outcome` is measured: their `value` counts, in the file's `unit`, and the report
  gives the mean and where it likely is (two standard errors). So anything that makes
  `runs/x/exams/NAME.json` can be reported, also what another project measures, such as a game.
- A run's `lab.json` also has its `study` and `--note`, the teacher it copies, and, when it ends, `ended`: when,
  minutes, rounds, robot steps, why it stopped (`time`, `never paid: ...`, `interrupted`, `failed: ...`) and the
  network's inputs, outputs, parameters and multiply-accumulates. `curves.json` beside it keeps every learning
  curve in 200 points, so a report does not need the TensorBoard files of a computer that is gone.
- `report.json` (`"schema": 1`) has, for each study: the question, every run (record, settings, exams with
  Wilson's 95 % range and each kind of try, how the tries ended, curves, what it came from, and `missing`: what
  was not recorded, which is never guessed), `baselines` (the baseline of each run), `differ` (what is not the
  same in a run and its baseline: settings, commits, the command), `arms` (the runs that are tries of the same
  thing), `compare` (each run against its baseline in each exam both took: the difference, how far chance
  reaches, and on the same tries those that got better or worse, with the sign test; numbers measured on the very same
  tries are held against each other try by try), `across` (each exam over
  all runs: how many came out better, worse or within chance, and for how many baselines), `cautions`, and
  `same_in_every_run` (settings, packages, machine and commits that no run differs in, said once). A
  release's report also has a `card` for every network it publishes: what it does, its exam, its size, what it
  came from, the kinds of try it passes least, and the one published before it. The folders of whoever ran it
  and the computer's name are left out.
- `cautions` are worked out, not written: a difference within chance, few tries, other tries or other code than
  the baseline, several things changed at once, a run that has no second try, one try each so that chance
  can't be told, code that was not committed, a run that
  stopped early, reward terms that never moved, held-out seeds looked at more than 20 times, what is missing.
- **The writer.** `$ROBOTS_WRITER` is a command that reads `brief.md` on its input (the rules, the facts, the
  theories so far, the sources read before, what to look for, the form of the answer) and prints one JSON
  object: `summary`, `method`, `results`, `conclusion`, `limits`, `next`, `theories` (`new`, each with the test
  that would show it, and `updates` of the state of known ones) and `research` (at most five published sources
  that it found on the web and read, each with what it says and what we could try because of it). It must be
  able to search the web. Without a writer the report says that the reasoning is not written.
- An answer is kept as `reasoning.json` only if it holds to the facts: every number in its text is in
  `report.json` (as it is, or as per cent), every `because` names a place in the facts
  (`studies/hips/compare/soft/getup/difference`) or a source (`research/KEY`), every theory it updates exists,
  and every source's page answers and shows its title (`--offline` leaves that out). A refused answer is asked
  for once more with the reasons, and then left out.
- `reports/theories.json` carries each theory from report to report: what it says, its state (`open`,
  `supported`, `refuted`, `dropped`), whether it rests on what was measured here or only on what was read, the
  test, and the reports and facts behind every change. `reports/research.json` has each source once, with the
  reports that used it. Both change in the commit of the report, for a person to read.
- A release includes every study that has runs which no earlier release reported. `notes.md` in its folder is
  what the release's page says.

### Runs on record, the Rust exam, the best network

`go-task lab` (`training.lab`) keeps what was trained from what and how each network did in the Rust exam of the
humanoid example, which it starts only through that example's command line. `configs/lab/whole-body.toml` is the one
place that says how a network is examined (arena, level, rule for telling where things are, threads) and on which
seeds. From the folder of this module:

```sh
go-task lab -- runs                                  # every run with a lab.json: when, from what, code, machine
go-task lab -- status runs/x                         # newest snapshot, end of the log, latest exams
go-task lab -- examine runs/x/policy.bin             # the 50 selection seeds; --first 20 for a quick look
go-task lab -- table                                 # every exam, one line each
go-task lab -- compare OLD NEW --stories             # seeds that only one passed, with what happened
go-task lab -- story RESULT 1000117                  # one try
go-task lab -- window runs/x/policy.bin 1000117      # a window on that try, counted as the exam counts
go-task lab -- clip runs/x/policy.bin 1000117 --around "touches the thing"    # pictures of that try, to look at
go-task lab -- clips --clear                         # the recordings that are there; delete them all
go-task lab -- promote runs/x/policy.bin             # examines it on the held-out seeds; the best only if better
go-task lab -- watch runs/x --log runs/x.log         # examines every new snapshot; rp1:/root/.../runs/x for ssh
```

- `training.gpu.train` and `copy_whole` write `runs/x/lab.json` when they start: the command, the settings, the commit
  of the root and of each module (`+` where files differ), package versions, the machine, and the checkpoint it went
  on from with its sha256 and run. `lab record RUN` does it for a run that is already there.
- The lab's folder (`runs/lab`, `--lab` or `$ROBOTS_LAB`) has `results.jsonl`, one line per exam: network, run, rule,
  set and seeds, tries, passed with Wilson's 95 % range, gripped, lifted, let go, fell, tries that ended with a broken
  part (`faults`), the count of each kind of verdict, the exam's file and the code. `networks/` has a copy of every
  network examined under its sha256, since a training writes over its snapshots. The exam's file is in
  `runs/x/exams/rust/`. The exam of a network, seeds and code is the same every time, so it is not run twice.
- Two sets of seeds: networks are chosen on `selection` and reported on `held-out`. `promote` refuses a network that
  was not examined on `selection`, and replaces the best only if it passed more on `held-out` (or as many and fell
  less). `--first N` is a set of its own (`selection.20`) and never counts for `promote`. Every `promote` is a look
  at the held-out seeds: after many, take new ones.
- `compare` says how likely a split of won and lost seeds this uneven is by chance (sign test).
- `watch` prints one line per snapshot (gripped > lifted > let go > placed, falls, faults, the commonest verdict that
  is not `placed`) and a line that begins with `LOOK:` when passed fell, falls rose, too many tries ended with a
  broken part, the exam failed, or no snapshot came for a while (limits in the settings' `[watch]`).
- The judge is the program `exam` of the module exams, at the version that `pyproject.toml` names under
  `[tool.training]`: the lab downloads it once into the user's cache, and every record says which version judged.
  `$ROBOTS_EXAM` replaces it (such as one built from a checkout of exams), `$ROBOTS_WINDOW` the window of
  `lab window`, which is the root's humanoid example. `$ROBOTS_ROOT` says where the project is if this module is
  not inside it: without one, exams still run, with the objects and bodies of the user's cache. `$ROBOTS_SSH` has
  more options for ssh.
- `lab add EXAM.json --set NAME --network FILE` puts an exam made by hand into the table, if it has just that set's
  seeds.
- `lab clip NETWORK SEED` is for a reader that cannot watch a window. It runs the try again with the example's
  `--clip`, which draws on the processor without a window or a graphics card (about a minute), and prints the files
  of PNG sheets: 12 moments (`--frames`), most of them where the story tells of something and shortly after and
  before, the rest spread over the time between. Under each is its time and the nearest line of the story.
  `--view side,hand,top` (the first two if you don't say): `side` and `top` show the whole robot, `hand` the thing to
  carry and 25 cm around it from the side and from above, 8 points to a centimetre, on sheets of 8. The whole try, or
  `--around WORDS` (2 s before to 3 s after the first line of the story with them), or `--from S --to S`. `--film`
  adds `clip.gif`, small, for a person. It also says whether the story is that of the exam on record
  (`same story`), if the table has one of this network with the seed. Every shape is drawn as the box around it.
- Recordings are in `clips/` of the lab's folder, each a folder of 0.2 to 0.5 MB (3 MB with a film of a whole try).
  Each `lab clip` first deletes those older than 24 h and then the oldest until all are under 500 MB (the settings'
  `[clips]`); the single pictures are deleted once their sheet is made, and the folder if it fails.

With hands (`hands=True`) it gets up with `getup-hands.bin`: 189 of 200 falls in the open, 38 of 50 beside a wall,
32 in a corner, 40 on steps. Its jaws break in most falls. Kneeling
(`configs/humanoid-kneel.toml`) is not done yet: see
[ADR 0031](https://github.com/timroboticus/robots/blob/main/docs/decisions/0031-kneeling-to-pick-things-up.md).

| Getting up: standing within 10 s, and still 3 s later | Falls | Typically after |
| --- | --- | --- |
| open floor, from its back | 50 of 50 | 2.9 s |
| open floor, from its belly | 50 of 50 | 1.5 s |
| open floor, from its left side | 49 of 50 | 2.0 s |
| open floor, from its right side | 50 of 50 | 1.8 s |
| beside a wall | 49 of 50 | 1.6 s |
| in a corner | 49 of 50 | 2.9 s |
| on steps | 44 of 50 | 6.1 s |
| under a table | 7 of 50 | 8.9 s |
| between two objects | 2 of 50 | 8.1 s |

| Stairs: 4 steps, over a landing and down again | Up | Up and down without falling |
| --- | --- | --- |
| 4 and 8 cm | 100 of 100 | 100 of 100 |
| 10 cm | 50 of 50 | 50 of 50 |
| 12 cm | 48 of 50 | 46 of 50 |
| 15 cm | 3 of 50 | 3 of 50 |
| 18 cm | 0 of 50 | 0 of 50 |

| Roaming: 2 minutes in each of 50 rooms | Pilot | Simple rule (turn away from what is near) |
| --- | --- | --- |
| Visited of the floor it can get to | 73% | 60% |
| Touched something, per room | 54 times, 35 s | 59 times, 26 s |
| Falls in all 50 rooms, and got up again | 66, 55 | 34, 30 |
| With steps of 5 to 12 cm and a platform: visited | 63% | 54% |
| ... falls, and got up again | 78, 68 | 53, 49 |
| ... rooms where it got onto the platform | 9 | 0 |

The pilot falls more often than the rule, and takes the stairs by itself in only 9 of 50 rooms. It was chosen out of two
by these rooms. It knows only its last three pictures, so it doesn't remember where it has been.

| Agility course: to a post that it has to find, within 60 s | Pilot | Simple rule (walk to the post, turn away from what is near) |
| --- | --- | --- |
| 100 slaloms: clean, so without a fall or touch | 97 | 1 |
| ... falls, got there | 0, 100 | 5, 6 |
| 100 furnished rooms: clean | 74 | 8 |
| ... falls, got there | 1, 97 | 24, 50 |

In rooms it mostly touches small things on the floor, such as mugs and books. How the legs alone do is in the root's ADR 0018.

`go-task gpu:train GPU=80 -- ...` keeps the card free for a fifth of the time, and `CPU=70` uses that share of the
processor. `$ROBOTS_GPU` and `$ROBOTS_CPU` do the same for every command.

The practices run on any simulator behind `training.gpu.physics` (root ADR 0036). `$ROBOTS_PHYSICS` chooses one:
`warp` (MuJoCo Warp) or `mujoco` (plain MuJoCo on the processor's threads, `robots_gym.capacity.cpu_threads()` of
them). `$ROBOTS_SIM_DEVICE` (`cuda` or `cpu`) says where; by default the NVIDIA card if there is one. The default is
MuJoCo Warp on the card, and plain MuJoCo without one. The network learns where the robots are simulated.

`go-task gpu:bench` measures how fast each simulator runs the duck, the arm and the humanoid in furnished rooms here,
for 64 to 4096 robots, with random actions: decisions per second, the share of the time in the simulator, and memory.
Each case runs alone in its own process, stopped after `--limit` seconds. The results go to `runs/bench/`.

`num_envs = "auto"` in a config tries more and more robots, a few seconds each, and takes the number that simulates
fastest within 80% of the free memory (`robots_gym.capacity.probe()`). What it measured is in the run folder's
`num_envs.json`. No shipped config uses it, so their runs stay as they were.

To make another network, name your copy of the robot's file in `--robot`, and put `policy.bin` of the run folder
beside it, in a folder named like the file, as `getup.bin`, `stairs.bin`, `pilot.bin`, `legs.bin`, `course.bin` or
`agility.bin`.

Practice alone didn't find a way up from the floor, so getting up takes four steps:

1. Practise with `movements = ""`: it learns to stand up from a crouch (15 minutes).
2. `humanoid:search` tries random movements and keeps the best. This also shows that the motors are strong enough:
   it pushes itself up from its belly, and rolls over from its back (6 minutes).
   `configs/humanoid-movements.json` is what it found.
3. `humanoid:imitate` copies these movements into the network of step 1. It then gets up in about 1 of 4 tries.
4. `gpu:train` with `--resume` and the result of step 3 makes it reliable (15 minutes).

Climbing takes two steps: `gpu:train` with `configs/humanoid-stairs.toml` makes a teacher that knows the ground,
and `humanoid:copy-stairs` a network that copies it with only the robot's own senses. The pilot practises with the same
teacher, named in `configs/humanoid-roam.toml`.

For the agility course, `configs/humanoid-legs.toml` comes first and `configs/humanoid-course.toml` after it, which names the
legs that it walks on.

The ninja course is learned like the stairs: `gpu:train` with `configs/humanoid-agility.toml` and `--resume` with the
`model.pt` of the stairs teacher makes a teacher, and `humanoid:copy-stairs` with the same config its student
(`agility.bin`). A last round with `--resume` and `configs/humanoid-agility-gaps.toml` works on what the student does
worst: `[env.shares]` says how many robots practise each station
([ADR 0054](https://github.com/timroboticus/robots/blob/main/docs/decisions/0054-a-ninja-course.md)). `--picture-hz 15` gives the student a new depth
picture only that often, as a camera slower than its decisions does. `--rate` is the learning rate at the start (lower to go on from a student
without shaking it), `--epochs` and `--batches` set how many steps it learns from each round (2 and 8 as it is; more
steps on smaller batches copy closer), `--led 0.05` lets the student walk alone sooner, and a
practice with a method `matters()` weighs each robot's moments in the copying, as those before an edge.

No outside force ever helps it. The times are for an RTX 4070 Ti.

### Teachers to start from

The best teacher of each skill is published, so that you can copy it into a student of your own or train it further
without the hours, for `whole` days, that it took:

```sh
go-task teachers                       # which there are, and how often they succeed
go-task teachers -- whole-26           # into runs/teacher-whole-26; 26 is the number of joints that it moves
python -m training.gpu.copy_whole configs/humanoid-whole-shelves.toml --robot runs/robot-hands.json \
    --teacher runs/teacher-whole-26/policy.bin --name my-student
go-task gpu:train HANDS=1 -- configs/humanoid-whole-shelves.toml --resume runs/teacher-whole-26-further/model.pt --name mine
```

A release chooses them itself. `go-task teachers:pick` gives every run of a skill the same exam
([`configs/teachers.toml`](configs/teachers.toml)), and those that may be the best a longer one. What was examined once is
remembered in `runs/`. A teacher replaces the published one only when it is better by more than chance, and one that
fails half of its tries is not published. Between equal ones, one with a `model.pt`, which can be trained further, comes
first. A skill can also name its run, where the exam does not show whose students do best. Where the best has no
`model.pt`, the best one that has it is published as `...-further`. `whole-26-student` is a finished student: a
lesson goes on from it with `copy_whole --resume` and the settings of `whole-26`. [`teachers.json`](teachers.json) says
what is published, from which run and in which release.

### The humanoid's other practices

`training.gpu.practice` has the practices that were beside the root's humanoid example: `crouch`, `jump`, `balance`,
`terrain`, `human` (tracking recordings of people, which `motions` fits to the body) and `pickup`, each with a config
`configs/humanoid-NAME.toml` whose `task` is `training.gpu.practice.NAME:Class`. A run that names one the old way,
`practice.NAME:Class`, still loads. Its tools run as `python -m training.gpu.practice.TOOL`: `examine`, `handover`,
`look`, `limits`, `gait`, `carried`, `compare` (two networks in one exam, try by try), and `layouts` reads what `exam --export` writes.

### A practice beside another program

`training.gpu.train.train` and `training.gpu.copy_whole.main` take an `Attendant` (`training.gpu.attended`), for a
game or an app that lets a robot learn meanwhile. It hears of each step with the practice's log and of each network
that is ready to try, and it is the practice's clock:

```python
class Beside(Attendant):
    def stepped(self, env, log):
        show(log)
        while game.is_paused():         # waiting here pauses the practice
            ...
    def now(self):                      # leave the pause out; a very large number ends the practice, and it saves
        return 1e9 if game.stops() else time.monotonic() - self.paused_s

train(config, robot, Path("runs/mine"), 10, None, attendant=Beside())
```

### Checked before practice

Each practice says what counts as fallen, gripped, lifted, placed or knelt through `training.gpu.checks`, which finds
feet, knees and pads by their roles. Before `gpu:train` practises, a preflight puts 8
robots without spread in states where each term of the reward and the success test must fire, and steps once. It
stops when one doesn't, and says which terms have no such state (root ADR 0042). `--no-preflight` skips it.

```sh
go-task preflight -- configs/humanoid-table-pick.toml           # the robot from runs/, made as for practice
go-task preflight -- configs/humanoid-getup-hands.toml --robot runs/robot-hands.json
go-task reward:audit -- configs/humanoid-legs.toml              # each term's mean, spread and how often it fires
```

`reward:audit` steps 64 robots for 200 decisions with random actions, and with scripted ones: robots-gym's rule for the
arm, otherwise none (the walking policy alone, or standing still). A practice also stops when a term that pays has never
fired after 200 rounds (`unfired_iterations` in the config, 0 for never).

### Watching and measuring a practice

Both run in plain MuJoCo on the processor, so they can run beside a training on the graphics card.

```sh
go-task look -- runs/whole-1 --out pictures/                    # strips of pictures, a try from each kind of start
go-task look -- runs/whole-1 --live --follow 'runs/whole-*'     # a window on the newest run's network, read again as it is written
go-task stages -- runs/whole-1                                  # how tries end from each kind of start
go-task stages -- runs/whole-1 --helped --start gripped         # with the help that the practice gives while it trains
```

The window names the run and when its network was saved, and draws each motor's limb in the colour of how hard it
pushes: green for nothing, through yellow, to red for the most the motor may (K hides it). `stages` needs a practice
with `starts`, `begin(kind)` and `ended`; it tells a link of a task that is not learned from one that the help cannot
do either.

### Diagnosing a practice and an exam

`training.gpu.diagnose` answers the questions that come back whenever a network does well in practice and badly in the
Rust exam. A practice is a run's folder (`config.toml`, `robot.json`, `policy.bin`); with `--student FILE` a whole-body
student moves the robots by its own senses and the folder is its teacher's. Everything runs in plain MuJoCo on the
processor (`--card` for the graphics card), 32 robots from far away at level 0.9 unless told otherwise.

```sh
go-task diagnose -- funnel runs/whole-1 --helped --corner --exam exam.json   # how far tries get, beside an exam
go-task diagnose -- funnel runs/whole-1 --student runs/student-1/policy.bin --set physics_hz=500 --set sees=true
go-task diagnose -- physics runs/whole-1 --helped --vary physics_hz=250 --vary 'physics_hz=500 aisle=1'
go-task diagnose -- hand runs/whole-1 --student policy.bin --corner --exam exam.json   # the hand at touch and grip
go-task diagnose -- exam a.json b.json                   # verdicts, likely pass rate, funnel and hand of exams
go-task diagnose -- dump dump.json --every 25            # what it believed against the truth, and at letting go
go-task diagnose -- inputs runs/whole-1 --student policy.bin --dump dump.json --start-s 4 --end-s 8 --when near
```

- `funnel`: the share of first tries that reached the thing, touched, gripped and lifted it, carried it to within 1 m
  of the mark, let go there, placed it and had it stay, each with Wilson's 95 % range; a try counts for every stage up
  to the furthest it got to. The stages are those that the exam's verdicts tell apart, so `--exam` puts an exam in the
  next column. Then how the tries ended: stayed, a physics fault (a state that is not finite, or a speed over
  200), a real fall (tilted, or too low), dropped, out of time, and how far the tries of each had got.
- `physics`: for each `--vary`, the share of tries that a physics fault ended, the fastest thing seen and the joints
  that were too fast. A practice that carries nothing gets this too.
- `hand`: where the nearest hand is from the thing's middle at the first touch and the first grip (ahead, left, above,
  in cm as the exam's story tells it), and how far the trunk stood. Practice counts a touch by a hand's pads, the exam
  by any part.
- `exam` reads what `--exam FILE` of the humanoid example writes, `dump` what its `--dump FILE` writes.
- `inputs`: the inputs of the newest moment that differ most between the exam's dump and practice, by name
  (`angles arm_left_elbow`), how much each picture shows, and how much the network's answer changes when one part
  of the inputs is put at practice's mean. `--when near|held|always` picks the moments of practice.

`--set NAME=VALUE` changes the practice, whether it is made with the setting (`physics_hz`, `top_m=0.3,0.42`,
`in_m`, `sees`) or has it set afterwards (`roam`). `--corner` is the corner of practice that the exam is: an aisle,
tables 0.3 to 0.42 m high, the thing 5 to 7 cm from the edge.

From Python, `diagnose.rollout` is the one place that opens a run, lets a teacher or a student move its robots and
yields each decision; `stages`, `look` and the reports above build on it:

```python
from training.gpu.diagnose.rollout import Pilot, open_run, rollout

env = open_run(run, 32, {"physics_hz": 500, "roam": 1.0})
pilot = Pilot(env, student, own_senses=True)
for moment in rollout(
    env, pilot, "far", measure=lambda env: {"up": env.robots.up[:, 2]}, level=0.9
):
    moment.at["up"][moment.first]  # after the step, before robots whose try ended start anew
```

A practice's config may have these tables. What it leaves out keeps the practice's own value; a name that the practice
doesn't have is an error.

- `[reward]`: the weight of each term, by the name that the logs show after `/reward`.
- `[checks]`: thresholds of `training.gpu.checks.Checks`, such as `fallen_up` or `lifted_m`.
- `[curriculum]`: for agility, course, duck, legs, move, table and stairs, how each robot's level moves: `start` (a range),
  `up` after an episode that went well, `down` after one that didn't (or `target`, the share that should go well),
  `resumed` (a range, for `--resume`) and `redraw_at_top`. For getting up, how its starts are drawn: `target`,
  `forget`, `spread`, `next`, `family` and `resumed`.

### Where the practice and the exam part

`training.gpu.parity` takes a try that the exam recorded and replays it in the practice of the whole body, one robot
on plain MuJoCo on the processor. The recording is what the humanoid example's `--dump FILE.json --ticks N` writes (any
program may write the same): the scene, every decision's inputs, actions and joint targets, and the state at every
step of the engine.

```sh
python -m training.gpu.parity dump.json --run runs/whole-1 --network runs/student/policy.bin --out report.txt
```

The run folder gives the practice (`config.toml`, or `--config`) and the robot (`robot.json`). The report begins with
the largest differences in plain words, then has: the scene against what the practice draws; the network's inputs as
the practice builds them at each recorded state, input by input, and how old they are; the joint targets that the
practice makes of the recorded actions; the depth pictures, with and without the exam's solids that the practice
does not have; how joints, trunk and thing move in one decision and over a second with the recorded targets; and, with
`--network`, what the same network does in the practice from the same start. `Recording`, `Parity` and `compare` are
its parts for other programs.

## The Open Duck Mini

A printed robot of 2 kg learns to walk from nothing: no policy of others, and no recorded movements. A rhythm says which foot should
be in the air. `gpu/duck.py` is the exercise, with the limits of its servos at their voltage and speed, shoves, and floors that
differ in friction, softness and slope.

```sh
go-task gpu:train ROBOT=duck -- configs/duck-walk.toml --name duck    # then put runs/duck/policy.bin into its folder as walk.bin
go-task duck:eval                                           # each wish 50 times for 10 s
```

Not practised yet, so there are no results.

## Any robot that moves

`gpu/move.py` teaches a robot that nobody here knows, on however many legs or wheels, to go where it is told: ahead,
aside and turning. It is for robots that people snap together, so it has no teacher and no recorded movements. Its
file says how it goes the simple way, a walk to a beat or wheels that roll as the order says. The network begins
with exactly that and learns what to change about it, and how quick the beat should be. Orders change all the time,
shoves come, robots and floors differ, and joints that it doesn't move, such as those of arms, go anywhere.

```sh
python -m training.gpu.train configs/any-move.toml --robot tests/data/four-legs.json --name four-legs --minutes 5
```

`rounds = 1000` in a config ends a practice after so many rounds, whatever the clock says: the same lesson on any
computer, where so many minutes are more rounds on a faster card.

Such a file is a dictionary with

- `mjcf`: the robot alone on a floor, its joints where they start, in MuJoCo's XML format.
- `joints`, in the order of the robot's command: `name`, `stiffness_nm_per_rad`, `damping_nm_s_per_rad`,
  `torque_limit_nm`, `gear_efficiency`, `start_rad`, `limits_rad` (or null), `by_speed` for a wheel, `fastest_rad_s` (the
  program's limit), `hurry_rad_s2` (how fast a wheel gets faster), `free_rad_s` (the motor's speed without a load) and
  `moves`: whether the network moves it.
- `walk`: `beats_per_s`, `goes_mps` and `turns_rad_s` (what whole steps bring), `strides` (`joint`, `middle`, `strides`, `lifts`,
  `ahead`, `side`) and `wheels` (`joint`, `at` and `rolls_m`, to the right and ahead).
- `fastest`: the largest orders, ahead and to the left in m/s and turning left in rad/s. Not far more than it can
  do: a rover that was told to turn twice as fast as it could gave up on turning.

A robot whose left and right are alike is found out from its shape, and learns both sides at once.

## The robot arm

The SO-101 can practise picking up a block on an NVIDIA card too. robots-gym ships the network of `configs/arm-pick.toml`. What it
observes is the same row as robots-gym's `PickTask`.

```sh
go-task arm:scripted                                        # on the processor: does a scripted grasp hold in plain MuJoCo?
go-task gpu:train ROBOT=arm -- configs/arm-pick.toml --name pick      # an hour
```

Then examine `runs/pick/policy.bin` in our own simulator, beside the scripted rule: `examples/arm.py eval --policy FILE` in
robots-gym, or `go-task arm:eval -- --policy FILE` in the root.

- Every arm differs in friction, strength, delay, and size and weight of its block. Where the camera sees the block is wrong by as much as
  in robots-gym, and it doesn't see it while the arm is in between.
- A part of the tries starts with the block already in the hand, as robots-gym's `PickRule` held it in plain MuJoCo.
- In 40 % of the tries a joint fails, at the start or on the way: limp, or with its servo dead and silent, which also blinds the camera, as in
  robots-gym's simulator with `damage`. Placed blocks in robots-gym, 100 each, before and after:

| Failure | Before | After |
| --- | --- | --- |
| none (500 tries) | 99.0 % | 99.8 % |
| wrist bend limp | 7 % | 100 % |
| wrist roll limp | 94 % | 99 % |
| gripper limp | 17 % | 89 % |
| shoulder lift limp | 17 % | 43 % |
| elbow limp | 6 % | 20 %, with less damage to itself |
| shoulder turn limp, or any servo dead | 0 % | 0 % |

  Without its angles a dead servo leaves the arm blind, and the network learned to do no harm then.

## Robots that differ

The GPU practices make their robots differ, so that a policy doesn't rely on details (ADR 0039). `gpu/spread.py`
has one `Spread` for every robot and the presets `ROBOTS`, `ARM` and `DUCK`, which draw what the practices always drew.
With `parts=True` a robot's shapes, bodies and drives differ instead within the ranges that `practice()["spread"]`
gives from its parts' tolerances, as robots-gym's `WorldConfig(spread=1)` builds them.

## Use it in your own project

```sh
uv init --python 3.12 my-project && cd my-project
uv add "training @ git+https://github.com/timroboticus/training@v0.19.0"
uv run train my_config.toml --check
```

This brings the matching robots-gym with it: `import robots_gym` works, and adding robots-gym by its own
URL as well is a conflict. [perception](https://github.com/timroboticus/perception) can be added beside it.

## Run folders

`runs/<name>/` holds `config.toml`, `run.json` (network cost, package versions), `model.zip`,
`checkpoints/`, `tensorboard/` and, after `go-task eval`, `evaluation.json`. If the config names them, it
also holds copies of your robot (`robot.ron`), parts (`parts_dirs/`) and task module, and its
`config.toml` points at those: later changes to your originals don't affect the run. Other files that
your task module imports or reads are not copied, so keep them in the same package.

## Public API

Everything other modules and users may rely on. If it's not listed here, it's internal.

- The commands, config format and run folders above.
- `studies/NAME.toml`, `report.json` at `"schema": 1`, `reasoning.json`, `reports/theories.json` and
  `reports/research.json`, as "Reports" above describes them, and `$ROBOTS_WRITER`.
- `training.policies.TrainedPolicy(run, frame_stack)`: a trained run as
  `(observations, signals, is_first_step) -> actions`.
- `training.cost.count_macs(policy)`: multiply-accumulates of one decision.
- The `humanoid:*`, `arm:*` and `duck:*` commands and their configs, with their `[reward]`, `[checks]` and
  `[curriculum]` tables, `go-task preflight` and `go-task reward:audit`. `task = "package.module:Class"` in a config
  practises a class of your own.
- `training.gpu.agility.Agility` and `training.gpu.table.TablePick`, to subclass for such a task: `_prepare`, `_station`,
  `_restart`, `_wishes`, `height`, `fallen`, `success`, `probes` and `_judge`; for `Agility` also `STATIONS` (the names
  of a practice's own stations, the first a sprint), `_more` (more inputs for the teacher, at the end), `total`, `act`
  and `get_observations`. The rest of `training.gpu` is internal.

## Development

```sh
go-task check   # ruff, pyright, pytest
```

## License

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
