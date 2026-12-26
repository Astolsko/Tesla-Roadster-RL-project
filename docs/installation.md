# Installation

It takes about half an hour, most of it waiting for downloads.

## What you need

| | |
|---|---|
| A Mac with Apple silicon (M1 or newer) | Built and tested on a Mac mini M4 with 24 GB of memory and macOS 27.3. It does not run on Intel Macs, Windows or Linux as it is: the app is built for macOS, and the Python packages are pinned to versions with wheels for arm64. |
| 15 GB of free disk space | The Unity editor takes 9 GB, the Python environment and Unity's cache 1.4 GB each. Every training adds 0.1 to 0.3 GB. |
| Unity 6000.3.31f1 | Exactly this version, with a licence. The Personal licence is free. |
| [Miniforge](https://conda-forge.org/download) | For the Python environment. Any other conda works as well. |

A graphics card for machine learning is not needed: everything trains on the processor.

## Step by step

**1. Command line tools.** They bring `git` and `make`. If they are there already, this says so.

```bash
xcode-select --install
```

**2. Unity.** Install [Unity Hub](https://docs.unity.com/en-us/hub/install-hub), sign in, and activate a Personal licence in the Hub's settings. Then open the page of [Unity 6000.3.31f1](https://unity.com/releases/editor/whats-new/6000.3.31f1)
and choose Install, which hands the exact version over to the Hub. Take the one for Apple silicon; no extra modules are needed. The scripts look for it where the Hub puts it, in `/Applications/Unity/Hub/Editor/`.

**3. Miniforge.** Install it from [conda-forge.org](https://conda-forge.org/download).

**4. This repository.** Clone it into a folder that iCloud does not sync. The Desktop and Documents folders often are synced, and Unity's cache has tens of thousands of small files.

```bash
git clone <the address of this repository> rocket-car
cd rocket-car
```

**5. Python and ML-Agents.** This creates the conda environment `rocketcar`, clones Unity's [ML-Agents](https://github.com/Unity-Technologies/ml-agents) into `third_party/`, and checks that everything can be imported. It is safe to run again.

```bash
make setup
```

**6. The app.** The first build takes a few minutes, because Unity has to import its packages. Later ones take about 15 seconds.

```bash
make build
```

**7. Look at it.**

```bash
make play
```

You can drive by hand, or press **N** to watch the scripted pilot. There is no trained brain in the app yet: brains are not part of this repository. [Train one](training.md), it takes ten minutes.

## Is everything all right?

`make test` runs all tests: the rules, the physics, the app driven from Python, the graphs, and three short trainings. It takes about five minutes. `make smoke` builds and trains Unity's own 3DBall example, also in about five minutes. If that works, then Unity, ML-Agents and Python work together.

`make help` lists every command.

## If something goes wrong

- **"conda was not found"**: set `CONDA_EXE` to where your conda is, for example `CONDA_EXE=/opt/homebrew/bin/conda make setup`.
- **Your conda is not in `~/miniforge3`**: run `conda activate rocketcar` before the other commands, or add `ENV_DIR=<folder of the environment>` to them.
- **"Unity 6000.3.31f1 not found"**: another version will not do. If you want to try one all the same, change `UNITY_VERSION` in [`versions.env`](../versions.env).
- **"this project is already open in Unity"**: close the editor. Unity allows only one user of a project at a time.
- **The build fails without a compile error**: open Unity Hub once and check that you are signed in and the licence is active. The full log is `logs/build.log`.
- **"symbol not found '_CFRelease'"** when Python starts: run `make setup` again. It repairs a flaw of the pinned `grpcio` package on conda.
- **The app stands still while the display is asleep**: a window waits for the screen. Trainings do not.
