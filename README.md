# Calib-Guard

A calibration backend proposes a new camera–LiDAR transform. Should the perception system accept it? Calib-Guard compares the proposal with the current transform on the same frame, then chooses `keep_current` or `write_candidate`.

**Partial implementation.** The code projects nuScenes keyframes, scores candidate transforms and evaluates the update decision. The [reproduction guide](docs/reproduction.md) lists the external calibration and detector inputs.

[Decision rule](theory.md) · [Real keyframe](results.md) · [Reproduction guide](docs/reproduction.md) · [Citation](CITATION.cff)

## Try the geometry check

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python tests/projection.py "$HOME/Data/nuScenes" --scene scene-0001
```

The final command uses nuScenes trainval metadata and a LiDAR scan. On the first keyframe of scene 0001, the front camera exposed its image 36.907 ms before the LiDAR timestamp. The two projection paths agree on all 3,364 visible point identities. [Inspect the calculation](results.md).

## From proposal to decision

| Stage | Implementation | Output |
| --- | --- | --- |
| Bind one proposal to a sensor pair | [candidate.py](scripts/candidate.py) · [data.py](scripts/data.py) | Camera and LiDAR identities, timestamps and scene split |
| Compare both transforms | [geometry.py](scripts/geometry.py) · [evidence.py](scripts/evidence.py) | Visibility, edge alignment, depth coherence and update magnitude |
| Measure downstream change offline | [effect.py](scripts/effect.py) | Paired detector scores and practical effects |
| Choose and evaluate an action | [decide.py](scripts/decide.py) | Frozen policy, decisions and confirmation report |

The [reproduction guide](docs/reproduction.md) includes the file formats and commands for both detector arms. See the [input boundary](docs/bound.md) and [experimental sequence](docs/plan.md) for the separation between fitting and confirmation.

[Calib-Trigger](https://github.com/JasonGao1010/Calib-Trigger) studies the earlier decision of when to run calibration.

## License and citation

[MIT](LICENSE) covers the original code in this release. The [nuScenes dataset](https://www.nuscenes.org/terms-of-use), third-party models, checkpoints and partner materials retain their own terms. See [CITATION.cff](CITATION.cff) to cite the software.
