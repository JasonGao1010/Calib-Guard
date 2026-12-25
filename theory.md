# When is a calibration update worth applying?

[Task](docs/task.md) · [Implementation](scripts/decide.py) · [Evidence and scope](docs/claim.md)

## Sensor time matters

The LiDAR and camera observe a moving vehicle at different times. Let $A_L$ and $A_C$ map the respective sensor frames to the ego frame. Let $P_L$ and $P_C$ map the ego frame to the world at those timestamps. With column vectors, the effective transform is

$$
T_{C\leftarrow L}=(P_C A_C)^{-1} P_L A_L .
$$

Each arm of the [replay](docs/reproduction.md#coordinate-and-identity-contract) carries one transform and its own identity. A change in camera pose must remain consistent in the camera-to-ego and camera-to-reference-LiDAR representations.

## Measuring the effect of a proposal

Hold the detector, scene, observations and evaluation settings fixed. Filter predictions by confidence. Match same-class detections to annotated 3D centers within radius $r$, maximizing the number of valid matches before minimizing distance. For ground-truth count $N$, false positives $F$ and matched distances $d_j$, [the sample score](scripts/effect.py) is

$$
Q(T)=\frac{\sum_j \max(0,1-d_j/r)-\lambda F}{\max(1,N)}.
$$

The CLI defaults to a 2 m radius, a 0.1 score threshold and a 0.25 false-positive penalty. This score measures a change on one detector and sample. Dataset-level evaluation uses the official metric separately.

The raw effect is $\Delta=Q(T_\mathrm{candidate})-Q(T_\mathrm{current})$. Repeated paired replays quantify variability. A predeclared margin $m$ maps changes with $|\Delta|\le m$ to zero and preserves larger effects.

## Learning the action

The policy uses the current observation, both transforms and any confidence emitted with the proposal. Training targets come from the paired replays. On development scenes, threshold selection maximizes average realized effect with an extra weight on harmful writes. Ties favor fewer writes. The option to retain every current transform participates in the same comparison.

Confirmation first records decisions from the frozen policy. Paired effects are computed afterward. The evaluator recomputes the decisions from the recorded inputs and checks their identities before measuring utility.
