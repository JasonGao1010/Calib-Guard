# Evidence by research question

| Question | Evidence |
| --- | --- |
| Do the effective transforms preserve sensor time and point identity? | [A real nuScenes projection](../results.md) and [boundary tests](../tests/test_protocol.py) |
| Can a replay be traced to its proposal and detector? | [Transform-bound replay identities](../scripts/effect.py) and protocol tests |
| Are policy fitting and confirmation separated? | [Fit, apply and confirm commands](../docs/reproduction.md#workflow) with stored decisions |
| Does the policy improve detector outcomes? | Evaluate paired effects on confirmation scenes under the frozen rule |
| Does that gain transfer? | Repeat the evaluation with another detector, backend or scene distribution |

The geometry check and software tests cover the first three questions. The last two require paired detector experiments.
