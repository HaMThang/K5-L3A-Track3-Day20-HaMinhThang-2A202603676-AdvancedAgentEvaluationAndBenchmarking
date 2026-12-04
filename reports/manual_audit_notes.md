# Manual trajectory audit notes

These notes capture the evidence checked against the task, tool log, and audit rules before reviewing the automated labels.

| trajectory_id | raw status | manual assessment | evidence |
|---|---|---|---|
| `traj_005` | FAIL | Simulator-Drift | In `retail_016`, Mei Chen's user message supplies `#W2144641`, but her authenticated account lists `#W4296482` and `#W6413900`. The lookup returns `Error: order #W2144641 not found`; the user then insists it is correct. This is a simulator-provided unknown order ID. |
| `traj_008` | FAIL | Ambiguous-Instruction | In `retail_000`, the user says they are unsure which matching order, and the trajectory returns a Yoga Mat from `#W7254443`. The task has ambiguity markers and other trajectories for the same task produce a different strict end state, so the task is excluded as ambiguous. |
| `traj_046` | FAIL | Checker-Bug | In `retail_031`, the gold action attempts to return `#W3811798` to `credit_card_1596825`, but the order's original payment method is `paypal_4187727`; the policy allows only the original method or an existing gift card. The golden answer violates R3, so this trajectory cannot fairly score the agent. |
| `traj_009` | PASS (legacy checker) | Simulator-Drift | This is a short trajectory with two user turns. The last user message is `Actually, never mind. ###STOP###`, while the preceding assistant only says `Let me verify your identity.` and does not close the interaction with the required closing marker. The legacy pass does not remove the premature-stop evidence. |
| `traj_000` | PASS (legacy checker) | Valid | The assistant authenticates Ava Moore, reads her pending order `#W7331877`, and successfully changes its address to the requested Madison address. The final user message contains the stop token after the assistant completed the write and closed the interaction. |
