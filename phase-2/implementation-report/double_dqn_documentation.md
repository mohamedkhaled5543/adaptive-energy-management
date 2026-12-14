# Independent Double Deep Q-Network

Each agent has its own online and target MLP, optimizer and epsilon-greedy decisions. The agents share the replay index for each environment transition and the resulting reward. Each update receives only its own local state, action, and next state.

For agent $i$, the online network chooses $a^* = \arg\max_a Q^i_\theta(o'_i, a)$ and the target network evaluates it. The training target is $r + \gamma(1-d)Q^i_{\bar\theta}(o'_i, a^*)$. An agent uses Huber loss between that target and the online estimate of the executed action. Updates sample batches without replacement, clip each network's gradient norm, and synchronize targets every 512 environment steps. Epsilon decays linearly from 1 to 0.05 over 80% of the run.

The test for the Double DQN target makes the online and target networks favor different actions, and checks that the target network evaluates the online network's choice. Other tests cover replay wraparound, target synchronization, reproducibility and saved predictions.

The environment appears nonstationary to each learner as the partner's policy changes. Replayed transitions can reflect an earlier partner policy, and the team reward does not isolate either action's contribution. An agent also cannot generally infer the full joint state from its local vector.
