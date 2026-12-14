# Multi-Agent Proximal Policy Optimization

The Battery and Grid policies are separate two-hidden-layer categorical actors. The critic predicts the common value from the combined causal state. At deployment, each actor uses only its own vector and selects the largest logit.

Rollouts store both sampled action IDs and their behavior log probabilities, the centralized value estimate, the shared reward and a terminal flag. With terminal mask $m_t = 1 - d_t$, one-step TD residual is $\delta_t = r_t + \gamma m_t V(s_{t+1}) - V(s_t)$ and GAE uses $A_t = \delta_t + \gamma\lambda m_t A_{t+1}$. A rollout cut bootstraps from the latest critic unless it coincides with a true terminal. Advantages are normalized once per rollout. The value regression target uses the original, unnormalized advantages plus stored values.

The shared normalized advantage is used in each actor's PPO loss. Each actor uses its own probability ratio $\rho^i_t = \exp(\log\pi_i(a_t^i|o_t^i) - \log\pi_{i,\text{old}}(a_t^i|o_t^i))$. The objective averages the two clipped surrogates $\min(\rho^i_t A_t, \operatorname{clip}(\rho^i_t, 1-\epsilon, 1+\epsilon) A_t)$. Updates minimize its negative plus weighted critic MSE minus mean actor entropy. Adam updates each shuffled minibatch in four epochs and clips the global gradient norm to 0.5.

The tests check GAE with bootstrapping and terminal boundaries, clipped loss values and gradients, finite optimizer updates for both actors and the critic, and action-score agreement after checkpoint loading.
