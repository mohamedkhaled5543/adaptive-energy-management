# Final Phase 2 limitations

## Physical and operational scope

The benchmark covers one household, one seasonal split, and three training seeds. Real-data profiles provide hourly PV, demand, prices and carbon signals. Outages are synthetic, use the same evening schedule during training augmentation and holdout testing, and are evaluated at only three initial SOC levels. A policy that performs well here has not been tested on unseen households, random outage duration or timing, or actual inverter hardware. No results establish statistically significant differences across algorithms.

Grid availability is an observed physical constraint. During islanding, the action adapter disables both exchange permissions and preserves PV. The grid actor still emits a discrete choice, but those choices intentionally have no physical effect while the utility connection is down. The battery action is effective within SOC, charge/discharge power, local PV surplus, and the remaining household deficit. The five battery action levels are coarse. A proposed action can be clipped or yield zero dispatch.

The fixed round-trip efficiency and linear throughput wear model are engineering assumptions. The AC-coupled storage ledger attributes mixed discharge proportionally and leaves reset inventory unknown. It gives no local-renewable credit to grid or unknown-origin energy. Wear cost sensitivity is calculated on the same dispatched trajectories under two accounting conventions.

## Training and interpretation

The battery's €0.12 terminal inventory settlement values deliverable AC energy remaining at a finite episode boundary. It limits incentives to spend the opening inventory and can also encourage holding energy near termination. In an ordinary connected hour at the modeled flat €0.2986/kWh benchmark price, one grid kWh charged for inventory alone costs more than the at-most €0.108 of terminal credit after 90% round-trip efficiency, before adding emissions. A 1 kWh discharge from inventory forgoes €0.12 in terminal credit and incurs roughly €0.093 in capacity-loss wear before energy or reliability benefits, so weak cycling can reflect objective economics. Low prices, prior PV and outage reliability alter the tradeoff. The terminal term is applied once, separate from physical fade and operating cost. The experiment holds the whole reward unchanged.

The optimization jointly changes MAPPO learning rate, entropy coefficient, rollout size, the training budget, and outage authority relative to the prior experiment. Old-policy replay on the new mode controls evaluation conditions, while leaving old training experience unchanged. The difference does not identify the contribution of any individual hyperparameter or establish superiority across all conditions. Validation selection is based on the mean of connected and outage validation reward per hour. Held-out outcomes are descriptive only.

A negative reward reflects the signed shared objective. A negative operating bill means export revenue exceeded import charges. The cash bill omits battery wear, emissions, service interruptions, and the terminal inventory term, so a high export credit can co-occur with poor reliability. Idle under agent mode has no battery dispatch. Automatic backup is reported as a separate rule-based reference with its own battery authority, and is not pooled with the primary three controllers.

The seasonal split is held fixed across every evaluated scenario. The chronological test scenario is used by an alternate training protocol and overlaps days used in the seasonal training or validation data. Evaluating it as held-out here would compromise the comparison. All compatible configured seasonal variants are included, along with the two alternate outage-SOC variants.
