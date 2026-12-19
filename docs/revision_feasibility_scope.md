# Feasibility statement for the revision

Fix a source bank, query clock, availability delay and receiver reconstruction.
All model seeds use one common source-selection schedule. At query k, let b_k
be the maximum number of seeds that could pass the physical and freshness
checks using any allowed common source state. Ignoring consistency across
queries enlarges the schedule family, so any actual common schedule has at
most B = sum_k b_k passing seed-query pairs.

For N queries and observability requirement gamma, each seed must retain at
least M = ceil(gamma N) observable queries. Its joint satisfaction is its
observable pass count divided by its observable-query count. The mean over
m seeds is therefore at most B/(m M), capped at one. This permits distinct
missing-query masks across seeds. No favorable missing-query selection can
invalidate this upper bound. The relaxation can be loose.

For current global services, a passing state must meet the service age limit.
Enumerating all source states available by the query and fresh enough for that
limit therefore needs no auxiliary age cap. The revised implementation handles
aligned or asynchronous queries and explicit processing plus network latency.
It covers arbitrary schedules in this held-state class, not just fixed rates
or the block-rate optimizer. The work-area position task can use the same bound
without a heading check. A burst-failure requirement only restricts feasibility
further, so a satisfaction infeasibility certificate remains sufficient.

For local relative-motion services, the old implementation additionally limits
the age of the earlier endpoint. Their old certificates apply only to schedules
respecting that limit. They must be described as bounded-age certificates.
The block-rate optimizer satisfies that restriction only when its maximum held
age, including latency, is no greater than the declared cap. Other schedules
must be checked explicitly. A fresh final endpoint does not establish that the
earlier endpoint was fresh.

The MILP's optimality is a separate statement: a verified optimal status proves
minimum transmission cost within the specified block-rate family. Solver
infeasibility excludes that family. It does not by itself exclude arbitrary
native-clock policies, prediction, different source estimators or different
application contracts. Those distinctions must accompany the numerical counts.
