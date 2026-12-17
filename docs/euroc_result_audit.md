# EuRoC result audit for the IoT-J revision

## Locked result

The transferred `euroc_review.tar.gz` contains a complete 18/18-task audit
with independent trajectory replays, a complete evidence manifest, and four
CSV artifacts whose SHA-256 hashes match that manifest. The table has 7,776
seed-level rows and 2,592 flight-aggregated rows. All rows are observable,
but every one is unqualified under the predeclared 95% joint-satisfaction
requirement. The delivery ledger therefore labels every comparison persistent
under the tested ideal; excluding V1_01 does not change that conclusion.
The largest joint-satisfaction fraction in any reported setting is 0.591.
Do not describe this bank as demonstrating successful EuRoC qualification or
delivery remediation.

For the primary slice (trained correction, hold receiver, aligned queries,
zero added availability, zero reference shift), averaged across the six
flights, the degraded / practical / ideal joint pass fractions are:

| Service | Degraded | Practical | Ideal |
| --- | ---: | ---: | ---: |
| Local 1 s | 0.000 | 0.010 | 0.051 |
| Local 5 s | 0.011 | 0.150 | 0.219 |
| Global pose | 0.022 | 0.121 | 0.147 |

Ideal delivery raises joint satisfaction over degraded delivery in 17 of 18
flight-service combinations, but that is a within-flight descriptive result,
not 17 independent successes or a qualification transition. Training the
increment correction is not a reliable improvement over the uncorrected
source: it raises / ties / lowers joint satisfaction in 27 / 11 / 16 of the
54 primary-slice flight-service-delivery comparisons. The source estimator
is not the paper's claimed contribution.

## Why even ideal delivery fails

The locked `ideal` point removes **network** delay and keeps all 10-Hz source
states; it does not make source computation instantaneous. Preparation recorded
stereo-frontend durations on a Windows CPU. The bank separately measured GRU
inference on Falcon's GPU. The availability model places both stages in serial
workers and floors each frontend task at 100 ms, exactly the 10-Hz source
period. Any longer frontend task accumulates backlog. On the locally available
uncorrected source, median source-ready age across the six flights is
0.194--0.465 s and end-of-flight ready age is 0.514--0.904 s. The 0.2-s
local-1-s age requirement is consequently hard to meet even without a network.
This is a cross-machine **modeled** latency, not a measured deployed pipeline.

`python -m scripts.diagnose_euroc_timing --output
results/euroc_timing_diagnostic_baseline` reruns the uncorrected source over
the same prepared six flights, evaluator and locked contracts. The exploratory
timing variants change only state availability, not the estimated poses or
requirements. Under ideal network delivery, mean joint satisfaction over
18 flight-service cases is 0.132 with the locked 100-ms floor, 0.436 using
measured serial frontend times without that floor, and 0.672 if states are
hypothetically available at measurement time. The last variant is a diagnostic
upper bound, **not** a deployable causal latency result. Without the floor,
one of 18 baseline cases meets the aggregate contract and none meets the
0.5-s burst limit; at immediate source availability, five meet the aggregate
contract and one meets the burst limit. These exploratory baseline counts
must not be substituted for the locked trained-bank findings.

The trained-source diagnostic was completed on the audited Falcon bank and
transferred as `euroc_timing_diagnostic_review.tar.gz`. Its 486 rows cover
six flights, three seeds, three services, three delivery conditions and three
timing models. The CSV hash matches its manifest. Flight-level decisions below
average the three seeds for joint satisfaction and use the worst seed for the
0.5-s failure-episode limit, matching the locked evaluator:

| Source availability | Mean joint satisfaction, ideal delivery | Ideal aggregate qualifications | Ideal qualifications with burst limit |
| --- | ---: | ---: | ---: |
| Locked serial 100-ms floor | 0.139 | 0/18 | 0/18 |
| Measured serial frontend, no floor | 0.439 | 2/18 | 1/18 |
| Immediate-source upper bound | 0.695 | 8/18 | 1/18 |

With no floor, only V1_01_easy and V2_01_easy qualify for the local-5-s
service under ideal network delivery. Only V1_01_easy also meets the burst
limit. Neither qualifies at the practical or degraded delivery point, so
these are two exploratory aggregate delivery-remediable comparisons and one
burst-constrained comparison. No global-pose case qualifies in any timing
variant. The immediate-source variant is an impossible zero-computation-delay
upper bound. Although eight of its 18 ideal cases clear the aggregate
requirement, seven of those still violate the 0.5-s burst limit. It cannot
be used as a deployment result.

To reproduce the trained diagnostic on Falcon, run:

```bash
python -m scripts.diagnose_euroc_timing \
  --prepared results/euroc_prepared_aligned \
  --bank results/euroc_loso_slurm \
  --output results/euroc_timing_diagnostic_trained
```

The script requires the complete source bank, refuses an incomplete audit,
and leaves the original bank and evidence unchanged. Neither transfer archive
contains the source trajectories required to rerun this diagnostic locally.

## Revision decision

This completed EuRoC experiment supports a **negative** but useful observation:
the framework distinguishes observable failure from qualification and shows
that improving network delivery need not overcome source-stage delay or
physical error on a second platform. It does not yet provide the positive,
cross-platform qualification/recovery demonstration that would most directly
answer a generality objection. Do not relax the predeclared thresholds after
seeing these outcomes and then present them as confirmatory.

For stronger EuRoC evidence, evaluate an independently implemented causal
visual-inertial source such as [OpenVINS](https://docs.openvins.com/gs-tutorial.html)
with its [EuRoC configuration](https://github.com/rpng/open_vins/tree/master/config/euroc_mav).
Its source trajectory must be produced from camera/IMU data without reading
post-initial reference values. Record actual state publication times, or use
one clearly declared, sustainable availability model. Audit frame alignment,
initialization, reference independence, missing estimates, and whole-flight
results before replaying the same frozen service contracts and paired delivery
conditions. There is no reason to retrain i2Nav's model or claim weight transfer.
If that source cannot be produced and audited in time, retain the existing
UGV01 position-only evidence as the bounded second-platform example and state
the EuRoC negative result separately rather than treating either as full
cross-platform validation of all services.
