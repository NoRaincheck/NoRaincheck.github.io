---
title: On MurmurHash and Rolling Deployments Without LaunchDarkly
date: 2026-12-19
tags: ["Python", "MurmurHash", "experimentation", "rollouts"]
---

MurmurHash is a family of fast, non-cryptographic hash functions. It is widely
used in libraries and systems, including ONNX Runtime and some SQL engines.

It is useful for producing deterministic buckets with a reasonably even
distribution for many inputs. That makes it useful for rolling deployments and
experiments when you are building a small solution yourself. It is not a
cryptographic hash, so it should not be used for security-sensitive decisions.

## High Level Idea

In Python, the approach looks like this:

```py
import mmh3

ROLLOUT_RATIO = 15

user_id = "123"
bucket = mmh3.hash(user_id, signed=False) % 100

if bucket < ROLLOUT_RATIO:
    # Use the challenger or alternative implementation.
    pass
else:
    # Use the champion implementation.
    pass
```

This approach is useful because changing `ROLLOUT_RATIO` preserves the existing
bucket assignments. If the ratio increases from 15 to 25, the users in buckets
0 through 14 remain in the rollout and users in buckets 15 through 24 join it.
The hash variant, seed, and input representation must remain unchanged for this
property to hold. If the input is a structured payload rather than a single
string, serialize it canonically before hashing.

It is important to choose the bucketing key carefully. For an experiment, the
key should identify the unit being randomized—such as a user, account, or
household—and the assignment should be consistent across requests. That means
retries and repeated inferences for the same `user_id` receive the **same**
model or logic, rather than randomly switching between alternatives. If users
can appear in very different populations, check the resulting groups for the
balance you need; a hash gives you a good allocation mechanism, not a guarantee
that every business or demographic segment will be perfectly balanced.

## Backtesting and Simulation

Another benefit is that deterministic assignment makes it easy to rerun
"what-if" experiments and estimate their impact. For example, you might run a
rollout on 1% of the data using a repeatable sample derived from a database
MurmurHash function. Reusing the same sample can reduce noise when comparing
simulations, although it does not remove other sources of bias or uncertainty.
