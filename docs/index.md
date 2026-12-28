# MicroTriad

MicroTriad reads a microbial abundance table and the environmental data of the
same samples. It returns an association network in which every edge has a
class, and the analyses that a network needs in order to be read: diversity,
differential abundance, modules, niche curves, prediction and function.

Each edge is estimated in three networks on the same subsamples: marginal,
conditioned on the measured environment, and conditioned on the environment
and on latent factors. Comparing them gives the class:

| Class | Rule (thresholds 0.8 and 0.3) |
|---|---|
| `conditional` | Selected in ≥ 80% of the subsamples of the final network (including pairs absent before adjustment, `masked = true`) |
| `environment_mediated` | Selected in ≤ 30% once the environment is accounted for |
| `latent_mediated` | Above 30% with the environment alone, ≤ 30% once latent factors are also removed |
| `indeterminate` | Between 30% and 80% in the final network, and above 30% with the environment alone |

These are always **associations**, never interactions or causes. Read
`conditional` as an upper bound: environmental effects that were not measured
also end up there.

## Where to start

- [Install](guide/install.md) and [run a first project](guide/usage.md).
- [Configuration](guide/configuration.md): every option of `config.yaml`.
- [Analyses](guide/analyses.md): what each analysis does and when to trust it.
- [Results folder](guide/outputs.md): every file a run writes.
- [Messages](codes.md): every error and notice code.
- [Decisions](decisions.md): where and why MicroTriad departs from its
  specification, with the simulations behind each choice.
