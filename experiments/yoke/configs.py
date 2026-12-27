"""E2 configurations (experiments.md §2.2)."""

from experiments.common.cuboid import Cuboid

P = 1e-3
#: d = 5 was sampled with the streaming decoder and the published two-decode baseline, the others with
#: the faster `tower` method. Both give the exact gap; see `cuboid.TowerPipeline`.
MAIN = {d: Cuboid("yoke", d, P, 10 * d, 200 + d, n, m) for d, n, m in (
    (5, 500_000, "stream"), (7, 500_000, "tower"), (9, 100_000, "tower"), (11, 50_000, "tower"),
    (13, 20_000, "tower"))}
SHORT = {d: Cuboid("yoke", d, P, d, 300 + d, n, "stream") for d, n in ((5, 2_000_000), (7, 1_000_000), (9, 500_000))}
