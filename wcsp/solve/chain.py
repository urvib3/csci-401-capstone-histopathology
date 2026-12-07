# Run several solvers one after another, each starting from the previous
# result, e.g. fast ICM over the whole grid, then toulbar2 on small tiles.

import time

from .base import SolveResult
from .instrumentation import solver_scope


class ChainSolver:
    def __init__(self, stages):
        if not stages:
            raise ValueError("a solver chain needs at least one stage.")
        self.stages = stages

    def prepare(self, sample, prediction):
        for stage in self.stages:
            if hasattr(stage, "prepare"):
                stage.prepare(sample, prediction)

    def solve(self, problem, init):
        start = time.perf_counter()
        labels, trace, result, stages = init, [], None, []
        for i, stage in enumerate(self.stages):
            with solver_scope(stage=i):
                result = stage.solve(problem, labels)
            labels = result.labels
            stages.append({"stage": i, "stats": result.stats})
            trace.extend({**(t if isinstance(t, dict) else {"energy": t}), "stage": i}
                         for t in result.trace)
        return SolveResult(labels, result.energy, time.perf_counter() - start,
                           lower_bound=result.lower_bound, trace=trace,
                           stats={"solver": "chain", "stages": stages})
