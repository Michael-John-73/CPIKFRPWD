"""Y03-registered author-variance penalty for H4's continuous and permutation conditions."""
from __future__ import annotations

import math

from . import calibration as CAL, contracts as C, gpu, precision as PR


def apply(fit: dict, events, authors: list[str], penalty: float) -> dict:
    """Reoptimize C+ and its permutation with the same penalty and fixed B."""
    C.require(math.isfinite(penalty) and penalty > 0, "The author-variance penalty must be positive and finite")
    torch = gpu.require_cuda()
    index = PR.build_cluster_index(authors, events)
    priors, cols = fit["priors"], fit["columns"]
    models, blocks, keys = priors.shape
    problems = models * blocks
    names = CAL.COLUMN_NAMES["C+"]
    residuals = index.group_counts.double() - index.sizes[:, None] * cols["full_e"]
    target = (-2.0 / keys) * (fit["q"][:, 0].reshape(problems, keys) @ residuals.T)
    penalty_weight = penalty / (index.n_rows * float(C.ALPHA) ** 2)
    omega = torch.cat((fit["omega"], torch.full((index.n_authors,), penalty_weight, dtype=torch.float64, device="cuda")))
    y = torch.cat((fit["target_rows"].expand(problems, -1), target), dim=1)
    solutions = []
    diagnostics = dict(fit["diagnostics"])
    for condition, permute in (("C+", False), ("perm", True)):
        tail = torch.roll(cols["full_t"], 1) if permute else cols["full_t"]
        full = torch.stack((priors, cols["full_e"].expand_as(priors), cols["full_g"].expand_as(priors), tail.expand_as(priors)), dim=-1)
        variance_rows = (-2.0 / keys) * torch.einsum("gk,pki->pgi", residuals, full.view(problems, keys, len(names)))
        design = CAL._design(priors, cols, names, permute_t=permute)
        solved = CAL.fit_simplex(torch.cat((design, variance_rows), dim=1), y, omega)
        diagnostics[condition] = CAL._diagnostic(solved, models, blocks, len(names))
        solutions.append(CAL._final(priors, cols, solved["w"].view(models, blocks, len(names)), names, permute_t=permute))
    (wc, qc), (wp, qp) = solutions
    return {**fit, "q": torch.stack((fit["q"][:, 0], qc), dim=1),
            "weights": torch.stack((fit["weights"][:, 0], wc), dim=1), "q_perm": qp, "weights_perm": wp,
            "diagnostics": diagnostics, "author_event_counts": index.group_counts.to(torch.int64),
            "author_image_counts": index.sizes}
