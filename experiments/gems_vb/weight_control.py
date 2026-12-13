"""Isolate the restart weight update while keeping scaling and restart tests."""

import argparse
from pathlib import Path

from instrument import replace


def patch(source):
    solver=source/"src/solver.cu"
    code=solver.read_text()
    anchor="    if (primal_dist > 1e-16 && dual_dist > 1e-16 && primal_dist < 1e12 && dual_dist < 1e12 && ratio_infeas > 1e-8 &&"
    code=replace(code,anchor,'''    const char *weight_control = std::getenv("GEMS_VB_WEIGHT_CONTROL");
    const bool fixed = weight_control && std::string(weight_control) == "fixed_one";
    if (fixed)
        state->primal_weight = 1.0;
    else
'''+anchor)
    anchor="    double primal_dual_residual_gap = fabs(log10(state->relative_dual_residual / state->relative_primal_residual));"
    code=replace(code,anchor,'''    if (weight_control && std::string(weight_control) == "clamp_1e2")
        state->primal_weight = fmax(1e-2, fmin(1e2, state->primal_weight));
'''+anchor)
    solver.write_text(code)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    patch(ap.parse_args().source)
