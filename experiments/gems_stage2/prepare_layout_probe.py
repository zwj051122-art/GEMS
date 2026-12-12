"""Instrument cuPDLPx v0.4.1 in a separate source checkout."""

import argparse
from pathlib import Path
import shutil


def replace_once(text, current, replacement):
    if text.count(current) != 1:
        raise ValueError(f"Unexpected upstream source at {current!r}")
    return text.replace(current, replacement)


def prepare(source):
    target = source / "src" / "spmv_backend.cu"
    text = target.read_text()
    text = replace_once(text, '#include "utils.h"', '#include "utils.h"\n#include <cstdlib>\n#include <cstring>\nstruct GemsLayout;')
    text = replace_once(text, "    void *atx_plan;", "    void *atx_plan;\n    GemsLayout *gems_ax, *gems_atx;")
    text = replace_once(text, "void *cupdlpx_spmv_ctx_create(", '#include "layout_override.inc"\n\nvoid *cupdlpx_spmv_ctx_create(')
    text = replace_once(text, "    return (void *)ctx;", (
        "    ctx->gems_ax = gems_layout(sparse_handle, A, ax_x_init, ax_y_init);\n"
        "    ctx->gems_atx = gems_layout(sparse_handle, AT, atx_x_init, atx_y_init);\n"
        "    return (void *)ctx;"
    ))
    text = replace_once(text, "    cupdlpx_spmv_release(ctx->ax_descr", (
        "    gems_destroy(ctx->gems_ax);\n    gems_destroy(ctx->gems_atx);\n"
        "    cupdlpx_spmv_release(ctx->ax_descr"
    ))
    for orig, attr in (("vec_ax_x", "gems_ax"), ("vec_atx_x", "gems_atx")):
        line = f"    CUSPARSE_CHECK(cusparseDnVecSetValues(ctx->{orig}"
        text = replace_once(text, line,
                            f"    if (ctx->{attr}) return gems_execute(sparse_handle, ctx->{attr}, x, y);\n{line}")
    shutil.copyfile(Path(__file__).with_name("layout_override.inc"), target.with_name("layout_override.inc"))
    target.write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    prepare(parser.parse_args().source)
