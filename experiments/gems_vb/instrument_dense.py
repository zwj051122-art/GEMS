"""Capture each proximal iterate without changing the GPU graph's check cadence."""

import argparse
from pathlib import Path

from instrument import replace


DENSE = r'''
static thread_local double *vb_dense_x = nullptr, *vb_dense_y = nullptr;
class GemsVBWindow {
    FILE *file = nullptr;
    const size_t n, m, width;
    std::vector<double> x, y;
public:
    GemsVBWindow(pdhg_solver_state_t *s, size_t interval): n(s->num_variables), m(s->num_constraints), width(interval) {
        const char *path = std::getenv("GEMS_VB_DENSE");
        if (!path) return;
        file = std::fopen(path, "wb");
        if (!file) throw std::runtime_error("Cannot open dense trajectory");
        CUDA_CHECK(cudaMalloc(&vb_dense_x, n*width*sizeof(double)));
        CUDA_CHECK(cudaMalloc(&vb_dense_y, m*width*sizeof(double)));
        x.resize(n*width); y.resize(m*width);
    }
    ~GemsVBWindow() {
        if (!file) return;
        cudaFree(vb_dense_x); cudaFree(vb_dense_y);
        vb_dense_x = nullptr; vb_dense_y = nullptr;
        std::fclose(file);
    }
    void major(pdhg_solver_state_t *s, size_t k) {
        if (!file) return;
        CUDA_CHECK(cudaMemcpyAsync(vb_dense_x+n*(k-1), s->pdhg_primal_solution, n*sizeof(double), cudaMemcpyDeviceToDevice, s->stream));
        CUDA_CHECK(cudaMemcpyAsync(vb_dense_y+m*(k-1), s->pdhg_dual_solution, m*sizeof(double), cudaMemcpyDeviceToDevice, s->stream));
    }
    void flush() {
        if (!file) return;
        CUDA_CHECK(cudaMemcpy(x.data(), vb_dense_x, x.size()*sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y.data(), vb_dense_y, y.size()*sizeof(double), cudaMemcpyDeviceToHost));
        if (std::fwrite(x.data(), sizeof(double), x.size(), file) != x.size() ||
            std::fwrite(y.data(), sizeof(double), y.size(), file) != y.size())
            throw std::runtime_error("Cannot write dense trajectory");
    }
};
'''


def patch(source):
    file=source/"src/solver.cu"
    code=file.read_text()
    anchor='#include "spectral_hooks.inc"'
    code=replace(code,anchor,anchor+"\n"+DENSE)
    for direction,name,projected in (("primal","x","temp_proj"),("dual","y","(temp - temp_proj) * step_size")):
        kernel=f"compute_next_{direction}_solution_kernel"
        marker=f"__global__ void {kernel}("
        if code.count(marker)!=2:
            raise ValueError(f"Unexpected declaration count for {kernel}")
        code=code.replace(marker,marker+"double *__restrict__ vb_slot, ")
        start=code.rindex(marker)
        end=code.index(f"__global__ void compute_next_{direction}_solution_major_kernel",start)
        body=code[start:end]
        candidate="        double reflected = "
        body=replace(body,candidate,f"        if (vb_slot) vb_slot[i] = {projected};\n"+candidate)
        code=code[:start]+body+code[end:]
        anchor=f"{kernel}<<<state->num_blocks_{direction}, THREADS_PER_BLOCK, 0, state->stream>>>("
        size="num_variables" if direction=="primal" else "num_constraints"
        code=replace(code,anchor,anchor+f"\n            vb_dense_{name} ? vb_dense_{name} + (k_offset-1)*state->{size} : nullptr,")
    anchor="    GemsVBTrace trace(state);"
    code=replace(code,anchor,anchor+"\n    GemsVBWindow window(state, params->termination_evaluation_frequency);")
    anchor="        compute_next_dual_solution(state, 1, params->reflection_coefficient, true);"
    code=replace(code,anchor,anchor+"\n        window.major(state, 1);")
    anchor="                state, params->termination_evaluation_frequency, params->reflection_coefficient, true);\n\n            // termination"
    code=replace(code,anchor,anchor.replace("\n\n", "\n            window.major(state, params->termination_evaluation_frequency);\n\n"))
    anchor="        trace.sample(state);"
    code=replace(code,anchor,anchor+"\n        window.flush();")
    file.write_text(code)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    patch(ap.parse_args().source)
