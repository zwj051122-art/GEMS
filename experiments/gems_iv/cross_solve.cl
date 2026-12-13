#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define WG 128

static inline double dot_row(__global const int* ptr, __global const int* idx,
                             __global const double* data, __local const double* x, int row) {
    double result = 0.0;
    for (int j = ptr[row]; j < ptr[row+1]; ++j) result += data[j] * x[idx[j]];
    return result;
}

__kernel void pdhg(__global const int* ptr, __global const int* idx, __global const double* data,
                   __global const int* tptr, __global const int* tidx, __global const double* tdata,
                   __global const double* cost, __global const double* lower, __global const double* upper,
                   __global const double* row_lower, __global const double* row_upper,
                   __global double* x_out, __global double* y_out,
                   int rows, int cols, int steps, double tau) {
    __local double x[WG], y[WG], extrapolated[WG];
    int i = get_local_id(0);
    if (i < cols) x[i] = x_out[i];
    if (i < rows) y[i] = y_out[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 0; k < steps; ++k) {
        if (i < cols) {
            double next = clamp(x[i] - tau * (cost[i] + dot_row(tptr, tidx, tdata, y, i)), lower[i], upper[i]);
            extrapolated[i] = 2.0 * next - x[i];
            x[i] = next;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (i < rows) {
            double next = y[i] + tau * dot_row(ptr, idx, data, extrapolated, i);
            y[i] = next - tau * clamp(next / tau, row_lower[i], row_upper[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < cols) x_out[i] = x[i];
    if (i < rows) y_out[i] = y[i];
}
