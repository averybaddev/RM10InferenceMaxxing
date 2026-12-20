// Tuned Adreno 830 OpenCL DRAM bandwidth & Q4_0 GEMV microbenchmark.
// Compares strided vs contiguous unrolled buffer reads vs image1d_buffer_t reads,
// plus realistic Q4_0 GEMV (4x 9728x2560 matrices > L2/SLC) to find Adreno 830's
// true decode bandwidth ceiling.
//
// Usage: clbw_tune [--mb 512] [--reps 7]
#include "rm10.h"
#include <dlfcn.h>

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong, cl_bitfield, cl_device_type, cl_mem_flags;
typedef struct _cl *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue, *cl_mem,
    *cl_program, *cl_kernel, *cl_event;

typedef struct { cl_uint image_channel_order; cl_uint image_channel_data_type; } cl_image_format;
typedef struct {
  cl_uint image_type;
  size_t image_width, image_height, image_depth, image_array_size;
  size_t image_row_pitch, image_slice_pitch;
  cl_uint num_mip_levels, num_samples;
  cl_mem buffer;
} cl_image_desc;

#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_MEM_READ_ONLY (1 << 2)
#define CL_MEM_OBJECT_IMAGE1D_BUFFER 0x10F6
#define CL_RGBA 0x10B5
#define CL_UNSIGNED_INT32 0x10DC
#define CL_FLOAT 0x10DE
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_DEVICE_MAX_WORK_GROUP_SIZE 0x1004
#define CL_DEVICE_IMAGE_MAX_BUFFER_SIZE 0x1040
#define CL_DEVICE_EXTENSIONS 0x1030
#define CL_PROGRAM_BUILD_LOG 0x1183

#define FN(ret, name, args) static ret(*name) args;
FN(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id *, cl_uint *))
FN(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *))
FN(cl_int, clGetDeviceInfo, (cl_device_id, cl_uint, size_t, void *, size_t *))
FN(cl_context, clCreateContext, (const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *))
FN(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_bitfield, cl_int *))
FN(cl_mem, clCreateBuffer, (cl_context, cl_mem_flags, size_t, void *, cl_int *))
FN(cl_mem, clCreateImage, (cl_context, cl_mem_flags, const cl_image_format *, const cl_image_desc *, void *, cl_int *))
FN(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char **, const size_t *, cl_int *))
FN(cl_int, clBuildProgram, (cl_program, cl_uint, const cl_device_id *, const char *, void *, void *))
FN(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_uint, size_t, void *, size_t *))
FN(cl_kernel, clCreateKernel, (cl_program, const char *, cl_int *))
FN(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void *))
FN(cl_int, clEnqueueNDRangeKernel, (cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                    const size_t *, cl_uint, const cl_event *, cl_event *))
FN(cl_int, clFinish, (cl_command_queue))
FN(cl_int, clReleaseMemObject, (cl_mem))

static const char *SRC =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
    "__kernel void fill(__global uint4 *d, uint n, uint v) {\n"
    "  uint g = get_global_id(0), G = get_global_size(0);\n"
    "  for (uint i = g; i < n; i += G) d[i] = (uint4)(v ^ i, i + 1u, v + g, i * 3u);\n"
    "}\n"
    // 1. Original strided read
    "__kernel void rd_strided(__global const uint4 *s, __global uint4 *o, uint n) {\n"
    "  uint g = get_global_id(0), G = get_global_size(0); uint4 a = 0;\n"
    "  for (uint i = g; i < n; i += G) a ^= s[i];\n"
    "  if (a.x == 0x12345678u && a.y == 7u) o[g] = a;\n"
    "}\n"
    // 2. Workgroup-contiguous coalesced uint4, 4x unrolled
    "__kernel void rd_contig4(__global const uint4 *s, __global uint4 *o, uint n) {\n"
    "  uint wg = get_group_id(0), ng = get_num_groups(0);\n"
    "  uint lid = get_local_id(0), lsz = get_local_size(0);\n"
    "  uint chunk = (n + ng - 1) / ng;\n"
    "  uint base = wg * chunk, end = min(base + chunk, n);\n"
    "  uint step = lsz * 4;\n"
    "  uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
    "  uint i = base + lid;\n"
    "  for (; i + lsz * 3 < end; i += step) {\n"
    "    a0 ^= s[i]; a1 ^= s[i + lsz]; a2 ^= s[i + lsz*2]; a3 ^= s[i + lsz*3];\n"
    "  }\n"
    "  for (; i < end; i += lsz) a0 ^= s[i];\n"
    "  uint4 a = (a0 ^ a1) ^ (a2 ^ a3);\n"
    "  if (a.x == 0x12345678u && a.y == 7u) o[get_global_id(0)] = a;\n"
    "}\n"
    // 3. Workgroup-contiguous coalesced uint4, 8x unrolled
    "__kernel void rd_contig8(__global const uint4 *s, __global uint4 *o, uint n) {\n"
    "  uint wg = get_group_id(0), ng = get_num_groups(0);\n"
    "  uint lid = get_local_id(0), lsz = get_local_size(0);\n"
    "  uint chunk = (n + ng - 1) / ng;\n"
    "  uint base = wg * chunk, end = min(base + chunk, n);\n"
    "  uint step = lsz * 8;\n"
    "  uint4 a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;\n"
    "  uint i = base + lid;\n"
    "  for (; i + lsz * 7 < end; i += step) {\n"
    "    a0^=s[i]; a1^=s[i+lsz]; a2^=s[i+lsz*2]; a3^=s[i+lsz*3];\n"
    "    a4^=s[i+lsz*4]; a5^=s[i+lsz*5]; a6^=s[i+lsz*6]; a7^=s[i+lsz*7];\n"
    "  }\n"
    "  for (; i < end; i += lsz) a0 ^= s[i];\n"
    "  uint4 a = ((a0^a1)^(a2^a3)) ^ ((a4^a5)^(a6^a7));\n"
    "  if (a.x == 0x12345678u && a.y == 7u) o[get_global_id(0)] = a;\n"
    "}\n"
    // 4. Image1D buffer texture read path (Adreno TP/UCHE), 4x unrolled
    "__kernel void rd_img4(__read_only image1d_buffer_t img, __global uint4 *o, uint n) {\n"
    "  uint wg = get_group_id(0), ng = get_num_groups(0);\n"
    "  uint lid = get_local_id(0), lsz = get_local_size(0);\n"
    "  uint chunk = (n + ng - 1) / ng;\n"
    "  uint base = wg * chunk, end = min(base + chunk, n);\n"
    "  uint step = lsz * 4;\n"
    "  uint4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;\n"
    "  int i = (int)(base + lid), e = (int)end, ls = (int)lsz;\n"
    "  for (; i + ls * 3 < e; i += (int)step) {\n"
    "    a0 ^= read_imageui(img, i);\n"
    "    a1 ^= read_imageui(img, i + ls);\n"
    "    a2 ^= read_imageui(img, i + ls*2);\n"
    "    a3 ^= read_imageui(img, i + ls*3);\n"
    "  }\n"
    "  for (; i < e; i += ls) a0 ^= read_imageui(img, i);\n"
    "  uint4 a = (a0 ^ a1) ^ (a2 ^ a3);\n"
    "  if (a.x == 0x12345678u && a.y == 7u) o[get_global_id(0)] = a;\n"
    "}\n"
    // 5. Realistic SoA Q4_0 GEMV: y[M] = W[M, K] * x[K]
    // Layout: qs[M * (K/32)] as uint4 (16 bytes = 32 nibbles per block), d[M * (K/32)] as half.
    // 64 threads per subgroup/workgroup compute 4 rows (16 threads per row? Or 64 threads across K=2560 -> 80 blocks/row).
    // Here: 1 workgroup of 64 threads computes 4 rows (each thread handles blocks tid, tid+64 ... wait: K/32 = 80 blocks).
    // Even cleaner: 1 workgroup = 64 threads (1 Adreno wave), 16 threads along K (each reads 5 blocks = 160 elems),
    // 4 rows in parallel per wave, coalesced when qs is stored in [row_tile4, block_k, r0..r3] or [block_k, row]!
    // Coalesced layout: qs[(k_blk * M + row)] is 16 bytes (uint4), d[(k_blk * M + row)] is half!
    // Then 64 threads reading 64 consecutive rows at the same k_blk do 100% coalesced 1024-byte transactions,
    // AND every thread reads the EXACT SAME x[k_blk*32..+31] (broadcast from L1/constant cache)!
    "__kernel void gemv_q40_colmajor(\n"
    "    __global const uint4 *qs, __global const half *ds,\n"
    "    __global const float4 *x, __global float *y,\n"
    "    uint M, uint n_blk) {\n"
    "  uint row = get_global_id(0);\n"
    "  if (row >= M) return;\n"
    "  float acc = 0.0f;\n"
    "  for (uint b = 0; b < n_blk; ++b) {\n"
    "    uint idx = b * M + row;\n"
    "    uint4 q = qs[idx];\n"
    "    float sc = (float)ds[idx];\n"
    "    uint xb = b * 8;\n"
    "    float s = 0.0f;\n"
    "    // Low nibbles (0..15) and high nibbles (16..31) packed in uint4\n"
    "    #define UNPACK_DOT(u, o_lo, o_hi) do { \\\n"
    "      float4 xlo = x[xb + o_lo], xhi = x[xb + o_hi]; \\\n"
    "      float4 qlo = (float4)((int)(u & 15u)-8, (int)((u>>8)&15u)-8, (int)((u>>16)&15u)-8, (int)((u>>24)&15u)-8); \\\n"
    "      float4 qhi = (float4)((int)((u>>4)&15u)-8, (int)((u>>12)&15u)-8, (int)((u>>20)&15u)-8, (int)((u>>28)&15u)-8); \\\n"
    "      s += dot(qlo, xlo) + dot(qhi, xhi); \\\n"
    "    } while (0)\n"
    "    UNPACK_DOT(q.x, 0, 4);\n"
    "    UNPACK_DOT(q.y, 1, 5);\n"
    "    UNPACK_DOT(q.z, 2, 6);\n"
    "    UNPACK_DOT(q.w, 3, 7);\n"
    "    #undef UNPACK_DOT\n"
    "    acc += sc * s;\n"
    "  }\n"
    "  y[row] = acc;\n"
    "}\n"
    // 6. Same Q4_0 GEMV reading qs via image1d_buffer_t (Adreno texture path)
    "__kernel void gemv_q40_img(\n"
    "    __read_only image1d_buffer_t qs_img, __global const half *ds,\n"
    "    __global const float4 *x, __global float *y,\n"
    "    uint M, uint n_blk) {\n"
    "  uint row = get_global_id(0);\n"
    "  if (row >= M) return;\n"
    "  float acc = 0.0f;\n"
    "  for (uint b = 0; b < n_blk; ++b) {\n"
    "    int idx = (int)(b * M + row);\n"
    "    uint4 q = read_imageui(qs_img, idx);\n"
    "    float sc = (float)ds[idx];\n"
    "    uint xb = b * 8;\n"
    "    float s = 0.0f;\n"
    "    #define UNPACK_DOT(u, o_lo, o_hi) do { \\\n"
    "      float4 xlo = x[xb + o_lo], xhi = x[xb + o_hi]; \\\n"
    "      float4 qlo = (float4)((int)(u & 15u)-8, (int)((u>>8)&15u)-8, (int)((u>>16)&15u)-8, (int)((u>>24)&15u)-8); \\\n"
    "      float4 qhi = (float4)((int)((u>>4)&15u)-8, (int)((u>>12)&15u)-8, (int)((u>>20)&15u)-8, (int)((u>>28)&15u)-8); \\\n"
    "      s += dot(qlo, xlo) + dot(qhi, xhi); \\\n"
    "    } while (0)\n"
    "    UNPACK_DOT(q.x, 0, 4);\n"
    "    UNPACK_DOT(q.y, 1, 5);\n"
    "    UNPACK_DOT(q.z, 2, 6);\n"
    "    UNPACK_DOT(q.w, 3, 7);\n"
    "    #undef UNPACK_DOT\n"
    "    acc += sc * s;\n"
    "  }\n"
    "  y[row] = acc;\n"
    "}\n";

#define CK(x) do { cl_int e_ = (x); if (e_) { fprintf(stderr, "%s -> %d\n", #x, e_); exit(1); } } while (0)

static void *load_cl(void) {
  const char *paths[] = {"/vendor/lib64/libOpenCL.so", "/system/vendor/lib64/libOpenCL.so"};
  for (int i = 0; i < 2; i++) { void *h = dlopen(paths[i], RTLD_NOW); if (h) return h; }
  fprintf(stderr, "dlopen libOpenCL failed: %s\n", dlerror());
  exit(1);
}

static void bench_rd(const char *label, cl_command_queue q, cl_kernel k,
                     size_t global, size_t local, size_t bytes, int reps) {
  double g[64], best = 0;
  // 1 warmup
  CK(clEnqueueNDRangeKernel(q, k, 1, NULL, &global, &local, 0, NULL, NULL));
  CK(clFinish(q));
  for (int r = 0; r < reps; r++) {
    double t0 = rm10_now();
    CK(clEnqueueNDRangeKernel(q, k, 1, NULL, &global, &local, 0, NULL, NULL));
    CK(clFinish(q));
    g[r] = (double)bytes / (rm10_now() - t0) / 1e9;
    if (g[r] > best) best = g[r];
  }
  printf("  %-26s g=%-7zu l=%-4zu median=%6.2f GB/s  best=%6.2f GB/s\n",
         label, global, local, rm10_median(g, reps), best);
}

int main(int argc, char **argv) {
  size_t mb = 512;
  int reps = 7;
  for (int i = 1; i < argc - 1; i++) {
    if (!strcmp(argv[i], "--mb")) mb = atol(argv[++i]);
    else if (!strcmp(argv[i], "--reps")) reps = atoi(argv[++i]);
  }
  if (reps > 64) reps = 64;
  void *h = load_cl();
#define LD(n) n = dlsym(h, #n); if (!n) { fprintf(stderr, "missing %s\n", #n); return 1; }
  LD(clGetPlatformIDs) LD(clGetDeviceIDs) LD(clGetDeviceInfo) LD(clCreateContext)
  LD(clCreateCommandQueue) LD(clCreateBuffer) LD(clCreateImage) LD(clCreateProgramWithSource)
  LD(clBuildProgram) LD(clGetProgramBuildInfo) LD(clCreateKernel) LD(clSetKernelArg)
  LD(clEnqueueNDRangeKernel) LD(clFinish) LD(clReleaseMemObject)

  cl_platform_id plat; cl_device_id dev; cl_int err;
  CK(clGetPlatformIDs(1, &plat, NULL));
  CK(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL));
  char name[256] = {0};
  cl_uint cu = 0;
  size_t maxwg = 0, maximgbuf = 0;
  clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, NULL);
  clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL);
  clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof maxwg, &maxwg, NULL);
  clGetDeviceInfo(dev, CL_DEVICE_IMAGE_MAX_BUFFER_SIZE, sizeof maximgbuf, &maximgbuf, NULL);
  printf("Device: %s  CUs=%u  maxWG=%zu  maxImg1DBuf=%zu texels (%.1f MB)\n",
         name, cu, maxwg, maximgbuf, maximgbuf * 16.0 / (1 << 20));

  size_t bytes = mb << 20;
  cl_uint n4 = (cl_uint)(bytes / 16);
  cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CK(err);
  cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err); CK(err);
  cl_mem buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, &err); CK(err);
  cl_mem out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 262144 * 16, NULL, &err); CK(err);

  cl_program prog = clCreateProgramWithSource(ctx, 1, &SRC, NULL, &err); CK(err);
  if (clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math -cl-std=CL2.0", NULL, NULL)) {
    char log[16384] = {0};
    clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    fprintf(stderr, "build failed:\n%s\n", log);
    return 1;
  }

  cl_kernel kfill = clCreateKernel(prog, "fill", &err); CK(err);
  cl_kernel kstr  = clCreateKernel(prog, "rd_strided", &err); CK(err);
  cl_kernel kc4   = clCreateKernel(prog, "rd_contig4", &err); CK(err);
  cl_kernel kc8   = clCreateKernel(prog, "rd_contig8", &err); CK(err);
  cl_kernel kimg4 = clCreateKernel(prog, "rd_img4", &err); CK(err);
  cl_kernel kgemv = clCreateKernel(prog, "gemv_q40_colmajor", &err); CK(err);
  cl_kernel kgimg = clCreateKernel(prog, "gemv_q40_img", &err); CK(err);

  // Fault & initialize buffer
  cl_uint v = 0x55AA1234u;
  size_t fg = 65536, fl = 256;
  CK(clSetKernelArg(kfill, 0, sizeof buf, &buf));
  CK(clSetKernelArg(kfill, 1, 4, &n4));
  CK(clSetKernelArg(kfill, 2, 4, &v));
  CK(clEnqueueNDRangeKernel(q, kfill, 1, NULL, &fg, &fl, 0, NULL, NULL));
  CK(clFinish(q));

  printf("\n--- Raw read bandwidth (%zu MB) ---\n", mb);
  CK(clSetKernelArg(kstr, 0, sizeof buf, &buf)); CK(clSetKernelArg(kstr, 1, sizeof out, &out)); CK(clSetKernelArg(kstr, 2, 4, &n4));
  bench_rd("rd_strided (orig)", q, kstr, 262144, 256, bytes, reps);

  CK(clSetKernelArg(kc4, 0, sizeof buf, &buf)); CK(clSetKernelArg(kc4, 1, sizeof out, &out)); CK(clSetKernelArg(kc4, 2, 4, &n4));
  bench_rd("rd_contig4", q, kc4, 16384, 64, bytes, reps);
  bench_rd("rd_contig4", q, kc4, 32768, 128, bytes, reps);
  bench_rd("rd_contig4", q, kc4, 65536, 256, bytes, reps);
  bench_rd("rd_contig4", q, kc4, 131072, 256, bytes, reps);

  CK(clSetKernelArg(kc8, 0, sizeof buf, &buf)); CK(clSetKernelArg(kc8, 1, sizeof out, &out)); CK(clSetKernelArg(kc8, 2, 4, &n4));
  bench_rd("rd_contig8", q, kc8, 32768, 128, bytes, reps);
  bench_rd("rd_contig8", q, kc8, 65536, 256, bytes, reps);

  // Image1D buffer test (cap to maximgbuf)
  size_t img_n4 = n4;
  if (maximgbuf && img_n4 > maximgbuf) img_n4 = maximgbuf;
  cl_image_format fmt = {CL_RGBA, CL_UNSIGNED_INT32};
  cl_image_desc desc = {0};
  desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
  desc.image_width = img_n4;
  desc.buffer = buf;
  cl_mem img = clCreateImage(ctx, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err);
  if (!err && img) {
    cl_uint in4 = (cl_uint)img_n4;
    CK(clSetKernelArg(kimg4, 0, sizeof img, &img));
    CK(clSetKernelArg(kimg4, 1, sizeof out, &out));
    CK(clSetKernelArg(kimg4, 2, 4, &in4));
    bench_rd("rd_img4 (texture)", q, kimg4, 32768, 128, img_n4 * 16, reps);
    bench_rd("rd_img4 (texture)", q, kimg4, 65536, 256, img_n4 * 16, reps);
    clReleaseMemObject(img);
  } else {
    printf("  rd_img4 skipped (clCreateImage err=%d)\n", err);
  }

  // Q4_0 GEMV: 16 back-to-back [9728 x 2560] matrices = 224 MB total (exceeds L2/SLC)
  printf("\n--- Q4_0 GEMV [M=9728, K=2560] x16 (224 MB weights) ---\n");
  const cl_uint M = 9728, K = 2560, n_blk = K / 32;
  const int NMAT = 16;
  const size_t qs_bytes = (size_t)M * n_blk * 16;
  const size_t ds_bytes = (size_t)M * n_blk * 2;
  const size_t mat_bytes = qs_bytes + ds_bytes;
  cl_mem qs[16], ds[16], qs_imgs[16];
  cl_mem xbuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, K * 4, NULL, &err); CK(err);
  cl_mem ybuf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, M * 4, NULL, &err); CK(err);
  for (int m = 0; m < NMAT; m++) {
    qs[m] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, qs_bytes, NULL, &err); CK(err);
    ds[m] = clCreateBuffer(ctx, CL_MEM_READ_WRITE, ds_bytes, NULL, &err); CK(err);
    cl_uint qn4 = (cl_uint)(qs_bytes / 16);
    CK(clSetKernelArg(kfill, 0, sizeof qs[m], &qs[m]));
    CK(clSetKernelArg(kfill, 1, 4, &qn4));
    CK(clSetKernelArg(kfill, 2, 4, &v));
    CK(clEnqueueNDRangeKernel(q, kfill, 1, NULL, &fg, &fl, 0, NULL, NULL));
    cl_image_desc qd = {0};
    qd.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    qd.image_width = qn4;
    qd.buffer = qs[m];
    qs_imgs[m] = clCreateImage(ctx, CL_MEM_READ_ONLY, &fmt, &qd, NULL, &err);
    if (err) qs_imgs[m] = NULL;
  }
  CK(clFinish(q));

  size_t locals[] = {64, 128, 256};
  for (int li = 0; li < 3; li++) {
    size_t l = locals[li], g = ((M + l - 1) / l) * l;
    double gs[64], best = 0;
    for (int r = -1; r < reps; r++) {
      double t0 = rm10_now();
      for (int m = 0; m < NMAT; m++) {
        CK(clSetKernelArg(kgemv, 0, sizeof qs[m], &qs[m]));
        CK(clSetKernelArg(kgemv, 1, sizeof ds[m], &ds[m]));
        CK(clSetKernelArg(kgemv, 2, sizeof xbuf, &xbuf));
        CK(clSetKernelArg(kgemv, 3, sizeof ybuf, &ybuf));
        CK(clSetKernelArg(kgemv, 4, 4, &M));
        CK(clSetKernelArg(kgemv, 5, 4, &n_blk));
        CK(clEnqueueNDRangeKernel(q, kgemv, 1, NULL, &g, &l, 0, NULL, NULL));
      }
      CK(clFinish(q));
      if (r >= 0) {
        gs[r] = (double)(mat_bytes * NMAT) / (rm10_now() - t0) / 1e9;
        if (gs[r] > best) best = gs[r];
      }
    }
    printf("  %-26s l=%-4zu median=%6.2f GB/s  best=%6.2f GB/s  (proj %.1f tok/s)\n",
           "gemv_q40_colmajor (buf)", l, rm10_median(gs, reps), best, rm10_median(gs, reps) / 2.37);

    if (qs_imgs[0]) {
      best = 0;
      for (int r = -1; r < reps; r++) {
        double t0 = rm10_now();
        for (int m = 0; m < NMAT; m++) {
          CK(clSetKernelArg(kgimg, 0, sizeof qs_imgs[m], &qs_imgs[m]));
          CK(clSetKernelArg(kgimg, 1, sizeof ds[m], &ds[m]));
          CK(clSetKernelArg(kgimg, 2, sizeof xbuf, &xbuf));
          CK(clSetKernelArg(kgimg, 3, sizeof ybuf, &ybuf));
          CK(clSetKernelArg(kgimg, 4, 4, &M));
          CK(clSetKernelArg(kgimg, 5, 4, &n_blk));
          CK(clEnqueueNDRangeKernel(q, kgimg, 1, NULL, &g, &l, 0, NULL, NULL));
        }
        CK(clFinish(q));
        if (r >= 0) {
          gs[r] = (double)(mat_bytes * NMAT) / (rm10_now() - t0) / 1e9;
          if (gs[r] > best) best = gs[r];
        }
      }
      printf("  %-26s l=%-4zu median=%6.2f GB/s  best=%6.2f GB/s  (proj %.1f tok/s)\n",
             "gemv_q40_img (texture)", l, rm10_median(gs, reps), best, rm10_median(gs, reps) / 2.37);
    }
  }
  return 0;
}
