// Adreno 830 OpenCL memory-bandwidth microbenchmark.
//
// Loads the vendor libOpenCL.so with dlopen (no SDK or headers needed) and
// times read / write / copy kernels over a large buffer. Prints JSON.
//
// Usage: clbw [--mb 512] [--reps 9] [--global 262144] [--local 256]
#include "rm10.h"
#include <dlfcn.h>

typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong, cl_bitfield, cl_device_type, cl_mem_flags;
typedef struct _cl *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue, *cl_mem,
    *cl_program, *cl_kernel, *cl_event;

#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_MEM_READ_WRITE (1 << 0)
#define CL_DEVICE_NAME 0x102B
#define CL_DEVICE_VERSION 0x102F
#define CL_DRIVER_VERSION 0x102D
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE 0x1010
#define CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define CL_PROGRAM_BUILD_LOG 0x1183

#define FN(ret, name, args) static ret(*name) args;
FN(cl_int, clGetPlatformIDs, (cl_uint, cl_platform_id *, cl_uint *))
FN(cl_int, clGetDeviceIDs, (cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *))
FN(cl_int, clGetDeviceInfo, (cl_device_id, cl_uint, size_t, void *, size_t *))
FN(cl_context, clCreateContext, (const intptr_t *, cl_uint, const cl_device_id *, void *, void *, cl_int *))
FN(cl_command_queue, clCreateCommandQueue, (cl_context, cl_device_id, cl_bitfield, cl_int *))
FN(cl_mem, clCreateBuffer, (cl_context, cl_mem_flags, size_t, void *, cl_int *))
FN(cl_program, clCreateProgramWithSource, (cl_context, cl_uint, const char **, const size_t *, cl_int *))
FN(cl_int, clBuildProgram, (cl_program, cl_uint, const cl_device_id *, const char *, void *, void *))
FN(cl_int, clGetProgramBuildInfo, (cl_program, cl_device_id, cl_uint, size_t, void *, size_t *))
FN(cl_kernel, clCreateKernel, (cl_program, const char *, cl_int *))
FN(cl_int, clSetKernelArg, (cl_kernel, cl_uint, size_t, const void *))
FN(cl_int, clEnqueueNDRangeKernel, (cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                    const size_t *, cl_uint, const cl_event *, cl_event *))
FN(cl_int, clFinish, (cl_command_queue))

static const char *SRC =
    "__kernel void rd(__global const uint4 *s, __global uint4 *o, uint n) {\n"
    "  uint g = get_global_id(0), G = get_global_size(0); uint4 a = 0;\n"
    "  for (uint i = g; i < n; i += G) a ^= s[i];\n"
    "  if (a.x == 0x12345678u && a.y == 7u) o[g] = a; }\n"
    "__kernel void wr(__global uint4 *d, uint n, uint v) {\n"
    "  uint g = get_global_id(0), G = get_global_size(0);\n"
    "  for (uint i = g; i < n; i += G) d[i] = (uint4)(v, i, v ^ i, g); }\n"
    "__kernel void cp(__global const uint4 *s, __global uint4 *d, uint n) {\n"
    "  uint g = get_global_id(0), G = get_global_size(0);\n"
    "  for (uint i = g; i < n; i += G) d[i] = s[i]; }\n";

#define CK(x) do { cl_int e_ = (x); if (e_) { fprintf(stderr, "%s -> %d\n", #x, e_); exit(1); } } while (0)

static void *load(void) {
  const char *paths[] = {"/vendor/lib64/libOpenCL.so", "/system/vendor/lib64/libOpenCL.so"};
  for (int i = 0; i < 2; i++) { void *h = dlopen(paths[i], RTLD_NOW); if (h) return h; }
  fprintf(stderr, "dlopen libOpenCL failed: %s\n", dlerror());
  exit(1);
}

int main(int argc, char **argv) {
  size_t mb = 512, global = 262144, local = 256;
  int reps = 9;
  for (int i = 1; i < argc - 1; i++) {
    if (!strcmp(argv[i], "--mb")) mb = atol(argv[++i]);
    else if (!strcmp(argv[i], "--reps")) reps = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--global")) global = atol(argv[++i]);
    else if (!strcmp(argv[i], "--local")) local = atol(argv[++i]);
  }
  if (reps > 64) reps = 64;
  void *h = load();
#define LD(n) n = dlsym(h, #n); if (!n) { fprintf(stderr, "missing %s\n", #n); return 1; }
  LD(clGetPlatformIDs) LD(clGetDeviceIDs) LD(clGetDeviceInfo) LD(clCreateContext)
  LD(clCreateCommandQueue) LD(clCreateBuffer) LD(clCreateProgramWithSource) LD(clBuildProgram)
  LD(clGetProgramBuildInfo) LD(clCreateKernel) LD(clSetKernelArg) LD(clEnqueueNDRangeKernel) LD(clFinish)

  cl_platform_id plat; cl_device_id dev; cl_int err;
  CK(clGetPlatformIDs(1, &plat, NULL));
  CK(clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL));
  char name[256] = {0}, ver[256] = {0}, drv[256] = {0};
  cl_ulong maxalloc = 0, gmem = 0;
  clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, NULL);
  clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof ver, ver, NULL);
  clGetDeviceInfo(dev, CL_DRIVER_VERSION, sizeof drv, drv, NULL);
  clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof maxalloc, &maxalloc, NULL);
  clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gmem, &gmem, NULL);
  size_t bytes = mb << 20;
  if (bytes > maxalloc) bytes = maxalloc & ~(size_t)0xFFFFF;
  cl_uint n4 = (cl_uint)(bytes / 16);

  cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CK(err);
  cl_command_queue q = clCreateCommandQueue(ctx, dev, 0, &err); CK(err);
  cl_mem a = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, &err); CK(err);
  cl_mem b = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, &err); CK(err);
  cl_mem o = clCreateBuffer(ctx, CL_MEM_READ_WRITE, global * 16, NULL, &err); CK(err);
  cl_program p = clCreateProgramWithSource(ctx, 1, &SRC, NULL, &err); CK(err);
  if (clBuildProgram(p, 1, &dev, "-cl-fast-relaxed-math", NULL, NULL)) {
    char log[8192] = {0};
    clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
    fprintf(stderr, "build failed:\n%s\n", log);
    return 1;
  }
  cl_kernel krd = clCreateKernel(p, "rd", &err); CK(err);
  cl_kernel kwr = clCreateKernel(p, "wr", &err); CK(err);
  cl_kernel kcp = clCreateKernel(p, "cp", &err); CK(err);
  cl_uint v = 1;
  CK(clSetKernelArg(krd, 0, sizeof a, &a)); CK(clSetKernelArg(krd, 1, sizeof o, &o)); CK(clSetKernelArg(krd, 2, 4, &n4));
  CK(clSetKernelArg(kwr, 0, sizeof b, &b)); CK(clSetKernelArg(kwr, 1, 4, &n4)); CK(clSetKernelArg(kwr, 2, 4, &v));
  CK(clSetKernelArg(kcp, 0, sizeof a, &a)); CK(clSetKernelArg(kcp, 1, sizeof b, &b)); CK(clSetKernelArg(kcp, 2, 4, &n4));

  // Warm up: fault both buffers in.
  CK(clSetKernelArg(kwr, 0, sizeof a, &a));
  CK(clEnqueueNDRangeKernel(q, kwr, 1, NULL, &global, &local, 0, NULL, NULL));
  CK(clSetKernelArg(kwr, 0, sizeof b, &b));
  CK(clEnqueueNDRangeKernel(q, kwr, 1, NULL, &global, &local, 0, NULL, NULL));
  CK(clFinish(q));

  printf("{\n  \"tool\": \"clbw\",\n  \"device\": \"%s\",\n  \"version\": \"%s\",\n  \"driver\": \"%s\",\n",
         name, ver, drv);
  printf("  \"max_alloc_mb\": %llu,\n  \"global_mem_mb\": %llu,\n  \"buffer_mb\": %zu,\n",
         (unsigned long long)(maxalloc >> 20), (unsigned long long)(gmem >> 20), bytes >> 20);
  printf("  \"global\": %zu,\n  \"local\": %zu,\n  \"results\": [\n", global, local);
  cl_kernel ks[3] = {krd, kwr, kcp};
  const char *names[3] = {"read", "write", "copy"};
  for (int k = 0; k < 3; k++) {
    double g[64], best = 0;
    for (int r = 0; r < reps; r++) {
      double t0 = rm10_now();
      CK(clEnqueueNDRangeKernel(q, ks[k], 1, NULL, &global, &local, 0, NULL, NULL));
      CK(clFinish(q));
      g[r] = (double)bytes * (k == 2 ? 2 : 1) / (rm10_now() - t0) / 1e9;
      if (g[r] > best) best = g[r];
    }
    printf("    {\"mode\": \"%s\", \"gbps_median\": %.2f, \"gbps_best\": %.2f}%s\n", names[k],
           rm10_median(g, reps), best, k < 2 ? "," : "");
  }
  printf("  ]\n}\n");
  return 0;
}
