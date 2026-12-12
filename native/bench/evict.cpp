// evict <file...>: drop files from the page cache (posix_fadvise DONTNEED, works without root for
// files no process has mapped) and print how much of each is still cached, so a cold start
// really reads the model from storage.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
  for (int a = 1; a < argc; ++a) {
    int fd = open(argv[a], O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || !st.st_size) { perror(argv[a]); return 1; }
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    void* m = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { perror("mmap"); return 1; }
    const long ps = sysconf(_SC_PAGESIZE);
    std::vector<unsigned char> v((st.st_size + ps - 1) / ps);
    size_t in = 0;
    if (!mincore(m, st.st_size, v.data())) for (auto b : v) in += b & 1;
    printf("%s cached_mb=%zu of %lld\n", argv[a], in * ps >> 20, (long long)st.st_size >> 20);
    munmap(m, st.st_size);
    close(fd);
  }
}
