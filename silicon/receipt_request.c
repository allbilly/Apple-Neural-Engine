/* Run the historical libane loader against host memory. No device calls. */
#include <stdarg.h>
#define LIBANE_CONFIG_STRICT_BIND
#include "ane.c"

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "failed: %s\n", #x); exit(1); } } while (0)
static int calls;

int __wrap_ioctl(int fd, unsigned long op, ...)
{
    va_list ap;
    va_start(ap, op);
    struct drm_ane_submit *args = va_arg(ap, struct drm_ane_submit *);
    va_end(ap);
    REQUIRE(fd == -1 && op == DRM_IOCTL_ANE_SUBMIT && !calls++);
    REQUIRE(fwrite(args, sizeof(*args), 1, stdout) == 1);
    return 0;
}

int main(int argc, char **argv)
{
    REQUIRE(argc == 2);
    struct ane_nn nn = {0};
    nn.fd = -1;
    nn.tile_shift = TILE_SHIFT_DEFAULT;
    REQUIRE(ane_model_init(&nn, argv[1], 1) == 0);
    REQUIRE(nn.anec.td_count == 1 && nn.anec.td_size <= nn.anec.size);
    nn.chans[0].map = calloc(1, nn.anec.size);
    nn.btsp_chan.map = calloc(1, nn.anec.td_size);
    REQUIRE(nn.chans[0].map && nn.btsp_chan.map);
    nn.btsp_chan.handle = 99;
    for (unsigned i = 0; i < TILE_COUNT; i++) nn.chans[i].handle = 100+i;
    set_btsp_and_command(&nn);
    REQUIRE(!memcmp(nn.data, nn.chans[0].map, nn.anec.size));
    REQUIRE(ane_exec_with_state_swap(&nn, 0, 0, 0) == 0 && calls == 1);
    REQUIRE(fwrite(nn.btsp_chan.map, nn.anec.td_size, 1, stdout) == 1);
    REQUIRE(fwrite(nn.bind.src, 1, nn.anec.src_count, stdout) == nn.anec.src_count);
    REQUIRE(fwrite(nn.bind.dst, 1, nn.anec.dst_count, stdout) == nn.anec.dst_count);
    free(nn.chans[0].map);
    free(nn.btsp_chan.map);
    free(nn.data);
    return 0;
}
