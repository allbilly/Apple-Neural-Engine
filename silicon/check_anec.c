/* Host-only test of omarchy-ane's actual H13 loader and request builder.
 * Compile with -Wl,--wrap=ioctl. No device is opened or DMA performed. */
#include <stdarg.h>
#define LIBANE_CONFIG_STRICT_BIND
#include "ane.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed: %s\n", #x); exit(1); } } while (0)

static int calls, negative;
static unsigned task_size, in_span, out_span, allocation, output_allocation;
int __wrap_ioctl(int fd, unsigned long op, ...)
{
    if (negative) exit(2);
    va_list ap;
    va_start(ap, op);
    struct drm_ane_submit *req = va_arg(ap, struct drm_ane_submit *);
    va_end(ap);
    CHECK(fd == -1 && op == DRM_IOCTL_ANE_SUBMIT);
    CHECK(req->td_size == task_size && req->td_count == 1 && req->tsk_size == task_size);
    CHECK(req->btsp_handle == 99 && !req->pad);
    for (int i = 0; i < TILE_COUNT; ++i)
        CHECK(req->handles[i] == ((i == 0 || i == 4 || i == 5) ? 100u+i : 0));
    ++calls;
    return 0;
}

static void check_load(const char *path, int staged)
{
    struct ane_nn nn = {0};
    uint8_t command[32768], bootstrap[16384];
    uint32_t dma[3], extent[3];
    struct stat st;
    nn.fd = -1;
    nn.tile_shift = TILE_SHIFT_DEFAULT;
    CHECK(stat(path, &st) == 0 && (st.st_size == 20992 || st.st_size == 6784 || st.st_size == 4864));
    int unary = st.st_size != 20992;
    task_size = unary ? 628 : 504;
    CHECK(ane_model_init(&nn, path, staged) == 0);
    struct ane_nn *model = &nn;
    const struct anec *h = to_anec(model);
    CHECK(h->size == (uint64_t)st.st_size-4096 && h->tsk_size == task_size);
    CHECK(h->krn_size == h->size - ((task_size+15u) & ~15u));
    CHECK(h->td_size == task_size && h->td_count == 1);
    CHECK(h->src_count == 1 && h->dst_count == 1);
    for (int i = 0; i < TILE_COUNT; ++i) {
        if (i != 4 && i != 5)
            CHECK(h->tiles[i] == (i == 0 ? (unary ? 1u : 2u) : 0u));
        nn.chans[i].handle = 100+i;
    }
    memset(command, 0x55, sizeof(command));
    memset(bootstrap, 0xaa, sizeof(bootstrap));
    nn.chans[0].map = command;
    nn.btsp_chan.map = bootstrap;
    nn.btsp_chan.handle = 99;
    if (staged)
        set_btsp_and_command(&nn);
    else
        CHECK(ane_place_program(&nn, path) == 0);
    FILE *file = fopen(path, "rb");
    uint8_t emitted[628];
    CHECK(file && !fseek(file, 4096, SEEK_SET));
    CHECK(fread(emitted, 1, task_size, file) == task_size && !fclose(file));
    CHECK(!memcmp(emitted, command, task_size));
    CHECK(src_bdx(&nn, 0) == 5 && dst_bdx(&nn, 0) == 4);
    CHECK(ane_bind_task_dma(command, task_size, dma, extent) == 0);
    CHECK((ane_bind_word(command, 8) & 0xffffff) == 0x24025);
    CHECK(dma[0] != ANE_BIND_DMA_DISABLED && dma[1] == ANE_BIND_DMA_DISABLED);
    CHECK(dma[2] != ANE_BIND_DMA_DISABLED);
    in_span = extent[0];
    out_span = extent[2];
    if (unary) {
        CHECK(in_span == out_span && ane_bind_word(command, 9) == 0x21);
        CHECK(ane_bind_word(command, 10) == ((61u << 26) | 0x1f800));
        for (unsigned slot = 0; slot < 16; ++slot) {
            uint64_t offset = ane_bind_word(command, 11+18+slot);
            uint64_t size = ane_bind_word(command, 11+34+slot);
            CHECK(offset + size <= h->krn_size);
        }
    } else {
        CHECK(in_span && out_span && ane_bind_word(command, 9) == 0);
    }
    for (unsigned ch = 4; ch <= 5; ++ch) {
        uint64_t layout[6];
        memcpy(layout, h->nchw[ch], sizeof(layout));
        CHECK(layout[0] == 1);
        uint64_t span = extent[ch == 5 ? 0 : 2];
        CHECK(layout[5] == ((layout[3]*2+63) & ~63ULL));
        CHECK(layout[4] == layout[2]*layout[5]);
        CHECK(ane_bind_tile_span(layout) == span && span <= tile_size(model, ch));
        CHECK(tile_size(model, ch) == tile_align(span));
        if (ch == 5) allocation = tile_size(model, ch);
        else output_allocation = tile_size(model, ch);
    }
    CHECK(bootstrap[2] == 0x40 && memcmp(command, bootstrap, task_size) == 0);
    for (size_t i = task_size; i < sizeof(bootstrap); ++i) CHECK(bootstrap[i] == 0xaa);
    for (size_t i = task_size; i < h->size-h->krn_size; ++i) CHECK(command[i] == 0);
    if (!unary)
        for (size_t i = h->size-h->krn_size; i < h->size; ++i) CHECK(command[i] == 0);
    for (size_t i = h->size; i < sizeof(command); ++i) CHECK(command[i] == 0x55);
    CHECK(ane_exec_with_state_swap(&nn, 0, 0, 0) == 0);
    free(nn.data);
}

int main(int argc, char **argv)
{
    CHECK(argc == 2 || (argc == 3 && !strcmp(argv[2], "--negative")));
    negative = argc == 3;
    check_load(argv[1], 0);
    check_load(argv[1], 1);
    CHECK(calls == 2);
    printf("{\"source\":\"host-only libane\",\"input_bar\":5,\"output_bar\":4,"
           "\"dma_bytes\":[%u,%u],\"surface_allocation_bytes\":%u,"
           "\"output_allocation_bytes\":%u,\"bootstrap_bytes\":%u,\"nid\":64,\"intercepted_requests\":2}\n",
           in_span, out_span, allocation, output_allocation, task_size);
    return 0;
}
