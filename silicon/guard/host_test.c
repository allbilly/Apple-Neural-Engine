/* SPDX-License-Identifier: GPL-2.0-only OR MIT */
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
typedef uint32_t u32;
typedef uint64_t u64;
#define PAGE_SHIFT 14
#define PAGE_SIZE (1U << PAGE_SHIFT)
#define ANE_TILE_COUNT 32
#define lockdep_assert_held(x) ((void)0)
#define IOMMU_READ 1
#define IOMMU_WRITE 2
#define GFP_KERNEL 0
#define page_to_phys(x) (x)
struct ane_bo { u32 base, npages, pages[3]; u64 iova; };
#include "state.h"
struct ane_device { int domain; struct guard_state guard; int pins, remaps, enables; };
struct ane_request { u32 nid, td_count; };
static unsigned live, expected;
static int fail_page, timeout, short_unmap, fault, flush_error, pushes, execution_fault;
static int guard_fault(struct ane_device *a) { return fault; }
static int guard_flush(struct ane_device *a) { return flush_error; }
static void drm_gem_object_get(u32 *refs) { ++*refs; }
static void drm_gem_object_put(u32 *refs) { assert(!live && *refs); --*refs; }
static void guard_pin_driver(struct ane_device *a) { a->pins++; }
static void ane_iommu_remap_ttbr(struct ane_device *a) { a->remaps++; }
static void ane_tm_enable(struct ane_device *a) { assert(!fault); a->enables++; }
static int disables;
static void ane_tm_disable(struct ane_device *a) { assert(!fault); disables++; }
static u32 quiet_regs[] = {1,0,1,0,0,0};
static u32 quiet_read(int i) { assert(!fault); return quiet_regs[i]; }
#define tm_read32(a,i) quiet_read(i)
#define tq_read32(a,i) quiet_read(i)
#define TM_STATUS 0
#define TM_IS_IDLE 1
#define TM_COMMITTED 1
#define TQ_HW_STATUS(q) 2
#define TQ_PENDING(q) 3
#define TQ_NID1(q) 4
#define TQ_NID2(q) 5
#include "quiet.h"
#undef tm_read32
#undef tq_read32
#undef TM_STATUS
static int iommu_map(int d, u64 addr, u32 phys, int size, int prot, int flags)
{
	int page = addr >> PAGE_SHIFT;
	assert(size == PAGE_SIZE && prot == 3 && !(live & (1U << page)));
	if (page == fail_page) return -ENOMEM;
	live |= 1U << page;
	return 0;
}
static int iommu_unmap(int d, u64 addr, int size)
{
	unsigned bit = 1U << (addr >> PAGE_SHIFT);
	assert(live & bit);
	if (short_unmap) return short_unmap == 1 ? 0 : size/2;
	live &= ~bit;
	return size;
}
static int ane_tm_enqueue(struct ane_device *a, struct ane_request *r)
{
	assert(live == expected);
	return 0;
}
static int ane_tm_execute(struct ane_device *a, struct ane_request *r)
{
	pushes++;
	if (execution_fault) fault = 1;
	return timeout ? -ETIMEDOUT : 0;
}
#define __maybe_unused
#include "power.h"
#include "submit.h"
#include "release.h"

static int phase, fail_at;
static int samples, bad_word = -1, missing_domain = -1, bad_domain = -1;
static bool fail_read, unstable, missing_word, bus_error;
static int sample(struct ane_device *a, struct guard_snapshot *s)
{
	bool powered = phase != 2;
	samples++;
	if (fail_read) return -EIO;
	s->valid_words = 0x7f;
	s->valid_domains = 0x1f;
	s->domains_on = powered ? 0x1f : 0;
	for (int i = 0; i < 7; i++)
		s->words[i] = powered ? 0xff : 0;
	if (missing_domain >= 0) s->valid_domains &= ~(1U << missing_domain);
	if (bad_domain >= 0) s->domains_on ^= 1U << bad_domain;
	if (bad_word >= 0 && (!unstable || samples == 2)) {
		if (missing_word) s->valid_words &= ~(1U << bad_word);
		else if (bus_error) s->words[bad_word] = 0xffffffffU;
		else s->words[bad_word] = 0x40 | (powered ? 15 : 0); /* target matches */
	}
	return 0;
}
#define MOCK_DEVICE { .guard.sample = sample }

static void check_power(void)
{
	struct ane_device no_reader = {0}, a = MOCK_DEVICE;
	assert(guard_verify_power(&no_reader, false) == -EOPNOTSUPP);
	assert(guard_verify_power(&no_reader, true) == -EOPNOTSUPP);
	assert(guard_power(&no_reader, false) == -EIO && no_reader.guard.blocked);
	for (int on = 0; on <= 1; on++) {
		phase = on ? 0 : 2;
		assert(!guard_verify_power(&a,on));
		assert(guard_verify_power(&a,!on));
		fail_read = true;
		assert(guard_verify_power(&a,on));
		fail_read = false;
		for (bad_word = 0; bad_word < 7; bad_word++) {
			assert(guard_verify_power(&a,on));
			missing_word = true;
			assert(guard_verify_power(&a,on));
			missing_word = false;
			bus_error = true;
			assert(guard_verify_power(&a,on));
			bus_error = false;
			unstable = true;
			samples = 0;
			assert(guard_verify_power(&a,on) && samples == 2);
			unstable = false;
		}
		bad_word = -1;
		for (int i = 0; i < 5; i++) {
			missing_domain = i;
			assert(guard_verify_power(&a,on));
			missing_domain = -1;
			bad_domain = i;
			assert(guard_verify_power(&a,on));
			bad_domain = -1;
		}
	}
	puts("seven actual words, five providers and unstable snapshots: PASS");
}
#define STEP(name, n) static int name(struct ane_device *a) { \
	assert(++phase == n); return fail_at == n ? -EIO : 0; }
STEP(down, 1)
STEP(off, 2)
STEP(up, 3)
STEP(on, 4)
STEP(domain, 5)
static int retire(struct ane_device *a, int failure)
{
	struct guard_reset ops = {down, off, up, on, domain};
	phase = 0;
	fail_at = failure;
	return guard_retire(a, &ops);
}

static u32 regs[16], queue;
#define TM_IRQ_EVTC(i) (i)
#define TM_IRQ_INFO(i) (2+(i))
#define TM_IRQ_UNK1(i) 4
#define TM_IRQ_TMST(i) 5
#define TM_IRQ_UNK2(i) 6
#define TM_IRQ_ACK 7
#define TM_STATUS 8
#define TM_IS_IDLE 1
static u32 tm_read32(struct ane_device *a, int i) { assert(!fault); return regs[i]; }
#define tm_write32(a,i,v) (regs[i]=(v))
#define tq_read32(a,i) queue
#define tq_write32(a,i,v) (queue=(v))
#define rmb() ((void)0)
#include "events.h"

struct drm_device { bool unplugged; int readers; };
struct drm_minor { struct drm_device *dev; };
struct drm_file { struct drm_minor *minor; };
struct file { struct drm_file *private_data; };
struct vm_area_struct { int unused; };
static struct drm_device device;
static bool drm_dev_enter(struct drm_device *d, int *idx)
{
	if (d->unplugged) return false;
	*idx = ++d->readers;
	return true;
}
static void drm_dev_exit(int idx)
{
	assert(idx == 1 && device.readers == 1);
	device.readers--;
}
static int ane_drm_open(struct drm_device *d, struct drm_file *f)
{
	assert(d->readers == 1);
	return -EIO;
}
static int ane_drm_mmap(struct file *f, struct vm_area_struct *v)
{
	assert(device.readers == 1);
	return -EINVAL;
}
static long ane_drm_unlocked_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	/* Simulate unplug starting while this reader is still active. */
	device.unplugged = true;
	assert(device.readers == 1);
	return -ETIMEDOUT;
}
#include "access.h"

int main(void)
{
	check_power();
	struct drm_minor minor = {&device};
	struct drm_file client = {&minor};
	struct file file = {&client};
	assert(guarded_open(&device,&client) == -EIO && !device.readers);
	assert(guarded_mmap(&file,NULL) == -EINVAL && !device.readers);
	assert(guarded_ioctl(&file,0,0) == -ETIMEDOUT && !device.readers);
	assert(guarded_open(&device,&client) == -ENODEV);
	assert(guarded_mmap(&file,NULL) == -ENODEV);
	assert(guarded_ioctl(&file,0,0) == -ENODEV && !device.readers);
	puts("unplug admission and balanced reader exits: PASS");
	assert(!guard_sizes(1,504,504,32768,16384));
	assert(!guard_sizes(1,628,628,16384,16384));
	assert(guard_sizes(0,504,504,32768,16384));
	assert(guard_sizes(1,503,504,32768,16384));
	assert(guard_sizes(2,504,504,32768,16384));
	assert(guard_sizes(1,504,504,32768,503));
	assert(guard_sizes(1,504,504,512,512));
	assert(guard_sizes(65535,262144,0xffffffffULL,1ULL<<33,262144));
	puts("descriptor bounds: PASS");
	struct ane_device a = MOCK_DEVICE;
	struct ane_request req = {64,2};
	struct guard_events ev = {0};
	regs[0] = regs[1] = regs[8] = 1;
	regs[2] = regs[3] = 0x05400001;
	queue = 0x4001;
	assert(!guard_poll(&a,NULL,&ev) && !ev.lines);
	regs[3]--;
	assert(!guard_poll(&a,&req,&ev) && ev.lines == 1);
	regs[0] = regs[8] = 0;
	regs[3]++;
	assert(!guard_poll(&a,&req,&ev) && ev.lines == 3);
	regs[8] = 1;
	regs[1] = 0;
	assert(guard_poll(&a,&req,&ev) == 1 && queue == 0x4000);
	queue = 0x4101;
	assert(guard_poll(&a,&req,&ev) == -EIO);
	regs[0] = 4097;
	assert(guard_poll(&a,&req,&ev) == -EIO);
	fault = 1;
	assert(guard_poll(&a,&req,&ev) == -EIO);
	fault = 0;
	puts("completion, stale events, overflow, NID and fault: PASS");
	struct ane_bo x = {.npages=2,.iova=PAGE_SIZE}, y = {.npages=1,.iova=4*PAGE_SIZE};
	struct guard_job j = {0};
	guard_add(&j,&x);
	guard_add(&j,&x);
	assert(j.n == 1);
	expected = 6;
	assert(!guard_run(&a,&req,&j) && !live);
	struct guard_job other = {0};
	guard_add(&other,&y);
	expected = 16;
	assert(!guard_run(&a,&req,&other) && !live);
	guard_add(&j,&y);
	expected = 22;
	fail_page = 4;
	assert(guard_run(&a,&req,&j) == -ENOMEM && !live && !a.guard.blocked);
	fail_page = 0;
	assert(!guard_power(&a,false) && a.guard.suspended);
	assert(guard_run(&a,&req,&j) == -EIO && !live);
	assert(!guard_power(&a,true) && !guard_power(&a,true));
	assert(a.remaps == 1 && a.enables == 1);
	assert(guard_begin_remove(&a));
	assert(!guard_begin_remove(&a) && disables == 1);
	for (int i = 0; i < 6; i++) {
		struct ane_device unsafe = MOCK_DEVICE;
		quiet_regs[i] ^= 1;
		assert(!guard_begin_remove(&unsafe) && unsafe.guard.blocked);
		assert(disables == 1);
		quiet_regs[i] ^= 1;
	}
	assert(guard_run(&a,&req,&j) == -EIO && guard_power(&a,true) == -EBUSY);
	struct ane_device pm = MOCK_DEVICE;
	assert(!guard_power(&pm,false));
	flush_error = -ETIMEDOUT;
	assert(guard_power(&pm,true) == -EIO && !pm.enables && pm.pins == 1);
	assert(guard_power(&pm,true) == -EBUSY && !guard_begin_remove(&pm));
	flush_error = 0;
	struct ane_device latched = MOCK_DEVICE;
	fault = 1;
	assert(guard_power(&latched,false) == -EIO && latched.guard.blocked);
	fault = 0;
	puts("suspend, resume, flush failure and removal: PASS");
	for (int mode = 0; mode < 4; mode++) {
		struct ane_device fresh = MOCK_DEVICE;
		struct guard_job test = j;
		timeout = mode == 0;
		short_unmap = mode == 1;
		flush_error = mode == 2 ? -ETIMEDOUT : 0;
		execution_fault = mode == 3;
		assert(guard_run(&fresh,&req,&test) < 0 && fresh.guard.blocked && live == expected);
		assert(x.base == 1 && y.base == 1 && fresh.pins == 1);
		int before = pushes;
		assert(guard_run(&fresh,&req,&other) == -EIO && pushes == before);
		assert(guard_power(&fresh,false) == -EBUSY);
		assert(guard_power(&fresh,true) == -EBUSY && !fresh.enables);
		assert(guard_retire(&fresh,NULL) == -EBUSY);
		bad_word = 6;
		assert(retire(&fresh,0) == -EIO && phase == 2 && live == expected);
		bad_word = -1;
		for (int i = 1; i <= 5; i++) {
			assert(retire(&fresh,i) == -EIO && phase == i);
			assert(live == expected && x.base && y.base);
		}
		fault = 1;
		assert(retire(&fresh,0) == -EIO && live == expected);
		fault = 0;
		quiet_regs[3] = 1;
		assert(retire(&fresh,0) == -EIO && live == expected);
		quiet_regs[3] = 0;
		if (mode == 1 || mode == 2)
			assert(retire(&fresh,0) == -EIO && x.base && y.base);
		short_unmap = flush_error = 0;
		assert(!retire(&fresh,0) && !live && !x.base && !y.base);
		assert(retire(&fresh,0) == -EBUSY && !guard_begin_remove(&fresh));
	}
	puts("job confinement, rollback, timeout and quarantine: PASS");
	struct ane_device partial = MOCK_DEVICE;
	execution_fault = 0;
	short_unmap = 2;
	assert(guard_run(&partial,&req,&j) == -EIO && partial.guard.held.uncertain);
	assert(retire(&partial,0) == -EBUSY && x.base && y.base);
	assert(!guard_begin_remove(&partial) && live == expected);
	puts("quarantine retirement and partial unmap: PASS");
}
