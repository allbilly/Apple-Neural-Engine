"""Build the isolated T8103 guard prototype. No install or device access."""
from hashlib import sha256
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

from silicon.qualify_local import PROFILE


HERE = Path(__file__).resolve().parent


def replace(text, start, end, new):
    i = text.index(start)
    return text[:i] + new + text[text.index(end, i):]


def prepare(src):
    for name in ('Makefile', 'ane.h', 'ane_drv.c', 'ane_tm.c', 'ane_tm.h',
                 'uapi/drm/ane_accel.h'):
        path = src/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(subprocess.check_output(
            ['git', '-C', Path.home()/'ane', 'show', f'{PROFILE}:kmod/{name}']))
    for h in HERE.glob('*.h'):
        shutil.copy(h, src/h.name)
    header = src/'ane.h'
    header.write_text(header.read_text().replace('struct ane_device {', '#include "state.h"\nstruct ane_device {').replace('struct mutex engine_lock;', '''
	struct mutex engine_lock;
	struct guard_state guard;
};

static inline bool guard_fault(struct ane_device *ane)
{
	return (readl(ane->dart0 + 0x40) | readl(ane->dart1 + 0x40) |
		readl(ane->dart2 + 0x40)) & BIT(31);
''').replace('#include <drm/drm_device.h>', '#include <linux/io.h>\n#include <drm/drm_device.h>'))
    driver = src/'ane_drv.c'
    d = driver.read_text()
    # No live sampler is registered. Refuse probe before attaching domains
    # or touching any MMIO, even if the sandbox module is loaded by mistake.
    d = d.replace('platform_set_drvdata(pdev, ane);', '''if (!ane->guard.sample)
		return -EOPNOTSUPP;
	platform_set_drvdata(pdev, ane);''')
    d = d.replace('ane_iommu_remap_ttbr(ane);\n\tane_tm_enable(ane);', '''err = guard_verify_power(ane, true);
	if (err)
		goto detach_genpd;
	ane_iommu_remap_ttbr(ane);
	ane_tm_enable(ane);''')
    if 'if (!ane->guard.sample)' not in d or 'err = guard_verify_power' not in d:
        raise ValueError('missing power guard')
    d = replace(d, 'static int ane_iommu_map_pages', 'static void ane_gem_object_free', '''
#include <linux/iopoll.h>
#include <drm/drm_managed.h>
int guard_tm_quiet(struct ane_device *ane);
#define guard_quiet guard_tm_quiet
static int guard_flush(struct ane_device *ane)
{
	u32 value;
	ane_iommu_invalidate_tlb(ane);
	if (readl_poll_timeout(ane->dart1 + ane->hw->dart.command, value,
			       !(value & BIT(2)), 1, 1000))
		return -ETIMEDOUT;
	return readl_poll_timeout(ane->dart2 + ane->hw->dart.command, value,
				  !(value & BIT(2)), 1, 1000);
}
static void ane_iommu_remap_ttbr(struct ane_device *ane);
static void guard_pin_driver(struct ane_device *ane)
{
	/* The sandbox has no reset authority. Hold until reboot. */
	__module_get(THIS_MODULE);
	dev_err(ane->dev, "ANE quarantined; reboot required\\n");
}
#include "power.h"
#include "submit.h"
#include "release.h"

static int guard_reserve(struct ane_device *ane, struct ane_bo *bo)
{
	int err;
	bo->mm = kzalloc(sizeof(*bo->mm), GFP_KERNEL);
	if (!bo->mm)
		return -ENOMEM;
	mutex_lock(&ane->iommu_lock);
	err = drm_mm_insert_node_generic(&ane->mm, bo->mm, bo->base.size,
					 PAGE_SIZE, 0, 0);
	if (!err)
		bo->iova = bo->mm->start;
	mutex_unlock(&ane->iommu_lock);
	if (err) {
		kfree(bo->mm);
		bo->mm = NULL;
	}
	return err;
}

''')
    d = d.replace('ane_iommu_unmap_pages(ane, bo);', '''if (bo->mm) {
		mutex_lock(&ane->iommu_lock);
		drm_mm_remove_node(bo->mm);
		mutex_unlock(&ane->iommu_lock);
		kfree(bo->mm);
	}''').replace('ane_iommu_map_pages(ane, bo)', 'guard_reserve(ane, bo)')
    d = d.replace('if (args->pad)', '''if (args->pad || !args->size || args->size > ane->hw->dart.vm_size ||
	    ane->shift != PAGE_SHIFT)''', 1)
    d = d.replace('struct ane_request req;', 'struct ane_request req;\n	struct guard_job job = {};')
    d = replace(d, '	mutex_lock(&ane->engine_lock);', 'put_buffers:', '''
	if (!btsp->iova || guard_sizes(args->td_count, args->td_size, args->tsk_size,
				      buffers[0]->base.size, btsp->base.size))
		goto put_buffers;
	for (int i = 0; i < ANE_TILE_COUNT; i++)
		guard_add(&job, buffers[i]);
	guard_add(&job, btsp);
	mutex_lock(&ane->engine_lock);
	err = guard_run(ane, &req, &job);
	mutex_unlock(&ane->engine_lock);
''')
    # GEM and VMA references can survive platform removal. Keep the software
    # IOVA allocator with the DRM object until its last reference drops.
    d = replace(d, 'static void ane_iommu_domain_free', 'static void ane_iommu_remap_ttbr', '''
static void guard_mm_release(struct drm_device *drm, void *data)
{
	struct ane_device *ane = drm->dev_private;
	if (!WARN_ON(!drm_mm_clean(&ane->mm)))
		drm_mm_takedown(&ane->mm);
}

''')
    d = d.replace('ane_iommu_domain_free(ane);', '').replace(
        'err = ane_mask_dart_irq_once(ane);', '''err = drmm_add_action_or_reset(drm, guard_mm_release, NULL);
	if (err)
		goto detach_genpd;
	err = ane_mask_dart_irq_once(ane);''')
    d = replace(d, 'static void ane_drm_postclose', 'static long ane_drm_unlocked_ioctl', '')
    d = d.replace('static const struct file_operations ane_drm_fops', '#include "access.h"\nstatic const struct file_operations ane_drm_fops')
    d = d.replace('.open = ane_drm_open,', '.open = guarded_open,').replace(
        '.postclose = ane_drm_postclose,', '').replace('.compat_ioctl = drm_compat_ioctl,', '')
    d = d.replace('.unlocked_ioctl = ane_drm_unlocked_ioctl,', '.unlocked_ioctl = guarded_ioctl,')
    d = d.replace('.mmap = ane_drm_mmap,', '.mmap = guarded_mmap,')
    d = d.replace('static vm_fault_t ane_gem_vm_fault(', 'static vm_fault_t guard_fault_page(')
    d = d.replace('static const struct vm_operations_struct', '''static vm_fault_t ane_gem_vm_fault(struct vm_fault *vmf)
{
	struct drm_gem_object *gem = vmf->vma->vm_private_data;
	vm_fault_t ret;
	int idx;
	if (!drm_dev_enter(gem->dev, &idx))
		return VM_FAULT_SIGBUS;
	ret = guard_fault_page(vmf);
	drm_dev_exit(idx);
	return ret;
}

static const struct vm_operations_struct''')
    d = replace(d, '	int resumed = pm_runtime_resume_and_get', '	pm_runtime_disable(ane->dev);', '''
	int resumed;

	/* Never wait for SRCU while holding engine_lock or a PM callback lock. */
	drm_dev_unplug(&ane->drm);
	resumed = pm_runtime_resume_and_get(ane->dev);
	mutex_lock(&ane->engine_lock);
	if (resumed < 0 || !guard_begin_remove(ane)) {
		ane->guard.removing = true;
		guard_block(ane);
		mutex_unlock(&ane->engine_lock);
		pm_runtime_disable(ane->dev);
		pm_runtime_dont_use_autosuspend(ane->dev);
		dev_err(ane->dev, "unsafe forced removal; retaining mappings\\n");
		return;
	}
	mutex_unlock(&ane->engine_lock);
''')
    d = d.replace('\n\tane_detach_genpd(ane);\n}', '\n\tpm_runtime_put_noidle(ane->dev);\n\tane_detach_genpd(ane);\n}')
    d = replace(d, 'static void ane_clear_dart_errors', 'static int ane_platform_probe', '')
    d = replace(d, 'static int __maybe_unused ane_runtime_suspend', '// clang-format off', '''
static int guard_transition(struct device *dev, bool resume)
{
	struct ane_device *ane = dev_get_drvdata(dev);
	int err;
	mutex_lock(&ane->engine_lock);
	err = guard_power(ane, resume);
	mutex_unlock(&ane->engine_lock);
	return err;
}

static int __maybe_unused ane_runtime_suspend(struct device *dev)
{
	return guard_transition(dev, false);
}

static int __maybe_unused ane_runtime_resume(struct device *dev)
{
	return guard_transition(dev, true);
}

''')
    d = d.replace('.name	    = "ane",', '.name	    = "ane",\n	    .suppress_bind_attrs = true,')
    if '.suppress_bind_attrs = true' not in d:
        raise ValueError('manual unbind must be disabled')
    # Shutdown uses the same unplug barrier and quiescence checks. Avoid
    # unregistering a second time if removal follows shutdown.
    d = d.replace('drm_dev_unplug(&ane->drm);', '''if (ane->guard.removing)
		return;
	drm_dev_unplug(&ane->drm);''')
    d = d.replace('.remove = ane_platform_remove,', '.remove = ane_platform_remove,\n    .shutdown = ane_platform_remove,')
    driver.write_text('\n'.join(line.rstrip() for line in d.splitlines()) + '\n')
    tm = src/'ane_tm.c'
    t = replace(tm.read_text(), 'static int ane_tm_get_status', 'int ane_tm_execute',
                '''#include "events.h"
#define TQ_HW_STATUS(qid) (0x004 + ((qid) * 0x148))
#define TQ_PENDING(qid) (0x00c + ((qid) * 0x148))
#include "quiet.h"
int guard_tm_quiet(struct ane_device *ane);
int guard_tm_quiet(struct ane_device *ane)
{
	return guard_quiet(ane);
}

static int guard_sample(struct ane_device *ane, struct ane_request *req,
			struct guard_events *events, u64 *sample_ns)
{
	u64 start = req->profile_submit ? ktime_get_ns() : 0;
	int state = guard_poll(ane, req, events);
	if (req->profile_submit)
		*sample_ns += ktime_get_ns() - start;
	return state;
}

''')
    t = t.replace('u32 counts[2] = {};', 'struct guard_events events = {};\n	int state;')
    t = t.replace('u64 start = 0, pushed', 'u64 sample_ns = 0, start = 0, pushed')
    t = t.replace('ane_tm_push_tq(ane, req);', '''if (guard_poll(ane, NULL, &events))
		return -EIO;
	wmb();
	ane_tm_push_tq(ane, req);''')
    t = replace(t, '	err = ane_tm_get_status', '	tq_write32(ane, TQ_STATUS(req->qid)', '''
	err = read_poll_timeout(guard_sample, state, state != 0, sleep_us,
				1000000, false, ane, req, &events, &sample_ns);
	if (err || state < 0)
		return err ? err : state;
	/* irq_ns now includes all completion samples, wait_ns excludes them. */
	if (req->profile_submit) {
		drained = ktime_get_ns();
		idle = drained - sample_ns;
	}
''')
    tm.write_text(t.replace('counts[0], counts[1]', 'events.counts[0], events.counts[1]'))


def main():
    out = Path('build/guard').resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/'kmod'
        prepare(src)
        test = Path(tmp)/'host-test'
        subprocess.run(['cc', '-std=c11', '-Wall', '-Werror', '-O2', HERE/'host_test.c',
                        '-o', test], check=True)
        subprocess.run([test], check=True)
        subprocess.run(['make', '-s', '-C', f'/lib/modules/{platform.release()}/build',
                        f'M={src}', 'ane.ko'], check=True)
        for name in ('ane.ko', 'ane_drv.c', 'ane_tm.c', 'ane.h', *(h.name for h in HERE.glob('*.h'))):
            shutil.copy(src/name, out/name)
        print('isolated ane.ko SHA256:', sha256((out/'ane.ko').read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
