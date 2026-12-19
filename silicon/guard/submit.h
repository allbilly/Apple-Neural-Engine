/* SPDX-License-Identifier: GPL-2.0-only OR MIT */
/* Included after the local BO declarations, also compiled by host_test.c. */
static int guard_sizes(u32 count, u32 td, u64 task, u64 command, u64 boot)
{
	if (!count || count > 0xffff || td < 4 || td > 0x40000 || (td & 3) ||
	    td > boot || task > 0xffffffffULL || (u64)count * td > task ||
	    ((task + 15) & ~15ULL) >= command)
		return -EINVAL;
	return 0;
}

static void guard_add(struct guard_job *job, struct ane_bo *bo)
{
	if (!bo)
		return;
	for (unsigned int i = 0; i < job->n; i++)
		if (job->bo[i] == bo)
			return;
	job->bo[job->n++] = bo;
}

static int guard_unmap(struct ane_device *ane, struct guard_job *job)
{
	for (unsigned int j = 0; j < job->n; j++) {
		while (job->mapped[j]) {
			u64 off = (u64)(job->mapped[j] - 1) << PAGE_SHIFT;
			unsigned long bytes = iommu_unmap(ane->domain,
						job->bo[j]->iova + off, PAGE_SIZE);
			if (bytes != PAGE_SIZE) {
				/* A partially removed page cannot be retried as a whole. */
				if (bytes)
					job->uncertain = true;
				return -EIO;
			}
			job->mapped[j]--;
		}
	}
	return guard_flush(ane);
}

/* Caller holds engine_lock and all GEM references. Only current job BOs
 * have PTEs. On uncertain completion never recycle pages or IOVAs. */
static int guard_run(struct ane_device *ane, struct ane_request *req,
		     struct guard_job *job)
{
	int err;

	lockdep_assert_held(&ane->engine_lock);
	if (ane->guard.blocked || ane->guard.suspended || ane->guard.removing)
		return -EIO;
	if (guard_verify_power(ane, true) || guard_fault(ane)) {
		err = -EIO;
		goto quarantine;
	}
	for (unsigned int j = 0; j < job->n; j++) {
		struct ane_bo *bo = job->bo[j];
		for (u32 i = 0; i < bo->npages; i++) {
			err = iommu_map(ane->domain, bo->iova + ((u64)i << PAGE_SHIFT),
					page_to_phys(bo->pages[i]), PAGE_SIZE,
					IOMMU_READ | IOMMU_WRITE, GFP_KERNEL);
			if (err)
				goto release;
			job->mapped[j]++;
		}
	}
	err = guard_flush(ane);
	if (err || guard_verify_power(ane, true) || guard_fault(ane))
		goto quarantine;
	err = ane_tm_enqueue(ane, req);
	if (err)
		goto quarantine;
	err = ane_tm_execute(ane, req);
	if (err || guard_quiet(ane))
		goto quarantine;
release:
	if (!guard_fault(ane) && !guard_unmap(ane, job) && !guard_fault(ane))
		return err;
quarantine:
	ane->guard.held = *job;
	for (unsigned int j = 0; j < job->n; j++)
		drm_gem_object_get(&job->bo[j]->base);
	guard_block(ane);
	return err ? err : -EIO;
}
