/* SPDX-License-Identifier: GPL-2.0-only OR MIT */
/* Retirement only. Never infer a reset from an idle status. The local
 * overlay has no verified power-state provider, so no kernel caller. */
struct guard_reset {
	int (*power_down)(struct ane_device *);
	int (*verify_off)(struct ane_device *);
	int (*power_up)(struct ane_device *);
	int (*verify_on)(struct ane_device *);
	int (*verify_domain)(struct ane_device *);
};

static int __maybe_unused guard_retire(struct ane_device *ane,
				      const struct guard_reset *ops)
{
	struct guard_job *held = &ane->guard.held;

	lockdep_assert_held(&ane->engine_lock);
	if (!ane->guard.blocked || !held->n || held->uncertain ||
	    ane->guard.suspended || ane->guard.removing || !ops ||
	    !ops->power_down || !ops->verify_off || !ops->power_up ||
	    !ops->verify_on || !ops->verify_domain)
		return -EBUSY;
	if (!ane->guard.sample)
		return -EOPNOTSUPP;
	if (ops->power_down(ane) || ops->verify_off(ane) || guard_verify_power(ane, false) ||
	    ops->power_up(ane) || ops->verify_on(ane) ||
	    guard_verify_power(ane, true) || ops->verify_domain(ane) || guard_quiet(ane) ||
	    guard_unmap(ane, held) || guard_fault(ane))
		return -EIO;
	while (held->n) {
		struct ane_bo *bo = held->bo[--held->n];
		held->bo[held->n] = NULL;
		drm_gem_object_put(&bo->base);
	}
	/* Never clear blocked or allow automatic reuse after a fault. */
	return 0;
}
