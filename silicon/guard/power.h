/* SPDX-License-Identifier: GPL-2.0-only OR MIT */
/* Serialized with submissions; no engine MMIO after a latched fault. */
static int guard_verify_power(struct ane_device *ane, bool on)
{
	/* No fallback to engine registers, PM targets or runtime-PM flags.
	 * A provider must validate attachment independently of is_on(). */
	if (!ane->guard.sample)
		return -EOPNOTSUPP;
	for (unsigned int pass = 0; pass < 2; pass++) {
		struct guard_snapshot s = {};
		if (ane->guard.sample(ane, &s) || s.valid_words != 0x7f ||
		    s.valid_domains != 0x1f || s.domains_on != (on ? 0x1f : 0))
			return -EIO;
		for (unsigned int i = 0; i < 7; i++)
			if (s.words[i] == 0xffffffffU ||
			    ((s.words[i] >> 4) & 15) != (on ? 15 : 0))
				return -EIO;
	}
	return 0;
}

static void guard_block(struct ane_device *ane)
{
	if (!ane->guard.blocked) {
		ane->guard.blocked = true;
		guard_pin_driver(ane);
	}
}

static int guard_power(struct ane_device *ane, bool resume)
{
	struct guard_state *s = &ane->guard;

	lockdep_assert_held(&ane->engine_lock);
	if (s->blocked || s->removing)
		return -EBUSY;
	if (s->suspended != resume)
		return 0;
	if (guard_verify_power(ane, true) || guard_fault(ane) ||
	    (!resume && guard_quiet(ane)))
		goto fail;
	if (resume)
		ane_iommu_remap_ttbr(ane);
	if (guard_flush(ane) || guard_verify_power(ane, true) || guard_fault(ane))
		goto fail;
	if (resume)
		ane_tm_enable(ane);
	if (guard_fault(ane))
		goto fail;
	s->suspended = !resume;
	return 0;
fail:
	guard_block(ane);
	return -EIO;
}

static bool guard_begin_remove(struct ane_device *ane)
{
	lockdep_assert_held(&ane->engine_lock);
	if (ane->guard.removing)
		return false;
	ane->guard.removing = true;
	if (ane->guard.blocked || ane->guard.suspended || ane->guard.held.n ||
	    guard_verify_power(ane, true) || guard_quiet(ane) || guard_flush(ane) ||
	    guard_verify_power(ane, true) || guard_quiet(ane)) {
		guard_block(ane);
		return false;
	}
	ane_tm_disable(ane);
	if (guard_fault(ane)) {
		guard_block(ane);
		return false;
	}
	return true;
}
