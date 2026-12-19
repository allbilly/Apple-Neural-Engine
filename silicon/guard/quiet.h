/* SPDX-License-Identifier: GPL-2.0-only OR MIT */
/* Local submit uses queue 4. Check the global TM as well as that queue.
 * Caller holds engine_lock and an active power reference. */
static int guard_quiet(struct ane_device *ane)
{
	if (guard_fault(ane) || !(tm_read32(ane, TM_STATUS) & TM_IS_IDLE) ||
	    guard_fault(ane) || tm_read32(ane, TM_COMMITTED) ||
	    guard_fault(ane) || !(tq_read32(ane, TQ_HW_STATUS(4)) & 1) ||
	    guard_fault(ane) || (tq_read32(ane, TQ_PENDING(4)) & 0xffff) ||
	    guard_fault(ane) || (tq_read32(ane, TQ_NID1(4)) & 1) ||
	    guard_fault(ane) || (tq_read32(ane, TQ_NID2(4)) & 1) ||
	    guard_fault(ane))
		return -EIO;
	return 0;
}
