/* SPDX-License-Identifier: GPL-2.0-only OR MIT */
struct guard_events {
	u32 lines;
	u32 counts[2];
};

static int guard_poll(struct ane_device *ane, struct ane_request *req,
		      struct guard_events *events)
{
	if (guard_fault(ane))
		return -EIO;
	for (unsigned int line = 0; line < 2; line++) {
		u32 n = tm_read32(ane, TM_IRQ_EVTC(line));
		if (n > 4096)
			return -EIO;
		for (u32 i = 0; i < n; i++) {
			u32 info = tm_read32(ane, TM_IRQ_INFO(line));
			tm_read32(ane, TM_IRQ_UNK1(line));
			tm_read32(ane, TM_IRQ_TMST(line));
			tm_read32(ane, TM_IRQ_UNK2(line));
			if (req && info == (0x05000000 | (req->nid << 16) |
					   (req->td_count - 1)))
				events->lines |= 1U << line;
		}
		if (req)
			events->counts[line] += n;
	}
	tm_write32(ane, TM_IRQ_ACK, tm_read32(ane, TM_IRQ_ACK) | 2);
	if (guard_fault(ane))
		return -EIO;
	if (!req || events->lines != 3 || !(tm_read32(ane, TM_STATUS) & TM_IS_IDLE))
		return 0;
	u32 nid = tq_read32(ane, TQ_NID1(req->qid));
	if (((nid >> 8) & 255) != req->nid || guard_fault(ane))
		return -EIO;
	tq_write32(ane, TQ_NID1(req->qid), nid & ~1U);
	rmb();
	return 1;
}
