/* SPDX-License-Identifier: GPL-2.0-only OR MIT */
struct guard_job {
	struct ane_bo *bo[ANE_TILE_COUNT + 1];
	u32 mapped[ANE_TILE_COUNT + 1];
	unsigned int n;
	bool uncertain;
};

struct ane_device;
struct guard_snapshot {
	u32 words[7]; /* SYS_CPU, BASE, SET1..5, in local DT order */
	u32 valid_words, valid_domains, domains_on;
};

struct guard_state {
	int (*sample)(struct ane_device *, struct guard_snapshot *);
	struct guard_job held;
	bool blocked, suspended, removing;
};
