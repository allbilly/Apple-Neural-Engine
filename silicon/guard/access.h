/* SPDX-License-Identifier: GPL-2.0-only OR MIT */
/* Unplug waits for these readers before platform resources go away. */
static int guarded_open(struct drm_device *drm, struct drm_file *file)
{
	int idx, ret;
	if (!drm_dev_enter(drm, &idx))
		return -ENODEV;
	ret = ane_drm_open(drm, file);
	drm_dev_exit(idx);
	return ret;
}

static long guarded_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
	struct drm_file *client = file->private_data;
	int idx;
	long ret;
	if (!drm_dev_enter(client->minor->dev, &idx))
		return -ENODEV;
	ret = ane_drm_unlocked_ioctl(file, cmd, arg);
	drm_dev_exit(idx);
	return ret;
}

static int guarded_mmap(struct file *file, struct vm_area_struct *vma)
{
	struct drm_file *client = file->private_data;
	int idx, ret;
	if (!drm_dev_enter(client->minor->dev, &idx))
		return -ENODEV;
	ret = ane_drm_mmap(file, vma);
	drm_dev_exit(idx);
	return ret;
}
