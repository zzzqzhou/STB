"""Optional absolute-step learning-rate control (disabled by default)."""

import math


def apply_configured_learning_rate(optimizer, train_config, global_step):
    """Preserve legacy optimizer-resume behavior unless explicitly enabled.

    Compute from the absolute step, so restarts cannot reset the drop boundary.
    No mutable scheduler state is needed; the schedule lives in the run config.
    """
    if getattr(train_config, "enforce_config_learning_rate", False):
        step = int(global_step)
        drop_step = int(getattr(train_config, "lr_drop_step", -1))
        value = float(train_config.learning_rate)
        if drop_step >= 0 and step >= drop_step:
            value = float(train_config.lr_after_drop)
        if step < 0 or not math.isfinite(value) or value <= 0:
            raise ValueError(
                "learning rate must be finite/positive and step non-negative"
            )
        for group in optimizer.param_groups:
            group["lr"] = value
    return float(optimizer.param_groups[0]["lr"])
