import tensorflow as tf

from .layers import validate_positions


def _observed(values, position, num_positions=None):
    values = tf.convert_to_tensor(values)
    tf.debugging.assert_rank(values, 2, message="prediction values must have shape [B,1] or [B,P]")
    width = values.shape[-1]
    if num_positions is None:
        if width is None or width == 1:
            raise ValueError("num_positions is required for single-output or dynamically shaped predictions")
        num_positions = width
    position = validate_positions(position, num_positions, tf.shape(values)[0])
    actual_width = tf.shape(values)[1]
    tf.debugging.assert_equal(
        tf.logical_or(tf.equal(actual_width, 1), tf.equal(actual_width, num_positions)), True,
        message="prediction width must be 1 or num_positions",
    )
    if width == 1:
        return tf.squeeze(values, axis=-1)
    if width is not None:
        return tf.gather(values, position, axis=1, batch_dims=1)
    return tf.cond(
        tf.equal(actual_width, 1),
        lambda: tf.reshape(values, [-1]),
        lambda: tf.gather(values, position, axis=1, batch_dims=1),
    )


def observed_ctr(outputs, position, num_positions=None):
    """Select observed CTRs [B], validating positions even for scalar models.

    Pass num_positions for single-output models because [B,1] cannot reveal
    the valid exposure range. Multi-output models can infer P from the shape.
    Invalid indices are errors: positions are never clipped or taken modulo P.
    """
    return _observed(outputs["ctr"], position, num_positions)


def compute_losses(outputs, batch, config):
    """Eq. (7) for all predictors. Algorithm 1 adds the auxiliary loss separately."""
    position = validate_positions(batch["position"], config.num_positions)
    logits = _observed(outputs["logits"], position, config.num_positions)
    labels = tf.cast(tf.convert_to_tensor(batch["label"]), logits.dtype)
    labels = tf.ensure_shape(labels, [None])
    tf.debugging.assert_equal(tf.shape(labels), tf.shape(logits), message="label batch size mismatch")
    tf.debugging.assert_all_finite(labels, "labels must be finite")
    tf.debugging.assert_greater_equal(labels, tf.cast(0, labels.dtype), message="labels must lie in [0,1]")
    tf.debugging.assert_less_equal(labels, tf.cast(1, labels.dtype), message="labels must lie in [0,1]")
    ctr_loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits))
    return {"loss": ctr_loss, "ctr_loss": ctr_loss}
