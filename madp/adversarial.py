"""Two-time-scale alternating updates for Algorithm 1."""
import tensorflow as tf

from .layers import GradientReversal, MLP
from .losses import compute_losses


def alpha_for_epoch(config, epoch):
    """Epoch is one-based. Zero ramp length switches directly after warm-up."""
    if not config.uses_adversary:
        return 0.
    elapsed = max(0, epoch - config.warmup_epochs)
    return config.adversarial_weight * min(1., elapsed / max(1, config.ramp_epochs))


def classification_loss(logits, positions):
    labels = tf.one_hot(positions, depth=tf.shape(logits)[1])
    return tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=labels, logits=logits))


def apply_gradients(optimizer, tape, loss, variables):
    tf.debugging.assert_all_finite(loss, "Non-finite objective")
    gradients = tape.gradient(loss, variables)
    for grad in gradients:
        if grad is None:
            raise RuntimeError("Disconnected trainable variable")
        values = grad.values if isinstance(grad, tf.IndexedSlices) else grad
        tf.debugging.assert_all_finite(values, "Non-finite gradient")
    optimizer.apply_gradients(zip(gradients, variables))


class AlternatingTrainer:
    def __init__(self, model, optimizer):
        self.model, self.optimizer = model, optimizer
        self.config = model.config
        if self.config.uses_adversary:
            self.grl = GradientReversal(1.)
            self.discriminator = MLP((128, 64), output_dim=self.config.num_positions,
                                     name="slot_discriminator")
            self.d_optimizer = tf.keras.optimizers.Adam(self.config.discriminator_lr)
        # Register all heads once. Adam must not apply stale moments to absent heads.
        self.optimizer.build(model.trainable_variables)
        private = {id(v) for head in model.heads for v in head.trainable_variables}
        self.shared = [v for v in model.trainable_variables if id(v) not in private]

    def discriminator_step(self, batch):
        z = tf.stop_gradient(self.model.encode_statistics(batch["x_stat"]))
        for _ in range(self.config.discriminator_steps):
            with tf.GradientTape() as tape:
                loss = classification_loss(self.discriminator(z, training=True), batch["position"])
            apply_gradients(self.d_optimizer, tape, loss, self.discriminator.trainable_variables)
        return loss

    def prediction_step(self, batch, alpha):
        active = sorted(set(map(int, batch["position"])))
        variables = self.shared + [v for k in active for v in self.model.heads[k].trainable_variables]
        with tf.GradientTape() as tape:
            out = self.model(batch, training=True)
            ctr = compute_losses(out, batch, self.config)["ctr_loss"]
            # Re-evaluate with the updated D. Only G receives the sign reversal.
            adv = tf.zeros_like(ctr)
            if self.config.uses_adversary:
                logits = self.discriminator(self.grl(out["z_stat"]))
                adv = classification_loss(logits, batch["position"])
            penalty = self.config.l2 * tf.add_n([tf.reduce_sum(tf.square(v)) for v in variables])
            total = ctr + alpha * adv + penalty
        apply_gradients(self.optimizer, tape, total, variables)
        return dict(loss=total, ctr_loss=ctr, adversarial_loss=adv, l2=penalty, alpha=alpha)

    def step(self, batch, epoch):
        if self.config.uses_adversary:
            self.discriminator_step(batch)
        return self.prediction_step(batch, alpha_for_epoch(self.config, epoch))
