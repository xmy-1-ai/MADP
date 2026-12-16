import tensorflow as tf

from .layers import GroupTransformer, MLP, TargetAttention, masked_mean, masked_softmax


class PaperMADP(tf.keras.Model):
    """Return all K CTRs without requiring a logged position or label."""

    def __init__(self, config):
        super().__init__(name=config.variant)
        self.config = config
        k, d = config.num_positions, config.embedding_dim
        self.encoder = MLP((config.model_dim, config.model_dim), name="statistics_encoder")
        self.items = tf.keras.layers.Embedding(config.vocab_size, d, name="items")
        self.slots = tf.keras.layers.Embedding(k, d, name="slots")
        self.din = None
        if config.variant == "madp_din":
            self.din = TargetAttention(config.mlp_dims, config.dropout, name="din_attention")
            self.generic = tf.keras.layers.Dense(config.model_dim, name="generic_interest")
        else:
            self.transformer = GroupTransformer(config, name="group_transformer")
            self.query = tf.keras.layers.Dense(d, use_bias=False, name="target_query")
            self.key = tf.keras.layers.Dense(d, use_bias=False, name="history_keys")
            self.value = tf.keras.layers.Dense(d, use_bias=False, name="history_values")
        self.population = self.add_weight(name="population", shape=(k, config.model_dim),
                                          initializer="zeros")
        self.heads = [
            MLP(config.mlp_dims, config.dropout, output_dim=1, name=f"slot_{i}")
            for i in range(k)
        ]

    def encode_statistics(self, x_stat, training=False):
        x = tf.ensure_shape(tf.cast(x_stat, tf.float32), [None, self.config.stat_dim])
        tf.debugging.assert_all_finite(x, "Invalid statistical features")
        return self.encoder(x, training=training)

    def interests(self, ids, candidate, slots, training=False):
        """Target-independent aggregate and target-conditioned cross-attention."""
        valid = tf.not_equal(ids, 0)
        events = self.items(ids) + slots[None, :, None, :]
        if self.din is not None:
            aggregate = self.generic(masked_mean(events, valid, axis=2))
            targeted = self.din(candidate, events, valid_mask=valid, training=training)
        else:
            aggregate = self.transformer(events, valid_mask=valid, training=training)
            q = self.query(candidate)
            scores = tf.einsum("bd,bkld->bkl", q, self.key(events))
            scores *= self.config.embedding_dim ** -0.5
            weights = masked_softmax(scores, valid)
            targeted = tf.einsum("bkl,bkld->bkd", weights, self.value(events))
        aggregate = tf.where(tf.reduce_any(valid, axis=2, keepdims=True),
                             aggregate, self.population[None, :, :])
        return aggregate, targeted

    def call(self, batch, training=False):
        c = self.config
        z = self.encode_statistics(batch["x_stat"], training=training)
        text = tf.ensure_shape(tf.cast(batch["text_embedding"], tf.float32), [None, c.text_dim])
        tf.debugging.assert_all_finite(text, "Invalid text embeddings")
        ids = tf.ensure_shape(batch["history_ids"], [None, c.num_positions, c.history_length])
        target = tf.ensure_shape(batch["candidate_id"], [None])
        for array, lower in ((ids, 0), (target, 1)):
            if not array.dtype.is_integer:
                raise TypeError("Item IDs must be integers")
            tf.debugging.assert_greater_equal(array, tf.cast(lower, array.dtype))
            tf.debugging.assert_less(array, tf.cast(c.vocab_size, array.dtype))
            tf.debugging.assert_equal(tf.shape(array)[0], tf.shape(z)[0])
        candidate = self.items(target)
        slots = self.slots(tf.range(c.num_positions))
        agg, interest = self.interests(ids, candidate, slots, training=training)
        common = tf.concat([candidate, text], axis=1)
        outputs = []
        for k, head in enumerate(self.heads):
            slot = tf.broadcast_to(slots[k], tf.shape(candidate))
            features = tf.concat([z, agg[:, k], interest[:, k], common, slot], axis=1)
            outputs.append(head(features, training=training))
        logits = tf.concat(outputs, axis=1)
        return {"ctr": tf.sigmoid(logits), "logits": logits, "z_stat": z}
