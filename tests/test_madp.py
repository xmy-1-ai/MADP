from dataclasses import replace

import numpy as np
import pytest
import tensorflow as tf

from madp.adversarial import AlternatingTrainer, alpha_for_epoch, classification_loss
from madp.config import Config, VARIANTS
from madp.data import validate_arrays
from madp.losses import compute_losses
from madp.metrics import evaluate_predictions
from madp.models import build_model
from madp.synthetic import generate_arrays


@pytest.fixture
def cfg():
    tf.keras.utils.set_random_seed(11)
    return Config(vocab_size=29, history_length=3, num_positions=3, dropout=0.)


@pytest.fixture
def batch(cfg):
    return generate_arrays(cfg, 12, seed=123)


@pytest.fixture
def model(cfg, batch):
    m = build_model(cfg)
    m(batch)
    return m


def snapshot(variables):
    return [x.numpy().copy() for x in variables]


def unchanged(before, variables):
    return all(np.array_equal(x, y.numpy()) for x, y in zip(before, variables, strict=True))


def test_no_side_channels(batch, model):
    out = model(batch)
    # No current rank, click or raw sequence is required to score all slots.
    data = {k: batch[k] for k in ("candidate_id", "history_ids", "x_stat", "text_embedding")}
    np.testing.assert_array_equal(model(data)["ctr"], out["ctr"])
    np.testing.assert_array_equal(model(dict(batch, position=batch["position"][::-1]))["ctr"], out["ctr"])
    switched = dict(data, candidate_id=batch["candidate_id"][::-1],
                    history_ids=np.zeros_like(batch["history_ids"]),
                    text_embedding=-batch["text_embedding"])
    np.testing.assert_array_equal(model(switched)["z_stat"], out["z_stat"])
    assert not np.allclose(model(switched)["ctr"], out["ctr"])
    assert "position_logits" not in out


def test_gradient_routes(batch, model):
    trainer = AlternatingTrainer(model, tf.keras.optimizers.Adam())
    with tf.GradientTape(persistent=True) as tape:
        z = model(batch)["z_stat"]
        forward = classification_loss(trainer.discriminator(z), batch["position"])
        reverse = classification_loss(trainer.discriminator(trainer.grl(z)), batch["position"])
    direct = tape.gradient(forward, z)
    assert float(tf.norm(direct)) > 0
    np.testing.assert_allclose(tape.gradient(reverse, z), -direct)
    enc = {id(v) for v in model.encoder.trainable_variables}
    for v, g in zip(model.trainable_variables, tape.gradient(reverse, model.trainable_variables)):
        assert (g is not None) == (id(v) in enc)


def test_separate_optimizers_and_inactive_head_momentum(model, batch):
    trainer = AlternatingTrainer(model, tf.keras.optimizers.Adam())
    before = snapshot(model.trainable_variables)
    trainer.discriminator_step(batch)
    assert int(trainer.d_optimizer.iterations) == 2
    assert unchanged(before, model.trainable_variables)
    d_before = snapshot(trainer.discriminator.trainable_variables)
    trainer.prediction_step(batch, .2)
    assert unchanged(d_before, trainer.discriminator.trainable_variables)
    assert not unchanged(before, model.trainable_variables)
    heads = [snapshot(h.trainable_variables) for h in model.heads]
    trainer.prediction_step(dict(batch, position=np.ones_like(batch["position"])), .2)
    assert [unchanged(b, h.trainable_variables) for b, h in zip(heads, model.heads)] == [True, False, True]


def test_observed_loss(cfg, batch, model):
    assert len({id(h) for h in model.heads}) == cfg.num_positions
    logits = tf.Variable(tf.zeros((len(batch["label"]), cfg.num_positions)))
    with tf.GradientTape() as tape:
        loss = compute_losses({"logits": logits}, batch, cfg)["ctr_loss"]
    gradient = tape.gradient(loss, logits).numpy()
    np.testing.assert_array_equal(gradient != 0, np.eye(cfg.num_positions)[batch["position"]])


def test_slot_interests(model, batch, cfg):
    ids = np.zeros_like(batch["history_ids"])
    ids[:, 0, :2] = [1, 2]
    model.population.assign(tf.ones_like(model.population))
    slots = model.slots(tf.range(cfg.num_positions))
    agg, target = model.interests(ids, model.items(batch["candidate_id"]), slots)
    agg2, target2 = model.interests(ids, model.items(batch["candidate_id"][::-1]), slots)
    np.testing.assert_array_equal(agg, agg2)
    np.testing.assert_array_equal(agg[:, 1:], 1.)
    np.testing.assert_array_equal(target[:, 1:], 0.)
    assert np.max(np.abs(target.numpy() - target2.numpy())) > 0


def test_schedule_and_schema(cfg, batch):
    assert [alpha_for_epoch(cfg, e) for e in range(1, 6)] == [0., .1, .2, .2, .2]
    with pytest.raises(ValueError, match="x_stat"):
        validate_arrays({k: v for k, v in batch.items() if k != "x_stat"}, cfg)
    with pytest.raises(ValueError, match="text_embedding"):
        validate_arrays(dict(batch, text_embedding=batch["x_stat"]), cfg)


def test_metrics():
    r = evaluate_predictions([0, 1, 1], [0., 1., .5], [0, 0, 1], 3)
    assert r["sample_weighted_position_auc"] == 1.
    assert r["position_auc_sample_coverage"] == 2 / 3
    assert r["overall"]["ece"] == pytest.approx(1 / 6)
    assert r["overall"]["pcoc"] == .75
    assert r["positions"][2]["ece"] is None


@pytest.mark.parametrize("variant", VARIANTS)
def test_all_variants(cfg, batch, variant):
    cfg = replace(cfg, variant=variant)
    out = build_model(cfg)(batch, training=True)
    assert np.isfinite(float(compute_losses(out, batch, cfg)["loss"]))
