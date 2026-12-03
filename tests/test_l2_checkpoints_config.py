from omegaconf import OmegaConf

from src.config import compose


def test_l2_changes_only_loop_count_from_l4_checkpoint_run():
    reference = compose([
        "policy=dit_looped_deepsup_xsa", "policy.n_loops=4",
        "train.epochs=1000", "train.max_steps=50000", "train.eval_every=20",
        "eval.n_train=2", "eval.n_test=50", "eval.batch_size=1",
    ])
    actual = compose(["+experiment=l2_deepsup_xsa_checkpoints"])
    assert actual.policy.n_loops == 2
    reference.policy.n_loops = 2
    assert OmegaConf.to_container(actual, resolve=True) == OmegaConf.to_container(reference, resolve=True)
