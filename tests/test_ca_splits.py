from ca.splits import make_manifest, make_v2_manifest


def test_manifest_is_reproducible_and_has_disjoint_rule_splits():
    first = make_manifest(rng_seed=123)
    second = make_manifest(rng_seed=123)
    assert first == second
    assert len(first["train_rules"]) == 200
    assert len(first["validation_rules"]) == 28
    assert len(first["test_rules"]) == 28
    assert not set(first["train_rules"]) & set(first["validation_rules"])
    assert not set(first["train_rules"]) & set(first["test_rules"])
    assert not set(first["validation_rules"]) & set(first["test_rules"])
    assert len(first["train_seed_rows"]) == 32
    assert len(first["eval_seed_rows"]) == 32


def test_v2_manifest_has_periodic_isolated_seed_pools():
    manifest = make_v2_manifest(
        width=64,
        num_train_seeds=16,
        num_validation_seeds=8,
        num_test_seeds=8,
        rng_seed=7,
    )
    assert manifest["version"] == 2
    assert manifest["boundary"] == "periodic"
    assert len(manifest["train_seed_rows"]) == 16
    assert len(manifest["validation_seed_rows"]) == 8
    assert len(manifest["test_seed_rows"]) == 8
    assert len(set(manifest["train_rules"] + manifest["validation_rules"] + manifest["test_rules"])) == 256
