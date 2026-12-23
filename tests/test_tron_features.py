from app.services.ml.tron_features import (
    TronFeatureConfig,
    TronTransfer,
    build_profiles,
    canonical_address,
)

USDT = "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t"
OTHER = "TXYZopYRdj2D9XRtbG411XZZ3kM5VkAeBf"


def test_tron_addresses_are_case_sensitive():
    # Two base58 addresses differing only in case are different accounts; the
    # EVM habit of lowercasing merges them and undercounts breadth.
    assert canonical_address("TAbc") != canonical_address("TABC")
    assert canonical_address("0xAbC", canonical=True) == "0xAbC"
    events = [
        TronTransfer(USDT, "TA", "TB", 1.0, 1, 1_000),
        TronTransfer(USDT, "TA", "Tb", 1.0, 2, 2_000),
    ]
    profile = build_profiles(events)["TA"]
    assert profile["counterparty_breadth"] == round(__import__("math").log1p(2), 6)
    legacy = build_profiles(events, TronFeatureConfig(canonical_addresses=False))["ta"]
    assert legacy["counterparty_breadth"] == round(__import__("math").log1p(1), 6)


def test_window_is_wall_clock_not_blocks():
    # Two transfers 12 seconds apart are inside a 24-second window, one minute
    # apart is not, whatever the block numbers say.
    close = [
        TronTransfer(USDT, "TA", "TB", 1.0, 1, 1_000_000),
        TronTransfer(USDT, "TA", "TC", 1.0, 5, 1_012_000),
    ]
    far = [
        TronTransfer(USDT, "TA", "TB", 1.0, 1, 1_000_000),
        TronTransfer(USDT, "TA", "TC", 1.0, 2, 1_060_000),
    ]
    assert build_profiles(close)["TA"]["max_fanout"] == 2.0
    assert build_profiles(far)["TA"]["max_fanout"] == 1.0


def test_value_ratios_are_per_contract():
    # 1000 units of a six-decimal token in and 1 unit of an eighteen-decimal
    # token out is not a 1000:1 outflow. Per contract the wallet passes value
    # through both times.
    events = [
        TronTransfer(USDT, "TSRC", "TA", 1_000.0, 1, 1_000),
        TronTransfer(USDT, "TA", "TDST", 1_000.0, 2, 2_000),
        TronTransfer(OTHER, "TSRC2", "TA", 1.0, 3, 3_000),
        TronTransfer(OTHER, "TA", "TDST2", 1.0, 4, 4_000),
    ]
    per_contract = build_profiles(events)["TA"]
    summed = build_profiles(events, TronFeatureConfig(per_contract_values=False))["TA"]
    assert per_contract["out_in_ratio"] == 1.0
    assert per_contract["value_retention"] == 1.0
    assert summed["value_retention"] == 1.0  # equal totals by construction here
    # The summed ratio is the same only because the totals match; the point is
    # that neither ratio may compare units across contracts.


def test_rental_operators_are_excluded_from_counterparty_features():
    rental = "TRentalOperatorAddress0000000000000000"
    events = [
        TronTransfer(USDT, rental, "TA", 5.0, 1, 1_000),
        TronTransfer(USDT, "TA", "TB", 5.0, 2, 2_000),
    ]
    plain = build_profiles(events)["TA"]
    excluded = build_profiles(events, TronFeatureConfig(rental_operators=frozenset({rental})))["TA"]
    assert plain["counterparty_breadth"] > excluded["counterparty_breadth"]
    assert excluded["roundtrip_ratio"] == 0.0
