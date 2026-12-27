"""Smart-contract invariants, executed in a real EVM (ethereumjs; Prague and Cancun rules). v2 registry."""
import shutil

import pytest

from experiments import evm

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

H = "0x" + "ab" * 32
PK = "0x" + "22" * 1952
PK2 = "0x" + "33" * 1952


def reg(i, pk=PK, valid_from=1, sender="reg"):
    return {"from": sender, "fn": "registerKey", "args": [f"@{i}", pk, H, valid_from]}


def test_registry_is_append_only_and_registrar_controlled():
    txs = [
        reg(0, sender=1),                         # non-registrar -> revert
        {"from": 0, "fn": "submitUpdate", "args": [1, H, "0x11"]},   # not admitted -> revert
        reg(0),                                   # ok
        reg(0, PK2, valid_from=1),                # rotation must start later -> revert
        reg(0, PK2, valid_from=5),                # rotation appended -> ok (old record kept)
        reg(1, pk="0x"),                          # empty key -> revert
        {"from": 0, "fn": "submitUpdate", "args": [1, H, "0x" + "11" * 3309]},
        {"from": 0, "fn": "submitUpdate", "args": [1, H, "0x" + "11" * 3309]},   # duplicate -> revert
    ]
    out = evm.run(txs, n_hospitals=2, hardfork="prague")
    assert out["status"] == ["revert", "revert", "ok", "revert", "ok", "revert", "ok", "revert"]


def test_rounds_must_advance_by_one_and_eip7623_floor():
    txs = [
        {"from": "agg", "fn": "anchorRound", "args": [5, H, H, 4]},           # skipping rounds -> revert
        {"from": "agg", "fn": "anchorRound", "args": [1, H, H, 4]},           # ok
        {"from": "agg", "fn": "anchorRoundCompact", "args": [1, H, H, 4]},    # same round -> revert
        {"from": "agg", "fn": "anchorRoundCompact", "args": [2, H, H, 4]},    # ok
        {"from": 1, "fn": "anchorRound", "args": [3, H, H, 4]},               # not aggregator -> revert
        {"from": "agg", "fn": "submitBatch", "args": [3, H, "0x" + "11" * 3309 * 4]},   # ok
    ]
    pr = evm.run(txs, n_hospitals=2, hardfork="prague")
    ca = evm.run(txs, n_hospitals=2, hardfork="cancun")
    assert pr["status"] == ["revert", "ok", "revert", "ok", "revert", "ok"]
    assert pr["gas"][5] > ca["gas"][5]          # calldata-heavy batch pays the EIP-7623 floor
    assert pr["gas"][1] == ca["gas"][1]          # small anchor is unaffected by the floor
    assert pr["gas"][3] < pr["gas"][1]           # compact anchor writes fewer slots


def _key_record(ret_hex):
    """Decode keyAt's return value: (bytes32 keyHash, bytes32 approvalHash, uint64 validFrom)."""
    x = ret_hex[2:]
    return x[0:64], x[64:128], int(x[128:192], 16)


def test_key_cannot_be_backdated_over_anchored_rounds():
    """Round-2 review M2: even the registrar (or a forger of its ECDSA key) cannot change the key
    that was valid for a round already anchored."""
    anchor = lambda r: {"from": "agg", "fn": "anchorRoundCompact", "args": [r, H, H, 4]}
    key_at = lambda r: {"from": "reg", "fn": "keyAt", "args": ["@0", r]}
    txs = [
        reg(0, valid_from=1),                     # 0 ok
        anchor(1), anchor(2), anchor(3),          # 1-3 rounds 1..3 anchored
        reg(0, PK2, valid_from=2),                # 4 back-dated over anchored round 2 -> revert
        reg(0, PK2, valid_from=3),                # 5 equal to last anchored round -> revert
        reg(1, PK2, valid_from=1),                # 6 first key of a new hospital, back-dated -> revert
        reg(0, PK2, valid_from=4),                # 7 next round -> ok
        key_at(3), key_at(4), key_at(9), key_at(1), key_at(0),   # 8-12
    ]
    out = evm.run(txs, n_hospitals=2, hardfork="prague")
    assert out["status"][:8] == ["ok"] * 4 + ["revert"] * 3 + ["ok"]
    k3, k4, k9, k1, k0 = (_key_record(r) for r in out["ret"][8:13])
    assert k3 == k1 and k3[2] == 1                # rounds 1..3 keep the original key
    assert k4 == k9 and k4[2] == 4 and k4[0] != k3[0]   # rotation takes effect from round 4
    assert k0 == ("0" * 64, "0" * 64, 0)          # no key before the first validity round


def test_zero_update_hash_rejected():
    """REV-PM-1: the zero hash is the 'not submitted' sentinel, so it must not be accepted."""
    txs = [
        reg(0),
        {"from": 0, "fn": "submitUpdate", "args": [1, "0x" + "00" * 32, "0x11"]},   # zero hash -> revert
        {"from": 0, "fn": "submitUpdate", "args": [1, H, "0x11"]},                  # ok
    ]
    out = evm.run(txs, n_hospitals=2, hardfork="prague")
    assert out["status"] == ["ok", "revert", "ok"]
