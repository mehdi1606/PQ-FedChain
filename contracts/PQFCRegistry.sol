// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

/// @title PQ-FedChain registry and round anchor (v2, post-review)
/// @notice Post-quantum signatures are verified off-chain (by the aggregator, validators and
///         auditors); this contract records hospital keys, per-update submissions (baseline
///         designs D1/D1k/D2/D4/D6), batched on-chain submissions (D5) and per-round anchors
///         (D3 full record, D3c compact single-slot commitment).
/// @dev v2 changes (review items R2, DA-M5, R2-W8): keys are registered only by the consortium
///      registrar, are append-only with a validity start round (rotation without overwrite), and
///      each registration commits to the hash of an off-chain approval statement signed with
///      ML-DSA by a quorum of consortium members, so auditors can detect a registration that was
///      forged through the classical registrar account. Rounds must advance by exactly one.
/// @dev v3 changes (round-2 review M2, REV-PM-1): a key record may only start in a round that
///      has not been anchored yet (validFrom > lastAnchoredRound), so the key valid for an
///      already-anchored round can never be changed, even through a forged registrar key; and a
///      zero update hash is rejected, so the zero sentinel cannot be used to submit twice.
contract PQFCRegistry {
    address public immutable aggregator;
    address public immutable registrar;
    uint64 public lastAnchoredRound;

    struct Anchor {
        bytes32 updatesRoot;
        bytes32 modelHash;
        uint16 nUpdates;
    }

    struct KeyRecord {
        bytes32 keyHash;       // keccak256(ML-DSA public key)
        bytes32 approvalHash;  // hash of the ML-DSA-quorum-signed registration statement (off-chain)
        uint64 validFrom;      // first round in which this key is valid
    }

    mapping(address => bool) public admitted;
    mapping(address => KeyRecord[]) private keyHistory;
    mapping(uint64 => mapping(address => bytes32)) public updateHash;   // round => hospital => H(y)
    mapping(uint64 => Anchor) public anchors;
    mapping(uint64 => bytes32) public compactAnchors;                   // round => H(root, modelHash, n)
    mapping(uint64 => bytes32) public batchRoots;                       // round => root of batched data

    event KeyRegistered(address indexed hospital, bytes32 keyHash, bytes32 approvalHash, uint64 validFrom);
    event UpdateSubmitted(uint64 indexed round, address indexed hospital, bytes32 updateHash, bytes32 sigHash);
    event RoundAnchored(uint64 indexed round, bytes32 updatesRoot, bytes32 modelHash, uint16 nUpdates);
    event BatchSubmitted(uint64 indexed round, bytes32 updatesRoot, bytes32 dataHash);

    error AlreadySubmitted();
    error NotAggregator();
    error NotRegistrar();
    error NotAdmitted();
    error RoundNotNext();
    error EmptyKey();
    error ValidityNotIncreasing();
    error ValidityInPast();
    error ZeroHash();

    constructor(address aggregator_, address registrar_) {
        aggregator = aggregator_;
        registrar = registrar_;
    }

    // ------------------------------------------------------------------ key registry

    /// @notice Registrar admits a hospital and appends a key record; earlier records stay readable.
    function registerKey(address hospital, bytes calldata pk, bytes32 approvalHash, uint64 validFrom) external {
        if (msg.sender != registrar) revert NotRegistrar();
        if (pk.length == 0) revert EmptyKey();
        KeyRecord[] storage h = keyHistory[hospital];
        if (validFrom <= lastAnchoredRound) revert ValidityInPast();   // no back-dating over anchored rounds
        if (h.length != 0 && validFrom <= h[h.length - 1].validFrom) revert ValidityNotIncreasing();
        admitted[hospital] = true;
        bytes32 kh = keccak256(pk);
        h.push(KeyRecord(kh, approvalHash, validFrom));
        emit KeyRegistered(hospital, kh, approvalHash, validFrom);
    }

    /// @notice Key record valid for `hospital` at `round` (auditors check round r against it).
    function keyAt(address hospital, uint64 round) external view returns (KeyRecord memory rec) {
        KeyRecord[] storage h = keyHistory[hospital];
        for (uint256 i = h.length; i > 0; i--) {
            if (h[i - 1].validFrom <= round) return h[i - 1];
        }
    }

    function keyCount(address hospital) external view returns (uint256) {
        return keyHistory[hospital].length;
    }

    // ------------------------------------------------------------------ per-update designs

    /// @dev Signature travels in calldata for data availability; verified off-chain.
    function submitUpdate(uint64 round, bytes32 h, bytes calldata sig) external {
        _record(round, h, sig);
    }

    /// @dev Design D1k: public key re-sent every round.
    function submitUpdateWithKey(uint64 round, bytes32 h, bytes calldata sig, bytes calldata pk) external {
        if (pk.length == 0) revert EmptyKey();
        _record(round, h, sig);
    }

    // ------------------------------------------------------------------ per-round designs

    /// @dev Design D3: full anchor record (three storage slots).
    function anchorRound(uint64 round, bytes32 updatesRoot, bytes32 modelHash, uint16 nUpdates) external {
        _advance(round);
        anchors[round] = Anchor(updatesRoot, modelHash, nUpdates);
        emit RoundAnchored(round, updatesRoot, modelHash, nUpdates);
    }

    /// @dev Design D3c: one storage slot committing to (root, modelHash, n); fields in the event.
    function anchorRoundCompact(uint64 round, bytes32 updatesRoot, bytes32 modelHash, uint16 nUpdates) external {
        _advance(round);
        compactAnchors[round] = keccak256(abi.encode(updatesRoot, modelHash, nUpdates));
        emit RoundAnchored(round, updatesRoot, modelHash, nUpdates);
    }

    /// @dev Design D5: aggregator batches all signed updates of a round into one transaction's
    ///      calldata (on-chain data availability, one intrinsic charge).
    function submitBatch(uint64 round, bytes32 updatesRoot, bytes calldata data) external {
        _advance(round);
        batchRoots[round] = updatesRoot;
        emit BatchSubmitted(round, updatesRoot, keccak256(data));
    }

    function _advance(uint64 round) private {
        if (msg.sender != aggregator) revert NotAggregator();
        if (round != lastAnchoredRound + 1) revert RoundNotNext();   // rounds start at 1, step 1
        lastAnchoredRound = round;
    }

    function _record(uint64 round, bytes32 h, bytes calldata sig) private {
        if (!admitted[msg.sender]) revert NotAdmitted();
        if (h == bytes32(0)) revert ZeroHash();
        if (updateHash[round][msg.sender] != bytes32(0)) revert AlreadySubmitted();
        updateHash[round][msg.sender] = h;
        emit UpdateSubmitted(round, msg.sender, h, keccak256(sig));
    }
}
