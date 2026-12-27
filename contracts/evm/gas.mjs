// Execute PQFCRegistry transactions in a local EVM (ethereumjs) and report gas from receipts.
// Input (stdin, JSON): {"hardfork": "prague"|"cancun", "n_hospitals": N,
//   "txs": [{"from": "agg"|"reg"|<hospital index>, "fn": "...", "args": [...]}, ...]}
//   args: uint64/uint16 as numbers, bytes32/bytes as 0x-hex strings,
//   addresses as 0x-hex or "@<account>" (e.g. "@0" = hospital 0, "@agg").
// Output (stdout, JSON): {"solc": ..., "hardfork": ..., "deploy_gas": g, "gas": [g_tx...], "status": [...],
//   "ret": [0x-hex return data per tx]}  (ret lets tests read view functions such as keyAt)
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import solc from 'solc'
import sha3 from 'js-sha3'
import { createVM, runTx } from '@ethereumjs/vm'
import { Common, Hardfork, Mainnet } from '@ethereumjs/common'
import { createFeeMarket1559Tx } from '@ethereumjs/tx'
import { createBlock } from '@ethereumjs/block'
import { Account, createAddressFromPrivateKey, hexToBytes, bytesToHex, createAddressFromString } from '@ethereumjs/util'

const here = path.dirname(fileURLToPath(import.meta.url))
const source = readFileSync(path.join(here, '..', 'PQFCRegistry.sol'), 'utf8')

function compile() {
  const input = {
    language: 'Solidity',
    sources: { 'PQFCRegistry.sol': { content: source } },
    settings: { optimizer: { enabled: true, runs: 200 }, evmVersion: 'cancun',
      outputSelection: { '*': { '*': ['abi', 'evm.bytecode.object'] } } },
  }
  const out = JSON.parse(solc.compile(JSON.stringify(input)))
  const errs = (out.errors || []).filter(e => e.severity === 'error')
  if (errs.length) throw new Error(errs.map(e => e.formattedMessage).join('\n'))
  const c = out.contracts['PQFCRegistry.sol'].PQFCRegistry
  return { abi: c.abi, bytecode: c.evm.bytecode.object }
}

// ---- minimal ABI encoding for the types used by the contract
const pad32 = hex => hex.padStart(64, '0')
const encUint = v => pad32(BigInt(v).toString(16))
const encBytes32 = h => { const x = h.replace(/^0x/, ''); if (x.length !== 64) throw new Error('bytes32'); return x }
function encDynBytes(h) {
  const x = h.replace(/^0x/, '')
  const len = x.length / 2
  const padded = x.padEnd(Math.ceil(len / 32) * 64, '0')
  return encUint(len) + padded
}
function encodeCall(abi, fn, args, addrOf = x => x) {
  const f = abi.find(e => e.type === 'function' && e.name === fn)
  if (!f) throw new Error('no function ' + fn)
  const sig = `${fn}(${f.inputs.map(i => i.type).join(',')})`
  const selector = sha3.keccak256(sig).slice(0, 8)
  let head = '', tail = ''
  const headLen = 32 * f.inputs.length
  f.inputs.forEach((inp, k) => {
    const v = typeof args[k] === 'string' && args[k].startsWith('@') ? addrOf(args[k].slice(1)) : args[k]
    if (inp.type === 'bytes') {
      head += encUint(headLen + tail.length / 2)
      tail += encDynBytes(v)
    } else if (inp.type === 'bytes32') head += encBytes32(v)
    else if (/^uint/.test(inp.type) || inp.type === 'address') head += inp.type === 'address' ? pad32(v.replace(/^0x/, '')) : encUint(v)
    else throw new Error('type ' + inp.type)
  })
  return '0x' + selector + head + tail
}

function keyFor(i) { // deterministic dev keys: 0x..01 aggregator, 0x..(i+2) hospitals
  return hexToBytes('0x' + pad32((BigInt(i) + 1n).toString(16)))
}

async function main() {
  const req = JSON.parse(readFileSync(0, 'utf8'))
  const hf = { prague: Hardfork.Prague, cancun: Hardfork.Cancun }[req.hardfork]
  if (!hf) throw new Error('hardfork must be prague or cancun')
  const common = new Common({ chain: Mainnet, hardfork: hf })
  const vm = await createVM({ common })
  const block = createBlock({ header: { baseFeePerGas: 7n, gasLimit: 60_000_000n, number: 1n,
    timestamp: 1n, excessBlobGas: 0n, blobGasUsed: 0n } }, { common })
  const keys = { agg: keyFor(0), reg: keyFor(1000) }
  for (let i = 0; i < req.n_hospitals; i++) keys[i] = keyFor(i + 1)
  const nonces = {}
  for (const [name, k] of Object.entries(keys)) {
    await vm.stateManager.putAccount(createAddressFromPrivateKey(k), new Account(0n, 10n ** 24n))
    nonces[name] = 0n
  }
  const { abi, bytecode } = compile()
  const aggAddr = createAddressFromPrivateKey(keys.agg).toString()
  const regAddr = createAddressFromPrivateKey(keys.reg).toString()
  const ctorArg = pad32(aggAddr.replace(/^0x/, '')) + pad32(regAddr.replace(/^0x/, ''))
  const addrOf = name => createAddressFromPrivateKey(keys[name]).toString()
  const send = async (from, to, data) => {
    const tx = createFeeMarket1559Tx({ nonce: nonces[from], maxFeePerGas: 10n, maxPriorityFeePerGas: 1n,
      gasLimit: 30_000_000n, to, data, value: 0n, chainId: 1n }, { common }).sign(keys[from])
    nonces[from] += 1n
    const r = await runTx(vm, { tx, block, skipBlockGasLimitValidation: true })
    return r
  }
  const dep = await send('agg', undefined, '0x' + bytecode + ctorArg)
  if (dep.execResult.exceptionError) throw new Error('deploy failed')
  const addr = dep.createdAddress
  const gas = [], status = [], ret = []
  for (const t of req.txs) {
    const r = await send(String(t.from), addr, encodeCall(abi, t.fn, t.args, addrOf))
    gas.push(Number(r.totalGasSpent))
    status.push(r.execResult.exceptionError ? 'revert' : 'ok')
    ret.push(bytesToHex(r.execResult.returnValue))
  }
  process.stdout.write(JSON.stringify({ solc: solc.version(), hardfork: req.hardfork,
    deploy_gas: Number(dep.totalGasSpent), gas, status, ret }))
}
main().catch(e => { console.error(e.stack || String(e)); process.exit(1) })
