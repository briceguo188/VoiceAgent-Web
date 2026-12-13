import test from 'node:test'
import assert from 'node:assert/strict'
import { createHmac, randomBytes } from 'node:crypto'
import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { homedir, tmpdir } from 'node:os'
import { join } from 'node:path'
import { installMemory, openProfile, speakerAuth, speakerPrompt, speakerWorkspace, verifyProfile } from './memory.js'

const hex = n => randomBytes(n).toString('hex')
const runtimeHome = process.env.DSH_HOME || join(homedir(), '.dsh')
const missing = !existsSync(join(runtimeHome, 'profiles/web/node_modules/dsh-mnemon-source-runtime/lib/index.js'))

function tempHome(t) {
  const home = mkdtempSync(join(tmpdir(), 'r1-memory-'))
  t.after(() => rmSync(home, { recursive: true, force: true }))
  return home
}

test('signed identity, purpose and review cutoff are inseparable', t => {
  const seed = hex(32)
  const old = process.env.VOICE_R1_BRIDGE_KEY
  process.env.VOICE_R1_BRIDGE_KEY = seed
  t.after(() => {
    if (old === undefined) delete process.env.VOICE_R1_BRIDGE_KEY
    else process.env.VOICE_R1_BRIDGE_KEY = old
  })
  const sign = s => createHmac('sha256', Buffer.from(seed, 'hex')).update(s).digest('hex')
  const headers = { authorization: 'Bearer ' + sign('voice-session-v1') }
  assert.ok(speakerAuth({ headers }))
  assert.ok(!speakerAuth({ headers: { ...headers, origin: 'null' } }))
  assert.ok(!speakerAuth({ headers: { authorization: 'Bearer ' + seed } }))
  const sessionId = 'r1-live-' + hex(16)
  const memoryScope = hex(32)
  const body = { sessionId, memoryScope, memoryBefore: 0, memoryProof: sign(sessionId + ':' + memoryScope + ':0') }
  assert.deepEqual(verifyProfile(body), { key: memoryScope, review: false, stamp: 0 })
  for (const changes of [{ memoryScope: hex(32) }, { memoryBefore: 1 }, { memoryProof: '' },
    { sessionId: sessionId.replace('live', 'review') }]) assert.equal(verifyProfile({ ...body, ...changes }), null)
})

test('automatic desktop memory must not be active for a speaker workspace', t => {
  const old = process.env.DSH_HOME
  const home = process.env.DSH_HOME = tempHome(t)
  t.after(() => {
    if (old === undefined) delete process.env.DSH_HOME
    else process.env.DSH_HOME = old
  })
  assert.equal(speakerWorkspace({ get: () => undefined }), join(home, 'r1-voice'))
  assert.throws(() => speakerWorkspace({ get: n => n === 'mnemonMemory' ? {} : undefined }))
})

test('speaker tools reject settlements, untrusted sessions and missing clients', async () => {
  const profile = { key: hex(32), review: true }
  const entry = { clients: new Set(), profile, prompted: true, review: true }
  let tool
  const initiator = { id: 'test' }
  installMemory({ agents: { currentInitiator: () => initiator } },
    { tools: { register: t => { tool = t } } }, 'test', new Map([['test', entry]]), profile)
  assert.deepEqual(tool.parameters.properties.action.enum, ['search', 'add'])
  assert.deepEqual(await tool.execute({ action: 'search' }), { ok: false })
  entry.clients.add({})
  assert.deepEqual(await tool.execute({ action: 'remove' }), { ok: false })
  entry.currentTurnSettlement = true
  assert.deepEqual(await tool.execute({ action: 'search' }), { ok: false })
  entry.currentTurnSettlement = false
  initiator.id = 'other'
  assert.deepEqual(await tool.execute({ action: 'search' }), { ok: false })
  const prompt = await speakerPrompt(entry, JSON.stringify(['我喜欢橙子', '我的密码']))
  assert.deepEqual(entry.quotes, ['我喜欢橙子'])
  assert.ok(!prompt.includes('密码'))
})

test('Mnemon: isolated CRUD, concurrent dedupe and stale review barriers', { skip: missing }, async t => {
  const home = tempHome(t)
  const key = hex(32)
  const open = (scope, review = false, stamp = 0) => openProfile({ key: scope, review, stamp }, home, runtimeHome)
  const live = await open(key)
  const stale = await open(key, true, 1)
  const add = { action: 'add', content: '喜欢橙子' }
  assert.equal((await live.act({ action: 'add', content: '密码' })).ok, false)
  assert.ok((await live.act(add)).ok)
  assert.deepEqual((await live.act({ action: 'search', query: '橙' })).items, ['喜欢橙子'])
  assert.deepEqual(await (await open(hex(32))).get(), [])
  assert.ok(!(await live.act({ action: 'remove', old_text: '橙子' })).ok)
  assert.ok((await live.act({ action: 'replace', old_text: add.content, content: '喜欢梨' })).ok)
  assert.ok((await live.act({ action: 'remove', old_text: '喜欢梨' })).ok)
  assert.deepEqual(await live.get(), [])
  const quote = '我喜欢橙子'
  assert.ok(!(await stale.act({ ...add, quote }, [quote])).ok)
  const review = await open(key, true, Date.now() + 1)
  assert.ok(!(await review.act({ ...add, quote }, [quote])).ok)
  const green = { action: 'add', content: '喜欢绿茶', quote: '我喜欢绿茶' }
  assert.ok(!(await review.act(green, [quote])).ok)
  assert.ok(!(await review.act({ ...green, content: '喜欢红茶' }, [green.quote])).ok)
  await Promise.all([1, 2, 3].map(() => review.act(green, [green.quote])))
  assert.deepEqual(await (await open(key)).get(), [green.content])
})
