import test from 'node:test'
import assert from 'node:assert/strict'
import {installRing,installShadowRing} from './ring.js'

function harness() {
  let initiator = 'root'
  const entry = {r1:true,sessionId:'root',profile:{key:'e'.repeat(64)},review:false,
    turnCount:3,clients:new Set([1]),ringDelegates:new Map([['child',3]])}
  const entries = new Map([['root', entry]])
  function register(tool,{when}) {
    return {allowed:()=>when({agent:{id:initiator}}), run:args=>tool.execute(args)}
  }
  const ctx = {tools:{register},agents:{currentInitiator:()=>({id:initiator}),
    get:id=>({session:{header:{parentSession:id === 'nested' ? 'child' : 'root'}}})}}
  const calls = []
  const call = (kind,args)=>{calls.push({kind,args});return {report:'sent'}}
  const front = installRing(ctx,{tools:{register}},'root',entries,entry.profile,call)
  const back = installShadowRing(ctx,entries,(e,k,a)=>{assert.equal(e,entry);return call(k,a)})
  return {entry,entries,front,back,calls,as:id=>{initiator=id}}
}

test('front end: recognized physical client and exact argument set only',async()=>{
  const t = harness()
  assert.equal(t.front.allowed(),true)
  assert.equal(t.back.allowed(),false)
  assert.equal((await t.front.run({action:'configure',quiet_start:'22:30',quiet_end:'07:00'})).report,'sent')
  for (const args of [{action:'on',device:'other'}, {action:'color'}, null,
    {action:'configure',quiet_start:'22:30',quiet_end:'22:30'},
    {action:'configure',quiet_start:'24:00',quiet_end:'08:00'}]) await t.front.run(args)
  t.entry.review=true
  await t.front.run({action:'off'})
  t.entry.review=false
  t.entry.profile={key:'c'.repeat(64)}
  await t.front.run({action:'off'})
  t.as('other')
  await t.front.run({action:'off'})
  assert.equal(t.calls.length,1)
})

test('only an authorized, live, direct shadow may control the current R1',async()=>{
  const t = harness()
  t.as('child')
  assert.equal(t.back.allowed(),true)
  assert.equal(t.front.allowed(),false)
  await t.front.run({action:'on'})
  await t.back.run({action:'off'})
  assert.deepEqual(t.calls,[{kind:'light',args:{action:'off'}}])
  await t.back.run({action:'configure',quiet_start:'22:00',quiet_end:'06:00'})
  await t.back.run({action:'auto'})
  t.as('nested')
  t.entry.ringDelegates.set('nested',3)
  await t.back.run({action:'on'})
  t.as('unknown')
  await t.back.run({action:'on'})
  t.as('child')
  t.entry.turnCount++
  await t.back.run({action:'on'})
  t.entry.turnCount--
  t.entry.currentTurnSettlement=true
  await t.back.run({action:'on'})
  t.entry.currentTurnSettlement=false
  t.entry.clients.clear()
  await t.back.run({action:'on'})
  assert.equal(t.calls.length,1)
})

test('no authority for a browser, guest or disconnected or replaced session',async()=>{
  for (const patch of [{r1:false},{profile:null},{review:true},{profile:{key:'guest'}},{clients:new Set()}]) {
    const t=harness()
    Object.assign(t.entry,patch)
    await t.front.run({action:'off'})
    t.as('child')
    await t.back.run({action:'off'})
    assert.equal(t.calls.length,0)
  }
})
