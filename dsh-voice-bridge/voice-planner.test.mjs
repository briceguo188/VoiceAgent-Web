import test from 'node:test'
import assert from 'node:assert/strict'
import {randomBytes} from 'node:crypto'
import {mkdtempSync, rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {civil, confirm, dueRule, parseCron} from './voice-time.js'
import {createPlanner,makeStore} from './voice-planner.js'

const cn=s=>Date.parse(s.replace(' ','T')+':00+08:00')
const one=cn('2026-12-13 01:00')
test('nearest future morning, explicit tomorrow, midnight rollover, stale and invalid dates',()=>{
  const now=dueRule({time:'08:00'},one).due
  assert.equal(civil(now),'2026-12-13 08:00')
  assert.equal(confirm(one,now),'现在是凌晨1点，今天早上8点我会提醒你。')
  assert.equal(civil(dueRule({time:'08:00',day:'tomorrow'},one).due),'2026-12-14 08:00')
  assert.equal(civil(dueRule({time:'08:00'},now).due),'2026-12-14 08:00')
  assert.equal(civil(dueRule({time:'00:00'},cn('2026-12-31 23:59')).due),'2027-01-01 00:00')
  assert.throws(()=>dueRule({time:'00:30',day:'today'},one))
  assert.throws(()=>dueRule({time:'08:00',date:'2027-02-29'},one))
})
test('weekday/weekend, calendar skips, cron union and 08:00 inclusive / 22:00 exclusive',()=>{
  const check=(rule,expected,start=one)=>assert.equal(civil(dueRule(rule,start).due),expected)
  check({time:'07:58',repeat:'weekdays'},'2026-12-14 07:58')
  check({time:'08:00',repeat:'weekends'},'2026-12-13 08:00')
  check({time:'08:00',repeat:'weekly',weekdays:[3,6]},'2026-12-16 08:00')
  check({time:'07:00',repeat:'monthly',monthday:31},'2027-03-31 07:00',cn('2027-02-10 11:00'))
  check({repeat:'cron',cron:'30 7 1 * 1'},'2026-12-14 07:30')
  check({repeat:'cron',cron:'30 7 29 2 *'},'2028-02-29 07:30')
  const every={repeat:'interval',interval_hours:1,quiet_from:'22:00',quiet_to:'08:00'}
  check(every,'2026-12-13 08:00')
  check(every,'2026-12-14 08:00',cn('2026-12-13 21:00'))
  check({...every,interval_hours:3},'2026-12-13 11:00',cn('2026-12-13 08:01'))
  check({repeat:'interval',interval_hours:7},'2026-12-13 08:00')
  check({repeat:'cron',cron:'20 */2 * * *',quiet_from:'22:00',quiet_to:'08:00'},'2026-12-13 08:20')
})
test('bad rules are rejected, never evaluated as commands',()=>{
  for(const v of ['* * * * 9','* * 31 2 *','0 * * * */0','* * * * * echo','0 24 * * *','@daily','0 8 1 * 9','0 2/4 * * *'])
    assert.throws(()=>parseCron(v).next(one))
  for(const a of [{repeat:'weekly',time:'08:00',weekdays:[9]},{time:'25:00'},{time:'08:00',day:'next'},
    {repeat:'interval',interval_hours:0},{repeat:'interval',interval_hours:1,quiet_from:'22:00'},
    {repeat:'cron',cron:'* * * * *',quiet_from:'08:30',quiet_to:'22:00'}])assert.throws(()=>dueRule(a,one))
})
function setup(t){
  const directory=mkdtempSync(join(tmpdir(),'r1-clock-'))
  t.after(()=>rmSync(directory,{recursive:true,force:true}))
  const store=makeStore(directory), rows=new Map(), handles=new Map(), packets=[],at={time:one}
  const service={
    async create(a){const id='schedule-'+rows.size, r={...a,status:'active',id,scheduledAt:new Date(one+3600000).toISOString()};rows.set(id,r);return r},
    async view({id}){return rows.get(id)},
    async edit({id}){return {deleted:rows.delete(id)}}
  }
  const spawn=async a=>{
    const id=a.sessionId||a.resumeSessionId
    await a.setup({tools:{restrict:r=>assert.deepEqual(r.allow,['voice_get_weather'])}})
    const h={agent:{id,session:{id}},async dispose(){handles.delete(id)}}
    handles.set(id,h);return h
  }
  const agent={id:'a'}
  const ctx={get:k=>k==='schedule'?service:null,sessions:{flush:async()=>true},tools:{schemas:()=>[]},
    agents:{create:spawn,resume:spawn,get:id=>handles.get(id)?.agent,currentInitiator:()=>agent}}
  const sessions=new Map(), config={run:false,store,now:()=>at.time,send:async(k,b)=>{packets.push([k,b]);return {ok:true}}}
  const planner=createPlanner(ctx,sessions,config)
  function login(id){
    const profile={key:randomBytes(32).toString('hex')},entry={profile,clients:new Set([1]),cwd:directory,
      turnCount:1,agent:{options:{provider:'offline',model:'dummy'}}}
    entry.voiceRequest='请每小时提醒我喝水并安排一个定时任务'
    const tools={}
    sessions.set(id,entry)
    planner.install({tools:{register:def=>tools[def.name]=def.execute}},id,profile)
    return {entry,...tools}
  }
  return {at,packets,planner,agent,login,rows,handles,store,directory,ctx,sessions,config}
}
test('alarms survive restart, do not call DSH, suppress duplicates and missed schedules',async t=>{
  const x=setup(t), a=x.login('a')
  const spec={action:'create',repeat:'interval',interval_hours:1,quiet_from:'22:00',quiet_to:'08:00',label:'喝水'}
  const r=await a.voice_alarm(spec)
  assert.equal(r.ok,true); assert.equal((await a.voice_alarm(spec)).id,r.id)
  assert.equal(x.rows.size,0)
  const resume=createPlanner(x.ctx,x.sessions,{...x.config,store:makeStore(x.directory)})
  x.at.time=cn('2026-12-13 08:00')
  await resume.tick();await resume.tick()
  assert.equal(x.packets.length,1);assert.equal(x.packets[0][1].label,'喝水')
  x.at.time=cn('2026-12-13 23:00')
  await resume.tick(); assert.equal(x.packets.length,1)
})
test('real tool registrations: personal history, anonymous and settlement denials',async t=>{
  const x=setup(t), a=x.login('a'), b=x.login('b')
  const visitor={}
  x.planner.install({tools:{register:def=>visitor[def.name]=1}},'x',null)
  assert.deepEqual(visitor,{})
  x.planner.child(a.entry,'child',1,'测试会话','assistant','介绍雪花形成的过程。')
  x.planner.child(a.entry,'child2',2,'孙会话','assistant','介绍冰晶。')
  x.planner.child(a.entry,'child2',2,'敏感信息','assistant','请记住验证码。')
  const hit=await a.voice_history({action:'search',query:'雪花'})
  assert.equal(hit.items.length,1)
  assert.equal((await a.voice_history({action:'read',id:hit.items[0].id})).items.length,1)
  assert.equal((await a.voice_history({action:'list'})).items.length,2)
  a.entry.currentTurnSettlement=true
  assert.equal((await a.voice_history({action:'list'})).ok,false)
  x.agent.id='b'
  assert.equal((await b.voice_history({action:'list'})).items.length,0)
  assert.equal((await a.voice_alarm({action:'list'})).ok,false)
})
test('native DSH schedules: separate worker; owner-only inbox, list and cancellation',async t=>{
  const x=setup(t), a=x.login('a'), b=x.login('b')
  const spec={action:'create',time:'08:00',repeat:'weekdays',instruction:'整理一句晨间寄语'}
  const r=await a.voice_schedule(spec)
  assert.equal(r.ok,true);assert.equal(x.rows.size,1)
  const first=[...x.rows.values()][0]
  assert.equal(first.timing.cron.expression,'0 8 * * 1-5')
  const id=first.target.sessionId
  assert.equal((await x.planner.resolve(id,()=>null)).id,id)
  for(const e of [
    {type:'user/message',data:{message:{source:{kind:'schedule'},id:'msg'}}},
    {type:'assistant/message',data:{message:{content:[{type:'text',text:'早上好，今天也要加油！'}]}}},
    {type:'turn/end',data:{reason:{kind:'completed'}}}
  ])x.planner.event({id},e)
  assert.equal(x.packets.length,0)
  assert.equal(x.planner.inbox(b.entry),'')
  assert.match(x.planner.inbox(a.entry),/加油/)
  x.planner.delivered(a.entry)
  assert.equal(x.planner.inbox(a.entry),'')
  x.agent.id='b'
  assert.equal((await b.voice_schedule({action:'list'})).items.length,0)
  assert.equal((await b.voice_schedule({action:'cancel',id:r.id})).ok,false)
  x.agent.id='a'
  a.entry.voiceRequest='取消这个任务'
  assert.equal((await a.voice_schedule({action:'cancel',id:r.id})).ok,true)
  assert.equal(x.rows.size,0);assert.equal(x.handles.size,0)
  await assert.rejects(x.planner.resolve(id,()=>null))
})

test('tool input follows the actual request, not a model-invented next day',async t=>{
  const x=setup(t), a=x.login('a')
  a.entry.voiceRequest='早上八点叫醒我'
  const r=await a.voice_alarm({action:'create',time:'08:00',day:'tomorrow'})
  assert.match(r.report,/现在是凌晨1点，今天早上8点我会提醒你。/)
  a.entry.voiceRequest='明天早上八点叫醒我'
  const other=await a.voice_alarm({action:'create',time:'08:00'})
  assert.match(other.report,/明天早上8点/)
  assert.equal((await a.voice_schedule({action:'create',repeat:'cron',cron:'0,30,31 * * * *',instruction:'查看天气'})).ok,false)
  assert.equal(x.rows.size,0)
})
test('local wakeup clock requires a device receipt and never calls an agent',async t=>{
  const x=setup(t), a=x.login('a')
  const sent=[]
  const native=createPlanner(x.ctx,x.sessions,{...x.config,alarm:async(e,v)=>{
    sent.push(v)
    return {report:sent.length===1?'已设置闹钟':'未确认'}
  }})
  const tools={}
  native.install({tools:{register:def=>tools[def.name]=def.execute}},'a',a.entry.profile)
  assert.match((await tools.voice_alarm({action:'create',time:'08:00',label:'叫我起床'})).report,/今天早上8点/)
  assert.equal(sent[0].date,'2026-12-13')
  assert.equal((await tools.voice_alarm({action:'create',time:'08:01'})).ok,false)
  assert.equal(x.rows.size,0)
  assert.equal(x.store.state.jobs.length,0)
})
test('cold resume restores only this job, refuses extra tools and other workspaces',async t=>{
  const x=setup(t), a=x.login('a')
  const r=await a.voice_schedule({action:'create',time:'08:00',repeat:'daily',instruction:'准备晨间寄语'})
  assert.equal(r.ok,true)
  const [j]=x.store.state.jobs
  x.handles.clear()
  const reboot=workspace=>createPlanner(x.ctx,x.sessions,{...x.config,workspace,store:makeStore(x.directory)})
  await assert.rejects(reboot(()=>x.directory+'-other').resolve(j.sid,()=>null))
  x.ctx.tools.schemas=()=>[{name:'unexpected'}]
  await assert.rejects(reboot(()=>x.directory).resolve(j.sid,()=>null))
  assert.equal(x.handles.size,0)
  x.ctx.tools.schemas=()=>[{name:'voice_get_weather'}]
  const planner=reboot(()=>x.directory)
  assert.equal((await planner.resolve(j.sid,()=>null)).id,j.sid)
  await assert.rejects(planner.resolve('r1-job-untracked',()=>null))
  assert.equal(await planner.resolve('ordinary',()=>42),42)
})
