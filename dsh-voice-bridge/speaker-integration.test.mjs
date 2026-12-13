// Exercise the bridge's real authenticated HTTP handler with a synthetic DSH host.
// No network, models, account profile, paired device or production clock.
import {test} from 'node:test'
import assert from 'node:assert/strict'
import {createHmac,randomBytes} from 'node:crypto'
import {EventEmitter} from 'node:events'
import {mkdtempSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {apply} from './index.js'

const hex=n=>randomBytes(n).toString('hex')
const output=text=>({type:'assistant/message',data:{turn:1,message:{content:[{type:'text',text}]}}})
const end={type:'turn/end',data:{turn:1,reason:{kind:'completed'}}}

test('R1: signed prompt → isolated worker, real event routing → same voice only',async t=>{
  const home=mkdtempSync(join(tmpdir(),'test-r1-bridge-'))
  const seed=hex(32)
  const previous={DSH_HOME:process.env.DSH_HOME,VOICE_R1_BRIDGE_KEY:process.env.VOICE_R1_BRIDGE_KEY}
  process.env.DSH_HOME=home
  process.env.VOICE_R1_BRIDGE_KEY=seed
  const sign=s=>createHmac('sha256',Buffer.from(seed,'hex')).update(s).digest('hex')
  const agents=new Map(),global=new Map(), bus=new EventEmitter(),cleanups=[]
  let handler,caller,native,childLight=false
  const events=(agent,event)=>bus.emit('session/event',agent.session,event)
  const layer=m=>({register(tool,opts){
    m.set(tool.name,{tool,opts})
    return ()=>m.delete(tool.name)
  }})
  const service={
    async create(args){
      native={...args,id:'schedule-test',status:'active',scheduledAt:args.timing.at}
      return native
    },
    async view(){return native}
  }
  const ctx={
    effect(fn){cleanups.push(fn())},
    on(name,fn){bus.on(name,fn);return ()=>bus.off(name,fn)},
    webServer:{register:o=>{handler=o.handler}},
    get:k=>k==='schedule'?service:k==='agentPresets'?{resolve:async id=>({id}),mount:async()=>{}}:null,
    tools:{...layer(global),schemas(agent){
      return (agent?[...new Set([...agent.local.keys(),...agent.allow])]:[...global.keys()]).map(name=>({name}))
    }},
    sessions:{flush:async()=>true},
    agents:{get:k=>agents.get(k),currentInitiator:()=>caller,resume:async()=>assert.fail('unexpected resume'),
      async create(opts){
        const local=new Map()
        const agent={id:opts.sessionId,session:{id:opts.sessionId,header:opts.meta},local,
          options:opts.agentOptions,whenIdle:async()=>{},followup(msg){
            agent.userText=msg.content[0].text
            events(agent,{type:'turn/start',data:{turn:1}})
            events(agent,{type:'user/message',data:msg})
            if(opts.meta.parentSession){
              childLight=global.get('voice_r1_light').opts.when({agent}) && agent.allow.includes('voice_r1_light')
              events(agent,output('灯光模拟回执'));events(agent,end)
            }
          }}
        await opts.setup({tools:{...layer(local),restrict:r=>{agent.allow=r.allow}}})
        agents.set(agent.id,agent)
        return {agent,async dispose(){agents.delete(agent.id)}}
      }}
  }
  apply(ctx,{defaultProvider:'test',defaultModel:'test'})
  t.after(async()=>{
    for(const cleanup of cleanups.reverse())if(typeof cleanup==='function')await cleanup()
    for(const [k,v] of Object.entries(previous))if(v===undefined)delete process.env[k];else process.env[k]=v
    rmSync(home,{recursive:true,force:true})
  })
  async function request(path,body,token=sign('voice-session-v1')){
    const req=Object.assign(new EventEmitter(),{url:'/voice-bridge/session/'+path,method:body?'POST':'GET',
                                         socket:{remoteAddress:'127.0.0.1'},headers:{authorization:'Bearer '+token}})
    const res={frames:[],writeHead(status){this.status=status},write(frame){this.frames.push(JSON.parse(frame.slice(6)))},
               end(data){if(data)this.data=JSON.parse(data);req.emit('close')}}
    const finished=handler(req,res)
    if(body){req.emit('data',Buffer.from(JSON.stringify(body)));req.emit('end')}
    await finished
    return res
  }
  const owner=hex(32)
  assert.equal((await request('create',{},hex(32))).status,403)
  async function call(key,text){
    const sessionId='r1-live-'+hex(16)
    const created=await request('create',{sessionId,memoryScope:key,memoryBefore:0,memoryProof:sign(sessionId+':'+key+':0')})
    assert.equal(created.status,200)
    assert.deepEqual(created.data.tools.sort(),['voice_alarm','voice_background','voice_get_weather','voice_history',
      'voice_memory','voice_r1_light','voice_schedule'])
    const frames=(await request(sessionId+'/events')).frames
    const res=await request(sessionId+'/prompt',{text})
    assert.equal(res.status,200)
    assert.equal((await request(sessionId+'/prompt',{text})).status,403)
    caller=agents.get(sessionId)
    return {agent:caller,frames,invoke:(name,args)=>agents.get(sessionId).local.get(name).tool.execute(args),
      async close(){await request(sessionId+'/dispose',{})}}
  }
  const a=await call(owner,'明天八点让后台整理一段内容，并请后台查看音箱灯光')
  assert.equal((await a.invoke('voice_schedule',{action:'create',time:'08:00',instruction:'准备晨间寄语'})).ok,true)
  const worker=agents.get(native.target.sessionId)
  assert.deepEqual(worker.allow,['voice_get_weather'])
  assert.match((await a.invoke('voice_background',{action:'light'})).report,/灯光模拟回执/)
  assert.equal(childLight,true)
  await a.close()
  assert.equal(agents.size,1)
  events(worker,{type:'user/message',data:{id:'msg-test',source:{kind:'schedule'}}})
  events(worker,output('今天云淡风轻'));events(worker,end)
  native.status='ended'
  const b=await call(hex(32),'查一下后台任务')
  assert.doesNotMatch(b.agent.userText,/云淡风轻/)
  assert.equal((await b.invoke('voice_history',{action:'list'})).items.length,0)
  assert.equal((await b.invoke('voice_alarm',{action:'create',time:'08:00'})).ok,false)
  await b.close()
  const c=await call(owner,'查一下后台历史记录')
  assert.match(c.agent.userText,/云淡风轻/)
  assert.equal((await c.invoke('voice_history',{action:'search',query:'灯光模拟'})).items.length,1)
  assert.equal((await c.invoke('voice_schedule',{action:'list'})).items.length,0)
  assert.ok(!agents.has(worker.id))
  events(c.agent,output('已转达'));events(c.agent,end)
  await c.close()
  const d=await call(owner,'早上八点叫醒我')
  assert.doesNotMatch(d.agent.userText,/云淡风轻/)
  const ack=await d.invoke('voice_alarm',{action:'create',time:'08:00'})
  assert.equal(ack.ok,true)
  events(d.agent,output('好'));events(d.agent,end)
  assert.match(d.frames.find(e=>e.type==='assistant.message').text,/现在是.+，(今天|明天)早上8点我会提醒你/)
  await d.close()
})
