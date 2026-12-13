import {createHmac} from 'node:crypto'
import {request} from 'node:http'

// This channel cannot create schedules, run arbitrary tools or read speech history.
export async function notify(kind,args,entry) {
  const raw=process.env.VOICE_R1_BRIDGE_KEY
  const fail={ok:false,report:'没有收到本机回执。'}
  if(!/^[0-9a-f]{64}$/.test(raw||'')||!['light','announce'].includes(kind))return fail
  const key=createHmac('sha256',Buffer.from(raw,'hex')).update('device-control-v1').digest('hex')
  const payload=JSON.stringify({kind,args,...(kind==='light'?{sessionId:entry?.sessionId,profile:entry?.profile?.key}:{})})
  try{
    return await new Promise((resolve,reject)=>{
      const r=request({hostname:'127.0.0.1',port:18746,path:'/control',method:'POST',timeout:4000,
        headers:{'Content-Type':'application/json',Authorization:'Bearer '+key}},
        res=>{
          let body=''
          res.setEncoding('utf8')
          res.on('error',reject)
          res.on('data',data=>{body+=data;if(body.length>2048)res.destroy(Error('response too long'))})
          res.on('end',()=>{
            try{
              const v=JSON.parse(body)
              if(res.statusCode===200&&typeof v.report==='string')return resolve({ok:v.ok===true,report:v.report.slice(0,220)})
            }catch{}
            resolve(fail)
          })
        })
      r.on('timeout',()=>r.destroy(Error('timeout')))
      r.on('error',reject)
      r.end(payload)
    })
  }catch{return fail}
}
