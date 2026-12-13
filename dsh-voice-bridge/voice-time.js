// China standard time; no locale/time-zone dependence on the NAS.
const DAY = 86400000, OFFSET = 8 * 3600000, BOUNDS = [[0,59],[0,23],[1,31],[1,12],[0,7]]
const clock = /^(?:[01]\d|2[0-3]):[0-5]\d$/
const measure = text => {
  if (typeof text !== 'string' || !clock.test(text)) throw new Error('time')
  return +text.slice(0,2)*60 + +text.slice(3)
}
export const civil = timestamp => new Date(timestamp+OFFSET).toISOString().slice(0,16).replace('T',' ')
const dayOf = t => Math.floor((t+OFFSET)/DAY)
const words = t => {
  const s = civil(t).slice(11), h = +s.slice(0,2)
  return (h<6?'凌晨':h<12?'早上':h<13?'中午':h<18?'下午':'晚上') +
    (h>12?h-12:h) + '点' + (s.slice(3)==='00'?'': +s.slice(3)+'分')
}
export function confirm(now, due) {
  const span = dayOf(due)-dayOf(now)
  const day = ['今天','明天','后天'][span] || civil(due).slice(0,10)
  return '现在是'+words(now)+'，'+day+words(due)+'我会提醒你。'
}
function field(raw, i) {
  const [min,max] = BOUNDS[i], seen = new Set()
  if (!raw || raw.length>128) throw new Error('field length')
  for (const part of raw.split(',')) {
    const m = /^(\*|[0-9]{1,2})(?:-([0-9]{1,2}))?(?:\/([0-9]{1,2}))?$/.exec(part)
    if (!m || (m[1]==='*' && m[2]) || (m[1]!=='*' && !m[2] && m[3])) throw new Error('atom')
    const start = m[1]==='*'?min:+m[1], end = m[2] ? +m[2] : m[1]==='*'?max:start
    const step = m[3]===undefined?1:+m[3]
    if (start<min || end>max || end<start || step<1 || step>max-min+1) throw new Error('bounds')
    for(let n=start; n<=end; n+=step) seen.add(i===4?n%7:n)
  }
  return [...seen].sort((a,b)=>a-b)
}
export function parseCron(value, quietFrom, quietTo) {
  if(typeof value!=='string' || value.length>220 || !/^[0-9*/,\- ]+$/.test(value)) throw new Error('cron')
  const fields=value.trim().split(/ +/)
  if(fields.length!==5) throw new Error('arity')
  const [m,h,d,mo,w]=fields.map(field)
  const both=fields[2].startsWith('*') || fields[4].startsWith('*')
  if(quietFrom!==undefined || quietTo!==undefined) {
    const from=measure(quietFrom), to=measure(quietTo)
    if(from===to) throw new Error('empty window')
    const allowed = n => from<to ? n<from||n>=to : n>=to&&n<from
    const hours=h.filter(t=>m.some(x=>allowed(t*60+x)))
    if (!hours.length || hours.some(t=>m.some(x=>!allowed(t*60+x)))) throw new Error('window cannot be expressed exactly')
    h.splice(0,h.length,...hours);fields[1]=h.join(',')
  }
  const times=h.flatMap(hr=>m.map(min=>hr*60+min))
  const minGap=Math.min(...times.map((t,i)=>(times[i+1]??(1440+times[0]))-t))
  return {expression:fields.join(' '), minGap, next(after) {
    const start=dayOf(after)*DAY-OFFSET
    for(let i=0;i<=366*8;i++){
      const day=start+i*DAY, dt=new Date(day+OFFSET)
      if(!mo.includes(dt.getUTCMonth()+1))continue
      const byDate=d.includes(dt.getUTCDate()), byWeek=w.includes(dt.getUTCDay())
      if(!(both?byDate&&byWeek:byDate||byWeek))continue
      for(const hour of h)for(const minute of m){
        const t=day+(hour*60+minute)*60000
        if(t>after)return t
      }
    }
    throw new Error('unreachable')
  }}
}
// Keep a date invented by the model from moving an unqualified morning alarm to tomorrow.
export function requestedDate(a,spoken) {
  if ((a.repeat??'once')!=='once' || !spoken || !a.time) return a
  const s=spoken.trim()
  if (/大后天|周|星期|礼拜|下个|下月|日后|[0-9一二三四五六七八九十]+[月号日天]|\d[./-]\d|改[成到]|不是|不要|取消|原来|还是/.test(s)) return a
  const days=[/今天|今早|今晚|今晨|今日/,/明天|明早|明晚|明晨|明日/,/后天/]
  const matches=days.map(re=>re.test(s)).filter(Boolean).length
  if(matches>1 || !matches && !/(?:凌晨|早上|清晨|上午|下午|晚上|中午|傍晚)?[0-9一二两三四五六七八九十零]+[点时:：]/.test(s))return a
  const {date,day,...options}=a
  if(matches)options.day=['today','tomorrow','after_tomorrow'][days.findIndex(re=>re.test(s))]
  return options
}
export function dueRule(a,now=Date.now()) {
  if(!a || typeof a!=='object' || Array.isArray(a))throw Error('shape')
  const repeat=a.repeat??'once'
  for(const k of ['time','date','repeat','day','weekdays','monthday','cron','interval_hours','quiet_from','quiet_to','after_seconds']) {
    const allowed={date:['once'],day:['once'],weekdays:['weekly'],monthday:['monthly'],cron:['cron'],interval_hours:['interval'],after_seconds:['after']}[k]
    if (a[k]!==undefined && allowed && !allowed.includes(repeat)) throw Error('unexpected field')
  }
  const from=a.quiet_from,to=a.quiet_to
  if (repeat==='once' || repeat==='after') {
    if(from!==undefined || to!==undefined)throw Error('window')
    let due
    if(repeat==='after'){
      if(a.time || !Number.isSafeInteger(a.after_seconds)||a.after_seconds<1||a.after_seconds>366*86400)throw Error('delay')
      due=now+1000*a.after_seconds
    } else {
      const minutes=measure(a.time)
      if(a.date!==undefined && a.day!==undefined)throw Error('day/date')
      const offset=['today','tomorrow','after_tomorrow'].indexOf(a.day)
      if (a.day!==undefined && offset<0)throw Error('day')
      const date=a.date??civil(now+Math.max(0,offset)*DAY).slice(0,10)
      if(typeof date!=='string' || !/^20\d\d-\d\d-\d\d$/.test(date)) throw Error('date')
      due=Date.parse(date+'T00:00:00+08:00')+minutes*60000
      if(!Number.isFinite(due)||civil(due).slice(0,10)!==date)throw Error('date')
      if(due<=now && a.date===undefined && a.day===undefined)due+=DAY
    }
    if(due<=now)throw Error('past')
    return {due, timing:{kind:'at',at:new Date(due).toISOString()}, next:()=>null}
  }
  let expr
  if(repeat==='cron'){
    if (a.time!==undefined) throw Error('cron/time')
    expr=a.cron
  }else if(repeat==='interval'){
    const hours=a.interval_hours
    if(!Number.isInteger(hours)||hours<1||hours>168) throw Error('interval')
    if(from===undefined && to===undefined && a.time===undefined){
      const delay=hours*3600000
      return {due:now+delay,timing:{kind:'every',every_seconds:hours*3600},
        next:(after, anchor=now)=>anchor+(Math.floor((after-anchor)/delay)+1)*delay}
    }
    if(hours>24)throw Error('daily interval exceeds a day')
    const start=measure(a.time??to), end=from===undefined?1440:measure(from)
    const width=(end-start+1440)%1440 || 1440, slots=[]
    for(let i=0;i<width;i+=60*hours)slots.push(Math.floor((start+i)/60)%24)
    expr=[start%60,slots.sort((a,b)=>a-b).join(','),'* * *'].join(' ')
  }else{
    const minutes=measure(a.time)
    let days='*',week='*'
    if(repeat==='weekdays')week='1-5'
    else if(repeat==='weekends')week='0,6'
    else if(repeat==='weekly'){
      if(!Array.isArray(a.weekdays)||!a.weekdays.length||a.weekdays.length>7||a.weekdays.some(x=>!Number.isInteger(x)||x<1||x>7))throw Error('weekdays')
      week=[...new Set(a.weekdays.map(x=>x%7))].sort().join(',')
    }else if(repeat==='monthly'){
      if(!Number.isInteger(a.monthday)||a.monthday<1||a.monthday>31)throw Error('monthday')
      days=String(a.monthday)
    }else if(repeat!=='daily')throw Error('repeat')
    expr=[minutes%60,Math.floor(minutes/60),days,'*',week].join(' ')
  }
  const rule=parseCron(expr,from,to)
  return {due:rule.next(now),timing:{kind:'cron',cron:{expression:rule.expression,time_zone:'Asia/Shanghai'}},next:rule.next}
}
export const timeFields={
  repeat:{type:'string',enum:['once','after','daily','weekdays','weekends','weekly','monthly','interval','cron'],description:'默认一次；after 倒计时；工作日指周一至五，不含节假日调休规则。'},
  time:{type:'string',description:'北京时间 HH:mm，按原意换算；interval 可提供每日起点（默认从静默结束起；无静默无起点则从现在起算）。'},
  date:{type:'string',description:'用户明确说具体日期才填 YYYY-MM-DD。只说时刻不填，将取最近一次未来时刻。'},
  day:{type:'string',enum:['today','tomorrow','after_tomorrow'],description:'仅用户明确说今天、明天或后天才填。不与 date 同填。'},
  after_seconds:{type:'integer',minimum:1,maximum:31622400},
  weekdays:{type:'array',items:{type:'integer',minimum:1,maximum:7},description:'weekly 用，周一 1、周日 7。'},
  monthday:{type:'integer',minimum:1,maximum:31,description:'monthly 用，缺少该号的月份跳过。'},
  interval_hours:{type:'integer',minimum:1,maximum:168,description:'interval 用，例如每小时填 1。'},
  quiet_from:{type:'string',description:'静默开始 HH:mm（含），可跨日。'},
  quiet_to:{type:'string',description:'静默结束 HH:mm（不含），与开始成对。'},
  cron:{type:'string',description:'北京时间五字段数字 Cron：分 时 日 月 周；日与周都有限制时按或匹配。'}
}
