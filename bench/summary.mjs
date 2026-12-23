// Usage: node bench/summary.mjs path/to/results.jsonl [per-clip.csv]
import fs from 'node:fs';

const rows = fs.readFileSync(process.argv[2], 'utf8').split('\n')
    .filter(s=>s.startsWith('{')).map(s=>JSON.parse(s)).filter(x=>x.pair)
    .sort((a,b)=>a.index-b.index);
const batches = rows[0]?.pair.length===6;
const arms = batches ? ['frozen','head1','b4','b4kl','b8','b8kl']
    : rows[0]?.pair.length===4 ? ['frozen','quarter','kl','head'] : ['frozen','online'];
if (!rows.length || new Set(rows.map(r=>r.id)).size !== rows.length ||
    rows.some((r,i)=>r.index!==i+1 || r.pair.length!==arms.length)) {
    throw Error('Missing or duplicate utterance or inconsistent run');
}
const keys = ['accepted','tokens','raw','preview','final','matches','raw_matches','fallback','passes'];
const sum = (xs,f)=>xs.reduce((n,x)=>n+Number(f(x)),0);
const updates = r=>r.updates || [r.update];
if (batches) {
    if (rows.length!==rows[0].count) throw Error('Incomplete minibatch run');
    for (const row of rows) {
        for (const [i,size] of [1,4,4,8,8].entries()) {
            const step = row.updates[i];
            const last = row.index===rows.length;
            const expected = last ? Math.ceil(row.index/size) : Math.floor(row.index/size);
            const applied = row.index%size===0 ? size : last ? row.index%size : 0;
            if (step.active_blocks!==0 || step.step!==expected || step.applied!==applied) {
                throw Error('Unexpected head update for '+arms[i+1]+' at '+row.index);
            }
        }
    }
}

function metrics(xs,i) {
    const words=sum(xs,x=>x.words);
    const m=Object.fromEntries(keys.map(key=>[key,sum(xs,x=>x.pair[i][key])]));
    return {...m,words,acceptance:100*m.accepted/m.tokens,rawWER:100*m.raw/words,
        previewWER:100*m.preview/words,finalWER:100*m.final/words};
}

function report(xs) {
    for (const [i,name] of arms.entries()) {
        const m=metrics(xs,i);
        const rates=['acceptance','rawWER','previewWER','finalWER'].map(k=>m[k].toFixed(2));
        console.log(xs[0].index+'-'+xs.at(-1).index,name,m.words,m.tokens,...rates,m.passes,m.fallback);
    }
}
console.log('clips arm words tokens acceptance rawWER previewWER finalWER passes fallbacks');
if (rows.length>20) for (let i=0;i<rows.length;i+=20) report(rows.slice(i,i+20));
report(rows);
console.log('same final',rows.filter(r=>r.same).length);
for (const [i,name] of arms.entries()) {
    if (i===0) continue;
    const steps = rows.map(x=>updates(x)[i-1]).filter(Boolean);
    const ms=steps.map(x=>x.ms).sort((a,b)=>a-b);
    console.log(name,'steps',steps.filter(x=>(x.applied??1)>0).length,'all blocks',steps.filter(x=>x.active_blocks===12).length,
        'mean training ms per clip',Math.round(sum(steps,x=>x.ms)/steps.length),'median ms',ms[Math.floor(ms.length/2)]);
}
if (process.argv[3]) {
    const fields=['step','loss','penalty','active_blocks','ms'];
    if (batches) fields.push('applied');
    const header=['clip','utterance_id','reference_words','same_final_ids',...arms.flatMap((name,i)=>
        [...keys,...(i?fields:[])].map(key=>name+'_'+key))];
    const lines=rows.map(r=>[r.index,r.id,r.words,r.same,...r.pair.flatMap((p,i)=>[
        ...keys.map(k=>p[k]),...(i?fields.map(k=>updates(r)[i-1]?.[k]):[])])]);
    fs.writeFileSync(process.argv[3],[header,...lines].map(line=>line.join(',')).join('\n')+'\n');
}
if (rows.length===100) {
    // Conditional on these predictions. The adapter isn't retrained per resample.
    let seed=4446;
    const draw=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return rows[Math.floor(seed/2**32*rows.length)]};
    const boot=Array.from({length:5000},()=>{
        const xs=Array.from({length:rows.length},draw);
        return arms.map((_,i)=>metrics(xs,i));
    });
    for (let i=1;i<arms.length;i++) {
        for (const [rate,key,sign] of [['acceptance','accepted',1],['rawWER','raw',-1],['previewWER','preview',-1]]) {
            const deltas=boot.map(b=>b[i][rate]-b[0][rate]).sort((a,b)=>a-b);
            const counts=[1,0,-1].map(s=>rows.filter(x=>
                Math.sign(sign*(x.pair[i][key]-x.pair[0][key]))===s).length);
            console.log(arms[i],rate,'paired interval',deltas[125].toFixed(2),deltas[4874].toFixed(2),
                'better/same/worse',counts);
        }
    }
}
