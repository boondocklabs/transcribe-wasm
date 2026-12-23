// Usage: node bench/summary.mjs path/to/results.jsonl
import fs from 'node:fs';
const rows = fs.readFileSync(process.argv[2], 'utf8').split('\n')
    .filter(s=>s.startsWith('{')).map(s=>JSON.parse(s)).filter(x=>x.pair)
    .sort((a,b)=>a.index-b.index);
if (!rows.length || new Set(rows.map(r=>r.id)).size !== rows.length ||
    rows.some((r,i)=>r.index!==i+1)) throw Error('Missing or duplicate utterance');
const sum=(xs,f)=>xs.reduce((n,x)=>n+f(x),0);
function metrics(xs,i) {
    const total = k=>sum(xs,x=>x.pair[i][k]);
    const words=sum(xs,x=>x.words), tokens=total('tokens');
    return {words,tokens, ...Object.fromEntries(['accepted','matches','raw_matches','fallback',
        'raw','preview','final','passes'].map(k=>[k,total(k)])),
        acceptance:100*total('accepted')/tokens,rawWER:100*total('raw')/words,
        previewWER:100*total('preview')/words,finalWER:100*total('final')/words};
}
function report(xs) {
    const a=metrics(xs,0),b=metrics(xs,1);
    const line=['acceptance','rawWER','previewWER','finalWER'].map(k=>
        [a[k],b[k],b[k]-a[k]].map(x=>x.toFixed(2)).join('/'));
    console.log(xs[0].index+'-'+xs.at(-1).index,a.words,a.tokens,...line);
}
console.log('clips words tokens accepted% rawWER previewWER finalWER (frozen/online/delta)');
for(let i=0;i<rows.length;i+=20) report(rows.slice(i,i+20));
report(rows);
const steps=rows.flatMap(x=>x.update?[x.update]:[]);
console.log('steps',steps.length,'all blocks',steps.filter(x=>x.active_blocks===12).length,
    'same final',rows.filter(x=>x.same).length,'mean update ms',Math.round(sum(steps,x=>x.ms)/steps.length));
for (let i=0;i<2;i++) console.log(JSON.stringify(metrics(rows,i)));
if(rows.length===100) {
    // Paired resampling describes variability conditional on this adaptation run.
    // The adapter isn't retrained inside the bootstrap.
    let seed=4446;
    const draw=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return rows[Math.floor(seed/2**32*rows.length)]};
    const boot=Array.from({length:5000},()=>{
        const xs=Array.from({length:rows.length},draw);
        return [metrics(xs,0),metrics(xs,1)];
    });
    for (const [rate,key,sign] of [['acceptance','accepted',1],['rawWER','raw',-1],['previewWER','preview',-1]]) {
        const deltas=boot.map(([a,b])=>b[rate]-a[rate]).sort((a,b)=>a-b);
        const counts=[1,0,-1].map(s=>rows.filter(x=>
            Math.sign(sign*(x.pair[1][key]-x.pair[0][key]))===s).length);
        console.log(rate,'paired interval',deltas[125].toFixed(2),deltas[4874].toFixed(2),'better/same/worse',counts);
    }
}
