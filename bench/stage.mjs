// Stage one speaker from the project's Rust corpus, without changing the corpus.
import fs from 'node:fs';
import path from 'node:path';
const [root, dest, speaker='4446'] = process.argv.slice(2);
if (!root || !dest || !/^\d+$/.test(speaker)) throw Error('Expected corpus root, output directory, speaker ID');
const clips = fs.readFileSync(path.join(root,'test.jsonl'),'utf8').trim().split('\n')
    .map(line=>JSON.parse(line)).filter(x=>x.source==='libri' && x.pcm.includes('test.clean')
        && x.id.startsWith(speaker+'-') && x.samples<=204800);
if (new Set(clips.map(x=>x.id)).size!==clips.length || clips.length<100) throw Error('Need 100 unique utterances');
let seed = Number(speaker);
for (let i=clips.length-1;i>0;i--) {
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    const j=Math.floor(seed/4294967296*(i+1));
    [clips[i],clips[j]]=[clips[j],clips[i]];
}
clips.length=100;
fs.mkdirSync(dest,{recursive:true});
const audio=clips.map(({pcm,offset,samples})=>{
    const bytes=Buffer.alloc(samples*2);
    const source=fs.openSync(path.join(root,pcm),'r');
    try {
        if (fs.readSync(source,bytes,0,bytes.length,offset)!==bytes.length) throw Error('Short PCM read');
    } finally { fs.closeSync(source); }
    return bytes;
});
fs.writeFileSync(path.join(dest,'audio.pcm'),Buffer.concat(audio));
fs.writeFileSync(path.join(dest,'manifest.json'),JSON.stringify(clips.map(({id,text,samples})=>({id,text,samples}))));
