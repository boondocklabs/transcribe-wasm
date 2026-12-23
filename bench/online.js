import init, {Transcriber, OnlineEval} from './transcribe-wasm.js';

function words(text) {
    return text.toLowerCase().replaceAll('’', "'").match(/[a-z0-9]+(?:'[a-z0-9]+)*/g) || [];
}

function errors(ref, text) {
    let row = Array.from({length: ref.length+1}, (_, i) => i);
    for (const word of words(text)) {
        const next = [row[0]+1];
        for (const [i, target] of ref.entries()) {
            next.push(Math.min(row[i+1]+1, next[i]+1, row[i]+Number(word !== target)));
        }
        row = next;
    }
    return row[ref.length];
}

async function get(path) {
    const resp = await fetch(path);
    if (!resp.ok) throw Error(path+' '+resp.status);
    return resp;
}

try {
    await init();
    const manifest = await (await get('manifest.json')).json();
    const samples = new Int16Array(await (await get('audio.pcm')).arrayBuffer());
    if (manifest.reduce((n,c)=>n+c.samples,0) !== samples.length) throw Error('PCM length mismatch');
    const model = await Transcriber.webgpu(new Uint8Array(await (await get('model.gguf')).arrayBuffer()));
    const params = new URL(self.location.href).searchParams;
    const run = params.has('batches') ? OnlineEval.compareBatches(model) : params.has('variants')
        ? OnlineEval.compareVariants(model) : new OnlineEval(model);
    let start = 0;
    for (const clip of manifest) {
        const pcm = Float32Array.from(samples.subarray(start, start+clip.samples), x=>x/32768);
        start += clip.samples;
        const result = JSON.parse(await run.score(pcm, start===samples.length));
        const ref = words(clip.text);
        for (const item of result.pair) {
            for (const name of ['raw','preview','final']) item[name] = errors(ref,item[name]);
        }
        postMessage({...result,count:manifest.length,id:clip.id,words:ref.length});
    }
    run.free();
    model.free();
    postMessage({done:true});
} catch(e) { postMessage({error:String(e),done:true}); }
