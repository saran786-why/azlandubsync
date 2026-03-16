#!/usr/bin/env python3
"""AzlanDubSync - Private AI Dubbing Server"""

import os, sys, uuid, json, threading, time, subprocess, socket
from pathlib import Path
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder='web')
CORS(app)

BASE_DIR   = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / 'uploads'
OUTPUT_DIR = BASE_DIR / 'outputs'
for d in [UPLOAD_DIR, OUTPUT_DIR]:
    d.mkdir(exist_ok=True)

jobs = {}

LANGUAGES = {
    "es":"Spanish","fr":"French","de":"German","it":"Italian",
    "pt":"Portuguese","pl":"Polish","hi":"Hindi","ar":"Arabic",
    "ja":"Japanese","ko":"Korean","zh":"Chinese","ru":"Russian",
    "nl":"Dutch","sv":"Swedish","tr":"Turkish","id":"Indonesian",
    "vi":"Vietnamese","th":"Thai","uk":"Ukrainian","ro":"Romanian",
    "cs":"Czech","el":"Greek","fi":"Finnish","da":"Danish","hu":"Hungarian",
    "sk":"Slovak","bg":"Bulgarian",
}

@app.route('/')
def index():
    return send_from_directory('web','index.html')

@app.route('/studio')
def studio():
    return send_from_directory('web','studio.html')

@app.route('/web/<path:f>')
def web_files(f):
    return send_from_directory('web',f)

@app.route('/outputs/<path:f>')
def serve_output(f):
    return send_from_directory(OUTPUT_DIR,f)

@app.route('/api/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error':'No video file'}),400
    f = request.files['video']
    ext = Path(f.filename).suffix.lower()
    if ext not in ['.mp4','.mov','.avi','.mkv','.webm']:
        return jsonify({'error':'Unsupported format'}),400
    fid = str(uuid.uuid4())[:8]
    path = UPLOAD_DIR / f'{fid}{ext}'
    f.save(path)
    try:
        r = subprocess.run(['ffprobe','-v','quiet','-print_format','json','-show_format',str(path)],capture_output=True,text=True,timeout=30)
        info = json.loads(r.stdout)
        dur = float(info.get('format',{}).get('duration',0))
    except:
        dur = 0
    return jsonify({'file_id':fid,'filename':f.filename,'path':str(path),'duration':round(dur,1),'size_mb':round(path.stat().st_size/1024/1024,1)})

@app.route('/api/dub', methods=['POST'])
def start_dub():
    data = request.json
    fid = data.get('file_id')
    lang = data.get('target_lang','es')
    hq = data.get('high_quality',True)
    matches = list(UPLOAD_DIR.glob(f'{fid}.*'))
    if not matches:
        return jsonify({'error':'File not found'}),404
    jid = str(uuid.uuid4())[:12]
    jobs[jid] = {'status':'queued','stage':'Queued...','progress':0,'output_path':None,'error':None,'target_lang':lang,'started_at':time.time()}
    threading.Thread(target=pipeline,args=(jid,matches[0],lang,hq),daemon=True).start()
    return jsonify({'job_id':jid})

@app.route('/api/status/<jid>')
def job_status(jid):
    j = jobs.get(jid)
    if not j: return jsonify({'error':'Not found'}),404
    return jsonify(j)

@app.route('/api/download/<jid>')
def download_result(jid):
    j = jobs.get(jid)
    if not j or not j.get('output_path'): return jsonify({'error':'No output'}),404
    p = Path(j['output_path'])
    if not p.exists(): return jsonify({'error':'File missing'}),404
    lang = LANGUAGES.get(j['target_lang'],j['target_lang'])
    return send_file(p,as_attachment=True,download_name=f'AzlanDubSync_{lang}_{p.name}')

@app.route('/api/languages')
def get_langs():
    return jsonify(LANGUAGES)

@app.route('/api/jobs')
def list_jobs():
    return jsonify([{'job_id':k,**{x:v for x,v in j.items() if x!='output_path'}} for k,j in jobs.items()])

def upd(jid,stage,pct,status='processing'):
    jobs[jid].update({'stage':stage,'progress':pct,'status':status})
    print(f'  [{jid}] {pct}% — {stage}')

def pipeline(jid,inp,lang,hq):
    jdir = OUTPUT_DIR / jid
    jdir.mkdir(exist_ok=True)
    try:
        # Extract audio
        upd(jid,'Extracting audio...',5)
        ap = jdir/'audio.wav'
        r = subprocess.run(['ffmpeg','-i',str(inp),'-vn','-acodec','pcm_s16le','-ar','16000','-ac','1',str(ap),'-y','-loglevel','error'],capture_output=True,timeout=300)
        if r.returncode!=0: raise Exception(f'Audio extraction failed: {r.stderr.decode()}')

        # Transcribe
        upd(jid,'Transcribing with Whisper AI...',20)
        import whisper
        m = whisper.load_model('small' if hq else 'base')
        res = m.transcribe(str(ap),verbose=False,word_timestamps=True)
        segs = res['segments']
        src_lang = res.get('language','en')
        print(f'  Detected: {src_lang}, segments: {len(segs)}')
        with open(jdir/'transcript.json','w',encoding='utf-8') as f:
            json.dump(res,f,ensure_ascii=False,indent=2)

        # Translate
        upd(jid,f'Translating to {LANGUAGES.get(lang,lang)}...',45)
        t_segs = translate(segs,src_lang,lang)

        # TTS
        upd(jid,'Synthesizing dubbed voice...',60)
        a_segs = gen_speech(t_segs,lang,jdir)

        # Mix
        upd(jid,'Mixing audio tracks...',80)
        final = mix_audio(a_segs,str(ap),jdir)

        # Render
        upd(jid,'Rendering final video...',90)
        out = jdir/f'dubbed_{lang}_{inp.stem}.mp4'
        r = subprocess.run(['ffmpeg','-i',str(inp),'-i',str(final),'-c:v','copy','-c:a','aac','-b:a','192k','-map','0:v:0','-map','1:a:0','-shortest',str(out),'-y','-loglevel','error'],capture_output=True,timeout=600)
        if r.returncode!=0: raise Exception(f'Render failed: {r.stderr.decode()}')

        jobs[jid].update({'status':'done','stage':'Complete!','progress':100,'output_path':str(out),'duration_s':round(time.time()-jobs[jid]['started_at'])})
        print(f'  [{jid}] ✅ {out}')
        if ap.exists(): ap.unlink()

    except Exception as e:
        jobs[jid].update({'status':'error','stage':f'Error: {e}','error':str(e),'progress':0})
        print(f'  [{jid}] ❌ {e}')
        import traceback; traceback.print_exc()

_tc = {}
def translate(segs,src,tgt):
    try:
        import argostranslate.package, argostranslate.translate
        k = f'{src}-{tgt}'
        if k not in _tc:
            argostranslate.package.update_package_index()
            pkgs = argostranslate.package.get_available_packages()
            p = next((x for x in pkgs if x.from_code==src and x.to_code==tgt),None)
            if p: p.install()
            else:
                for x in pkgs:
                    if (x.from_code==src and x.to_code=='en') or (x.from_code=='en' and x.to_code==tgt): x.install()
            _tc[k]=True
        out=[]
        for s in segs:
            txt=s['text'].strip()
            try:
                if src!=tgt:
                    t=argostranslate.translate.translate(txt,src,tgt)
                    if t==txt and src!='en':
                        en=argostranslate.translate.translate(txt,src,'en')
                        t=argostranslate.translate.translate(en,'en',tgt)
                else: t=txt
            except: t=txt
            out.append({'start':s['start'],'end':s['end'],'original':txt,'translated':t})
        return out
    except ImportError:
        return [{'start':s['start'],'end':s['end'],'original':s['text'],'translated':s['text']} for s in segs]

_tts=None
def gen_speech(segs,lang,jdir):
    global _tts
    CLANGS={'es':'es','fr':'fr','de':'de','it':'it','pt':'pt','pl':'pl','hi':'hi','ar':'ar','ja':'ja','ko':'ko','zh':'zh-cn','ru':'ru','nl':'nl','tr':'tr','cs':'cs','hu':'hu','ro':'ro','uk':'uk'}
    if _tts is None:
        try:
            from TTS.api import TTS
            _tts=TTS('tts_models/multilingual/multi-dataset/xtts_v2',gpu=False)
        except: _tts=False
    out=[]
    for i,s in enumerate(segs):
        txt=s.get('translated',s.get('original','')).strip()
        if not txt: continue
        p=jdir/f's{i:04d}.wav'
        if _tts:
            try:
                _tts.tts_to_file(text=txt,language=CLANGS.get(lang,'en'),file_path=str(p))
                out.append({'path':str(p),'start':s['start'],'end':s['end']}); continue
            except: pass
        try:
            ps=f'Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.SetOutputToWaveFile("{str(p)}"); $s.Speak("{txt.replace(chr(34),"")}"); $s.Dispose()'
            subprocess.run(['powershell','-Command',ps],capture_output=True,timeout=30)
            if p.exists(): out.append({'path':str(p),'start':s['start'],'end':s['end']})
        except: pass
    return out

def mix_audio(segs,orig_path,jdir):
    from pydub import AudioSegment
    orig=AudioSegment.from_wav(orig_path)
    track=AudioSegment.silent(duration=len(orig))
    for s in segs:
        try:
            seg=AudioSegment.from_wav(s['path'])
            sms=int(s['start']*1000); ems=int(s['end']*1000); slot=ems-sms
            if len(seg)>slot*1.3 and slot>0:
                ratio=len(seg)/slot
                adj=s['path'].replace('.wav','_a.wav')
                subprocess.run(['ffmpeg','-i',s['path'],'-filter:a',f'atempo={min(ratio,2.0)}',adj,'-y','-loglevel','error'],capture_output=True,timeout=30)
                if os.path.exists(adj): seg=AudioSegment.from_wav(adj)
            track=track.overlay(seg,position=sms)
        except: pass
    fp=jdir/'final.wav'
    track.export(str(fp),format='wav')
    return fp

if __name__=='__main__':
    try:
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); s.connect(('8.8.8.8',80)); ip=s.getsockname()[0]; s.close()
    except: ip='localhost'
    port=int(os.environ.get('PORT',7860))
    print(f'\n  ╔══════════════════════════════════════════╗')
    print(f'  ║     AzlanDubSync Studio — Running        ║')
    print(f'  ╠══════════════════════════════════════════╣')
    print(f'  ║  Open: http://localhost:{port}              ║')
    print(f'  ║  Team: http://{ip}:{port}         ║')
    print(f'  ╚══════════════════════════════════════════╝\n')
    app.run(host='0.0.0.0',port=port,debug=False,threaded=True)
